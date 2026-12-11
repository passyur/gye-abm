"""Small, dependency-free estimators for effect recovery and the fact suite.

Logit by Newton-Raphson (IRLS) with a tiny ridge for stability, OLS by least
squares, a right-censored normal regression (Tobit) for delays that a probe
capped, and a respondent-clustered bootstrap that resamples whole respondents.

Every fit takes optional row weights ``w`` (survey weights, mean 1). They weight the
likelihood; uncertainty must come from the clustered bootstrap or sandwich, never from
the weighted Hessian alone.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Fit:
    names: tuple[str, ...]
    coef: np.ndarray
    converged: bool

    def __getitem__(self, name: str) -> float:
        return float(self.coef[self.names.index(name)])


def fit_logit(
    X: np.ndarray,
    y: np.ndarray,
    names: tuple[str, ...],
    *,
    l2: float = 1e-4,
    start: np.ndarray | None = None,
    max_iter: int = 50,
    tol: float = 1e-8,
    w: np.ndarray | None = None,
) -> Fit:
    sw = np.ones(len(y)) if w is None else w
    b = np.zeros(X.shape[1]) if start is None else start.astype(float).copy()
    pen = np.full(X.shape[1], l2)
    pen[0] = 0.0  # do not shrink the intercept
    converged = False
    for _ in range(max_iter):
        eta = np.clip(X @ b, -30, 30)
        p = 1.0 / (1.0 + np.exp(-eta))
        v = p * (1 - p) * sw
        H = (X * v[:, None]).T @ X + np.diag(pen)
        g = X.T @ ((y - p) * sw) - pen * b
        step = np.linalg.solve(H, g)
        b += step
        if np.max(np.abs(step)) < tol:
            converged = True
            break
    return Fit(names, b, converged)


def fit_ols(
    X: np.ndarray, y: np.ndarray, names: tuple[str, ...], w: np.ndarray | None = None
) -> Fit:
    if w is not None:
        r = np.sqrt(w)
        X, y = X * r[:, None], y * r
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return Fit(names, b, True)


def tobit_scores(
    theta: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    cens: np.ndarray,
    w: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Log-likelihood and per-row scores of a right-censored normal regression.

    ``theta`` = (b, log sigma). Censored rows contribute P(Y* >= y)."""
    from scipy.special import log_ndtr

    b, ls = theta[:-1], theta[-1]
    s = np.exp(ls)
    z = (y - X @ b) / s
    ll_u = -ls - 0.5 * z * z - 0.5 * np.log(2 * np.pi)
    ll_c = log_ndtr(-z)
    sw = np.ones(len(y)) if w is None else w
    ll = float(np.sum(np.where(cens, ll_c, ll_u) * sw))
    lam = np.exp(-0.5 * z * z - 0.5 * np.log(2 * np.pi) - ll_c)  # phi(z) / (1 - Phi(z))
    w_b = np.where(cens, lam, z) / s
    w_s = np.where(cens, lam * z, z * z - 1.0)
    return ll, np.column_stack([X * (w_b * sw)[:, None], w_s * sw])


def fit_tobit(
    X: np.ndarray,
    y: np.ndarray,
    cens: np.ndarray,
    names: tuple[str, ...],
    *,
    start: np.ndarray | None = None,
    w: np.ndarray | None = None,
) -> Fit:
    """Coefficients plus a final ``log_sigma``. Equals OLS (ML sigma) with no censoring."""
    from scipy.optimize import minimize

    if start is None:
        b0, *_ = np.linalg.lstsq(X, y, rcond=None)
        start = np.append(b0, np.log(max(float(np.std(y - X @ b0)), 1e-3)))

    def f(t: np.ndarray) -> tuple[float, np.ndarray]:
        ll, S = tobit_scores(t, X, y, cens, w)
        return -ll, -S.sum(axis=0)

    res = minimize(f, start, jac=True, method="L-BFGS-B")
    return Fit((*names, "log_sigma"), res.x, bool(res.success))


def tobit_cluster_cov(
    theta: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    cens: np.ndarray,
    ids: np.ndarray,
    w: np.ndarray | None = None,
) -> np.ndarray:
    """Cluster-robust sandwich covariance (numerical Hessian of the analytic score)."""
    k = len(theta)
    H = np.zeros((k, k))
    for j in range(k):
        e = np.zeros(k)
        e[j] = 1e-5
        gp = tobit_scores(theta + e, X, y, cens, w)[1].sum(axis=0)
        gm = tobit_scores(theta - e, X, y, cens, w)[1].sum(axis=0)
        H[:, j] = (gp - gm) / 2e-5
    H = 0.5 * (H + H.T)
    S = tobit_scores(theta, X, y, cens, w)[1]
    _, ci = np.unique(ids, return_inverse=True)
    Sc = np.zeros((ci.max() + 1, k))
    np.add.at(Sc, ci, S)
    Hinv = np.linalg.pinv(H)
    return Hinv @ (Sc.T @ Sc) @ Hinv


class ClusterIndex:
    """Row indices grouped by cluster id, for fast resampling of whole clusters."""

    def __init__(self, ids: np.ndarray, universe: np.ndarray | None = None) -> None:
        """``universe`` (sorted, unique) fixes cluster positions across tables; ids
        in the universe with no rows here get a count of zero."""
        order = np.argsort(ids, kind="stable")
        sorted_ids = ids[order]
        present, starts, counts = np.unique(sorted_ids, return_index=True, return_counts=True)
        if universe is None:
            self.clusters, self.starts, self.counts = present, starts, counts
        else:
            self.clusters = universe
            pos = np.searchsorted(universe, present)
            self.starts = np.zeros(len(universe), np.int64)
            self.counts = np.zeros(len(universe), np.int64)
            self.starts[pos], self.counts[pos] = starts, counts
        self.order = order

    def rows_for(self, picks: np.ndarray) -> np.ndarray:
        """Row indices for cluster positions ``picks`` (with repetition)."""
        counts = self.counts[picks]
        starts = self.starts[picks]
        total = int(counts.sum())
        offsets = np.repeat(np.cumsum(counts) - counts, counts)
        within = np.arange(total) - offsets
        return self.order[np.repeat(starts, counts) + within]

    def position(self, ids: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.clusters, ids)


def bootstrap(
    stat: Callable[[np.ndarray], dict[str, float]],
    n_clusters: int,
    reps: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """``stat(cluster_positions) -> {name: value}``, evaluated on ``reps`` resamples."""
    g = np.random.default_rng(seed)
    out: dict[str, list[float]] = {}
    for _ in range(reps):
        picks = g.integers(0, n_clusters, size=n_clusters)
        for k, v in stat(picks).items():
            out.setdefault(k, []).append(v)
    return {k: np.asarray(v) for k, v in out.items()}


def percentile_ci(draws: np.ndarray, level: float) -> tuple[float, float]:
    a = (1 - level) / 2
    d = draws[np.isfinite(draws)]
    if d.size < 2:
        return (float("nan"), float("nan"))
    return float(np.quantile(d, a)), float(np.quantile(d, 1 - a))
