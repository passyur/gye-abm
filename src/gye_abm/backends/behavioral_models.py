"""Behavioral models: fitting (used by ``fit/``) and versioned model files (loaded by the sim).

Three components, each in an MNL form (primary) and a gradient-boosted-tree form
(a flexibility check):

* **mitigation**: utility of taking each available action relative to doing
  nothing. Fit as a pooled binary logit on survey rows (person x action x year).
  In the simulation an agent takes at most one action a year, so the same
  utilities become an MNL over ``{no_action} + available actions``.
* **event**: MNL over the event alternatives with availability (the action mask
  each respondent was shown); wait-and-see is the reference.
* **delay**: log stated delay, linear with Gaussian residuals (log-normal delay).

If the survey asked, two more binary logits (no tree form): **insurance** (buy at this
price?) and **moving** (leave the area because of this?).

Model files are a directory: ``manifest.json`` (renderer version, training data
summary, file hashes), ``mnl.json`` and ``gbt.pkl``. The simulation only loads
them; :func:`fit_models` is called from ``fit/fit_behavioral.py``.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import platform
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import logsumexp

from gye_abm.render.features import (
    COMPATIBLE_FINGERPRINTS,
    EVENT_ALTS,
    EVENT_FEATURES,
    MIT_FEATURES,
    RENDERER_VERSION,
    WAITED,
    event_from_survey,
    mitigation_from_survey,
    renderer_fingerprint,
    row_weights,
    usable_mit_features,
)
from gye_abm.render.yearly import (
    INSURANCE_TABLE,
    MOVING_TABLE,
    insurance_from_survey,
    moving_from_survey,
)

FORMAT_VERSION = 1
MNL_FILE, GBT_FILE, MANIFEST_FILE = "mnl.json", "gbt.pkl", "manifest.json"
_GBT_SMALL_BATCH = 2048
_CACHE_LIMIT = 16
_GBT_CACHE: dict[str, GBT] = {}
_MNL_CACHE: dict[str, tuple[MNL, MNL, Linear, MNL | None, MNL | None]] = {}


def _gbt_raw_predict(est: Any, X_no_const: np.ndarray) -> np.ndarray | None:
    """Single-threaded fast path for small-batch HistGradientBoosting inference.

    Calls scikit-learn's private ``_raw_predict``: the public ``predict`` starts a thread
    pool on every call, which costs more than a small batch. Returns None, so the caller
    uses the public API instead, for a large batch or if a scikit-learn release changes
    the private call. ``tests/test_behavioral.py`` checks that the fast path is taken and
    agrees with the public API."""
    if X_no_const.shape[0] >= _GBT_SMALL_BATCH:
        return None
    fn = getattr(est, "_raw_predict", None)
    if fn is None:
        return None
    try:
        return np.asarray(fn(np.ascontiguousarray(X_no_const, dtype=np.float64), n_threads=1))
    except TypeError:  # signature changed
        return None


def _gbt_proba(est: Any, X_no_const: np.ndarray) -> np.ndarray:
    """``est.predict_proba``, through the fast path where it works."""
    raw = _gbt_raw_predict(est, X_no_const)
    loss = getattr(est, "_loss", None)
    if raw is not None and loss is not None:
        try:
            return np.asarray(loss.predict_proba(raw))
        except (AttributeError, TypeError):
            pass
    return np.asarray(est.predict_proba(X_no_const))


# ------------------------------------------------------------------------ MNL


@dataclass
class MNL:
    """Multinomial logit with availability. ``coef[j]`` is alternative ``j+1``'s
    coefficient row; alternative 0 is the reference (utility 0)."""

    features: tuple[str, ...]
    alts: tuple[str, ...]
    coef: np.ndarray  # (J-1, K)
    se: np.ndarray  # (J-1, K), cluster-robust
    loglik: float = float("nan")
    n_obs: int = 0
    converged: bool = True
    cov: np.ndarray | None = None  # ((J-1)K, (J-1)K), row-major over coef

    def contrast(self, weights: dict[tuple[str, str], float]) -> tuple[float, float]:
        """Estimate and SE of sum w * coef[alt, feature] (uses the full covariance)."""
        w = np.zeros(self.coef.size)
        K = len(self.features)
        for (alt, feat), x in weights.items():
            w[(self.alts.index(alt) - 1) * K + self.features.index(feat)] += x
        est = float(w @ self.coef.ravel())
        if self.cov is None:
            return est, float("nan")
        return est, float(np.sqrt(max(w @ self.cov @ w, 0.0)))

    def utilities(self, X: np.ndarray) -> np.ndarray:
        """(n, J) utilities, reference column 0."""
        X = np.atleast_2d(X)
        return np.concatenate([np.zeros((X.shape[0], 1)), X @ self.coef.T], axis=1)

    def get(self, alt: str, feature: str) -> tuple[float, float]:
        j = self.alts.index(alt) - 1
        k = self.features.index(feature)
        return float(self.coef[j, k]), float(self.se[j, k])

    def to_json(self) -> dict[str, Any]:
        return {
            "features": list(self.features),
            "alts": list(self.alts),
            "coef": self.coef.tolist(),
            "se": self.se.tolist(),
            "loglik": self.loglik,
            "n_obs": self.n_obs,
            "converged": self.converged,
            "cov": None if self.cov is None else self.cov.tolist(),
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> MNL:
        return cls(
            tuple(d["features"]),
            tuple(d["alts"]),
            np.asarray(d["coef"], dtype=float),
            np.asarray(d["se"], dtype=float),
            d["loglik"],
            d["n_obs"],
            d["converged"],
            None if d.get("cov") is None else np.asarray(d["cov"], dtype=float),
        )


def _probs(V: np.ndarray, avail: np.ndarray) -> np.ndarray:
    V = np.where(avail, V, -np.inf)
    return np.exp(V - logsumexp(V, axis=1, keepdims=True))


def fit_mnl(
    X: np.ndarray,
    y: np.ndarray,
    avail: np.ndarray,
    ids: np.ndarray,
    features: tuple[str, ...],
    alts: tuple[str, ...],
    *,
    l2: float = 1e-3,
    w: np.ndarray | None = None,
) -> MNL:
    """Penalised ML (L2 on everything but the constants), cluster-robust SEs by respondent.
    ``w``: survey weight per row."""
    n, K = X.shape
    sw = np.ones(n) if w is None else w
    J = len(alts)
    if avail[np.arange(n), y].min() == 0:
        raise ValueError("a chosen alternative is unavailable")
    Y = np.zeros((n, J))
    Y[np.arange(n), y] = 1.0
    pen = np.full((J - 1, K), l2)
    pen[:, features.index("const")] = 0.0

    def nll(b: np.ndarray) -> tuple[float, np.ndarray]:
        B = b.reshape(J - 1, K)
        V = np.concatenate([np.zeros((n, 1)), X @ B.T], axis=1)
        V = np.where(avail, V, -np.inf)
        lse = logsumexp(V, axis=1)
        ll = float(np.sum((V[np.arange(n), y] - lse) * sw))
        P = np.exp(V - lse[:, None])
        G = ((Y - P)[:, 1:] * sw[:, None]).T @ X - pen * B
        return -(ll - 0.5 * float(np.sum(pen * B * B))), -G.ravel()

    res = minimize(
        nll, np.zeros((J - 1) * K), jac=True, method="L-BFGS-B", options={"maxiter": 2000}
    )
    B = res.x.reshape(J - 1, K)
    V = np.concatenate([np.zeros((n, 1)), X @ B.T], axis=1)
    P = _probs(V, avail)
    loglik = float(np.sum(np.log(np.maximum(P[np.arange(n), y], 1e-300)) * sw))

    # cluster-robust sandwich: H^-1 (sum_c s_c s_c') H^-1
    Pn = P[:, 1:]
    W = -np.einsum("ij,ik->ijk", Pn, Pn)
    W[:, np.arange(J - 1), np.arange(J - 1)] += Pn
    W *= sw[:, None, None]
    H = np.einsum("ijk,ia,ib->jakb", W, X, X).reshape((J - 1) * K, (J - 1) * K)
    H += np.diag(pen.ravel())
    S = np.einsum("ij,ia->ija", (Y - P)[:, 1:] * sw[:, None], X).reshape(n, -1)
    _, inv = np.unique(ids, return_inverse=True)
    Sc = np.zeros((inv.max() + 1, S.shape[1]))
    np.add.at(Sc, inv, S)
    Hinv = np.linalg.pinv(H)
    cov = Hinv @ (Sc.T @ Sc) @ Hinv
    se = np.sqrt(np.maximum(np.diag(cov), 0.0)).reshape(J - 1, K)
    return MNL(features, alts, B, se, loglik, n, bool(res.success), cov)


def fit_choice_logit(
    X: np.ndarray,
    y: np.ndarray,
    group: np.ndarray,
    ids: np.ndarray,
    features: tuple[str, ...],
    *,
    l2: float = 1e-3,
    w: np.ndarray | None = None,
) -> MNL:
    """Conditional logit for one-choice-per-group data (at most one row per group
    with ``y`` = 1) with an implicit outside option of utility 0 ("no action").

    The same utilities as the pooled binary logit, but the right likelihood when
    answers come from a backend that takes at most one action a year. Returned in
    the binary :class:`MNL` layout (alternatives ``not_taken`` / ``taken``).
    """
    n, K = X.shape
    _, gi = np.unique(group, return_inverse=True)
    G = gi.max() + 1
    sw = np.ones(n) if w is None else w  # one weight per respondent, so constant in a group
    gw = np.ones(G)
    gw[gi] = sw
    if np.bincount(gi, weights=y, minlength=G).max() > 1:
        raise ValueError("a group has more than one chosen row; use the binary logit")
    pen = np.full(K, l2)
    pen[features.index("const")] = 0.0

    def parts(b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        v = X @ b
        m = np.maximum(np.zeros(G), np.full(G, -np.inf))
        np.maximum.at(m, gi, v)
        e = np.exp(v - m[gi])
        den = np.exp(-m) + np.bincount(gi, weights=e, minlength=G)  # outside option: exp(0 - m)
        return v, e / den[gi], m + np.log(den)

    def nll(b: np.ndarray) -> tuple[float, np.ndarray]:
        v, p, lse = parts(b)
        ll = float(np.sum(v * y * sw) - np.sum(lse * gw))
        grad = X.T @ ((y - p) * sw) - pen * b
        return -(ll - 0.5 * float(np.sum(pen * b * b))), -grad

    res = minimize(nll, np.zeros(K), jac=True, method="L-BFGS-B", options={"maxiter": 2000})
    b = res.x
    v, p, lse = parts(b)
    # Hessian: sum_g [sum_r p_r x_r x_r' - (sum_r p_r x_r)(sum_r p_r x_r)']
    px = X * p[:, None]
    sg = np.zeros((G, K))
    np.add.at(sg, gi, px)
    H = X.T @ (px * sw[:, None]) - (sg * gw[:, None]).T @ sg + np.diag(pen)
    S = X * ((y - p) * sw)[:, None]
    _, ci = np.unique(ids, return_inverse=True)
    Sc = np.zeros((ci.max() + 1, K))
    np.add.at(Sc, ci, S)
    Hinv = np.linalg.pinv(H)
    cov = Hinv @ (Sc.T @ Sc) @ Hinv
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return MNL(
        features,
        ("not_taken", "taken"),
        b[None, :],
        se[None, :],
        float(np.sum(v * y * sw) - np.sum(lse * gw)),
        n,
        bool(res.success),
        cov,
    )


@dataclass
class Linear:
    """OLS on log delay; ``sigma`` is the residual SD (log-normal delay)."""

    features: tuple[str, ...]
    coef: np.ndarray
    se: np.ndarray
    sigma: float
    n_obs: int = 0

    def mean(self, X: np.ndarray) -> np.ndarray:
        return np.atleast_2d(X) @ self.coef

    def get(self, feature: str) -> tuple[float, float]:
        k = self.features.index(feature)
        return float(self.coef[k]), float(self.se[k])

    def to_json(self) -> dict[str, Any]:
        return {
            "features": list(self.features),
            "coef": self.coef.tolist(),
            "se": self.se.tolist(),
            "sigma": self.sigma,
            "n_obs": self.n_obs,
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Linear:
        return cls(
            tuple(d["features"]),
            np.asarray(d["coef"], dtype=float),
            np.asarray(d["se"], dtype=float),
            d["sigma"],
            d["n_obs"],
        )


def fit_linear(
    X: np.ndarray,
    y: np.ndarray,
    ids: np.ndarray,
    features: tuple[str, ...],
    cens: np.ndarray | None = None,
    w: np.ndarray | None = None,
) -> Linear:
    """OLS, or a right-censored (Tobit) fit when any row is censored."""
    if cens is not None and cens.any():
        from gye_abm.metrics.regression import fit_tobit, tobit_cluster_cov

        f = fit_tobit(X, y, cens, features, w=w)
        cov = tobit_cluster_cov(f.coef, X, y, cens, ids, w)
        se = np.sqrt(np.maximum(np.diag(cov), 0.0))
        return Linear(features, f.coef[:-1], se[:-1], float(np.exp(f.coef[-1])), len(y))
    if w is not None:  # weighted least squares: scale rows, then everything below is right
        X, y = X * np.sqrt(w)[:, None], y * np.sqrt(w)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    _, inv = np.unique(ids, return_inverse=True)
    Sc = np.zeros((inv.max() + 1, X.shape[1]))
    np.add.at(Sc, inv, X * r[:, None])
    XtXi = np.linalg.pinv(X.T @ X)
    cov = XtXi @ (Sc.T @ Sc) @ XtXi
    sigma = float(np.sqrt(np.sum(r * r) / max(len(y) - X.shape[1], 1)))
    return Linear(features, b, np.sqrt(np.maximum(np.diag(cov), 0.0)), sigma, len(y))


# ------------------------------------------------------------------------ GBT


@dataclass
class GBT:
    """scikit-learn histogram gradient boosting (LightGBM-style). Constant column dropped."""

    mit: Any  # HistGradientBoostingClassifier, P(taken)
    event: Any  # HistGradientBoostingClassifier over EVENT_ALTS indices
    delay: Any  # HistGradientBoostingRegressor on log delay
    delay_sigma: float
    event_classes: tuple[int, ...]

    def mit_utilities(self, X: np.ndarray) -> np.ndarray:
        p = np.clip(_gbt_proba(self.mit, np.atleast_2d(X)[:, 1:])[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def event_utilities(self, X: np.ndarray) -> np.ndarray:
        """(n, J) log-probabilities over EVENT_ALTS (unseen classes get -inf)."""
        P = _gbt_proba(self.event, np.atleast_2d(X)[:, 1:])
        out = np.full((P.shape[0], len(EVENT_ALTS)), -np.inf)
        with np.errstate(divide="ignore"):
            out[:, list(self.event_classes)] = np.log(P)
        return out

    def delay_mean(self, X: np.ndarray) -> np.ndarray:
        X1 = np.atleast_2d(X)[:, 1:]
        raw = _gbt_raw_predict(self.delay, X1)
        if raw is not None:
            return np.asarray(raw).ravel()
        return np.asarray(self.delay.predict(X1))


def _weighted_sd(x: np.ndarray, w: np.ndarray) -> float:
    m = np.average(x, weights=w)
    return float(np.sqrt(np.average((x - m) ** 2, weights=w)))


def fit_gbt(
    Xm: np.ndarray,
    ym: np.ndarray,
    Xe: np.ndarray,
    ye: np.ndarray,
    Xd: np.ndarray,
    yd: np.ndarray,
    seed: int,
    weights: tuple[np.ndarray | None, ...] = (None, None, None),
) -> GBT:
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    kw: dict[str, Any] = {
        "max_iter": 300,
        "learning_rate": 0.08,
        "max_leaf_nodes": 15,
        "early_stopping": True,
        "validation_fraction": 0.15,
        "random_state": seed,
    }
    wm, we, wd = weights
    mit = HistGradientBoostingClassifier(**kw).fit(Xm[:, 1:], ym, sample_weight=wm)
    # a small survey may have choices too rare to hold some out for early stopping
    rare = np.unique(ye, return_counts=True)[1].min() < 10
    ekw = {**kw, "early_stopping": False, "max_iter": 50} if rare else kw
    event = HistGradientBoostingClassifier(**ekw).fit(Xe[:, 1:], ye, sample_weight=we)
    delay = HistGradientBoostingRegressor(**kw).fit(Xd[:, 1:], yd, sample_weight=wd)
    resid = yd - delay.predict(Xd[:, 1:])
    sigma = float(np.std(resid)) if wd is None else _weighted_sd(resid, wd)
    return GBT(mit, event, delay, sigma, tuple(int(c) for c in event.classes_))


# --------------------------------------------------------------------- bundle


@dataclass
class BehavioralModels:
    mit: MNL
    event: MNL
    delay: Linear
    gbt: GBT | None
    meta: dict[str, Any] = field(default_factory=dict)
    insurance: MNL | None = None  # None: the survey did not ask
    moving: MNL | None = None

    @property
    def version(self) -> str:
        return str(self.meta.get("model_version", "unsaved"))

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        mnl = {
            "mit": self.mit.to_json(),
            "event": self.event.to_json(),
            "delay": self.delay.to_json(),
        }
        for name, m in (("insurance", self.insurance), ("moving", self.moving)):
            if m is not None:
                mnl[name] = m.to_json()
        (directory / MNL_FILE).write_text(json.dumps(mnl, indent=1) + "\n")
        files = [MNL_FILE]
        if self.gbt is not None:
            (directory / GBT_FILE).write_bytes(pickle.dumps(self.gbt, protocol=5))
            files.append(GBT_FILE)
        hashes = {f: hashlib.sha256((directory / f).read_bytes()).hexdigest() for f in files}
        self.meta = {
            **self.meta,
            "format_version": FORMAT_VERSION,
            "renderer_version": RENDERER_VERSION,
            "renderer_fingerprint": renderer_fingerprint(),
            "files": hashes,
            "model_version": hashlib.sha256(hashes[MNL_FILE].encode()).hexdigest()[:12],
        }
        (directory / MANIFEST_FILE).write_text(json.dumps(self.meta, indent=2, default=str) + "\n")
        return directory

    @classmethod
    def load(cls, directory: Path, *, need_gbt: bool = False) -> BehavioralModels:
        directory = Path(directory)
        man_path = directory / MANIFEST_FILE
        if not man_path.exists():
            raise FileNotFoundError(
                f"no behavioral model at {directory}; fit one with `make fit` "
                "(uv run python fit/fit_behavioral.py)"
            )
        meta = json.loads(man_path.read_text())
        if meta.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"model format {meta.get('format_version')} != {FORMAT_VERSION}")
        if meta.get("renderer_fingerprint") not in (
            renderer_fingerprint(),
            *COMPATIBLE_FINGERPRINTS,
        ):
            raise ValueError(
                f"model was fit with renderer {meta.get('renderer_version')} "
                f"({meta.get('renderer_fingerprint')}); this code renders "
                f"{RENDERER_VERSION} ({renderer_fingerprint()}). Refit the model."
            )
        raw_files: dict[str, bytes] = {}
        for f, h in meta["files"].items():
            blob = (directory / f).read_bytes()
            if hashlib.sha256(blob).hexdigest() != h:
                raise ValueError(f"{directory / f} does not match the hash in its manifest")
            raw_files[f] = blob
        mnl_hash = meta["files"][MNL_FILE]
        cached_mnl = _MNL_CACHE.get(mnl_hash)
        if cached_mnl is None:
            d = json.loads(raw_files[MNL_FILE].decode())
            mit = MNL.from_json(d["mit"])
            ev = MNL.from_json(d["event"])
            delay = Linear.from_json(d["delay"])
            ins = MNL.from_json(d["insurance"]) if "insurance" in d else None
            mov = MNL.from_json(d["moving"]) if "moving" in d else None
            for obj in (mit, ev, ins, mov):
                if obj is not None:
                    obj.coef.flags.writeable = False
                    obj.se.flags.writeable = False
                    if obj.cov is not None:
                        obj.cov.flags.writeable = False
            delay.coef.flags.writeable = False
            delay.se.flags.writeable = False
            cached_mnl = (mit, ev, delay, ins, mov)
            if len(_MNL_CACHE) >= _CACHE_LIMIT:
                _MNL_CACHE.clear()
            _MNL_CACHE[mnl_hash] = cached_mnl
        mit, ev, delay, ins, mov = cached_mnl
        gbt = None
        if need_gbt:
            if GBT_FILE not in meta["files"]:
                raise ValueError(f"{directory} has no GBT model")
            gbt_hash = meta["files"][GBT_FILE]
            gbt = _GBT_CACHE.get(gbt_hash)
            if gbt is None:
                # only after the hash check above; these files are produced by fit/ locally
                gbt = pickle.loads(raw_files[GBT_FILE])
                if len(_GBT_CACHE) >= _CACHE_LIMIT:
                    _GBT_CACHE.clear()
                _GBT_CACHE[gbt_hash] = gbt
        return cls(mit, ev, delay, gbt, meta, ins, mov)


def _fit_yes_no(
    q: tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]],
    resp: pl.DataFrame,
    alts: tuple[str, str],
) -> MNL:
    X, y, ids, features = q
    ok = np.ones((len(y), 2), dtype=bool)
    return fit_mnl(X, y, ok, ids, features, alts, w=row_weights(resp, ids))


def fit_models(
    tables: dict[str, pl.DataFrame],
    income_by_band: list[float],
    *,
    seed: int = 0,
    gbt: bool = True,
    meta: dict[str, Any] | None = None,
    mitigation: str = "auto",
) -> BehavioralModels:
    """Fit every component on survey tables (the fit split only).

    ``mitigation``: ``binary`` (pooled logit, for surveys where several actions can
    be reported in one year), ``choice`` (conditional logit, for at most one a
    year, as backends answer), or ``auto`` (choose from the data).
    """
    Xm, ym, idm, _, yrm = mitigation_from_survey(tables, income_by_band)
    asked = usable_mit_features(tables)
    # ascontiguousarray: same memory layout, so a refit gives the same bytes as before
    Xm = np.ascontiguousarray(Xm[:, [MIT_FEATURES.index(f) for f in asked]])
    wm = row_weights(tables["respondents"], idm)
    # one number per respondent-year (real surveys have years like 2024 and any ids)
    _, groups = np.unique(np.column_stack([idm, yrm]), axis=0, return_inverse=True)
    if mitigation == "auto":
        _, gi = np.unique(groups, return_inverse=True)
        mitigation = "choice" if np.bincount(gi, weights=ym).max() <= 1 else "binary"
    if mitigation == "choice":
        mit = fit_choice_logit(Xm, ym, groups, idm, asked, w=wm)
    else:
        mit = fit_mnl(
            Xm,
            ym.astype(int),
            np.ones((len(ym), 2), dtype=bool),
            idm,
            asked,
            ("not_taken", "taken"),
            w=wm,
        )
    Xe, ye, avail, logd, ide, cens = event_from_survey(tables)
    we = row_weights(tables["respondents"], ide)
    event = fit_mnl(Xe, ye, avail, ide, EVENT_FEATURES, tuple(str(a) for a in EVENT_ALTS), w=we)
    # wait-and-see delay: only respondents whose first choice was to wait or prepare
    ok = np.isfinite(logd) & WAITED[ye]
    wd = None if we is None else we[ok]
    delay = fit_linear(Xe[ok], logd[ok], ide[ok], EVENT_FEATURES, cens[ok], wd)
    g = fit_gbt(Xm, ym, Xe, ye, Xe[ok], logd[ok], seed, (wm, we, wd)) if gbt else None
    resp = tables["respondents"]
    insurance = moving = None
    if INSURANCE_TABLE in tables:
        insurance = _fit_yes_no(
            insurance_from_survey(tables, income_by_band), resp, ("no_insure", "insure")
        )
    if MOVING_TABLE in tables:
        moving = _fit_yes_no(moving_from_survey(tables), resp, ("stay", "move"))
    info = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_respondents": int(tables["respondents"].height),
        "n_mitigation_rows": len(ym),
        "n_vignettes": len(ye),
        "n_delay_rows": int(ok.sum()),
        "mitigation_likelihood": mitigation,
        "weighted": wm is not None,
        "packages": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "polars")},
        "python": platform.python_version(),
        **(meta or {}),
    }
    return BehavioralModels(mit, event, delay, g, info, insurance, moving)
