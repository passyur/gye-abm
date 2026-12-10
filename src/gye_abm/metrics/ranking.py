"""RQ3: do policies rank the same whichever backend drives the agents?

Input is a grid's ``outcomes`` table. The unit of replication is the **seed**: one
seed gives every policy and backend the same landscapes, people and fires, so all
comparisons are paired and the bootstrap resamples whole seeds.

* **Effect** of a policy under a backend: the change in an outcome against that
  backend's own baseline, as a percentage of that baseline, worked out in each world
  (template x weather) and then averaged over worlds with equal weight.
* **Ranking**: policies ordered by effect. Agreement between two backends is
  Kendall's tau-b over the policies.
* **Reliability**: tau between two halves of the *same* backend's seeds. Two backends
  cannot be expected to agree better than a backend agrees with itself.
* **Reversal**: a policy pair that two backends order oppositely, each with a
  confidence interval that excludes zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import polars as pl
from scipy.stats import kendalltau

PRIMARY = "social_cost_per_household_year"
BASELINE = "baseline"


@dataclass
class EffectCube:
    """``cost[b, p, w, s]``: the outcome by backend, policy (0 = baseline), world, seed."""

    cost: np.ndarray
    backends: list[str]
    policies: list[str]  # without baseline
    worlds: list[str]
    seeds: list[int]
    metric: str
    _w: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        if np.isnan(self.cost).any():
            raise ValueError("the grid has missing cells: finish it before ranking policies")
        self._w = np.arange(len(self.worlds))

    def effects(
        self, seeds: np.ndarray | None = None, worlds: np.ndarray | None = None
    ) -> np.ndarray:
        """(backend, policy) mean % change against baseline (negative = cheaper)."""
        c = self.cost if worlds is None else self.cost[:, :, worlds]
        c = c if seeds is None else c[..., seeds]
        m = c.mean(axis=-1)  # (b, p, w)
        base = m[:, :1]
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = 100.0 * (m[:, 1:] - base) / np.abs(base)
        return np.asarray(rel.mean(axis=-1))

    def boot(self, n: int = 2000, seed: int = 0, worlds: np.ndarray | None = None) -> np.ndarray:
        """(n, backend, policy) effects with seeds resampled."""
        g = np.random.default_rng(seed)
        S = len(self.seeds)
        return np.stack([self.effects(g.integers(0, S, S), worlds) for _ in range(n)])


def cube(df: pl.DataFrame, metric: str = PRIMARY, backends: list[str] | None = None) -> EffectCube:
    if "variant" in df.columns and df["variant"].n_unique() > 1:
        raise ValueError("one variant at a time")
    df = df.with_columns((pl.col("template") + "__" + pl.col("weather")).alias("world"))
    bs = backends or df["backend"].unique(maintain_order=True).to_list()
    ps = [p for p in df["policy"].unique(maintain_order=True).to_list() if p != BASELINE]
    ws = df["world"].unique(maintain_order=True).to_list()
    ss = sorted(df["seed"].unique().to_list())
    ix = [{k: i for i, k in enumerate(v)} for v in (bs, [BASELINE, *ps], ws, ss)]
    out = np.full([len(i) for i in ix], np.nan)
    d = df.filter(pl.col("backend").is_in(bs))
    for b, p, w, s, v in d.select("backend", "policy", "world", "seed", metric).iter_rows():
        if v is not None:
            out[ix[0][b], ix[1][p], ix[2][w], ix[3][s]] = v
    return EffectCube(out, bs, ps, ws, ss, metric)


def tau(x: np.ndarray, y: np.ndarray) -> float:
    t = kendalltau(x, y).statistic
    return float(t) if np.isfinite(t) else 0.0


def ci(x: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = 100 * (1 - level) / 2
    lo, hi = np.percentile(x, [a, 100 - a])
    return float(lo), float(hi)


def effect_table(c: EffectCube, boot: np.ndarray) -> pl.DataFrame:
    e = c.effects()
    rank = np.argsort(np.argsort(e, axis=1), axis=1) + 1  # 1 = lowest cost
    best = np.eye(len(c.policies))[boot.argmin(axis=2)].mean(axis=0)
    rows = []
    for i, b in enumerate(c.backends):
        for j, p in enumerate(c.policies):
            lo, hi = ci(boot[:, i, j])
            rows.append(
                {
                    "metric": c.metric,
                    "backend": b,
                    "policy": p,
                    "effect_pct": float(e[i, j]),
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "rank": int(rank[i, j]),
                    "p_best": float(best[i, j]),
                    "n_seeds": len(c.seeds),
                }
            )
    return pl.DataFrame(rows)


def tau_table(c: EffectCube, boot: np.ndarray, *, splits: int = 200) -> pl.DataFrame:
    """Kendall's tau for every backend pair, with the best tau their noise allows."""
    e = c.effects()
    rel = reliability(c, splits=splits)
    rows = []
    for i, j in combinations(range(len(c.backends)), 2):
        b = np.array([tau(x[i], x[j]) for x in boot])
        lo, hi = ci(b)
        rows.append(
            {
                "metric": c.metric,
                "a": c.backends[i],
                "b": c.backends[j],
                "tau": tau(e[i], e[j]),
                "ci_lo": lo,
                "ci_hi": hi,
                "same_best_policy": bool(e[i].argmin() == e[j].argmin()),
                "reliability_a": rel[i],
                "reliability_b": rel[j],
            }
        )
    return pl.DataFrame(rows)


def reliability(c: EffectCube, *, splits: int = 200, seed: int = 1) -> list[float]:
    """Mean tau between random halves of one backend's seeds (conservative: half the data)."""
    g = np.random.default_rng(seed)
    S = len(c.seeds)
    acc = np.zeros(len(c.backends))
    for _ in range(splits):
        p = g.permutation(S)
        x, y = c.effects(p[: S // 2]), c.effects(p[S // 2 :])
        acc += [tau(x[i], y[i]) for i in range(len(c.backends))]
    return [float(v) for v in acc / splits]


def reversals(c: EffectCube, boot: np.ndarray, level: float = 0.95) -> pl.DataFrame:
    """Every policy pair x backend pair: do the two backends order the policies the same?

    ``confirmed``: opposite signs, both intervals exclude zero. ``agree``: same sign,
    both exclude zero. ``unresolved``: at least one interval includes zero."""
    e = c.effects()
    rows = []
    for p, q in combinations(range(len(c.policies)), 2):
        d = e[:, p] - e[:, q]
        bounds = [ci(boot[:, i, p] - boot[:, i, q], level) for i in range(len(c.backends))]
        for i, j in combinations(range(len(c.backends)), 2):
            clear = all(lo > 0 or hi < 0 for lo, hi in (bounds[i], bounds[j]))
            status = "unresolved" if not clear else ("agree" if d[i] * d[j] > 0 else "confirmed")
            rows.append(
                {
                    "metric": c.metric,
                    "policy_1": c.policies[p],
                    "policy_2": c.policies[q],
                    "a": c.backends[i],
                    "b": c.backends[j],
                    "diff_a": float(d[i]),
                    "a_lo": bounds[i][0],
                    "a_hi": bounds[i][1],
                    "diff_b": float(d[j]),
                    "b_lo": bounds[j][0],
                    "b_hi": bounds[j][1],
                    "status": status,
                }
            )
    return pl.DataFrame(rows)
