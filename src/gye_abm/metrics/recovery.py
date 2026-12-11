"""Validation metrics against the truth model (protocol step 3).

* :func:`sign_recovery`: do a fitted model's coefficients have the truth's signs?
  Works on the behavioral backend's own fit, and on a model re-fit to *any*
  backend's answers (effect recovery).
* :func:`distribution_match`: Jensen-Shannon divergence between action
  distributions (overall and per tenure) and Wasserstein distance between stated
  delays.

Synthetic ground truth: these test recovery of known patterns, not realism.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import polars as pl
from scipy.stats import wasserstein_distance

from gye_abm.backends.behavioral_models import BehavioralModels
from gye_abm.render.features import row_weights
from gye_abm.truth.schema import WAIT_CHOICES

Extract = Callable[[BehavioralModels], tuple[float, float]]


def _ev(alt: str, feat: str) -> Extract:
    return lambda m: m.event.contrast({(alt, feat): 1.0})


def _mit(feat: str) -> Extract:
    return lambda m: m.mit.get("taken", feat)


def _delay(feat: str) -> Extract:
    return lambda m: m.delay.get(feat)


# (truth group, truth coefficient, fitted quantity, description)
SIGN_MAP: list[tuple[str, str, Extract, str]] = [
    ("mitigation", "risk_perception", _mit("rp_c"), "mit rp_c"),
    ("mitigation", "prior_fire_exp", _mit("exp"), "mit exp"),
    ("mitigation", "renter", _mit("renter"), "mit renter"),
    ("mitigation", "second_home", _mit("second_home"), "mit second_home"),
    ("mitigation", "neighbors_mitigated", _mit("neighbors"), "mit neighbors"),
    ("mitigation", "cost_share", _mit("cost_share"), "mit cost_share"),
    ("mitigation", "cost_share_x_subsidy", _mit("cost_share_x_subsidy"), "mit cost x subsidy"),
    ("mitigation", "premium_saving", _mit("premium_saving"), "mit premium saving"),
    *[
        ("evacuation", k, _ev("evacuate_own", f), f"evacuate_own {f}")
        for k, f in [
            ("warn_ready", "warn_ready"),
            ("warn_set", "warn_set"),
            ("warn_go", "warn_go"),
            ("cue_smoke", "cue_smoke"),
            ("cue_flames", "cue_flames"),
            ("neighbors_left", "neighbors"),
            ("prior_fire_exp", "exp"),
            ("tourist", "tourist"),
            ("risk_perception", "rp_c"),
        ]
    ],
    # official is only available once warned, so its constant is identified only
    # together with a warning dummy: compare official vs own at a 'go' warning
    (
        "evacuation",
        "official_route",
        lambda m: m.event.contrast(
            {
                ("evacuate_official", "const"): 1.0,
                ("evacuate_official", "warn_go"): 1.0,
                ("evacuate_own", "const"): -1.0,
                ("evacuate_own", "warn_go"): -1.0,
            }
        ),
        "official - own at go",
    ),
    (
        "evacuation",
        "tourist_official_route",
        lambda m: m.event.contrast(
            {("evacuate_official", "tourist"): 1.0, ("evacuate_own", "tourist"): -1.0}
        ),
        "official - own: tourist",
    ),
    ("evacuation", "mobility_defend", _ev("defend", "mobility"), "defend mobility"),
    ("evacuation", "mobility_shelter", _ev("shelter_in_place", "mobility"), "shelter mobility"),
    *[
        ("delay", k, _delay(f), f"log delay {f}")
        for k, f in [
            ("warn_ready", "warn_ready"),
            ("warn_set", "warn_set"),
            ("warn_go", "warn_go"),
            ("cue_smoke", "cue_smoke"),
            ("cue_flames", "cue_flames"),
            ("neighbors_left", "neighbors"),
            ("prior_fire_exp", "exp"),
            ("tourist", "tourist"),
        ]
    ],
]


def sign_recovery(
    models: BehavioralModels, truth_coef: dict[str, dict[str, float]], z: float = 1.96
) -> pl.DataFrame:
    """One row per mapped coefficient. ``match``: same sign as the truth (truth
    coefficients equal to zero, i.e. facts switched off, are ``None``).
    ``significant``: the CI excludes zero."""
    rows = []
    for group, key, extract, label in SIGN_MAP:
        got = _estimate(models, extract)
        if got is None:  # the survey did not ask about it
            continue
        truth = float(truth_coef[group][key])
        est, se = got
        rows.append(
            {
                "group": group,
                "truth_coef": key,
                "fitted": label,
                "truth": truth,
                "estimate": est,
                "se": se,
                "match": None if truth == 0 else bool(np.sign(est) == np.sign(truth)),
                "significant": bool(np.isfinite(se) and abs(est) > z * se),
            }
        )
    return pl.DataFrame(rows)


def _estimate(models: BehavioralModels, extract: Extract) -> tuple[float, float] | None:
    try:
        return extract(models)
    except ValueError:  # tuple.index: this model has no such feature
        return None


def effect_agreement(
    backend: BehavioralModels, people: BehavioralModels, z: float = 1.96
) -> pl.DataFrame:
    """The same model fitted to a backend's answers and to real people's answers to the
    same questions. With real people nobody knows the true effects, so only those their
    own answers show clearly (``clear``: CI excludes zero) say anything about a backend."""
    rows = []
    for _, _, extract, label in SIGN_MAP:
        a, b = _estimate(people, extract), _estimate(backend, extract)
        if a is None or b is None:
            continue
        rows.append(
            {
                "effect": label,
                "people": a[0],
                "people_se": a[1],
                "backend": b[0],
                "backend_se": b[1],
                "clear": bool(a[1] > 0 and abs(a[0]) > z * a[1]),
                "same_sign": bool(np.sign(a[0]) == np.sign(b[0])),
            }
        )
    return pl.DataFrame(rows)


# ------------------------------------------------------------ distribution match


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits (0 = identical, 1 = disjoint)."""
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        nz = a > 0
        return float(np.sum(a[nz] * np.log2(a[nz] / b[nz])))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def _shares(df: pl.DataFrame, col: str, cats: list[str], weight: str | None = None) -> np.ndarray:
    n = pl.col(weight).sum() if weight else pl.len().cast(pl.Float64)
    counts = dict(df.group_by(col).agg(n.alias("n")).iter_rows())
    return np.array([float(counts.get(c, 0.0)) for c in cats])


def _yearly_outcome(tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Per respondent-year: the action(s) taken, 'none' if nothing. A year with k
    actions taken counts 1/k for each (the truth allows several, the sim one), times
    the respondent's survey weight."""
    m = tables["mitigation_actions"]
    taken = m.filter(pl.col("taken")).with_columns((1.0 / pl.len().over("id", "year")).alias("w"))
    years = m.select("id", "year").unique()
    none = years.join(taken.select("id", "year").unique(), on=["id", "year"], how="anti")
    out = pl.concat(
        [
            taken.select("id", "year", "action", "w"),
            none.with_columns(pl.lit("none").alias("action"), pl.lit(1.0).alias("w")),
        ]
    )
    y = out.join(_tenure_weight(tables), on="id")
    return y.with_columns((pl.col("w") * pl.col("sw")).alias("w"))


def _tenure_weight(tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Respondent id, tenure and survey weight ``sw`` (1 if the survey has none)."""
    r = tables["respondents"]
    w = row_weights(r, r["id"].to_numpy())
    sw = pl.lit(1.0) if w is None else pl.Series(w)
    return r.select("id", "tenure", sw.alias("sw"))


def _delays(v: pl.DataFrame, cap: float) -> tuple[np.ndarray, np.ndarray]:
    """Wait-and-see delays (capped) and their weights; rows with no stated delay are skipped."""
    d = v.filter(
        pl.col("choice").is_in(list(WAIT_CHOICES)) & pl.col("stated_delay_min").is_not_null()
    )
    return np.minimum(d["stated_delay_min"].to_numpy().astype(float), cap), d["sw"].to_numpy()


def distribution_match(
    backend: dict[str, pl.DataFrame],
    truth: dict[str, pl.DataFrame],
    delay_cap_min: float | None = None,
) -> pl.DataFrame:
    """``delay_cap_min``: censor both delay samples at the backend probe cap, so a
    backend is not penalised for delays it could not report. Delays compared are
    wait-and-see delays (first choice wait-and-see or prepare)."""
    rows: list[dict[str, object]] = []
    tb = backend["vignettes"].join(_tenure_weight(backend), on="id")
    tt = truth["vignettes"].join(_tenure_weight(truth), on="id")
    choices = sorted(set(tb["choice"].unique()) | set(tt["choice"].unique()))
    yb, yt = _yearly_outcome(backend), _yearly_outcome(truth)
    acts = sorted(set(yb["action"].unique()) | set(yt["action"].unique()))
    groups = [("all", None), *[(t, t) for t in ("own", "rent", "second_home", "visitor")]]
    for name, ten in groups:

        def sel(df: pl.DataFrame, ten: str | None = ten) -> pl.DataFrame:
            return df if ten is None else df.filter(pl.col("tenure") == ten)

        vb, vt = sel(tb), sel(tt)
        if vb.height and vt.height:
            rows.append(
                {
                    "metric": "jsd_event_choice",
                    "group": name,
                    "value": jsd(
                        _shares(vb, "choice", choices, "sw"), _shares(vt, "choice", choices, "sw")
                    ),
                }
            )
            cap = np.inf if delay_cap_min is None else delay_cap_min
            (db, wb), (dt, wt) = (_delays(df, cap) for df in (vb, vt))
            if len(db) and len(dt):
                rows.append(
                    {
                        "metric": "wasserstein_delay_min",
                        "group": name,
                        "value": wasserstein_distance(db, dt, wb, wt),
                    }
                )
        mb, mt = sel(yb), sel(yt)
        if mb.height and mt.height:
            rows.append(
                {
                    "metric": "jsd_mitigation_year",
                    "group": name,
                    "value": jsd(
                        _shares(mb, "action", acts, "w"), _shares(mt, "action", acts, "w")
                    ),
                }
            )
    return pl.DataFrame(rows)
