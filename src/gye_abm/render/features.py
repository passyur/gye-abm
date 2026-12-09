"""Feature renderer: survey rows and simulation observations -> the same feature vectors.

The behavioral backend is fit on survey tables and applied to :class:`Observation`
objects. Both paths go through this module, so a feature cannot mean one thing
at fit time and another in the simulation. Any change here is a change to the
experiment: bump :data:`RENDERER_VERSION` (fitted models record the version they
were fit with and refuse to load under a different one).

Mitigation (one row per available action; ``go_bag`` is the reference action)::

    const, act_ds_basic, act_ds_full, act_harden, act_ask_landlord,
    rp_c, exp, renter, second_home, neighbors, cost_share, cost_share_x_subsidy

Event (one row per situation)::

    const, warn_ready, warn_set, warn_go, cue_smoke, cue_flames, neighbors,
    exp, tourist, renter, second_home, rp_c, mobility

``cost_share`` is the gross price over income; ``cost_share_x_subsidy`` times the
subsidy share that applies to that action, so the subsidy offset is learned as
an interaction, as in the survey design.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
import polars as pl

from gye_abm.agents.actions import (
    Action,
    ActionMask,
    DecisionKind,
    MaskState,
    WarningLevel,
    build_mask,
)
from gye_abm.agents.observation import Observation
from gye_abm.policy.levers import SUBSIDISED

RENDERER_VERSION = "features-v1"

TYPE_TO_TENURE = {
    "homeowner": "own",
    "renter": "rent",
    "second_home": "second_home",
    "tourist": "visitor",
}
TENURE_TO_TYPE = {v: k for k, v in TYPE_TO_TENURE.items()}
WARN_NAME = {
    WarningLevel.NONE: "none",
    WarningLevel.READY: "ready",
    WarningLevel.SET: "set",
    WarningLevel.GO: "go",
}
WARN_LEVEL = {v: k for k, v in WARN_NAME.items()}

MIT_ACTION_DUMMIES = (Action.DS_BASIC, Action.DS_FULL, Action.HARDEN, Action.ASK_LANDLORD)
MIT_FEATURES: tuple[str, ...] = (
    "const",
    *(f"act_{a}" for a in MIT_ACTION_DUMMIES),
    "rp_c",
    "exp",
    "renter",
    "second_home",
    "neighbors",
    "cost_share",
    "cost_share_x_subsidy",
)
EVENT_FEATURES: tuple[str, ...] = (
    "const",
    "warn_ready",
    "warn_set",
    "warn_go",
    "cue_smoke",
    "cue_flames",
    "neighbors",
    "exp",
    "tourist",
    "renter",
    "second_home",
    "rp_c",
    "mobility",
)
# Event alternatives in a fixed order; wait_and_see (index 0) is the MNL reference.
EVENT_ALTS: tuple[Action, ...] = (
    Action.WAIT_AND_SEE,
    Action.PREPARE,
    Action.EVACUATE_OFFICIAL,
    Action.EVACUATE_OWN,
    Action.DEFEND,
    Action.SHELTER_IN_PLACE,
    Action.LEAVE_EARLY,
)
ALT_INDEX = {a: i for i, a in enumerate(EVENT_ALTS)}
# First choices after which the stated (wait-and-see) delay is defined: waiting,
# not leaving at once and not staying to defend or shelter.
WAITED = np.array([a in (Action.WAIT_AND_SEE, Action.PREPARE) for a in EVENT_ALTS])


def renderer_fingerprint() -> str:
    text = "|".join([RENDERER_VERSION, *MIT_FEATURES, "#", *EVENT_FEATURES, "#", *EVENT_ALTS])
    return hashlib.sha256(text.encode()).hexdigest()[:12]


# --------------------------------------------------------------------- person


def _person(
    tenure: str, risk_perception: float, prior_fire_exp: bool, mobility_limit: bool
) -> dict[str, float]:
    return {
        "rp_c": float(risk_perception) - 3.0,
        "exp": float(prior_fire_exp),
        "renter": float(tenure == "rent"),
        "second_home": float(tenure == "second_home"),
        "tourist": float(tenure == "visitor"),
        "mobility": float(mobility_limit),
    }


def _person_of_obs(o: Observation) -> dict[str, float]:
    p = o.profile
    return _person(
        TYPE_TO_TENURE[p.agent_type], p.risk_perception, p.prior_fire_exp, p.mobility_limit
    )


def _people(resp: pl.DataFrame) -> pl.DataFrame:
    return resp.select(
        "id",
        "tenure",
        (pl.col("risk_perception_1to5").cast(pl.Float64) - 3).alias("rp_c"),
        pl.col("prior_fire_exp").cast(pl.Float64).alias("exp"),
        (pl.col("tenure") == "rent").cast(pl.Float64).alias("renter"),
        (pl.col("tenure") == "second_home").cast(pl.Float64).alias("second_home"),
        (pl.col("tenure") == "visitor").cast(pl.Float64).alias("tourist"),
        pl.col("mobility_limit").cast(pl.Float64).alias("mobility"),
        pl.col("income_band"),
    )


# ----------------------------------------------------------------- mitigation


def _mit_row(
    person: dict[str, float], action: str, neighbors: float, cost_share: float, subsidy: float
) -> list[float]:
    return [
        1.0,
        *(float(action == str(a)) for a in MIT_ACTION_DUMMIES),
        person["rp_c"],
        person["exp"],
        person["renter"],
        person["second_home"],
        neighbors,
        cost_share,
        cost_share * subsidy,
    ]


def mitigation_from_survey(
    tables: dict[str, pl.DataFrame], income_by_band: Sequence[float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray]:
    """(X, taken, respondent ids, action names, years) from survey tables.

    Needs the optional context columns (neighbors, subsidy, cost); a survey
    without them cannot train this model.
    """
    m = tables["mitigation_actions"]
    for c in ("neighbors_mitigated_pct", "subsidy_pct", "cost_usd"):
        if c not in m.columns or m[c].null_count():
            raise ValueError(f"mitigation_actions needs a complete {c!r} column to fit on")
    m = m.join(_people(tables["respondents"]), on="id", how="inner")
    income = np.asarray(income_by_band, dtype=float)[m["income_band"].to_numpy() - 1]
    cs = m["cost_usd"].to_numpy().astype(float) / income
    sub = m["subsidy_pct"].to_numpy().astype(float) / 100.0
    nb = m["neighbors_mitigated_pct"].to_numpy().astype(float) / 100.0
    acts = m["action"].to_list()
    cols = {c: m[c].to_numpy() for c in ("rp_c", "exp", "renter", "second_home")}
    X = np.empty((m.height, len(MIT_FEATURES)))
    for i, a in enumerate(acts):
        person = {k: float(v[i]) for k, v in cols.items()}
        X[i] = _mit_row(person, a, nb[i], cs[i], sub[i])
    return X, m["taken"].cast(pl.Float64).to_numpy(), m["id"].to_numpy(), acts, m["year"].to_numpy()


def mitigation_from_obs(o: Observation, actions: Sequence[Action]) -> np.ndarray:
    """One feature row per candidate action (prices are net; gross them back up)."""
    person = _person_of_obs(o)
    pol = o.policy
    share = pol.subsidy_share if (pol is not None and pol.subsidy_eligible) else 0.0
    inc = max(o.income, 1.0)
    rows = []
    for a in actions:
        subsidised = a in SUBSIDISED and share > 0
        net = float(o.prices.get(str(a), 0.0))
        gross = net / (1.0 - share) if subsidised and share < 1 else net
        rows.append(
            _mit_row(
                person,
                str(a),
                o.share_neighbors_mitigated,
                gross / inc,
                share if subsidised else 0.0,
            )
        )
    return np.asarray(rows, dtype=float).reshape(len(rows), len(MIT_FEATURES))


# ---------------------------------------------------------------------- event


def _event_row(
    person: dict[str, float], warning: str, cues: str, neighbors_left: float
) -> list[float]:
    return [
        1.0,
        float(warning == "ready"),
        float(warning == "set"),
        float(warning == "go"),
        float(cues == "smoke"),
        float(cues == "flames"),
        neighbors_left,
        person["exp"],
        person["tourist"],
        person["renter"],
        person["second_home"],
        person["rp_c"],
        person["mobility"],
    ]


def cues_of(o: Observation) -> str:
    if o.flames_visible:
        return "flames"
    if o.smoke_visible:
        return "smoke"
    return "none"


def event_from_obs(o: Observation) -> np.ndarray:
    return np.asarray(
        _event_row(
            _person_of_obs(o), WARN_NAME[o.warning], cues_of(o), o.share_neighbors_evacuated
        ),
        dtype=float,
    )


def availability(mask: ActionMask) -> np.ndarray:
    """Boolean vector over :data:`EVENT_ALTS`."""
    return np.array([a in mask for a in EVENT_ALTS])


def event_from_survey(
    tables: dict[str, pl.DataFrame],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(X, chosen alt index, availability, log stated delay, ids, delay censored) from vignettes.

    Availability is the action mask for that tenure and warning, as respondents
    were shown it.
    """
    v = tables["vignettes"].join(_people(tables["respondents"]), on="id", how="inner")
    X = np.empty((v.height, len(EVENT_FEATURES)))
    avail = np.zeros((v.height, len(EVENT_ALTS)), dtype=bool)
    y = np.empty(v.height, dtype=int)
    masks: dict[tuple[str, str], np.ndarray] = {}
    for i, r in enumerate(v.iter_rows(named=True)):
        person = {
            k: float(r[k]) for k in ("rp_c", "exp", "renter", "second_home", "tourist", "mobility")
        }
        X[i] = _event_row(person, r["warning_level"], r["cues"], r["neighbors_left_pct"] / 100.0)
        key = (r["tenure"], r["warning_level"])
        if key not in masks:
            mask = build_mask(
                DecisionKind.EVENT,
                MaskState(TENURE_TO_TYPE[r["tenure"]], warning=WARN_LEVEL[r["warning_level"]]),
            )
            masks[key] = availability(mask)
        avail[i] = masks[key]
        y[i] = ALT_INDEX[Action(r["choice"])]
    d = (
        v["stated_delay_min"].to_numpy().astype(float)
        if "stated_delay_min" in v.columns
        else np.full(v.height, np.nan)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        logd = np.where(d > 0, np.log(d), np.nan)
    cens = (
        v["delay_censored"].fill_null(False).to_numpy()
        if "delay_censored" in v.columns
        else np.zeros(v.height, dtype=bool)
    )
    return X, y, avail, logd, v["id"].to_numpy(), cens
