"""Features for the two yearly choices a survey may ask about: buying insurance and moving.

Like :mod:`gye_abm.render.features`, one definition serves survey rows and simulation
observations. It is a separate module because both tables are optional: a model fitted
without them is unchanged, and the rule backend decides instead.

Insurance: ``const, has_it, rp_c, exp, renter, second_home, premium_share`` (premium over
income). Moving: ``const, fire_nearby, home_lost, rp_c, exp, renter``; the two situations
exclude each other, and losing the home counts as that even if the fire was also nearby.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl

from gye_abm.agents.observation import Observation

INSURANCE_TABLE, MOVING_TABLE = "insurance_choices", "moving_choices"
INSURANCE_FEATURES = ("const", "has_it", "rp_c", "exp", "renter", "second_home", "premium_share")
MOVING_FEATURES = ("const", "fire_nearby", "home_lost", "rp_c", "exp", "renter")


def _usable(
    X: np.ndarray, features: tuple[str, ...], everything: bool
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Drop what never varied: the survey cannot say what it does."""
    if everything:
        return X, features
    keep = [j for j, f in enumerate(features) if f == "const" or np.ptp(X[:, j]) > 0]
    return X[:, keep], tuple(features[j] for j in keep)


def _joined(tables: dict[str, pl.DataFrame], name: str) -> pl.DataFrame:
    people = tables["respondents"].select(
        "id", "tenure", "insured", "prior_fire_exp", "income_band", "risk_perception_1to5"
    )
    return tables[name].join(people, on="id", how="inner")


def _stack(*cols: np.ndarray) -> np.ndarray:
    return np.column_stack([np.asarray(c, dtype=float) for c in cols])


def insurance_from_survey(
    tables: dict[str, pl.DataFrame], income_by_band: Sequence[float], *, keep: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
    """(X, would buy, respondent ids, features). Only the features that varied, for fitting;
    ``keep`` gives all of them, for scoring a model fitted elsewhere."""
    t = _joined(tables, INSURANCE_TABLE)
    income = np.asarray(income_by_band, dtype=float)[t["income_band"].to_numpy() - 1]
    X = _stack(
        np.ones(t.height),
        t["insured"].to_numpy(),
        t["risk_perception_1to5"].to_numpy() - 3.0,
        t["prior_fire_exp"].to_numpy(),
        (t["tenure"] == "rent").to_numpy(),
        (t["tenure"] == "second_home").to_numpy(),
        t["premium_usd"].to_numpy() / income,
    )
    X, feats = _usable(X, INSURANCE_FEATURES, keep)
    return X, t["buy"].to_numpy().astype(int), t["id"].to_numpy(), feats


def moving_from_survey(
    tables: dict[str, pl.DataFrame], *, keep: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
    """(X, would move, respondent ids, features): the same ``keep`` as for insurance."""
    t = _joined(tables, MOVING_TABLE)
    X = _stack(
        np.ones(t.height),
        (t["situation"] == "fire_nearby").to_numpy(),
        (t["situation"] == "home_lost").to_numpy(),
        t["risk_perception_1to5"].to_numpy() - 3.0,
        t["prior_fire_exp"].to_numpy(),
        (t["tenure"] == "rent").to_numpy(),
    )
    X, feats = _usable(X, MOVING_FEATURES, keep)
    return X, t["move"].to_numpy().astype(int), t["id"].to_numpy(), feats


def insurance_from_obs(o: Observation, features: Sequence[str]) -> np.ndarray:
    p = o.profile
    x = {
        "const": 1.0,
        "has_it": float(o.insured),
        "rp_c": p.risk_perception - 3.0,
        "exp": float(p.prior_fire_exp),
        "renter": float(p.agent_type == "renter"),
        "second_home": float(p.agent_type == "second_home"),
        "premium_share": o.premium / max(o.income, 1.0),
    }
    return np.array([x[f] for f in features])


def moving_from_obs(o: Observation, features: Sequence[str]) -> np.ndarray:
    p = o.profile
    x = {
        "const": 1.0,
        "fire_nearby": float(not o.lost_home_this_year and o.fires_nearby(0) > 0),
        "home_lost": float(o.lost_home_this_year),
        "rp_c": p.risk_perception - 3.0,
        "exp": float(p.prior_fire_exp),
        "renter": float(p.agent_type == "renter"),
    }
    return np.array([x[f] for f in features])
