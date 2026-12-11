"""Made-up answers to the optional survey questions: buying insurance, moving, alert reach.

NOT from people, and not part of the synthetic truth behind any experiment. They show the
format (``fit/example_survey.py``) and let tests check that fitting recovers known effects.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from gye_abm.config import Config
from gye_abm.truth.data import SurveyData

# log-odds; names as in render/yearly.py
INSURANCE_COEF = {
    "const": 0.8,
    "has_it": 1.5,
    "rp_c": 0.5,
    "exp": 0.4,
    "renter": -0.8,
    "second_home": 0.3,
    "premium_share": -25.0,
}
MOVING_COEF = {
    "const": -4.0,
    "fire_nearby": 1.0,
    "home_lost": 2.8,
    "rp_c": 0.4,
    "exp": -0.3,
    "renter": 0.7,
}
ALERT_REACH = {"own": 0.6, "rent": 0.5, "second_home": 0.4, "visitor": 0.2}
SITUATIONS = ("none", "fire_nearby", "home_lost")


def add_made_up_extras(data: SurveyData, cfg: Config, seed: int = 0, per_person: int = 3) -> None:
    """Add both optional tables and the alert question to ``data``, in place."""
    g = np.random.default_rng(np.random.SeedSequence(entropy=seed, spawn_key=(77,)))
    income = cfg.costs.income_by_band
    buy, move, got = [], [], []
    for r in data.respondents.iter_rows(named=True):
        t = r["tenure"]
        # a third have never been in a warned area
        got.append(None if g.random() < 1 / 3 else bool(g.random() < ALERT_REACH[t]))
        if t == "visitor":
            continue
        who = {
            "const": 1.0,
            "has_it": float(r["insured"]),
            "rp_c": r["risk_perception_1to5"] - 3.0,
            "exp": float(r["prior_fire_exp"]),
            "renter": float(t == "rent"),
            "second_home": float(t == "second_home"),
        }
        for q in range(per_person):
            price = float(g.integers(2, 60) * 100)
            x = who | {"premium_share": price / income[r["income_band"] - 1]}
            u = sum(b * x[k] for k, b in INSURANCE_COEF.items())
            buy.append((r["id"], q, price, bool(g.random() < 1 / (1 + np.exp(-u)))))
        if t == "second_home":
            continue
        for q, s in enumerate(SITUATIONS):
            x = who | {k: float(s == k) for k in ("fire_nearby", "home_lost")}
            u = sum(b * x[k] for k, b in MOVING_COEF.items())
            move.append((r["id"], q, s, bool(g.random() < 1 / (1 + np.exp(-u)))))
    data.tables["respondents"] = data.respondents.with_columns(
        pl.Series("alert_reached", got, dtype=pl.Boolean)
    )
    data.tables["insurance_choices"] = pl.DataFrame(
        buy, schema=["id", "question_id", "premium_usd", "buy"], orient="row"
    )
    data.tables["moving_choices"] = pl.DataFrame(
        move, schema=["id", "question_id", "situation", "move"], orient="row"
    )
