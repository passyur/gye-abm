"""Run outputs. Every run, whatever backend decided, writes the same tables:

* ``outcomes.parquet``   one row: the section 6 outcome table for the run
* ``yearly.parquet``     one row per year (adaptation, spending, reward)
* ``events.parquet``     one row per fire event (losses, life safety, traffic)
* ``agent_events.parquet`` one row per agent per event (delays, harm, equity)
* ``decisions.parquet``  decision log (see ``OutputConfig.decision_log``)
* ``agents.parquet``     per-year agent snapshots
* ``regret.parquet``     one row per aware household per event: its cost and the oracle's
  (only with ``output.oracle_regret``)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import polars as pl

TYPES = ("homeowner", "renter", "second_home", "tourist")
RESIDENT_TYPES = ("homeowner", "renter", "second_home")


class Recorder:
    def __init__(self, meta: dict[str, Any]) -> None:
        self.meta = meta
        self.yearly: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.agent_events: list[dict[str, Any]] = []
        self.decisions: list[dict[str, Any]] = []
        self.agents: list[dict[str, Any]] = []
        self.regret: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ tables

    def frames(self) -> dict[str, pl.DataFrame]:
        def df(rows: list[dict[str, Any]]) -> pl.DataFrame:
            return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()

        out = {
            "yearly": df(self.yearly),
            "events": df(self.events),
            "agent_events": df(self.agent_events),
            "decisions": df(self.decisions),
            "agents": df(self.agents),
        }
        if self.regret:
            out["regret"] = df(self.regret)
        out["outcomes"] = pl.DataFrame([self.summary()], infer_schema_length=None)
        return out

    def write(self, out: Path, tables: Sequence[str] | None = None) -> dict[str, Path]:
        """Write every table, or only ``tables`` (big sweeps keep fewer files)."""
        out.mkdir(parents=True, exist_ok=True)
        paths = {}
        for name, frame in self.frames().items():
            if tables is not None and name not in tables:
                continue
            p = out / f"{name}.parquet"
            frame.write_parquet(p)
            paths[name] = p
        return paths

    # ----------------------------------------------------------------- summary

    def summary(self) -> dict[str, Any]:
        s: dict[str, Any] = dict(self.meta)
        y = pl.DataFrame(self.yearly, infer_schema_length=None) if self.yearly else None
        e = pl.DataFrame(self.events, infer_schema_length=None) if self.events else None
        ae = (
            pl.DataFrame(self.agent_events, infer_schema_length=None) if self.agent_events else None
        )
        n_years = len(self.yearly)
        s["years"] = n_years
        s["n_events"] = 0 if e is None else e.height

        # ---- losses
        lost = 0 if e is None else int(e["structures_destroyed"].sum())
        s["structures_destroyed"] = lost
        s["structures_destroyed_per_year"] = lost / max(n_years, 1)
        if y is not None:
            last = y.row(-1, named=True)
            s["ds_share_final"] = last["ds_any_share"]
            s["ds_share_mean"] = _num(y["ds_any_share"].mean())
            for t in RESIDENT_TYPES:
                s[f"ds_share_final_{t}"] = last[f"ds_any_share_{t}"]
                s[f"ds_share_mean_{t}"] = _num(y[f"ds_any_share_{t}"].mean())
            s["ds_share_mean_low_income"] = _num(y["ds_any_share_low_income"].mean())
            s["ds_share_mean_insured_owner"] = _num(
                y["ds_any_share_insured_owner"].drop_nulls().mean()
            )
            s["ds_share_mean_covered_rental"] = _num(y["ds_any_share_rental"].mean())
            s["private_mitigation_spend"] = float(y["private_spend"].sum())
            s["public_program_spend"] = float(y["public_spend"].sum())
            # reward (M7): the same per-household reward for every backend
            for c in y.columns:
                if c.startswith(("reward_", "social_")):
                    s[c] = float(y[c].sum())
            hh_years = _num(y["n_households"].sum()) + _num(y["n_tourist_groups"].sum())
            s["reward_per_household_year"] = (
                s.get("reward_total", 0.0) / hh_years if hh_years else None
            )
            s["household_years"] = hh_years
            s["social_cost_per_household_year"] = (
                s["social_cost"] / hh_years if hh_years and "social_cost" in s else None
            )
            if "persons_harmed" in y.columns:
                s["persons_harmed"] = int(y["persons_harmed"].sum())
        # ---- life safety and equity
        if ae is not None and ae.height:
            present = ae.filter(pl.col("present"))
            for t in TYPES:
                sub = present.filter(pl.col("agent_type") == t)
                persons = float(sub["persons"].sum()) if sub.height else 0.0
                harmed = sub.filter(pl.col("caught") | pl.col("entrapped"))
                s[f"harm_households_{t}"] = harmed.height
                s[f"harm_per_capita_{t}"] = (
                    float(harmed["persons"].sum()) / persons if persons else 0.0
                )
                left = sub.filter(
                    pl.col("departure_tick").is_not_null()
                    & pl.col("first_warning_tick").is_not_null()
                )
                delay = (left["departure_tick"] - left["first_warning_tick"]).cast(pl.Float64)
                s[f"evac_delay_min_{t}"] = (
                    _num(delay.mean()) * self.meta.get("tick_minutes", 1.0) if left.height else None
                )
                warned = sub.filter(pl.col("first_warning_tick").is_not_null())
                s[f"left_after_warning_share_{t}"] = (
                    left.height / warned.height if warned.height else None
                )
            threatened = present.filter(pl.col("threat_tick").is_not_null())
            s["threatened_agents"] = threatened.height
            s["timely_share"] = _timely(threatened)
            for t in TYPES:
                s[f"timely_share_{t}"] = _timely(threatened.filter(pl.col("agent_type") == t))
            s["timely_share_residents"] = _timely(
                threatened.filter(pl.col("agent_type") != "tourist")
            )
            res = present.filter(pl.col("agent_type") != "tourist")
            tour = present.filter(pl.col("agent_type") == "tourist")
            s["harm_in_place"] = int(present["caught"].sum())
            s["entrapped_on_road"] = int(present["entrapped"].sum())
            s["harm_proxy"] = s["harm_in_place"] + s["entrapped_on_road"]
            s["harm_per_capita_residents"] = _per_capita(res)
            s["harm_per_capita_tourists"] = _per_capita(tour)
            s["tourist_minus_resident_delay_min"] = _diff(
                s.get("evac_delay_min_tourist"),
                _mean_delay(res, self.meta.get("tick_minutes", 1.0)),
            )
        if e is not None and e.height:
            threatening = e.filter(pl.col("first_warning_tick").is_not_null())
            s["clearance_min_mean"] = (
                _num(threatening["clearance_minutes"].drop_nulls().mean() or _num("nan"))
                if threatening.height
                else None
            )
            s["peak_queue_max"] = int(_num(e["peak_queue"].max()))
            s["cells_burned"] = int(e["cells_burned"].sum())
            for t in (*RESIDENT_TYPES, "lodging"):
                s[f"structures_destroyed_{t}"] = int(e[f"destroyed_{t}"].sum())
        if y is not None:
            # equity: loss rate per occupied-structure-year by tenure
            for t in RESIDENT_TYPES:
                exposure = float(y[f"n_struct_{t}"].sum())
                s[f"loss_rate_{t}"] = (
                    s.get(f"structures_destroyed_{t}", 0) / exposure if exposure else 0.0
                )
        return s


def _num(x: Any) -> float:
    """polars scalar -> float (NaN for null)."""
    return float("nan") if x is None else float(x)


def _per_capita(df: pl.DataFrame) -> float:
    if not df.height:
        return 0.0
    persons = float(df["persons"].sum())
    harmed = float(df.filter(pl.col("caught") | pl.col("entrapped"))["persons"].sum())
    return harmed / persons if persons else 0.0


def _mean_delay(df: pl.DataFrame, tick_minutes: float) -> float | None:
    left = df.filter(
        pl.col("departure_tick").is_not_null() & pl.col("first_warning_tick").is_not_null()
    )
    if not left.height:
        return None
    return (
        _num((left["departure_tick"] - left["first_warning_tick"]).cast(pl.Float64).mean())
        * tick_minutes
    )


def _diff(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or math.isnan(a) or math.isnan(b):
        return None
    return a - b


def _timely(df: pl.DataFrame) -> float | None:
    """Share of threatened agents (flames came within ``flame_radius``) who were
    already on the road before that happened."""
    if not df.height:
        return None
    return _num(df["timely"].mean())
