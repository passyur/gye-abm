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

    @staticmethod
    def _df(rows: list[dict[str, Any]]) -> pl.DataFrame:
        return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()

    def _table(self, name: str) -> pl.DataFrame | None:
        if name == "yearly":
            return self._df(self.yearly)
        if name == "events":
            return self._df(self.events)
        if name == "agent_events":
            return self._df(self.agent_events)
        if name == "decisions":
            return self._df(self.decisions)
        if name == "agents":
            return self._df(self.agents)
        if name == "regret":
            return self._df(self.regret) if self.regret else None
        if name == "outcomes":
            return pl.DataFrame([self.summary()], infer_schema_length=None)
        return None

    def frames(self) -> dict[str, pl.DataFrame]:
        yearly = self._df(self.yearly)
        events = self._df(self.events)
        out = {
            "yearly": yearly,
            "events": events,
            "agent_events": self._df(self.agent_events),
            "decisions": self._df(self.decisions),
            "agents": self._df(self.agents),
        }
        if self.regret:
            out["regret"] = self._df(self.regret)
        out["outcomes"] = pl.DataFrame([self._summary(yearly, events)], infer_schema_length=None)
        return out

    def write(self, out: Path, tables: Sequence[str] | None = None) -> dict[str, Path]:
        """Write every table, or only ``tables`` (big sweeps keep fewer files)."""
        out.mkdir(parents=True, exist_ok=True)
        names = (
            ("yearly", "events", "agent_events", "decisions", "agents", "regret", "outcomes")
            if tables is None
            else tuple(tables)
        )
        paths = {}
        for name in names:
            frame = self._table(name)
            if frame is None:
                continue
            p = out / f"{name}.parquet"
            frame.write_parquet(p)
            paths[name] = p
        return paths

    # ----------------------------------------------------------------- summary

    def summary(self) -> dict[str, Any]:
        return self._summary(self._df(self.yearly), self._df(self.events))

    def _summary(self, yr: pl.DataFrame, ev: pl.DataFrame) -> dict[str, Any]:
        s: dict[str, Any] = dict(self.meta)
        ae = self.agent_events
        n_years = yr.height
        s["years"] = n_years
        s["n_events"] = ev.height

        # ---- losses
        lost = int(ev["structures_destroyed"].sum()) if ev.height else 0
        s["structures_destroyed"] = lost
        s["structures_destroyed_per_year"] = lost / max(n_years, 1)
        if yr.height:
            s["ds_share_final"] = yr["ds_any_share"][-1]
            s["ds_share_mean"] = _num(yr["ds_any_share"].mean())
            for t in RESIDENT_TYPES:
                c = f"ds_any_share_{t}"
                s[f"ds_share_final_{t}"] = yr[c][-1]
                s[f"ds_share_mean_{t}"] = _num(yr[c].mean())
            s["ds_share_mean_low_income"] = _num(yr["ds_any_share_low_income"].mean())
            s["ds_share_mean_insured_owner"] = _num(yr["ds_any_share_insured_owner"].mean())
            s["ds_share_mean_covered_rental"] = _num(yr["ds_any_share_rental"].mean())
            s["private_mitigation_spend"] = float(yr["private_spend"].sum())
            s["public_program_spend"] = float(yr["public_spend"].sum())
            # reward (M7): the same per-household reward for every backend
            for c in yr.columns:
                if c.startswith(("reward_", "social_")):
                    s[c] = float(yr[c].sum())
            hh_years = float(yr["n_households"].sum()) + float(yr["n_tourist_groups"].sum())
            s["reward_per_household_year"] = (
                s.get("reward_total", 0.0) / hh_years if hh_years else None
            )
            s["household_years"] = hh_years
            s["social_cost_per_household_year"] = (
                s["social_cost"] / hh_years if hh_years and "social_cost" in s else None
            )
            if "persons_harmed" in yr.columns:
                s["persons_harmed"] = int(yr["persons_harmed"].sum())

        # ---- life safety and equity (single pass over agent_events)
        if ae:
            tm = float(self.meta.get("tick_minutes", 1.0))
            persons_t: dict[str, float] = dict.fromkeys(TYPES, 0.0)
            harm_hh_t: dict[str, int] = dict.fromkeys(TYPES, 0)
            harm_p_t: dict[str, float] = dict.fromkeys(TYPES, 0.0)
            left_n_t: dict[str, int] = dict.fromkeys(TYPES, 0)
            left_sum_t: dict[str, float] = dict.fromkeys(TYPES, 0.0)
            warned_n_t: dict[str, int] = dict.fromkeys(TYPES, 0)
            threat_n_t: dict[str, int] = dict.fromkeys(TYPES, 0)
            timely_n_t: dict[str, int] = dict.fromkeys(TYPES, 0)
            caught_n = 0
            entrapped_n = 0
            res_persons = 0.0
            res_harm_p = 0.0
            res_left_n = 0
            res_left_sum = 0.0
            res_threat_n = 0
            res_timely_n = 0
            all_threat_n = 0
            all_timely_n = 0

            for r in ae:
                if not r["present"]:
                    continue
                t = r["agent_type"]
                p = float(r["persons"])
                persons_t[t] += p
                caught = bool(r["caught"])
                en = bool(r["entrapped"])
                if caught:
                    caught_n += 1
                if en:
                    entrapped_n += 1
                if caught or en:
                    harm_hh_t[t] += 1
                    harm_p_t[t] += p
                fwt = r["first_warning_tick"]
                dep = r["departure_tick"]
                if fwt is not None:
                    warned_n_t[t] += 1
                    if dep is not None:
                        d_ticks = float(dep - fwt)
                        left_n_t[t] += 1
                        left_sum_t[t] += d_ticks
                        if t != "tourist":
                            res_left_n += 1
                            res_left_sum += d_ticks
                if r["threat_tick"] is not None:
                    all_threat_n += 1
                    threat_n_t[t] += 1
                    is_timely = bool(r["timely"])
                    if is_timely:
                        all_timely_n += 1
                        timely_n_t[t] += 1
                    if t != "tourist":
                        res_threat_n += 1
                        if is_timely:
                            res_timely_n += 1
                if t != "tourist":
                    res_persons += p
                    if caught or en:
                        res_harm_p += p

            for t in TYPES:
                s[f"harm_households_{t}"] = harm_hh_t[t]
                s[f"harm_per_capita_{t}"] = harm_p_t[t] / persons_t[t] if persons_t[t] else 0.0
                s[f"evac_delay_min_{t}"] = (
                    (left_sum_t[t] / left_n_t[t]) * tm if left_n_t[t] else None
                )
                s[f"left_after_warning_share_{t}"] = (
                    left_n_t[t] / warned_n_t[t] if warned_n_t[t] else None
                )
            s["threatened_agents"] = all_threat_n
            s["timely_share"] = all_timely_n / all_threat_n if all_threat_n else None
            for t in TYPES:
                s[f"timely_share_{t}"] = timely_n_t[t] / threat_n_t[t] if threat_n_t[t] else None
            s["timely_share_residents"] = res_timely_n / res_threat_n if res_threat_n else None
            s["harm_in_place"] = caught_n
            s["entrapped_on_road"] = entrapped_n
            s["harm_proxy"] = caught_n + entrapped_n
            s["harm_per_capita_residents"] = res_harm_p / res_persons if res_persons else 0.0
            s["harm_per_capita_tourists"] = (
                harm_p_t["tourist"] / persons_t["tourist"] if persons_t["tourist"] else 0.0
            )
            res_delay = (res_left_sum / res_left_n) * tm if res_left_n else None
            s["tourist_minus_resident_delay_min"] = _diff(
                s.get("evac_delay_min_tourist"), res_delay
            )

        if ev.height:
            threatening = ev.filter(pl.col("first_warning_tick").is_not_null())
            s["clearance_min_mean"] = (
                _num(threatening["clearance_minutes"].mean() or _num("nan"))
                if threatening.height
                else None
            )
            s["peak_queue_max"] = int(_num(ev["peak_queue"].max()))
            s["cells_burned"] = int(ev["cells_burned"].sum())
            for t in (*RESIDENT_TYPES, "lodging"):
                s[f"structures_destroyed_{t}"] = int(ev[f"destroyed_{t}"].sum())
        if yr.height:
            # equity: loss rate per occupied-structure-year by tenure
            for t in RESIDENT_TYPES:
                exposure = float(yr[f"n_struct_{t}"].sum())
                s[f"loss_rate_{t}"] = (
                    s.get(f"structures_destroyed_{t}", 0) / exposure if exposure else 0.0
                )
        return s


def _num(x: Any) -> float:
    """polars scalar -> float (NaN for null)."""
    return float("nan") if x is None else float(x)


def _diff(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or math.isnan(a) or math.isnan(b):
        return None
    return a - b
