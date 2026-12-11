"""Survey data schema: the contract that synthetic *and* future real data must meet.

Four tables (spec section 5), and two optional ones:

* ``respondents``        one row per person
* ``mitigation_actions`` person x action x year
* ``vignettes``          person x evacuation scenario
* ``event_logs``         agent x time step (simulated runs only)
* ``insurance_choices``  person x "would you buy it at this price?" (optional)
* ``moving_choices``     person x "would you move away because of this?" (optional)

Row models are pydantic; ``survey_schema.json`` next to this file is generated from
them (``make schema``) and a test keeps it in sync. :func:`validate_tables` adds the
checks a row model cannot express: unique keys, referential integrity, and that every
recorded action was actually available to that kind of respondent.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from gye_abm.agents.actions import (
    ACTIONS_BY_KIND,
    Action,
    DecisionKind,
    MaskState,
    WarningLevel,
    build_mask,
)

SCHEMA_VERSION = "1.2.0"
SCHEMA_PATH = Path(__file__).with_name("survey_schema.json")

Tenure = Literal["own", "rent", "second_home", "visitor"]
WarningName = Literal["none", "ready", "set", "go"]
CueName = Literal["none", "smoke", "flames"]
TENURES: tuple[str, ...] = ("own", "rent", "second_home", "visitor")

TENURE_TO_TYPE: dict[str, str] = {
    "own": "homeowner",
    "rent": "renter",
    "second_home": "second_home",
    "visitor": "tourist",
}
WARNING_LEVELS: dict[str, WarningLevel] = {
    "none": WarningLevel.NONE,
    "ready": WarningLevel.READY,
    "set": WarningLevel.SET,
    "go": WarningLevel.GO,
}
MITIGATION_ACTIONS = tuple(
    str(a) for a in ACTIONS_BY_KIND[DecisionKind.MITIGATION] if a is not Action.NO_ACTION
)
EVENT_ACTIONS = tuple(str(a) for a in ACTIONS_BY_KIND[DecisionKind.EVENT] if a is not Action.NONE)
EVACUATE_CHOICES = ("evacuate_official", "evacuate_own", "leave_early")
# Choices after which "wait-and-see delay" (minutes until leaving) is defined.
# Defend and shelter-in-place are decisions to stay, not to wait.
WAIT_CHOICES = ("wait_and_see", "prepare")


class _Row(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RespondentRow(_Row):
    id: int = Field(ge=0)
    tenure: Tenure
    years_in_area: float = Field(ge=0)
    prior_fire_exp: bool
    income_band: int = Field(ge=1, le=5)
    hh_size: int = Field(ge=1, le=20)
    mobility_limit: bool
    risk_perception_1to5: int = Field(ge=1, le=5)
    insured: bool
    # optional; present in synthetic data, may be missing in a real survey
    has_vehicle: bool | None = None
    familiarity_1to5: int | None = Field(None, ge=1, le=5)
    # survey weight: how many people like this one the respondent stands for (any scale)
    weight: float | None = Field(None, gt=0)
    # the last official wildfire warning for where they were reached them; empty = never in one
    alert_reached: bool | None = None


class MitigationActionRow(_Row):
    id: int = Field(ge=0)
    action: Literal[MITIGATION_ACTIONS]  # type: ignore[valid-type]
    taken: bool
    year: int
    # optional context; needed for the cost and social-influence fact tests
    neighbors_mitigated_pct: float | None = Field(None, ge=0, le=100)
    subsidy_pct: float | None = Field(None, ge=0, le=100)
    cost_usd: float | None = Field(None, ge=0)
    # what the household's yearly insurance premium would fall by if it did this (0 = nothing)
    premium_saving_usd: float | None = Field(None, ge=0)


class VignetteRow(_Row):
    id: int = Field(ge=0)
    vignette_id: int = Field(ge=0)
    warning_level: WarningName
    cues: CueName
    neighbors_left_pct: float = Field(ge=0, le=100)
    choice: Literal[EVENT_ACTIONS]  # type: ignore[valid-type]
    stated_delay_min: float | None = Field(None, ge=0)
    delay_censored: bool | None = None


class InsuranceChoiceRow(_Row):
    id: int = Field(ge=0)
    question_id: int = Field(ge=0)
    premium_usd: float = Field(ge=0)  # yearly
    buy: bool


class MovingChoiceRow(_Row):
    id: int = Field(ge=0)
    question_id: int = Field(ge=0)
    situation: Literal["none", "fire_nearby", "home_lost"]  # this year
    move: bool


class EventLogRow(_Row):
    run_id: str
    agent_id: int
    agent_type: Literal["homeowner", "renter", "second_home", "tourist"]
    year: int = Field(ge=0)
    event: int = Field(ge=0)
    tick: int = Field(ge=0)
    warning_level: WarningName
    smoke_visible: bool
    flames_visible: bool
    dist_to_fire: float | None = None
    neighbors_left_pct: float = Field(ge=0, le=100)
    prior_fire_exp: bool
    risk_perception: float = Field(ge=1, le=5)
    action: Literal[EVENT_ACTIONS]  # type: ignore[valid-type]
    outcome: Literal["safe", "caught", "entrapped", "stayed", "on_road"]


TABLES: dict[str, type[_Row]] = {
    "respondents": RespondentRow,
    "mitigation_actions": MitigationActionRow,
    "vignettes": VignetteRow,
    "event_logs": EventLogRow,
    "insurance_choices": InsuranceChoiceRow,
    "moving_choices": MovingChoiceRow,
}
REQUIRED_TABLES = ("respondents", "mitigation_actions", "vignettes")
# optional table -> who it can be asked of (the types that make this choice in the simulation)
OPTIONAL_TABLES: dict[str, tuple[str, ...]] = {
    "insurance_choices": ("own", "rent", "second_home"),
    "moving_choices": ("own", "rent"),
}
KEYS = {
    "respondents": ["id"],
    "mitigation_actions": ["id", "action", "year"],
    "vignettes": ["id", "vignette_id"],
    "event_logs": ["run_id", "agent_id", "year", "event", "tick"],
    "insurance_choices": ["id", "question_id"],
    "moving_choices": ["id", "question_id"],
}


def json_schema() -> dict[str, Any]:
    return {
        "title": "GYE wildfire survey schema",
        "version": SCHEMA_VERSION,
        "tables": {name: row.model_json_schema() for name, row in TABLES.items()},
        "keys": KEYS,
    }


def write_json_schema(path: Path = SCHEMA_PATH) -> Path:
    path.write_text(json.dumps(json_schema(), indent=2) + "\n")
    return path


# ------------------------------------------------------------------- validation


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    rows: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def raise_if_failed(self) -> None:
        if self.errors:
            shown = "\n  ".join(self.errors[:20])
            more = f"\n  ... and {len(self.errors) - 20} more" if len(self.errors) > 20 else ""
            raise SurveyValidationError(f"{len(self.errors)} schema errors:\n  {shown}{more}")


class SurveyValidationError(ValueError):
    pass


def _rows_ok(name: str, df: pl.DataFrame, report: ValidationReport, max_errors: int) -> None:
    adapter: TypeAdapter[Any] = TypeAdapter(TABLES[name])
    cols = set(TABLES[name].model_fields)
    extra = set(df.columns) - cols
    if extra:
        report.errors.append(f"{name}: unknown columns {sorted(extra)}")
        return
    for i, row in enumerate(df.iter_rows(named=True)):
        try:
            adapter.validate_python(row)
        except ValidationError as e:
            first = e.errors()[0]
            report.errors.append(f"{name}[{i}]: {first['loc']} {first['msg']}")
            if len(report.errors) >= max_errors:
                return


def validate_tables(tables: dict[str, pl.DataFrame], max_errors: int = 200) -> ValidationReport:
    """Validate a survey dataset (synthetic or real). Returns a report; never raises."""
    rep = ValidationReport()
    for name in REQUIRED_TABLES:
        if name not in tables:
            rep.errors.append(f"missing table {name}")
    if rep.errors:
        return rep
    unknown = set(tables) - set(TABLES)
    if unknown:
        rep.errors.append(f"unknown tables {sorted(unknown)}")
    for name, df in tables.items():
        if name not in TABLES:
            continue
        rep.rows[name] = df.height
        _rows_ok(name, df, rep, max_errors)
        if df.height and set(KEYS[name]) <= set(df.columns):
            dup = df.select(KEYS[name]).is_duplicated().sum()
            if dup:
                rep.errors.append(f"{name}: {dup} rows share a key {KEYS[name]}")
    if not rep.ok:
        return rep

    resp = tables["respondents"]
    tenure = dict(zip(resp["id"].to_list(), resp["tenure"].to_list(), strict=True))
    for name in ("mitigation_actions", "vignettes", *(t for t in OPTIONAL_TABLES if t in tables)):
        missing = set(tables[name]["id"].to_list()) - set(tenure)
        if missing:
            rep.errors.append(f"{name}: ids not in respondents: {sorted(missing)[:10]}")

    for name, who in OPTIONAL_TABLES.items():
        asked = (
            {tenure[i] for i in tables[name]["id"].unique() if i in tenure}
            if name in tables
            else set()
        )
        if odd := sorted(asked - set(who)):
            rep.errors.append(f"{name}: not a question for {odd}")

    # every recorded mitigation action must be one this tenure can take at all
    allowed_mit = {
        t: {str(a) for a in _all_mitigation_for(TENURE_TO_TYPE[t])} for t in TENURE_TO_TYPE
    }
    for row in tables["mitigation_actions"].select("id", "action").unique().iter_rows():
        t = tenure.get(row[0])
        if t is not None and row[1] not in allowed_mit[t]:
            rep.errors.append(f"mitigation_actions: {t} respondent {row[0]} cannot '{row[1]}'")
            if len(rep.errors) >= max_errors:
                return rep

    # every vignette choice must be legal for that tenure under that warning
    for row in tables["vignettes"].select("id", "warning_level", "choice").unique().iter_rows():
        t = tenure.get(row[0])
        if t is None:
            continue
        mask = build_mask(
            DecisionKind.EVENT,
            MaskState(TENURE_TO_TYPE[t], warning=WARNING_LEVELS[row[1]]),
        )
        if row[2] not in {str(a) for a in mask.allowed}:
            rep.errors.append(
                f"vignettes: {t} respondent {row[0]} cannot choose '{row[2]}' "
                f"under warning '{row[1]}'"
            )
            if len(rep.errors) >= max_errors:
                return rep
    return rep


def _all_mitigation_for(agent_type: str) -> tuple[Action, ...]:
    if agent_type == "tourist":
        return ()
    m = build_mask(DecisionKind.MITIGATION, MaskState(agent_type))
    return tuple(a for a in m.allowed if a is not Action.NO_ACTION)


_YES, _NO = ("true", "yes", "y", "1", "1.0"), ("false", "no", "n", "0", "0.0")


def _tidy(name: str, df: pl.DataFrame) -> pl.DataFrame:
    """Give each column the schema's type where that loses nothing (CSV files carry no
    types: yes/no, 0/1, whole numbers read as decimals). Anything that does not fit is
    left as it is, for the validator to report."""
    out = []
    for c, f in TABLES[name].model_fields.items():
        if c not in df.columns:
            continue
        s, kinds = df[c], (f.annotation, *getattr(f.annotation, "__args__", ()))
        if bool in kinds:
            t = s.cast(pl.String).str.strip_chars().str.to_lowercase()
            new = t.replace_strict(
                {**dict.fromkeys(_YES, True), **dict.fromkeys(_NO, False)},
                default=None,
                return_dtype=pl.Boolean,
            )
        elif float in kinds:
            new = s.cast(pl.Float64, strict=False)
        elif int in kinds:
            new = s.cast(pl.Float64, strict=False).cast(pl.Int64, strict=False)
            if (new.cast(pl.Float64) != s.cast(pl.Float64, strict=False)).any():
                continue  # 2.5 is not a whole number: do not round it away
        else:
            new = s.cast(pl.String).str.strip_chars()
        if new.null_count() == s.null_count():
            out.append(new.alias(c))
    return df.with_columns(out)


def load_tables(directory: Path) -> dict[str, pl.DataFrame]:
    """Read each table from ``<name>.parquet`` or ``<name>.csv`` in ``directory``.
    Empty cells and ``NA`` are missing values."""
    out: dict[str, pl.DataFrame] = {}
    for name in TABLES:
        pq, csv = directory / f"{name}.parquet", directory / f"{name}.csv"
        if pq.exists():
            out[name] = pl.read_parquet(pq)
        elif csv.exists():
            out[name] = pl.read_csv(csv, null_values=["", "NA", "NaN"], infer_schema_length=None)
    return {k: _tidy(k, df) for k, df in out.items()}


def load_survey(directory: Path) -> dict[str, pl.DataFrame]:
    """Load and validate a survey dataset. Real data must pass before it is used."""
    tables = load_tables(directory)
    validate_tables(tables).raise_if_failed()
    return tables
