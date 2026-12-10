"""Cross-paradigm scorecard: every backend scored on the same axes, seeds and world.

Axes (each is one kind of *cell*; a cell is one backend on one seed):

* ``survey``   the backend answers the truth's held-out respondents (as in M4/M5):
  stylized facts passed, truth signs recovered when the truth's MNL is re-fit
  to its answers, and distance from the truth's answer distributions. A truth
  row on the same respondents is the reference (and shows what is detectable
  at that sample size).
* ``outcomes`` simulation runs in the scorecard world on the evaluation seeds:
  reward, harm, homes lost, timely departure, mitigation, plus the cost of a
  decision (wall time, LLM fallback rate).
* ``policy``   the M3 policy sanity test in the scorecard world: how many of the
  expected policy effects the backend reproduces (paired seeds).

The report adds two derived columns: the share of the random-to-RL reward gap a
backend closes ("normative gap closed"), and the spread across members of a
family (e.g. the RL training seeds).

Cells are cached as CSV under ``{out}/cells`` keyed by a hash of their spec, so a
long backend (the LLM) can run in pieces, on HPC, or be added later.

SYNTHETIC GROUND TRUTH: the survey axis tests recovery of a known random-utility
truth, which favours the MNL backend (same model family). It is not evidence of
realism. RL is a normative benchmark: optimal under the reward, not a model of
behaviour.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, Field

from gye_abm.agents.actions import ActionMask
from gye_abm.agents.observation import Observation
from gye_abm.backends import make_backend
from gye_abm.backends.base import BaseBackend, Decision, RngArg
from gye_abm.config import STYLIZED_FACTS, Config, load_config

AXES = ("survey", "outcomes", "policy")

CAVEATS = (
    "Survey axis: synthetic ground truth from a random-utility (logit) model. It tests "
    "recovery of known effects and favours the MNL backend, which has the same form; "
    "it is not evidence that any backend is realistic.",
    "RL is a normative benchmark: optimal under the reward, not a model of behaviour. "
    "The policies were trained in the scorecard world, dry weather, baseline policy only: "
    "on the survey and policy axes they meet inputs they never saw in training.",
    "Rows with a reduced budget (fewer respondents, seeds or years) are marked; "
    "compare them with the truth row of the same size.",
    "Human-regularised RL (`rl_human_k*`, penalty in $ per nat) is pulled toward a behavioral "
    "model fitted to synthetic survey answers, so it is only as human as that model. It was "
    "trained on every policy in the policy axis; plain RL was trained on none.",
)

OUTCOME_KEYS = (
    "reward_per_household_year",
    "reward_total",
    "harm_proxy",
    "structures_destroyed_per_year",
    "timely_share",
    "timely_share_tourist",
    "ds_share_mean",
    "private_mitigation_spend",
)


# ------------------------------------------------------------------ config


class Budget(BaseModel):
    """Per-backend limits for expensive backends (the LLM). ``None`` = the default."""

    model_config = ConfigDict(extra="forbid")
    axes: list[str] | None = None
    truth_seeds: list[int] | None = None
    respondents: int | None = Field(None, ge=10)
    outcome_seeds: list[int] | None = None
    years: int | None = Field(None, ge=1)
    policy_seeds: list[int] | None = None


class BackendSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    family: str
    overrides: list[str] = Field(default_factory=list)
    survey_overrides: list[str] = Field(
        default_factory=list,
        description="Extra overrides for the survey axis; {truth_seed} is substituted.",
    )
    budget: Budget = Field(default_factory=Budget)


class SurveyAxis(BaseModel):
    model_config = ConfigDict(extra="forbid")
    truth_seeds: list[int] = Field(default_factory=lambda: [0, 1, 2])
    respondents: int | None = Field(None, description="Held-out subsample size; None = all.")
    reps: int | None = Field(None, description="Bootstrap reps (None = truth.bootstrap_reps).")
    overrides: list[str] = Field(default_factory=list)


class WorldAxis(BaseModel):
    model_config = ConfigDict(extra="forbid")
    configs: list[str] = Field(default_factory=lambda: ["configs/experiments/rl_small.yaml"])
    overrides: list[str] = Field(default_factory=list)
    years: int = Field(10, ge=1)
    outcome_seeds: list[int] = Field(default_factory=lambda: [101, 102, 103, 104, 105])
    policy_seeds: list[int] = Field(default_factory=lambda: list(range(101, 109)))


class ScorecardConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    survey: SurveyAxis = Field(default_factory=SurveyAxis)
    world: WorldAxis = Field(default_factory=WorldAxis)
    normative_floor: str = Field("random", description="Backend label for 0% of the gap.")
    normative_ceiling: str = Field("rl", description="Family whose mean reward is 100%.")
    backends: dict[str, BackendSpec]


def load_scorecard_config(path: str | Path) -> ScorecardConfig:
    return ScorecardConfig.model_validate(yaml.safe_load(Path(path).read_text()))


def _spec_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:10]


# ------------------------------------------------------------------ timing


class TimedBackend(BaseBackend):
    """Counts decisions and time spent deciding; otherwise transparent."""

    def __init__(self, inner: BaseBackend) -> None:
        self.inner = inner
        self.name = inner.name
        self.decisions = 0
        self.seconds = 0.0

    def decide(self, obs: Observation, mask: ActionMask, rng: np.random.Generator) -> Decision:
        return self.decide_batch([obs], [mask], [rng])[0]

    def decide_batch(
        self, obs: list[Observation], masks: list[ActionMask], rng: RngArg
    ) -> list[Decision]:
        t0 = time.perf_counter()
        out = self.inner.decide_batch(obs, masks, rng)
        self.seconds += time.perf_counter() - t0
        self.decisions += len(obs)
        return out

    def info(self) -> dict[str, Any]:
        return self.inner.info()

    def stats(self) -> dict[str, Any]:
        return self.inner.stats()

    def close(self) -> None:
        self.inner.close()


def _cost_rows(be: TimedBackend) -> dict[str, float]:
    stats = be.stats()
    rows = {
        "decisions": float(be.decisions),
        "decide_seconds": be.seconds,
        "ms_per_decision": 1000.0 * be.seconds / be.decisions if be.decisions else math.nan,
    }
    if "fallback_rate" in stats:
        rows["fallback_rate"] = float(stats["fallback_rate"])
        rows["model_calls"] = float(stats.get("model_calls", 0))
    return rows


# ------------------------------------------------------------------ cells


def _backend_name(overrides: Sequence[str]) -> str:
    names = [o.split("=", 1)[1] for o in overrides if o.startswith("backend.name=")]
    if not names:
        raise ValueError("backend overrides must set backend.name")
    return names[-1]


def survey_cell(
    label: str,
    overrides: Sequence[str],
    truth_seed: int,
    respondents: int | None,
    reps: int | None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Score one backend (or ``label == 'truth'``) on the held-out respondents.

    Returns (metrics, per-fact statuses)."""
    from gye_abm.backends.behavioral_models import fit_models
    from gye_abm.metrics.recovery import distribution_match, sign_recovery
    from gye_abm.truth.bridge import answer_with_backend
    from gye_abm.truth.data import make_design, split_ids
    from gye_abm.truth.facts import run_suite
    from gye_abm.truth.model import TruthModel

    ov = [o.replace("{truth_seed}", str(truth_seed)) for o in overrides]
    cfg = load_config(overrides=[*ov, f"seed={truth_seed}"])
    design = make_design(cfg)
    _, test_ids = split_ids([r.id for r in design.respondents], cfg.truth.test_share, cfg.seed)
    ids = sorted(test_ids)
    if respondents is not None and respondents < len(ids):
        g = np.random.default_rng([truth_seed, 7919])
        ids = sorted(int(i) for i in g.choice(ids, size=respondents, replace=False))
    test = design.subset(set(ids))
    truth = TruthModel(cfg).respond(test)
    truth.validate().raise_if_failed()

    cost: dict[str, float] = {}
    if label == "truth":
        data = truth
    else:
        _ensure_behavioral(cfg)
        be = TimedBackend(make_backend(cfg))
        try:
            data = answer_with_backend(be, test, cfg)
        finally:
            be.close()
        data.validate().raise_if_failed()
        cost = _cost_rows(be)

    suite = run_suite(data.tables, cfg, reps=reps)
    facts = pl.DataFrame(
        [{"fact": f, "status": suite.status(f)} for f in STYLIZED_FACTS]
    ).with_columns(pl.lit(label).alias("backend"), pl.lit(truth_seed).alias("seed"))
    active = [f for f in STYLIZED_FACTS if suite.status(f) != "n/a"]
    signs = sign_recovery(
        fit_models(data.tables, list(cfg.costs.income_by_band), gbt=False), TruthModel(cfg).coef
    ).filter(pl.col("match").is_not_null())
    m: dict[str, float] = {
        "respondents": float(len(ids)),
        "facts_pass": float(sum(suite.status(f) == "pass" for f in active)),
        "facts_testable": float(len(active)),
        "signs_match": float(signs["match"].sum()),
        "signs_checked": float(signs.height),
        "signs_wrong_signif": float(
            signs.filter(pl.col("match").not_() & pl.col("significant")).height
        ),
        **cost,
    }
    if label != "truth":
        cap = cfg.truth.delay_probe_ticks * cfg.event.tick_minutes
        dist = distribution_match(data.tables, truth.tables, cap).filter(pl.col("group") == "all")
        m.update({r["metric"]: float(r["value"]) for r in dist.iter_rows(named=True)})
    return _long(label, "survey", truth_seed, m), facts


def _ensure_behavioral(cfg: Config) -> None:
    """Fit the behavioral model on this truth seed's fit split if it is missing."""
    from gye_abm.backends.fit_truth import fit_on_truth

    d = Path(cfg.backend.behavioral.model_dir)
    if cfg.backend.name == "behavioral" and not (d / "manifest.json").exists():
        fit_on_truth(cfg, out=d)


def prepare_cell(cell: dict[str, Any]) -> None:
    """Fit missing behavioral models up front (serially), so parallel cells don't race."""
    if cell["axis"] == "survey" and not cell["label"].startswith("truth"):
        ov = [o.replace("{truth_seed}", str(cell["seed"])) for o in cell["overrides"]]
        _ensure_behavioral(load_config(overrides=[*ov, f"seed={cell['seed']}"]))


def _world_cfg(world: WorldAxis, overrides: Sequence[str], seed: int, years: int) -> Config:
    return load_config(
        world.configs,
        [
            *world.overrides,
            "output.decision_log=none",
            "output.agent_snapshots=false",
            *overrides,
            f"time.years={years}",
            f"seed={seed}",
        ],
    )


def outcome_cell(
    label: str, overrides: Sequence[str], world: WorldAxis, seed: int, years: int
) -> pl.DataFrame:
    from gye_abm.model import GYEModel

    cfg = _world_cfg(world, overrides, seed, years)
    be = TimedBackend(make_backend(cfg))
    t0 = time.perf_counter()
    model = GYEModel(cfg, backend=be)
    try:
        model.run()
    finally:
        be.close()
    s = model.recorder.summary()
    m = {k: float(s[k]) for k in OUTCOME_KEYS if s.get(k) is not None}
    m["years"] = float(years)
    if "harm_proxy" in m:
        m["harm_per_year"] = m["harm_proxy"] / years
    m["wall_seconds"] = time.perf_counter() - t0
    m.update(_cost_rows(be))
    return _long(label, "outcomes", seed, m)


def policy_cell(
    label: str,
    overrides: Sequence[str],
    world: WorldAxis,
    seeds: list[int],
    years: int,
    workers: int | None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    from gye_abm.metrics.sanity import run_sanity

    if len(world.configs) != 1:
        raise ValueError("the policy axis needs exactly one world config file")
    res = run_sanity(
        seeds,
        backend=_backend_name(overrides),
        extra_overrides=[
            *world.overrides,
            "output.decision_log=none",
            "output.agent_snapshots=false",
            *overrides,
            f"time.years={years}",
        ],
        experiment=Path(world.configs[0]),
        workers=workers,
    )
    rows = pl.DataFrame(res["rows"]).with_columns(pl.lit(label).alias("backend"))
    m = {
        "expectations_pass": float(rows["pass"].sum()),
        "expectations": float(rows.height),
        "share_right_sign": float(sum(r["share_right_sign"] for r in res["rows"]) / rows.height),
        "policy_seeds": float(len(seeds)),
    }
    return _long(label, "policy", -1, m), rows


def _long(label: str, axis: str, seed: int, m: dict[str, float]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "backend": [label] * len(m),
            "axis": [axis] * len(m),
            "seed": [seed] * len(m),
            "metric": list(m),
            "value": [float(v) for v in m.values()],
        },
        schema={
            "backend": pl.String,
            "axis": pl.String,
            "seed": pl.Int64,
            "metric": pl.String,
            "value": pl.Float64,
        },
    )


# ------------------------------------------------------------------ planning


def plan_cells(sc: ScorecardConfig, only: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Every cell the config asks for, as plain dicts (picklable for a process pool).

    ``only``: restrict to these backend labels (``truth`` reference cells follow
    the survey sizes those backends need)."""
    cells: list[dict[str, Any]] = []
    truth_needed: set[tuple[int, int | None]] = set()
    for label, spec in sc.backends.items():
        if only and label not in only:
            continue
        b = spec.budget
        axes = b.axes or list(AXES)
        unknown = set(axes) - set(AXES)
        if unknown:
            raise ValueError(f"{label}: unknown axes {sorted(unknown)}")
        if "survey" in axes:
            n = b.respondents if b.respondents is not None else sc.survey.respondents
            for ts in b.truth_seeds or sc.survey.truth_seeds:
                truth_needed.add((ts, n))
                cells.append(
                    {
                        "axis": "survey",
                        "label": label,
                        "overrides": [
                            *sc.survey.overrides,
                            *spec.overrides,
                            *spec.survey_overrides,
                        ],
                        "seed": ts,
                        "respondents": n,
                        "reps": sc.survey.reps,
                    }
                )
        years = b.years or sc.world.years
        if "outcomes" in axes:
            for s in b.outcome_seeds or sc.world.outcome_seeds:
                cells.append(
                    {
                        "axis": "outcomes",
                        "label": label,
                        "overrides": list(spec.overrides),
                        "world": sc.world.model_dump(),
                        "seed": s,
                        "years": years,
                    }
                )
        if "policy" in axes:
            cells.append(
                {
                    "axis": "policy",
                    "label": label,
                    "overrides": list(spec.overrides),
                    "world": sc.world.model_dump(),
                    "seeds": b.policy_seeds or sc.world.policy_seeds,
                    "years": years,
                }
            )
    for ts, n in sorted(truth_needed, key=lambda t: (t[0], t[1] or 0)):
        cells.append(
            {
                "axis": "survey",
                "label": truth_label(n, sc.survey.respondents),
                "overrides": list(sc.survey.overrides),
                "seed": ts,
                "respondents": n,
                "reps": sc.survey.reps,
            }
        )
    for c in cells:
        c["hash"] = _spec_hash({k: v for k, v in c.items() if k != "label"})
        c["family"] = sc.backends[c["label"]].family if c["label"] in sc.backends else "truth"
        c["file"] = f"{c['axis']}/{c['label']}__s{c.get('seed', 'all')}__{c['hash']}"
    return cells


def truth_label(n: int | None, default_n: int | None) -> str:
    return "truth" if n == default_n else f"truth@{n}"


def run_cell(cell: dict[str, Any], workers: int | None = None) -> dict[str, pl.DataFrame]:
    """Run one cell; returns named frames (``metrics`` always, plus detail tables)."""
    axis, label = cell["axis"], cell["label"]
    if axis == "survey":
        m, facts = survey_cell(
            "truth" if label.startswith("truth") else label,
            cell["overrides"],
            cell["seed"],
            cell["respondents"],
            cell["reps"],
        )
        m = m.with_columns(pl.lit(label).alias("backend"))
        facts = facts.with_columns(pl.lit(label).alias("backend"))
        return {"metrics": m, "facts": facts}
    world = WorldAxis.model_validate(cell["world"])
    if axis == "outcomes":
        return {
            "metrics": outcome_cell(label, cell["overrides"], world, cell["seed"], cell["years"])
        }
    m, rows = policy_cell(label, cell["overrides"], world, cell["seeds"], cell["years"], workers)
    return {"metrics": m, "expectations": rows}


def cell_paths(out: Path, cell: dict[str, Any]) -> dict[str, Path]:
    base = out / "cells" / cell["file"]
    names = {
        "survey": ("metrics", "facts"),
        "outcomes": ("metrics",),
        "policy": ("metrics", "expectations"),
    }[cell["axis"]]
    return {n: base.parent / f"{base.name}.{n}.csv" for n in names}


def save_cell(out: Path, cell: dict[str, Any], frames: dict[str, pl.DataFrame]) -> None:
    for name, path in cell_paths(out, cell).items():
        path.parent.mkdir(parents=True, exist_ok=True)
        frames[name].with_columns(pl.lit(cell["family"]).alias("family")).write_csv(path)


def cell_done(out: Path, cell: dict[str, Any]) -> bool:
    return all(p.exists() for p in cell_paths(out, cell).values())


def load_cells(out: Path, cells: list[dict[str, Any]], name: str) -> pl.DataFrame | None:
    frames = [
        pl.read_csv(cell_paths(out, c)[name])
        for c in cells
        if name in cell_paths(out, c) and cell_paths(out, c)[name].exists()
    ]
    return pl.concat(frames, how="diagonal_relaxed") if frames else None


# ------------------------------------------------------------------ report


def _fmt(x: float | None, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:,.{nd}f}"


def build_report(sc: ScorecardConfig, metrics: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    """One row per backend label (plus family rows where a family has several
    members). Returns (wide table of numbers, markdown lines)."""
    mean = metrics.group_by("backend", "family", "axis", "metric").agg(
        pl.col("value").mean().alias("mean"), pl.col("value").std().alias("sd"), pl.len().alias("n")
    )

    def get(label: str, axis: str, metric: str, stat: str = "mean") -> float | None:
        r = mean.filter(
            (pl.col("backend") == label) & (pl.col("axis") == axis) & (pl.col("metric") == metric)
        )
        return None if r.is_empty() else r[stat][0]

    def n_cells(label: str, axis: str) -> int:
        r = metrics.filter((pl.col("backend") == label) & (pl.col("axis") == axis))
        return r["seed"].n_unique() if r.height else 0

    labels = [lb for lb in metrics["backend"].unique(maintain_order=True).to_list()]
    truth_rows = sorted(lb for lb in labels if lb.startswith("truth"))
    order = truth_rows + [lb for lb in sc.backends if lb in labels]

    floor = get(sc.normative_floor, "outcomes", "reward_per_household_year")
    ceil_members = [lb for lb, s in sc.backends.items() if s.family == sc.normative_ceiling]
    ceil_vals = [
        v
        for lb in ceil_members
        if (v := get(lb, "outcomes", "reward_per_household_year")) is not None
    ]
    ceiling = float(np.mean(ceil_vals)) if ceil_vals else None

    rows: list[dict[str, Any]] = []
    for lb in order:
        fam = "truth" if lb.startswith("truth") else sc.backends[lb].family
        r = get(lb, "outcomes", "reward_per_household_year")
        gap = (
            (r - floor) / (ceiling - floor)
            if r is not None and floor is not None and ceiling is not None and ceiling != floor
            else None
        )
        rows.append(
            {
                "backend": lb,
                "family": fam,
                "survey_n_seeds": n_cells(lb, "survey"),
                "respondents": get(lb, "survey", "respondents"),
                "facts_pass": get(lb, "survey", "facts_pass"),
                "facts_testable": get(lb, "survey", "facts_testable"),
                "signs_match": get(lb, "survey", "signs_match"),
                "signs_checked": get(lb, "survey", "signs_checked"),
                "signs_wrong_signif": get(lb, "survey", "signs_wrong_signif"),
                "jsd_event_choice": get(lb, "survey", "jsd_event_choice"),
                "jsd_mitigation_year": get(lb, "survey", "jsd_mitigation_year"),
                "wasserstein_delay_min": get(lb, "survey", "wasserstein_delay_min"),
                "policy_pass": get(lb, "policy", "expectations_pass"),
                "policy_total": get(lb, "policy", "expectations"),
                "outcome_n_seeds": n_cells(lb, "outcomes"),
                "outcome_years": get(lb, "outcomes", "years"),
                "reward_hh_year": r,
                "reward_hh_year_sd_seeds": get(lb, "outcomes", "reward_per_household_year", "sd"),
                "normative_gap_closed": gap,
                "harm_per_year": get(lb, "outcomes", "harm_per_year"),
                "homes_lost_per_year": get(lb, "outcomes", "structures_destroyed_per_year"),
                "timely_share": get(lb, "outcomes", "timely_share"),
                "ds_share_mean": get(lb, "outcomes", "ds_share_mean"),
                "ms_per_decision": _pooled_ms(metrics, lb),
                "fallback_rate": get(lb, "outcomes", "fallback_rate")
                if get(lb, "outcomes", "fallback_rate") is not None
                else get(lb, "survey", "fallback_rate"),
            }
        )
    wide = pl.DataFrame(rows, infer_schema_length=None)
    fam_spread = _family_spread(sc, wide)
    return wide, _markdown(sc, wide, fam_spread)


def _pooled_ms(metrics: pl.DataFrame, label: str) -> float | None:
    r = metrics.filter(pl.col("backend") == label)
    d = float(r.filter(pl.col("metric") == "decisions")["value"].sum())
    s = float(r.filter(pl.col("metric") == "decide_seconds")["value"].sum())
    return 1000.0 * s / d if d else None


def _family_spread(sc: ScorecardConfig, wide: pl.DataFrame) -> pl.DataFrame:
    fams = wide.filter(pl.col("family") != "truth").group_by("family", maintain_order=True)
    return fams.agg(
        pl.len().alias("members"),
        pl.col("reward_hh_year").mean().alias("reward_mean"),
        pl.col("reward_hh_year").std().alias("reward_sd_members"),
        pl.col("policy_pass").mean().alias("policy_pass_mean"),
        pl.col("facts_pass").mean().alias("facts_pass_mean"),
    ).filter(pl.col("members") > 1)


def _frac(a: float | None, b: float | None, nd: int = 1) -> str:
    if a is None or b is None:
        return "–"
    return f"{a:.{nd}f}/{b:.0f}" if a != int(a) else f"{a:.0f}/{b:.0f}"


def _markdown(sc: ScorecardConfig, wide: pl.DataFrame, fams: pl.DataFrame) -> list[str]:
    head = [
        "Backend",
        "Facts passed",
        "Signs recovered",
        "JSD choice",
        "JSD mitigation",
        "Delay W1 (min)",
        "Policy effects",
        "Reward / hh-yr ($)",
        "Gap closed",
        "Harm / yr",
        "Homes lost / yr",
        "Timely",
        "DS share",
        "ms / decision",
        "Sample",
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    full_n = wide.filter(pl.col("backend") == "truth")["respondents"]
    full = full_n[0] if full_n.len() else None
    for r in wide.iter_rows(named=True):
        sample = []
        if r["survey_n_seeds"]:
            n = r["respondents"]
            tag = f"{r['survey_n_seeds']} truth seed(s) × {n:.0f} resp."
            sample.append(f"**{tag}**" if full is not None and n != full else tag)
        if r["outcome_n_seeds"]:
            tag = f"{r['outcome_n_seeds']} world seed(s) × {r['outcome_years']:.0f} yr"
            reduced = r["outcome_n_seeds"] < len(sc.world.outcome_seeds) or (
                r["outcome_years"] < sc.world.years
            )
            sample.append(f"**{tag}**" if reduced else tag)
        reward = _fmt(r["reward_hh_year"], 0)
        if r["reward_hh_year_sd_seeds"] is not None:
            reward += f" ± {_fmt(r['reward_hh_year_sd_seeds'], 0)}"
        gap = r["normative_gap_closed"]
        cells = [
            r["backend"],
            _frac(r["facts_pass"], r["facts_testable"]),
            _frac(r["signs_match"], r["signs_checked"]),
            _fmt(r["jsd_event_choice"], 3),
            _fmt(r["jsd_mitigation_year"], 3),
            _fmt(r["wasserstein_delay_min"], 1),
            _frac(r["policy_pass"], r["policy_total"]),
            reward,
            "–" if gap is None else f"{100 * gap:.0f}%",
            _fmt(r["harm_per_year"], 2),
            _fmt(r["homes_lost_per_year"], 2),
            _fmt(r["timely_share"], 2),
            _fmt(r["ds_share_mean"], 2),
            _fmt(r["ms_per_decision"], 3),
            "; ".join(sample) or "–",
        ]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    out = ["# Cross-paradigm scorecard", "", *lines, ""]
    if fams.height:
        out += [
            "Spread across family members (e.g. RL training seeds):",
            "",
            "| Family | Members | Reward / hh-yr mean | sd across members "
            "| Policy effects (mean) |",
            "|---|---|---|---|---|",
        ]
        for f in fams.iter_rows(named=True):
            out.append(
                f"| {f['family']} | {f['members']} | {_fmt(f['reward_mean'], 0)} | "
                f"{_fmt(f['reward_sd_members'], 0)} | {_fmt(f['policy_pass_mean'], 1)} |"
            )
        out.append("")
    out += [
        "Columns: facts passed of those testable, truth signs recovered by re-fitting the "
        "truth's MNL to the backend's survey answers (means over truth seeds), "
        "Jensen-Shannon divergence and Wasserstein distance from the truth's answers "
        "(0 = identical), policy expectations reproduced, reward per household-year "
        f"(± sd across world seeds), share of the gap from `{sc.normative_floor}` to the "
        f"mean of family `{sc.normative_ceiling}` closed (negative = worse than "
        f"`{sc.normative_floor}`), harm proxy (people caught or entrapped) per year. "
        "**Bold** sample = reduced budget.",
        "",
        *[f"- {c}" for c in CAVEATS],
        "",
    ]
    return out
