"""Have any decision backend answer a survey design, producing data in the
survey schema. Scored against the truth with the same fact suite (RQ1).

Each situation becomes an :class:`Observation` plus an :class:`ActionMask`
exactly as in the simulation, and goes through ``decide_batch`` (one batch per
year or per probe tick, so LLM backends can batch).

* Mitigation: one decision per respondent-year. As in the simulation a backend
  takes at most one action per year; every available action gets a row with
  ``taken`` true for the chosen one. In a synthetic design homes then change with the
  backend's own answers. In a real survey each year starts from the respondent's actual
  situation (``SurveyDesign.asked``), so a backend is never scored on a history it made up.
* Vignettes: the first decision is the ``choice``. The stated delay is *probed*:
  the same situation is put again tick by tick until the backend evacuates (at
  most ``truth.delay_probe_ticks``). Delay = minutes from the first decision to
  the decision to leave, so 0 for an immediate evacuation; a backend still
  waiting at the last probe is recorded at that time with ``delay_censored``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from gye_abm.agents.actions import (
    EVACUATE_ACTIONS,
    Action,
    ActionMask,
    DecisionKind,
    MaskState,
    build_mask,
)
from gye_abm.agents.observation import Observation, Profile
from gye_abm.backends.base import BaseBackend, check_decision
from gye_abm.config import Config, PolicyConfig, SubsidyPolicy
from gye_abm.policy.actors import Insurer
from gye_abm.policy.levers import gross_prices, net_prices, policy_context, subsidy_eligible
from gye_abm.seeding import Seeds, Stream
from gye_abm.truth.data import (
    SURVEY_RISK,
    Respondent,
    SurveyData,
    SurveyDesign,
    discount_policy,
    premium_saving,
)
from gye_abm.truth.schema import WARNING_LEVELS


def profile_of(r: Respondent) -> Profile:
    a = r.attrs
    return Profile(
        agent_type=r.agent_type,
        years_in_area=a.years_in_area,
        prior_fire_exp=a.prior_fire_exp,
        income_band=a.income_band,
        hh_size=a.group_size or a.hh_size or 1,
        mobility_limit=a.mobility_limit,
        risk_perception=a.risk_perception,
        has_vehicle=a.has_vehicle,
        structure_id=-1,
        lease_years=a.lease_years,
        seasonal=a.seasonal,
        share_present=a.share_present,
        property_manager=a.property_manager,
        stay_days=a.stay_days,
        familiarity=a.familiarity,
        lodging_type=a.lodging_type,
        group_size=a.group_size,
    )


def _policy(subsidy_pct: float, discount_pct: float = 0.0) -> PolicyConfig:
    return PolicyConfig(
        name=f"survey_subsidy_{subsidy_pct:g}",
        subsidy=SubsidyPolicy(share=subsidy_pct / 100),
        insurance=discount_policy(discount_pct).insurance,
    )


def _decide(
    backend: BaseBackend,
    obs: list[Observation],
    masks: list[ActionMask],
    rngs: list[np.random.Generator],
) -> list[Action]:
    if not obs:
        return []
    out = backend.decide_batch(obs, masks, rngs)
    return [check_decision(d, m, backend.name).action for d, m in zip(out, masks, strict=True)]


def answer_with_backend(
    backend: BaseBackend, design: SurveyDesign, cfg: Config, *, seed: int | None = None
) -> SurveyData:
    seed = design.seed if seed is None else seed
    seeds = Seeds(seed)
    people = {r.id: r for r in design.respondents}
    profiles = {r.id: profile_of(r) for r in design.respondents}
    rngs = {r.id: seeds.rng(Stream.SURVEY_BACKEND, r.id) for r in design.respondents}
    income = cfg.costs.income_by_band
    insurer = Insurer(cfg.insurer, PolicyConfig())
    tick_min = cfg.event.tick_minutes

    # ---------------------------------------------------------- mitigation
    state: dict[int, dict[str, Any]] = {
        r.id: {"ds": 0, "hardened": False, "go_bag": False}
        for r in design.respondents
        if r.agent_type != "tourist"
    }
    ctx = design.mitigation_contexts
    mit_rows: list[dict[str, Any]] = []
    for year in sorted(ctx["year"].unique().to_list()) if ctx.height else ():
        batch: list[tuple[int, ActionMask, dict[str, Any]]] = []
        obs: list[Observation] = []
        for row in ctx.filter(pl.col("year") == year).iter_rows(named=True):
            rid = row["id"]
            r, st = people[rid], state[rid]
            seen = None if design.asked is None else design.asked[(rid, year)]
            if seen is not None:
                st = state[rid] = {"ds": seen.ds, "hardened": seen.hardened, "go_bag": seen.go_bag}
            mask = build_mask(
                DecisionKind.MITIGATION,
                MaskState(
                    r.agent_type, ds_level=st["ds"], hardened=st["hardened"], go_bag=st["go_bag"]
                ),
            )
            if seen is not None:
                mask = ActionMask(
                    mask.kind,
                    tuple(
                        a for a in mask.allowed if a is Action.NO_ACTION or str(a) in seen.quoted
                    ),
                )
            if len(mask) == 1:
                continue
            disc = row.get("premium_discount_pct")
            pol = _policy(row["subsidy_pct"], disc or 0.0)
            gross = gross_prices(r.agent_type, st["ds"], r.attrs.property_manager, cfg.costs)
            if seen is not None:
                gross.update(seen.column("cost_usd"))  # the survey's own prices, if it gave any
                savings = seen.column("premium_saving_usd") or None
            elif disc is None:
                savings = None
            else:
                savings = {
                    str(a): premium_saving(cfg, r.agent_type, r.insured, st["ds"], str(a), disc)
                    for a in mask.allowed
                    if a is not Action.NO_ACTION
                }
            eligible = subsidy_eligible(r.agent_type, r.attrs.income_band, pol)
            premium = (
                cfg.insurer.renters_premium
                if r.agent_type == "renter"
                else insurer.premium(SURVEY_RISK, st["ds"])
            )
            obs.append(
                Observation(
                    agent_id=rid,
                    slot=rid,
                    kind=DecisionKind.MITIGATION,
                    year=year,
                    event_index=None,
                    tick=None,
                    tick_minutes=tick_min,
                    profile=profiles[rid],
                    income=float(income[r.attrs.income_band - 1]),
                    ds_level=st["ds"],
                    hardened=st["hardened"],
                    go_bag=st["go_bag"],
                    insured=r.insured,
                    insurable=True,
                    prepared=False,
                    defending=False,
                    location=(0, 0),
                    memory=(),
                    weather="normal",
                    share_neighbors_mitigated=row["neighbors_mitigated_pct"] / 100,
                    policy=policy_context(pol, r.agent_type, r.attrs.income_band),
                    prices=net_prices(gross, eligible, pol),
                    premium=premium,
                    premium_if_mitigated=premium - max((savings or {"": 0.0}).values()),
                )
            )
            batch.append((rid, mask, {**row, **gross, "savings": savings, "seen": seen}))
        actions = _decide(backend, obs, [b[1] for b in batch], [rngs[b[0]] for b in batch])
        for (rid, mask, info), act in zip(batch, actions, strict=True):
            st = state[rid]
            for a in mask.allowed:
                if a is Action.NO_ACTION:
                    continue
                key = {"id": rid, "action": str(a), "taken": a is act, "year": year}
                if info["seen"] is not None:  # same columns, same values as the survey
                    mit_rows.append({**key, **info["seen"].quoted[str(a)]})
                    continue
                mit_rows.append(
                    {
                        **key,
                        "neighbors_mitigated_pct": info["neighbors_mitigated_pct"],
                        "subsidy_pct": info["subsidy_pct"],
                        "cost_usd": float(info[str(a)]),
                        **(
                            {}
                            if info["savings"] is None
                            else {"premium_saving_usd": info["savings"].get(str(a), 0.0)}
                        ),
                    }
                )
            if act is Action.DS_FULL:
                st["ds"] = 2
            elif act is Action.DS_BASIC:
                st["ds"] = max(st["ds"], 1)
            elif act is Action.HARDEN:
                st["hardened"] = True
            elif act is Action.GO_BAG:
                st["go_bag"] = True
            elif (
                act is Action.ASK_LANDLORD
                and design.asked is None
                and design.landlord_u[(rid, year)] < cfg.landlords.compliance_p
            ):
                st["ds"] = max(st["ds"], 1)

    # ----------------------------------------------------------- vignettes
    ec = cfg.event
    dist = {"none": None, "smoke": ec.smoke_radius / 2, "flames": ec.flame_radius / 2}
    vigs = list(design.vignette_designs.iter_rows(named=True))
    vig_static = [
        (
            v["id"],
            v["vignette_id"],
            people[v["id"]].agent_type,
            profiles[v["id"]],
            float(income[people[v["id"]].attrs.income_band - 1]),
            people[v["id"]].insured,
            WARNING_LEVELS[v["warning_level"]],
            v["cues"] in ("smoke", "flames"),
            v["cues"] == "flames",
            dist[v["cues"]],
            v["neighbors_left_pct"] / 100,
            rngs[v["id"]],
        )
        for v in vigs
    ]
    choice: dict[int, str] = {}
    delay: dict[int, float] = {}
    prepared = [False] * len(vigs)
    active = list(range(len(vigs)))
    for t in range(1, cfg.truth.delay_probe_ticks + 1):
        obs, masks, idx, batch_rngs = [], [], [], []
        for k in active:
            rid, vid, atype, prof, inc, ins, lvl, smoke, flames, d_fire, share_nb, g = vig_static[k]
            prep = prepared[k]
            masks.append(
                build_mask(DecisionKind.EVENT, MaskState(atype, warning=lvl, prepared=prep))
            )
            obs.append(
                Observation(
                    agent_id=rid,
                    slot=rid,
                    kind=DecisionKind.EVENT,
                    year=0,
                    event_index=vid,
                    tick=t,
                    tick_minutes=tick_min,
                    profile=prof,
                    income=inc,
                    ds_level=0,
                    hardened=False,
                    go_bag=False,
                    insured=ins,
                    insurable=True,
                    prepared=prep,
                    defending=False,
                    location=(0, 0),
                    memory=(),
                    weather="dry",
                    smoke_visible=smoke,
                    flames_visible=flames,
                    dist_to_fire=d_fire,
                    share_neighbors_evacuated=share_nb,
                    warning=lvl,
                )
            )
            idx.append(k)
            batch_rngs.append(g)
        actions = _decide(backend, obs, masks, batch_rngs)
        still: list[int] = []
        for k, act in zip(idx, actions, strict=True):
            if t == 1:
                choice[k] = str(act)
            if act in EVACUATE_ACTIONS:
                delay[k] = (t - 1) * tick_min
            else:
                prepared[k] = prepared[k] or act is Action.PREPARE
                still.append(k)
        active = still
        if not active:
            break
    cap = (cfg.truth.delay_probe_ticks - 1) * tick_min
    vig_rows = [
        {
            **v,
            "choice": choice[k],
            "stated_delay_min": delay.get(k, cap),
            "delay_censored": k not in delay,
        }
        for k, v in enumerate(vigs)
    ]
    return SurveyData(
        {
            "respondents": design.respondents_table(),
            "mitigation_actions": pl.DataFrame(mit_rows),
            "vignettes": pl.DataFrame(vig_rows),
        },
        meta={"source": backend.name, "seed": seed},
    )
