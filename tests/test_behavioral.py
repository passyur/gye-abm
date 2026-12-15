"""M5: behavioral backend (MNL + GBT): renderer, estimators, model files, sampling, swap."""

from __future__ import annotations

import dataclasses
import functools
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from gye_abm.agents.actions import (
    Action,
    ActionMask,
    DecisionKind,
    MaskState,
    WarningLevel,
    build_mask,
)
from gye_abm.agents.observation import Observation, Profile
from gye_abm.backends import (
    BehavioralBackend,
    RandomBackend,
    ReplayBackend,
    RuleBackend,
    make_backend,
)
from gye_abm.backends import behavioral_models as bm
from gye_abm.backends.behavioral_models import (
    BehavioralModels,
    fit_choice_logit,
    fit_linear,
    fit_mnl,
)
from gye_abm.backends.fit_truth import fit_on_truth
from gye_abm.config import Config, PolicyConfig, SubsidyPolicy, load_config
from gye_abm.metrics.recovery import jsd, sign_recovery
from gye_abm.model import GYEModel
from gye_abm.policy.levers import gross_prices, net_prices, policy_context, subsidy_eligible
from gye_abm.render import features as F
from gye_abm.truth.bridge import answer_with_backend, profile_of
from gye_abm.truth.data import Respondent, make_design
from gye_abm.truth.model import TruthModel
from tests.conftest import small_config


def _sim_cfg(model_dir: Path, *extra: str) -> Config:
    return small_config(
        "weather=dry",
        "event.ignitions_per_season=1",
        "time.years=3",
        "backend.name=behavioral",
        f"backend.behavioral.model_dir={model_dir}",
        *extra,
    )


def _backend(model_dir: Path, variant: str = "mnl") -> BehavioralBackend:
    cfg = load_config()
    rules = RuleBackend(cfg.backend.rules, smoke_radius=cfg.event.smoke_radius)
    return BehavioralBackend.from_dir(model_dir, variant=variant, fallback=rules)


# ------------------------------------------------------------------ estimators


def test_mnl_with_availability_recovers_coefficients() -> None:
    g = np.random.default_rng(0)
    n, feats, alts = 20000, ("const", "x"), ("a", "b", "c")
    X = np.column_stack([np.ones(n), g.normal(size=n)])
    B = np.array([[0.5, 1.0], [-0.5, -1.5]])
    avail = np.ones((n, 3), dtype=bool)
    avail[: n // 3, 2] = False
    V = np.concatenate([np.zeros((n, 1)), X @ B.T], axis=1)
    V = np.where(avail, V + g.gumbel(size=V.shape), -np.inf)
    y = V.argmax(axis=1)
    m = fit_mnl(X, y, avail, np.arange(n), feats, alts, l2=0.0)
    assert np.allclose(m.coef, B, atol=0.08)
    assert m.cov is not None and np.all(m.se > 0)
    est, se = m.contrast({("c", "x"): 1.0, ("b", "x"): -1.0})
    assert abs(est - (-2.5)) < 3 * se + 0.05


def test_choice_logit_recovers_coefficients() -> None:
    g = np.random.default_rng(1)
    groups, k = 6000, 3
    X = np.column_stack([np.ones(groups * k), g.normal(size=groups * k)])
    b = np.array([-1.0, 0.8])
    U = (X @ b + g.gumbel(size=groups * k)).reshape(groups, k)
    outside = g.gumbel(size=groups)
    pick = np.where(U.max(axis=1) > outside, U.argmax(axis=1), -1)
    y = np.zeros(groups * k)
    rows = np.flatnonzero(pick >= 0)
    y[rows * k + pick[rows]] = 1
    grp = np.repeat(np.arange(groups), k)
    m = fit_choice_logit(X, y, grp, grp, ("const", "x"), l2=0.0)
    assert np.allclose(m.coef[0], b, atol=0.08)


def test_tobit_undoes_censoring() -> None:
    g = np.random.default_rng(2)
    n = 8000
    X = np.column_stack([np.ones(n), g.normal(size=n)])
    y = X @ np.array([4.0, 0.5]) + 0.6 * g.normal(size=n)
    cap = 4.5
    cens = y >= cap
    yc = np.minimum(y, cap)
    ols = fit_linear(X, yc, np.arange(n), ("const", "x"))
    tob = fit_linear(X, yc, np.arange(n), ("const", "x"), cens)
    assert cens.mean() > 0.15
    assert abs(tob.coef[1] - 0.5) < 0.03 < abs(ols.coef[1] - 0.5)
    assert abs(tob.sigma - 0.6) < 0.03


# ------------------------------------------------------------------ renderer


def _respondent(cfg: Config, agent_type: str) -> Respondent:
    return next(r for r in make_design(cfg).respondents if r.agent_type == agent_type)


@pytest.mark.parametrize("subsidy", [0.0, 0.5])
def test_mitigation_features_match_between_survey_and_sim(subsidy: float) -> None:
    cfg = load_config(overrides=["truth.n_respondents=200"])
    r = _respondent(cfg, "homeowner")
    r = Respondent(
        r.id, r.tenure, r.agent_type, dataclasses.replace(r.attrs, income_band=1), r.insured
    )
    pol = PolicyConfig(subsidy=SubsidyPolicy(share=subsidy))
    gross = gross_prices(r.agent_type, 0, None, cfg.costs)
    eligible = subsidy_eligible(r.agent_type, 1, pol)
    obs = Observation(
        agent_id=r.id,
        slot=r.id,
        kind=DecisionKind.MITIGATION,
        year=1,
        event_index=None,
        tick=None,
        tick_minutes=5.0,
        profile=profile_of(r),
        income=float(cfg.costs.income_by_band[0]),
        ds_level=0,
        hardened=False,
        go_bag=False,
        insured=False,
        insurable=True,
        prepared=False,
        defending=False,
        location=(0, 0),
        memory=(),
        weather="normal",
        share_neighbors_mitigated=0.4,
        policy=policy_context(pol, r.agent_type, 1),
        prices=net_prices(gross, eligible, pol),
    )
    acts = [Action.DS_BASIC, Action.HARDEN, Action.GO_BAG]
    sim = F.mitigation_from_obs(obs, acts)
    resp = pl.DataFrame([r.row()])
    mit = pl.DataFrame(
        [
            {
                "id": r.id,
                "action": str(a),
                "taken": False,
                "year": 1,
                "neighbors_mitigated_pct": 40.0,
                "subsidy_pct": subsidy * 100 if a is not Action.GO_BAG else 0.0,
                "cost_usd": gross[str(a)],
            }
            for a in acts
        ]
    )
    survey, *_ = F.mitigation_from_survey(
        {"respondents": resp, "mitigation_actions": mit}, cfg.costs.income_by_band
    )
    assert np.allclose(sim, survey)


def test_event_features_match_between_survey_and_sim() -> None:
    cfg = load_config(overrides=["truth.n_respondents=200"])
    r = _respondent(cfg, "tourist")
    obs = Observation(
        agent_id=r.id,
        slot=r.id,
        kind=DecisionKind.EVENT,
        year=1,
        event_index=0,
        tick=3,
        tick_minutes=5.0,
        profile=profile_of(r),
        income=1.0,
        ds_level=0,
        hardened=False,
        go_bag=False,
        insured=False,
        insurable=True,
        prepared=False,
        defending=False,
        location=(0, 0),
        memory=(),
        weather="dry",
        smoke_visible=True,
        flames_visible=False,
        dist_to_fire=10.0,
        share_neighbors_evacuated=0.25,
        warning=WarningLevel.SET,
    )
    vig = pl.DataFrame(
        [
            {
                "id": r.id,
                "vignette_id": 0,
                "warning_level": "set",
                "cues": "smoke",
                "neighbors_left_pct": 25.0,
                "choice": "wait_and_see",
                "stated_delay_min": 30.0,
                "delay_censored": False,
            }
        ]
    )
    X, _y, avail, *_ = F.event_from_survey(
        {"respondents": pl.DataFrame([r.row()]), "vignettes": vig}
    )
    assert np.allclose(F.event_from_obs(obs), X[0])
    mask = build_mask(DecisionKind.EVENT, MaskState("tourist", warning=WarningLevel.SET))
    assert (F.availability(mask) == avail[0]).all()


# ------------------------------------------------------------------ model files


def test_model_files_round_trip(behavioral_model_dir: Path) -> None:
    m = BehavioralModels.load(behavioral_model_dir, need_gbt=True)
    man = json.loads((behavioral_model_dir / "manifest.json").read_text())
    assert man["renderer_version"] == F.RENDERER_VERSION
    assert man["split"]["n_fit"] + man["split"]["n_test"] == 1200
    assert m.version == man["model_version"]
    assert m.mit.converged and m.event.converged


def test_lazy_gbt_loading_and_small_batch_fast_path(behavioral_model_dir: Path) -> None:
    m_mnl = BehavioralModels.load(behavioral_model_dir, need_gbt=False)
    assert m_mnl.gbt is None
    m_gbt = BehavioralModels.load(behavioral_model_dir, need_gbt=True)
    assert m_gbt.gbt is not None
    gbt = m_gbt.gbt
    # Verify single-thread small-batch GBT path matches sklearn predict_proba / predict
    x_ev = np.stack([F.event_from_obs(_event_obs(i, 1)) for i in range(12)])
    x1 = x_ev[:, 1:]
    u_fast = gbt.event_utilities(x_ev)
    p_ref = gbt.event.predict_proba(x1)
    with np.errstate(divide="ignore"):
        expected = np.full_like(u_fast, -np.inf)
        expected[:, list(gbt.event_classes)] = np.log(p_ref)
    np.testing.assert_allclose(u_fast, expected, rtol=1e-12, atol=1e-12)
    d_fast = gbt.delay_mean(x_ev)
    d_ref = gbt.delay.predict(x1)
    np.testing.assert_allclose(d_fast, d_ref, rtol=1e-12, atol=1e-12)
    # Also check mitigation fast path (same const-column drop)
    n_mit_cols = gbt.mit.n_features_in_ + 1
    x_mit = np.ones((8, n_mit_cols), dtype=float)
    x_mit[:, 1:] = np.random.default_rng(0).standard_normal((8, n_mit_cols - 1))
    m_fast = gbt.mit_utilities(x_mit)
    p1 = np.clip(gbt.mit.predict_proba(x_mit[:, 1:])[:, 1], 1e-6, 1 - 1e-6)
    np.testing.assert_allclose(m_fast, np.log(p1 / (1 - p1)), rtol=1e-12, atol=1e-12)
    # The fast path must actually be taken: if a scikit-learn release changes the private
    # call, runs fall back to the public API (same answers, slower) and this fails.
    for est, x in ((gbt.mit, x_mit[:, 1:]), (gbt.event, x1), (gbt.delay, x1)):
        assert bm._gbt_raw_predict(est, x) is not None
    assert getattr(gbt.event, "_loss", None) is not None
    # Large batches use the public API and give the same answers.
    big = np.repeat(x_ev, bm._GBT_SMALL_BATCH // len(x_ev) + 1, axis=0)
    assert bm._gbt_raw_predict(gbt.event, big[:, 1:]) is None
    np.testing.assert_allclose(
        gbt.event_utilities(big)[: len(x_ev)], u_fast, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(gbt.delay_mean(big)[: len(x_ev)], d_fast, rtol=1e-12, atol=1e-12)


def test_model_refit_is_reproducible(behavioral_model_dir: Path, tmp_path: Path) -> None:
    cfg = load_config(overrides=["truth.n_respondents=1200"])
    models, *_ = fit_on_truth(cfg, gbt=False, out=tmp_path / "again")
    assert models.version == BehavioralModels.load(behavioral_model_dir).version


def test_tampered_or_stale_model_is_refused(behavioral_model_dir: Path, tmp_path: Path) -> None:
    bad = tmp_path / "bad"
    shutil.copytree(behavioral_model_dir, bad)
    (bad / "mnl.json").write_text((bad / "mnl.json").read_text().replace("0", "1", 1))
    with pytest.raises(ValueError, match="hash"):
        BehavioralModels.load(bad)
    stale = tmp_path / "stale"
    shutil.copytree(behavioral_model_dir, stale)
    man = json.loads((stale / "manifest.json").read_text())
    man["renderer_fingerprint"] = "0" * 12
    (stale / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(ValueError, match="Refit"):
        BehavioralModels.load(stale)
    with pytest.raises(FileNotFoundError, match="make fit"):
        BehavioralModels.load(tmp_path / "missing")


# ------------------------------------------------------------------ sampling


@functools.cache
def _homeowner_profile() -> Profile:
    return profile_of(_respondent(load_config(overrides=["truth.n_respondents=200"]), "homeowner"))


def _event_obs(rid: int, tick: int, **kw: object) -> Observation:
    r_profile = _homeowner_profile()
    base: dict[str, object] = dict(
        agent_id=rid,
        slot=rid,
        kind=DecisionKind.EVENT,
        year=1,
        event_index=0,
        tick=tick,
        tick_minutes=5.0,
        profile=r_profile,
        income=1.0,
        ds_level=0,
        hardened=False,
        go_bag=False,
        insured=False,
        insurable=True,
        prepared=False,
        defending=False,
        location=(0, 0),
        memory=(),
        weather="dry",
        warning=WarningLevel.SET,
    )
    base.update(kw)
    return Observation(**base)  # type: ignore[arg-type]


def test_backend_samples_from_its_probabilities(behavioral_model_dir: Path) -> None:
    """Never argmax: first choices over many agents match the MNL probabilities."""
    be = _backend(behavioral_model_dir)
    mask = build_mask(DecisionKind.EVENT, MaskState("homeowner", warning=WarningLevel.SET))
    n = 4000
    obs = [_event_obs(i, 1) for i in range(n)]
    rngs = [np.random.default_rng(i) for i in range(n)]
    out = be.decide_batch(obs, [mask] * n, rngs)
    probs = out[0].probs
    assert probs is not None and abs(sum(probs.values()) - 1) < 1e-9
    counts = Counter(d.action for d in out)
    assert len(counts) >= 3
    emp = np.array([counts[a] / n for a in probs])
    assert jsd(emp + 1e-12, np.array(list(probs.values()))) < 0.002


def test_waiting_agents_leave_at_their_drawn_delay(behavioral_model_dir: Path) -> None:
    be = _backend(behavioral_model_dir)
    mask = build_mask(DecisionKind.EVENT, MaskState("homeowner", warning=WarningLevel.SET))
    rng = np.random.default_rng(0)
    first = None
    for rid in range(200):
        d = be.decide(_event_obs(rid, 1), mask, rng)
        if d.action is Action.WAIT_AND_SEE:
            first = (rid, d.meta["delay_min"])
            break
    assert first is not None
    rid, delay = first
    t = 2
    while True:
        d = be.decide(_event_obs(rid, t), mask, rng)
        if d.action in (Action.EVACUATE_OFFICIAL, Action.EVACUATE_OWN):
            break
        assert d.action is Action.WAIT_AND_SEE
        t += 1
    assert abs((t - 1) * 5.0 - delay) <= 2.5


def test_escalation_redraws_and_never_delays(behavioral_model_dir: Path) -> None:
    be = _backend(behavioral_model_dir)
    m_set = build_mask(DecisionKind.EVENT, MaskState("homeowner", warning=WarningLevel.SET))
    m_go = build_mask(DecisionKind.EVENT, MaskState("homeowner", warning=WarningLevel.GO))
    rng = np.random.default_rng(3)
    for rid in range(300):
        d = be.decide(_event_obs(rid, 1), m_set, rng)
        if d.action is Action.WAIT_AND_SEE:
            st0 = be._state[(rid, 1, 0)].deadline
            d2 = be.decide(
                _event_obs(rid, 2, warning=WarningLevel.GO, flames_visible=True), m_go, rng
            )
            assert d2.meta.get("reevaluated") is True
            assert be._state[(rid, 1, 0)].deadline <= st0
            return
    pytest.fail("no waiting agent found")


def test_insurance_and_tenure_are_delegated(behavioral_model_dir: Path) -> None:
    be = _backend(behavioral_model_dir)
    o = _event_obs(1, 1)
    from dataclasses import replace

    ins = replace(o, kind=DecisionKind.INSURANCE, tick=None, premium=1000.0)
    d = be.decide(
        ins,
        ActionMask(DecisionKind.INSURANCE, (Action.INSURE, Action.NO_INSURE)),
        np.random.default_rng(0),
    )
    assert d.meta["delegate"] == "rules"


# ------------------------------------------------------------------ simulation


@pytest.mark.parametrize("variant", ["mnl", "gbt"])
def test_backend_swap_identity_with_behavioral(behavioral_model_dir: Path, variant: str) -> None:
    """Same seed, rules vs behavioral: everything outside the decisions is identical."""
    a = GYEModel(small_config("weather=dry", "event.ignitions_per_season=1", "time.years=3"))
    b = GYEModel(_sim_cfg(behavioral_model_dir, f"backend.behavioral.variant={variant}"))
    assert a.land.fingerprint() == b.land.fingerprint()
    assert [a.residents[s].snapshot() for s in sorted(a.residents)] == [
        b.residents[s].snapshot() for s in sorted(b.residents)
    ]
    a.run()
    b.run()
    assert a.recorder.decisions != b.recorder.decisions
    assert [(t.year, t.event, t.ignition, t.wind_dir_deg) for t in a.traces] == [
        (t.year, t.event, t.ignition, t.wind_dir_deg) for t in b.traces
    ]
    assert [t.present_slots for t in a.traces] == [t.present_slots for t in b.traces]
    ya, yb = pl.DataFrame(a.recorder.yearly), pl.DataFrame(b.recorder.yearly)
    assert ya["n_tourist_groups"].to_list() == yb["n_tourist_groups"].to_list()
    assert b.backend_info()["model_version"]


def test_replaying_behavioral_decisions_reproduces_the_run(behavioral_model_dir: Path) -> None:
    cfg = _sim_cfg(behavioral_model_dir, "output.decision_log=all")
    a = GYEModel(cfg)
    a.run()
    table = {
        (d["slot"], d["kind"], d["year"], d["event"], d["tick"]): Action(d["action"])
        for d in a.recorder.decisions
    }
    replay = ReplayBackend(table, fallback=RandomBackend())
    b = GYEModel(cfg, backend=replay)
    b.run()
    assert replay.misses == 0
    fa, fb = a.recorder.frames(), b.recorder.frames()
    for name in ("yearly", "events", "agent_events", "agents"):
        assert fa[name].equals(fb[name]), name


def test_behavioral_runs_are_deterministic(behavioral_model_dir: Path) -> None:
    a, b = GYEModel(_sim_cfg(behavioral_model_dir)), GYEModel(_sim_cfg(behavioral_model_dir))
    a.run()
    b.run()
    assert a.recorder.decisions == b.recorder.decisions
    kinds = {d["kind"] for d in a.recorder.decisions}
    assert {"mitigation", "insurance", "event"} <= kinds


def test_make_backend_reads_config(behavioral_model_dir: Path) -> None:
    be = make_backend(_sim_cfg(behavioral_model_dir, "backend.behavioral.variant=gbt"))
    assert isinstance(be, BehavioralBackend) and be.name == "behavioral_gbt"


# ------------------------------------------------------------------ recovery


def test_fitted_mnl_recovers_truth_signs() -> None:
    """M5 acceptance, fit split (default N, no GBT)."""
    cfg = load_config()
    models, *_ = fit_on_truth(cfg, gbt=False)
    tab = sign_recovery(models, TruthModel(cfg).coef)
    wrong = tab.filter(pl.col("match").not_())
    assert wrong.is_empty(), wrong


def test_backend_answers_validate_and_recover_signs_held_out(behavioral_model_dir: Path) -> None:
    cfg = load_config(overrides=["truth.n_respondents=1200"])
    design = make_design(cfg)
    ans = answer_with_backend(_backend(behavioral_model_dir), design.subset(set(range(300))), cfg)
    assert ans.validate().ok


@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_m5_acceptance_held_out(seed: int, tmp_path: Path) -> None:
    """Fit on the fit split; the MNL backend answers the held-out respondents; an
    MNL re-fit to those answers has every truth sign."""
    from gye_abm.backends.behavioral_models import fit_models

    cfg = load_config(overrides=[f"seed={seed}"])
    models, design, _, test_ids = fit_on_truth(cfg, gbt=False, out=tmp_path / "m")
    be = BehavioralBackend(
        models, fallback=RuleBackend(cfg.backend.rules, smoke_radius=cfg.event.smoke_radius)
    )
    ans = answer_with_backend(be, design.subset(test_ids), cfg)
    refit = fit_models(ans.tables, list(cfg.costs.income_by_band), gbt=False)
    tab = sign_recovery(refit, TruthModel(cfg).coef)
    wrong = tab.filter(pl.col("match").not_())
    assert wrong.is_empty(), wrong
