"""M7: reward ledger, RL renderer, PettingZoo env, policies, PPO and the RL backend."""

from __future__ import annotations

import dataclasses
import json
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from gye_abm.agents.actions import ActionMask, DecisionKind, WarningLevel
from gye_abm.agents.observation import MemoryEntry, Observation
from gye_abm.backends import RLBackend, RuleBackend
from gye_abm.backends.base import BaseBackend, Decision, RngArg
from gye_abm.config import Config, PolicyConfig, load_config
from gye_abm.model import GYEModel
from gye_abm.policy.levers import policy_context
from gye_abm.render.features import EVENT_FEATURES, event_from_obs, event_from_obs_batch
from gye_abm.render.rl_features import (
    ACTIONS,
    DIST_SCALE_CELLS,
    IDLE_ACTION,
    KINDS,
    N_ACTIONS,
    N_FEATURES,
    POLICY_FEATURES,
    PRICED,
    RL_FEATURES,
    RL_RENDERER_V1,
    RL_RENDERER_VERSION,
    WEATHERS,
    mask_vector,
    rl_fingerprint,
    rl_obs,
    rl_obs_batch,
    visible_policies,
)
from gye_abm.render.rl_features import TYPES as RL_TYPES
from gye_abm.rl.env import GYEParallelEnv
from gye_abm.rl.policy import PolicySet
from gye_abm.rl.rollout import Samples, gae, run_episode
from gye_abm.run import run
from tests.conftest import small_config

HIDDEN = (16, 16)


def _cfg(*extra: str) -> Config:
    return small_config("weather=dry", "event.ignitions_per_season=1", "time.years=2", *extra)


@pytest.fixture(scope="module")
def policy_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An untrained (random-init) policy on disk: enough to test plumbing."""
    out = tmp_path_factory.mktemp("rl") / "untrained"
    PolicySet.init(HIDDEN, seed=0).save(out, extra={"train_seed": 0})
    return out


class _Recorder(RuleBackend):
    """Rules, but keeps every observation and mask it was asked about."""

    def __init__(self, cfg: Config) -> None:
        super().__init__(cfg.backend.rules, smoke_radius=cfg.event.smoke_radius)
        self.seen: list[tuple[Observation, ActionMask]] = []

    def decide_batch(
        self, obs: list[Observation], masks: list[ActionMask], rng: RngArg
    ) -> list[Decision]:
        self.seen += list(zip(obs, masks, strict=True))
        return super().decide_batch(obs, masks, rng)


def _random_actions(obs: dict[str, Any], agents: list[str], rng: np.random.Generator) -> dict:  # type: ignore[type-arg]
    return {n: int(rng.choice(np.flatnonzero(obs[n]["action_mask"]))) for n in agents}


# ---------------------------------------------------------------- reward ledger


def test_reward_accounting_changes_nothing_else() -> None:
    """Tracking per-agent reward (as the env does) must not move any outcome."""
    a, b = GYEModel(_cfg()), GYEModel(_cfg())
    b.reward.track_agents = True
    a.run()
    b.run()
    for name in ("yearly", "events", "agent_events", "decisions"):
        assert a.recorder.frames()[name].equals(b.recorder.frames()[name]), name
    assert a.reward.total == pytest.approx(b.reward.total)


def test_reward_components_match_the_outcomes() -> None:
    m = GYEModel(_cfg("time.years=3"))
    m.run()
    ae = m.recorder.frames()["agent_events"]
    y = m.recorder.frames()["yearly"]
    harmed = ae.filter(pl.col("caught") | pl.col("entrapped"))
    rc = m.cfg.reward
    assert float(y["reward_harm"].sum()) == pytest.approx(
        -rc.harm_per_person * float(harmed["persons"].sum())
    )
    departed = ae.filter(pl.col("evac_action").is_not_null())
    assert float(y["reward_evacuation"].sum()) == pytest.approx(
        -m.cfg.costs.evacuation_cost * departed.height
    )
    assert float(y["reward_total"].sum()) == pytest.approx(m.reward.total)
    s = m.recorder.summary()
    assert s["reward_total"] == pytest.approx(m.reward.total)
    assert s["reward_per_household_year"] < 0


def test_full_insurance_means_no_structure_loss_for_the_insured() -> None:
    """With coverage 1 an insured household loses nothing when its home burns."""
    m = GYEModel(_cfg("time.years=3", "insurer.coverage=1.0", "insurer.renters_premium=1.0"))
    m.run()
    y = m.recorder.frames()["yearly"]
    e = m.recorder.frames()["events"]
    lost = int(e["structures_destroyed"].sum())
    assert lost > 0
    # uninsured losses only: less than every destroyed residence at full value
    assert -float(y["reward_structure"].sum()) < lost * m.cfg.costs.structure_value


def test_risk_aversion_adds_a_penalty_only_when_set() -> None:
    a = GYEModel(_cfg("time.years=3"))
    b = GYEModel(_cfg("time.years=3", "reward.risk_aversion=0.001"))
    a.run()
    b.run()
    ya, yb = a.recorder.frames()["yearly"], b.recorder.frames()["yearly"]
    assert float(ya["reward_risk"].sum()) == 0.0
    assert float(yb["reward_risk"].sum()) < 0.0
    assert ya["reward_structure"].to_list() == yb["reward_structure"].to_list()


# ------------------------------------------------------------------- renderer


def test_rl_features_cover_every_kind_and_stay_in_range() -> None:
    cfg = _cfg()
    rec = _Recorder(cfg)
    GYEModel(cfg, backend=rec).run()
    kinds = Counter(o.kind for o, _ in rec.seen)
    assert set(kinds) == set(DecisionKind)
    X = np.stack([rl_obs(o) for o, _ in rec.seen])
    assert X.shape == (len(rec.seen), N_FEATURES) == (len(rec.seen), len(RL_FEATURES))
    assert np.isfinite(X).all()
    assert X.min() >= -3.0 and X.max() <= 3.0
    k = [RL_FEATURES.index(f"kind_{d}") for d in DecisionKind]
    assert (X[:, k].sum(axis=1) == 1).all()
    for _, m in rec.seen[:500]:
        v = mask_vector(m)
        assert {ACTIONS[i] for i in np.flatnonzero(v)} == set(m.allowed)
    # distance is only known while smoke is visible
    ev = [(o, rl_obs(o)) for o, _ in rec.seen if o.kind is DecisionKind.EVENT]
    j = RL_FEATURES.index("fire_dist")
    assert all(x[j] == 1.0 for o, x in ev if not o.smoke_visible)


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(min(max(x, lo), hi))


def _reference_rl_obs(o: Observation, version: str) -> np.ndarray:
    """The original, readable encoder (before the hard-coded fast path). Kept as the
    reference: change both together, and bump RL_RENDERER_VERSION."""
    p = o.profile
    income = max(o.income, 1.0)
    mem = o.memory
    count = {k: sum(1 for m in mem if m.kind == k) for k in ("fire_nearby", "warned", "evacuated")}
    fires = [m.year for m in mem if m.kind == "fire_nearby"]
    premium, saving = o.premium, o.premium - o.premium_if_mitigated
    if version != RL_RENDERER_V1 and o.kind is DecisionKind.EVENT:
        premium = saving = 0.0
    d = o.dist_to_fire
    fire_dist = _clip(d / DIST_SCALE_CELLS) if (o.smoke_visible and d is not None) else 1.0
    hours = (o.tick or 0) * o.tick_minutes / 60.0
    pol = o.policy
    if pol is None:
        pol_in = [0.0] * len(POLICY_FEATURES)
    else:
        raw = {
            "pol_subsidy": pol.subsidy_share * pol.subsidy_eligible,
            "pol_insurance_discount": pol.insurance_discount,
            "pol_code_p": pol.code_enforcement_p,
            "pol_landlord_req": pol.landlord_requirement_share,
            "pol_tourist_alerts": float(pol.tourist_alerts),
        }
        if version != RL_RENDERER_V1:
            seen = visible_policies(p.agent_type, o.kind)
            raw = {k: v if k in seen else 0.0 for k, v in raw.items()}
        pol_in = [raw[k] for k in POLICY_FEATURES]
    v = [
        *(float(o.kind is k) for k in KINDS),
        *(float(p.agent_type == t) for t in RL_TYPES),
        _clip(o.income / 100_000.0, 0.0, 3.0),
        _clip((p.group_size or p.hh_size) / 5.0, 0.0, 2.0),
        _clip(p.years_in_area / 20.0, 0.0, 2.0),
        float(p.prior_fire_exp),
        (p.risk_perception - 3.0) / 2.0,
        float(p.mobility_limit),
        float(p.has_vehicle),
        _clip((p.lease_years or 0.0) / 5.0),
        float(p.share_present or 0.0),
        float(bool(p.property_manager)),
        (p.familiarity or 0) / 5.0,
        float(p.lodging_type == "camp"),
        o.ds_level / 2.0,
        float(o.hardened),
        float(o.go_bag),
        float(o.insured),
        float(o.insurable),
        float(o.prepared),
        float(o.defending),
        float(o.lost_home_this_year),
        *(_clip(o.prices.get(str(a), 0.0) / income, 0.0, 2.0) for a in PRICED),
        _clip(10.0 * premium / income, 0.0, 3.0),
        _clip(10.0 * saving / income, -1.0, 1.0),
        _clip(count["fire_nearby"] / 3.0, 0.0, 2.0),
        _clip(count["warned"] / 3.0, 0.0, 2.0),
        _clip(count["evacuated"] / 3.0, 0.0, 2.0),
        float(any(m.kind == "caught" for m in mem)),
        float(any(m.kind == "lost_home" for m in mem)),
        _clip((o.year - max(fires)) / 10.0) if fires else 1.0,
        *pol_in,
        *(float(o.weather == w) for w in WEATHERS),
        _clip(hours / 6.0, 0.0, 2.0),
        float(o.warning >= WarningLevel.READY),
        float(o.warning >= WarningLevel.SET),
        float(o.warning >= WarningLevel.GO),
        float(o.smoke_visible),
        float(o.flames_visible),
        fire_dist,
        float(o.share_neighbors_evacuated),
        float(o.share_neighbors_mitigated),
    ]
    return np.asarray(v, dtype=np.float32)


def test_fast_rl_encoder_matches_the_original_under_every_policy() -> None:
    """rl_obs and rl_obs_batch hard-code columns; pin them to the original encoder, on
    real observations re-posed under every policy file and both renderer versions."""
    cfg = _cfg("time.years=3")
    rec = _Recorder(cfg)
    GYEModel(cfg, backend=rec).run()
    base = [o for o, _ in rec.seen]
    obs = list(base)
    for f in sorted(Path("configs/policies").glob("*.yaml")):
        pol = load_config([f]).policy
        for o in base[::7]:
            ctx = policy_context(pol, o.profile.agent_type, o.profile.income_band)
            obs.append(dataclasses.replace(o, policy=ctx))
    # edge cases real runs rarely reach: every clip bound, missing distance, long memory
    for o in base[::50]:
        obs += [
            dataclasses.replace(o, income=0.0, premium=5e5, premium_if_mitigated=9e5),
            dataclasses.replace(o, income=1e7, premium=-1.0, premium_if_mitigated=-3.0),
            dataclasses.replace(o, smoke_visible=True, dist_to_fire=None, tick=10_000),
            dataclasses.replace(o, smoke_visible=True, dist_to_fire=-5.0, tick=0),
            dataclasses.replace(
                o,
                year=o.year + 30,
                memory=tuple(
                    MemoryEntry(year=y, kind=k)
                    for y in range(9)
                    for k in ("fire_nearby", "warned", "evacuated", "caught", "lost_home")
                ),
            ),
        ]
    assert {o.kind for o in obs} == set(DecisionKind)
    for ver in (RL_RENDERER_V1, RL_RENDERER_VERSION):
        want = np.stack([_reference_rl_obs(o, ver) for o in obs])
        np.testing.assert_array_equal(np.stack([rl_obs(o, ver) for o in obs]), want)
        np.testing.assert_array_equal(rl_obs_batch(obs, ver), want)


def test_event_feature_batch_matches_one_at_a_time() -> None:
    cfg = _cfg("time.years=3")
    rec = _Recorder(cfg)
    GYEModel(cfg, backend=rec).run()
    ev = [o for o, _ in rec.seen if o.kind is DecisionKind.EVENT]
    assert ev and any(o.flames_visible for o in ev) and any(o.warning for o in ev)
    want = np.stack([event_from_obs(o) for o in ev])
    np.testing.assert_array_equal(event_from_obs_batch(ev, range(len(ev))), want)
    idx = list(range(len(ev)))[::-3]  # any subset, in any order
    np.testing.assert_array_equal(event_from_obs_batch(ev, idx), want[idx])
    assert event_from_obs_batch(ev, []).shape == (0, len(EVENT_FEATURES))


def test_rl_fingerprints_are_pinned() -> None:
    # version 1 is what the M7 and M8 policies on disk were trained with
    assert rl_fingerprint(RL_RENDERER_V1) == "0278fccb4aed"
    assert rl_fingerprint() == "5b2d88cdd6d6"


def test_a_policy_reaches_only_the_agents_it_can_affect() -> None:
    """Swap the policy in force under the same observation: the encoding may change only
    where that policy can change the agent's own costs or options."""
    cfg = _cfg()
    rec = _Recorder(cfg)
    GYEModel(cfg, backend=rec).run()
    seen = [o for o, _ in rec.seen]
    code = {"code": {"required_ds": "basic", "enforcement_p": 0.3}}
    levers: dict[str, tuple[dict[str, Any], set[str]]] = {
        "code": (code, {"homeowner", "second_home"}),
        "subsidy": ({"subsidy": {"share": 0.5}}, {"homeowner", "second_home"}),
        "discount": ({"insurance": {"discount": 0.3}}, {"homeowner", "second_home"}),
        "landlord": ({"landlord": {"share_covered": 0.5}}, {"renter"}),
        "alerts": ({"tourist_alerts": {"tourist_reach": 0.9}}, {"tourist"}),
    }
    for name, (lever, affected) in levers.items():
        pol = PolicyConfig.model_validate(lever)
        reached = set()
        for o in seen:
            p = o.profile
            ctx = policy_context(pol, p.agent_type, p.income_band)
            kw: dict[str, Any] = {"policy": ctx}
            if name == "discount" and p.agent_type in affected:
                kw["premium"] = 0.7 * o.premium  # what an owner's premium would fall to
            other = dataclasses.replace(o, **kw)
            if not np.array_equal(rl_obs(o), rl_obs(other)):
                reached.add((p.agent_type, o.kind is DecisionKind.EVENT))
        # tourists only ever decide during a fire; for everyone else a fire hides them all
        assert reached == {(t, t == "tourist") for t in affected}, name


def test_version_1_policies_still_see_what_they_were_trained_on(tmp_path: Path) -> None:
    v1 = {
        "renderer_version": RL_RENDERER_V1,
        "renderer_fingerprint": rl_fingerprint(RL_RENDERER_V1),
    }
    pols = PolicySet.init(HIDDEN, seed=0)
    pols.save(tmp_path / "old", extra=v1)
    pols.save(tmp_path / "new")
    old, new = (RLBackend.from_dir(tmp_path / n) for n in ("old", "new"))
    assert (old.renderer_version, new.renderer_version) == (RL_RENDERER_V1, RL_RENDERER_VERSION)
    cfg = _cfg("policy.code.required_ds=basic", "policy.code.enforcement_p=0.3")
    rec = _Recorder(cfg)
    GYEModel(cfg, backend=rec).run()
    tourists = [(o, m) for o, m in rec.seen if o.profile.agent_type == "tourist"][:50]
    obs, masks = [list(x) for x in zip(*tourists, strict=True)]
    bare = [dataclasses.replace(o, policy=None) for o in obs]

    def probs(b: RLBackend, o: list[Observation]) -> list[Any]:
        return [d.probs for d in b.decide_batch(o, masks, np.random.default_rng(0))]

    assert probs(old, obs) != probs(old, bare)
    assert probs(new, obs) == probs(new, bare)


# ------------------------------------------------------------------------ env


def test_env_passes_the_pettingzoo_parallel_api_test() -> None:
    from pettingzoo.test import parallel_api_test

    env = GYEParallelEnv(_cfg("time.years=1"))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        parallel_api_test(env, num_cycles=100_000)
    assert [str(x.message) for x in w] == []


def test_env_rewards_add_up_to_the_ledger_and_runs_repeat() -> None:
    def play(seed: int) -> tuple[list[float], float, Any]:
        env = GYEParallelEnv(_cfg())
        rng = np.random.default_rng(0)
        obs, infos = env.reset(seed=seed)
        totals, reasons = [], Counter()
        while env.agents:
            obs, rew, term, trunc, infos = env.step(_random_actions(obs, env.agents, rng))
            totals.append(sum(rew.values()))
            for n, i in infos.items():
                if "exit_reason" in i:
                    reasons[(i["exit_reason"], term[n], trunc[n])] += 1
        assert env.unassigned_reward == 0.0
        assert sum(totals) == pytest.approx(env.model.reward.total)
        env.close()
        return totals, env.model.reward.total, reasons

    a, b = play(5), play(5)
    assert a[0] == b[0]
    reasons = a[2]
    assert reasons[("season_end", True, False)] > 0  # tourists terminate
    assert all(not (r in ("move", "turnover") and term) for (r, term, _) in reasons)


def test_env_only_deciding_agents_have_real_choices() -> None:
    env = GYEParallelEnv(_cfg("time.years=1"))
    obs, infos = env.reset(seed=1)
    seen_kinds = set()
    for _ in range(30):
        if not env.agents:
            break
        deciding = set(env.deciding)
        assert deciding == {n for n in env.agents if infos[n]["deciding"]}
        for n in env.agents:
            if n not in deciding:
                assert (
                    obs[n]["action_mask"].tolist()
                    == np.eye(N_ACTIONS, dtype=int)[IDLE_ACTION].tolist()
                )
            else:
                seen_kinds.add(infos[n]["kind"])
        obs, *_, infos = env.step(_random_actions(obs, env.agents, np.random.default_rng(0)))
    assert {"mitigation", "insurance"} <= seen_kinds
    with pytest.raises(ValueError, match="outside its mask"):
        obs, infos = env.reset(seed=1)
        bad = dict.fromkeys(env.agents, IDLE_ACTION)  # the no-op is illegal for deciders
        env.step(bad)
    env.close()


def test_env_reset_midway_starts_a_fresh_run() -> None:
    env = GYEParallelEnv(_cfg("time.years=1"))
    obs, _ = env.reset(seed=2)
    first = sorted(env.agents)
    for _ in range(3):
        obs, *_ = env.step(_random_actions(obs, env.agents, np.random.default_rng(0)))
    obs, _ = env.reset(seed=2)
    assert sorted(env.agents) == first
    env.close()


# ---------------------------------------------------------------- policy / ppo


def test_policy_save_load_round_trip(tmp_path: Path) -> None:
    p = PolicySet.init(HIDDEN, seed=3)
    p.save(tmp_path / "p")
    q = PolicySet.load(tmp_path / "p")
    x = np.random.default_rng(0).standard_normal((5, N_FEATURES)).astype(np.float32)
    for t in ("homeowner", "tourist"):
        assert np.array_equal(p[t].logits(x), q[t].logits(x))
        assert np.array_equal(p[t].value(x), q[t].value(x))
    m = json.loads((tmp_path / "p" / "manifest.json").read_text())
    assert "normative" in m["framing"]


def test_policy_load_refuses_other_features_or_tampered_weights(tmp_path: Path) -> None:
    PolicySet.init(HIDDEN, seed=3).save(tmp_path / "p")
    mpath = tmp_path / "p" / "manifest.json"
    m = json.loads(mpath.read_text())
    mpath.write_text(json.dumps({**m, "renderer_fingerprint": "000000000000"}))
    with pytest.raises(ValueError, match="Retrain"):
        PolicySet.load(tmp_path / "p")
    mpath.write_text(json.dumps({**m, "policy_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="hash"):
        PolicySet.load(tmp_path / "p")
    with pytest.raises(FileNotFoundError, match="train-rl"):
        PolicySet.load(tmp_path / "missing")


def test_numpy_and_torch_forward_passes_agree() -> None:
    torch = pytest.importorskip("torch")
    from gye_abm.rl.ppo import nets_from_policy, policy_from_nets

    p = PolicySet.init(HIDDEN, seed=4)
    nets = nets_from_policy(p)
    x = np.random.default_rng(1).standard_normal((7, N_FEATURES)).astype(np.float32)
    with torch.no_grad():
        tl = nets["renter"].actor(torch.from_numpy(x)).numpy()
        tv = nets["renter"].critic(torch.from_numpy(x)).numpy()[:, 0]
    np.testing.assert_allclose(tl, p["renter"].logits(x), rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(tv, p["renter"].value(x), rtol=1e-4, atol=1e-6)
    q = policy_from_nets(nets, HIDDEN, {})
    for t in ("homeowner", "renter"):
        for part in ("actor", "critic"):
            for (W1, b1), (W2, b2) in zip(
                getattr(q[t], part).layers, getattr(p[t], part).layers, strict=True
            ):
                np.testing.assert_array_equal(W1, W2)  # weights survive the round trip exactly
                np.testing.assert_array_equal(b1, b2)


def test_gae_discounts_by_elapsed_time() -> None:
    r = np.array([0.0, -1.0])
    v = np.array([0.5, 0.2])
    t = np.array([0.0, 2.0])  # two years apart
    g, lam = 0.9, 0.5
    adv, ret = gae(r, v, t, end_value=0.0, end_time=None, gamma_year=g, lam=lam)
    d1 = -1.0 + 0.0 - 0.2  # terminal
    d0 = 0.0 + g**2 * 0.2 - 0.5
    assert adv[1] == pytest.approx(d1)
    assert adv[0] == pytest.approx(d0 + g**2 * lam * d1)
    np.testing.assert_allclose(ret, adv + v)
    # truncated: bootstrap from end_value, discounted to end_time
    adv2, _ = gae(r, v, t, end_value=1.0, end_time=3.0, gamma_year=g, lam=lam)
    assert adv2[1] == pytest.approx(-1.0 + g * 1.0 - 0.2)


def test_run_episode_produces_consistent_samples() -> None:
    pols = PolicySet.init(HIDDEN, seed=5)
    kw = {"years": 1, "gamma_year": 0.97, "lam": 0.95, "reward_scale": 1e5}
    a, sa = run_episode(_cfg(), pols, world_seed=7, sample_seed=1, **kw)
    b, sb = run_episode(_cfg(), pols, world_seed=7, sample_seed=1, **kw)
    assert sa == sb
    for t, s in a.items():
        n = len(s.a)
        assert s.x.shape == (n, N_FEATURES) and s.m.shape == (n, N_ACTIONS)
        assert (s.m[np.arange(n), s.a] == 1).all()  # every action was allowed
        assert np.isfinite(s.adv).all() and np.isfinite(s.ret).all()
        np.testing.assert_array_equal(s.adv, b[t].adv)
    assert sa["decisions"] == sum(len(s.a) for s in a.values())
    assert sa["unassigned_reward"] == 0.0


def test_run_episode_with_human_anchor_and_device_resolution(
    behavioral_model_dir: Path,
) -> None:
    from gye_abm.backends.anchor import HumanAnchor

    cfg = _cfg()
    pols = PolicySet.init(HIDDEN, seed=5)
    kw = {"years": 1, "gamma_year": 0.97, "lam": 0.95, "reward_scale": 1e5, "kl_dollars": 1000.0}
    a, sa = run_episode(
        cfg,
        pols,
        world_seed=7,
        sample_seed=2,
        anchor=HumanAnchor.from_config(cfg, behavioral_model_dir, variant="mnl", lapse=1e-3),
        **kw,
    )
    b, sb = run_episode(
        cfg,
        pols,
        world_seed=7,
        sample_seed=2,
        anchor=HumanAnchor.from_config(cfg, behavioral_model_dir, variant="mnl", lapse=1e-3),
        **kw,
    )
    assert sa == sb
    assert sa["human_kl"] > 0.0
    assert sa["unassigned_reward"] == 0.0
    for t in a:
        np.testing.assert_array_equal(a[t].adv, b[t].adv)
        np.testing.assert_array_equal(a[t].ret, b[t].ret)

    torch = pytest.importorskip("torch")
    from gye_abm.rl.ppo import nets_from_policy, policy_from_nets, resolve_torch_device

    assert resolve_torch_device("cpu") == torch.device("cpu")
    dev = resolve_torch_device("auto")
    assert dev.type in ("cpu", "cuda")
    nets = nets_from_policy(pols)
    exported = policy_from_nets(nets, HIDDEN, {})
    for t in ("homeowner", "tourist"):
        np.testing.assert_array_equal(exported[t].actor.layers[0][0], pols[t].actor.layers[0][0])


def _env_episode(
    cfg: Config,
    policies: PolicySet,
    *,
    years: int,
    world_seed: int,
    sample_seed: int,
    gamma_year: float,
    lam: float,
    reward_scale: float,
    anchor: Any = None,
    kl_dollars: float = 0.0,
) -> tuple[dict[str, Samples], dict[str, Any], int]:
    """The original rollout, driven through :class:`GYEParallelEnv` step by step.

    ``run_episode`` now runs the model directly and repeats the env's reward crediting
    (``drain_and_credit``) for speed. This is the reference it must match. Also returns
    how many trajectories were truncated, so a test can check that case was reached."""
    from gye_abm.backends.anchor import kl
    from gye_abm.render.rl_features import ACTIONS
    from gye_abm.rl.env import IDLE_ACTION
    from gye_abm.rl.policy import TYPES as POLICY_TYPES
    from gye_abm.rl.rollout import SUMMARY_KEYS, _Step, _Traj

    env = GYEParallelEnv(cfg, years=years)
    rng = np.random.default_rng(sample_seed)
    trajs: dict[str, _Traj] = {}
    dropped = 0.0
    n_decisions = 0
    kl_total = 0.0
    n_trunc = 0
    obs, infos = env.reset(seed=world_seed)
    while env.agents:
        actions = dict.fromkeys(env.agents, IDLE_ACTION)
        by_type: dict[str, list[str]] = {}
        for n in env.deciding:
            by_type.setdefault(infos[n]["agent_type"], []).append(n)
        batch_obs, batch_masks = env.batch
        prior_of: dict[str, np.ndarray] = {}
        if anchor is not None:
            prior_of = dict(
                zip(env.deciding, anchor.log_probs(batch_obs, batch_masks), strict=True)
            )
        for t, names in by_type.items():
            X = np.stack([obs[n]["observation"] for n in names])
            M = np.stack([obs[n]["action_mask"] for n in names])
            G = rng.gumbel(size=(len(names), N_ACTIONS))
            if anchor is None:
                B = np.zeros((len(names), N_ACTIONS), np.float32)
                a, lp, _ = policies.act(t, X, M, G)
                K = np.zeros(len(names))
            else:
                B = np.stack([prior_of[n] for n in names])
                a, lp, logp = policies.act(t, X, M, G, B)
                K = kl(logp, B, M)
                kl_total += float(K.sum())
            v = policies[t].value(X)
            for j, n in enumerate(names):
                tr = trajs.setdefault(n, _Traj(t))
                tr.steps.append(
                    _Step(
                        X[j],
                        M[j],
                        int(a[j]),
                        float(lp[j]),
                        float(v[j]),
                        infos[n]["time"],
                        B[j],
                        float(K[j]),
                    )
                )
                actions[n] = int(a[j])
            n_decisions += len(names)
        if anchor is not None:
            anchor.commit(batch_obs, [ACTIONS[actions[n]] for n in env.deciding])
        obs, rewards, _, truncs, infos = env.step(actions)
        for n, r in rewards.items():
            if r == 0.0:
                continue
            open_tr = trajs.get(n)
            if open_tr is None or not open_tr.steps:
                dropped += r
            else:
                open_tr.steps[-1].r += r / reward_scale
        for n, done in truncs.items():
            if done and n in trajs:
                kind = infos[n]["agent_type"]
                trajs[n].end_value = float(policies[kind].value(obs[n]["observation"][None])[0])
                trajs[n].end_time = infos[n]["time"]
                n_trunc += 1

    parts: dict[str, list[Samples]] = {}
    for tr in trajs.values():
        s = tr.steps
        rew = np.array([x.r for x in s])
        val = np.array([x.v for x in s])
        tim = np.array([x.t for x in s])
        if kl_dollars > 0 and len(s) > 1:
            later = gamma_year ** np.diff(tim) * np.array([x.kl for x in s[1:]])
            rew[:-1] -= kl_dollars / reward_scale * later
        adv, ret = gae(rew, val, tim, tr.end_value, tr.end_time, gamma_year, lam)
        parts.setdefault(tr.agent_type, []).append(
            Samples(
                np.stack([x.x for x in s]),
                np.stack([x.m for x in s]),
                np.array([x.a for x in s], np.int64),
                np.array([x.logp for x in s], np.float32),
                adv.astype(np.float32),
                ret.astype(np.float32),
                np.stack([x.prior for x in s]),
            )
        )
    out = {
        t: Samples.concat(parts[t]) if t in parts else Samples.empty(N_FEATURES)
        for t in POLICY_TYPES
    }
    summary = env.model.recorder.summary()
    stats: dict[str, Any] = {k: summary.get(k) for k in SUMMARY_KEYS}
    stats.update(
        world_seed=world_seed,
        decisions=n_decisions,
        dropped_reward=dropped,
        unassigned_reward=env.unassigned_reward,
        human_kl=kl_total / max(n_decisions, 1),
    )
    env.close()
    return out, stats, n_trunc


@pytest.mark.parametrize("human", [False, True], ids=["plain", "human"])
def test_direct_rollout_matches_the_env_driven_one(human: bool, behavioral_model_dir: Path) -> None:
    """Training rollouts skip the PettingZoo env but must give the same samples to the bit:
    every reward credited to the same decision, the same truncation bootstraps, the same KL."""
    from gye_abm.backends.anchor import HumanAnchor

    cfg = _cfg("time.years=3")
    pols = PolicySet.init(HIDDEN, seed=11)
    kw: dict[str, Any] = {"years": 3, "gamma_year": 0.97, "lam": 0.95, "reward_scale": 1e5}
    if human:
        kw["kl_dollars"] = 1000.0
    truncated = 0
    for world_seed in (3, 8):

        def anchor() -> Any:
            if not human:
                return None
            return HumanAnchor.from_config(cfg, behavioral_model_dir, variant="mnl", lapse=1e-3)

        got, got_stats = run_episode(
            cfg, pols, world_seed=world_seed, sample_seed=4, anchor=anchor(), **kw
        )
        ref, ref_stats, n_trunc = _env_episode(
            cfg, pols, world_seed=world_seed, sample_seed=4, anchor=anchor(), **kw
        )
        truncated += n_trunc
        assert got_stats == ref_stats
        for t in ref:
            for f in Samples.FIELDS:
                np.testing.assert_array_equal(
                    getattr(got[t], f), getattr(ref[t], f), err_msg=f"{t}.{f}"
                )
        assert sum(len(s.a) for s in ref.values()) > 0
    assert truncated > 0  # moves, turnover or the run's end were reached


def test_ppo_trains_and_saves_a_loadable_policy(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from gye_abm.rl.ppo import PPOConfig, train

    cfg = PPOConfig(
        env_configs=[],
        env_overrides=[
            "weather=dry",
            "event.ignitions_per_season=1",
            "landscape.rows=80",
            "landscape.cols=80",
            "landscape.n_residences=60",
            "landscape.n_lodging=3",
            "landscape.n_campsites=6",
            "event.ignition_min_dist_cells=8",
            "event.ignition_max_dist_cells=20",
        ],
        train_years=1,
        iterations=2,
        episodes_per_iter=2,
        workers=1,
        hidden=list(HIDDEN),
        minibatch=256,
        checkpoint_every=1,
    )
    pols, history = train(cfg, train_seed=0, out=tmp_path)
    assert len(history) == 2
    assert history[-1]["n_homeowner"] > 0
    pols.save(tmp_path / "final")
    loaded = PolicySet.load(tmp_path / "final")
    assert loaded.meta["train_seed"] == 0
    assert (tmp_path / "checkpoints" / "iter_0002" / "policy.npz").exists()
    with pytest.raises(ValueError, match="collides"):
        PPOConfig(eval_seeds=[1_000_000]).world_seed(0, 0, 0)


# -------------------------------------------------------------------- backend


def test_rl_backend_respects_masks_and_draws_a_fixed_number(policy_dir: Path) -> None:
    cfg = _cfg()
    rec = _Recorder(cfg)
    GYEModel(cfg, backend=rec).run()
    pairs = rec.seen[::7][:400]
    obs = [o for o, _ in pairs]
    masks = [m for _, m in pairs]
    be = RLBackend.from_dir(policy_dir)
    rngs = [np.random.default_rng(i) for i in range(len(obs))]
    out = be.decide_batch(obs, masks, rngs)
    assert all(d.action in m for d, m in zip(out, masks, strict=True))
    assert all(abs(sum(d.probs.values()) - 1) < 1e-5 for d in out if d.probs)
    # each decision used exactly one Gumbel vector
    for i, g in enumerate(rngs):
        ref = np.random.default_rng(i)
        ref.gumbel(size=N_ACTIONS)
        assert g.random() == ref.random()
    again = be.decide_batch(obs, masks, [np.random.default_rng(i) for i in range(len(obs))])
    assert [d.action for d in out] == [d.action for d in again]
    greedy = RLBackend.from_dir(policy_dir, deterministic=True)
    for d in greedy.decide_batch(obs, masks, [np.random.default_rng(0)] * len(obs)):
        assert d.probs is not None
        assert d.probs[d.action] == max(d.probs.values())


def test_rl_backend_swap_identity(policy_dir: Path) -> None:
    a = GYEModel(_cfg())
    b = GYEModel(_cfg("backend.name=rl", f"backend.rl.model_dir={policy_dir}"))
    assert isinstance(b.backend, BaseBackend) and b.backend.name == "rl"
    a.run()
    b.run()
    assert [(t.year, t.event, t.ignition, t.wind_dir_deg, t.present_slots) for t in a.traces] == [
        (t.year, t.event, t.ignition, t.wind_dir_deg, t.present_slots) for t in b.traces
    ]
    assert a.recorder.decisions != b.recorder.decisions


def test_rl_run_writes_manifest_with_framing(policy_dir: Path, tmp_path: Path) -> None:
    cfg = _cfg("time.years=1", "backend.name=rl", f"backend.rl.model_dir={policy_dir}")
    out = run(cfg, tmp_path, run_id="rl_run")
    m = json.loads((out / "manifest.json").read_text())
    assert m["backend"]["name"] == "rl"
    assert "normative" in m["backend"]["framing"]
    assert m["backend"]["policy_sha256"]
    o = pl.read_parquet(out / "outcomes.parquet")
    assert o["reward_total"][0] < 0


@pytest.mark.slow
def test_short_training_beats_rules_on_held_out_worlds(tmp_path: Path) -> None:
    """A short PPO run should already beat the rule baseline on reward."""
    pytest.importorskip("torch")
    from gye_abm.rl.ppo import load_ppo_config, train

    ppo = load_ppo_config(
        "configs/train/ppo_small.yaml", ["iterations=30", "workers=4", "checkpoint_every=30"]
    )
    pols, _ = train(ppo, train_seed=9, out=tmp_path)
    pols.save(tmp_path / "final")
    for seed in ppo.eval_seeds[:2]:
        totals = {}
        for name, extra in (
            ("rules", ["backend.name=rules"]),
            ("rl", ["backend.name=rl", f"backend.rl.model_dir={tmp_path / 'final'}"]),
        ):
            cfg = load_config(ppo.env_configs, [f"seed={seed}", "time.years=5", *extra])
            m = GYEModel(cfg)
            m.run()
            totals[name] = m.reward.total
        assert totals["rl"] > totals["rules"], (seed, totals)
