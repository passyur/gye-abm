"""Human-regularised RL: the anchor's probabilities, the penalty, training, the backend."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from gye_abm.agents.actions import (
    EVACUATE_ACTIONS,
    Action,
    ActionMask,
    DecisionKind,
    MaskState,
    WarningLevel,
    build_mask,
)
from gye_abm.agents.observation import Observation, Profile
from gye_abm.backends import RLBackend, RuleBackend, make_backend
from gye_abm.backends.anchor import HumanAnchor, kl
from gye_abm.backends.rl import HumanRLBackend
from gye_abm.config import Config
from gye_abm.model import GYEModel
from gye_abm.render.rl_features import ACTION_INDEX, ACTIONS, N_ACTIONS, mask_vector
from gye_abm.rl.policy import HUMAN_FRAMING, PolicySet, log_softmax
from gye_abm.rl.ppo import PPOConfig, load_ppo_config, ppo_update, train
from gye_abm.rl.rollout import run_episode
from tests.conftest import CONFIGS, small_config

HIDDEN = (16, 16)
POLICIES = ("baseline", "subsidy", "tourist_alerts")


def _cfg(*extra: str) -> Config:
    return small_config("weather=dry", "event.ignitions_per_season=1", "time.years=2", *extra)


def _anchor(d: Path, lapse: float = 1e-3, variant: str = "mnl") -> HumanAnchor:
    return HumanAnchor.from_config(_cfg(), d, variant=variant, lapse=lapse)


def _ppo(anchor_dir: Path, **kw: object) -> PPOConfig:
    return PPOConfig.model_validate(
        {
            "name": "t",
            "env_configs": [str(CONFIGS / "experiments" / "rl_small.yaml")],
            "policy_configs": [str(CONFIGS / "policies" / f"{p}.yaml") for p in POLICIES],
            "human": {"anchor_dir": str(anchor_dir), "kl_dollars": 10_000},
            "train_years": 1,
            "iterations": 1,
            "episodes_per_iter": 3,
            "workers": 1,
            "hidden": list(HIDDEN),
            "checkpoint_every": 1,
            **kw,
        }
    )


@pytest.fixture(scope="module")
def trained(behavioral_model_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("rlh") / "t_s0"
    pols, history = train(_ppo(behavioral_model_dir), 0, out)
    assert history[0]["human_kl"] >= 0
    return pols.save(out)


# -------------------------------------------------------------------- anchor


class _Check(RuleBackend):
    """Rules, but checks the anchor's output on everything the model asks."""

    anchor: HumanAnchor
    kinds: Counter[str]

    def decide_batch(self, obs, masks, rng):  # type: ignore[no-untyped-def]
        lp = self.anchor.log_probs(obs, masks)
        M = np.stack([mask_vector(m) for m in masks]).astype(bool)
        assert np.isfinite(lp).all() and (lp[~M] == 0).all()
        np.testing.assert_allclose(np.where(M, np.exp(lp), 0).sum(axis=1), 1.0, atol=1e-5)
        out = super().decide_batch(obs, masks, rng)
        self.anchor.commit(obs, [d.action for d in out])
        self.kinds.update(str(o.kind) for o in obs)
        return out


@pytest.mark.parametrize("variant", ["mnl", "gbt"])
def test_anchor_is_a_distribution_over_the_mask(behavioral_model_dir: Path, variant: str) -> None:
    cfg = _cfg()
    be = _Check(cfg.backend.rules, smoke_radius=cfg.event.smoke_radius)
    be.anchor, be.kinds = _anchor(behavioral_model_dir, variant=variant), Counter()
    GYEModel(cfg, backend=be).run()
    assert set(be.kinds) == {str(k) for k in DecisionKind}


def _event_obs(k: int, t: int, *, prepared: bool) -> tuple[Observation, ActionMask]:
    """A fire that escalates at ticks 4, 9 and 15."""
    warning = WarningLevel.NONE if t < 4 else WarningLevel.SET if t < 9 else WarningLevel.GO
    prof = Profile(
        agent_type="homeowner",
        years_in_area=10,
        prior_fire_exp=False,
        income_band=3,
        hh_size=2,
        mobility_limit=False,
        risk_perception=3,
        has_vehicle=True,
        structure_id=k,
    )
    o = Observation(
        agent_id=k,
        slot=k,
        kind=DecisionKind.EVENT,
        year=0,
        event_index=0,
        tick=t,
        tick_minutes=5,
        profile=prof,
        income=60_000.0,
        ds_level=0,
        hardened=False,
        go_bag=False,
        insured=False,
        insurable=True,
        prepared=prepared,
        defending=False,
        location=(0, 0),
        memory=(),
        weather="dry",
        smoke_visible=True,
        flames_visible=t >= 15,
        dist_to_fire=5.0,
        share_neighbors_evacuated=0.2,
        warning=warning,
    )
    return o, build_mask(
        DecisionKind.EVENT, MaskState("homeowner", warning=warning, prepared=prepared)
    )


def test_sampling_the_anchor_reproduces_the_behavioral_backend(behavioral_model_dir: Path) -> None:
    """Integrating out the hidden deadline must not change when or how people leave."""
    n, ticks = 4000, 40
    cfg = _cfg("backend.name=behavioral", f"backend.behavioral.model_dir={behavioral_model_dir}")

    def play(use_anchor: bool) -> tuple[np.ndarray, Counter[str]]:
        rng = np.random.default_rng(int(use_anchor))
        backend, anchor = make_backend(cfg), _anchor(behavioral_model_dir, lapse=1e-9)
        active, prepared = list(range(n)), [False] * n
        left, how = np.full(n, ticks + 1), Counter[str]()
        for t in range(1, ticks + 1):
            pairs = [_event_obs(k, t, prepared=prepared[k]) for k in active]
            obs, masks = [p[0] for p in pairs], [p[1] for p in pairs]
            if use_anchor:
                lp = anchor.log_probs(obs, masks)
                M = np.stack([mask_vector(m) for m in masks]).astype(bool)
                idx = np.where(M, lp + rng.gumbel(size=lp.shape), -np.inf).argmax(axis=1)
                acts = [ACTIONS[i] for i in idx]
                anchor.commit(obs, acts)
            else:
                acts = [d.action for d in backend.decide_batch(obs, masks, rng)]
            still = []
            for k, a in zip(active, acts, strict=True):
                if a in EVACUATE_ACTIONS:
                    left[k] = t
                    how[str(a)] += 1
                else:
                    prepared[k] |= a is Action.PREPARE
                    still.append(k)
            active = still
            if not active:
                break
        return left, how

    (a, ha), (b, hb) = play(False), play(True)
    cdf = [np.searchsorted(np.sort(x), np.arange(ticks + 2), side="right") / n for x in (a, b)]
    assert np.abs(cdf[0] - cdf[1]).max() < 1.95 * np.sqrt(2 / n)  # KS at p ~ 0.001
    for k in set(ha) | set(hb):
        assert abs(ha[k] - hb[k]) / n < 0.045


def test_anchor_follows_what_the_household_did(behavioral_model_dir: Path) -> None:
    an = _anchor(behavioral_model_dir)
    o, m = _event_obs(0, 1, prepared=False)
    an.log_probs([o], [m])
    an.commit([o], [Action.DEFEND])
    o, m = _event_obs(0, 2, prepared=False)
    p = np.exp(an.log_probs([o], [m])[0])
    assert p[ACTION_INDEX[Action.DEFEND]] > 0.99  # keeps defending
    o, m = _event_obs(0, 4, prepared=False)  # escalation: reconsiders
    p = np.exp(an.log_probs([o], [m])[0])
    assert p[ACTION_INDEX[Action.DEFEND]] < 0.9


def test_kl_is_zero_at_the_anchor_and_positive_off_it() -> None:
    rng = np.random.default_rng(0)
    mask = rng.random((50, N_ACTIONS)) < 0.5
    mask[:, 0] = True
    neg = np.where(mask, 0.0, -1e9)
    q, p = (
        log_softmax(rng.normal(size=mask.shape) + neg),
        log_softmax(rng.normal(size=mask.shape) + neg),
    )
    np.testing.assert_allclose(kl(q, np.where(mask, q, 0), mask), 0.0, atol=1e-9)
    many = mask.sum(axis=1) > 1
    assert (kl(p, np.where(mask, q, 0), mask)[many] > 0).all()


# ------------------------------------------------------------------ training


def _episode(d: Path, kl_dollars: float, pols: PolicySet):  # type: ignore[no-untyped-def]
    return run_episode(
        _cfg(),
        pols,
        years=1,
        world_seed=5,
        sample_seed=0,
        gamma_year=0.97,
        lam=0.95,
        reward_scale=1e5,
        anchor=_anchor(d),
        kl_dollars=kl_dollars,
    )


def test_later_penalties_lower_returns_but_not_the_rewards_reported(
    behavioral_model_dir: Path,
) -> None:
    pols = PolicySet.init(HIDDEN, seed=1)
    for p in pols.policies.values():  # push well away from the anchor
        p.actor.layers[-1] = (p.actor.layers[-1][0] * 100, p.actor.layers[-1][1])
    (a, sa), (b, sb) = (_episode(behavioral_model_dir, k, pols) for k in (0.0, 1e5))
    assert sa["human_kl"] == sb["human_kl"] > 0
    assert sa["reward_total"] == sb["reward_total"]
    for t in a:
        np.testing.assert_array_equal(a[t].a, b[t].a)
    assert b["homeowner"].ret.sum() < a["homeowner"].ret.sum()
    assert (b["homeowner"].ret <= a["homeowner"].ret + 1e-5).all()


def test_a_huge_penalty_pulls_the_policy_back_to_the_anchor(behavioral_model_dir: Path) -> None:
    import torch

    from gye_abm.rl.ppo import nets_from_policy

    pols = PolicySet.init(HIDDEN, seed=1)
    pols["homeowner"].actor.layers[-1] = (
        pols["homeowner"].actor.layers[-1][0] * 100,
        pols["homeowner"].actor.layers[-1][1],
    )
    s = _episode(behavioral_model_dir, 1e7, pols)[0]["homeowner"]
    net = nets_from_policy(pols)["homeowner"]
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    cfg = _ppo(
        behavioral_model_dir,
        human={"anchor_dir": str(behavioral_model_dir), "kl_dollars": 1e7},
        target_kl=1e9,
        epochs=20,
        minibatch=256,
    )

    def gap() -> float:
        with torch.no_grad():
            z = net.actor(torch.from_numpy(s.x)).numpy() + s.prior
        return float(kl(log_softmax(np.where(s.m, z, -1e9)), s.prior, s.m).mean())

    before = gap()
    ppo_update(net, opt, s, cfg, torch.Generator().manual_seed(0))
    assert gap() < 0.5 * before


def test_every_policy_is_met_in_training(behavioral_model_dir: Path) -> None:
    cfgs = _ppo(behavioral_model_dir).episode_configs()
    assert [c.policy.name for c in cfgs] == list(POLICIES)
    assert [c.policy.name for c in _ppo(behavioral_model_dir, policy_configs=[]).episode_configs()]


# another size of a policy that is trained on; used only by configs/grids/reach.yaml
NOT_TRAINED_ON = {"insurance_discount_6.yaml"}


def test_shipped_train_configs_cover_the_sanity_policies() -> None:
    cfg = load_ppo_config(CONFIGS / "train" / "ppo_human.yaml", ["human.kl_dollars=3000", "name=x"])
    assert cfg.human is not None and cfg.human.kl_dollars == 3000 and cfg.name == "x"
    for f in ("ppo_human", "ppo_human_premium", "ppo_policies"):
        c = load_ppo_config(CONFIGS / "train" / f"{f}.yaml")
        assert {Path(p).name for p in c.policy_configs} == {
            p.name for p in (CONFIGS / "policies").glob("*.yaml")
        } - NOT_TRAINED_ON


# ------------------------------------------------------------------- backend


def _run_cfg(model_dir: Path, *extra: str) -> Config:
    return _cfg("backend.name=rl_human", f"backend.rl_human.model_dir={model_dir}", *extra)


def test_backend_runs_and_repeats(trained: Path) -> None:
    runs = []
    for _ in range(2):
        m = GYEModel(_run_cfg(trained))
        m.run()
        runs.append(m.recorder.summary())
    assert runs[0] == runs[1]
    info = make_backend(_run_cfg(trained)).info()
    assert info["name"] == "rl_human" and info["framing"] == HUMAN_FRAMING
    assert info["human"]["kl_dollars"] == 10_000


def test_plain_and_human_policies_do_not_mix(trained: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="rl_human"):
        RLBackend.from_dir(trained)
    plain = PolicySet.init(HIDDEN, seed=0).save(tmp_path / "plain")
    with pytest.raises(ValueError, match="plain RL policy"):
        make_backend(_run_cfg(plain))


def test_refuses_a_different_behavioral_model(trained: Path, tmp_path: Path) -> None:
    from gye_abm.backends.fit_truth import fit_on_truth
    from gye_abm.config import load_config

    fit_on_truth(load_config(overrides=["truth.n_respondents=600"]), gbt=False, out=tmp_path / "b")
    with pytest.raises(ValueError, match="trained against behavioral model"):
        make_backend(_run_cfg(trained, f"backend.rl_human.anchor_dir={tmp_path / 'b'}"))


def test_untrained_adjustment_is_the_behavioral_model(behavioral_model_dir: Path) -> None:
    pols = PolicySet.init(HIDDEN, seed=0)
    for p in pols.policies.values():
        W, b = p.actor.layers[-1]
        p.actor.layers[-1] = (W * 0, b * 0)
    be = HumanRLBackend(pols, _anchor(behavioral_model_dir), model_dir=None)
    ref = _anchor(behavioral_model_dir)
    o, m = _event_obs(0, 1, prepared=False)
    d = be.decide(o, m, np.random.default_rng(0))
    lp = ref.log_probs([o], [m])[0]
    assert d.probs is not None
    for a, p in d.probs.items():
        assert p == pytest.approx(float(np.exp(lp[ACTION_INDEX[a]])), abs=1e-5)
