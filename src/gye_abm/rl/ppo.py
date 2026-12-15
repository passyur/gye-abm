"""Parameter-shared PPO: one actor-critic per agent type, trained on every
household of that type.

Why not Stable-Baselines3 + SuperSuit (the spec's example)? Their multi-agent
path needs a fixed set of always-acting agents with one shared action space and
no masks. Here households come and go, only a few decide at each step, every
decision is masked, and decision times range from minutes to a year apart. A
small PPO written against the PettingZoo env handles all four directly:
masked logits, one network per type, and discounting by elapsed time (see
:mod:`gye_abm.rl.rollout`). RLlib could do the same on HPC through the same env.

Training seeds and evaluation seeds never overlap: training worlds use seeds
from ``world_seed_base`` upward; evaluation uses ``eval_seeds``.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import yaml
from pydantic import BaseModel, ConfigDict, Field
from torch import nn

from gye_abm.backends.anchor import HumanAnchor
from gye_abm.config import Config, load_config
from gye_abm.parallel import detect_local_rank, process_pool
from gye_abm.render.rl_features import N_ACTIONS, N_FEATURES
from gye_abm.rl.policy import HUMAN_FRAMING, TYPES, PolicySet
from gye_abm.rl.rollout import Samples, rollout_worker

log = logging.getLogger(__name__)
PH = "[PLACEHOLDER] "


class HumanConfig(BaseModel):
    """Human-regularised RL: maximise reward - kl_dollars * KL(policy || behavioral model)."""

    model_config = ConfigDict(extra="forbid")

    anchor_dir: str = Field(
        "models/behavioral/truth_s0", description="Fitted behavioral model to stay close to."
    )
    variant: Literal["mnl", "gbt"] = Field("mnl", description="Which fitted form is the anchor.")
    kl_dollars: float = Field(
        ...,
        gt=0,
        description=PH + "Penalty in $ per nat of departure, per decision. Large = the "
        "behavioral model; small = plain RL.",
    )
    lapse: float = Field(
        1e-3, gt=0, lt=1, description=PH + "Uniform share mixed into the anchor (keeps KL finite)."
    )


class PPOConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field("rl_small", description="Policy name; output dir is {out}/{name}_s{seed}.")
    env_configs: list[str] = Field(
        default_factory=lambda: ["configs/experiments/rl_small.yaml"],
        description="Simulation config files (merged in order) for training worlds.",
    )
    env_overrides: list[str] = Field(default_factory=list, description="key.path=value overrides.")
    policy_configs: list[str] = Field(
        default_factory=list,
        description="Policy files cycled over training episodes (empty = the env config's own "
        "policy), so the agent meets every policy in training.",
    )
    human: HumanConfig | None = Field(
        None, description="Set to train human-regularised RL (backend rl_human)."
    )
    train_years: int = Field(5, ge=1, description=PH + "Years per training episode.")
    iterations: int = Field(120, ge=1, description=PH + "PPO iterations.")
    episodes_per_iter: int = Field(8, ge=1, description=PH + "Episodes collected per iteration.")
    workers: int = Field(8, ge=1, description="Rollout processes.")
    hidden: list[int] = Field(default_factory=lambda: [64, 64], description=PH + "MLP widths.")
    lr: float = Field(3e-4, description=PH + "Adam learning rate.")
    clip: float = Field(0.2, description=PH + "PPO ratio clip.")
    epochs: int = Field(4, ge=1, description=PH + "Passes over each batch.")
    minibatch: int = Field(4096, ge=32, description=PH + "Minibatch size.")
    ent_coef: float = Field(0.01, description=PH + "Entropy bonus.")
    vf_coef: float = Field(0.5, description=PH + "Value loss weight.")
    max_grad_norm: float = Field(0.5, description=PH + "Gradient clip.")
    target_kl: float = Field(0.03, description=PH + "Stop an update's epochs above 1.5x this.")
    gamma_year: float = Field(0.97, gt=0, le=1, description=PH + "Discount per year.")
    gae_lambda: float = Field(0.95, ge=0, le=1, description=PH + "GAE lambda per decision.")
    reward_scale: float = Field(1e5, gt=0, description="Rewards are divided by this ($).")
    world_seed_base: int = Field(
        1_000_000, description="Training world seeds start here (disjoint from eval seeds)."
    )
    checkpoint_every: int = Field(20, ge=1, description="Save a checkpoint every n iterations.")
    eval_seeds: list[int] = Field(
        default_factory=lambda: [101, 102, 103, 104, 105],
        description="Evaluation world seeds (never used in training).",
    )
    eval_years: int = Field(10, ge=1, description=PH + "Years per evaluation run.")
    train_seeds: list[int] = Field(
        default_factory=lambda: [0, 1, 2], description="Training seeds to run and compare."
    )
    device: str = Field(
        "cpu",
        description=(
            "Torch device for PPO updates: cpu | auto | cuda | cuda:N | mps. Only cpu reproduces "
            "the shipped policies bit for bit; a GPU gives near-copies (opt in)."
        ),
    )

    def env_config(self) -> Config:
        return load_config(self.env_configs, self.env_overrides)

    def episode_configs(self) -> list[Config]:
        """One config per entry of ``policy_configs`` (or just the env config)."""
        if not self.policy_configs:
            return [self.env_config()]
        return [
            load_config([*self.env_configs, p], self.env_overrides) for p in self.policy_configs
        ]

    def world_seed(self, train_seed: int, iteration: int, k: int) -> int:
        s = self.world_seed_base + train_seed * 100_000 + iteration * self.episodes_per_iter + k
        if s in set(self.eval_seeds):
            raise ValueError("a training world seed collides with an evaluation seed")
        return s


def load_ppo_config(path: str | Path | None, overrides: list[str] | None = None) -> PPOConfig:
    data: dict[str, Any] = {}
    if path is not None:
        data = yaml.safe_load(Path(path).read_text()) or {}
    for o in overrides or []:
        k, v = o.split("=", 1)
        *parents, leaf = k.split(".")
        node = data
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = yaml.safe_load(v)
    return PPOConfig.model_validate(data)


# ------------------------------------------------------------------- networks


def _mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(itertools.pairwise(sizes)):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class TypeNet(nn.Module):
    def __init__(self, hidden: list[int]) -> None:
        super().__init__()
        self.actor = _mlp([N_FEATURES, *hidden, N_ACTIONS])
        self.critic = _mlp([N_FEATURES, *hidden, 1])


def _linears(seq: nn.Sequential) -> list[nn.Linear]:
    return [m for m in seq if isinstance(m, nn.Linear)]


def nets_from_policy(pols: PolicySet) -> dict[str, TypeNet]:
    nets = {}
    for t in TYPES:
        net = TypeNet(list(pols.hidden))
        for seq, mlp in ((net.actor, pols[t].actor), (net.critic, pols[t].critic)):
            for lin, (W, b) in zip(_linears(seq), mlp.layers, strict=True):
                with torch.no_grad():
                    lin.weight.copy_(torch.from_numpy(W.T.copy()))
                    lin.bias.copy_(torch.from_numpy(b.copy()))
        nets[t] = net
    return nets


def resolve_torch_device(spec: str = "auto") -> torch.device:
    """Resolve a portable PyTorch device across CPU, CUDA (respecting local rank), and MPS."""
    if spec == "auto":
        if torch.cuda.is_available():
            local_rank = detect_local_rank()
            if local_rank is not None and local_rank < torch.cuda.device_count():
                return torch.device(f"cuda:{local_rank}")
            return torch.device("cuda")
        return torch.device("cpu")
    dev = torch.device(spec)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"requested device {spec!r} but CUDA is not available")
    if dev.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError(f"requested device {spec!r} but MPS is not available")
    return dev


def policy_from_nets(
    nets: dict[str, TypeNet], hidden: tuple[int, ...], meta: dict[str, Any]
) -> PolicySet:
    arrays = {}
    for t, net in nets.items():
        for part, seq in (("actor", net.actor), ("critic", net.critic)):
            for i, lin in enumerate(_linears(seq)):
                arrays[f"{t}.{part}.{i}.W"] = lin.weight.detach().cpu().numpy().T.astype(np.float32)
                arrays[f"{t}.{part}.{i}.b"] = lin.bias.detach().cpu().numpy().astype(np.float32)
    return PolicySet.from_arrays(arrays, hidden, meta)


# --------------------------------------------------------------------- update


def ppo_update(
    net: TypeNet, opt: torch.optim.Optimizer, s: Samples, cfg: PPOConfig, gen: torch.Generator
) -> dict[str, float]:
    n = len(s.a)
    if n == 0:
        return {}
    dev = next(net.parameters()).device
    is_cuda = dev.type == "cuda"

    def _to_dev(t: torch.Tensor) -> torch.Tensor:
        if dev.type == "cpu":
            return t
        if is_cuda:
            return t.pin_memory().to(dev, non_blocking=True)
        return t.to(dev)

    x = _to_dev(torch.from_numpy(s.x))
    mask = _to_dev(torch.from_numpy(s.m.astype(bool)))
    act = _to_dev(torch.from_numpy(s.a))
    old = _to_dev(torch.from_numpy(s.logp))
    ret = _to_dev(torch.from_numpy(s.ret))
    adv = _to_dev(torch.from_numpy(s.adv))
    prior = _to_dev(torch.from_numpy(s.prior))
    sd = float(adv.std()) + 1e-8 if n > 1 else 1.0
    adv = (adv - adv.mean()) / sd if n > 1 else adv * 0
    # The advantages are divided by their sd, so the penalty is too: the trade-off
    # between dollars and nats stays what ``kl_dollars`` says. The KL term also
    # replaces the entropy bonus (which would pull toward uniform, not toward people).
    kl_coef = cfg.human.kl_dollars / cfg.reward_scale / sd if cfg.human else 0.0
    ent_coef = 0.0 if cfg.human else cfg.ent_coef
    mb = min(cfg.minibatch, n)
    stats: dict[str, list[float]] = {"pg": [], "vf": [], "ent": [], "kl": [], "clipfrac": []}
    stats["human_kl"] = []
    stop = False
    for _ in range(cfg.epochs):
        perm = torch.randperm(n, generator=gen)
        if dev.type != "cpu":
            perm = perm.to(dev, non_blocking=is_cuda)
        for start in range(0, n, mb):
            i = perm[start : start + mb]
            logits = (net.actor(x[i]) + prior[i]).masked_fill(~mask[i], -1e9)
            logp_all = torch.log_softmax(logits, dim=1)
            logp = logp_all.gather(1, act[i, None])[:, 0]
            ratio = torch.exp(logp - old[i])
            pg = -torch.min(
                ratio * adv[i], torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv[i]
            ).mean()
            p = torch.exp(logp_all)
            ent = -(p * logp_all.masked_fill(~mask[i], 0.0)).sum(1).mean()
            v = net.critic(x[i])[:, 0]
            vf = 0.5 * ((v - ret[i]) ** 2).mean()
            loss = pg + cfg.vf_coef * vf - ent_coef * ent
            human_t: torch.Tensor | None = None
            if cfg.human:
                human_t = (p * (logp_all - prior[i]).masked_fill(~mask[i], 0.0)).sum(1).mean()
                loss = loss + kl_coef * human_t
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
            opt.step()
            with torch.no_grad():
                kl_t = ((ratio - 1) - torch.log(ratio)).mean()
                cf_t = ((ratio - 1).abs() > cfg.clip).float().mean()
            if dev.type != "cpu":
                packed = [pg.detach(), vf.detach(), ent.detach(), kl_t, cf_t]
                if human_t is not None:
                    packed.append(human_t.detach())
                vals = torch.stack(packed).cpu().tolist()
                pg_v, vf_v, ent_v, kl, cf_v = vals[:5]
                if human_t is not None:
                    stats["human_kl"].append(float(vals[5]))
            else:
                pg_v = float(pg.detach())
                vf_v = float(vf.detach())
                ent_v = float(ent.detach())
                kl = float(kl_t)
                cf_v = float(cf_t)
                if human_t is not None:
                    stats["human_kl"].append(float(human_t.detach()))
            stats["pg"].append(pg_v)
            stats["vf"].append(vf_v)
            stats["ent"].append(ent_v)
            stats["kl"].append(kl)
            stats["clipfrac"].append(cf_v)
            if kl > 1.5 * cfg.target_kl:
                stop = True
                break
        if stop:
            break
    return {k: float(np.mean(v)) for k, v in stats.items() if v}


# ----------------------------------------------------------------------- train


def train(
    cfg: PPOConfig,
    train_seed: int,
    out: Path,
    *,
    on_iteration: Callable[[int, dict[str, Any]], None] | None = None,
) -> tuple[PolicySet, list[dict[str, Any]]]:
    """Train one policy set; save checkpoints and the final policy under ``out``."""
    dev = resolve_torch_device(cfg.device)
    torch.manual_seed(train_seed)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
        torch.cuda.manual_seed_all(train_seed)
    elif dev.type == "cpu":
        # As before: train_rl.py pins OMP_NUM_THREADS=1, so this is 1 thread there. More
        # threads change the update's float sums, so the policies would no longer match.
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    gen = torch.Generator().manual_seed(train_seed)
    env_cfg = cfg.env_config()
    env_dump = env_cfg.model_dump(mode="json")
    episode_dumps = [c.model_dump(mode="json") for c in cfg.episode_configs()]
    episode_keys = [
        hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]
        for d in episode_dumps
    ]
    human = cfg.human.model_dump(mode="json") if cfg.human else None
    hidden = tuple(cfg.hidden)
    pols = PolicySet.init(hidden, seed=train_seed)
    nets = {t: net.to(dev) for t, net in nets_from_policy(pols).items()}
    opts = {t: torch.optim.Adam(nets[t].parameters(), lr=cfg.lr, eps=1e-5) for t in TYPES}
    history: list[dict[str, Any]] = []
    meta = {
        "train_seed": train_seed,
        "ppo": cfg.model_dump(mode="json"),
        "device": str(dev),  # the device actually used, not the "auto" asked for
        "reward": env_dump["reward"],
        "env_config": env_dump,
    }
    if cfg.human:
        anchor = HumanAnchor.from_config(
            env_cfg, cfg.human.anchor_dir, variant=cfg.human.variant, lapse=cfg.human.lapse
        )
        meta["framing"] = HUMAN_FRAMING
        meta["human"] = {**cfg.human.model_dump(mode="json"), "anchor_version": anchor.version}
    pool = process_pool(cfg.workers) if cfg.workers > 1 else None
    try:
        for it in range(cfg.iterations):
            t0 = time.perf_counter()
            arrays = pols.to_arrays()
            jobs = [
                {
                    "cfg": episode_dumps[(it * cfg.episodes_per_iter + k) % len(episode_dumps)],
                    "cfg_key": episode_keys[(it * cfg.episodes_per_iter + k) % len(episode_keys)],
                    "human": human,
                    "arrays": arrays,
                    "hidden": list(hidden),
                    "years": cfg.train_years,
                    "world_seed": cfg.world_seed(train_seed, it, k),
                    "sample_seed": int(
                        np.random.SeedSequence([train_seed, it, k]).generate_state(1)[0]
                    ),
                    "gamma_year": cfg.gamma_year,
                    "lam": cfg.gae_lambda,
                    "reward_scale": cfg.reward_scale,
                }
                for k in range(cfg.episodes_per_iter)
            ]
            results = list(pool.map(rollout_worker, jobs)) if pool else map(rollout_worker, jobs)
            results = list(results)
            t1 = time.perf_counter()
            per_type = {t: Samples.concat([r[0][t] for r in results]) for t in TYPES}
            row: dict[str, Any] = {"iteration": it + 1}
            for t in TYPES:
                st = ppo_update(nets[t], opts[t], per_type[t], cfg, gen)
                row[f"n_{t}"] = len(per_type[t].a)
                row.update({f"{k}_{t}": v for k, v in st.items()})
            pols = policy_from_nets(nets, hidden, meta)
            eps = [r[1] for r in results]
            for k in eps[0]:
                if k != "world_seed":
                    vals = [e[k] for e in eps if e[k] is not None]
                    row[k] = float(np.mean(vals)) if vals else None
            row["rollout_s"] = round(t1 - t0, 2)
            row["update_s"] = round(time.perf_counter() - t1, 2)
            history.append(row)
            if on_iteration:
                on_iteration(it + 1, row)
            if (it + 1) % cfg.checkpoint_every == 0 or it + 1 == cfg.iterations:
                pols.meta = {**meta, "iterations_done": it + 1}
                pols.save(out / "checkpoints" / f"iter_{it + 1:04d}")
    finally:
        if pool:
            pool.shutdown()
    pols.meta = {**meta, "iterations_done": cfg.iterations}
    return pols, history
