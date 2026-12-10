"""Backend registry: swapping a backend is a config change (``backend.name``)."""

from __future__ import annotations

from gye_abm.backends.base import BaseBackend, Decision, DecisionBackend
from gye_abm.backends.behavioral import BehavioralBackend
from gye_abm.backends.llm import LLMBackend
from gye_abm.backends.oracle import OracleBackend
from gye_abm.backends.rl import HumanRLBackend, RLBackend
from gye_abm.backends.rules import RuleBackend
from gye_abm.backends.simple import RandomBackend, ReplayBackend
from gye_abm.config import Config

__all__ = [
    "BaseBackend",
    "BehavioralBackend",
    "Decision",
    "DecisionBackend",
    "HumanRLBackend",
    "LLMBackend",
    "OracleBackend",
    "RLBackend",
    "RandomBackend",
    "ReplayBackend",
    "RuleBackend",
    "make_backend",
]


def make_backend(cfg: Config) -> BaseBackend:
    name = cfg.backend.name
    if name == "rules":
        return RuleBackend(cfg.backend.rules, smoke_radius=cfg.event.smoke_radius)
    if name == "random":
        return RandomBackend()
    if name == "behavioral":
        b = cfg.backend.behavioral
        return BehavioralBackend.from_dir(
            b.model_dir,
            variant=b.variant,
            fallback=RuleBackend(cfg.backend.rules, smoke_radius=cfg.event.smoke_radius),
            reevaluate_on_escalation=b.reevaluate_on_escalation,
        )
    if name == "llm":
        return LLMBackend(cfg.backend.llm, cell_size_m=cfg.landscape.cell_size_m)
    if name == "rl":
        return RLBackend.from_dir(
            cfg.backend.rl.model_dir, deterministic=cfg.backend.rl.deterministic
        )
    if name == "rl_human":
        return HumanRLBackend.from_config(cfg, cfg.backend.rl_human)
    if name == "oracle":
        base = cfg.backend.model_copy(update={"name": cfg.backend.oracle.base})
        return OracleBackend(cfg.event, base=make_backend(cfg.model_copy(update={"backend": base})))
    raise ValueError(
        f"unknown backend {name!r} "
        "(available: rules, random, behavioral, llm, rl, rl_human, oracle)"
    )
