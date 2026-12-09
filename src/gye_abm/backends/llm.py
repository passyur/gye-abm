"""LLM backend: local open-weight models answering rendered prompts.

Per batch (all agents deciding in one time step):

1. Each decision draws exactly three integers from the agent's generator (sampling
   seed, option shuffle, paraphrase), whatever happens next.
2. A decision with one legal action is ``forced`` (no call).
3. If ``reuse_unchanged`` and the agent's situation renders the same as its last
   decision in this event or year, that decision is ``reuse``d (no call).
4. The rest become one batch of requests: cache hits cost nothing; misses go to the
   server concurrently, up to ``max_calls_per_run``.
5. An unparseable reply is retried once with a corrective message; a transport
   error is retried as is. Whatever still fails takes ``default_action`` and is
   counted by reason (``parse``, ``error``, ``call_cap``, ``cache_miss``).

The rationale is logged and never used by the simulation.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from gye_abm.agents.actions import Action, ActionMask, DecisionKind
from gye_abm.agents.observation import Observation
from gye_abm.backends.base import BaseBackend, Decision, RngArg
from gye_abm.backends.llm_client import (
    ChatRequest,
    ChatResult,
    LLMClient,
    ResponseCache,
    make_client,
)
from gye_abm.config import LLMConfig
from gye_abm.render.prompts import Prompt, PromptRenderer, parse_reply

_SEED_MAX = 2**31 - 1


@dataclass
class _Pending:
    i: int
    obs: Observation
    mask: ActionMask
    prompt: Prompt
    situation: str
    seed: int
    reuse_key: tuple[Any, ...]
    last_text: str | None = None
    reason: str | None = None
    attempts: int = 0


class LLMBackend(BaseBackend):
    name = "llm"

    def __init__(
        self,
        cfg: LLMConfig,
        *,
        cell_size_m: float,
        client: LLMClient | None = None,
        cache: ResponseCache | None = None,
    ) -> None:
        self.cfg = cfg
        self.renderer = PromptRenderer(cfg.prompt, cell_size_m)
        self.client = client if client is not None else make_client(cfg)
        self.cache = cache if cache is not None else ResponseCache(cfg.cache_path, cfg.cache_mode)
        if cfg.cache_mode != "readonly":
            self.client.check()
        self.counts: Counter[str] = Counter()
        self.fallback_reasons: Counter[str] = Counter()
        self.by_kind: dict[str, Counter[str]] = {}
        self._first_tick: dict[tuple[int, int, int | None], int] = {}
        self._last: dict[tuple[Any, ...], tuple[str, Action, str | None]] = {}
        self._year: int | None = None

    # ------------------------------------------------------------------ info

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            **self.client.describe(),
            "temperature": self.cfg.temperature,
            "seed_mode": self.cfg.seed_mode,
            "max_tokens": self.cfg.max_tokens,
            "response_format": self.cfg.response_format,
            "extra_body": self.cfg.extra_body,
            "prompt": self.renderer.info(),
            "cache": {"path": str(self.cache.path), "mode": self.cache.mode},
            "reuse_unchanged": self.cfg.reuse_unchanged,
            "max_calls_per_run": self.cfg.max_calls_per_run,
            "default_action": self.cfg.default_action,
            "stats": self.stats(),
        }

    def stats(self) -> dict[str, Any]:
        c = self.counts
        need = c["llm_decisions"]
        return {
            "decisions": c["decisions"],
            "forced": c["forced"],
            "reused": c["reused"],
            "llm_decisions": need,
            "answered_by_model": c["from_model"],
            "answered_from_cache": c["from_cache"],
            "fallbacks": c["fallbacks"],
            "fallback_rate": round(c["fallbacks"] / need, 6) if need else 0.0,
            "fallback_reasons": dict(self.fallback_reasons),
            "requests": c["requests"],
            "model_calls": c["model_calls"],
            "cache_hits": c["cache_hits"],
            "retries": c["retries"],
            "parse_failures": c["parse_failures"],
            "transport_errors": c["transport_errors"],
            "prompt_tokens": c["prompt_tokens"],
            "completion_tokens": c["completion_tokens"],
            "model_seconds": round(c["model_ms"] / 1000, 3),
            "cache_size": self.cache.size(),
            "by_kind": {k: dict(v) for k, v in sorted(self.by_kind.items())},
        }

    def close(self) -> None:
        self.cache.close()

    # -------------------------------------------------------------- decide

    def decide(self, obs: Observation, mask: ActionMask, rng: np.random.Generator) -> Decision:
        return self.decide_batch([obs], [mask], [rng])[0]

    def _count(self, kind: str, key: str, n: int = 1) -> None:
        self.counts[key] += n
        self.by_kind.setdefault(kind, Counter())[key] += n

    def _fallback(self, p: _Pending) -> Decision:
        o, m = p.obs, p.mask
        name = self.cfg.default_action.get(str(o.kind), "")
        if name == "keep":
            a = Action.INSURE if (o.insured and Action.INSURE in m) else Action.NO_INSURE
        else:
            a = Action(name) if name in {str(x) for x in Action} else m.allowed[0]
        if a not in m:
            a = m.allowed[0]
        reason = p.reason or "parse"
        self._count(str(o.kind), "fallbacks")
        self.fallback_reasons[reason] += 1
        return Decision(
            a,
            meta={
                "source": "fallback",
                "fallback_reason": reason,
                "attempts": p.attempts,
                "prompt_key": p.prompt.key,
            },
        )

    def decide_batch(
        self, obs: list[Observation], masks: list[ActionMask], rng: RngArg
    ) -> list[Decision]:
        if len(obs) != len(masks):
            raise ValueError("obs and masks must have equal length")
        rngs = [rng] * len(obs) if isinstance(rng, np.random.Generator) else list(rng)
        if len(rngs) != len(obs):
            raise ValueError("need one generator per observation")
        out: list[Decision | None] = [None] * len(obs)
        pending: list[_Pending] = []
        pc = self.cfg.prompt

        for i, (o, m, g) in enumerate(zip(obs, masks, rngs, strict=True)):
            draws = g.integers(0, _SEED_MAX, size=3)  # fixed draws per decision
            kind = str(o.kind)
            self._count(kind, "decisions")
            if self._year != o.year:
                self._year = o.year
                self._first_tick.clear()
                self._last.clear()
            if len(m.allowed) == 1:
                self._count(kind, "forced")
                out[i] = Decision(m.allowed[0], meta={"source": "forced"})
                continue
            elapsed = None
            if o.kind is DecisionKind.EVENT:
                ek = (o.agent_id, o.year, o.event_index)
                first = self._first_tick.setdefault(ek, o.tick or 0)
                elapsed = ((o.tick or 0) - first) * o.tick_minutes
            # canonical rendering (paraphrase 0, mask order): what the situation *is*
            situation = self.renderer.render(
                o, m, paraphrase=0, order=None, elapsed_min=elapsed
            ).key
            rk = (o.agent_id, kind, o.year, o.event_index)
            last = self._last.get(rk)
            if (
                self.cfg.reuse_unchanged
                and last is not None
                and last[0] == situation
                and last[1] in m
            ):
                self._count(kind, "reused")
                out[i] = Decision(last[1], rationale=last[2], meta={"source": "reuse"})
                continue
            para = pc.paraphrase if pc.paraphrase >= 0 else int(draws[2] % 3)
            order = (
                [int(x) for x in np.random.default_rng(int(draws[1])).permutation(len(m.allowed))]
                if pc.shuffle_options
                else None
            )
            prompt = self.renderer.render(o, m, paraphrase=para, order=order, elapsed_min=elapsed)
            seed = int(draws[0]) if self.cfg.seed_mode == "per_call" else self.cfg.seed
            self._count(kind, "llm_decisions")
            pending.append(_Pending(i, o, m, prompt, situation, seed, rk))

        for attempt in range(self.cfg.retries + 1):
            if not pending:
                break
            failed = self._attempt(pending, attempt, out)
            # only unparseable replies and transport errors are retried
            pending = [p for p in failed if p.reason in ("parse", "error")]
            for p in failed:
                if p.reason not in ("parse", "error"):
                    out[p.i] = self._fallback(p)
        for p in pending:
            out[p.i] = self._fallback(p)
        assert all(d is not None for d in out)
        return out  # type: ignore[return-value]

    def _attempt(
        self, pending: list[_Pending], attempt: int, out: list[Decision | None]
    ) -> list[_Pending]:
        if attempt > 0:
            self.counts["retries"] += len(pending)
        reqs = []
        for p in pending:
            p.attempts += 1
            msgs = (
                p.prompt.retry_messages(p.last_text)
                if (attempt > 0 and p.last_text is not None)
                else p.prompt.messages
            )
            reqs.append(ChatRequest(msgs, p.prompt.schema, p.seed))
        bodies = [self.client.body(r) for r in reqs]
        keys = [ResponseCache.key(b) for b in bodies]
        results: list[ChatResult | None] = [self.cache.get(k) for k in keys]
        self.counts["requests"] += len(reqs)
        self.counts["cache_hits"] += sum(r is not None for r in results)

        miss = [j for j, r in enumerate(results) if r is None]
        failed: list[_Pending] = []
        if self.cache.mode == "readonly":
            for j in miss:
                pending[j].reason = "cache_miss"
            done_fail = set(miss)
            miss = []
        else:
            done_fail = set()
            cap = self.cfg.max_calls_per_run
            room = len(miss) if cap is None else max(0, cap - self.counts["model_calls"])
            for j in miss[room:]:
                pending[j].reason = "call_cap"
                done_fail.add(j)
            miss = miss[:room]
        if miss:
            t0 = time.perf_counter()
            got = self.client.complete([reqs[j] for j in miss])
            self.counts["model_calls"] += len(miss)
            self.counts["model_ms"] += int((time.perf_counter() - t0) * 1000)
            self.cache.put_many([(keys[j], bodies[j], r) for j, r in zip(miss, got, strict=True)])
            for j, r in zip(miss, got, strict=True):
                results[j] = r

        for j, p in enumerate(pending):
            if j in done_fail:
                failed.append(p)
                continue
            res = results[j]
            assert res is not None
            r = res
            kind = str(p.obs.kind)
            self.counts["prompt_tokens"] += r.prompt_tokens
            self.counts["completion_tokens"] += r.completion_tokens
            if r.error is not None:
                self.counts["transport_errors"] += 1
                p.reason = "error"
                failed.append(p)
                continue
            act, rationale = parse_reply(r.text, p.prompt.option_ids)
            if act is None:
                self.counts["parse_failures"] += 1
                p.reason, p.last_text = "parse", r.text or ""
                failed.append(p)
                continue
            action = Action(act)
            self._count(kind, "from_cache" if r.cached else "from_model")
            self._last[p.reuse_key] = (p.situation, action, rationale)
            out[p.i] = Decision(
                action,
                rationale=rationale,
                meta={
                    "source": "cache" if r.cached else "model",
                    "attempts": p.attempts,
                    "prompt_key": p.prompt.key,
                    "paraphrase": p.prompt.paraphrase,
                    "shuffled": p.prompt.shuffled,
                    "latency_ms": round(r.latency_ms, 1),
                    "tokens": r.prompt_tokens + r.completion_tokens,
                },
            )
        return failed
