"""M6: LLM backend: prompts, parsing, cache, retries, fallbacks, batching, swap identity."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, ClassVar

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
from gye_abm.agents.observation import MemoryEntry, Observation, Profile
from gye_abm.backends import LLMBackend, RandomBackend, ReplayBackend
from gye_abm.backends.llm_client import ChatRequest, MockClient, OpenAICompatClient, ResponseCache
from gye_abm.config import Config, LLMConfig, load_config
from gye_abm.model import GYEModel
from gye_abm.render.prompts import TEMPLATE_VERSION, PromptRenderer, parse_reply, template_hash
from gye_abm.run import run
from tests.conftest import small_config

PROFILE = Profile(
    agent_type="homeowner",
    years_in_area=12,
    prior_fire_exp=True,
    income_band=2,
    hh_size=3,
    mobility_limit=False,
    risk_perception=4,
    has_vehicle=True,
    structure_id=5,
)


def _obs(
    kind: DecisionKind = DecisionKind.EVENT, agent_id: int = 1, tick: int | None = 1, **kw: Any
) -> Observation:
    base: dict[str, Any] = dict(
        agent_id=agent_id,
        slot=agent_id,
        kind=kind,
        year=2,
        event_index=0 if tick else None,
        tick=tick,
        tick_minutes=5.0,
        profile=PROFILE,
        income=50_000.0,
        ds_level=0,
        hardened=False,
        go_bag=False,
        insured=True,
        insurable=True,
        prepared=False,
        defending=False,
        location=(0, 0),
        memory=(MemoryEntry(1, "fire_nearby"),),
        weather="dry",
        smoke_visible=True,
        dist_to_fire=20.0,
        warning=WarningLevel.SET,
        prices={"ds_basic": 4500.0, "ds_full": 15000.0, "harden": 25000.0, "go_bag": 150.0},
        premium=2000.0,
        premium_if_mitigated=1500.0,
    )
    base.update(kw)
    return Observation(**base)


def _mask(o: Observation) -> ActionMask:
    return build_mask(
        o.kind, MaskState(o.profile.agent_type, warning=o.warning, prepared=o.prepared)
    )


def _cfg(tmp_path: Path, *extra: str) -> LLMConfig:
    return load_config(
        overrides=[
            "backend.llm.client=mock",
            f"backend.llm.cache_path={tmp_path / 'cache.sqlite'}",
            *extra,
        ]
    ).backend.llm


def _backend(cfg: LLMConfig, junk_rate: float = 0.0) -> LLMBackend:
    return LLMBackend(cfg, cell_size_m=50.0, client=MockClient(cfg, junk_rate=junk_rate))


def _sim_cfg(tmp_path: Path, *extra: str) -> Config:
    return small_config(
        "weather=dry",
        "event.ignitions_per_season=1",
        "time.years=1",
        "backend.name=llm",
        "backend.llm.client=mock",
        f"backend.llm.cache_path={tmp_path / 'cache.sqlite'}",
        "output.decision_log=all",
        *extra,
    )


# ------------------------------------------------------------------ prompts


def test_prompt_offers_exactly_the_mask_in_text_and_schema() -> None:
    r = PromptRenderer(load_config().backend.llm.prompt, 50.0)
    o = _obs()
    m = _mask(o)
    p = r.render(o, m, paraphrase=0, order=None, elapsed_min=0)
    assert set(p.option_ids) == {str(a) for a in m.allowed}
    assert p.schema["properties"]["action"]["enum"] == list(p.option_ids)
    text = p.messages[1][1]
    for a in Action:
        assert (f"- {a}:" in text) == (a in m), a
    assert "SET" in text and "smoke" in text and "1 km" in text


def test_shuffle_paraphrase_and_persona_variants() -> None:
    base = load_config().backend.llm.prompt
    o, m = _obs(), _mask(_obs())
    r = PromptRenderer(base, 50.0)
    a = r.render(o, m, paraphrase=0, order=None)
    b = r.render(o, m, paraphrase=0, order=list(reversed(range(len(m)))))
    assert set(a.option_ids) == set(b.option_ids) and a.option_ids != b.option_ids
    c = r.render(o, m, paraphrase=2, order=None)
    assert c.messages[0] != a.messages[0] and c.key != a.key
    np_ = PromptRenderer(base.model_copy(update={"persona": False}), 50.0)
    d = np_.render(o, m, paraphrase=0, order=None).messages[1][1]
    assert "income" in a.messages[1][1] and "income" not in d and "12 years" not in d
    assert "SET" in d  # the situation stays


def test_template_is_versioned() -> None:
    assert TEMPLATE_VERSION == "prompts-v1"
    assert len(template_hash()) == 12 and template_hash() == template_hash()


def test_tenure_prompt_is_end_of_season() -> None:
    r = PromptRenderer(load_config().backend.llm.prompt, 50.0)
    o = _obs(DecisionKind.TENURE, tick=None, lost_home_this_year=True)
    text = r.render(
        o, ActionMask(DecisionKind.TENURE, (Action.STAY, Action.MOVE)), paraphrase=0, order=None
    ).messages[1][1]
    assert "is over" in text and "destroyed" in text and "year 3" in text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"action": "stay", "rationale": "home"}', ("stay", "home")),
        ('```json\n{"action":"move"}\n```', ("move", None)),
        ("Sure! I would stay", (None, None)),
        ('{"action": "fly"}', (None, None)),
        ('{"action": ', (None, None)),
        ("[1, 2]", (None, None)),
        (None, (None, None)),
    ],
)
def test_parse_reply(text: str | None, expected: tuple[str | None, str | None]) -> None:
    assert parse_reply(text, ("stay", "move")) == expected


# ------------------------------------------------------------------ backend


def test_each_decision_draws_a_fixed_number_of_randoms(tmp_path: Path) -> None:
    be = _backend(_cfg(tmp_path))
    forced = ActionMask(DecisionKind.EVENT, (Action.NONE,))
    g1, g2 = np.random.default_rng(5), np.random.default_rng(5)
    be.decide(_obs(), forced, g1)
    be.decide(_obs(agent_id=2), _mask(_obs()), g2)
    assert g1.integers(1 << 30) == g2.integers(1 << 30)


def test_forced_and_reused_decisions_make_no_calls(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, "backend.llm.prompt.shuffle_options=true")
    be = _backend(cfg)
    g = np.random.default_rng(0)
    be.decide(_obs(), ActionMask(DecisionKind.EVENT, (Action.NONE,)), g)
    assert be.client.calls == 0
    d1 = be.decide(_obs(tick=1), _mask(_obs()), g)
    d2 = be.decide(_obs(tick=2), _mask(_obs()), g)  # 5 min later: same 15-min bin
    assert be.client.calls == 1
    assert d2.meta["source"] == "reuse" and d2.action == d1.action
    be.decide(_obs(tick=4), _mask(_obs()), g)  # 15 min: the prompt changes
    assert be.client.calls == 2
    s = be.stats()
    assert s["forced"] == 1 and s["reused"] == 1 and s["model_calls"] == 2


def test_unparseable_replies_are_retried_once_then_fall_back(tmp_path: Path) -> None:
    # junk on first try only (the mock answers properly once corrected)
    be = _backend(_cfg(tmp_path), junk_rate=1.0)
    obs = [_obs(agent_id=i) for i in range(20)]
    out = be.decide_batch(
        obs, [_mask(o) for o in obs], [np.random.default_rng(i) for i in range(20)]
    )
    s = be.stats()
    assert s["retries"] == 20 and s["parse_failures"] == 20 and s["fallbacks"] == 0
    assert all(d.meta["attempts"] == 2 for d in out)

    be0 = _backend(
        _cfg(
            tmp_path,
            "backend.llm.retries=0",
            "backend.llm.cache_path=" + str(tmp_path / "c2.sqlite"),
        ),
        junk_rate=1.0,
    )
    out = be0.decide_batch(
        obs, [_mask(o) for o in obs], [np.random.default_rng(i) for i in range(20)]
    )
    s = be0.stats()
    assert s["fallbacks"] == 20 and s["fallback_rate"] == 1.0
    assert s["fallback_reasons"] == {"parse": 20}
    assert {d.action for d in out} == {Action.WAIT_AND_SEE}


def test_default_actions_per_kind(tmp_path: Path) -> None:
    be = _backend(_cfg(tmp_path, "backend.llm.retries=0"), junk_rate=1.0)
    g = np.random.default_rng(0)
    ins = _obs(DecisionKind.INSURANCE, tick=None)
    d = be.decide(ins, ActionMask(DecisionKind.INSURANCE, (Action.INSURE, Action.NO_INSURE)), g)
    assert d.action is Action.INSURE and d.meta["fallback_reason"] == "parse"  # 'keep': insured
    mit = _obs(DecisionKind.MITIGATION, tick=None)
    d = be.decide(mit, build_mask(DecisionKind.MITIGATION, MaskState("homeowner")), g)
    assert d.action is Action.NO_ACTION


def test_call_cap(tmp_path: Path) -> None:
    be = _backend(_cfg(tmp_path, "backend.llm.max_calls_per_run=5"))
    obs = [_obs(agent_id=i) for i in range(12)]
    be.decide_batch(obs, [_mask(o) for o in obs], [np.random.default_rng(i) for i in range(12)])
    s = be.stats()
    assert s["model_calls"] == 5 and s["fallback_reasons"] == {"call_cap": 7}


def test_readonly_cache_replays_and_counts_misses(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    obs = [_obs(agent_id=i) for i in range(6)]
    rngs = lambda: [np.random.default_rng(i) for i in range(6)]  # noqa: E731
    be = _backend(cfg)
    first = be.decide_batch(obs, [_mask(o) for o in obs], rngs())
    be.close()
    ro = _backend(cfg.model_copy(update={"cache_mode": "readonly"}))
    again = ro.decide_batch(obs, [_mask(o) for o in obs], rngs())
    assert ro.client.calls == 0 and [d.action for d in again] == [d.action for d in first]
    new = [_obs(agent_id=100)]
    d = ro.decide_batch(new, [_mask(new[0])], [np.random.default_rng(9)])[0]
    assert d.meta["fallback_reason"] == "cache_miss" and ro.client.calls == 0


def test_rationale_is_logged_never_used(tmp_path: Path) -> None:
    m = GYEModel(_sim_cfg(tmp_path))
    m.run()
    d = m.recorder.frames()["decisions"]
    llm = d.filter(pl.col("decision_source").is_in(["model", "cache"]))
    assert llm.height > 0 and (llm["rationale"] == "mock reasoning").all()
    assert set(d["decision_source"].unique()) <= {"model", "cache", "reuse", "forced", "fallback"}


# ------------------------------------------------------------------ runs


def test_cached_rerun_makes_zero_model_calls(tmp_path: Path) -> None:
    """M6 acceptance (with the mock model; the real-model run is in docs/how_it_works.md)."""
    out = []
    for _ in range(2):
        m = GYEModel(_sim_cfg(tmp_path))
        m.run()
        out.append((m.backend.stats(), list(m.recorder.decisions)))
        m.backend.close()
    (s1, d1), (s2, d2) = out
    assert s1["model_calls"] > 100
    assert s2["model_calls"] == 0 and s2["cache_hits"] == s1["requests"]
    strip = lambda rows: [{k: v for k, v in r.items() if k != "decision_source"} for r in rows]  # noqa: E731
    assert strip(d1) == strip(d2)


def test_run_reports_fallback_rate_and_prompt_version(tmp_path: Path) -> None:
    out = run(_sim_cfg(tmp_path), tmp_path / "runs", run_id="llm1")
    man = json.loads((out / "manifest.json").read_text())
    stats = json.loads((out / "backend_stats.json").read_text())
    assert "fallback_rate" in stats and man["backend_stats"] == stats
    assert man["backend"]["prompt"]["template_version"] == TEMPLATE_VERSION
    assert man["backend"]["prompt"]["template_hash"] == template_hash()
    assert man["backend"]["model"] == "mock"
    dec = pl.read_parquet(out / "decisions.parquet")
    assert "rationale" in dec.columns and "decision_source" in dec.columns


def test_backend_swap_identity_with_llm(tmp_path: Path) -> None:
    a = GYEModel(small_config("weather=dry", "event.ignitions_per_season=1", "time.years=1"))
    b = GYEModel(_sim_cfg(tmp_path))
    assert a.land.fingerprint() == b.land.fingerprint()
    a.run()
    b.run()
    assert a.recorder.decisions != b.recorder.decisions
    assert [(t.year, t.event, t.ignition, t.wind_dir_deg) for t in a.traces] == [
        (t.year, t.event, t.ignition, t.wind_dir_deg) for t in b.traces
    ]
    assert [t.present_slots for t in a.traces] == [t.present_slots for t in b.traces]


def test_replaying_llm_decisions_reproduces_the_run(tmp_path: Path) -> None:
    cfg = _sim_cfg(tmp_path)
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


# ------------------------------------------------------------------ HTTP client


class _Stub(BaseHTTPRequestHandler):
    """Minimal OpenAI-compatible server backed by the mock model."""

    bodies: ClassVar[list[dict[str, Any]]] = []
    fail_every: int = 0
    n = 0

    def log_message(self, *a: Any) -> None:
        pass

    def _send(self, code: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        self._send(200, {"data": [{"id": "stub-model"}]})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).bodies.append(body)
        type(self).n += 1
        if self.fail_every and type(self).n % self.fail_every == 0:
            self._send(500, {"error": "boom"})
            return
        msgs = tuple((m["role"], m["content"]) for m in body["messages"])
        schema = body["response_format"]["json_schema"]["schema"]
        mock = MockClient(load_config().backend.llm)
        text = mock.complete([ChatRequest(msgs, schema, body.get("seed"))])[0].text
        self._send(
            200,
            {
                "choices": [{"message": {"content": text}}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 10},
            },
        )


@pytest.fixture
def stub_server() -> Any:
    _Stub.bodies, _Stub.n, _Stub.fail_every = [], 0, 0
    srv = HTTPServer(("127.0.0.1", 0), _Stub)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


def test_openai_client_end_to_end(stub_server: str, tmp_path: Path) -> None:
    cfg = load_config(
        overrides=[
            f"backend.llm.base_url={stub_server}",
            "backend.llm.model=stub-model",
            f"backend.llm.cache_path={tmp_path / 'c.sqlite'}",
            "backend.llm.concurrency=4",
        ]
    ).backend.llm
    be = LLMBackend(cfg, cell_size_m=50.0)
    obs = [_obs(agent_id=i) for i in range(10)]
    out = be.decide_batch(
        obs, [_mask(o) for o in obs], [np.random.default_rng(i) for i in range(10)]
    )
    assert all(d.meta["source"] == "model" for d in out)
    b = _Stub.bodies[0]
    assert b["model"] == "stub-model" and b["reasoning_effort"] == "none"
    assert b["response_format"]["type"] == "json_schema" and isinstance(b["seed"], int)
    assert be.stats()["prompt_tokens"] == 400


def test_transport_errors_are_retried_then_counted(stub_server: str, tmp_path: Path) -> None:
    _Stub.fail_every = 2
    cfg = load_config(
        overrides=[
            f"backend.llm.base_url={stub_server}",
            "backend.llm.model=stub-model",
            f"backend.llm.cache_path={tmp_path / 'c.sqlite'}",
            "backend.llm.concurrency=1",
        ]
    ).backend.llm
    be = LLMBackend(cfg, cell_size_m=50.0)
    obs = [_obs(agent_id=i) for i in range(8)]
    be.decide_batch(obs, [_mask(o) for o in obs], [np.random.default_rng(i) for i in range(8)])
    s = be.stats()
    assert s["transport_errors"] > 0 and s["retries"] > 0
    assert s["fallbacks"] == s["fallback_reasons"].get("error", 0)
    assert s["answered_by_model"] + s["fallbacks"] == 8


def test_missing_server_gives_a_clear_error(tmp_path: Path) -> None:
    cfg = load_config(
        overrides=[
            "backend.llm.base_url=http://127.0.0.1:9/v1",
            f"backend.llm.cache_path={tmp_path / 'c'}",
        ]
    ).backend.llm
    with pytest.raises(RuntimeError, match="ollama serve"):
        OpenAICompatClient(cfg).check()
    with pytest.raises(FileNotFoundError):
        ResponseCache(tmp_path / "nope.sqlite", "readonly")
