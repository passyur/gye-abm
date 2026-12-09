"""Model clients and the response cache for the LLM backend.

* :class:`OpenAICompatClient`: any OpenAI-compatible ``/chat/completions`` server
  (Ollama on a laptop, vLLM on HPC). A batch is sent as concurrent requests,
  ``concurrency`` in flight, so the server can batch them.
* :class:`MockClient`: deterministic fake model for tests; can be told to return
  junk to exercise retries and fallbacks.
* :class:`ResponseCache`: SQLite, keyed on the full request body (model, messages,
  sampling params incl. seed, response format), so a rerun costs nothing and can be
  replayed without a GPU (``cache_mode=readonly``).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from gye_abm.config import LLMConfig


@dataclass(frozen=True)
class ChatRequest:
    messages: tuple[tuple[str, str], ...]
    schema: dict[str, Any] | None
    seed: int | None


@dataclass
class ChatResult:
    text: str | None
    error: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cached: bool = False


class LLMClient(Protocol):
    model: str
    calls: int

    def body(self, req: ChatRequest) -> dict[str, Any]: ...

    def complete(self, reqs: list[ChatRequest]) -> list[ChatResult]: ...

    def describe(self) -> dict[str, Any]: ...

    def check(self) -> None: ...


def _body(cfg: LLMConfig, req: ChatRequest) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": cfg.model,
        "messages": [{"role": r, "content": c} for r, c in req.messages],
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
    }
    if req.seed is not None:
        body["seed"] = int(req.seed)
    if req.schema is not None:
        if cfg.response_format == "json_schema":
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "decision", "strict": True, "schema": req.schema},
            }
        elif cfg.response_format == "guided_json":
            body["guided_json"] = req.schema
        elif cfg.response_format == "json_object":
            body["response_format"] = {"type": "json_object"}
    body.update(cfg.extra_body)
    return body


class OpenAICompatClient:
    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg
        self.model = cfg.model
        self.calls = 0
        self.url = cfg.base_url.rstrip("/")
        key = os.environ.get(cfg.api_key_env)
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}

    def body(self, req: ChatRequest) -> dict[str, Any]:
        return _body(self.cfg, req)

    def describe(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "client": "openai",
            "base_url": self.cfg.base_url,
            "model": self.cfg.model,
            "quantization": self.cfg.quantization,
        }
        out["model_digest"] = self._ollama_digest()
        return out

    def _ollama_digest(self) -> str | None:
        """Best effort: Ollama exposes model digests at /api/tags (not part of the
        OpenAI API). Returns None on any other server."""
        import httpx

        root = self.url.removesuffix("/v1")
        try:
            r = httpx.get(f"{root}/api/tags", timeout=5)
            for m in r.json().get("models", []):
                if m.get("name") == self.cfg.model or m.get("model") == self.cfg.model:
                    return str(m.get("digest"))
        except Exception:
            return None
        return None

    def check(self) -> None:
        import httpx

        try:
            r = httpx.get(f"{self.url}/models", headers=self.headers, timeout=10)
            r.raise_for_status()
        except Exception as e:
            raise RuntimeError(
                f"no OpenAI-compatible server at {self.cfg.base_url} ({e}). Start one "
                "(`ollama serve`, or vLLM), or replay a cache with backend.llm.cache_mode=readonly."
            ) from e
        names = {m.get("id") for m in r.json().get("data", [])}
        if names and self.cfg.model not in names:
            raise RuntimeError(
                f"model {self.cfg.model!r} is not served at {self.cfg.base_url}; "
                f"available: {sorted(n for n in names if n)}"
            )

    def complete(self, reqs: list[ChatRequest]) -> list[ChatResult]:
        if not reqs:
            return []
        return asyncio.run(self._all(reqs))

    async def _all(self, reqs: list[ChatRequest]) -> list[ChatResult]:
        import httpx

        sem = asyncio.Semaphore(self.cfg.concurrency)
        async with httpx.AsyncClient(timeout=self.cfg.timeout_s, headers=self.headers) as http:

            async def one(req: ChatRequest) -> ChatResult:
                async with sem:
                    self.calls += 1
                    t0 = time.perf_counter()
                    try:
                        r = await http.post(f"{self.url}/chat/completions", json=self.body(req))
                        r.raise_for_status()
                        d = r.json()
                        u = d.get("usage") or {}
                        return ChatResult(
                            d["choices"][0]["message"].get("content"),
                            None,
                            int(u.get("prompt_tokens", 0)),
                            int(u.get("completion_tokens", 0)),
                            (time.perf_counter() - t0) * 1000,
                        )
                    except Exception as e:
                        return ChatResult(
                            None,
                            f"{type(e).__name__}: {e}"[:300],
                            latency_ms=(time.perf_counter() - t0) * 1000,
                        )

            return list(await asyncio.gather(*(one(r) for r in reqs)))


@dataclass
class MockClient:
    """Deterministic fake model. Picks an allowed option by hashing the request,
    leaning towards leaving when the prompt mentions GO, SET or flames, so runs
    have some structure. ``junk_rate`` of replies are unparseable."""

    cfg: LLMConfig
    junk_rate: float = 0.0
    model: str = "mock"
    calls: int = 0
    seen: list[dict[str, Any]] = field(default_factory=list)

    def body(self, req: ChatRequest) -> dict[str, Any]:
        return {**_body(self.cfg, req), "model": self.model}

    def describe(self) -> dict[str, Any]:
        return {"client": "mock", "model": self.model, "junk_rate": self.junk_rate}

    def check(self) -> None:
        return None

    def complete(self, reqs: list[ChatRequest]) -> list[ChatResult]:
        out = []
        for req in reqs:
            self.calls += 1
            body = self.body(req)
            self.seen.append(body)
            h = int(hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest(), 16)
            u = (h % 10_000) / 10_000
            if u < self.junk_rate and not any(r == "assistant" for r, _ in req.messages):
                out.append(ChatResult("Sure! I think I would probably", None, 50, 8, 1.0))
                continue
            opts: list[str] = (
                (req.schema or {}).get("properties", {}).get("action", {}).get("enum", [])
            )
            text = req.messages[-1][1]
            urgent = any(k in text for k in ("GO.", "SET.", "can see flames"))
            leave = [o for o in opts if o.startswith("evacuate") or o == "leave_early"]
            pool = leave if (urgent and leave and (h >> 20) % 3) else opts
            choice = pool[(h >> 8) % len(pool)]
            reply = json.dumps({"action": choice, "rationale": "mock reasoning"})
            out.append(ChatResult(reply, None, 50, 12, 1.0))
        return out


class ResponseCache:
    """SQLite cache of raw replies (parseable or not), keyed on the request body."""

    def __init__(self, path: str | Path, mode: str = "readwrite") -> None:
        self.mode = mode
        self.path = Path(path)
        self.hits = 0
        self.misses = 0
        self.db: sqlite3.Connection | None = None
        if mode == "off":
            return
        if mode == "readonly" and not self.path.exists():
            raise FileNotFoundError(f"cache_mode=readonly but {self.path} does not exist")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, model TEXT, body TEXT, "
            "text TEXT, prompt_tokens INT, completion_tokens INT, latency_ms REAL, created TEXT)"
        )
        self.db.commit()

    @staticmethod
    def key(body: dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

    def get(self, key: str) -> ChatResult | None:
        if self.db is None:
            return None
        row = self.db.execute(
            "SELECT text, prompt_tokens, completion_tokens, latency_ms FROM replies WHERE key=?",
            (key,),
        ).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return ChatResult(row[0], None, row[1], row[2], row[3], cached=True)

    def put_many(self, items: list[tuple[str, dict[str, Any], ChatResult]]) -> None:
        if self.db is None or self.mode != "readwrite":
            return
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.db.executemany(
            "INSERT OR REPLACE INTO replies VALUES (?,?,?,?,?,?,?,?)",
            [
                (
                    k,
                    b.get("model"),
                    json.dumps(b, sort_keys=True),
                    r.text,
                    r.prompt_tokens,
                    r.completion_tokens,
                    r.latency_ms,
                    now,
                )
                for k, b, r in items
                if r.error is None
            ],
        )
        self.db.commit()

    def size(self) -> int:
        if self.db is None:
            return 0
        return int(self.db.execute("SELECT COUNT(*) FROM replies").fetchone()[0])

    def close(self) -> None:
        if self.db is not None:
            self.db.close()
            self.db = None


def make_client(cfg: LLMConfig) -> LLMClient:
    if cfg.client == "mock":
        return MockClient(cfg)
    return OpenAICompatClient(cfg)
