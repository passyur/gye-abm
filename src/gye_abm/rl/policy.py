"""Policies as plain numpy weights: one actor and one critic per agent type.

Training (``gye_abm.rl.ppo``) uses torch; acting does not. The trainer exports
its networks to this format after every update, so rollout workers, the RL
backend and saved model files all run the same numpy forward pass, and a
simulation run never imports torch.

A saved policy is a directory with ``policy.npz`` and ``manifest.json``. The
manifest records the RL renderer fingerprint, the action list, the reward
settings, the training seed and the training curve. Loading checks the
fingerprint and the weights' hash.
"""

from __future__ import annotations

import hashlib
import io
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from gye_abm.render.rl_features import (
    ACTIONS,
    N_ACTIONS,
    N_FEATURES,
    RL_RENDERER_VERSION,
    RL_RENDERER_VERSIONS,
    rl_fingerprint,
)

TYPES = ("homeowner", "renter", "second_home", "tourist")
NEG = np.float32(-1e9)
_POLICY_CACHE_LIMIT = 32
_POLICY_CACHE: dict[str, dict[str, np.ndarray]] = {}
FRAMING = (
    "RL is a normative benchmark: it learns what is optimal under the reward, "
    "not what people do. Do not read it as a model of behavior."
)


HUMAN_FRAMING = (
    "Human-regularised RL: the reward pulls toward what is optimal, a KL penalty pulls "
    "toward the fitted behavioral model. It is only as human as that model and its data."
)


@dataclass
class MLP:
    """tanh hidden layers, linear output. ``layers`` = [(W, b), ...], W is (in, out)."""

    layers: list[tuple[np.ndarray, np.ndarray]]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        h = x.astype(np.float32, copy=False)
        last = len(self.layers) - 1
        for i, (W, b) in enumerate(self.layers):
            h = h @ W + b
            if i < last:
                h = np.tanh(h)
        return h

    @classmethod
    def init(cls, sizes: list[int], rng: np.random.Generator, out_scale: float) -> MLP:
        layers = []
        for i, (n_in, n_out) in enumerate(itertools.pairwise(sizes)):
            gain = out_scale if i == len(sizes) - 2 else np.sqrt(2.0)
            W, _ = np.linalg.qr(rng.standard_normal((max(n_in, n_out), min(n_in, n_out))))
            W = W if n_in >= n_out else W.T
            layers.append(
                ((gain * W[:n_in, :n_out]).astype(np.float32), np.zeros(n_out, np.float32))
            )
        return cls(layers)


@dataclass
class TypePolicy:
    actor: MLP
    critic: MLP

    def logits(self, x: np.ndarray) -> np.ndarray:
        return self.actor(x)

    def value(self, x: np.ndarray) -> np.ndarray:
        return self.critic(x)[:, 0]


def masked_logits(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.where(mask.astype(bool), logits, NEG)


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


@dataclass
class PolicySet:
    policies: dict[str, TypePolicy]
    hidden: tuple[int, ...]
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def init(cls, hidden: tuple[int, ...], seed: int) -> PolicySet:
        rng = np.random.default_rng(seed)
        pols = {}
        for t in TYPES:
            actor = MLP.init([N_FEATURES, *hidden, N_ACTIONS], rng, out_scale=0.01)
            critic = MLP.init([N_FEATURES, *hidden, 1], rng, out_scale=1.0)
            pols[t] = TypePolicy(actor, critic)
        return cls(pols, tuple(hidden))

    def __getitem__(self, agent_type: str) -> TypePolicy:
        return self.policies[agent_type]

    def act(
        self,
        agent_type: str,
        x: np.ndarray,
        mask: np.ndarray,
        gumbel: np.ndarray | None,
        prior: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Actions, their log-probabilities and the full masked log-probs.

        ``gumbel`` (n, N_ACTIONS) samples by Gumbel-max; ``None`` takes the most
        likely allowed action. ``prior`` (human log-probabilities, same shape) makes
        the network a learned adjustment: policy = softmax(prior + network).
        """
        z0 = self[agent_type].logits(x)
        logp = log_softmax(masked_logits(z0 if prior is None else z0 + prior, mask))
        z = logp if gumbel is None else logp + gumbel
        z = np.where(mask.astype(bool), z, -np.inf)
        a = z.argmax(axis=1)
        return a, logp[np.arange(len(a)), a], logp

    # ---------------------------------------------------------------- arrays

    def to_arrays(self) -> dict[str, np.ndarray]:
        out = {}
        for t, p in self.policies.items():
            for part, net in (("actor", p.actor), ("critic", p.critic)):
                for i, (W, b) in enumerate(net.layers):
                    out[f"{t}.{part}.{i}.W"] = W
                    out[f"{t}.{part}.{i}.b"] = b
        return out

    @classmethod
    def from_arrays(
        cls, arrays: dict[str, np.ndarray], hidden: tuple[int, ...], meta: dict[str, Any]
    ) -> PolicySet:
        n_layers = len(hidden) + 1
        pols = {}
        for t in TYPES:
            nets = []
            for part in ("actor", "critic"):
                layers = [
                    (
                        np.asarray(arrays[f"{t}.{part}.{i}.W"], np.float32),
                        np.asarray(arrays[f"{t}.{part}.{i}.b"], np.float32),
                    )
                    for i in range(n_layers)
                ]
                nets.append(MLP(layers))
            pols[t] = TypePolicy(nets[0], nets[1])
        return cls(pols, tuple(hidden), meta)

    # ------------------------------------------------------------------- disk

    def save(self, out: Path, extra: dict[str, Any] | None = None) -> Path:
        out.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        np.savez(buf, **self.to_arrays())  # type: ignore[arg-type]
        raw = buf.getvalue()
        (out / "policy.npz").write_bytes(raw)
        manifest = {
            "framing": FRAMING,
            "renderer_version": RL_RENDERER_VERSION,
            "renderer_fingerprint": rl_fingerprint(),
            "actions": [str(a) for a in ACTIONS],
            "n_features": N_FEATURES,
            "hidden": list(self.hidden),
            "types": list(TYPES),
            "policy_sha256": hashlib.sha256(raw).hexdigest(),
            **self.meta,
            **(extra or {}),
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
        return out

    @classmethod
    def load(cls, path: str | Path) -> PolicySet:
        d = Path(path)
        if not (d / "manifest.json").exists():
            raise FileNotFoundError(
                f"no trained RL policy at {d}: train one with `make train-rl` "
                "(train/train_rl.py) or set backend.rl.model_dir"
            )
        manifest = json.loads((d / "manifest.json").read_text())
        known = {v: rl_fingerprint(v) for v in RL_RENDERER_VERSIONS}
        if known.get(manifest["renderer_version"]) != manifest["renderer_fingerprint"]:
            raise ValueError(
                f"policy at {d} was trained with RL features "
                f"{manifest['renderer_version']} ({manifest['renderer_fingerprint']}); "
                f"this code renders {RL_RENDERER_VERSION} ({rl_fingerprint()}). Retrain it."
            )
        raw = (d / "policy.npz").read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != manifest["policy_sha256"]:
            raise ValueError(f"policy.npz at {d} does not match its manifest hash")
        arrays = _POLICY_CACHE.get(digest)
        if arrays is None:
            with np.load(io.BytesIO(raw)) as z:
                arrays = {k: np.array(z[k], copy=True) for k in z.files}
            for arr in arrays.values():
                arr.flags.writeable = False
            if len(_POLICY_CACHE) >= _POLICY_CACHE_LIMIT:
                _POLICY_CACHE.clear()
            _POLICY_CACHE[digest] = arrays
        return cls.from_arrays(arrays, tuple(manifest["hidden"]), manifest)
