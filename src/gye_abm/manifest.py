"""Run manifest: everything needed to reproduce one run."""

from __future__ import annotations

import functools
import hashlib
import json
import platform
import socket
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from gye_abm.config import Config
from gye_abm.seeding import Seeds

TRACKED_PACKAGES = (
    "gye-abm",
    "mesa",
    "numpy",
    "networkx",
    "pydantic",
    "polars",
    "pyarrow",
    "scipy",
)


def git_commit(cwd: Path | None = None) -> dict[str, Any]:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=cwd
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"], capture_output=True, text=True, cwd=cwd
            ).stdout.strip()
        )
        return {"sha": sha, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"sha": None, "dirty": None}


@functools.cache
def _cached_package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for p in TRACKED_PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


@functools.cache
def _cached_platform() -> str:
    return platform.platform()


@functools.cache
def _cached_hostname() -> str:
    return socket.gethostname()


def package_versions() -> dict[str, str | None]:
    return dict(_cached_package_versions())


def config_hash(cfg: Config) -> str:
    blob = json.dumps(cfg.model_dump(mode="json"), sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def build_manifest(
    cfg: Config,
    run_id: str,
    *,
    backend_info: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
    git: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "created_utc": datetime.now(UTC).isoformat(),
        "config_hash": config_hash(cfg),
        "config": cfg.model_dump(mode="json"),
        "git": git or git_commit(Path(__file__).parent),
        "python": sys.version,
        "platform": _cached_platform(),
        "hostname": _cached_hostname(),
        "packages": package_versions(),
        "seeds": {"master": cfg.seed, "streams": Seeds(cfg.seed).child_seeds()},
        # Filled in by the LLM / behavioral / RL backends once they exist.
        "backend": backend_info or {"name": cfg.backend.name},
        "prompt_template_versions": {},
        "model_ids": {},
        **(extra or {}),
    }


def write_manifest(path: Path, manifest: dict[str, Any]) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    out = path / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2, sort_keys=False, default=str))
    return out
