"""Single-run entry point.

Examples::

    gye-run --noop                                   # write a manifest only
    gye-run -c configs/base.yaml -o time.years=30 -o seed=3
    gye-run -c configs/base.yaml -c configs/policies/subsidy.yaml -o weather=dry
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from gye_abm.config import Config, load_config
from gye_abm.manifest import build_manifest, write_manifest
from gye_abm.parallel import configure_worker_threads

log = logging.getLogger("gye_abm")


def setup_logging(level: str = "INFO", logfile: Path | None = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if logfile is not None:
        logfile.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(logfile))
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per LLM request otherwise


def make_run_id(cfg: Config) -> str:
    return (
        f"{cfg.policy.name}__{cfg.backend.name}__{cfg.landscape.template}"
        f"__{cfg.weather}__s{cfg.seed}__{uuid.uuid4().hex[:6]}"
    )


def run(
    cfg: Config,
    out_root: Path,
    *,
    noop: bool = False,
    run_id: str | None = None,
    tables: Sequence[str] | None = None,
    git: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Run one simulation (or a no-op) and write outputs under ``out_root/run_id``.

    ``tables`` limits which tables are written, ``git`` skips asking git again, and
    ``extra`` goes into the manifest (all three are for grids)."""
    run_id = run_id or make_run_id(cfg)
    out = out_root / run_id
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if noop:
        write_manifest(out, build_manifest(cfg, run_id, extra={"noop": True}))
        log.info("no-op run: wrote manifest to %s", out)
        return out

    from gye_abm.model import GYEModel  # local import keeps --noop light

    model = GYEModel(cfg)
    try:
        model.run()
    finally:
        model.backend.close()
    model.recorder.write(out, tables)
    stats = model.backend.stats()
    manifest = build_manifest(
        cfg,
        run_id,
        backend_info=model.backend_info(),
        extra={
            "noop": False,
            "wall_seconds": round(time.perf_counter() - t0, 3),
            "decisions": model.n_decisions,
            "decide_seconds": round(model.decide_seconds, 4),
            "backend_stats": stats,
            **(extra or {}),
        },
        git=git,
    )
    write_manifest(out, manifest)
    if stats:
        (out / "backend_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
        if "fallback_rate" in stats:
            log.info(
                "backend %s: %s model calls, %s cache hits, %s reused, fallback rate %.4f (%s)",
                model.backend.name,
                stats.get("model_calls"),
                stats.get("cache_hits"),
                stats.get("reused"),
                stats["fallback_rate"],
                stats.get("fallback_reasons") or "none",
            )
    log.info("run %s finished in %.1fs -> %s", run_id, time.perf_counter() - t0, out)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument(
        "-c", "--config", action="append", default=[], help="YAML file(s), merged in order"
    )
    ap.add_argument(
        "-o", "--set", action="append", default=[], dest="overrides", help="key.path=value"
    )
    ap.add_argument("--out", default="runs", type=Path, help="Run store root")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--noop", action="store_true", help="Write the manifest and exit")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)
    configure_worker_threads()
    setup_logging(args.log_level)
    cfg = load_config(args.config, args.overrides)
    run(cfg, args.out, noop=args.noop, run_id=args.run_id)


if __name__ == "__main__":
    main()
