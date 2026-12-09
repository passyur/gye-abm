"""Render landscapes and fires to RGB frames / GIFs (no hand-edited figures)."""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v3 as iio
import numpy as np

from gye_abm.config import FUEL_NAMES, Config, load_config
from gye_abm.seeding import Seeds, Stream
from gye_abm.world.fire import BURNED, BURNING, CAFireModel, FireState
from gye_abm.world.landscape import Landscape, generate_landscape

FUEL_RGB = {
    "nonburnable": (170, 170, 160),
    "grass": (214, 206, 120),
    "sagebrush": (168, 176, 120),
    "lodgepole": (52, 102, 60),
    "mixed_conifer": (34, 78, 52),
    "developed": (205, 190, 170),
}


def base_rgb(land: Landscape) -> np.ndarray:
    pal = np.array([FUEL_RGB[n] for n in FUEL_NAMES], np.uint8)
    img = pal[land.fuel].astype(np.float32)
    # hillshade-ish tint from elevation
    rel = (land.elevation - land.elevation.min()) / max(float(np.ptp(land.elevation)), 1e-6)
    img *= (0.8 + 0.3 * rel)[..., None]
    img[land.road] = (90, 90, 90)
    sr, sc = land.struct_rc[:, 0], land.struct_rc[:, 1]
    img[sr, sc] = (250, 250, 245)
    if len(land.campsites):
        img[land.campsites[:, 0], land.campsites[:, 1]] = (90, 160, 230)
    return np.clip(img, 0, 255).astype(np.uint8)


def fire_frame(base: np.ndarray, status: np.ndarray, scale: int = 3) -> np.ndarray:
    img = base.copy()
    img[status == BURNED] = (30, 25, 25)
    img[status == BURNING] = (255, 90, 20)
    if scale > 1:
        img = np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)
    return img


def simulate_frames(
    cfg: Config, ignition: tuple[int, int] | None = None
) -> tuple[Landscape, list[np.ndarray]]:
    seeds = Seeds(cfg.seed)
    land = generate_landscape(cfg.landscape, cfg.fire, seed=cfg.seed)
    fm = CAFireModel(land.fuel, land.elevation, land.cell_size_m, cfg.fire, road=land.road)
    w = cfg.weather_preset
    recept = fm.receptivity(fm.moisture_factor(land.moisture_offset, w))
    if ignition is None:
        # a forest cell ~30 cells upwind (SW) of the first structure
        r0, c0 = land.struct_rc[0]
        ignition = (min(int(r0) + 25, land.shape[0] - 1), max(int(c0) - 25, 0))
    state: FireState = fm.new_state(np.array([ignition]), recept, w, seeds.rng(Stream.FIRE, 0, 0))
    frames = [state.status.copy()]
    while state.active and state.tick < cfg.event.max_ticks:
        fm.step(state)
        frames.append(state.status.copy())
    return land, frames


def write_gif(path: Path, land: Landscape, frames: list[np.ndarray], scale: int = 3) -> Path:
    base = base_rgb(land)
    imgs = [fire_frame(base, f, scale) for f in frames]
    path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, np.stack(imgs), duration=80, loop=0)
    return path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Render one fire as a GIF")
    ap.add_argument("-c", "--config", action="append", default=[])
    ap.add_argument("-o", "--set", action="append", default=[], dest="overrides")
    ap.add_argument("--out", type=Path, default=Path("analysis/figures/fire.gif"))
    args = ap.parse_args(argv)
    cfg = load_config(args.config, ["weather=dry", *args.overrides])
    land, frames = simulate_frames(cfg)
    write_gif(args.out, land, frames)
    burned = int((frames[-1] != 0).sum())
    print(f"wrote {args.out}: {len(frames)} frames, {burned} cells burned")


if __name__ == "__main__":
    main()
