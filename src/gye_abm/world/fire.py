"""Probabilistic cellular-automaton fire spread.

Per tick, each burning cell tries to ignite each of its 8 neighbours with

    p = base(fuel) * f_wind(direction, speed) * f_slope * f_moisture * f_mitigation(cell)

where ``base * f_moisture * f_mitigation * treatment`` is precomputed per cell as
``receptivity`` (the world updates it when mitigation or defence changes), and
wind uses Alexandridis et al. (2008). Burning cells may also throw embers up to
``ember_k`` cells downwind. A tick runs the weather preset's fixed number of CA
iterations, or, with ``spread_rate_per_ms`` set, a number that rises with wind.

Every tick draws random fields of a fixed shape regardless of fire state, so the
fire stream's consumption never depends on agent decisions: two runs whose
decisions agree produce identical fires, and two runs whose decisions differ
still share the same random field (common random numbers).

Swap this module for a physics-based simulator by implementing :class:`FireModel`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from gye_abm.config import FUEL_NAMES, FireConfig, RunSettings, WeatherPreset

UNBURNED, BURNING, BURNED = 0, 1, 2
OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


@dataclass
class FireState:
    status: np.ndarray  # int8 UNBURNED / BURNING / BURNED
    burn_left: np.ndarray  # int16 CA substeps of burning left
    ignited_at: np.ndarray  # int32 CA substep of ignition, -1 if never
    receptivity: np.ndarray  # float32 base * moisture * mitigation * treatment
    wind_speed: float
    wind_dir_deg: float  # direction the wind blows toward, 0 = north (up)
    spot_mult: float
    rng: np.random.Generator
    substeps: int = 1
    tick: int = 0
    substep: int = 0
    carry: float = 0.0  # fractional CA iterations owed (wind-driven speed)

    @property
    def burning(self) -> np.ndarray:
        return self.status == BURNING

    @property
    def active(self) -> bool:
        return bool((self.status == BURNING).any())

    def burned_or_burning(self) -> np.ndarray:
        return self.status != UNBURNED


class FireModel(Protocol):
    def step(self, state: FireState) -> FireState: ...


def _shift(a: np.ndarray, dr: int, dc: int, fill: float | bool = 0) -> np.ndarray:
    """out[r, c] = a[r - dr, c - dc] (no wraparound)."""
    out = np.full_like(a, fill)
    R, C = a.shape
    rs_dst = slice(max(dr, 0), R + min(dr, 0))
    cs_dst = slice(max(dc, 0), C + min(dc, 0))
    rs_src = slice(max(-dr, 0), R + min(-dr, 0))
    cs_src = slice(max(-dc, 0), C + min(-dc, 0))
    out[rs_dst, cs_dst] = a[rs_src, cs_src]
    return out


def wind_vector(deg: float) -> tuple[float, float]:
    """(d_row, d_col) unit vector for a wind blowing toward ``deg`` (0 = north)."""
    t = np.radians(deg)
    return (-float(np.cos(t)), float(np.sin(t)))


class CAFireModel:
    def __init__(
        self,
        fuel: np.ndarray,
        elevation: np.ndarray,
        cell_size_m: float,
        cfg: FireConfig,
        road: np.ndarray | None = None,
    ) -> None:
        self.cfg = cfg
        self.shape = fuel.shape
        self.fuel = fuel
        self.base_p = np.array([cfg.fuels[n].base_p for n in FUEL_NAMES], np.float32)[fuel]
        if road is not None:
            self.base_p = np.where(road, self.base_p * cfg.road_factor, self.base_p).astype(
                np.float32
            )
        self.burn_ticks = np.array([cfg.fuels[n].burn_ticks for n in FUEL_NAMES], np.int16)[fuel]
        # f_slope for spread from source (t - off) into target t
        self.slope_f: list[np.ndarray] = []
        for dr, dc in OFFSETS:
            src_elev = _shift(elevation, dr, dc, fill=np.nan)
            dist = cell_size_m * np.hypot(dr, dc)
            theta = np.degrees(np.arctan((elevation - src_elev) / dist))
            f = np.exp(cfg.slope_a * np.nan_to_num(theta, nan=0.0))
            self.slope_f.append(f.astype(np.float32))

    # ---- state construction

    def moisture_factor(self, moisture_offset: np.ndarray, weather: WeatherPreset) -> np.ndarray:
        m = np.clip(weather.moisture + moisture_offset, 0.0, None)
        return np.clip(1.0 - m / self.cfg.moisture_extinction, 0.0, 1.0).astype(np.float32)

    def receptivity(
        self,
        moisture_f: np.ndarray,
        mitigation_mult: np.ndarray | None = None,
        treatment_mult: np.ndarray | None = None,
    ) -> np.ndarray:
        r = self.base_p * moisture_f
        if mitigation_mult is not None:
            r = r * mitigation_mult
        if treatment_mult is not None:
            r = r * treatment_mult
        return r.astype(np.float32)

    def new_state(
        self,
        ignitions: np.ndarray,
        receptivity: np.ndarray,
        weather: WeatherPreset,
        rng: np.random.Generator,
        wind_dir_deg: float | None = None,
    ) -> FireState:
        R, C = self.shape
        status = np.zeros((R, C), np.int8)
        burn_left = np.zeros((R, C), np.int16)
        ignited_at = np.full((R, C), -1, np.int32)
        wd = (
            wind_dir_deg
            if wind_dir_deg is not None
            else float(weather.wind_dir_deg + rng.normal(0.0, weather.wind_dir_sd_deg))
        )
        for r, c in np.asarray(ignitions, dtype=np.int64).reshape(-1, 2):
            if receptivity[r, c] > 0:
                status[r, c] = BURNING
                burn_left[r, c] = self.burn_ticks[r, c]
                ignited_at[r, c] = 0
        return FireState(
            status=status,
            burn_left=burn_left,
            ignited_at=ignited_at,
            receptivity=receptivity,
            wind_speed=weather.wind_speed_ms,
            wind_dir_deg=wd,
            spot_mult=weather.spot_mult,
            rng=rng,
            substeps=weather.spread_substeps,
        )

    # ---- dynamics

    def wind_factors(self, state: FireState) -> np.ndarray:
        wr, wc = wind_vector(state.wind_dir_deg)
        V = state.wind_speed
        out = np.empty(len(OFFSETS), np.float32)
        for k, (dr, dc) in enumerate(OFFSETS):
            cos_t = (dr * wr + dc * wc) / np.hypot(dr, dc)
            out[k] = np.exp(self.cfg.wind_c1 * V) * np.exp(V * self.cfg.wind_c2 * (cos_t - 1.0))
        return out

    def substeps_now(self, state: FireState) -> int:
        """CA iterations this tick: the preset's fixed number, or, with ``spread_rate_per_ms``
        set, 1 + rate x wind speed, with the fraction carried to the next tick."""
        rate = self.cfg.spread_rate_per_ms
        if rate is None:
            return state.substeps
        state.carry += min(1.0 + rate * state.wind_speed, self.cfg.spread_rate_max)
        n = int(state.carry)
        state.carry -= n
        return n

    def step(self, state: FireState) -> FireState:
        """Advance one event tick (``substeps_now`` CA iterations)."""
        for _ in range(self.substeps_now(state)):
            self._substep(state)
        state.tick += 1
        return state

    def _substep(self, state: FireState) -> None:
        R, C = self.shape
        rng = state.rng
        # fixed-shape draws every tick (see module docstring)
        u = rng.random((len(OFFSETS), R, C), dtype=np.float32)
        u_spot = rng.random((R, C), dtype=np.float32)
        u_land = rng.random((R, C), dtype=np.float32)
        spot_dist = rng.integers(2, max(self.cfg.ember_k, 2) + 1, size=(R, C))
        spot_ang = rng.normal(0.0, 20.0, size=(R, C))

        burning = state.status == BURNING
        unburned = state.status == UNBURNED
        recept = state.receptivity
        new = np.zeros((R, C), bool)
        if burning.any():
            wf = self.wind_factors(state)
            for k, (dr, dc) in enumerate(OFFSETS):
                src = _shift(burning, dr, dc, fill=False)
                p = recept * self.slope_f[k] * wf[k]
                new |= src & (u[k] < p)

            # ember spotting
            if state.wind_speed >= self.cfg.ember_min_wind_ms and self.cfg.ember_p > 0:
                p_spot = self.cfg.ember_p * state.spot_mult * (state.wind_speed / 10.0)
                br, bc = np.nonzero(burning & (u_spot < p_spot))
                if br.size:
                    ang = np.radians(state.wind_dir_deg + spot_ang[br, bc])
                    d = spot_dist[br, bc]
                    tr = np.rint(br - d * np.cos(ang)).astype(np.int64)
                    tc = np.rint(bc + d * np.sin(ang)).astype(np.int64)
                    ok = (tr >= 0) & (tr < R) & (tc >= 0) & (tc < C)
                    tr, tc = tr[ok], tc[ok]
                    hit = u_land[tr, tc] < recept[tr, tc]
                    new[tr[hit], tc[hit]] = True

        new &= unburned & (recept > 0)

        # burn down
        bl = state.burn_left
        bl[burning] -= 1
        done = burning & (bl <= 0)
        state.status[done] = BURNED
        # ignite (burn_ticks and ignited_at count CA substeps)
        state.substep += 1
        state.status[new] = BURNING
        bl[new] = self.burn_ticks[new]
        state.ignited_at[new] = state.substep


def mitigation_multiplier(
    shape: tuple[int, int],
    struct_rc: np.ndarray,
    ds_level: np.ndarray,
    hardened: np.ndarray,
    cfg: FireConfig,
    defended: np.ndarray | None = None,
) -> np.ndarray:
    """f_mitigation per cell: defensible space lowers spread into the structure
    cell and its buffer; hardening and active defence lower it in the cell."""
    m = np.ones(shape, np.float32)
    R, C = shape
    rad = cfg.ds_buffer_radius
    levels = ("none", "basic", "full")
    for lvl_i, name in enumerate(levels):
        f = cfg.ds_factor[name]
        if f >= 1.0:
            continue
        idx = np.nonzero(ds_level == lvl_i)[0]
        for i in idx:
            r, c = struct_rc[i]
            sl = (
                slice(max(r - rad, 0), min(r + rad + 1, R)),
                slice(max(c - rad, 0), min(c + rad + 1, C)),
            )
            np.minimum(m[sl], f, out=m[sl])
    h = np.nonzero(hardened)[0]
    if h.size:
        m[struct_rc[h, 0], struct_rc[h, 1]] *= cfg.harden_factor
    if defended is not None:
        d = np.nonzero(defended)[0]
        if d.size:
            m[struct_rc[d, 0], struct_rc[d, 1]] *= cfg.defend_factor
    return m


def run_config(cfg: FireConfig) -> FireConfig:
    """The fire settings used during a run event: ``cfg`` with ``cfg.run`` applied."""
    r = cfg.run
    fuels = {
        n: f.model_copy(
            update={
                "base_p": min(f.base_p * r.p_scale, 1.0),
                "burn_ticks": f.burn_ticks * r.burn_scale,
            }
        )
        for n, f in cfg.fuels.items()
    }
    update: dict[str, object] = {"fuels": fuels, "run": RunSettings()}
    for k in ("wind_c2", "moisture_extinction", "spread_rate_per_ms"):
        if getattr(r, k) is not None:
            update[k] = getattr(r, k)
    return cfg.model_copy(update=update)


def start_patch(
    state: FireState,
    at: tuple[float, float],
    radius: float,
    burn_ticks: np.ndarray,
    allowed: np.ndarray | None = None,
) -> int:
    """Turn a fresh fire into an established one: burnable cells within ``radius`` of ``at``
    (and ``allowed``, when given) are burned, those on the patch's rim burning. ``at`` may lie
    off the map; the patch is clipped. Returns the patch's cell count."""
    R, C = state.status.shape
    r0, c0 = at
    k = int(np.ceil(radius))
    rs, cs = (
        slice(min(max(int(np.floor(r0)) - k, 0), R), max(min(int(np.ceil(r0)) + k + 1, R), 0)),
        slice(min(max(int(np.floor(c0)) - k, 0), C), max(min(int(np.ceil(c0)) + k + 1, C), 0)),
    )
    rr, cc = np.mgrid[rs, cs]
    d = np.hypot(rr - r0, cc - c0)
    inside = (d <= radius) & (state.receptivity[rs, cs] > 0)
    if allowed is not None:
        inside &= allowed[rs, cs]
    rim = inside & (d > radius - 1.5)
    st, bl, ia = state.status[rs, cs], state.burn_left[rs, cs], state.ignited_at[rs, cs]
    st[inside & ~rim] = BURNED
    st[rim] = BURNING
    bl[rim] = burn_ticks[rs, cs][rim]
    ia[inside] = 0
    return int(inside.sum())
