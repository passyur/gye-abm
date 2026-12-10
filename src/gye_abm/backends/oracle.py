"""Oracle backend: knows the true fire path of the event (RQ2's reference).

The one backend that sees the future. At the start of each event the model hands
it a :class:`TrueFire`: an exact copy of the fire, random field included, which it
plays forward. Per household it then does the cheapest thing that works:

* the fire never reaches the household: stay (an evacuation costs money);
* it does: leave by a route that gets out, as late as needed but no later;
* nothing works: stay, since leaving would cost the trip and not avoid the harm.

It minimises harm plus evacuation cost, the part of an event's cost the household's
own timing decides. It does not defend (a defended home only lowers spread odds),
and it ignores queues when it plans. It acts under the same rules as everyone else:
same masks, same packing delays, and no action before the household is aware.

Yearly decisions are not about one event's fire, so they go to ``base``.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
from scipy import ndimage

from gye_abm.agents.actions import Action, ActionMask, DecisionKind
from gye_abm.agents.observation import Observation
from gye_abm.backends.base import BaseBackend, Decision
from gye_abm.config import EventConfig
from gye_abm.world.fire import BURNING, CAFireModel, FireState
from gye_abm.world.roads import RoadNetwork
from gye_abm.world.traffic import Traffic, choose_route


class TrueFire:
    """The event's fire, played forward from a copy of its starting state.

    Exact as long as nobody defends: the fire's random draws have a fixed shape per
    tick, so they do not depend on what households do."""

    def __init__(
        self, fire: CAFireModel, state: FireState, roads: RoadNetwork, ec: EventConfig
    ) -> None:
        self.roads = roads
        self.ec = ec
        self.cols = fire.shape[1]
        s = copy.deepcopy(state)
        self.burning: list[np.ndarray] = [np.zeros(0, bool)]  # index = tick; tick 0 unused
        self._dist: dict[int, np.ndarray] = {}
        arrival = np.full(fire.shape, np.inf)
        for tick in range(1, ec.max_ticks + 1):
            fire.step(s)
            b = s.status == BURNING
            self.burning.append(b)
            if not b.any():
                break
            d = ndimage.distance_transform_edt(~b)
            new = (d <= ec.harm_radius) & ~np.isfinite(arrival)
            arrival[new] = tick
        self.arrival = arrival  # first tick the fire counts as arrived at each cell
        self._traffic = Traffic(roads, ec.vehicle_speed_cells)
        self._escapes: dict[tuple[int, str, bool, int], bool] = {}

    def at(self, tick: int) -> np.ndarray:
        return self.burning[min(tick, len(self.burning) - 1)]

    def dist(self, tick: int) -> np.ndarray:
        t = min(tick, len(self.burning) - 1)
        if t not in self._dist:
            b = self.burning[t]
            self._dist[t] = (
                ndimage.distance_transform_edt(~b) if b.any() else np.full(b.shape, np.inf)
            )
        return self._dist[t]

    def escapes(self, start: int, agent_type: str, official: bool, depart: int) -> bool:
        """Does a vehicle leaving ``start`` at tick ``depart`` get out (free-flowing road)?"""
        key = (start, "tourist" if agent_type == "tourist" else "resident", official, depart)
        if key not in self._escapes:
            self._escapes[key] = self._drive(start, agent_type, official, depart)
        return self._escapes[key]

    def _drive(self, start: int, agent_type: str, official: bool, depart: int) -> bool:
        tr = self._traffic
        tr.vehicles = []
        tr._reroute_tick = None
        flat = self.at(depart).ravel()
        path = choose_route(
            self.roads, tr, start, agent_type, official, flat, self.dist(depart), depart
        )
        v = tr.add(0, path, depart)
        for tick in range(depart, self.ec.max_ticks + 1):
            if v.done:
                break
            tr._reroute_tick = None
            tr.step(tick, self.at(tick).ravel())
        return v.exited_tick is not None


class OracleBackend(BaseBackend):
    name = "oracle"
    clairvoyant = True

    def __init__(self, ec: EventConfig, base: BaseBackend | None = None) -> None:
        self.ec = ec
        self.base = base
        self.fire: TrueFire | None = None

    def begin_event(self, fire: TrueFire) -> None:
        self.fire = fire

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "framing": "clairvoyant reference: knows the true fire path, not a model of behavior",
            "yearly_decisions": self.base.info() if self.base else None,
        }

    def close(self) -> None:
        if self.base is not None:
            self.base.close()

    def decide(self, obs: Observation, mask: ActionMask, rng: np.random.Generator) -> Decision:
        if obs.kind is not DecisionKind.EVENT:
            if self.base is None:
                raise RuntimeError("this oracle only makes event decisions (no base backend)")
            return self.base.decide(obs, mask, rng)
        if len(mask) == 1:
            return Decision(mask.allowed[0])
        return Decision(self._event(obs, mask))

    def _event(self, o: Observation, mask: ActionMask) -> Action:
        fire = self.fire
        if fire is None or o.tick is None:
            raise RuntimeError("the oracle was not given the event's fire")
        arrival = fire.arrival[o.location]
        if not np.isfinite(arrival):
            return Action.WAIT_AND_SEE
        start = int(fire.roads.nearest_node[o.location[0] * fire.cols + o.location[1]])
        p, ec = o.profile, self.ec
        fixed = ec.mobility_delay_ticks * p.mobility_limit + ec.no_vehicle_delay_ticks * (
            not p.has_vehicle
        )
        pack = 0 if o.prepared else ec.prep_delay_ticks

        def out(decide_at: int, delay: int, official: bool) -> bool:
            depart = decide_at + delay
            return depart < arrival and fire.escapes(start, p.agent_type, official, depart)

        can_official = Action.EVACUATE_OFFICIAL in mask
        for act, official in ((Action.EVACUATE_OFFICIAL, True), (Action.EVACUATE_OWN, False)):
            if act in mask and out(o.tick, fixed + pack, official):
                return act
        # Not now. Is there a later tick that works, perhaps packed by then?
        can_pack = Action.PREPARE in mask
        for t in range(o.tick + 1, int(arrival)):
            for official in (True, False) if can_official else (False,):
                if can_pack and out(t, fixed, official):
                    return Action.PREPARE
                if out(t, fixed + pack, official):
                    return Action.WAIT_AND_SEE
        return Action.WAIT_AND_SEE
