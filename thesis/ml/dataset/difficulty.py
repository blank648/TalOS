"""DATA-1 difficulty from the simultaneous, unconstrained WORLD-1 routes."""

from dataclasses import dataclass
from itertools import combinations
from math import cos, hypot, inf, sin

import numpy as np
from numpy.typing import NDArray

from sim2d.collision import OBB, footprint_from_base, obb_distance
from sim2d.scenario import AgentScenario, Scenario
from sim2d.world import Pose, World


DT = 0.02
D_REF = 0.259
N_MAX = 10
SIGMA_MAX = 0.15
_CRUISE_SPEED = 0.40
_TURN_SPEED = 0.30


@dataclass(frozen=True, slots=True)
class Difficulty:
    d_min_nom: float | None
    S_prox: float
    S_N: float
    S_sigma: float
    C: float


def _nominal_footprints(agent: AgentScenario, world: World) -> list[OBB]:
    """Follow the centreline at EXP-1 cruise/arc speeds after the start delay."""
    route = world.routes[agent.entry, agent.maneuver]
    start = agent.start_pose(world)
    heading = route.start.theta
    c, s = cos(heading), sin(heading)
    initial = (start.x - route.start.x) * c + (start.y - route.start.y) * s
    end = route.length
    elapsed = max(0.0, (route.arm_length - initial) / _CRUISE_SPEED)
    arc_speed = _CRUISE_SPEED if route.maneuver == "S" else _TURN_SPEED
    arc_elapsed = route.plaza_length / arc_speed
    duration = elapsed + arc_elapsed + route.arm_length / _CRUISE_SPEED
    ticks = np.arange(int((agent.start_delay + duration) / DT) + 1)
    moving_time = np.maximum(0.0, ticks * DT - agent.start_delay)
    progress = (
        initial
        + _CRUISE_SPEED * np.minimum(moving_time, elapsed)
        + arc_speed * np.clip(moving_time - elapsed, 0.0, arc_elapsed)
        + _CRUISE_SPEED * np.maximum(moving_time - elapsed - arc_elapsed, 0.0)
    )
    return [
        footprint_from_base(
            route.pose_at(min(float(distance), end)) if distance >= 0 else
            Pose(route.start.x + distance * c, route.start.y + distance * s, heading),
            world.vehicle,
        )
        for distance in progress
    ]


def _pair_clearance(first: list[OBB], second: list[OBB], best: float) -> float:
    count = min(len(first), len(second))
    a: NDArray[np.float64] = np.asarray(first[:count])
    b: NDArray[np.float64] = np.asarray(second[:count])
    # Each footprint is inside its circumscribed circle. Use the lower bound
    # to skip exact OBB calls that cannot improve the global minimum.
    diameter = hypot(first[0].length, first[0].width)
    lower = np.hypot(a[:, 0] - b[:, 0], a[:, 1] - b[:, 1]) - diameter
    for tick in np.argsort(lower):
        if lower[tick] > best:
            break
        best = min(best, obb_distance(first[tick], second[tick]))
        if best == 0:
            break
    return best


def score_difficulty(scenario: Scenario, world: World | None = None) -> Difficulty:
    """Return the three score components and exact minimum nominal clearance.

    Solo episodes have no pairwise distance and use JSON null for d_min_nom.
    Each nominal agent leaves the scene at the end of its route.
    """
    n_agents = len(scenario.agents)
    if not 1 <= n_agents <= N_MAX or not 0 <= scenario.sigma_drift <= SIGMA_MAX:
        raise ValueError("difficulty requires 1–10 agents and sigma_drift in [0, 0.15]")

    distance = None
    if n_agents > 1:
        world = world if world is not None else World(scenario.quadrant)
        trajectories = [_nominal_footprints(agent, world) for agent in scenario.agents]
        distance = inf
        for first, second in combinations(trajectories, 2):
            distance = _pair_clearance(first, second, distance)
            if distance == 0:
                break

    proximity = 0.0 if distance is None else max(0.0, 1.0 - distance / D_REF)
    fleet = (n_agents - 1.0) / (N_MAX - 1.0)
    drift = scenario.sigma_drift / SIGMA_MAX
    return Difficulty(distance, proximity, fleet, drift, (proximity + fleet + drift) / 3.0)
