"""CCR-07 route tracking, geometric priority, and stop/follow speed limits."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cache
from math import atan, atan2, cos, expm1, inf, sin, sqrt

from .arbiter import AgentId, ArbiterSnapshot, Lease
from .expert import (
    _COMFORT_DECEL, _CRUISE_SPEED, _FOLLOW_GAP, _STOP_CLEARANCE, _TURN_SPEED,
    _brake_limit, _bumper_gap, _distance_sq, _front_motion_factor, _has_lease, _lookahead_target,
)
from .params import VehicleParams
from .topo_geometry import Arm, TOLERANCE, TopologyRoute, TopologyWorld
from .vehicle import Command, Vehicle, VehicleState
from .world import Pose, _dot, _left

VETO_TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class LaneAgent:
    agent: AgentId
    arm: Arm
    pose: Pose


class GeometricPriority:
    def __init__(self, world: TopologyWorld) -> None:
        self.world = world

    def heads_in_approach(self, agents: Iterable[LaneAgent]) -> tuple[LaneAgent, ...]:
        """Use base-link progress and drop any arm with a tied physical head."""
        world = self.world
        heads: dict[Arm, tuple[float, LaneAgent | None]] = {}
        for agent in agents:
            normal = world.normals[agent.arm]
            point = agent.pose[:2]
            along, lateral = _dot(point, normal), _dot(point, _left(normal))
            if not (world.b <= along <= world.b + world.A and 0 < lateral <= world.w):
                continue
            current = heads.get(agent.arm)
            if current is None or along < current[0]:
                heads[agent.arm] = (along, agent)
            elif along == current[0]:
                heads[agent.arm] = (along, None)
        eligible = [head for _, head in heads.values() if head is not None
                    and 0 <= world.front_to_stop_line(head.arm, head.pose) <= world.d_app + TOLERANCE]
        return tuple(sorted(eligible, key=lambda head: world.rank(head.arm)))

    def select(self, agents: Iterable[LaneAgent], pending: Mapping[AgentId, str], zone: str = "Z1") -> AgentId | None:
        return next((head.agent for head in self.heads_in_approach(agents) if pending.get(head.agent) == zone), None)


def project_route(route: TopologyRoute, x: float, y: float) -> float:
    """Return the closest route progress across the entry, signed arc, and exit."""
    theta = route.start.theta
    c, s = cos(theta), sin(theta)
    inbound = (x - route.start.x) * c + (y - route.start.y) * s
    if route.center is None:
        return max(0.0, min(route.length, inbound))
    start_arc = route.arm_length
    end_arc = start_arc + route.plaza_length
    end = route.pose_at(route.length)
    outbound = (x - end.x) * cos(end.theta) + (y - end.y) * sin(end.theta)
    candidates = [max(0.0, min(start_arc, inbound)), max(end_arc, min(route.length, route.length + outbound))]
    dx, dy = x - route.center[0], y - route.center[1]
    direction = 1 if route.sweep > 0 else -1
    angle = atan2(dx * c + dy * s, direction * (dx * s - dy * c))
    if 0 < angle < abs(route.sweep):
        candidates.append(start_arc + route.turn_radius * angle)
    return min(candidates, key=lambda distance: _distance_sq(route.pose_at(distance), x, y))


@cache
def _coast_parameters(params: VehicleParams) -> tuple[float, float]:
    return params.dt / expm1(params.dt / params.tau_v), _front_motion_factor(params)


def _speed_limits(state, route, world, heading, lease, arbiter, leader) -> tuple[float, float]:
    params = world.vehicle
    coast_per_speed, factor = _coast_parameters(params)
    coast = state.v_act * coast_per_speed
    stop = follow = inf
    if not _has_lease(lease, arbiter):
        distance = world.front_to_stop_line(route.entry, Pose(state.x, state.y, state.theta))
        if distance >= 0.0:
            stop = _brake_limit(distance - _STOP_CLEARANCE, coast, params, factor)
    if leader is not None:
        gap = _bumper_gap(state, leader, heading, params)
        if gap < _FOLLOW_GAP + coast - leader.v_act * coast_per_speed:
            follow = 0.0
        else:
            follow = _brake_limit(gap - _FOLLOW_GAP, coast, params, factor)
    return stop, follow


def shield_command(
    policy: Command, state: VehicleState, route: TopologyRoute, world: TopologyWorld,
    *, lease: Lease | None = None, arbiter: ArbiterSnapshot | None = None, leader: VehicleState | None = None,
) -> tuple[Command, bool]:
    """Apply the Z1 and Follow speed envelopes and report whether speed was vetoed."""
    heading = route.pose_at(project_route(route, state.x, state.y)).theta
    stop, follow = _speed_limits(state, route, world, heading, lease, arbiter, leader)
    speed = min(policy.v, stop, follow)
    return Command(speed, policy.delta), speed < policy.v - VETO_TOLERANCE


def expert_command(
    vehicle: Vehicle, route: TopologyRoute, world: TopologyWorld,
    *, lease: Lease | None = None, arbiter: ArbiterSnapshot | None = None, leader: VehicleState | None = None,
) -> Command:
    """Track the route with EXP-1 Pure Pursuit and the generalized speed limits."""
    state, params = vehicle.state, world.vehicle
    progress = project_route(route, state.x, state.y)
    lookahead = min(0.80, max(0.35, 0.40 + 0.5 * state.v_act))
    tx, ty = _lookahead_target(route, progress, state, lookahead)
    alpha = atan2(ty - state.y, tx - state.x) - state.theta
    steering = atan(2 * params.wheelbase_L * sin(alpha) / lookahead)
    turn_limit = inf
    if route.center is not None and progress < route.arm_length + route.plaza_length:
        coast_per_speed, _ = _coast_parameters(params)
        remaining = max(0.0, route.arm_length - progress - lookahead - state.v_act * coast_per_speed)
        turn_limit = sqrt(_TURN_SPEED**2 + 2 * _COMFORT_DECEL * remaining)
    heading = route.pose_at(progress).theta if leader is not None else route.start.theta
    stop, follow = _speed_limits(state, route, world, heading, lease, arbiter, leader)
    return Command(min(_CRUISE_SPEED, turn_limit, stop, follow), steering)
