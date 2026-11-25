"""EXP-1 Pure Pursuit and longitudinal speed limits for WORLD-1 routes."""

from math import atan, atan2, cos, expm1, hypot, inf, pi, sin, sqrt, tan

from .arbiter import ArbiterSnapshot, Lease, Phase
from .params import VehicleParams
from .vehicle import Command, Vehicle, VehicleState
from .world import EXIT_ROTATION, Pose, Route, World


_CRUISE_SPEED = 0.40
_TURN_SPEED = 0.30
_COMFORT_DECEL = 0.8
_FOLLOW_GAP = 0.25
_STOP_CLEARANCE = 0.03


def _progress(route: Route, x: float, y: float) -> float:
    """Project base_link onto the nearest piece of the route."""
    c, s = cos(route.start.theta), sin(route.start.theta)
    inbound = (x - route.start.x) * c + (y - route.start.y) * s
    if route.maneuver == "S":
        return max(0.0, min(route.length, inbound))

    entry = min(route.arm_length, max(0.0, inbound))
    end = route.pose_at(route.length)
    outbound = (x - end.x) * cos(end.theta) + (y - end.y) * sin(end.theta)
    exit_start = route.arm_length + route.plaza_length
    candidates = [entry, max(exit_start, min(route.length, route.length + outbound))]

    dx, dy = x - route.plaza_entry[0], y - route.plaza_entry[1]
    direction = EXIT_ROTATION[route.maneuver]
    angle = atan2(dx * c + dy * s, route.turn_radius - direction * (dy * c - dx * s))
    if 0.0 < angle < pi / 2:
        candidates.append(route.arm_length + route.turn_radius * angle)
    return min(candidates, key=lambda distance: _distance_sq(route.pose_at(distance), x, y))


def _distance_sq(pose: Pose, x: float, y: float) -> float:
    return (pose.x - x) ** 2 + (pose.y - y) ** 2


def _pose_with_extension(route: Route, distance: float) -> Pose:
    pose = route.pose_at(min(distance, route.length))
    extra = max(0.0, distance - route.length)
    return Pose(pose.x + extra * cos(pose.theta), pose.y + extra * sin(pose.theta), pose.theta)


def _line_target(origin: Pose, x: float, y: float, lookahead: float) -> tuple[float, float]:
    c, s = cos(origin.theta), sin(origin.theta)
    dx, dy = x - origin.x, y - origin.y
    along = dx * c + dy * s
    lateral = dy * c - dx * s
    advance = along + sqrt(max(0.0, lookahead**2 - lateral**2))
    return origin.x + advance * c, origin.y + advance * s


def _lookahead_target(
    route: Route, progress: float, state: VehicleState, lookahead: float
) -> tuple[float, float]:
    """Find the forward intersection of the lookahead circle and route."""
    x, y = state.x, state.y
    origin = route.pose_at(progress)
    radius_sq = lookahead**2
    end = route.pose_at(route.length)
    past_goal = (x - end.x) * cos(end.theta) + (y - end.y) * sin(end.theta)
    if progress == route.length and past_goal >= 0.0:
        # Use the exit tangent even if the base is beyond the route's endpoint.
        origin = _pose_with_extension(route, route.length + past_goal)
    if _distance_sq(origin, x, y) > radius_sq:
        # The circle need not intersect the route when recovering off track.
        target = _pose_with_extension(route, progress + lookahead)
        return target.x, target.y
    if route.maneuver == "S":
        return _line_target(origin, x, y, lookahead)

    entry_end = route.arm_length
    exit_start = entry_end + route.plaza_length
    if progress < entry_end and _distance_sq(route.pose_at(entry_end), x, y) >= radius_sq:
        return _line_target(origin, x, y, lookahead)
    if progress < exit_start:
        arc_end = route.pose_at(exit_start)
        if _distance_sq(arc_end, x, y) >= radius_sq:
            lo, hi = max(progress, entry_end), exit_start
            # This arc starts inside the circle and has a single forward exit.
            for _ in range(24):
                mid = (lo + hi) / 2
                if _distance_sq(route.pose_at(mid), x, y) < radius_sq:
                    lo = mid
                else:
                    hi = mid
            target = route.pose_at((lo + hi) / 2)
            return target.x, target.y
        origin = arc_end
    return _line_target(origin, x, y, lookahead)


def _has_lease(lease: Lease | None, arbiter: ArbiterSnapshot | None) -> bool:
    if lease is None or lease.zone != "Z1" or arbiter is None:
        return False
    zone = arbiter.zones.get("Z1")
    if zone is None or zone.lease != lease:
        return False
    return zone.phase == Phase.OCCUPIED or (
        zone.phase == Phase.RESERVED and (zone.deadline is None or arbiter.tick < zone.deadline)
    )


def _front_motion_factor(params: VehicleParams) -> float:
    # Under the maximum effective curvature, a front corner can move faster
    # than base_link. Its travel bounds the change of either front projection.
    max_delta = params.steer_gain * params.delta_max_cmd + 0.2 * params.sigma_max
    curvature = tan(max_delta) / params.wheelbase_L
    length, width = params.footprint
    front = params.x_chassis_from_base + length / 2
    return hypot(1 + curvature * width / 2, curvature * front)


def _brake_limit(space: float, coast: float, params: VehicleParams, factor: float) -> float:
    """Apply the braking profile and retain room to coast after this tick."""
    headroom = max(0.0, space / factor - coast)
    gain = 1 + 2 * params.sigma_max
    profile = sqrt(2 * _COMFORT_DECEL * headroom)
    # With VEH-1, distance this tick + remaining zero-input travel equals
    # old zero-input travel + dt * k_v * v_cmd.
    return min(profile, headroom / params.dt) / gain


def _bumper_gap(
    ego: VehicleState, leader: VehicleState, heading: float, params: VehicleParams
) -> float:
    """Project the leading front and trailing rear corners along the lane."""
    separation = (leader.x - ego.x) * cos(heading) + (leader.y - ego.y) * sin(heading)
    length, width = params.footprint
    ego_angle, leader_angle = ego.theta - heading, leader.theta - heading
    return (
        separation
        - (params.x_chassis_from_base + length / 2) * cos(ego_angle)
        - (length / 2 - params.x_chassis_from_base) * cos(leader_angle)
        - width / 2 * (abs(sin(ego_angle)) + abs(sin(leader_angle)))
    )


def expert_command(
    vehicle: Vehicle,
    route: Route,
    world: World,
    *,
    lease: Lease | None = None,
    arbiter: ArbiterSnapshot | None = None,
    leader: VehicleState | None = None,
) -> Command:
    """Return desired commands for base_link. Use Vehicle.step's result for BC.

    Pass the ego's lease and current arbiter snapshot together. The caller
    reports crossings and complete exits to the arbiter. The optional leader
    is the nearest vehicle ahead on the shared lane.
    """
    state, params = vehicle.state, vehicle.params
    progress = _progress(route, state.x, state.y)
    lookahead = min(0.80, max(0.35, 0.40 + 0.5 * state.v_act))
    tx, ty = _lookahead_target(route, progress, state, lookahead)
    alpha = atan2(ty - state.y, tx - state.x) - state.theta
    steering = atan(2.0 * params.wheelbase_L * sin(alpha) / lookahead)

    coast_per_speed = params.dt / expm1(params.dt / params.tau_v)
    coast = state.v_act * coast_per_speed
    factor = _front_motion_factor(params)
    turn_limit = inf
    if route.maneuver != "S" and progress < route.arm_length + route.plaza_length:
        # Finish the deceleration while Pure Pursuit is looking into the turn.
        remaining = max(0.0, route.arm_length - progress - lookahead - coast)
        turn_limit = sqrt(_TURN_SPEED**2 + 2 * _COMFORT_DECEL * remaining)

    follow_limit = inf
    if leader is not None:
        heading = route.pose_at(progress).theta
        gap = _bumper_gap(state, leader, heading, params)
        if gap < _FOLLOW_GAP + coast - leader.v_act * coast_per_speed:
            follow_limit = 0.0
        else:
            follow_limit = _brake_limit(gap - _FOLLOW_GAP, coast, params, factor)

    stop_limit = inf
    if not _has_lease(lease, arbiter):
        distance = world.front_to_stop_line(route.entry, Pose(state.x, state.y, state.theta))
        if distance >= 0.0:
            stop_limit = _brake_limit(distance - _STOP_CLEARANCE, coast, params, factor)

    return Command(min(_CRUISE_SPEED, turn_limit, follow_limit, stop_limit), steering)
