from dataclasses import replace
from itertools import product
from math import atan, atan2, cos, exp, sin

import numpy as np
import pytest

from sim2d.arbiter import NominalArbiter, Phase
from sim2d.collision import footprint_from_base, obb_intersects_segment
from sim2d.expert import expert_command
from sim2d.vehicle import Vehicle, VehicleState
from sim2d.world import ARMS, OUTWARD, Pose, World


@pytest.fixture(scope="module")
def worlds():
    return {quadrant: World(quadrant) for quadrant in ("NE", "SE", "SW", "NW")}


def _pose(vehicle):
    return Pose(vehicle.state.x, vehicle.state.y, vehicle.state.theta)


def _upstream(world, arm, distance, speed=0.0):
    x, y, theta = world.stop_pose(arm)
    dx, dy = OUTWARD[arm]
    return VehicleState(x + distance * dx, y + distance * dy, theta, speed)


def _coast(vehicle_params, speed):
    decay = exp(-vehicle_params.dt / vehicle_params.tau_v)
    return speed * vehicle_params.dt * decay / (1 - decay)


@pytest.mark.parametrize("arm,maneuver", tuple(product(ARMS, "SLR")))
def test_solo_reaches_goal_with_low_lateral_error(worlds, arm, maneuver):
    for world in worlds.values():
        route = world.routes[arm, maneuver]
        params = world.vehicle
        car = Vehicle(params, VehicleState(*route.start))
        arbiter = NominalArbiter()
        arbiter.request("ego", "Z1")
        lease = arbiter.try_grant("ego")
        assert lease is not None
        crossed = False
        released = False
        trajectory = []
        entry_speed = None
        in_x, in_y = OUTWARD[arm]
        out_x, out_y = OUTWARD[route.exit]
        for tick in range(round(39 / params.dt)):
            arbiter.advance_to(tick)
            pose = _pose(car)
            distance = world.front_to_stop_line(arm, pose)
            if not crossed and distance <= car.state.v_act * params.dt + 1e-3:
                assert arbiter.try_cross(lease)
                crossed = True
            command = expert_command(car, route, world, lease=lease, arbiter=arbiter.snapshot())
            car.step(*command)
            current = _pose(car)
            if entry_speed is None and (
                (current.x - route.plaza_entry[0]) * in_x
                + (current.y - route.plaza_entry[1]) * in_y <= 0
            ):
                entry_speed = car.state.v_act
            footprint = footprint_from_base(current, params)
            assert not any(obb_intersects_segment(footprint, wall) for wall in world.static_segments)
            if crossed and not released:
                assert arbiter.snapshot().zones["Z1"].phase == Phase.OCCUPIED
                if world.exited_z1(pose, current):
                    ack = arbiter.observe_exit(lease)
                    assert ack is not None and arbiter.deliver(ack)
                    released = True
            trajectory.append(current[:2])
            if (current.x - route.target[0]) * out_x + (current.y - route.target[1]) * out_y >= 0:
                break
        else:
            pytest.fail(f"{world.quadrant}/{arm}/{maneuver} did not reach the exit")
        assert crossed and released
        if maneuver != "S":
            assert entry_speed is not None and entry_speed <= 0.305

        # Measure geometric distance to the route using independent 2 mm sampling.
        reference = np.array([
            route.pose_at(s)[:2] for s in np.linspace(0, route.length, int(route.length / .002) + 2)
        ])
        errors = [
            np.sqrt(np.min(np.sum((reference - point) ** 2, axis=1)))
            for point in trajectory
        ]
        assert np.percentile(errors, 95) <= 0.05


def _check_approach(world, route, car, sample):
    for _ in range(round(20 / car.params.dt)):
        applied = car.step(*expert_command(car, route, world))
        clearance = world.front_to_stop_line(route.entry, _pose(car))
        assert clearance >= 0.0, (sample, clearance)
        if applied.v == 0.0 and car.state.v_act < 1e-6:
            assert clearance <= 0.10, (sample, clearance)
            return
    pytest.fail(f"Vehicle did not settle in trial {sample}")


def test_500_admissible_approaches_stop_before_line(worlds):
    rng = np.random.default_rng(71007)
    for trial in range(500):
        world = worlds[rng.choice(tuple(worlds))]
        arm, maneuver = rng.choice(ARMS), rng.choice(tuple("SLR"))
        params = world.vehicle
        speed = rng.uniform(0.0, params.v_max_fwd)
        lower = max(0.25, _coast(params, speed) + 0.05)
        distance = rng.uniform(lower, 2.50)
        sigma = rng.uniform(0.0, params.sigma_max)
        car = Vehicle(params, _upstream(world, arm, distance, speed), sigma=sigma, rng=rng)
        route = world.routes[arm, maneuver]
        _check_approach(world, route, car, (trial, arm, maneuver, speed, distance, sigma))


@pytest.mark.parametrize("seed,gain", [(1315, 1.30), (125, 0.70)])
def test_admissible_boundary_at_clipped_drift(worlds, seed, gain):
    world = worlds["NE"]
    route = world.routes["N", "R"]
    params = world.vehicle
    car = Vehicle(
        params,
        _upstream(world, route.entry, 0.25, params.v_max_fwd),
        sigma=params.sigma_max,
        rng=np.random.default_rng(seed),
    )
    assert car.k_v == pytest.approx(gain)
    assert abs(car.b_delta) == pytest.approx(0.03)
    _check_approach(world, route, car, (seed, gain))


def _projected_gap(ego, leader, arm, params):
    # Use the actual front and rear edge endpoints of the two footprints.
    dx, dy = OUTWARD[arm]

    def edge(car, end):
        x, y, yaw = car.chassis_pose()
        half_length, half_width = (size / 2 for size in params.footprint)
        c, s = cos(yaw), sin(yaw)
        return [
            -(x + end * half_length * c - side * half_width * s) * dx
            -(y + end * half_length * s + side * half_width * c) * dy
            for side in (-1, 1)
        ]

    return min(edge(leader, -1)) - max(edge(ego, 1))


@pytest.mark.parametrize(
    "lead_at,leader_initial,ego_initial,leader_cmd,queue,sigma",
    [
        pytest.param(0.0, 0.0, 0.50, 0.0, False, 0.15, id="parked-at-line"),
        pytest.param(0.80, 0.0, 0.40, 0.0, False, 0.0, id="parked-on-arm"),
        pytest.param(0.90, 0.13, 0.50, 0.13, False, 0.15, id="slow"),
        pytest.param(0.85, 0.48, 0.50, 0.0, False, 0.15, id="leader-brakes"),
        pytest.param(1.30, 0.0, 0.0, 0.25, True, 0.15, id="queue-start"),
    ],
)
def test_preserves_bumper_gap(worlds, lead_at, leader_initial, ego_initial, leader_cmd, queue, sigma):
    world = worlds["NE"]
    arm = "W"
    route = world.routes[arm, "S"]
    params = world.vehicle
    gap = 0.251 if queue else 0.30 + max(0.0, _coast(params, ego_initial - leader_initial))
    lead = Vehicle(params, _upstream(world, arm, lead_at, leader_initial))
    ego = Vehicle(
        params,
        _upstream(world, arm, lead_at + params.footprint[0] + gap, ego_initial),
        sigma=sigma,
        rng=np.random.default_rng(204),
    )
    arbiter = NominalArbiter()
    arbiter.request("ego", "Z1")
    lease = arbiter.try_grant("ego")
    initial_x = ego.state.x
    for _ in range(round(4 / params.dt)):
        command = expert_command(
            ego, route, world, lease=lease, arbiter=arbiter.snapshot(), leader=lead.state,
        )
        ego.step(*command)
        lead.step(leader_cmd, 0.0)
        assert _projected_gap(ego, lead, arm, params) >= 0.25
    if leader_cmd:
        assert ego.state.x - initial_x > 0.25


def test_follows_leader_on_exit_arm(worlds):
    world = worlds["NE"]
    route = world.routes["E", "R"]  # Northbound exit.
    params = world.vehicle
    exit_s = route.arm_length + route.plaza_length + 0.15
    ego = Vehicle(params, VehicleState(*route.pose_at(exit_s), v_act=0.40))
    lead = Vehicle(params, VehicleState(*route.pose_at(exit_s + params.footprint[0] + 0.42)))
    for _ in range(round(4 / params.dt)):
        ego.step(*expert_command(ego, route, world, leader=lead.state))
        assert _projected_gap(ego, lead, "S", params) >= 0.25
    assert ego.state.v_act < params.v_eps


def test_infeasible_states_command_full_braking(worlds):
    world = worlds["NE"]
    arm = "N"
    route = world.routes[arm, "S"]
    params = world.vehicle
    car = Vehicle(params, _upstream(world, arm, 0.01, 0.40))
    assert world.front_to_stop_line(arm, _pose(car)) == pytest.approx(0.01)
    assert expert_command(car, route, world).v == 0.0

    car = Vehicle(params, _upstream(world, arm, 1.0, 0.40))
    lead = Vehicle(params, _upstream(world, arm, 1.0 - params.footprint[0] - 0.27))
    assert expert_command(car, route, world, leader=lead.state).v == 0.0


def test_only_current_lease_allows_progress_at_line(worlds):
    world = worlds["NE"]
    route = world.routes["S", "S"]
    car = Vehicle(world.vehicle, _upstream(world, "S", 0.0))
    arbiter = NominalArbiter()
    arbiter.request("ego", "Z1")
    stale = arbiter.try_grant("ego", ttl=1)
    assert expert_command(car, route, world, lease=stale, arbiter=arbiter.snapshot()).v > 0
    arbiter.advance_to(1)
    arbiter.request("other", "Z1")
    assert arbiter.try_grant("other") is not None
    assert expert_command(car, route, world, lease=stale, arbiter=arbiter.snapshot()).v == 0


def test_lookahead_uses_base_link_and_extends_goal_tangent(worlds):
    world = worlds["NE"]
    route = world.routes["W", "S"]
    x, y = route.target
    params = world.vehicle
    car = Vehicle(params, VehicleState(x - 0.10, y + 0.10, 0.2, 0.40))
    command = expert_command(car, route, world)
    lookahead = 0.60
    # Circle intersection with the eastbound centreline lies past the goal.
    alpha = atan2(-0.10, (lookahead**2 - 0.10**2) ** 0.5) - 0.2
    assert command.delta == pytest.approx(atan(2 * params.wheelbase_L * sin(alpha) / lookahead))


def test_bc_label_is_applied_command_after_deadband_and_clamp(worlds):
    world = worlds["NE"]
    route = world.routes["W", "S"]
    params = world.vehicle
    # A low speed reference at the line and a large heading error.
    heading = 2 * atan(params.footprint[1] / (2 * world.front_offset))
    car = Vehicle(params, replace(_upstream(world, "W", 0.0303), theta=heading))
    command = expert_command(car, route, world)
    applied = car.step(*command)
    assert 0.0 < command.v < params.v_eps
    assert command.delta < -params.delta_max_cmd
    assert applied == (0.0, -params.delta_max_cmd)
