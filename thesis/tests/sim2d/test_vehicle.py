from dataclasses import replace
from math import ceil, cos, exp, hypot, inf, nextafter, sin, tan, tau

import numpy as np
import pytest

from sim2d.params import load_vehicle_params
from sim2d.vehicle import Command, Vehicle, VehicleState


@pytest.fixture(scope="module")
def params():
    return load_vehicle_params()


def test_turn_radius_over_full_lap(params):
    vehicle = Vehicle(params)
    speed, steering = 0.3, params.delta_max_cmd
    radius = params.wheelbase_L / tan(steering)
    exit_heading = tau
    # Allow for the lag from a standing start and the final tick overshoot.
    max_ticks = ceil((tau * radius / speed + 5 * params.tau_v) / params.dt)
    for _ in range(max_ticks):
        vehicle.step(speed, steering)
        state = vehicle.state
        assert hypot(state.x, state.y - radius) == pytest.approx(radius, abs=1e-12)
        assert state.x == pytest.approx(radius * sin(state.theta), abs=1e-12)
        assert state.y == pytest.approx(radius * (1 - cos(state.theta)), abs=1e-12)
        if state.theta >= exit_heading:
            break
    assert exit_heading <= state.theta < exit_heading + speed * params.dt / radius
    measured_radius = hypot(state.x, state.y - radius)
    assert measured_radius == pytest.approx(0.3618, abs=1e-3)


def test_speed_step_response(params):
    vehicle = Vehicle(params)
    target = 0.3
    ticks_at_tau = round(params.tau_v / params.dt)
    for tick in range(1, ticks_at_tau + 2):
        vehicle.step(target, 0.0)
        fraction = vehicle.state.v_act / target
        elapsed = tick * params.dt
        assert fraction == pytest.approx(1 - exp(-elapsed / params.tau_v), abs=1e-12)
        if fraction >= 0.632:
            assert elapsed == pytest.approx(params.tau_v, abs=params.dt)
            break
    else:
        pytest.fail("Speed never reached 63.2% within one tick of tau_v")


@pytest.mark.parametrize("v_cmd", [-0.5, 0.0, nextafter(0.02, -inf)])
def test_speed_below_deadband_is_zero(params, v_cmd):
    vehicle = Vehicle(params)
    u_app = vehicle.step(v_cmd, 0.2)
    assert u_app.v == 0.0
    assert u_app.delta == 0.2
    assert vehicle.state.u_prev == u_app
    assert vehicle.state.v_act == 0.0


def test_command_clamp_and_deadband_boundary(params):
    vehicle = Vehicle(params)
    assert vehicle.step(params.v_eps, -1.0) == Command(params.v_eps, -params.delta_max_cmd)
    assert vehicle.step(1.0, 1.0) == Command(params.v_max_fwd, params.delta_max_cmd)
    assert vehicle.state.u_prev == Command(params.v_max_fwd, params.delta_max_cmd)


def test_chassis_pose_uses_rotated_axle_offset(params):
    state = VehicleState(x=1.2, y=-0.7, theta=0.6)
    vehicle = Vehicle(params, state)
    offset = params.wheelbase_L / 2
    assert params.footprint == (0.259, 0.223)
    assert vehicle.chassis_pose() == pytest.approx(
        (state.x + offset * cos(state.theta), state.y + offset * sin(state.theta), state.theta)
    )


@pytest.mark.parametrize("delta_cmd", [0.0, 1e-12])
def test_straight_integration_is_exact_below_yaw_rate_threshold(params, delta_cmd):
    state = VehicleState(x=0.3, y=-0.2, theta=0.6, v_act=0.3)
    vehicle = Vehicle(params, state)
    vehicle.step(0.3, delta_cmd)
    distance = state.v_act * params.dt
    assert abs(vehicle.omega) < 1e-9
    assert vehicle.state == VehicleState(
        x=state.x + distance * cos(state.theta),
        y=state.y + distance * sin(state.theta),
        theta=state.theta,
        v_act=state.v_act,
        u_prev=Command(0.3, delta_cmd),
    )


def test_clipped_actuator_drift_persists_across_commands(params):
    params = replace(params, steer_gain=0.8)
    sigma = params.sigma_max
    # The first two normal draws from seed 3 lie beyond +2 and -2.
    vehicle = Vehicle(params, sigma=sigma, rng=np.random.default_rng(3))
    expected_speed = 0.0
    alpha = 1 - exp(-params.dt / params.tau_v)
    for speed, steer in ((0.3, 0.2), (0.5, -0.2), (0.0, 0.0)):
        expected_speed += ((1 + 2 * sigma) * speed - expected_speed) * alpha
        expected_delta = params.steer_gain * steer - 0.2 * sigma
        assert vehicle.step(speed, steer) == Command(speed, steer)
        assert vehicle.state.v_act == pytest.approx(expected_speed)
        expected_omega = expected_speed * tan(expected_delta) / params.wheelbase_L
        assert vehicle.omega == pytest.approx(expected_omega)


def test_ego_measurement_uses_injected_rng_and_configured_noise(params):
    seed = 34
    vehicle = Vehicle(params, rng=np.random.default_rng(seed))
    expected_rng = np.random.default_rng(seed)
    for _ in range(3):
        vehicle.step(0.3, -0.2)
        measurement = vehicle.measure_ego()
        assert measurement.vx_hat == expected_rng.normal(vehicle.state.v_act, params.sigma_vx)
        assert measurement.vy_hat == expected_rng.normal(0.0, params.sigma_vy)
        assert measurement.omega_z_hat == expected_rng.normal(vehicle.omega, params.sigma_omega_z)
