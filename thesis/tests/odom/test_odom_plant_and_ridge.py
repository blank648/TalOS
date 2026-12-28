"""CCR09-02 verification for gates G1 through G6."""

from dataclasses import replace
from math import cos, exp, sin, tan

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from experiments.e4_odom_sim.official import _npz_bytes, _verify_control, _verify_g5
from ml.odom.dataset import (
    K_VALUES, MANEUVERS, SPLITS, Rejection, build_intervals, commands_for,
    control_trajectory, coverage, generate, observe, streams,
)
from ml.odom.operator import (
    FEATURES, IntervalOperator, Stream, align, base_pose, laser_pose, nominal_velocity, predict, wrap,
)
from ml.odom.plant import (
    GRAVITY, IMU_NS, L, SCAN_NS, TICK_NS, Parameters, derivative, imu_truth, rk4_step, simulate,
)
from ml.odom.ridge import (
    LAMBDA_GRID, PENALTY, FittingTrajectory, design_block, fit_baselines, fit_candidates,
    normalization, residual_velocity, select_lambda,
)
from sim2d.params import load_vehicle_params
from sim2d.vehicle import Vehicle


PARAMETERS = Parameters(0.99, 0.32, 0.09, 0.014, 0.4, -0.003, 0.07, 0.82, 12.0, 0.05, 0.09)


@pytest.mark.parametrize("offset", [(0.09, 0.0, 0.0), (0.12, 0.0, np.pi), (0.12, -0.025, 0.37)])
def test_g1_extrinsic_removes_lever_arm(offset):
    yaw = np.array([-3.12, -0.3, 0.0, 0.8, 3.13, 3.30])
    base = np.column_stack((np.full(len(yaw), 1.2), np.full(len(yaw), -0.45), yaw))
    x, y, angle = offset
    measured = np.column_stack((base[:, 0] + np.cos(yaw) * x - np.sin(yaw) * y,
                                base[:, 1] + np.sin(yaw) * x + np.cos(yaw) * y, yaw + angle))
    recovered = base_pose(measured, frame="laser", extrinsic=offset)
    assert_allclose(recovered[:, :2], base[:, :2], rtol=0.0, atol=1e-12)
    assert_allclose(wrap(recovered[:, 2] - yaw), 0.0, rtol=0.0, atol=1e-12)
    assert_allclose(np.diff(recovered[:, :2], axis=0), 0.0, rtol=0.0, atol=1e-12)
    assert_allclose(laser_pose(base, offset)[:, :2], measured[:, :2], rtol=0.0, atol=1e-12)
    assert_array_equal(base_pose(base, frame="base_link"), base)
    for frame, extrinsic in (("base_link", offset), ("laser", None), ("odom", offset), ("laser", (np.nan, 0, 0))):
        with pytest.raises(ValueError, match="frame or LiDAR extrinsic"):
            base_pose(measured, frame=frame, extrinsic=extrinsic)


def test_g1_nominal_lag_and_g4_exact_matched_chord():
    commands = np.tile([0.45, 0.32], (75, 1))
    nominal = nominal_velocity(commands[:, 0])
    time = np.arange(len(nominal)) * 0.02
    assert_allclose(nominal[:, 0], 0.45 * (1 - np.exp(-time / 0.30)), rtol=0.0, atol=1e-12)
    assert_array_equal(nominal[:, 1], 0)
    control = control_trajectory()
    states = control.latent["state"]
    applied = control.observed["command"]
    assert_allclose(states[::2, 3], nominal_velocity(applied[:, 0])[:, 0], rtol=0.0, atol=1e-12)
    historical = Vehicle(load_vehicle_params())
    for i, (speed, steer) in enumerate(applied):
        historical.step(speed, steer)
        ref = historical.state
        assert_allclose(states[2 * (i + 1), :3], (ref.x, ref.y, ref.theta), rtol=0.0, atol=1e-10)
    moving_turn = np.flatnonzero((applied[:, 0] > 0) & (applied[:, 1] > 0))[12]
    before, after = states[2 * moving_turn], states[2 * moving_turn + 2]
    rate = after[5]
    relative_yaw = before[2] + rate * 0.02
    chord = after[3] / rate * np.array([sin(relative_yaw) - sin(before[2]), cos(before[2]) - cos(relative_yaw)])
    assert_allclose(after[:2] - before[:2], chord, rtol=0.0, atol=1e-10)
    intervals = build_intervals(control.observed)
    assert coverage(intervals)["accepted"] == 600
    assert not control.observed["scan_lost"].any()
    _verify_control(intervals)


def _clock_fixture(count=70, origin=314_159_000):
    ticks = origin + np.arange(count + 1, dtype=np.int64) * TICK_NS
    times = origin + np.arange(2 * count + 1, dtype=np.int64) * IMU_NS
    yaw = 3.10 + np.arange(len(times)) * 0.02
    quat = np.column_stack((np.cos(yaw / 2), np.zeros((len(times), 2)), np.sin(yaw / 2)))
    commands = np.column_stack((np.full(count, 0.30), np.zeros(count)))
    commands[50:] = (0.45, -0.20)
    n = np.arange(len(times), dtype=np.float64)
    return (
        ticks,
        Stream(ticks[:-1], commands, np.ones(count, dtype=bool)),
        Stream(times, np.column_stack((2 * n, quat)), np.ones(len(times), dtype=bool)),
        Stream(times.copy(), np.column_stack((n, n**2)), np.ones(len(times), dtype=bool)),
    )


def test_g2_causal_alignment_and_exact_window_order():
    times, commands, imu, lia = _clock_fixture()
    ticks = align(times, commands, imu, lia)
    assert_allclose(ticks.samples[1], [0.30, 0.0, 1.5, 2.5, 3.0], rtol=0.0, atol=0.0)
    assert_allclose(ticks.yaw[:5], 3.10 + 0.04 * np.arange(5), rtol=0.0, atol=1e-12)
    assert_array_equal(ticks.samples[50, :2], [0.30, 0.0])
    assert_array_equal(ticks.samples[51, :2], [0.45, -0.20])
    assert not ticks.steady[:50].any()
    assert ticks.steady[50]
    assert not ticks.steady[51:].any()
    assert not ticks.window_valid[:10].any()
    assert ticks.window_valid[10:].all()
    assert_array_equal(ticks.windows[10], ticks.samples[1:11].ravel())

    def future_shift(stream, stamp):
        values = stream.values.copy()
        values[stream.time_ns > stamp] = 100.0
        return replace(stream, values=values)

    end = 50
    shifted_imu = future_shift(imu, times[end])
    shifted_lia = future_shift(lia, times[end])
    shifted_command = future_shift(commands, times[end - 1])
    alternative = align(times, shifted_command, shifted_imu, shifted_lia)
    for key in ("yaw", "samples", "windows", "nominal", "valid", "steady"):
        assert_array_equal(getattr(ticks, key)[:end + 1], getattr(alternative, key)[:end + 1])
    with pytest.raises(ValueError, match="integer-nanosecond"):
        align(times.astype(float), commands, imu, lia)


@pytest.mark.parametrize("defect", ["missing", "duplicate", "phase", "flag"])
def test_g2_invalidity_and_nominal_fallback(defect):
    times, commands, imu, lia = _clock_fixture()
    row = 33
    if defect == "missing":
        lia = Stream(np.delete(lia.time_ns, row), np.delete(lia.values, row, axis=0), np.delete(lia.valid, row))
    elif defect == "duplicate":
        order = np.insert(np.arange(len(lia.time_ns)), row, row)
        lia = Stream(lia.time_ns[order], lia.values[order], lia.valid[order])
    elif defect == "phase":
        lia.time_ns[row] += 1
    else:
        lia.valid[row] = False

    imu.values[34, 1:] = 0.0
    ticks = align(times, commands, imu, lia)
    assert_array_equal(np.flatnonzero(~ticks.valid), [0, 17])
    assert_allclose(ticks.yaw[17], 3.10 + 33 * 0.02, rtol=0.0, atol=1e-12)
    assert_array_equal(np.flatnonzero(~ticks.window_valid), np.r_[0:10, 17:27])
    estimate = predict(ticks, lambda windows: np.tile([1.0, -0.25], (len(windows), 1)))
    assert_array_equal(estimate[~ticks.window_valid], ticks.nominal[~ticks.window_valid])
    assert_allclose(estimate[ticks.window_valid] - ticks.nominal[ticks.window_valid],
                    np.tile([1.0, -0.25], (ticks.window_valid.sum(), 1)), atol=1e-12, rtol=0.0)


def test_g1_g6_shared_interval_operator_and_irregular_overlap():
    time = np.arange(12, dtype=np.int64) * TICK_NS + 1_000_000_301
    yaw = np.linspace(-0.2, 1.1, len(time))
    v = np.column_stack((np.linspace(0.0, 0.5, len(time)), np.linspace(-0.05, 0.02, len(time))))
    starts = np.array([time[2], time[6] + 3_000_000, time[9] + 1])
    ends = np.array([time[6], time[9] - 4_000_000, time[9] + 2])
    op = IntervalOperator.from_times(time, yaw, starts, ends)
    assert_array_equal(op.weights_s[:4], [0.020] * 4)
    assert_allclose(op.weights_s[4:], [0.017, 0.020, 0.016, 1e-9], rtol=0.0, atol=1e-15)
    reference = []
    for a, b in zip(starts, ends, strict=True):
        theta = yaw[np.flatnonzero(time <= a)[-1]]
        value = np.zeros(2)
        for n in range(1, len(time)):
            dt = max(0, min(time[n], b) - max(time[n - 1], a)) / 1e9
            delta = yaw[n] - theta
            value += dt * np.array([[cos(delta), -sin(delta)], [sin(delta), cos(delta)]]) @ v[n]
        reference.append(value)
    assert_allclose(op.displacement(v), reference, rtol=0.0, atol=1e-10)

    rng = np.random.default_rng(42)
    windows = rng.normal(size=(len(time), FEATURES))
    mean, scale = windows.mean(axis=0), windows.std(axis=0)
    beta = rng.normal(size=102)
    w = beta.reshape(2, 51, order="F")
    q = np.column_stack(((windows - mean) / scale, np.ones(len(time))))
    matrix = op.design(windows, mean, scale)
    assert matrix.shape == (3, 2, 102)
    assert_allclose(matrix @ beta, op.displacement(q @ w.T) / op.duration_s[:, None], rtol=0, atol=1e-10)


def test_g1_ridge_optimality_intercept_and_rank_deficiency():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(600, 102))
    b = rng.normal(size=600)
    beta = fit_candidates(x, b, 300, (0.013,))[0]
    gradient = x.T @ (x @ beta - b) / 300 + 0.013 * PENALTY * beta
    assert beta.dtype == np.float64 and beta.shape == (102,)
    assert_allclose(gradient, 0.0, rtol=0.0, atol=1e-9)
    assert_allclose(x[:, -2:].T @ (x @ beta - b), 0.0, rtol=0.0, atol=1e-9)

    x = np.zeros((20, 102))
    x[::2, -2] = 1.0
    x[1::2, -1] = 1.0
    intercept = np.tile([2.5, -4.0], 10)
    betas = fit_candidates(x, intercept, 10)
    assert_allclose(betas[:, -2:], np.tile([2.5, -4.0], (len(LAMBDA_GRID), 1)), rtol=0.0, atol=1e-12)
    x[:, -1] = x[:, -2]
    deficient = fit_candidates(x, x[:, -2] * 4.0, 10, (1.0,))[0]
    assert_allclose(deficient[-2:], [2.0, 2.0], atol=1e-12, rtol=0.0)


def test_g4_rk4_and_sensor_equations():
    dt = 0.001
    state = (0.0, 0.0, 0.0, 0.10, 0.0, 0.0, 0.0)
    p = replace(PARAMETERS, c_d=0.0, a_r=0.0, b_delta=0.0)
    u = (0.45, 0.0)
    result = state
    for _ in range(650):
        result = rk4_step(result, u, p, dt)
    terminal = p.k_v * u[0]
    distance = terminal * 0.65 + (state[3] - terminal) * p.tau_v * (1 - exp(-0.65 / p.tau_v))
    speed = terminal + (state[3] - terminal) * exp(-0.65 / p.tau_v)
    assert_allclose(result, [distance, 0, 0, speed, 0, 0, 0], rtol=0.0, atol=1e-12)
    assert rk4_step((0.0,) * 7, (-1.0, 0.0), p)[3] == 0.0

    state = (0, 0, 0.7, 0.45, 0.12, 0.27, -0.02)
    command = (0.50, 0.32)
    dx, dy, yaw_rate, vx_dot, steer_dot, rate_dot, beta_dot = derivative(state, command, PARAMETERS)
    v, delta, rate, beta = state[3:]
    vy = v * tan(beta)
    limit = PARAMETERS.mu * GRAVITY
    ay_star = limit * np.tanh(v**2 * tan(delta) / (L * limit))
    assert_allclose([dx, dy, yaw_rate], [cos(0.7) * v - sin(0.7) * vy, sin(0.7) * v + cos(0.7) * vy, rate])
    assert_allclose(steer_dot, (PARAMETERS.g_delta * command[1] + PARAMETERS.b_delta - delta) / PARAMETERS.tau_delta)
    assert_allclose(rate_dot, (ay_star / v - rate) / PARAMETERS.tau_r)
    assert_allclose(beta_dot, (-np.arctan(ay_star / (PARAMETERS.mu * PARAMETERS.c_r)) - beta) / PARAMETERS.tau_beta)
    ax = vx_dot - rate * vy
    ay = vx_dot * tan(beta) + v * beta_dot / cos(beta)**2 + rate * v
    assert_allclose(imu_truth(state, command, PARAMETERS), [ax, ay, rate], rtol=0.0, atol=1e-12)
    lever = np.array([0.1, -0.2])
    assert_allclose(imu_truth(state, command, PARAMETERS, lever),
                    np.r_[[ax, ay] + rate_dot * np.array([0.2, 0.1]) - rate**2 * lever, rate],
                    rtol=0.0, atol=1e-12)


def test_g5_rejection_does_not_bridge_missing_or_low_score_scans():
    control = control_trajectory()
    observations = control.observed
    missed, low, bad_clock, bad_pose, bad_imu = (17, 26, 37, 45, 60)
    observations["scan_lost"][missed] = True
    observations["scan_score"][missed] = np.nan
    observations["scan_pose"][missed] = np.nan
    observations["scan_score"][low] = 0.69
    observations["scan_score"][low + 1] = 0.70
    observations["scan_acquisition_ns"][bad_clock] += 1
    observations["scan_pose"][bad_pose] = np.nan
    observations["lia_lost"][10 * bad_imu] = True
    intervals = build_intervals(observations)
    _verify_g5(observations, intervals, control.seed)
    for scan, reason in ((missed, Rejection.MISSING_SCAN), (low, Rejection.LOW_SCORE),
                         (bad_clock, Rejection.INVALID_SCAN_TIME), (bad_pose, Rejection.INVALID_POSE)):
        assert_array_equal(np.flatnonzero(intervals.reasons & int(reason)) + 10, [scan - 1, scan])
    assert_array_equal(np.flatnonzero(intervals.reasons & int(Rejection.INVALID_WINDOW)) + 10,
                       [bad_imu - 1, bad_imu, bad_imu + 1])
    assert not intervals.reasons[low + 1 - 10]
    assert coverage(intervals)["rejected"] == 11
    assert np.all(intervals.operator.duration_s == SCAN_NS / 1e9)
    observations["scan_sequence"][missed] += 1
    with pytest.raises(ValueError, match="G5"):
        build_intervals(observations)


def test_g3_g4_splits_maneuvers_stream_isolation_and_replay():
    assert [len(seeds) for seeds in SPLITS.values()] == [20, 10, 30, 30]
    assert len(set().union(*SPLITS.values())) == 90
    assert all(SPLITS["calibration"][:a] == SPLITS["calibration"][:b][:a]
               for a, b in zip(K_VALUES, K_VALUES[1:]))
    seed = SPLITS["calibration"].start
    first = streams(seed)
    second = streams(seed)
    first["commands"].random(100)
    for name in ("parameters", "imu", "lidar"):
        assert_array_equal(first[name].random(16), second[name].random(16))
    commanded, order = commands_for(streams(seed)["commands"])
    assert sorted(order) == sorted(MANEUVERS)
    assert_array_equal(commanded[:50], 0.0)
    assert set(commanded[:, 0]) <= {0, 0.15, 0.30, 0.45, 0.50}
    assert set(np.abs(commanded[:, 1])) <= {0, 0.10, 0.20, 0.32}
    assert commanded[:, 1].min() < 0 < commanded[:, 1].max()
    for block in commanded[50:].reshape(6, 500, 2):
        change = np.flatnonzero(np.any(np.diff(block, axis=0), axis=1)) + 1
        assert np.diff(np.r_[0, change, len(block)]).max() >= 150
    with pytest.raises(ValueError, match="does not belong"):
        generate(seed, "id_test")
    commands = commanded[450:550]
    states, inertial = simulate(commands, PARAMETERS)
    a = observe(commands, states, inertial, *[streams(seed)[name] for name in ("imu", "lidar")])
    states2, inertial2 = simulate(commands, PARAMETERS)
    b = observe(commands, states2, inertial2, *[streams(seed)[name] for name in ("imu", "lidar")])
    assert _npz_bytes(a) == _npz_bytes(b)
    assert _npz_bytes({"state": states, "imu": inertial}) == _npz_bytes({"state": states2, "imu": inertial2})


def test_g3_g6_normalization_selection_and_nominal_parity():
    control = control_trajectory()
    intervals = build_intervals(control.observed)
    time = intervals.ticks.time_ns
    yaw = intervals.ticks.yaw
    op = IntervalOperator.from_times(time, yaw, time[[350, 352]], time[[355, 357]])
    observation = FittingTrajectory(SPLITS["calibration"].start, "calibration",
                                    replace(intervals, operator=op, target=np.zeros((2, 2))))
    norm = normalization([observation])
    correct_windows = intervals.ticks.windows[351:358]
    assert norm.count == 7
    assert_allclose(norm.mean, correct_windows.mean(axis=0), rtol=0.0, atol=1e-12)
    assert_allclose(norm.std, correct_windows.std(axis=0, ddof=0), rtol=0.0, atol=1e-12)
    assert np.all(norm.scale >= 1e-6)

    x, b = design_block(observation.intervals, norm)
    beta = np.linspace(-0.01, 0.01, 102)
    velocity = predict(intervals.ticks, lambda windows: residual_velocity(beta, norm, windows))
    assert_allclose(x @ beta - b, op.error(velocity, observation.intervals.target), rtol=0.0, atol=1e-10)
    assert_allclose(predict(intervals.ticks), predict(intervals.ticks, lambda windows: np.zeros((len(windows), 2))))
    assert select_lambda([0.5] * len(LAMBDA_GRID)) == 1
    assert select_lambda([0.1, *([0.5] * (len(LAMBDA_GRID) - 1))]) == 1e-8

    calibration = [replace(observation, seed=seed) for seed in SPLITS["calibration"]]
    validation = [replace(observation, seed=seed, split="validation") for seed in SPLITS["validation"]]
    nominal, ridge = fit_baselines(calibration, validation)
    assert nominal["k"] == 0 and list(ridge) == list(K_VALUES)
    for k, (fitted_norm, artifact) in ridge.items():
        assert fitted_norm.count == 7 * k
        assert artifact["fitting_seeds"] == list(SPLITS["calibration"][:k])
        assert artifact["lambda"] == select_lambda([row["interval_rmse_m_s"] for row in artifact["validation_grid"]])
        assert artifact["validation_seeds"] == list(SPLITS["validation"])
    contaminated = replace(validation[0], split="id_test", intervals=None)
    with pytest.raises(ValueError, match="Calibration and Validation"):
        fit_baselines(calibration, [contaminated, *validation[1:]])
