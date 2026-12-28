"""E4-SIM trajectory generation, recorded sensor streams and reference coverage."""

from dataclasses import asdict, dataclass
from enum import IntFlag

import numpy as np
from numpy.random import Generator, PCG64, SeedSequence

from .operator import IntervalOperator, Stream, Ticks, align, base_pose, laser_pose, rotate, wrap
from .plant import (
    DEFAULT_EXTRINSIC, GRAVITY, IMU_NS, L, NS_PER_SECOND, SCAN_NS, TICK_NS,
    draw_parameters, matched_veh1, simulate,
)


WARMUP_NS = NS_PER_SECOND
SCORE_NS = 60 * NS_PER_SECOND
SCAN_INTERVALS = SCORE_NS // SCAN_NS
SPLITS = {
    "calibration": range(20_000_000, 20_000_020),
    "validation": range(21_000_000, 21_000_010),
    "id_test": range(22_000_000, 22_000_030),
    "ood_test": range(23_000_000, 23_000_030),
}
K_VALUES = (5, 10, 20)
MANEUVERS = ("rest_restart", "accel_brake", "steady_straight", "left", "right", "alternating")
STREAM_NAMES = ("commands", "parameters", "imu", "lidar")
SCAN_THRESHOLD = 0.70
SCHEMA_VERSION = "odom-1/1"
SCHEMA = {
    "version": SCHEMA_VERSION,
    "clock_domain": "e4_sim_monotonic_ns",
    "timestamps": "Signed integer nanoseconds since trajectory rest initialization; -1 denotes no acquisition or receipt.",
    "command_topic": "/talos/cmd_applied",
    "command_columns": ["u_v_m_s", "u_delta_rad"],
    "imu_topic": "/imu/data",
    "imu_columns": ["omega_z_rad_s", "qw", "qx", "qy", "qz"],
    "lia_topic": "/imu/linear_accel",
    "lia_columns": ["a_x_m_s2", "a_y_m_s2"],
    "lidar_columns": ["x_m", "y_m", "yaw_rad"],
    "reference_frame": "odom",
    "pose_frame": "laser",
    "tf_static_topic": "/tf_static",
    "tf_static": {"parent": "base_link", "child": "laser", "x_y_yaw": list(DEFAULT_EXTRINSIC)},
    "imu_frame": "base_link",
    "latent_columns": ["x_m", "y_m", "yaw_rad", "v_x_m_s", "delta_rad", "yaw_rate_rad_s", "beta_r_rad"],
    "latent_imu_columns": ["a_x_m_s2", "a_y_m_s2", "omega_z_rad_s"],
    "sequence": "Zero-based per stream; LiDAR identity follows the schedule across loss.",
    "loss": "Explicit per-stream flag; missing LiDAR entries retain their scheduled acquisition time.",
    "discontinuity": "Explicit per-stream flag for a break in the acquisition clock.",
    "digest": "SHA-256 of recorded artifact bytes",
}


class Rejection(IntFlag):
    MISSING_SCAN = 1
    LOW_SCORE = 2
    INVALID_SCAN_TIME = 4
    INVALID_POSE = 8
    INVALID_ORIENTATION = 16
    INVALID_WINDOW = 32


@dataclass(frozen=True)
class Trajectory:
    seed: int
    split: str
    metadata: dict
    observed: dict
    latent: dict


@dataclass(frozen=True)
class Intervals:
    ticks: Ticks
    scheduled_index: np.ndarray
    reasons: np.ndarray
    steady: np.ndarray
    target: np.ndarray
    operator: IntervalOperator


def streams(seed):
    children = SeedSequence(seed).spawn(len(STREAM_NAMES))
    return {name: Generator(PCG64(child)) for name, child in zip(STREAM_NAMES, children, strict=True)}


def commands_for(rng, *, control=False):
    """Build six randomized ten-second blocks after one second at rest."""
    def plateau(seconds, speed, steer=0.0):
        return np.tile([speed, steer], (seconds * (NS_PER_SECOND // TICK_NS), 1))

    slow, cruise, fast = 0.15, float(rng.choice([0.30, 0.45])), 0.50
    left, right, alternating = rng.choice([0.10, 0.20, 0.32], size=3)
    blocks = (
        (plateau(4, 0), plateau(4, cruise), plateau(2, 0)),
        (plateau(2, slow), plateau(4, fast), plateau(2, slow), plateau(2, 0)),
        (plateau(10, cruise),),
        (plateau(2, slow), plateau(6, fast, left), plateau(2, slow)),
        (plateau(2, slow), plateau(6, fast, -right), plateau(2, slow)),
        (plateau(3, cruise, alternating), plateau(3, fast, -alternating),
         plateau(2, slow, alternating), plateau(2, cruise, -alternating)),
    )
    order = np.arange(len(blocks)) if control else rng.permutation(len(blocks))
    commands = np.concatenate((plateau(1, 0), *(part for i in order for part in blocks[i])))
    return commands, [MANEUVERS[i] for i in order]


def _clock(prefix, time_ns, lost=None):
    if lost is None:
        lost = np.zeros(len(time_ns), dtype=bool)
    acquired = np.where(lost, -1, time_ns).astype(np.int64)
    return {
        f"{prefix}_acquisition_ns": acquired,
        f"{prefix}_receipt_ns": acquired.copy(),
        f"{prefix}_sequence": np.arange(len(time_ns), dtype=np.int64),
        f"{prefix}_lost": lost,
        f"{prefix}_discontinuity": np.zeros(len(time_ns), dtype=bool),
    }


def observe(commands, states, ideal_imu, imu_rng, lidar_rng, *, noise=True, extrinsic=DEFAULT_EXTRINSIC):
    """Observe aligned IMU and scheduled LiDAR using independent sensor streams."""
    tick_time = np.arange(len(commands) + 1, dtype=np.int64) * TICK_NS
    imu_time = np.arange(len(states), dtype=np.int64) * IMU_NS
    scan_time = np.arange(0, tick_time[-1] + SCAN_NS, SCAN_NS, dtype=np.int64)
    inertial = np.column_stack((ideal_imu, states[:, 2]))
    if noise:
        inertial += imu_rng.normal(0.0, [0.015, 0.015, 0.003, 0.050])
        inertial += imu_rng.normal(0.0, [0.040, 0.040, 0.008, 0.003], size=inertial.shape)
        yaw_walk = imu_rng.normal(0.0, 0.001 * np.sqrt(IMU_NS / NS_PER_SECOND), size=len(states) - 1)
        inertial[1:, 3] += np.cumsum(yaw_walk)
    half_yaw = wrap(inertial[:, 3]) / 2
    quaternion = np.column_stack((np.cos(half_yaw), np.zeros((len(states), 2)), np.sin(half_yaw)))
    pose = laser_pose(states[scan_time // IMU_NS, :3], extrinsic)
    if noise:
        dropped = lidar_rng.random(len(scan_time)) < 0.02
        degraded = lidar_rng.random(len(scan_time)) < 0.03
        score = lidar_rng.uniform(np.where(degraded, 0.20, 0.75), np.where(degraded, 0.69, 1.0))
        noise_scale = np.where(degraded, 10.0, 1.0)[:, None]
        pose += noise_scale * lidar_rng.normal(0.0, [0.0015, 0.0015, 0.002], size=pose.shape)
        pose[:, 2] = wrap(pose[:, 2])
        pose[dropped] = np.nan
        score[dropped] = np.nan
    else:
        dropped = np.zeros(len(scan_time), dtype=bool)
        degraded = dropped.copy()
        score = np.ones(len(scan_time))

    return {
        "tick_time_ns": tick_time,
        **_clock("command", tick_time[:-1]),
        "command": commands,
        **_clock("imu", imu_time),
        "imu": np.column_stack((inertial[:, 2], quaternion)),
        **_clock("lia", imu_time),
        "lia": inertial[:, :2],
        "scan_scheduled_ns": scan_time,
        **_clock("scan", scan_time, dropped),
        "scan_pose": pose,
        "scan_score": score,
        "scan_degraded": degraded & ~dropped,
    }


def generate(seed, split):
    if split not in SPLITS or seed not in SPLITS[split]:
        raise ValueError(f"Seed {seed} does not belong to {split}")
    rng = streams(seed)
    commands, order = commands_for(rng["commands"])
    ood = split == "ood_test"
    p = draw_parameters(rng["parameters"], ood=ood)
    states, ideal = simulate(commands, p)
    observed = observe(commands, states, ideal, rng["imu"], rng["lidar"])
    metadata = {
        "split": split,
        "session_id": f"e4_sim_{seed}",
        "battery_id": "sim_low" if ood else "sim_nominal",
        "surface_id": "sim_low_friction" if ood else "sim_nominal_friction",
        "seed": seed,
        "parameters": asdict(p),
        "maneuvers": order,
        "stream_spawn_keys": dict(zip(STREAM_NAMES, [[i] for i in range(len(STREAM_NAMES))], strict=True)),
    }
    return Trajectory(seed, split, metadata, observed, {"state": states, "imu": ideal})


def control_trajectory():
    rng = streams(0)
    commands, order = commands_for(rng["commands"], control=True)
    states, ideal = matched_veh1(commands)
    return Trajectory(0, "matched_veh1_control", {"maneuvers": order},
                      observe(commands, states, ideal, rng["imu"], rng["lidar"], noise=False),
                      {"state": states, "imu": ideal})


def _stream(observations, name):
    time = observations[f"{name}_acquisition_ns"]
    acquired = time >= 0
    valid = ~observations[f"{name}_lost"] & ~observations[f"{name}_discontinuity"]
    # A sequence identity occurring twice cannot form an exact pair.
    sequence = observations[f"{name}_sequence"]
    valid[1:] &= (np.diff(sequence) > 0)
    return Stream(time[acquired], observations[name][acquired], valid[acquired])


def build_intervals(observations, *, frame=SCHEMA["pose_frame"], extrinsic=DEFAULT_EXTRINSIC):
    ticks = align(observations["tick_time_ns"], *(_stream(observations, name) for name in ("command", "imu", "lia")))
    scan_time = observations["scan_scheduled_ns"]
    expected = np.arange(ticks.time_ns[0], ticks.time_ns[-1] + SCAN_NS, SCAN_NS, dtype=np.int64)
    if not np.array_equal(scan_time, expected) or not np.array_equal(observations["scan_sequence"], np.arange(len(expected))):
        raise ValueError("G5: scan schedule or sequence identity differs from the 10 Hz clock")
    tick_index = np.searchsorted(ticks.time_ns, scan_time)
    scored = np.flatnonzero(scan_time[:-1] >= WARMUP_NS)
    left, right = scored, scored + 1
    scan_missing = observations["scan_lost"]
    score = observations["scan_score"]
    pose = base_pose(observations["scan_pose"], frame=frame, extrinsic=extrinsic)
    current = np.zeros(len(scan_time), dtype=np.uint8)
    current[scan_missing] |= int(Rejection.MISSING_SCAN)
    current[~scan_missing & (~np.isfinite(score) | (score < SCAN_THRESHOLD))] |= int(Rejection.LOW_SCORE)
    bad_time = (observations["scan_acquisition_ns"] != scan_time) | observations["scan_discontinuity"]
    current[~scan_missing & bad_time] |= int(Rejection.INVALID_SCAN_TIME)
    current[~scan_missing & ~np.isfinite(pose).all(axis=1)] |= int(Rejection.INVALID_POSE)
    reasons = current[left] | current[right]
    contributing = tick_index[left, None] + np.arange(1, 1 + SCAN_NS // TICK_NS)
    orientation_ok = np.isfinite(ticks.yaw[tick_index[left]]) & np.isfinite(ticks.yaw[contributing]).all(axis=1)
    reasons[~orientation_ok] |= int(Rejection.INVALID_ORIENTATION)
    reasons[~ticks.window_valid[contributing].all(axis=1)] |= int(Rejection.INVALID_WINDOW)
    accepted = reasons == 0
    left_ok, right_ok = left[accepted], right[accepted]
    operator = IntervalOperator.from_times(ticks.time_ns, ticks.yaw, scan_time[left_ok], scan_time[right_ok])
    target = rotate(-pose[left_ok, 2], pose[right_ok, :2] - pose[left_ok, :2])
    return Intervals(ticks, scored, reasons, ticks.steady[contributing].all(axis=1), target, operator)


def coverage(intervals):
    accepted = intervals.reasons == 0
    return {
        "scheduled": len(accepted),
        "accepted": int(accepted.sum()),
        "rejected": int((~accepted).sum()),
        "reasons": {reason.name.lower(): int(np.count_nonzero(intervals.reasons & int(reason))) for reason in Rejection},
        "steady_accepted": int(np.count_nonzero(accepted & intervals.steady)),
        "transient_accepted": int(np.count_nonzero(accepted & ~intervals.steady)),
    }


def excitation_samples(latent, parameters):
    """Return secondary diagnostic values at the 100 Hz scored sample times."""
    start = WARMUP_NS // IMU_NS + 1
    vx = latent["state"][start:, 3]
    delta = latent["state"][start:, 4]
    beta = latent["state"][start:, 6]
    return np.column_stack((np.abs(latent["imu"][start:, 1]), np.abs(vx * np.tan(beta)),
                            np.abs(vx**2 * np.tan(delta) / (L * parameters["mu"] * GRAVITY))))
