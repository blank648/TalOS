"""Causal feature preparation and the shared ODOM-1 interval operator."""

from dataclasses import dataclass
from math import expm1

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .plant import H_SECONDS, IMU_NS, NS_PER_SECOND, TICK_NS


HISTORY = 10
FEATURES = 5 * HISTORY
ALPHA = -expm1(-H_SECONDS / 0.30)


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack((c, -s, s, c), axis=-1).reshape(np.shape(yaw) + (2, 2))


def rotate(yaw, xy):
    return np.einsum("...ab,...b->...a", rotation(yaw), xy)


def laser_pose(base_pose, extrinsic):
    offset = np.asarray(extrinsic, dtype=np.float64)
    yaw = base_pose[..., 2]
    return np.concatenate((base_pose[..., :2] + rotate(yaw, offset[:2]),
                           wrap(yaw + offset[2])[..., None]), axis=-1)


def base_pose(pose, *, frame, extrinsic=None):
    """Convert the declared pose frame exactly once."""
    pose = np.asarray(pose, dtype=np.float64)
    if frame == "base_link" and extrinsic is None:
        return pose.copy()
    offset = np.asarray(extrinsic, dtype=np.float64)
    if frame != "laser" or offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("Inconsistent reference frame or LiDAR extrinsic")
    yaw = wrap(pose[..., 2] - offset[2])
    return np.concatenate((pose[..., :2] - rotate(yaw, offset[:2]), yaw[..., None]), axis=-1)


@dataclass(frozen=True)
class Stream:
    time_ns: np.ndarray
    values: np.ndarray
    valid: np.ndarray

    def __post_init__(self):
        if (self.time_ns.ndim != 1 or self.time_ns.dtype.kind not in "iu"
                or np.any(self.time_ns[1:] < self.time_ns[:-1])
                or len(self.time_ns) != len(self.values)
                or self.valid.shape != self.time_ns.shape or self.valid.dtype.kind != "b"):
            raise ValueError("Stream requires ordered integer acquisition times and validity flags")


@dataclass(frozen=True)
class Ticks:
    time_ns: np.ndarray
    yaw: np.ndarray
    samples: np.ndarray
    valid: np.ndarray
    windows: np.ndarray
    window_valid: np.ndarray
    steady: np.ndarray
    nominal: np.ndarray


def _exact_values(stream, times):
    left = np.searchsorted(stream.time_ns, times, side="left")
    right = np.searchsorted(stream.time_ns, times, side="right")
    exact = right - left == 1
    values = np.full(times.shape + stream.values.shape[1:], np.nan)
    values[exact] = stream.values[left[exact]]
    exact[exact] = stream.valid[left[exact]]
    return values, exact


def _held_values(stream, times):
    indices = np.searchsorted(stream.time_ns, times, side="right") - 1
    available = indices >= 0
    values = np.full(times.shape + stream.values.shape[1:], np.nan)
    values[available] = stream.values[indices[available]]
    available[available] = stream.valid[indices[available]]
    return values, available


def _last_yaw(imu, times):
    quat = imu.values[:, 1:]
    valid = imu.valid & np.isfinite(quat).all(axis=1)
    valid &= np.abs(np.linalg.norm(quat, axis=1) - 1.0) <= 1e-12
    w, x, y, z = quat[valid].T
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    available, present = _held_values(Stream(imu.time_ns[valid], yaw, valid[valid]), times)
    available[present] = np.unwrap(available[present])
    return available


def nominal_velocity(speed_command):
    """Advance the nominal longitudinal state with the exact 20 ms lag."""
    result = np.zeros((len(speed_command) + 1, 2))
    velocity = 0.0
    for n, command in enumerate(speed_command, start=1):
        velocity += ALPHA * (command - velocity)
        result[n, 0] = velocity
    return result


def align(time_ns, commands, imu, lia):
    """Reduce exact stamped pairs, hold the command at interval start and build H=10 windows."""
    if (time_ns.ndim != 1 or time_ns.dtype.kind not in "iu" or len(time_ns) < 2
            or not np.all(np.diff(time_ns) == TICK_NS)):
        raise ValueError("Expected a regular integer-nanosecond 50 Hz acquisition clock")
    sample_times = time_ns[1:, None] - np.array([IMU_NS, 0], dtype=np.int64)
    gyro, gyro_present = _exact_values(imu, sample_times)
    accel, accel_present = _exact_values(lia, sample_times)
    command, command_present = _held_values(commands, time_ns[:-1])
    command_valid = command_present & np.isfinite(command).all(axis=1)
    yaw = _last_yaw(imu, time_ns)
    measurements = np.column_stack((accel.mean(axis=1), gyro[..., 0].mean(axis=1)))
    samples = np.vstack((np.full((1, 5), np.nan), np.column_stack((command, measurements))))
    valid = np.r_[False, command_valid & (gyro_present & accel_present).all(axis=1)
                  & np.isfinite(measurements).all(axis=1) & np.isfinite(yaw[1:])]

    windows = np.full((len(time_ns), FEATURES), np.nan)
    window_valid = np.zeros(len(time_ns), dtype=bool)
    if len(time_ns) > HISTORY:
        windows[HISTORY:] = sliding_window_view(samples[1:], HISTORY, axis=0).transpose(0, 2, 1).reshape(-1, FEATURES)
        window_valid[HISTORY:] = sliding_window_view(valid[1:], HISTORY).all(axis=1)
        windows[~window_valid] = np.nan

    steady = np.zeros(len(time_ns), dtype=bool)
    if len(command) >= 50:
        recent = sliding_window_view(command, 50, axis=0)
        steady[50:] = (np.ptp(recent, axis=-1) <= 0.01).all(axis=1)
        steady[50:] &= sliding_window_view(command_valid, 50).all(axis=1)

    nominal_command = np.where(command_valid, command[:, 0], np.nan)
    held, _ = _held_values(Stream(time_ns[:-1][command_valid], nominal_command[command_valid],
                                  command_valid[command_valid]), time_ns[:-1])
    return Ticks(time_ns, yaw, samples, valid, windows, window_valid, steady,
                 nominal_velocity(np.nan_to_num(held, nan=0.0)))


def predict(ticks, residual=None):
    """Use the nominal estimate for every tick lacking a complete valid history."""
    velocity = ticks.nominal.copy()
    if residual is not None and np.any(ticks.window_valid):
        velocity[ticks.window_valid] += residual(ticks.windows[ticks.window_valid])
    return velocity


@dataclass(frozen=True)
class IntervalOperator:
    """Sparse tick contributions to ordered, possibly asynchronous reference intervals."""

    ticks: np.ndarray
    first: np.ndarray
    weights_s: np.ndarray
    rotations: np.ndarray
    duration_s: np.ndarray

    @classmethod
    def from_times(cls, time_ns, yaw, starts_ns, ends_ns):
        if (time_ns.dtype.kind not in "iu" or starts_ns.dtype.kind not in "iu" or ends_ns.dtype.kind not in "iu"
                or not np.all(np.diff(time_ns) > 0) or starts_ns.shape != ends_ns.shape
                or np.any(ends_ns <= starts_ns) or np.any(starts_ns < time_ns[0])
                or np.any(ends_ns > time_ns[-1])):
            raise ValueError("Reference intervals must lie within the integer tick clock")
        begin = np.searchsorted(time_ns, starts_ns, side="right")
        end = np.searchsorted(time_ns, ends_ns, side="left") + 1
        counts = end - begin
        first = np.cumsum(counts) - counts
        ticks = np.repeat(begin - first, counts) + np.arange(counts.sum(), dtype=np.int64)
        overlap = np.minimum(time_ns[ticks], np.repeat(ends_ns, counts))
        overlap -= np.maximum(time_ns[ticks - 1], np.repeat(starts_ns, counts))
        rotations = rotation(yaw[ticks] - np.repeat(yaw[begin - 1], counts))
        return cls(ticks, first, overlap / NS_PER_SECOND, rotations, (ends_ns - starts_ns) / NS_PER_SECOND)

    def displacement(self, velocity):
        increments = self.weights_s[:, None] * np.einsum(
            "nab,nb->na", self.rotations, velocity[self.ticks])
        return np.add.reduceat(increments, self.first, axis=0)

    def design(self, windows, mean, scale):
        features = (windows[self.ticks] - mean) / scale
        q = np.column_stack((features, np.ones(len(features))))
        weighted = np.einsum("n,nj,nab->najb", self.weights_s, q, self.rotations).reshape(-1, 2, 2 * q.shape[1])
        return np.add.reduceat(weighted, self.first, axis=0) / self.duration_s[:, None, None]

    def error(self, velocity, target):
        return (self.displacement(velocity) - target) / self.duration_s[:, None]
