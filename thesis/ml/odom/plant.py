"""Isolated rear-axle VEH-1+ dynamics and synthetic sensor equations."""

from dataclasses import dataclass
from math import atan, cos, expm1, sin, tan, tanh

import numpy as np


STEP_NS = 1_000_000
IMU_NS = 10 * STEP_NS
TICK_NS = 20 * STEP_NS
SCAN_NS = 100 * STEP_NS
NS_PER_SECOND = 1_000_000_000
H_SECONDS = TICK_NS / NS_PER_SECOND
L = 0.180
GRAVITY = 9.81
DEFAULT_EXTRINSIC = (0.090, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class Parameters:
    k_v: float
    tau_v: float
    c_d: float
    a_r: float
    g_delta: float
    b_delta: float
    tau_delta: float
    mu: float
    c_r: float
    tau_r: float
    tau_beta: float


ID_BOUNDS = {
    "k_v": (0.90, 1.08),
    "tau_v": (0.24, 0.38),
    "c_d": (0.04, 0.16),
    "a_r": (0.005, 0.025),
    "g_delta": (0.35, 0.45),
    "b_delta": (-0.012, 0.012),
    "tau_delta": (0.04, 0.10),
    "mu": (0.65, 0.95),
    "c_r": (8.0, 16.0),
    "tau_r": (0.03, 0.08),
    "tau_beta": (0.06, 0.15),
}
OOD_BOUNDS = {
    **ID_BOUNDS,
    "k_v": (0.72, 0.84),
    "tau_v": (0.40, 0.55),
    "c_d": (0.16, 0.28),
    "a_r": (0.025, 0.045),
    "mu": (0.20, 0.35),
}


def draw_parameters(rng, *, ood):
    bounds = OOD_BOUNDS if ood else ID_BOUNDS
    return Parameters(**{name: float(rng.uniform(*limits)) for name, limits in bounds.items()})


def derivative(state, command, p):
    """Differentiate the state (x, y, yaw, v_x, delta, yaw rate, beta_r)."""
    _, _, yaw, vx, delta, rate, beta = state
    speed, steer = command
    vx = max(vx, 0.0)
    vx_dot = (p.k_v * speed - vx) / p.tau_v - p.c_d * vx * abs(vx) - p.a_r * tanh(vx / 0.03)
    delta_dot = (p.g_delta * steer + p.b_delta - delta) / p.tau_delta
    lateral_unsaturated = vx * vx * tan(delta) / L
    lateral_limit = p.mu * GRAVITY
    lateral = lateral_limit * tanh(lateral_unsaturated / lateral_limit)
    target_rate = lateral / vx if vx > 1e-6 else 0.0
    target_beta = -atan(lateral / (p.mu * p.c_r))
    vy = vx * tan(beta)
    return (
        cos(yaw) * vx - sin(yaw) * vy,
        sin(yaw) * vx + cos(yaw) * vy,
        rate,
        vx_dot,
        delta_dot,
        (target_rate - rate) / p.tau_r,
        (target_beta - beta) / p.tau_beta,
    )


def rk4_step(state, command, p, dt=STEP_NS / NS_PER_SECOND):
    half = dt / 2
    k1 = derivative(state, command, p)
    k2 = derivative(tuple(x + half * d for x, d in zip(state, k1)), command, p)
    k3 = derivative(tuple(x + half * d for x, d in zip(state, k2)), command, p)
    k4 = derivative(tuple(x + dt * d for x, d in zip(state, k3)), command, p)
    result = tuple(x + dt / 6 * (a + 2 * b + 2 * c + d)
                   for x, a, b, c, d in zip(state, k1, k2, k3, k4))
    return (*result[:3], max(result[3], 0.0), *result[4:])


def imu_truth(state, command, p, lever_arm=(0.0, 0.0)):
    """Return body-frame LIA and yaw rate at an aligned IMU."""
    _, _, _, vx, _, rate, beta = state
    _, _, _, vx_dot, _, rate_dot, beta_dot = derivative(state, command, p)
    vy = vx * tan(beta)
    vy_dot = vx_dot * tan(beta) + vx * beta_dot / cos(beta)**2
    x_i, y_i = lever_arm
    return (
        vx_dot - rate * vy - rate_dot * y_i - rate**2 * x_i,
        vy_dot + rate * vx + rate_dot * x_i - rate**2 * y_i,
        rate,
    )


def simulate(commands, p):
    """Sample latent state and ideal IMU at 100 Hz, including the rest state."""
    state = (0.0,) * 7
    states = np.empty((2 * len(commands) + 1, 7), dtype=np.float64)
    imu = np.empty((len(states), 3), dtype=np.float64)
    states[0] = state
    imu[0] = imu_truth(state, (0.0, 0.0), p)
    sample = 0
    for command in commands.tolist():
        for _ in range(TICK_NS // IMU_NS):
            for _ in range(IMU_NS // STEP_NS):
                state = rk4_step(state, command, p)
            sample += 1
            states[sample] = state
            imu[sample] = imu_truth(state, command, p)
    return states, imu


def matched_veh1(commands):
    """Return noise-free VEH-1 states and IMU using the historical discrete lag and arc."""
    states = np.zeros((2 * len(commands) + 1, 7), dtype=np.float64)
    imu = np.zeros((len(states), 3), dtype=np.float64)
    x = y = yaw = vx = 0.0
    for index, (speed, steer) in enumerate(commands.tolist()):
        vx_before = vx
        vx += -expm1(-H_SECONDS / 0.30) * (speed - vx)
        rate = vx * tan(steer) / L
        for half_tick in (1, 2):
            dt = half_tick * H_SECONDS / 2
            chord = vx * dt * np.sinc(rate * dt / (2 * np.pi))
            heading = yaw + rate * dt / 2
            sample = 2 * index + half_tick
            states[sample] = (x + chord * cos(heading), y + chord * sin(heading), yaw + rate * dt,
                              vx, steer, rate, 0.0)
            imu[sample] = ((vx - vx_before) / H_SECONDS, rate * vx, rate)
        x, y, yaw = states[sample, :3]
    return states, imu
