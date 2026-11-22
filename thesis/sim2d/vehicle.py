"""VEH-1 Ackermann dynamics at the rear axle (base_link)."""

from dataclasses import dataclass
from math import cos, expm1, sin, tan
from typing import NamedTuple

from numpy.random import Generator, default_rng

from .params import VehicleParams


class Command(NamedTuple):
    v: float
    delta: float


class EgoMotion(NamedTuple):
    vx_hat: float
    vy_hat: float
    omega_z_hat: float


@dataclass(frozen=True, slots=True)
class VehicleState:
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0
    v_act: float = 0.0
    u_prev: Command = Command(0.0, 0.0)


class Vehicle:
    """One agent for one episode, with a fixed actuator perturbation."""

    def __init__(
        self,
        params: VehicleParams,
        state: VehicleState = VehicleState(),
        *,
        sigma: float = 0.0,
        rng: Generator | None = None,
    ) -> None:
        if not 0.0 <= sigma <= params.sigma_max:
            raise ValueError(f"sigma must be in [0, {params.sigma_max}]")

        self.params = params
        self.state = state
        self._rng = rng if rng is not None else default_rng()
        # A nominal episode needs no drift draws from the generator.
        xi_v, xi_delta = (0.0, 0.0)
        if sigma:
            xi_v, xi_delta = self._rng.standard_normal(2).clip(-2.0, 2.0)
        self.k_v = 1.0 + sigma * float(xi_v)
        self.b_delta = 0.1 * sigma * float(xi_delta)
        self.omega = self._yaw_rate(state.v_act, state.u_prev.delta)

    def _yaw_rate(self, speed: float, steering: float) -> float:
        delta_eff = self.params.steer_gain * steering + self.b_delta
        return speed * tan(delta_eff) / self.params.wheelbase_L

    def step(self, v_cmd: float, delta_cmd: float) -> Command:
        """Advance one tick and return the command recorded as the BC label."""
        params, state = self.params, self.state
        v_c = min(max(v_cmd, 0.0), params.v_max_fwd)
        if v_c < params.v_eps:
            v_c = 0.0
        delta_c = min(max(delta_cmd, -params.delta_max_cmd), params.delta_max_cmd)
        u_app = Command(v_c, delta_c)

        alpha = -expm1(-params.dt / params.tau_v)
        v_act = state.v_act + (self.k_v * v_c - state.v_act) * alpha
        omega = self._yaw_rate(v_act, delta_c)

        theta = state.theta
        heading = theta
        distance = v_act * params.dt
        if abs(omega) >= 1e-9:
            turn = omega * params.dt
            half_turn = turn / 2
            # The arc chord points along the midpoint heading. This form
            # avoids subtracting nearly equal trig values on shallow turns.
            distance *= sin(half_turn) / half_turn
            heading += half_turn
            theta += turn

        self.state = VehicleState(
            x=state.x + distance * cos(heading),
            y=state.y + distance * sin(heading),
            theta=theta,
            v_act=v_act,
            u_prev=u_app,
        )
        self.omega = omega
        return u_app

    def chassis_pose(self) -> tuple[float, float, float]:
        """Return the footprint centre in world coordinates."""
        state = self.state
        offset = self.params.x_chassis_from_base
        return (
            state.x + offset * cos(state.theta),
            state.y + offset * sin(state.theta),
            state.theta,
        )

    def measure_ego(self) -> EgoMotion:
        """Sample ego velocity and yaw rate in base_link using the episode RNG."""
        params = self.params
        return EgoMotion(
            vx_hat=float(self._rng.normal(self.state.v_act, params.sigma_vx)),
            vy_hat=float(self._rng.normal(0.0, params.sigma_vy)),
            omega_z_hat=float(self._rng.normal(self.omega, params.sigma_omega_z)),
        )
