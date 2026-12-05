"""Episode-local DART expert for collecting clean targets on perturbed trajectories."""

import numpy as np
from numpy.typing import NDArray

from .expert import expert_command
from .scenario import Scenario
from .sim import PolicyContext
from .vehicle import Command, Vehicle, VehicleState


SIGMA_DELTA_RAD = 0.08
WINDOW_TICKS = 10


class DartExpert:
    def __init__(self, scenario: Scenario):
        seed = scenario.episode_seed
        self.expert_rng = np.random.default_rng(seed)
        self.noise_rngs = {
            a.agent_id: np.random.default_rng([seed, a.agent_id, 0, 0xDA47])
            for a in scenario.agents
        }
        self.windows: dict[int, tuple[int, float]] = {}
        self.labels: dict[tuple[int, int], Command] = {}

    def __call__(self, state: VehicleState, obs56: NDArray[np.float64],
                 context: PolicyContext) -> Command:
        # SIM-1 calls the policy only once the agent has reached its start delay.
        params = context.world.vehicle
        speed, steering = expert_command(
            Vehicle(params, state, rng=self.expert_rng), context.route, context.world,
            lease=context.lease, arbiter=context.arbiter, leader=context.leader,
        )
        limit = params.delta_max_cmd
        agent, tick = context.agent_id, context.tick
        clean_speed = min(speed, params.v_max_fwd) if speed >= params.v_eps else 0.0
        self.labels[tick, agent] = Command(clean_speed, min(max(steering, -limit), limit))

        # As in the spike, draw even while stopped, but perturb only moving commands.
        window = tick // WINDOW_TICKS
        previous, noise = self.windows.get(agent, (-1, 0.0))
        if previous != window:
            noise = SIGMA_DELTA_RAD * self.noise_rngs[agent].standard_normal()
            self.windows[agent] = (window, noise)
        delta = steering + noise if speed >= params.v_eps else steering
        return Command(speed, min(max(delta, -limit), limit))
