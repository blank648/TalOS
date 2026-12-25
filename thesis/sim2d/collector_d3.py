"""Run nominal and DART expert episodes on the frozen D3 simulation paths."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from hashlib import sha256
import json

import numpy as np

from .dart import SIGMA_DELTA_RAD, WINDOW_TICKS
from .scenario import Scenario
from .sim import AdmissionFailure, Status, _Simulation
from .topo_expert import expert_command
from .topo_scenarios import TopologyScenario
from .topo_sim import (
    STOP, ZONE, PhysicalOutcome, TopologySimulation, _lane_leaders, check_admission, primary_deadline,
)
from .vehicle import Command, VehicleState


V_EPS = 0.02
V_MAX = 0.50
DELTA_MAX = 0.4614

CaptureScans = Callable[[dict, dict, dict], None]
CaptureStep = Callable[[int, int, VehicleState, np.ndarray, Command], None]


class DartNoise:
    """Store one independent Gaussian draw per agent and reached policy window."""

    def __init__(self, seed: int, agent_ids):
        self.rngs = {agent_id: np.random.default_rng([seed, agent_id, 0, 0xDA47]) for agent_id in agent_ids}
        self.windows: dict[int, tuple[int, float]] = {}

    def commands(self, tick: int, agent_id: int, clean: Command) -> tuple[Command, Command]:
        window = tick // WINDOW_TICKS
        previous, noise = self.windows.get(agent_id, (-1, 0.0))
        if previous != window:
            noise = SIGMA_DELTA_RAD * self.rngs[agent_id].standard_normal()
            self.windows[agent_id] = (window, noise)
        moving = clean.v >= V_EPS
        speed = min(clean.v, V_MAX) if moving else 0.0
        target = Command(speed, min(max(clean.delta, -DELTA_MAX), DELTA_MAX))
        perturbed = clean.delta + noise if moving else clean.delta
        return target, Command(speed, min(max(perturbed, -DELTA_MAX), DELTA_MAX))


@dataclass(frozen=True, slots=True)
class Rollout:
    primary: PhysicalOutcome
    admission_failure: AdmissionFailure | None
    initial_state_sha256: str
    primary_deadline_s: int
    short_deadline: PhysicalOutcome | None = None
    short_deadline_s: int | None = None

    @property
    def admitted(self) -> bool:
        return self.admission_failure is None

    def log(self) -> dict:
        row = dict(asdict(self.primary), admitted=self.admitted,
                   admission_failure=asdict(self.admission_failure) if self.admission_failure else None,
                   initial_state_sha256=self.initial_state_sha256, deadline_s=self.primary_deadline_s)
        if self.short_deadline is not None:
            row["short_deadline"] = dict(asdict(self.short_deadline), deadline_s=self.short_deadline_s)
        return row


class _World1Collection(_Simulation):
    """Attach DART and recording at WORLD-1's existing observe and command hooks."""

    def __init__(self, scenario, dart, capture_scans, capture_step):
        super().__init__(scenario, None)
        self.dart = dart
        self.capture_scans = capture_scans
        self.capture_step = capture_step

    def _observe(self, tick, active, traffic):
        observations = super()._observe(tick, active, traffic)
        if self.capture_scans is not None and tick % self.scan_period == 0:
            self.capture_scans(
                {agent.agent_id: agent.scan.clean for agent in active},
                {agent.agent_id: agent.vehicle.state for agent in traffic},
                {agent.agent_id: self.world.rank(agent.spec.entry) for agent in traffic},
            )
        return observations

    def _command(self, tick, agent, obs, snapshot, leader):
        clean = super()._command(tick, agent, obs, snapshot, leader)
        if self.dart is None:
            return clean
        target, applied = self.dart.commands(tick, agent.agent_id, clean)
        if self.capture_step is not None:
            self.capture_step(tick, agent.agent_id, agent.vehicle.state, obs, target)
        return applied


class _TopologyCollection(TopologySimulation):
    """Retain CCR-07 dynamics and insert recording before applying commands."""

    def __init__(self, scenario, dart, capture_scans, capture_step):
        super().__init__(scenario)
        self.dart = dart
        self.capture_scans = capture_scans
        self.capture_step = capture_step

    def _advance(self, deadline: int, *, stop_on_rejection: bool) -> PhysicalOutcome:
        # Keep the frozen tick order, including sensing after arbitration and before actuation.
        while self.tick < round(deadline / self.dt):
            traffic = [agent for agent in self.agents.values() if agent.status != Status.SUCCESS]
            active = [agent for agent in traffic if agent.status == Status.ACTIVE]
            if not active:
                break
            started = {agent.agent_id for agent in active if self.tick * self.dt >= agent.spec.start_delay}
            snapshot, candidates = self._arbitrate(traffic, started)
            observations = self._observe(active, traffic)
            if self.admission_failure is None:
                self.admission_failure = check_admission(self.tick, candidates, self.scans)
                if len(candidates) > 4 and self.admission_failure is None:
                    raise RuntimeError("Held three-slot admission failed to reject more than four grant candidates")
            if stop_on_rejection and self.admission_failure is not None:
                break
            if self.capture_scans is not None and self.tick % self.scan_period == 0:
                self.capture_scans(
                    {agent.agent_id: self.scans[agent.agent_id].clean for agent in active},
                    {agent.agent_id: agent.vehicle.state for agent in traffic},
                    {agent.agent_id: self.world.rank(agent.spec.entry) for agent in traffic},
                )
            leaders = _lane_leaders(traffic, self.world)
            lease = snapshot.zones[ZONE].lease
            commands = {}
            for agent in active:
                agent_id = agent.agent_id
                applied = STOP
                if agent_id in started:
                    clean = expert_command(
                        agent.vehicle, agent.route, self.world,
                        lease=lease if lease is not None and lease.agent == agent_id else None,
                        arbiter=snapshot, leader=leaders.get(agent_id),
                    )
                    applied = clean
                    if self.dart is not None:
                        target, applied = self.dart.commands(self.tick, agent_id, clean)
                        if self.capture_step is not None:
                            self.capture_step(self.tick, agent_id, agent.vehicle.state, observations[agent_id], target)
                commands[agent_id] = applied
            for agent in active:
                agent.previous_pose = agent.pose
                agent.vehicle.step(*commands[agent.agent_id])
            self._finish_tick(active, traffic)
            self.tick += 1
            remaining = [agent for agent in active if agent.status == Status.ACTIVE]
            if remaining and all(agent.vehicle.state.v_act < self.world.vehicle.v_eps for agent in remaining):
                self.stationary_ticks += 1
            else:
                self.stationary_ticks = 0
            if self.stationary_ticks == self.deadlock_ticks:
                for agent in remaining:
                    agent.status = Status.DEADLOCK
                break
        statuses = {agent.status for agent in self.agents.values()}
        success = statuses == {Status.SUCCESS}
        return PhysicalOutcome(success, self.first_contact is not None, Status.DEADLOCK in statuses,
                               Status.ACTIVE in statuses and self.tick == round(deadline / self.dt),
                               self.tick * self.dt if success else None, self.first_contact)


def _initial_digest(simulation) -> str:
    payload = {
        "scenario": asdict(simulation.scenario),
        "vehicles": [
            (agent_id, asdict(agent.vehicle.state), agent.vehicle.k_v, agent.vehicle.b_delta)
            for agent_id, agent in simulation.agents.items()
        ],
    }
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def run_expert(scenario: Scenario | TopologyScenario, *, dart: bool = False,
               capture_scans: CaptureScans | None = None, capture_step: CaptureStep | None = None) -> Rollout:
    """Run a fresh expert, optionally recording a perturbed rollout."""
    noise = DartNoise(scenario.episode_seed, (agent.agent_id for agent in scenario.agents)) if dart else None
    if isinstance(scenario, Scenario):
        simulation = _World1Collection(scenario, noise, capture_scans, capture_step)
        digest = _initial_digest(simulation)
        result = simulation.run(stop_on_rejection=False)
        outcome = PhysicalOutcome(
            result.success, result.first_contact is not None, result.deadlock,
            Status.TIMEOUT in result.outcomes.values(),
            len(result.ticks) * simulation.dt if result.success else None, result.first_contact,
        )
        return Rollout(outcome, result.admission_failure, digest, primary_deadline("topo_4way", len(scenario.agents)))

    simulation = _TopologyCollection(scenario, noise, capture_scans, capture_step)
    digest = _initial_digest(simulation)
    five_way = scenario.topology == "topo_5way"
    result = simulation.run(diagnose=five_way)
    n_agents = len(scenario.agents)
    return Rollout(result.primary, result.admission_failure, digest, primary_deadline(scenario.topology, n_agents),
                   result.short_deadline, 30 + 9 * n_agents if five_way else None)
