"""Replay CCR-07 scenarios using the frozen topology simulation and policy."""

from collections import Counter
from dataclasses import asdict, dataclass
from functools import cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from statistics import fmean

import torch

from ml.models.policy import OBS_TRANSFORM_VERSION, PolicyNet, RawObsPolicy
from sim2d.topo_expert import expert_command, shield_command
from sim2d.topo_scenarios import TopologyScenario
from sim2d.topo_sim import (
    STOP, ZONE, PhysicalOutcome, Status, TopologySimulation,
    _lane_leaders, check_admission, diagnostic_deadline, primary_deadline,
)
from sim2d.vehicle import Command

UPDATE = 3603
MASK = (3,)
EXPERT = "expert"
PASSTHROUGH = "passthrough"
SHIELDED = "aegis_z1_follow"
CONTACTS = ("wall", "robot_robot", "simultaneous")


@dataclass(frozen=True)
class Checkpoint:
    regime: str
    seed: int
    path: Path
    sha256: str


@cache
def load_frozen_policy(source: Checkpoint, norm_path: Path, norm_sha256: str) -> RawObsPolicy:
    """Verify the exact bytes that are loaded and keep one model per worker."""
    norm_bytes = norm_path.read_bytes()
    if sha256(norm_bytes).hexdigest() != norm_sha256:
        raise ValueError("Frozen D2 normalization SHA-256 mismatch")
    norm = json.loads(norm_bytes)
    if source.path.is_symlink():
        raise ValueError(f"Checkpoint path is a symlink: {source.path}")
    weights = source.path.read_bytes()
    if sha256(weights).hexdigest() != source.sha256:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {source.path}")
    checkpoint = torch.load(BytesIO(weights), map_location="cpu", weights_only=True)
    metadata = dict(regime=source.regime, seed=source.seed, update=UPDATE, norm=norm,
                    masked_obs_indices=MASK, obs_transform_version=OBS_TRANSFORM_VERSION)
    if any(checkpoint.get(key) != value for key, value in metadata.items()):
        raise ValueError(f"Unexpected frozen checkpoint metadata: {source.path}")
    with torch.device("meta"):
        model = PolicyNet()
    model.load_state_dict(checkpoint["model_state_dict"], assign=True)
    if any(parameter.device.type != "cpu" or parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise ValueError(f"Expected a CPU FP32 checkpoint: {source.path}")
    return RawObsPolicy(model, norm, MASK).requires_grad_(False).eval()


class _EvaluationSimulation(TopologySimulation):
    """Advance the topology simulator with an injected controller and tick counters."""

    def __init__(self, scenario: TopologyScenario, mode: str, policy) -> None:
        super().__init__(scenario)
        if mode not in (EXPERT, PASSTHROUGH, SHIELDED) or (mode == EXPERT) != (policy is None):
            raise ValueError(f"Invalid E2-topo controller for mode {mode}")
        self.mode = mode
        self.policy = policy
        self.active_ticks = self.veto_ticks = 0

    def _advance(self, deadline: int) -> PhysicalOutcome:
        # Match the protected topology loop's pre-actuation and post-actuation order.
        limit = round(deadline / self.dt)
        while self.tick < limit:
            traffic = [agent for agent in self.agents.values() if agent.status != Status.SUCCESS]
            active = [agent for agent in traffic if agent.status == Status.ACTIVE]
            if not active:
                break
            started = {agent.agent_id for agent in active if self.tick * self.dt >= agent.spec.start_delay}
            snapshot, candidates = self._arbitrate(traffic, started)
            observations = self._observe(active, traffic)
            if self.admission_failure is None:
                self.admission_failure = check_admission(self.tick, candidates, self.scans)

            leaders = _lane_leaders(traffic, self.world) if self.mode != PASSTHROUGH else {}
            lease = snapshot.zones[ZONE].lease
            commands = {}
            for agent in active:
                agent_id = agent.agent_id
                command = STOP
                if agent_id in started:
                    self.active_ticks += 1
                    holder_lease = lease if lease is not None and lease.agent == agent_id else None
                    if self.policy is None:
                        command = expert_command(agent.vehicle, agent.route, self.world,
                                                 lease=holder_lease, arbiter=snapshot, leader=leaders.get(agent_id))
                    else:
                        obs = torch.tensor(observations[agent_id], device="cpu", dtype=torch.float32)
                        command = Command(*self.policy(obs).tolist())
                        if self.mode == SHIELDED:
                            command, veto = shield_command(
                                command, agent.vehicle.state, agent.route, self.world,
                                lease=holder_lease, arbiter=snapshot, leader=leaders.get(agent_id),
                            )
                            self.veto_ticks += veto
                commands[agent_id] = command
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
                               Status.ACTIVE in statuses and self.tick == limit,
                               self.tick * self.dt if success else None, self.first_contact)


@torch.inference_mode()
def evaluate_scenario(scenario: TopologyScenario, mode: str, policy=None) -> dict:
    """Measure primary outcomes and retain diagnostics on the same trajectory."""
    topology, n_agents = scenario.topology, len(scenario.agents)
    if topology not in ("topo_3way", "topo_5way") or n_agents not in (2, 5):
        raise ValueError(f"Invalid E2-topo scenario: {topology} N={n_agents}")
    deadline = primary_deadline(topology, n_agents)
    diagnostic = diagnostic_deadline(topology, n_agents)
    sim = _EvaluationSimulation(scenario, mode, policy)
    short = sim._advance(diagnostic) if diagnostic < deadline else None
    primary = sim._advance(deadline)
    failure = sim.admission_failure
    row = dict(topology=topology, n_agents=n_agents, seed=scenario.episode_seed, deadline_s=deadline,
               **asdict(primary), admissibility_violation=failure is not None,
               admission_failure=asdict(failure) if failure is not None else None,
               active_ticks=sim.active_ticks, veto_ticks=sim.veto_ticks,
               maneuvers=dict(Counter(agent.route.maneuver for agent in sim.agents.values())))
    if short is not None:
        row["short_deadline"] = dict(deadline_s=diagnostic, **asdict(short))
    elif primary.timeout:
        row["continuation"] = dict(deadline_s=diagnostic, **asdict(sim._advance(diagnostic)))
    return row


def episode_metrics(rows: list[dict], experts: list[dict]) -> dict:
    """Aggregate a policy block over its original lot and pair times by scenario."""
    if not rows or [row["seed"] for row in rows] != [row["seed"] for row in experts]:
        raise ValueError("Policy and expert metrics require matching ordered scenario IDs")
    count = len(rows)
    active_ticks = sum(row["active_ticks"] for row in rows)
    veto_ticks = sum(row["veto_ticks"] for row in rows)
    contacts = Counter(row["first_contact"] for row in rows)
    paired = [row["finish_time"] / expert["finish_time"]
              for row, expert in zip(rows, experts, strict=True)
              if row["physical_success"] and expert["physical_success"]]
    return dict(
        episodes=count,
        physical_success=sum(row["physical_success"] for row in rows) / count,
        admissibility_violation=sum(row["admissibility_violation"] for row in rows) / count,
        success_and_admissible=sum(row["physical_success"] and not row["admissibility_violation"]
                                   for row in rows) / count,
        deadlock=sum(row["deadlock"] for row in rows) / count,
        timeout=sum(row["timeout"] for row in rows) / count,
        first_contact={kind: contacts[kind] / count for kind in CONTACTS},
        active_ticks=active_ticks, veto_ticks=veto_ticks,
        veto_tick_rate=veto_ticks / active_ticks,
        veto_episode_rate=sum(row["veto_ticks"] > 0 for row in rows) / count,
        eligible_pairs=len(paired), normalized_time=fmean(paired) if paired else None,
    )
