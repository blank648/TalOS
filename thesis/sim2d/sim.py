"""SIM-1 rollout, with synchronous arbitration and held OBS-1 geometry."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from hashlib import sha256
from itertools import combinations, pairwise
from struct import pack
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.random import SeedSequence, default_rng
from numpy.typing import NDArray
import talos_py
import yaml

from .arbiter import ArbiterSnapshot, Lease, NominalArbiter, Phase
from .collision import OBB, footprint_from_base, obb_intersects_obb, obb_intersects_segment
from .expert import expert_command
from .params import CONFIG_DIR
from .priority import GeometricPriority, LaneAgent
from .scenario import AgentScenario, Scenario, sample_scenario, seed_for_split, seed_ranges
from .vehicle import Command, Vehicle, VehicleState
from .world import OUTWARD, Pose, Route, World

if TYPE_CHECKING:
    from .e3_adapter import _E3Adapter


_ZONE = "Z1"
_STOP = Command(0.0, 0.0)


class Status(StrEnum):
    ACTIVE = "active"
    SUCCESS = "success"
    COLLIDED = "collided"
    DEADLOCK = "deadlock"
    TIMEOUT = "timeout"


@dataclass(frozen=True, slots=True)
class PolicyContext:
    tick: int
    agent_id: int
    route: Route
    world: World
    lease: Lease | None
    arbiter: ArbiterSnapshot
    leader: VehicleState | None


PolicyFn = Callable[[VehicleState, NDArray[np.float64], PolicyContext], tuple[float, float]]
ContactKind = Literal["wall", "robot_robot", "simultaneous"]


@dataclass(frozen=True, slots=True)
class AgentStep:
    agent_id: int
    state: VehicleState
    obs56: NDArray[np.float64]
    scan360: NDArray[np.float64]  # Clean, composed scan held from scan_tick.
    scan_tick: int
    next_state: VehicleState
    status: Status

    @property
    def u_app(self) -> Command:
        return self.next_state.u_prev


@dataclass(frozen=True, slots=True)
class Tick:
    tick: int
    arbiter: ArbiterSnapshot
    agents: tuple[AgentStep, ...]


@dataclass(frozen=True, slots=True)
class AdmissionFailure:
    tick: int
    agent_id: int
    landmark_visible: bool
    missing_heads: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    scenario: Scenario
    ticks: tuple[Tick, ...]
    outcomes: dict[int, Status]
    admission_failure: AdmissionFailure | None
    rejections: int = 0
    first_contact: ContactKind | None = None

    @property
    def admitted(self) -> bool:
        return self.admission_failure is None

    @property
    def success(self) -> bool:
        return all(status == Status.SUCCESS for status in self.outcomes.values())

    @property
    def deadlock(self) -> bool:
        return Status.DEADLOCK in self.outcomes.values()

    def trajectory_sha256(self) -> str:
        """Hash each agent's before/after dynamics states and applied commands."""
        digest = sha256()
        for frame in self.ticks:
            digest.update(pack("<QQ", frame.tick, len(frame.agents)))
            for step in frame.agents:
                digest.update(pack("<q", step.agent_id))
                for state in (step.state, step.next_state):
                    digest.update(pack("<6d", state.x, state.y, state.theta, state.v_act, *state.u_prev))
        return digest.hexdigest()


@dataclass(slots=True)
class _Scan:
    tick: int
    clean: NDArray[np.float64]
    geometry: NDArray[np.float64]
    landmark_visible: bool
    neighbor_ids: frozenset[int]


@dataclass(slots=True)
class _Agent:
    spec: AgentScenario
    route: Route
    goal: Pose
    vehicle: Vehicle
    previous_pose: Pose
    status: Status = Status.ACTIVE
    cleared_z1: bool = False
    scan: _Scan | None = None

    @property
    def pose(self) -> Pose:
        state = self.vehicle.state
        return Pose(state.x, state.y, state.theta)

    @property
    def agent_id(self) -> int:
        return self.spec.agent_id


def _lane_position(agent: _Agent, world: World) -> tuple[tuple[str, bool], float] | None:
    """Return the lane and forward progress of a vehicle on an arm."""
    x, y, _ = agent.pose
    for arm, inbound in ((agent.route.entry, True), (agent.route.exit, False)):
        dx, dy = OUTWARD[arm]
        along = x * dx + y * dy
        lateral = y * dx - x * dy
        side = lateral if inbound else -lateral
        if along >= world.b and 0 < side <= world.w:
            return (arm, inbound), -along if inbound else along
    return None


def _leaders(traffic: list[_Agent], world: World) -> dict[int, VehicleState]:
    lanes: dict[tuple[str, bool], list[tuple[float, int, VehicleState]]] = {}
    for agent in traffic:
        position = _lane_position(agent, world)
        if position is not None:
            lane, progress = position
            lanes.setdefault(lane, []).append((progress, agent.agent_id, agent.vehicle.state))
    return {
        follower: leader
        for lane in lanes.values()
        for (_, follower, _), (_, _, leader) in pairwise(sorted(lane))
    }


def _footprints(traffic: list[_Agent], world: World) -> dict[int, OBB]:
    return {agent.agent_id: footprint_from_base(agent.pose, world.vehicle) for agent in traffic}


def _crossed_exit_line(agent: _Agent, world: World) -> bool:
    dx, dy = OUTWARD[agent.route.exit]
    x0, y0, _ = agent.previous_pose
    x1, y1, _ = agent.pose
    before = (x0 - agent.goal.x) * dx + (y0 - agent.goal.y) * dy
    after = (x1 - agent.goal.x) * dx + (y1 - agent.goal.y) * dy
    if not before < 0.0 <= after:
        return False
    fraction = -before / (after - before)
    x = x0 + fraction * (x1 - x0)
    y = y0 + fraction * (y1 - y0)
    return abs(y * dx - x * dy) <= world.w


class _Simulation:
    def __init__(
        self, scenario: Scenario, policy_fn: PolicyFn | None, *, e3_adapter: "_E3Adapter | None" = None,
    ) -> None:
        self.scenario, self.policy_fn = scenario, policy_fn
        self._e3_adapter = e3_adapter
        self.world = World(scenario.quadrant)
        self.arbiter = NominalArbiter()
        self.priority = GeometricPriority(self.world)
        self.dt = self.world.vehicle.dt

        sim = yaml.safe_load((CONFIG_DIR / "sim.yaml").read_text(encoding="utf-8"))
        lidar = yaml.safe_load((CONFIG_DIR / "lidar.yaml").read_text(encoding="utf-8"))
        self.scan_period = sim["tick_hz"] // lidar["rate_hz"]
        self.sigma_r = lidar["sigma_r"]
        self.max_ticks = round((sim["T_max_base"] + sim["T_max_per_agent"] * len(scenario.agents)) / self.dt)
        self.deadlock_ticks = round(sim["deadlock_timeout"] / self.dt)
        self.map_spec = talos_py.MapSpec(
            self.world.b, self.world.w, self.world.vehicle.x_chassis_from_base,
            *self.world.vehicle.footprint,
        )

        specs = sorted(scenario.agents, key=lambda agent: agent.agent_id)
        if not specs or len({spec.agent_id for spec in specs}) != len(specs):
            raise ValueError("a scenario needs at least one agent and unique IDs")
        scan_seed, *vehicle_seeds = SeedSequence(scenario.episode_seed).spawn(1 + len(specs))
        self.scan_rng = default_rng(scan_seed)
        self.agents = {}
        for spec, seed in zip(specs, vehicle_seeds):
            pose = spec.start_pose(self.world)
            route = self.world.routes[spec.entry, spec.maneuver]
            vehicle = Vehicle(
                self.world.vehicle, VehicleState(*pose), sigma=scenario.sigma_drift,
                rng=default_rng(seed),
            )
            self.agents[spec.agent_id] = _Agent(spec, route, route.pose_at(route.length), vehicle, pose)

    def _arbitrate(
        self, tick: int, traffic: list[_Agent], started: set[int],
    ) -> tuple[ArbiterSnapshot, tuple[int, ...]]:
        self.arbiter.advance_to(tick)
        zone = self.arbiter.snapshot().zones[_ZONE]
        if zone.phase == Phase.OCCUPIED and zone.lease is not None:
            holder = self.agents[zone.lease.agent]
            if self.world.exited_z1(holder.previous_pose, holder.pose):
                ack = self.arbiter.observe_exit(zone.lease)
                if ack is not None and self.arbiter.deliver(ack):
                    holder.cleared_z1 = True

        lane_agents = [LaneAgent(agent.agent_id, agent.spec.entry, agent.pose) for agent in traffic
                       if not agent.cleared_z1]
        heads = tuple(head.agent for head in self.priority.heads_in_approach(lane_agents)
                      if head.agent in started)
        snapshot = self.arbiter.snapshot()
        for agent_id in heads:
            if agent_id != snapshot.zones[_ZONE].holder and agent_id not in snapshot.pending:
                self.arbiter.request(agent_id, _ZONE)

        candidates = ()
        snapshot = self.arbiter.snapshot()
        if snapshot.zones[_ZONE].phase == Phase.FREE:
            pending = {agent_id: snapshot.pending[agent_id] for agent_id in heads
                       if agent_id in snapshot.pending}
            winner = self.priority.select(lane_agents, pending)
            if winner is not None and self.arbiter.try_grant(winner) is not None:
                candidates = tuple(pending)

        zone = self.arbiter.snapshot().zones[_ZONE]
        lease = zone.lease
        if zone.phase == Phase.RESERVED and lease is not None and lease.agent in started:
            holder = self.agents[lease.agent]
            gap = self.world.front_to_stop_line(holder.spec.entry, holder.pose)
            if gap <= holder.vehicle.state.v_act * self.dt + 1e-3:
                self.arbiter.try_cross(lease)
        return self.arbiter.snapshot(), candidates

    def _scan_agent(
        self, tick: int, agent: _Agent, proprio: tuple[float, ...],
        v2v: dict[int, talos_py.Agent], boxes: dict[int, OBB],
    ) -> _Scan:
        world = self.world
        origin = world.laser_pose(agent.pose)
        ego = v2v[agent.agent_id]
        others = [other for agent_id, other in v2v.items() if agent_id != agent.agent_id]
        obstacles = [box for agent_id, box in boxes.items() if agent_id != agent.agent_id]
        phys = talos_py.raycast(origin, world.static_segments, [], world.r_min, world.r_max)
        virt = talos_py.raycast(origin, [], obstacles, world.r_min, world.r_max)
        clean = talos_py.compose_scan(phys, virt)
        landmark = talos_py.raycast(origin, world.landmark_segments, [], world.r_min, world.r_max)
        visible = bool(np.any((landmark < world.r_max) & np.isclose(clean, landmark, rtol=0, atol=1e-12)))
        neighbors = talos_py.select_neighbors(ego, others, self.map_spec)
        # The same noise on both inputs commutes with the builder's per-ray minimum.
        noise = self.scan_rng.normal(0.0, self.sigma_r, clean.shape)
        obs = talos_py.build_obs56(
            ego, others, self.map_spec, agent.goal, proprio,
            np.clip(phys + noise, world.r_min, world.r_max),
            np.clip(virt + noise, world.r_min, world.r_max), world.r_max,
        ).values
        clean.setflags(write=False)
        return _Scan(tick, clean, obs[5:], visible, frozenset(other.agent_id for other in neighbors))

    def _observe(self, tick: int, active: list[_Agent], traffic: list[_Agent]) -> dict[int, NDArray[np.float64]]:
        scan_due = tick % self.scan_period == 0
        if scan_due:
            v2v = {agent.agent_id: talos_py.Agent(agent.agent_id, agent.pose, agent.vehicle.state.v_act)
                   for agent in traffic}
            boxes = _footprints(traffic, self.world)
        observations = {}
        for agent in active:
            proprio = (*agent.vehicle.measure_ego(), *agent.vehicle.state.u_prev)
            if scan_due:
                agent.scan = self._scan_agent(tick, agent, proprio, v2v, boxes)
            obs = np.empty(56, dtype=np.float64)
            obs[:5] = proprio
            obs[5:] = agent.scan.geometry
            obs.setflags(write=False)
            observations[agent.agent_id] = obs
        if scan_due and self._e3_adapter is not None:
            self._e3_adapter.capture_scans(
                {agent.agent_id: agent.scan.clean for agent in active},
                {agent.agent_id: agent.vehicle.state for agent in traffic},
                {agent.agent_id: self.world.rank(agent.spec.entry) for agent in traffic},
                self.world,
            )
        return observations

    def _check_admission(self, tick: int, candidates: tuple[int, ...]) -> AdmissionFailure | None:
        for agent_id in candidates:
            scan = self.agents[agent_id].scan
            missing = tuple(other for other in candidates if other != agent_id and other not in scan.neighbor_ids)
            if not scan.landmark_visible or missing:
                return AdmissionFailure(tick, agent_id, scan.landmark_visible, missing)
        return None

    def _command(
        self, tick: int, agent: _Agent, obs: NDArray[np.float64],
        snapshot: ArbiterSnapshot, leader: VehicleState | None,
    ) -> tuple[float, float]:
        lease = snapshot.zones[_ZONE].lease
        if lease is not None and lease.agent != agent.agent_id:
            lease = None
        if self.policy_fn is None:
            return expert_command(agent.vehicle, agent.route, self.world,
                                  lease=lease, arbiter=snapshot, leader=leader)
        context = PolicyContext(tick, agent.agent_id, agent.route, self.world, lease, snapshot, leader)
        return self.policy_fn(agent.vehicle.state, obs, context)

    def _finish_tick(self, active: list[_Agent], traffic: list[_Agent]) -> ContactKind | None:
        boxes = _footprints(traffic, self.world)
        collided = {agent.agent_id for agent in active
                    if any(obb_intersects_segment(boxes[agent.agent_id], segment)
                           for segment in self.world.static_segments)}
        wall_contact = bool(collided)
        robot_contact = False
        for (first, box_a), (second, box_b) in combinations(boxes.items(), 2):
            if obb_intersects_obb(box_a, box_b):
                collided.update((first, second))
                robot_contact = True

        for agent in active:
            if agent.agent_id in collided:
                agent.status = Status.COLLIDED
                agent.vehicle.state = replace(agent.vehicle.state, v_act=0.0)
                agent.vehicle.omega = 0.0
            elif _crossed_exit_line(agent, self.world):
                agent.status = Status.SUCCESS

        if wall_contact:
            return "simultaneous" if robot_contact else "wall"
        return "robot_robot" if robot_contact else None

    def run(self, *, stop_on_rejection: bool) -> EpisodeResult:
        frames = []
        failure = None
        first_contact = None
        stationary_ticks = 0
        for tick in range(self.max_ticks):
            traffic = [agent for agent in self.agents.values() if agent.status != Status.SUCCESS]
            active = [agent for agent in traffic if agent.status == Status.ACTIVE]
            started = {agent.agent_id for agent in active if tick * self.dt >= agent.spec.start_delay}
            snapshot, candidates = self._arbitrate(tick, traffic, started)
            observations = self._observe(tick, active, traffic)
            # Grant and sensing use the same pre-actuation state on scan ticks.
            # On other ticks admission uses the scan and V2V slots currently held.
            violation = self._check_admission(tick, candidates)
            if failure is None:
                failure = violation
            if stop_on_rejection and failure is not None:
                break

            leaders = _leaders(traffic, self.world)
            states = {agent.agent_id: agent.vehicle.state for agent in active}
            commands = {
                agent.agent_id: self._command(tick, agent, observations[agent.agent_id],
                                              snapshot, leaders.get(agent.agent_id))
                if agent.agent_id in started else _STOP
                for agent in active
            }
            for agent in active:
                agent.previous_pose = agent.pose
                agent.vehicle.step(*commands[agent.agent_id])
            contact = self._finish_tick(active, traffic)
            if first_contact is None:
                first_contact = contact

            remaining = [agent for agent in active if agent.status == Status.ACTIVE]
            if remaining and all(agent.vehicle.state.v_act < self.world.vehicle.v_eps for agent in remaining):
                stationary_ticks += 1
            else:
                stationary_ticks = 0
            if stationary_ticks == self.deadlock_ticks:
                for agent in remaining:
                    agent.status = Status.DEADLOCK
            elif tick == self.max_ticks - 1:
                for agent in remaining:
                    agent.status = Status.TIMEOUT

            frames.append(Tick(tick, snapshot, tuple(
                AgentStep(agent.agent_id, states[agent.agent_id], observations[agent.agent_id],
                          agent.scan.clean, agent.scan.tick, agent.vehicle.state, agent.status)
                for agent in active
            )))
            if not remaining or stationary_ticks == self.deadlock_ticks:
                break

        return EpisodeResult(self.scenario, tuple(frames),
                             {agent.agent_id: agent.status for agent in self.agents.values()}, failure,
                             first_contact=first_contact)


def run_episode(scenario: Scenario, policy_fn: PolicyFn | None = None) -> EpisodeResult:
    """Roll out a full episode and report its physical outcomes and admission status.

    An injected policy gets (pre-step state, held obs56, context) and returns
    (v_cmd, delta_cmd). It is called from the agent's start tick until termination.
    """
    return _Simulation(scenario, policy_fn).run(stop_on_rejection=False)


class AdmissionExhausted(RuntimeError):
    def __init__(self, split: str, index: int, rejections: int) -> None:
        self.rejections = rejections
        super().__init__(f"{split}[{index}]: no admitted episode after {rejections} rejections")


def run_admitted_episode(
    n_agents: int, split: str, index: int, *, policy_fn: PolicyFn | None = None,
    max_attempts: int = 128,
) -> EpisodeResult:
    """Try consecutive seeds within a split. Advance index by rejections + 1 to resume."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    first = seed_for_split(split, index)
    stop = min(first + max_attempts, seed_ranges()[split].stop)
    for seed in range(first, stop):
        scenario = sample_scenario(seed, n_agents)
        result = _Simulation(scenario, policy_fn).run(stop_on_rejection=True)
        if result.admitted:
            return replace(result, rejections=seed - first)
    raise AdmissionExhausted(split, index, stop - first)
