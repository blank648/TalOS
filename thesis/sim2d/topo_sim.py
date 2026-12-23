"""CCR-07 expert rollouts and held-scan admission at grant decisions."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from itertools import combinations, pairwise
from math import hypot

import numpy as np
from numpy.random import SeedSequence, default_rng
import talos_py
import yaml

from .arbiter import ArbiterSnapshot, NominalArbiter, Phase
from .collision import OBB, obb_intersects_obb, obb_intersects_segment
from .params import CONFIG_DIR
from .sim import AdmissionFailure, ContactKind, Status
from .topo_adapter import TopologyObservation, TopologyScan
from .topo_expert import GeometricPriority, LaneAgent, expert_command
from .topo_geometry import Arm, TopologyRoute, TopologyWorld, lidar_settings, topology_world
from .topo_scenarios import TopologyAgent, TopologyScenario
from .vehicle import Command, Vehicle, VehicleState
from .world import Pose, _dot, _left

ZONE = "Z1"
STOP = Command(0.0, 0.0)


@cache
def _sim_settings() -> dict:
    return yaml.safe_load((CONFIG_DIR / "sim.yaml").read_text(encoding="utf-8"))


def primary_deadline(topology: str, n_agents: int) -> int:
    return 30 + (15 if topology == "topo_5way" else 9) * n_agents


def diagnostic_deadline(topology: str, n_agents: int) -> int:
    return 30 + (9 if topology == "topo_5way" else 15) * n_agents


def check_admission(
    tick: int, candidates: Sequence[int], scans: Mapping[int, TopologyScan],
) -> AdmissionFailure | None:
    """Use the scan held at the decision tick, including the adapter's ordered V2V IDs."""
    for agent_id in candidates:
        scan = scans[agent_id]
        missing = tuple(other for other in candidates if other != agent_id and other not in scan.neighbor_ids)
        if missing or not scan.landmark_visible:
            return AdmissionFailure(tick, agent_id, scan.landmark_visible, missing)
    return None


@dataclass(frozen=True, slots=True)
class PhysicalOutcome:
    physical_success: bool
    collision: bool
    deadlock: bool
    timeout: bool
    finish_time: float | None
    first_contact: ContactKind | None


@dataclass(frozen=True, slots=True)
class TopologyEpisode:
    primary: PhysicalOutcome
    admission_failure: AdmissionFailure | None
    continuation: PhysicalOutcome | None = None
    short_deadline: PhysicalOutcome | None = None

    @property
    def admitted(self) -> bool:
        return self.admission_failure is None


@dataclass(slots=True)
class _Agent:
    spec: TopologyAgent
    route: TopologyRoute
    goal: Pose
    vehicle: Vehicle
    previous_pose: Pose
    status: Status = Status.ACTIVE
    cleared_z1: bool = False

    @property
    def agent_id(self) -> int:
        return self.spec.agent_id

    @property
    def pose(self) -> Pose:
        state = self.vehicle.state
        return Pose(state.x, state.y, state.theta)


def _lane_leaders(traffic: list[_Agent], world: TopologyWorld) -> dict[int, VehicleState]:
    lanes: dict[tuple[Arm, bool], list[tuple[float, int, VehicleState]]] = {}
    for agent in traffic:
        point = agent.pose[:2]
        for arm, inbound in ((agent.route.entry, True), (agent.route.exit, False)):
            normal = world.normals[arm]
            along = _dot(point, normal)
            if along < world.b:
                continue
            side = _dot(point, _left(normal)) * (1 if inbound else -1)
            if 0 < side <= world.w:
                lane = lanes.setdefault((arm, inbound), [])
                lane.append((-along if inbound else along, agent.agent_id, agent.vehicle.state))
                break
    return {follower: leader for lane in lanes.values()
            for (_, follower, _), (_, _, leader) in pairwise(sorted(lane))}


def _crossed_goal(agent: _Agent, world: TopologyWorld) -> bool:
    normal = world.normals[agent.route.exit]
    x0, y0, _ = agent.previous_pose
    x1, y1, _ = agent.pose
    before = _dot((x0 - agent.goal.x, y0 - agent.goal.y), normal)
    after = _dot((x1 - agent.goal.x, y1 - agent.goal.y), normal)
    if not before < 0 <= after:
        return False
    fraction = -before / (after - before)
    crossing = x0 + fraction * (x1 - x0), y0 + fraction * (y1 - y0)
    return abs(_dot(crossing, _left(normal))) <= world.w


class TopologySimulation:
    """Maintain one continuous simulation state through the primary and diagnostic deadlines."""

    def __init__(self, scenario: TopologyScenario) -> None:
        self.scenario = scenario
        self.world = topology_world(scenario.topology, scenario.variant)
        self.adapter = TopologyObservation(self.world)
        self.arbiter = NominalArbiter()
        self.priority = GeometricPriority(self.world)
        self.dt = self.world.vehicle.dt
        sim = _sim_settings()
        self.scan_period = sim["tick_hz"] // lidar_settings()["rate_hz"]
        self.deadlock_ticks = round(sim["deadlock_timeout"] / self.dt)
        self.tick = self.stationary_ticks = 0
        self.first_contact: ContactKind | None = None
        self.admission_failure: AdmissionFailure | None = None
        self.scans: dict[int, TopologyScan] = {}
        specs = sorted(scenario.agents, key=lambda spec: spec.agent_id)
        if not specs or len({spec.agent_id for spec in specs}) != len(specs):
            raise ValueError("a scenario needs at least one agent and unique IDs")
        scan_seed, *vehicle_seeds = SeedSequence(scenario.episode_seed).spawn(1 + len(specs))
        self.scan_rng = default_rng(scan_seed)
        self.agents = {}
        for spec, seed in zip(specs, vehicle_seeds, strict=True):
            pose = spec.start_pose(self.world)
            route = self.world.routes[spec.entry, spec.exit]
            vehicle = Vehicle(self.world.vehicle, VehicleState(*pose), sigma=scenario.sigma_drift, rng=default_rng(seed))
            self.agents[spec.agent_id] = _Agent(spec, route, route.pose_at(route.length), vehicle, pose)
        radius = hypot(*self.world.vehicle.footprint) / 2 + 1e-12
        self.wall_bounds = tuple((min(x1, x2) - radius, max(x1, x2) + radius,
                                  min(y1, y2) - radius, max(y1, y2) + radius)
                                 for x1, y1, x2, y2 in self.world.static_segments)

    def _arbitrate(self, traffic: list[_Agent], started: set[int]) -> tuple[ArbiterSnapshot, tuple[int, ...]]:
        self.arbiter.advance_to(self.tick)
        snapshot = self.arbiter.snapshot()
        zone = snapshot.zones[ZONE]
        if zone.phase == Phase.OCCUPIED:
            holder = self.agents[zone.holder]
            if self.world.exited_z1(holder.previous_pose, holder.pose):
                ack = self.arbiter.observe_exit(zone.lease)
                if ack is not None and self.arbiter.deliver(ack):
                    holder.cleared_z1 = True
                    snapshot = self.arbiter.snapshot()

        lane_agents = [LaneAgent(agent.agent_id, agent.spec.entry, agent.pose) for agent in traffic if not agent.cleared_z1]
        heads = tuple(head.agent for head in self.priority.heads_in_approach(lane_agents) if head.agent in started)
        for agent_id in heads:
            if agent_id != snapshot.zones[ZONE].holder and agent_id not in snapshot.pending:
                self.arbiter.request(agent_id, ZONE)
        snapshot = self.arbiter.snapshot()
        candidates = ()
        if snapshot.zones[ZONE].phase == Phase.FREE:
            # Eligible heads are already in priority order, and each now has a request.
            if heads and self.arbiter.try_grant(heads[0]) is not None:
                candidates = heads
                snapshot = self.arbiter.snapshot()
        zone = snapshot.zones[ZONE]
        if zone.phase == Phase.RESERVED and zone.holder in started:
            holder = self.agents[zone.holder]
            gap = self.world.front_to_stop_line(holder.spec.entry, holder.pose)
            if gap <= holder.vehicle.state.v_act * self.dt + 1e-3 and self.arbiter.try_cross(zone.lease):
                snapshot = self.arbiter.snapshot()
        return snapshot, candidates

    def _observe(self, active: list[_Agent], traffic: list[_Agent]) -> dict[int, np.ndarray]:
        scan_due = self.tick % self.scan_period == 0
        if scan_due:
            v2v = {agent.agent_id: talos_py.Agent(agent.agent_id, agent.pose, agent.vehicle.state.v_act) for agent in traffic}
            boxes = self._footprints(traffic)
        observations = {}
        for agent in active:
            agent_id = agent.agent_id
            proprio = (*agent.vehicle.measure_ego(), *agent.vehicle.state.u_prev)
            if scan_due:
                self.scans[agent_id] = self.adapter.scan(
                    self.tick, agent.pose, v2v[agent_id], [v for i, v in v2v.items() if i != agent_id],
                    [box for i, box in boxes.items() if i != agent_id], agent.goal, proprio, self.scan_rng,
                )
            obs = np.empty(56, dtype=np.float64)
            obs[:5], obs[5:] = proprio, self.scans[agent_id].geometry
            obs.setflags(write=False)
            observations[agent_id] = obs
        return observations

    def _footprints(self, traffic: list[_Agent]) -> dict[int, OBB]:
        return {agent.agent_id: OBB(*agent.vehicle.chassis_pose(), *self.world.vehicle.footprint) for agent in traffic}

    def _finish_tick(self, active: list[_Agent], traffic: list[_Agent]) -> None:
        boxes = self._footprints(traffic)
        collided = set()
        for agent in active:
            box = boxes[agent.agent_id]
            for segment, (lx, hx, ly, hy) in zip(self.world.static_segments, self.wall_bounds, strict=True):
                if lx <= box.cx <= hx and ly <= box.cy <= hy and obb_intersects_segment(box, segment):
                    collided.add(agent.agent_id)
                    break
        wall_contact = bool(collided)
        robot_contact = False
        for (first, box_a), (second, box_b) in combinations(boxes.items(), 2):
            if obb_intersects_obb(box_a, box_b):
                collided.update((first, second))
                robot_contact = True
        if self.first_contact is None:
            if wall_contact:
                self.first_contact = "simultaneous" if robot_contact else "wall"
            elif robot_contact:
                self.first_contact = "robot_robot"
        for agent in active:
            if agent.agent_id in collided:
                agent.status = Status.COLLIDED
                state = agent.vehicle.state
                agent.vehicle.state = VehicleState(state.x, state.y, state.theta, 0.0, state.u_prev)
                agent.vehicle.omega = 0.0
            elif _crossed_goal(agent, self.world):
                agent.status = Status.SUCCESS

    def _advance(self, deadline: int, *, stop_on_rejection: bool) -> PhysicalOutcome:
        while self.tick < round(deadline / self.dt):
            traffic = [agent for agent in self.agents.values() if agent.status != Status.SUCCESS]
            active = [agent for agent in traffic if agent.status == Status.ACTIVE]
            if not active:
                break
            started = {agent.agent_id for agent in active if self.tick * self.dt >= agent.spec.start_delay}
            snapshot, candidates = self._arbitrate(traffic, started)
            self._observe(active, traffic)
            if self.admission_failure is None:
                self.admission_failure = check_admission(self.tick, candidates, self.scans)
            if stop_on_rejection and self.admission_failure is not None:
                break
            leaders = _lane_leaders(traffic, self.world)
            lease = snapshot.zones[ZONE].lease
            commands = {
                agent.agent_id: expert_command(
                    agent.vehicle, agent.route, self.world,
                    lease=lease if lease is not None and lease.agent == agent.agent_id else None,
                    arbiter=snapshot, leader=leaders.get(agent.agent_id),
                ) if agent.agent_id in started else STOP for agent in active
            }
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

    def run(self, *, diagnose: bool = False, stop_on_rejection: bool = False) -> TopologyEpisode:
        topology, n_agents = self.scenario.topology, len(self.agents)
        deadline = primary_deadline(topology, n_agents)
        diagnostic = diagnostic_deadline(topology, n_agents)
        short_deadline = None
        if diagnose and diagnostic < deadline:
            short_deadline = self._advance(diagnostic, stop_on_rejection=stop_on_rejection)
            if stop_on_rejection and self.admission_failure is not None:
                return TopologyEpisode(short_deadline, self.admission_failure, short_deadline=short_deadline)
        primary = self._advance(deadline, stop_on_rejection=stop_on_rejection)
        failure = self.admission_failure
        continuation = None
        if diagnose and diagnostic > deadline and primary.timeout and failure is None:
            continuation = self._advance(diagnostic, stop_on_rejection=False)
        return TopologyEpisode(primary, failure, continuation, short_deadline)
