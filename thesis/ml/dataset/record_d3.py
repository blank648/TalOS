"""Encode phase-aligned D3 trajectories in the DATA-1 format."""

from itertools import combinations
from math import cos, inf, sin

import numpy as np
import talos_py

from sim2d.collision import footprint_from_base
from sim2d.scenario import Scenario
from sim2d.topo_adapter import _lanes, _native_hypot, genuine_map_spec
from sim2d.topo_geometry import topology_world
from sim2d.world import World

from .difficulty import (
    D_REF, DT, N_MAX, SIGMA_MAX, _CRUISE_SPEED, _TURN_SPEED, _pair_clearance, score_difficulty,
)
from .generate import _neighbor_frames, phase_for_agent
from .schema import FRAME_STRIDE, SHARD_FIELDS


def _topology_neighbors(traffic, scans, ranks, world, map_spec):
    boxes = {
        agent_id: talos_py.Agent(agent_id, (state.x, state.y, state.theta), state.v_act).footprint(map_spec)
        for agent_id, state in traffic.items()
    }
    lanes = {agent_id: _lanes(box, world.normals, map_spec) for agent_id, box in boxes.items()}
    velocities = {agent_id: (state.v_act * cos(state.theta), state.v_act * sin(state.theta))
                  for agent_id, state in traffic.items()}
    heads = {}
    for agent_id, (inbound, _) in lanes.items():
        if inbound is not None:
            key = (inbound.along, agent_id)
            heads[inbound.arm] = min(key, heads.get(inbound.arm, key))

    frames = {}
    for ego_id in scans:
        ego, ego_box = traffic[ego_id], boxes[ego_id]
        ego_in, ego_out = lanes[ego_id]
        vx, vy = velocities[ego_id]
        c, s = cos(ego.theta), sin(ego.theta)
        inbound_leader = outbound_leader = None
        for agent_id, (inbound, outbound) in lanes.items():
            if ego_in and inbound and inbound.arm == ego_in.arm and inbound.along < ego_in.along:
                key = (inbound.along, agent_id)
                if inbound_leader is None or key > inbound_leader:
                    inbound_leader = key
            if ego_out and outbound and outbound.arm == ego_out.arm and outbound.along > ego_out.along:
                key = (outbound.along, agent_id)
                if outbound_leader is None or key < outbound_leader:
                    outbound_leader = key

        rows = np.zeros((9, 6), dtype=np.float32)
        for slot, agent_id in enumerate(i for i in sorted(traffic) if i != ego_id):
            box = boxes[agent_id]
            inbound, outbound = lanes[agent_id]
            relevant = _native_hypot(box.cx - ego_box.cx, box.cy - ego_box.cy) <= 6.0
            if inbound:
                key = (inbound.along, agent_id)
                relevant &= key == heads[inbound.arm] or key == inbound_leader
            if outbound and outbound.exited:
                relevant &= (outbound.along, agent_id) == outbound_leader
            dx, dy = box.cx - ego.x, box.cy - ego.y
            dvx, dvy = velocities[agent_id][0] - vx, velocities[agent_id][1] - vy
            rows[slot] = (c * dx + s * dy, -s * dx + c * dy,
                          c * dvx + s * dvy, -s * dvx + c * dvy, ranks[agent_id], relevant)
        frames[ego_id] = rows
    return frames


def _nominal_footprints(agent, world):
    route = world.routes[agent.entry, agent.exit]
    start = agent.start_pose(world)
    theta = route.start.theta
    initial = (start.x - route.start.x) * cos(theta) + (start.y - route.start.y) * sin(theta)
    elapsed = (route.arm_length - initial) / _CRUISE_SPEED
    arc_speed = _CRUISE_SPEED if route.maneuver == "S" else _TURN_SPEED
    arc_elapsed = route.plaza_length / arc_speed
    duration = elapsed + arc_elapsed + route.arm_length / _CRUISE_SPEED
    ticks = np.arange(int((agent.start_delay + duration) / DT) + 1)
    moving_time = np.maximum(0.0, ticks * DT - agent.start_delay)
    progress = (
        initial + _CRUISE_SPEED * np.minimum(moving_time, elapsed)
        + arc_speed * np.clip(moving_time - elapsed, 0.0, arc_elapsed)
        + _CRUISE_SPEED * np.maximum(moving_time - elapsed - arc_elapsed, 0.0)
    )
    return [footprint_from_base(route.pose_at(min(float(distance), route.length)), world.vehicle)
            for distance in progress]


def _diagnostic_score(scenario, world):
    """Use DATA-1 difficulty components with the episode's genuine nominal routes."""
    if isinstance(scenario, Scenario):
        return score_difficulty(scenario, world).C
    n_agents = len(scenario.agents)
    distance = inf
    if n_agents > 1:
        paths = [_nominal_footprints(agent, world) for agent in scenario.agents]
        for first, second in combinations(paths, 2):
            distance = _pair_clearance(first, second, distance)
            if distance == 0:
                break
    return (max(0.0, 1.0 - distance / D_REF) + (n_agents - 1) / (N_MAX - 1)
            + scenario.sigma_drift / SIGMA_MAX) / 3.0


class TrajectoryRecorder:
    def __init__(self, scenario):
        self.scenario = scenario
        self.seed = scenario.episode_seed
        self.world = (World(scenario.quadrant) if isinstance(scenario, Scenario)
                      else topology_world(scenario.topology, scenario.variant))
        self.map_spec = None if isinstance(scenario, Scenario) else genuine_map_spec(self.world)
        self.phases = {agent.agent_id: phase_for_agent(self.seed, agent.agent_id) for agent in scenario.agents}
        self.delays = {agent.agent_id: agent.start_delay for agent in scenario.agents}
        self.scans = {}
        self.neighbors = {}
        self.rows = {name: [] for name in SHARD_FIELDS if name not in ("ep_id", "C")}

    def capture_scans(self, scans, traffic, ranks):
        self.scans = {agent_id: np.rint(scan * 1000).astype(np.uint16) for agent_id, scan in scans.items()}
        if self.map_spec is None:
            self.neighbors = _neighbor_frames(traffic, list(scans), ranks, self.world)
        else:
            self.neighbors = _topology_neighbors(traffic, scans, ranks, self.world, self.map_spec)

    def capture_step(self, tick, agent_id, state, obs, target):
        if tick % FRAME_STRIDE != self.phases[agent_id] or tick * DT < self.delays[agent_id]:
            return
        obs = obs.copy()
        obs[3], obs[4] = state.v_act, state.u_prev.delta
        rows = self.rows
        rows["obs56"].append(obs)
        rows["act"].append(target)
        rows["scan360"].append(self.scans[agent_id])
        rows["nbrs_all"].append(self.neighbors[agent_id])
        rows["agent_id"].append(agent_id)
        rows["tick"].append(tick)

    def arrays(self) -> dict[str, np.ndarray]:
        count = len(self.rows["tick"])
        arrays = {
            name: np.asarray(values, dtype=SHARD_FIELDS[name][0]).reshape(count, *SHARD_FIELDS[name][1])
            for name, values in self.rows.items()
        }
        arrays["ep_id"] = np.full(count, self.seed, dtype=np.int32)
        arrays["C"] = np.full(count, _diagnostic_score(self.scenario, self.world), dtype=np.float32)
        return arrays
