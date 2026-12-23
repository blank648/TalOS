"""CCR-07 lane-aware V2V selection and native obs56 integration."""

from collections.abc import Sequence
from ctypes import CDLL, c_double
from dataclasses import dataclass
from math import cos, sin

import numpy as np
import talos_py

from .collision import OBB
from .topo_geometry import Arm, TOLERANCE, TopologyWorld, lidar_settings
from .world import OUTWARD, Pose, World, _dot, _left

# Match the native selector's std::hypot rounding at the inclusive V2V cutoff.
_native_hypot = CDLL(None).hypot
_native_hypot.argtypes = (c_double, c_double)
_native_hypot.restype = c_double


@dataclass(frozen=True, slots=True)
class _Lane:
    arm: Arm
    along: float
    exited: bool = False


def _lanes(box: talos_py.OBB2D, normals, map_spec: talos_py.MapSpec) -> tuple[_Lane | None, _Lane | None]:
    point, forward = (box.cx, box.cy), (cos(box.yaw), sin(box.yaw))
    inbound = outbound = None
    for arm, normal in normals.items():
        along = _dot(point, normal)
        if along < map_spec.b:
            continue
        left = _left(normal)
        side, cosine = _dot(point, left), _dot(forward, normal)
        if inbound is None and 0 <= side <= map_spec.w and -cosine > TOLERANCE:
            inbound = _Lane(arm, along)
        if outbound is None and -map_spec.w <= side <= 0 and cosine > TOLERANCE:
            extent = (box.length * cosine + box.width * abs(_dot(forward, left))) / 2
            outbound = _Lane(arm, along, along - extent > map_spec.b + TOLERANCE)
    return inbound, outbound


def select_neighbors_k(
    ego: talos_py.Agent, others: Sequence[talos_py.Agent], world: TopologyWorld | World,
    map_spec: talos_py.MapSpec | None = None,
) -> list[talos_py.Agent]:
    """Select up to three OBS-1 neighbors using the actual map's arm normals."""
    if map_spec is None:
        map_spec = genuine_map_spec(world)
    normals = world.normals if isinstance(world, TopologyWorld) else OUTWARD
    origin = ego.footprint(map_spec)
    ego_in, ego_out = _lanes(origin, normals, map_spec)
    heads = {} if ego_in is None else {ego_in.arm: (ego_in.along, ego.agent_id)}
    inbound_leader = outbound_leader = None
    candidates = []
    for agent in others:
        agent_id = agent.agent_id
        if agent_id == ego.agent_id:
            continue
        box = agent.footprint(map_spec)
        inbound, outbound = _lanes(box, normals, map_spec)
        if inbound is not None:
            key = (inbound.along, agent_id)
            head = heads.get(inbound.arm)
            if head is None or key < head:
                heads[inbound.arm] = key
            if ego_in is not None and inbound.arm == ego_in.arm and inbound.along < ego_in.along:
                if inbound_leader is None or key > inbound_leader:
                    inbound_leader = key
        if outbound is not None and ego_out is not None and outbound.arm == ego_out.arm and outbound.along > ego_out.along:
            key = (outbound.along, agent_id)
            if outbound_leader is None or key < outbound_leader:
                outbound_leader = key
        candidates.append((agent, box, inbound, outbound))

    selected = []
    for agent, box, inbound, outbound in candidates:
        agent_id = agent.agent_id
        distance = _native_hypot(box.cx - origin.cx, box.cy - origin.cy)
        if distance > 6.0:
            continue
        if inbound is not None:
            key = (inbound.along, agent_id)
            if key != heads[inbound.arm] and key != inbound_leader:
                continue
        if outbound is not None and outbound.exited and (outbound.along, agent_id) != outbound_leader:
            continue
        selected.append((distance, agent_id, agent))
    selected.sort(key=lambda row: row[:2])
    return [agent for _, _, agent in selected[:3]]


def genuine_map_spec(world: TopologyWorld | World) -> talos_py.MapSpec:
    return talos_py.MapSpec(world.b, world.w, world.vehicle.x_chassis_from_base, *world.vehicle.footprint)


@dataclass(frozen=True, slots=True)
class TopologyScan:
    tick: int
    clean: np.ndarray
    geometry: np.ndarray
    landmark_visible: bool
    neighbor_ids: tuple[int, ...]


def landmark_ray_count(clean: np.ndarray, landmark: np.ndarray, r_max: float) -> int:
    return int(np.count_nonzero((landmark < r_max) & (np.abs(clean - landmark) <= TOLERANCE)))


class TopologyObservation:
    def __init__(self, world: TopologyWorld | World) -> None:
        self.world = world
        self.map_spec = genuine_map_spec(world)
        self.use_sentinel = isinstance(world, TopologyWorld) and world.topology == "topo_5way"
        self.builder_map = talos_py.MapSpec(b=1e6) if self.use_sentinel else self.map_spec
        self.sigma_r = lidar_settings()["sigma_r"]

    def build(self, ego, others, goal, proprioception, phys, virt) -> tuple[np.ndarray, tuple[int, ...]]:
        selected = select_neighbors_k(ego, others, self.world, self.map_spec)
        ids = tuple(agent.agent_id for agent in selected)
        if self.use_sentinel:
            native = talos_py.select_neighbors(ego, selected, self.builder_map)
            assert ids == tuple(agent.agent_id for agent in native), "Five-way sentinel changed neighbor order"
        values = talos_py.build_obs56(ego, selected, self.builder_map, goal, proprioception,
                                     phys, virt, self.world.r_max).values
        return values, ids

    def scan(
        self, tick: int, pose: Pose, ego: talos_py.Agent, others: Sequence[talos_py.Agent],
        obstacles: Sequence[OBB], goal: Pose, proprioception: tuple[float, ...], rng: np.random.Generator,
    ) -> TopologyScan:
        world = self.world
        origin = world.laser_pose(pose)
        lo, hi = world.r_min, world.r_max
        phys = talos_py.raycast(origin, world.static_segments, [], lo, hi)
        virt = talos_py.raycast(origin, [], obstacles, lo, hi)
        clean = talos_py.compose_scan(phys, virt)
        landmark = talos_py.raycast(origin, world.landmark_segments, [], lo, hi)
        visible = landmark_ray_count(clean, landmark, hi) > 0
        noise = rng.normal(0.0, self.sigma_r, clean.shape)
        values, ids = self.build(ego, others, goal, proprioception,
                                 np.clip(phys + noise, lo, hi), np.clip(virt + noise, lo, hi))
        clean.setflags(write=False)
        return TopologyScan(tick, clean, values[5:], visible, ids)
