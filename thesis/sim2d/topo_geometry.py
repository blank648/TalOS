"""Frozen CCR-07 topologies and their base-link routes."""

from dataclasses import dataclass
from functools import cache
from math import atan2, copysign, cos, hypot, inf, pi, remainder, sin, tan
from typing import TypeAlias

import yaml

from .params import CONFIG_DIR, load_vehicle_params
from .world import OUTWARD, Point, Pose, Segment, _dot, _left

Arm: TypeAlias = str | int
Variant: TypeAlias = str | int
TOLERANCE = 1e-12
ARMS = {"topo_3way": ("E", "S", "W"), "topo_5way": tuple(range(5))}
VARIANTS = {"topo_3way": ("NE", "SE", "SW"), "topo_5way": tuple(range(5))}
THREE_WAY_CENTERS = {"NE": (0.75, 0.75), "SE": (0.75, -0.75), "SW": (-0.75, -0.75)}


def _segments(vertices: tuple[Point, ...]) -> tuple[Segment, ...]:
    return tuple((*a, *b) for a, b in zip(vertices, vertices[1:] + vertices[:1]))


@dataclass(frozen=True, slots=True)
class TopologyRoute:
    entry: Arm
    exit: Arm
    start: Pose
    plaza_entry: Point
    plaza_exit: Point
    target: Point
    arm_length: float
    turn_radius: float
    sweep: float
    center: Point | None
    plaza_length: float

    @property
    def maneuver(self) -> str:
        return "L" if self.sweep > 0 else "R" if self.sweep < 0 else "S"

    @property
    def length(self) -> float:
        return 2 * self.arm_length + self.plaza_length

    def pose_at(self, distance: float) -> Pose:
        if not 0 <= distance <= self.length:
            raise ValueError("distance must lie on the route")
        theta = self.start.theta
        if distance == self.length:
            return Pose(*self.target, theta + self.sweep)
        if self.center is None or distance <= self.arm_length:
            return Pose(self.start.x + distance * cos(theta), self.start.y + distance * sin(theta), theta)
        along_plaza = distance - self.arm_length
        if along_plaza >= self.plaza_length:
            advance = along_plaza - self.plaza_length
            heading = theta + self.sweep
            return Pose(self.plaza_exit[0] + advance * cos(heading),
                        self.plaza_exit[1] + advance * sin(heading), heading)
        radius = copysign(self.turn_radius, self.sweep)
        heading = theta + along_plaza / radius
        return Pose(self.center[0] + radius * sin(heading), self.center[1] - radius * cos(heading), heading)


@cache
def lidar_settings() -> dict:
    return yaml.safe_load((CONFIG_DIR / "lidar.yaml").read_text(encoding="utf-8"))


class TopologyWorld:
    """Use genuine arm geometry for physics and sensing on both CCR-07 maps."""

    w = 0.50
    A = 3.00
    d_line = 0.2455
    d_app = 1.20
    front_offset = 0.2195
    half_width = 0.1115

    def __init__(self, topology: str, variant: Variant) -> None:
        if topology not in ARMS or variant not in VARIANTS[topology]:
            raise ValueError(f"Unknown topology or landmark variant: {topology}, {variant}")
        self.topology, self.variant = topology, variant
        self.arms = ARMS[topology]
        self.vehicle = load_vehicle_params()
        lidar = lidar_settings()
        self.r_min, self.r_max = lidar["r_min"], lidar["r_max"]
        extrinsics = lidar["T_base_to_laser"]
        self.laser_extrinsics = Pose(extrinsics["x_l"], extrinsics["y_l"], extrinsics["psi_l"])
        five_way = topology == "topo_5way"
        self.b = 2.00 if five_way else 1.40
        if five_way:
            headings = {arm: -2 * pi * arm / 5 for arm in self.arms}
            self.normals = {arm: (cos(angle), sin(angle)) for arm, angle in headings.items()}
            self.landmark_center = self.arm_point(variant, 1.38, 0.74)
            n = self.normals[variant]
            side = self.b * tan(pi / 5)
            radius = self.b / cos(pi / 5)
            self.z1 = tuple((radius * cos((2 * k + 1) * pi / 5), radius * sin((2 * k + 1) * pi / 5))
                            for k in range(5))
        else:
            self.normals = {arm: OUTWARD[arm] for arm in self.arms}
            self.landmark_center = THREE_WAY_CENTERS[variant]
            n = (1, 0)
            side = self.b
            self.z1 = ((-side, -side), (side, -side), (side, side), (-side, side))
        self._z1_axes = tuple(self._axis_bounds(a, b) for a, b in zip(self.z1, self.z1[1:] + self.z1[:1]))
        walls = []
        for arm in self.arms:
            for sign in (-1, 1):
                mouth = self.arm_point(arm, self.b, sign * self.w)
                terminal = self.arm_point(arm, self.b + self.A, sign * self.w)
                corner = self.arm_point(arm, self.b, sign * side)
                walls.extend(((*mouth, *terminal), (*mouth, *corner)))
        if not five_way:
            walls.append((-self.b, self.b, self.b, self.b))
        self.wall_segments = tuple(walls)
        cx, cy = self.landmark_center
        lx, ly = _left(n)
        corners = tuple((cx + 0.05 * (u * n[0] + v * lx), cy + 0.05 * (u * n[1] + v * ly))
                        for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)))
        self.landmark_segments = _segments(corners)
        self.static_segments = self.wall_segments + self.landmark_segments
        self.routes = {(entry, exit): self._route(entry, exit) for entry in self.arms
                       for exit in self.arms if entry != exit}

    def _axis_bounds(self, start: Point, end: Point) -> tuple[Point, float, float]:
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = hypot(dx, dy)
        axis = (-dy / length, dx / length)
        projections = [_dot(axis, vertex) for vertex in self.z1]
        return axis, min(projections), max(projections)

    def arm_point(self, arm: Arm, along: float, lateral: float) -> Point:
        nx, ny = self.normals[arm]
        return along * nx - lateral * ny, along * ny + lateral * nx

    def _route(self, entry: Arm, exit: Arm) -> TopologyRoute:
        nx, ny = self.normals[entry]
        ex, ey = self.normals[exit]
        heading = atan2(-ny, -nx)
        separation = remainder(atan2(ey, ex) - atan2(ny, nx), 2 * pi)
        h = self.w / 2
        p = self.arm_point(entry, self.b, h)
        q = self.arm_point(exit, self.b, -h)
        if abs(separation) == pi:
            center, radius, sweep, length = None, inf, 0.0, 2 * self.b
        else:
            shift = self.b * tan(separation / 2)
            center = self.arm_point(entry, self.b, shift)
            radius = abs(shift - h)
            sweep = separation - copysign(pi, separation)
            length = radius * abs(sweep)
        return TopologyRoute(entry, exit, Pose(*self.arm_point(entry, self.b + self.A, h), heading),
                             p, q, self.arm_point(exit, self.b + self.A, -h), self.A,
                             radius, sweep, center, length)

    def rank(self, arm: Arm) -> int:
        return 1 + (self.arms.index(arm) - VARIANTS[self.topology].index(self.variant)) % len(self.arms)

    def stop_pose(self, arm: Arm) -> Pose:
        nx, ny = self.normals[arm]
        return Pose(*self.arm_point(arm, self.b + self.d_line + self.front_offset, self.w / 2), atan2(-ny, -nx))

    def laser_pose(self, pose: Pose) -> Pose:
        x, y, theta = pose
        dx, dy, yaw = self.laser_extrinsics
        c, s = cos(theta), sin(theta)
        return Pose(x + c * dx - s * dy, y + s * dx + c * dy, theta + yaw)

    def front_to_stop_line(self, arm: Arm, pose: Pose) -> float:
        outward = self.normals[arm]
        forward = cos(pose.theta), sin(pose.theta)
        distance = (_dot(pose[:2], outward) + self.front_offset * _dot(forward, outward)
                    - self.half_width * abs(_dot(_left(forward), outward)) - (self.b + self.d_line))
        return 0.0 if abs(distance) <= TOLERANCE else distance

    def intersects_z1(self, pose: Pose) -> bool:
        x, y, theta = pose
        forward = cos(theta), sin(theta)
        left = _left(forward)
        offset = self.vehicle.x_chassis_from_base
        center = x + offset * forward[0], y + offset * forward[1]
        length, width = self.vehicle.footprint
        for axis, lower, upper in self._z1_axes:
            projection = _dot(axis, center)
            extent = (length * abs(_dot(axis, forward)) + width * abs(_dot(axis, left))) / 2
            if projection + extent < lower - TOLERANCE or projection - extent > upper + TOLERANCE:
                return False
        for axis, extent in ((forward, length / 2), (left, width / 2)):
            projections = [_dot(axis, vertex) for vertex in self.z1]
            projection = _dot(axis, center)
            if projection + extent < min(projections) - TOLERANCE or projection - extent > max(projections) + TOLERANCE:
                return False
        return True

    def exited_z1(self, previous: Pose, current: Pose) -> bool:
        return not self.intersects_z1(current) and self.intersects_z1(previous)


@cache
def topology_world(topology: str, variant: Variant) -> TopologyWorld:
    return TopologyWorld(topology, variant)
