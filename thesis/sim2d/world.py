"""WORLD-1 intersection geometry in metres and radians."""

from dataclasses import dataclass
from math import atan2, cos, hypot, inf, pi, sin
from pathlib import Path
from typing import NamedTuple

import yaml

from .params import CONFIG_DIR, load_vehicle_params


Point = tuple[float, float]
Segment = tuple[float, float, float, float]
ARMS = ("N", "E", "S", "W")
OUTWARD = {"N": (0, 1), "E": (1, 0), "S": (0, -1), "W": (-1, 0)}
FIRST_CLOCKWISE = {"NE": "E", "SE": "S", "SW": "W", "NW": "N"}
EXIT_ROTATION = {"R": -1, "S": 2, "L": 1}


class Pose(NamedTuple):
    x: float
    y: float
    theta: float


def _dot(a: Point, b: Point) -> float:
    return a[0] * b[0] + a[1] * b[1]


def _left(vector: Point) -> Point:
    return -vector[1], vector[0]


def _arm_point(arm: str, distance: float, lateral: float) -> Point:
    outward = OUTWARD[arm]
    side = _left(outward)
    return (
        distance * outward[0] + lateral * side[0],
        distance * outward[1] + lateral * side[1],
    )


def _inbound_heading(arm: str) -> float:
    x, y = OUTWARD[arm]
    return atan2(-y, -x)


@dataclass(frozen=True, slots=True)
class Route:
    entry: str
    exit: str
    maneuver: str
    start: Pose
    plaza_entry: Point
    plaza_exit: Point
    target: Point
    arm_length: float
    turn_radius: float

    @property
    def plaza_length(self) -> float:
        if self.maneuver == "S":
            return hypot(
                self.plaza_exit[0] - self.plaza_entry[0],
                self.plaza_exit[1] - self.plaza_entry[1],
            )
        return self.turn_radius * pi / 2

    @property
    def length(self) -> float:
        return 2 * self.arm_length + self.plaza_length

    def pose_at(self, distance: float) -> Pose:
        """Return the base_link pose at arc length from the start."""
        if not 0 <= distance <= self.length:
            raise ValueError("distance must lie on the route")

        theta = self.start.theta
        if self.maneuver == "S" or distance <= self.arm_length:
            if distance == self.length:
                return Pose(*self.target, theta)
            return Pose(
                self.start.x + distance * cos(theta),
                self.start.y + distance * sin(theta),
                theta,
            )

        along_plaza = distance - self.arm_length
        direction = EXIT_ROTATION[self.maneuver]
        if along_plaza >= self.plaza_length:
            heading = theta + direction * pi / 2
            if distance == self.length:
                return Pose(*self.target, heading)
            along_exit = along_plaza - self.plaza_length
            dx, dy = OUTWARD[self.exit]
            return Pose(
                self.plaza_exit[0] + along_exit * dx,
                self.plaza_exit[1] + along_exit * dy,
                heading,
            )

        # The signed radius puts the centre on the left or right normal.
        signed_radius = direction * self.turn_radius
        heading = theta + along_plaza / signed_radius
        return Pose(
            self.plaza_entry[0] + signed_radius * (sin(heading) - sin(theta)),
            self.plaza_entry[1] + signed_radius * (cos(theta) - cos(heading)),
            heading,
        )


class World:
    """Static geometry for an episode whose scenario has selected a quadrant."""

    def __init__(self, quadrant: str, config_dir: Path = CONFIG_DIR) -> None:
        config = yaml.safe_load((config_dir / "intersection.yaml").read_text(encoding="utf-8"))
        lidar = yaml.safe_load((config_dir / "lidar.yaml").read_text(encoding="utf-8"))
        self.vehicle = load_vehicle_params(config_dir)
        self.quadrant = quadrant
        self.arms = tuple(config["arms"])
        self.b, self.w, self.A = config["b"], config["w"], config["A"]
        self.d_line, self.d_app = config["d_line"], config["d_app"]
        self.r_min, self.r_max = lidar["r_min"], lidar["r_max"]
        extrinsics = lidar["T_base_to_laser"]
        self.laser_extrinsics = Pose(extrinsics["x_l"], extrinsics["y_l"], extrinsics["psi_l"])
        self.z1 = ((-self.b, -self.b), (self.b, -self.b), (self.b, self.b), (-self.b, self.b))

        self.wall_segments = self._walls()
        self.landmark_center = tuple(config["landmark"]["positions"][quadrant])
        half_side = config["landmark"]["side"] / 2
        cx, cy = self.landmark_center
        corners = (
            (cx - half_side, cy - half_side),
            (cx + half_side, cy - half_side),
            (cx + half_side, cy + half_side),
            (cx - half_side, cy + half_side),
        )
        self.landmark_segments: tuple[Segment, ...] = tuple(
            (*a, *b) for a, b in zip(corners, corners[1:] + corners[:1])
        )
        self.static_segments = self.wall_segments + self.landmark_segments

        radii = {"S": inf, "R": self.b - self.w / 2, "L": self.b + self.w / 2}
        self.routes = {
            (entry, maneuver): self._route(entry, maneuver, radius)
            for entry in self.arms
            for maneuver, radius in radii.items()
        }

    def _walls(self) -> tuple[Segment, ...]:
        segments = []
        for arm in self.arms:
            for side in (-1, 1):
                mouth = _arm_point(arm, self.b, side * self.w)
                arm_end = _arm_point(arm, self.b + self.A, side * self.w)
                plaza_corner = _arm_point(arm, self.b, side * self.b)
                segments.extend(((*mouth, *arm_end), (*mouth, *plaza_corner)))
        return tuple(segments)

    def _route(self, entry: str, maneuver: str, radius: float) -> Route:
        exit_arm = ARMS[(ARMS.index(entry) + EXIT_ROTATION[maneuver]) % len(ARMS)]
        offset = self.w / 2
        return Route(
            entry=entry,
            exit=exit_arm,
            maneuver=maneuver,
            start=Pose(*_arm_point(entry, self.b + self.A, offset), _inbound_heading(entry)),
            plaza_entry=_arm_point(entry, self.b, offset),
            plaza_exit=_arm_point(exit_arm, self.b, -offset),
            target=_arm_point(exit_arm, self.b + self.A, -offset),
            arm_length=self.A,
            turn_radius=radius,
        )

    def rank(self, arm: str) -> int:
        first = ARMS.index(FIRST_CLOCKWISE[self.quadrant])
        return (ARMS.index(arm) - first) % len(ARMS) + 1

    def stop_line(self, arm: str) -> Segment:
        longitudinal = self.b + self.d_line
        return (*_arm_point(arm, longitudinal, 0), *_arm_point(arm, longitudinal, self.w))

    def approach_region(self, arm: str) -> tuple[Point, ...]:
        """Return the four corners of the inbound lane's approach region."""
        downstream = self.b + self.d_line
        upstream = downstream + self.d_app
        return (
            _arm_point(arm, downstream, 0),
            _arm_point(arm, downstream, self.w),
            _arm_point(arm, upstream, self.w),
            _arm_point(arm, upstream, 0),
        )

    @property
    def front_offset(self) -> float:
        return self.vehicle.x_chassis_from_base + self.vehicle.footprint[0] / 2

    def stop_pose(self, arm: str) -> Pose:
        """Return the lane-aligned base_link pose with the front bar at the stop line."""
        base = _arm_point(arm, self.b + self.d_line + self.front_offset, self.w / 2)
        return Pose(*base, _inbound_heading(arm))

    def laser_pose(self, pose: Pose) -> Pose:
        x, y, theta = pose
        dx, dy, yaw = self.laser_extrinsics
        c, s = cos(theta), sin(theta)
        return Pose(x + c * dx - s * dy, y + s * dx + c * dy, theta + yaw)

    def front_to_stop_line(self, arm: str, pose: Pose) -> float:
        """Signed longitudinal distance from the leading point of the front bar."""
        x, y, theta = pose
        forward = cos(theta), sin(theta)
        outward = OUTWARD[arm]
        projection = _dot((x, y), outward) + self.front_offset * _dot(forward, outward)
        projection -= abs(_dot(_left(forward), outward)) * self.vehicle.footprint[1] / 2
        distance = projection - (self.b + self.d_line)
        return 0.0 if abs(distance) <= 1e-12 else distance

    def crossed_stop_line(self, arm: str, previous: Pose, current: Pose) -> bool:
        """Detect the front bar moving past the line on the assigned entry arm."""
        return self.front_to_stop_line(arm, previous) >= 0 > self.front_to_stop_line(arm, current)

    def intersects_z1(self, pose: Pose) -> bool:
        """Test footprint intersection with the closed plaza square."""
        x, y, theta = pose
        c, s = cos(theta), sin(theta)
        forward, left = (c, s), (-s, c)
        offset = self.vehicle.x_chassis_from_base
        center = x + offset * c, y + offset * s
        length, width = self.vehicle.footprint
        # Separating axes of the square and the oriented footprint.
        for axis in ((1, 0), (0, 1), forward, left):
            plaza_extent = self.b * (abs(axis[0]) + abs(axis[1]))
            footprint_extent = (length * abs(_dot(axis, forward)) +
                                width * abs(_dot(axis, left))) / 2
            if abs(_dot(center, axis)) > plaza_extent + footprint_extent + 1e-12:
                return False
        return True

    def exited_z1(self, previous: Pose, current: Pose) -> bool:
        """Detect the transition from intersecting Z1 to complete separation."""
        return self.intersects_z1(previous) and not self.intersects_z1(current)
