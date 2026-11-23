"""SAT collision checks and Euclidean clearances for planar footprints."""

from math import cos, hypot, sin, sqrt, ulp
from typing import NamedTuple

from .params import VehicleParams


class OBB(NamedTuple):
    """An oriented rectangle centred on chassis, in metres and radians."""

    cx: float
    cy: float
    yaw: float
    length: float
    width: float


Pose = tuple[float, float, float]
Point = tuple[float, float]
Segment = tuple[float, float, float, float]


def base_to_chassis(pose: Pose, params: VehicleParams) -> Pose:
    """Translate base_link along its local x axis to the footprint centre."""
    x, y, theta = pose
    offset = params.x_chassis_from_base
    return x + offset * cos(theta), y + offset * sin(theta), theta


def footprint_from_base(pose: Pose, params: VehicleParams) -> OBB:
    return OBB(*base_to_chassis(pose, params), *params.footprint)


def _project(x: float, y: float, c: float, s: float) -> Point:
    return x * c + y * s, -x * s + y * c


def _relative_box(a: OBB, b: OBB) -> tuple[float, float, float, float]:
    x, y = _project(b.cx - a.cx, b.cy - a.cy, cos(a.yaw), sin(a.yaw))
    angle = b.yaw - a.yaw
    return x, y, cos(angle), sin(angle)


def _box_tolerance(a: OBB, b: OBB) -> float:
    # Absorb only coordinate-scale roundoff so computed tangencies stay closed.
    scale = max(abs(a.cx), abs(a.cy), abs(b.cx), abs(b.cy), a.length, a.width, b.length, b.width)
    return 4 * ulp(scale)


def _boxes_overlap(
    a: OBB, b: OBB, x: float, y: float, c: float, s: float, tolerance: float
) -> bool:
    ax, ay = a.length / 2, a.width / 2
    bx, by = b.length / 2, b.width / 2
    abs_cos, abs_sin = abs(c), abs(s)
    if abs(x) > ax + bx * abs_cos + by * abs_sin + tolerance:
        return False
    if abs(y) > ay + bx * abs_sin + by * abs_cos + tolerance:
        return False
    u, v = _project(x, y, c, s)
    return bool(
        abs(u) <= bx + ax * abs_cos + ay * abs_sin + tolerance
        and abs(v) <= by + ax * abs_sin + ay * abs_cos + tolerance
    )


def obb_intersects_obb(a: OBB, b: OBB) -> bool:
    """Test the four rectangle axes. Tangency counts as collision."""
    return _boxes_overlap(a, b, *_relative_box(a, b), _box_tolerance(a, b))


def _relative_segment(box: OBB, segment: Segment) -> tuple[Point, Point]:
    x1, y1, x2, y2 = segment
    c, s = cos(box.yaw), sin(box.yaw)
    return (
        _project(x1 - box.cx, y1 - box.cy, c, s),
        _project(x2 - box.cx, y2 - box.cy, c, s),
    )


def _segment_tolerance(box: OBB, segment: Segment) -> float:
    scale = max(map(abs, (*box[:2], *box[3:], *segment)))
    return 4 * ulp(scale)


def _segment_overlaps_box(
    start: Point, end: Point, hx: float, hy: float, tolerance: float
) -> bool:
    x1, y1 = start
    x2, y2 = end
    # Use the endpoint bounding box for the two rectangle axes.
    if min(x1, x2) > hx + tolerance or max(x1, x2) < -hx - tolerance:
        return False
    if min(y1, y2) > hy + tolerance or max(y1, y2) < -hy - tolerance:
        return False

    dx, dy = x2 - x1, y2 - y1
    # The third axis is the segment normal. A point has no extra axis.
    normal_projection = abs(x1 * dy - y1 * dx)
    extent = hx * abs(dy) + hy * abs(dx)
    return bool(normal_projection <= extent + tolerance * hypot(dx, dy))


def obb_intersects_segment(box: OBB, segment: Segment) -> bool:
    """Test a closed wall segment against the closed footprint."""
    start, end = _relative_segment(box, segment)
    return _segment_overlaps_box(
        start, end, box.length / 2, box.width / 2, _segment_tolerance(box, segment)
    )


def _point_box_distance_sq(point: Point, hx: float, hy: float) -> float:
    x, y = point
    dx, dy = max(abs(x) - hx, 0.0), max(abs(y) - hy, 0.0)
    return dx * dx + dy * dy


def _corner_clearance_sq(
    hx: float, hy: float, other_hx: float, other_hy: float,
    other_x: float, other_y: float, c: float, s: float,
) -> float:
    """Min distance from the transformed corners to the axis-aligned box."""
    return min(
        _point_box_distance_sq((other_x + u * c - v * s, other_y + u * s + v * c), hx, hy)
        for u in (-other_hx, other_hx)
        for v in (-other_hy, other_hy)
    )


def obb_distance(a: OBB, b: OBB) -> float:
    """Return exact contour clearance, with zero for overlap or tangency."""
    x, y, c, s = _relative_box(a, b)
    if _boxes_overlap(a, b, x, y, c, s, _box_tolerance(a, b)):
        return 0.0

    ax, ay = a.length / 2, a.width / 2
    bx, by = b.length / 2, b.width / 2
    reverse_x, reverse_y = _project(-x, -y, c, s)
    # For disjoint polygons the minimum is attained by a vertex and an edge.
    return sqrt(min(
        _corner_clearance_sq(ax, ay, bx, by, x, y, c, s),
        _corner_clearance_sq(bx, by, ax, ay, reverse_x, reverse_y, c, -s),
    ))


def _point_segment_distance_sq(
    point: Point, start: Point, dx: float, dy: float, length_sq: float
) -> float:
    x, y = point[0] - start[0], point[1] - start[1]
    if length_sq == 0:
        return x * x + y * y
    fraction = min(1.0, max(0.0, (x * dx + y * dy) / length_sq))
    x, y = x - fraction * dx, y - fraction * dy
    return x * x + y * y


def obb_segment_distance(box: OBB, segment: Segment) -> float:
    """Return the Euclidean wall clearance, with zero for overlap or tangency."""
    start, end = _relative_segment(box, segment)
    hx, hy = box.length / 2, box.width / 2
    if _segment_overlaps_box(start, end, hx, hy, _segment_tolerance(box, segment)):
        return 0.0

    closest = min(_point_box_distance_sq(start, hx, hy), _point_box_distance_sq(end, hx, hy))
    dx, dy = end[0] - start[0], end[1] - start[1]
    length_sq = dx * dx + dy * dy
    for x in (-hx, hx):
        for y in (-hy, hy):
            closest = min(closest, _point_segment_distance_sq((x, y), start, dx, dy, length_sq))
    return sqrt(closest)
