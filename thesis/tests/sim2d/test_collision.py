from math import cos, hypot, pi, sin, sqrt

import pytest

from sim2d.collision import (
    OBB,
    base_to_chassis,
    footprint_from_base,
    obb_distance,
    obb_intersects_obb,
    obb_intersects_segment,
    obb_segment_distance,
)
from sim2d.params import load_vehicle_params
from sim2d.vehicle import Vehicle, VehicleState


LENGTH, WIDTH = 0.259, 0.223
HX, HY = LENGTH / 2, WIDTH / 2
DIAGONAL = (HX + HY) / sqrt(2)
ROTATED_LEFT_Y = (HY - HX) / sqrt(2)
BOX = OBB(0, 0, 0, LENGTH, WIDTH)


def footprint(x, y, yaw=0):
    return OBB(x, y, yaw, LENGTH, WIDTH)


@pytest.mark.parametrize(
    "other, intersects, clearance",
    [
        pytest.param(BOX, True, 0.0, id="coincident"),
        pytest.param(OBB(0, 0, pi / 4, 0.1, 0.1), True, 0.0, id="contained"),
        pytest.param(footprint(LENGTH - 0.02, 0), True, 0.0, id="partial-overlap"),
        pytest.param(footprint(LENGTH, 0), True, 0.0, id="shared-face"),
        pytest.param(footprint(LENGTH, WIDTH), True, 0.0, id="shared-corner"),
        pytest.param(footprint(LENGTH + 1e-4, 0), False, 1e-4, id="separated-by-0.1mm"),
        pytest.param(footprint(LENGTH + 0.03, WIDTH + 0.04), False, 0.05, id="diagonal-gap"),
        pytest.param(footprint(HX + DIAGONAL, 0, pi / 4), True, 0.0, id="45deg-corner-face-touch"),
        pytest.param(
            footprint(HX + DIAGONAL + 0.02, 0, pi / 4),
            False, 0.02, id="45deg-corner-face-gap",
        ),
        pytest.param(
            footprint(HX + DIAGONAL, HY - ROTATED_LEFT_Y, pi / 4),
            True, 0.0, id="45deg-corner-corner-touch",
        ),
        pytest.param(
            footprint(
                HX + DIAGONAL + 0.02 * cos(pi / 8),
                HY - ROTATED_LEFT_Y + 0.02 * sin(pi / 8),
                pi / 4,
            ),
            False, 0.02, id="45deg-corner-corner-gap",
        ),
        pytest.param(
            footprint((HX + DIAGONAL + 0.01) / sqrt(2), (HX + DIAGONAL + 0.01) / sqrt(2), pi / 4),
            False, 0.01, id="separating-axis-of-second-box",
        ),
    ],
)
def test_obb_collision_and_distance(other, intersects, clearance):
    assert obb_intersects_obb(BOX, other) is intersects
    assert obb_intersects_obb(other, BOX) is intersects
    if intersects:
        assert obb_distance(BOX, other) == obb_distance(other, BOX) == 0.0
    else:
        assert obb_distance(BOX, other) == pytest.approx(clearance, abs=1e-12)
        assert obb_distance(other, BOX) == pytest.approx(clearance, abs=1e-12)


@pytest.mark.parametrize(
    "wall, intersects, clearance",
    [
        pytest.param((-1, HY, 1, HY), True, 0.0, id="wall-on-face"),
        pytest.param((-1, HY + 0.001, 1, HY + 0.001), False, 0.001, id="parallel-wall-1mm"),
        pytest.param((0, HY + 0.01, 0, 1), False, 0.01, id="t-perpendicular-gap"),
        pytest.param((0, HY, 0, 1), True, 0.0, id="t-perpendicular-touch"),
        pytest.param((0, HY - 0.01, 0, 1), True, 0.0, id="t-perpendicular-crossing"),
        pytest.param((0, -1, 0, 1), True, 0.0, id="crossing-with-both-endpoints-outside"),
        pytest.param((-0.02, 0, 0.02, 0), True, 0.0, id="segment-contained"),
        pytest.param((HX, HY, HX + 1, HY + 1), True, 0.0, id="segment-touches-corner"),
        pytest.param(
            (HX - 0.01, HY + 0.03, HX + 0.03, HY - 0.01),
            False, 0.02 / sqrt(2), id="separating-segment-normal",
        ),
        pytest.param((0, 0, 0, 0), True, 0.0, id="point-in-box"),
        pytest.param((HX + 0.03, HY + 0.04, HX + 0.03, HY + 0.04), False, 0.05, id="point-gap"),
    ],
)
def test_wall_collision_and_distance(wall, intersects, clearance):
    for segment in (wall, (*wall[2:], *wall[:2])):
        assert obb_intersects_segment(BOX, segment) is intersects
        distance = obb_segment_distance(BOX, segment)
        if intersects:
            assert distance == 0.0
        else:
            assert distance == pytest.approx(clearance, abs=1e-12)


def test_wall_distance_in_rotated_frame():
    yaw = pi / 4
    box = footprint(2.7, -3.1, yaw)
    c, s = cos(yaw), sin(yaw)
    y = HY + 0.001
    points = tuple((box.cx + x * c - y * s, box.cy + x * s + y * c) for x in (-1, 1))
    wall = (*points[0], *points[1])
    assert not obb_intersects_segment(box, wall)
    assert obb_segment_distance(box, wall) == pytest.approx(0.001, abs=1e-12)


def test_base_to_chassis_matches_vehicle_and_preserves_footprint():
    params = load_vehicle_params()
    base = (2, -1, pi / 2)
    vehicle = Vehicle(params, VehicleState(*base))
    chassis = base_to_chassis(base, params)
    assert chassis == pytest.approx((2, -1 + 0.09, pi / 2))
    assert chassis == vehicle.chassis_pose()
    assert footprint_from_base(base, params) == OBB(*chassis, LENGTH, WIDTH)
    assert hypot(chassis[0] - base[0], chassis[1] - base[1]) == pytest.approx(0.09)
