from math import ceil, cos, hypot, isinf, pi, sin

import numpy as np
import pytest
import talos_py

from sim2d.world import ARMS, OUTWARD, Pose, World


@pytest.fixture(scope="module")
def worlds():
    return {q: World(q) for q in ("NE", "SE", "SW", "NW")}


def test_topology_and_all_route_radii(worlds):
    world = worlds["NE"]
    assert world.z1 == ((-1.4, -1.4), (1.4, -1.4), (1.4, 1.4), (-1.4, 1.4))
    assert len(world.wall_segments) == 16
    assert len(world.landmark_segments) == 4
    assert len(world.static_segments) == 20
    assert len(world.routes) == 12
    exits = {
        "N": {"S": "S", "L": "E", "R": "W"},
        "E": {"S": "W", "L": "S", "R": "N"},
        "S": {"S": "N", "L": "W", "R": "E"},
        "W": {"S": "E", "L": "N", "R": "S"},
    }
    for (entry, maneuver), route in world.routes.items():
        assert route.exit == exits[entry][maneuver]
        assert route.turn_radius >= 1.15
        arrival = route.pose_at(route.length)
        outward = np.array(OUTWARD[route.exit])
        right = outward[::-1] * [1, -1]
        np.testing.assert_allclose(arrival[:2], 4.4 * outward + 0.25 * right)
        np.testing.assert_allclose([cos(arrival.theta), sin(arrival.theta)], outward, atol=1e-12)
        end_of_plaza = route.arm_length + route.plaza_length
        assert route.pose_at(route.arm_length)[:2] == pytest.approx(route.plaza_entry)
        assert route.pose_at(end_of_plaza)[:2] == pytest.approx(route.plaza_exit)
        if maneuver == "S":
            assert isinf(route.turn_radius)
            assert route.plaza_length == pytest.approx(2.8)
        else:
            radius = {"R": 1.15, "L": 1.65}[maneuver]
            center = world.b * (np.array(OUTWARD[entry]) + outward)
            assert route.turn_radius == pytest.approx(radius)
            assert route.plaza_length == pytest.approx(pi * radius / 2)
            assert arrival.theta - route.start.theta == pytest.approx(
                pi / 2 if maneuver == "L" else -pi / 2
            )
            for distance in np.linspace(route.arm_length, end_of_plaza, 11):
                x, y, _ = route.pose_at(distance)
                assert hypot(x - center[0], y - center[1]) == pytest.approx(radius)
            for join in (route.arm_length, end_of_plaza):
                before = route.pose_at(join - 1e-6)
                after = route.pose_at(join + 1e-6)
                tangent = (np.array(after[:2]) - before[:2]) / 2e-6
                np.testing.assert_allclose(
                    tangent, [cos(before.theta), sin(before.theta)], atol=1e-6
                )


def test_clockwise_rank_in_every_quadrant(worlds):
    expected_order = {"NE": "ESWN", "SE": "SWNE", "SW": "WNES", "NW": "NESW"}
    for q, world in worlds.items():
        assert {world.rank(arm) for arm in ARMS} == {1, 2, 3, 4}
        assert "".join(sorted(ARMS, key=world.rank)) == expected_order[q]


def test_landmark_visible_from_each_stop_line(worlds):
    for q, world in worlds.items():
        counts = {}
        for arm in ARMS:
            pose = world.laser_pose(world.stop_pose(arm))
            limits = world.r_min, world.r_max
            scan = talos_py.raycast(pose, world.static_segments, [], *limits)
            pillar = talos_py.raycast(pose, world.landmark_segments, [], *limits)
            walls = talos_py.raycast(pose, world.wall_segments, [], *limits)
            visible = (pillar < walls) & (scan == pillar)
            counts[arm] = int(np.count_nonzero(visible))
            assert counts[arm] >= 2, (q, arm, counts[arm])
        if q == "NE":
            assert counts == {"N": 6, "E": 7, "S": 3, "W": 2}


def _closest_segment_distances(poses, segments, vehicle):
    """Return the minimum Euclidean clearance to each segment over sampled poses."""
    # Express each obstacle endpoint in chassis coordinates for every pose.
    forward = np.column_stack((np.cos(poses[:, 2]), np.sin(poses[:, 2])))
    left = forward[:, ::-1] * [-1, 1]
    center = poses[:, :2] + vehicle.x_chassis_from_base * forward
    endpoints = np.asarray(segments).reshape(-1, 2, 2) - center[:, None, None, :]
    axes = np.stack((forward, left), axis=2)
    local = np.einsum("nsei,nij->nsej", endpoints, axes)
    start, end = local[:, :, 0, :], local[:, :, 1, :]
    direction = end - start
    half_size = np.asarray(vehicle.footprint) / 2

    # The rectangle axes and segment normal suffice to detect overlap.
    overlaps_on_axes = (
        (np.minimum(start, end) <= half_size) & (np.maximum(start, end) >= -half_size)
    ).all(axis=2)
    normal = direction[..., ::-1] * [-1, 1]
    normal_offset = np.abs(np.sum(start * normal, axis=2))
    overlaps = overlaps_on_axes & (normal_offset <= np.abs(normal) @ half_size)
    assert not overlaps.any(), "An obstacle intersects a sampled footprint"

    # Disjoint polygons attain their distance at a vertex and an edge.
    distances = np.linalg.norm(np.maximum(np.abs(local) - half_size, 0), axis=3)
    clearance = distances.min(axis=(0, 2))
    direction_sq = np.sum(direction**2, axis=2)
    for corner in half_size * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]):
        relative = corner - start
        parameter = np.clip(np.sum(relative * direction, axis=2) / direction_sq, 0, 1)
        distance = np.linalg.norm(relative - parameter[..., None] * direction, axis=2)
        clearance = np.minimum(clearance, distance.min(axis=0))
    return clearance


def test_continuous_swept_clearance_for_all_routes_and_quadrants(worlds):
    world = worlds["NE"]
    walls = world.wall_segments
    pillars = tuple(edge for layout in worlds.values() for edge in layout.landmark_segments)
    half_length, half_width = np.asarray(world.vehicle.footprint) / 2
    farthest_corner = hypot(world.vehicle.x_chassis_from_base + half_length, half_width)
    sampled_pillar_min = float("inf")
    for key, route in world.routes.items():
        intervals = ceil(route.length / 0.0005)
        distances = np.linspace(0, route.length, intervals + 1)
        poses = np.array([route.pose_at(s) for s in distances])
        clearances = _closest_segment_distances(poses, walls + pillars, world.vehicle)
        # Per unit route length, a material point moves by at most the
        # base displacement plus its rotation about base_link. Subtract the
        # maximum movement from the nearest sample to cover the entire sweep.
        movement_bound = (1 + farthest_corner / route.turn_radius) * route.length / (2 * intervals)
        wall_min = min(clearances[:len(walls)])
        for i, q in enumerate(worlds):
            start = len(walls) + 4 * i
            pillar_min = min(clearances[start:start + 4])
            sampled_pillar_min = min(sampled_pillar_min, pillar_min)
            assert pillar_min - movement_bound >= 0.048, (key, q, pillar_min)
        assert wall_min - movement_bound >= 0.05, (key, wall_min)
    analytic_min = 1.15 - half_width - hypot(0.70, 0.70)
    assert sampled_pillar_min == pytest.approx(analytic_min, abs=1e-6)


def test_stop_line_crossing_uses_front_bar(worlds):
    world = worlds["NE"]
    assert world.stop_line("W") == pytest.approx((-1.6455, 0, -1.6455, -0.50))
    region = world.approach_region("W")
    assert region[2] == pytest.approx((-2.8455, -0.50))
    assert region[3] == pytest.approx((-2.8455, 0))
    for arm in ARMS:
        at_line = world.stop_pose(arm)
        dx, dy = OUTWARD[arm]
        past = Pose(at_line.x - dx * 0.01, at_line.y - dy * 0.01, at_line.theta)
        assert world.front_to_stop_line(arm, at_line) == 0
        assert world.front_to_stop_line(arm, past) == pytest.approx(-0.01)
        assert world.crossed_stop_line(arm, at_line, past)
        assert not world.crossed_stop_line(arm, past, at_line)
        assert not world.crossed_stop_line(arm, past, past)

    # A yawed bumper corner can cross even while the bumper midpoint is upstream.
    base = Pose(-1.6455 - world.front_offset * cos(0.2) - 0.01, -0.25, 0.2)
    assert world.crossed_stop_line("W", world.stop_pose("W"), base)


def test_full_exit_keeps_touching_footprint_inside(worlds):
    world = worlds["NE"]
    rear_offset = world.vehicle.footprint[0] / 2 - world.vehicle.x_chassis_from_base
    touching = Pose(world.b + rear_offset, -0.25, 0)
    outside = touching._replace(x=touching.x + 0.001)
    assert world.intersects_z1(touching)
    assert world.exited_z1(touching, outside)
    assert not world.exited_z1(outside, outside)

    # Near a plaza corner, the world-axis projections alone overlap.
    offset = world.vehicle.x_chassis_from_base
    center = world.b + 0.115
    pose = Pose(center - offset / np.sqrt(2), center + offset / np.sqrt(2), -pi / 4)
    assert not world.intersects_z1(pose)
