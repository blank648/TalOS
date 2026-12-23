"""Preregistered CCR-07 geometry, clearance, and visibility properties."""

from math import ceil, cos, hypot, pi, sin

import numpy as np
import talos_py

from sim2d.topo_adapter import landmark_ray_count
from sim2d.topo_geometry import VARIANTS, topology_world


def test_all_26_routes_endpoints_tangents_sweeps_and_minimum_radius():
    three = topology_world("topo_3way", "NE")
    five = topology_world("topo_5way", 0)
    assert (three.b, five.b) == (1.4, 2.0)
    assert (len(three.routes), len(five.routes)) == (6, 20)
    assert (len(three.wall_segments), len(five.wall_segments)) == (13, 20)
    assert len(three.landmark_segments) == len(five.landmark_segments) == 4
    assert (-1.4, 1.4, 1.4, 1.4) in three.wall_segments
    np.testing.assert_allclose(five.z1, [(2, 1.453085056), (-0.763932023, 2.351141009),
                                        (-2.472135955, 0), (-0.763932023, -2.351141009),
                                        (2, -1.453085056)], atol=5e-10, rtol=0)
    three_expected = {("E", "W"): (0, np.inf, 2.8), ("W", "E"): (0, np.inf, 2.8),
                      ("E", "S"): (90, 1.65, 2.591814), ("S", "W"): (90, 1.65, 2.591814),
                      ("S", "E"): (-90, 1.15, 1.806416), ("W", "S"): (-90, 1.15, 1.806416)}
    five_expected = {4: (-108, 1.203085056, 2.267761904), 1: (108, 1.703085056, 3.210239700),
                     3: (-36, 5.905367074, 3.710451564), 2: (36, 6.405367074, 4.024610829)}
    for world in (three, five):
        for (entry, exit), route in world.routes.items():
            expected = three_expected[entry, exit] if world is three else five_expected[(exit - entry) % 5]
            np.testing.assert_allclose((route.sweep * 180 / pi, route.turn_radius, route.plaza_length),
                                       expected, atol=6e-7, rtol=0)
            assert route.turn_radius >= 1.15 - 1e-12
            start, end = route.pose_at(0), route.pose_at(route.length)
            np.testing.assert_allclose(start[:2], world.arm_point(entry, world.b + 3, 0.25), atol=1e-12)
            np.testing.assert_allclose(end[:2], world.arm_point(exit, world.b + 3, -0.25), atol=1e-12)
            for join, arm, side, sign in ((3.0, entry, 0.25, -1), (3.0 + route.plaza_length, exit, -0.25, 1)):
                pose = route.pose_at(join)
                np.testing.assert_allclose(pose[:2], world.arm_point(arm, world.b, side), atol=1e-12)
                tangent = sign * np.array(world.normals[arm])
                np.testing.assert_allclose((cos(pose.theta), sin(pose.theta)), tangent, atol=1e-12)
                left = np.array(route.pose_at(join - 1e-6)[:2])
                right = np.array(route.pose_at(join + 1e-6)[:2])
                np.testing.assert_allclose((right - left) / 2e-6, tangent, atol=3e-7)


def _sampled_clearance(poses, segments, params):
    """Compute exact batched distances between oriented rectangles and closed segments."""
    length, width = params.footprint
    half = np.array([length, width]) / 2
    c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
    centers = poses[:, :2] + params.x_chassis_from_base * np.column_stack((c, s))
    forward, left = np.column_stack((c, s)), np.column_stack((-s, c))
    corners = [half * (x, y) for x in (-1, 1) for y in (-1, 1)]
    smallest = np.inf
    for segment in segments:
        start, end = np.reshape(segment, (2, 2))
        points = [np.column_stack((np.sum((point - centers) * forward, axis=1),
                                   np.sum((point - centers) * left, axis=1))) for point in (start, end)]
        a, b = points
        vec = b - a
        aligned_overlap = np.all((np.minimum(a, b) <= half) & (np.maximum(a, b) >= -half), axis=1)
        axis_overlap = np.abs(a[:, 0] * vec[:, 1] - a[:, 1] * vec[:, 0]) <= np.abs(vec[:, ::-1]) @ half
        if np.any(aligned_overlap & axis_overlap):
            return 0.0
        for point in points:
            gap = np.maximum(np.abs(point) - half, 0)
            smallest = min(smallest, np.min(np.sum(gap**2, axis=1)))
        norm_sq = np.sum(vec**2, axis=1)
        for corner in corners:
            delta = corner - a
            fraction = np.clip(np.sum(delta * vec, axis=1) / norm_sq, 0, 1)
            smallest = min(smallest, np.min(np.sum((delta - fraction[:, None] * vec)**2, axis=1)))
    return np.sqrt(smallest)


def test_wall_and_landmark_continuous_clearance_bound():
    rho = hypot(0.2195, 0.1115)
    for topology, variants in VARIANTS.items():
        world = topology_world(topology, variants[0])
        landmarks = tuple(segment for variant in variants for segment in topology_world(topology, variant).landmark_segments)
        for key, route in world.routes.items():
            steps = ceil(route.length / 0.0005)
            step = route.length / steps
            poses = np.array([route.pose_at(distance) for distance in np.linspace(0, route.length, steps + 1)])
            correction = (1 + rho / route.turn_radius) * step / 2
            walls = _sampled_clearance(poses, world.wall_segments, world.vehicle) - correction
            landmark = _sampled_clearance(poses, landmarks, world.vehicle) - correction
            assert walls >= 0.050, (topology, key, walls)
            assert landmark >= 0.048, (topology, key, landmark)


def test_all_stop_pose_ray_counts_and_landmark_rank_permutations():
    expectations = {"topo_3way": ((7, 3, 2), (6, 7, 3), (2, 6, 7)),
                    "topo_5way": ((7, 3, 2, 2, 5), (5, 7, 3, 2, 2), (2, 5, 7, 3, 2),
                                  (2, 2, 5, 7, 3), (3, 2, 2, 5, 7))}
    for topology, variants in VARIANTS.items():
        for index, variant in enumerate(variants):
            world = topology_world(topology, variant)
            assert sorted(world.arms, key=world.rank) == list(world.arms[index:] + world.arms[:index])
            counts = []
            for arm in world.arms:
                stop = world.stop_pose(arm)
                assert world.front_to_stop_line(arm, stop) == 0
                origin = world.laser_pose(stop)
                clean = talos_py.raycast(origin, world.static_segments, [], world.r_min, world.r_max)
                landmark = talos_py.raycast(origin, world.landmark_segments, [], world.r_min, world.r_max)
                counts.append(landmark_ray_count(clean, landmark, world.r_max))
            assert tuple(counts) == expectations[topology][index]
