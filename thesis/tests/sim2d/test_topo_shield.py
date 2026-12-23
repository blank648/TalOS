"""Generalized convex geometry, braking, and route projection checks."""

from math import cos, pi, sin, sqrt

import numpy as np
import pytest

from sim2d.arbiter import NominalArbiter
from sim2d.collision import footprint_from_base, obb_intersects_segment
from sim2d.expert import _front_motion_factor
from sim2d.topo_expert import GeometricPriority, LaneAgent, project_route, shield_command
from sim2d.topo_geometry import VARIANTS, topology_world
from sim2d.vehicle import Command, VehicleState
from sim2d.world import Pose


def _reference_intersection(world, pose):
    box = footprint_from_base(pose, world.vehicle)
    center = np.array([box.cx, box.cy])
    vertices = np.asarray(world.z1)
    offsets = center - vertices
    edges = np.roll(vertices, -1, axis=0) - vertices
    if np.all(edges[:, 0] * offsets[:, 1] - edges[:, 1] * offsets[:, 0] >= 0):
        return True
    segments = tuple((*a, *b) for a, b in zip(vertices, np.roll(vertices, -1, axis=0)))
    return any(obb_intersects_segment(box, segment) for segment in segments)


def test_convex_z1_sat_and_arbitrary_angle_follow():
    rng = np.random.default_rng(128)
    for topology, variants in VARIANTS.items():
        world = topology_world(topology, variants[0])
        for x, y, angle in rng.uniform((-3, -3, -pi), (3, 3, pi), (500, 3)):
            pose = Pose(x, y, angle)
            assert world.intersects_z1(pose) == _reference_intersection(world, pose)
        east_touch = world.b + 0.0395
        assert world.intersects_z1(Pose(east_touch, -0.25, 0))
        assert world.intersects_z1(Pose(east_touch + 0.5e-12, -0.25, 0))
        assert not world.intersects_z1(Pose(east_touch + 2e-12, -0.25, 0))

    world = topology_world("topo_5way", 0)
    assert world.intersects_z1(Pose(0, 2.06, 0))
    assert not world.intersects_z1(Pose(1.9, 1.9, 0))
    route = world.routes[0, 1]
    pose = route.pose_at(route.length - 1.8)
    tangent = np.array([cos(pose.theta), sin(pose.theta)])
    ego_heading, leader_heading = pose.theta + 0.34, pose.theta - 0.48
    ego = VehicleState(*pose[:2], ego_heading)
    leader_base = np.array(pose[:2]) + 0.64 * tangent
    leader = VehicleState(*leader_base, leader_heading)
    arbiter = NominalArbiter()
    arbiter.request(0, "Z1")
    lease = arbiter.try_grant(0)
    snapshot = arbiter.snapshot()
    policy = Command(0.39, -0.11)
    output, veto = shield_command(policy, ego, route, world, lease=lease, arbiter=snapshot, leader=leader)

    def projections(base, heading):
        forward = np.array([cos(heading), sin(heading)])
        left = np.array([-forward[1], forward[0]])
        return [(base + x * forward + y * left) @ tangent for x in (-0.0395, 0.2195) for y in (-0.1115, 0.1115)]
    gap = min(projections(leader_base, leader_heading)) - max(projections(np.array(pose[:2]), ego_heading))
    headroom = (gap - 0.25) / _front_motion_factor(world.vehicle)
    assert output.v == pytest.approx(min(sqrt(2 * 0.8 * headroom), headroom / 0.02) / (1 + 2 * 0.15))
    assert output.delta == policy.delta
    assert veto
    _, veto = shield_command(Command(output.v + 0.5e-9, 0), ego, route, world,
                             lease=lease, arbiter=snapshot, leader=leader)
    assert not veto
    stopped, veto = shield_command(policy, VehicleState(*world.stop_pose(route.entry)), route, world)
    assert stopped == Command(0, policy.delta) and veto


def test_geometric_priority_and_arbitrary_sweep_expert_projection():
    for topology, variants in VARIANTS.items():
        world = topology_world(topology, variants[-1])
        priority = GeometricPriority(world)
        heads = [LaneAgent(i, arm, world.stop_pose(arm)) for i, arm in enumerate(world.arms)]
        assert priority.heads_in_approach(heads[::-1]) == tuple(sorted(heads, key=lambda a: world.rank(a.arm)))
        tied = LaneAgent(50, heads[0].arm, heads[0].pose)
        lateral_zero = LaneAgent(51, heads[0].arm, Pose(world.b + 0.1, 0, pi))
        assert priority.heads_in_approach([lateral_zero]) == ()
        assert all(agent.arm != tied.arm for agent in priority.heads_in_approach([*heads, tied]))
        for route in world.routes.values():
            for progress in np.linspace(0, route.length, 29):
                pose = route.pose_at(progress)
                assert project_route(route, *pose[:2]) == pytest.approx(progress, abs=1e-12)
                off_route = (pose.x - 0.02 * sin(pose.theta), pose.y + 0.02 * cos(pose.theta))
                assert project_route(route, *off_route) == pytest.approx(progress, abs=1e-12)
