"""Verify the longitudinal shields against the EXP-1 envelopes."""

from dataclasses import replace

import numpy as np
import pytest

from experiments.e1_curriculum.eval_shield_sim2d import ShieldedPolicy
from sim2d.arbiter import NominalArbiter
from sim2d.expert import expert_command
from sim2d.sim import PolicyContext
from sim2d.vehicle import Vehicle, VehicleState
from sim2d.world import OUTWARD, World


ACTION = (0.38, -0.173)


def _policy(_state, _obs, _context):
    return ACTION


def _approach(distance, *, with_lease=False):
    world = World("NE")
    route = world.routes["N", "S"]
    x, y, theta = world.stop_pose(route.entry)
    dx, dy = OUTWARD[route.entry]
    state = VehicleState(x + distance * dx, y + distance * dy, theta, v_act=0.05)
    arbiter = NominalArbiter()
    lease = None
    if with_lease:
        arbiter.request(0, "Z1")
        lease = arbiter.try_grant(0)
        assert lease is not None
    context = PolicyContext(0, 0, route, world, lease, arbiter.snapshot(), leader=None)
    return state, context


@pytest.mark.parametrize("mode", ["aegis_z1", "aegis_z1_follow"])
@pytest.mark.parametrize("distance", [0.0, 0.06])
def test_shield_brakes_without_lease_and_preserves_steering(mode, distance):
    state, context = _approach(distance)
    expected = expert_command(Vehicle(context.world.vehicle, state), context.route, context.world)
    shield = ShieldedPolicy(_policy, mode)

    speed, steering = shield(state, np.zeros(56), context)

    assert speed == expected.v < ACTION[0]
    assert steering == ACTION[1]
    assert (shield.active_ticks, shield.veto_ticks) == (1, 1)


@pytest.mark.parametrize(("distance", "with_lease"), [(0.06, True), (-0.06, False)])
def test_stop_shield_leaves_speed_unchanged_with_lease_or_past_line(distance, with_lease):
    state, context = _approach(distance, with_lease=with_lease)
    shield = ShieldedPolicy(_policy, "aegis_z1")

    assert shield(state, np.zeros(56), context) == ACTION
    assert (shield.active_ticks, shield.veto_ticks) == (1, 0)


def test_follow_uses_the_expert_limit_with_a_valid_lease():
    state, context = _approach(0.06, with_lease=True)
    params = context.world.vehicle
    dx, dy = OUTWARD[context.route.entry]
    separation = params.footprint[0] + 0.30
    leader = replace(state, x=state.x - dx * separation, y=state.y - dy * separation)
    context = replace(context, leader=leader)
    expected = expert_command(Vehicle(params, state), context.route, context.world,
                              lease=context.lease, arbiter=context.arbiter, leader=leader)
    obs = np.zeros(56)

    assert ShieldedPolicy(_policy, "aegis_z1")(state, obs, context) == ACTION
    speed, steering = ShieldedPolicy(_policy, "aegis_z1_follow")(state, obs, context)
    assert 0.0 < speed == expected.v < ACTION[0]
    assert steering == ACTION[1]
