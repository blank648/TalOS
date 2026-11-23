from dataclasses import replace
from itertools import permutations

import pytest

from sim2d.arbiter import ExitAck, Lease, NominalArbiter, Phase
from sim2d.priority import GeometricPriority, LaneAgent
from sim2d.world import ARMS, OUTWARD, Pose, World


ZONE = "Z1"


@pytest.fixture(scope="module")
def world():
    return World("NE")


def at_gap(world, agent, arm, gap):
    x, y, theta = world.stop_pose(arm)
    dx, dy = OUTWARD[arm]
    return LaneAgent(agent, arm, Pose(x + gap * dx, y + gap * dy, theta))


@pytest.mark.parametrize("agent_ids", list(permutations(range(1, 5))))
@pytest.mark.parametrize("omitted", [None, *ARMS])
def test_simultaneous_arrivals_use_rank_independently_of_id(world, omitted, agent_ids):
    arrivals = [
        at_gap(world, agent, arm, 0.1)
        for arm, agent in zip(ARMS, agent_ids)
        if arm != omitted
    ]
    arbiter = NominalArbiter()
    priority = GeometricPriority(world)
    for head in priority.heads_in_approach(arrivals):
        arbiter.request(head.agent, ZONE)

    expected_arm = "S" if omitted == "E" else "E"
    expected = next(agent.agent for agent in arrivals if agent.arm == expected_arm)
    pending = arbiter.snapshot().pending
    assert priority.select(arrivals, pending) == expected
    assert priority.select(reversed(arrivals), pending) == expected
    assert arbiter.try_grant(expected) == Lease(expected, ZONE, 1)
    assert all(arbiter.try_grant(agent.agent) is None for agent in arrivals)
    assert arbiter.snapshot().zones[ZONE].holder == expected


def test_only_physical_heads_in_approach_may_request(world):
    priority = GeometricPriority(world)
    head = at_gap(world, 9, "E", 0.2)
    follower = at_gap(world, 1, "E", 0.8)
    waiting = at_gap(world, 4, "S", world.d_app)
    far = at_gap(world, 2, "W", world.d_app + 0.01)
    candidates = [follower, head, far, waiting]
    assert priority.heads_in_approach(candidates) == (head, waiting)

    # A follower's pending request cannot promote it past a physical head.
    assert priority.select(candidates, {1: ZONE, 4: ZONE}) == 4
    assert priority.select(candidates, {1: ZONE, 4: ZONE, 9: ZONE}) == 9
    assert priority.select(candidates, {9: "Z2"}) is None

    crossing = at_gap(world, 9, "E", -0.01)
    assert priority.heads_in_approach([crossing, follower]) == ()
    opposite = replace(head, pose=head.pose._replace(y=-head.pose.y))
    assert priority.heads_in_approach([opposite, follower]) == (follower,)
    assert priority.heads_in_approach([follower, replace(follower, agent=9)]) == ()


def test_grant_requires_a_pending_request_and_free_zone():
    arbiter = NominalArbiter()
    assert arbiter.try_grant(1) is None
    arbiter.request(1, ZONE)
    arbiter.request(2, ZONE)
    lease = arbiter.try_grant(1)
    assert lease == Lease(1, ZONE, 1)
    assert arbiter.try_grant(2) is None
    assert arbiter.snapshot().pending == {2: ZONE}

    # The nominal reservation survives until a crossing, regardless of clock advances.
    arbiter.advance_to(1000)
    assert arbiter.snapshot().zones[ZONE].phase == Phase.RESERVED
    assert arbiter.try_cross(lease)
    assert arbiter.try_grant(2) is None
    assert not arbiter.try_cross(lease)
    assert arbiter.snapshot().zones[ZONE].phase == Phase.OCCUPIED


def test_exit_must_be_observed_then_delivered_for_the_current_triplet():
    arbiter = NominalArbiter()
    arbiter.request(7, ZONE)
    lease = arbiter.try_grant(7)
    assert lease is not None
    assert arbiter.observe_exit(lease) is None
    assert arbiter.try_cross(lease)

    wrong_gen = replace(lease, gen=lease.gen + 1)
    assert arbiter.observe_exit(wrong_gen) is None
    assert not arbiter.deliver(ExitAck(lease.agent, lease.zone, lease.gen))

    ack = arbiter.observe_exit(lease)
    assert ack == ExitAck(7, ZONE, lease.gen)
    assert not arbiter.deliver(replace(ack, gen=ack.gen + 1))
    assert not arbiter.deliver(replace(ack, agent=8))
    assert not arbiter.deliver(replace(ack, zone="Z2"))
    assert arbiter.snapshot().zones[ZONE].phase == Phase.OCCUPIED

    assert arbiter.deliver(ack)
    free = arbiter.snapshot().zones[ZONE]
    assert (free.phase, free.holder, free.gen) == (Phase.FREE, None, lease.gen)


def test_duplicate_and_stale_ack_are_ignored_after_regrant():
    arbiter = NominalArbiter()
    arbiter.request(7, ZONE)
    first = arbiter.try_grant(7)
    assert first is not None and arbiter.try_cross(first)
    old_ack = arbiter.observe_exit(first)
    assert old_ack is not None and arbiter.deliver(old_ack)
    assert not arbiter.deliver(old_ack)

    arbiter.request(7, ZONE)
    current = arbiter.try_grant(7)
    assert current is not None and current.gen > first.gen
    assert not arbiter.deliver(old_ack)
    assert not arbiter.try_cross(first)
    assert arbiter.try_cross(current)
    current_ack = arbiter.observe_exit(current)
    assert current_ack is not None
    assert not arbiter.deliver(old_ack)
    assert arbiter.snapshot().zones[ZONE].lease == current
    assert arbiter.deliver(current_ack)


def test_reserved_lease_expires_at_its_deadline_without_physical_entry():
    arbiter = NominalArbiter()
    arbiter.advance_to(10)
    arbiter.request(1, ZONE)
    expired = arbiter.try_grant(1, ttl=2)
    assert expired is not None
    saved = arbiter.snapshot()
    assert saved.tick == 10
    assert saved.zones[ZONE].deadline == 12
    arbiter.advance_to(11)
    assert arbiter.snapshot().zones[ZONE].phase == Phase.RESERVED
    with pytest.raises(ValueError, match="monotonic"):
        arbiter.advance_to(10)

    arbiter.advance_to(12)
    assert arbiter.snapshot().zones[ZONE].phase == Phase.FREE
    assert not arbiter.try_cross(expired)
    assert saved.zones[ZONE].phase == Phase.RESERVED
    arbiter.request(1, ZONE)
    fresh = arbiter.try_grant(1)
    assert fresh is not None and fresh.gen > expired.gen
    assert not arbiter.try_cross(expired)
    assert arbiter.try_cross(fresh)


def test_expiry_counterexample_replay():
    # Replay the eight actions/states of iclp/spec/counterexample_expiry.txt.
    # Physical occupancy is external and changes only after a successful crossing.
    arbiter = NominalArbiter()
    inside = set()

    def state(phase, holder, occupants):
        zone = arbiter.snapshot().zones[ZONE]
        assert (zone.phase, zone.holder) == (phase, holder)
        assert inside == occupants
        assert len(inside) <= 1

    state(Phase.FREE, None, set())                           # 1. Initial
    arbiter.request("A", ZONE)
    state(Phase.FREE, None, set())                           # 2. Request A
    lease_a = arbiter.try_grant("A", ttl=2)
    assert lease_a is not None
    state(Phase.RESERVED, "A", set())                        # 3. Grant A

    arbiter.advance_to(1)
    if arbiter.try_cross(lease_a):
        inside.add("A")
    state(Phase.OCCUPIED, "A", {"A"})                        # 4. Cross A
    arbiter.request("B", ZONE)
    state(Phase.OCCUPIED, "A", {"A"})                        # 5. Request B

    arbiter.advance_to(2)
    state(Phase.OCCUPIED, "A", {"A"})                        # 6. Expire attempt
    lease_b = arbiter.try_grant("B", ttl=2)
    assert lease_b is None
    state(Phase.OCCUPIED, "A", {"A"})                        # 7. Grant B attempt
    # Present the would-be next lease from the unsafe execution.
    if arbiter.try_cross(Lease("B", ZONE, lease_a.gen + 1)):
        inside.add("B")
    state(Phase.OCCUPIED, "A", {"A"})                        # 8. Cross B attempt
    assert not arbiter.try_cross(lease_a)
    assert arbiter.snapshot().pending == {"B": ZONE}
