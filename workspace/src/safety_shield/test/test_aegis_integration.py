import math
import time

import pytest
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from talos_msgs.msg import ExitAck, Lease, V2VState, V2VStateArray
from talos_msgs.srv import LeaseRequest, TryCross


def event_qos():
    return QoSProfile(history=HistoryPolicy.KEEP_ALL, reliability=ReliabilityPolicy.RELIABLE)


class Arena:
    def __init__(self, shield):
        self.shield = shield
        self.grants = []
        self.confirmations = []
        self.pose = shield.create_publisher(PoseWithCovarianceStamped, "/talos/pose", 10)
        self.arbiter_pose = shield.create_publisher(PoseWithCovarianceStamped, "/arbiter/pose", 10)
        self.v2v = shield.create_publisher(V2VStateArray, "/talos/v2v", 10)
        self.odom = shield.create_publisher(Odometry, "/talos/odom_est", 10)
        self.exit = shield.create_publisher(ExitAck, "/aegis/exit_confirm", event_qos())
        shield.create_subscription(Lease, "/aegis/grants", self.grants.append, event_qos())
        shield.create_subscription(
            ExitAck, "/adapter/exit_confirm", self.confirmations.append, event_qos())
        self.request = shield.create_client(LeaseRequest, "/aegis/request")
        self.cross = shield.create_client(TryCross, "/aegis/try_cross")

    def start_arbiter(self, agent_ids, ttl=150, *, parameters=()):
        self.shield.spawn("aegis_arbiter_node", "-p", f"agent_ids:={agent_ids}", "-p", f"ttl_ticks:={ttl}",
                          "-r", "/talos/pose:=/arbiter/pose", *parameters)
        self.shield.wait(lambda: self.request.service_is_ready() and self.cross.service_is_ready()
                         and self.v2v.get_subscription_count() == 1
                         and self.arbiter_pose.get_subscription_count() == 1
                         and self.exit.get_subscription_count() == 1
                         and self.shield.count_publishers("/aegis/grants") == 1,
                         "AEGIS arbiter endpoints missing")

    def start_adapter(self, *parameters, entry_arm="W"):
        self.shield.spawn("shield_adapter_node", "-p", "mode:=aegis", "-p", f"entry_arm:={entry_arm}",
                          "-r", "/aegis/exit_confirm:=/adapter/exit_confirm", *parameters)
        self.shield.wait(lambda: self.pose.get_subscription_count() == 1
                         and self.shield.count_publishers("/adapter/exit_confirm") == 1
                         and self.shield.commands.get_subscription_count() == 1,
                         "AEGIS adapter endpoints missing")

    def place_ego(self, x, *, adapter=True, arbiter=True):
        self.place_ego_pose((x, -0.25, 0), adapter=adapter, arbiter=arbiter)

    def place_ego_pose(self, pose, *, adapter=True, arbiter=True):
        x, y, theta = pose
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = "map"
        msg.header.stamp = self.shield.get_clock().now().to_msg()
        msg.pose.pose.position.x = x
        msg.pose.pose.position.y = y
        msg.pose.pose.orientation.z = math.sin(theta / 2)
        msg.pose.pose.orientation.w = math.cos(theta / 2)
        if adapter:
            self.pose.publish(msg)
        if arbiter:
            self.arbiter_pose.publish(msg)

    def place_peers(self, *peers, speed=0.0, frame="map"):
        msg = V2VStateArray()
        msg.header.frame_id = frame
        msg.header.stamp = self.shield.get_clock().now().to_msg()
        for agent, x, y, theta in peers:
            msg.states.append(
                V2VState(agent_id=agent, stamp=msg.header.stamp, x=x, y=y, theta=theta, v=speed))
        self.v2v.publish(msg)

    def set_speed(self, speed):
        msg = Odometry()
        msg.header.frame_id = "map"
        msg.child_frame_id = "base_link"
        msg.header.stamp = self.shield.get_clock().now().to_msg()
        msg.twist.twist.linear.x = speed
        self.odom.publish(msg)

    def request_z1(self, agent):
        future = self.request.call_async(LeaseRequest.Request(agent=agent, zone="Z1"))
        self.shield.wait(future.done, f"no response for agent {agent}")
        return future.result()

    def try_cross(self, lease):
        future = self.cross.call_async(TryCross.Request(lease=lease))
        self.shield.wait(future.done, f"no crossing response for generation {lease.gen}")
        return future.result().ok

    def wait_grants(self, count):
        self.shield.wait(lambda: len(self.grants) >= count, f"did not receive {count} grants")

    def hold(self, seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(self.shield, timeout_sec=0.02)


def test_veto_at_the_exact_configured_margin(shield):
    arena = Arena(shield)
    arena.start_adapter("-p", "stop_veto_margin_m:=0.03125")
    shield.send_command()
    arena.place_ego(-1.89725, arbiter=False)
    shield.sample(mode="AEGIS", veto=False, speed=0.4)
    arena.place_ego(-1.89625, arbiter=False)  # 1.865 m + exactly 0.03125 m.
    shield.sample(mode="AEGIS", veto=True, speed=0.0)


@pytest.mark.parametrize("ack_before_pose", [True, False])
def test_adapter_veto_crossing_and_exit_confirmation(shield, ack_before_pose):
    arena = Arena(shield)
    arena.start_arbiter([0, 1], ttl=30)
    arena.start_adapter()
    shield.send_command()

    # The west stop pose is x=-1.865. Withhold the arbiter pose so no lease can be granted.
    arena.place_ego(-1.925, arbiter=False)  # 0.06 m from the line
    shield.sample(mode="AEGIS", veto=False, speed=0.4)
    arena.place_ego(-1.905, arbiter=False)  # 0.04 m from the line
    shield.sample(mode="AEGIS", veto=True, speed=0.0)
    assert arena.grants == []

    arena.place_ego(-1.905, adapter=False)
    arena.wait_grants(1)
    lease = arena.grants[0]
    assert (lease.agent, lease.zone, lease.gen) == (0, "Z1", 1)
    status, _ = shield.sample(mode="AEGIS", veto=False, lease_gen=lease.gen, speed=0.4)
    assert status.lease == lease

    assert not arena.request_z1(1).granted
    arena.place_peers((1, 2.0, 0.25, math.pi))
    arena.place_ego(-1.38)
    arena.hold(0.7)  # Past the original TTL, with agent 0 inside.
    assert arena.grants == [lease]
    assert arena.confirmations == []

    arena.place_ego(1.4395)  # Rear of the footprint touches the closed square.
    arena.hold(0.12)
    assert arena.confirmations == []
    arena.place_ego(1.50, arbiter=False)
    shield.wait(lambda: len(arena.confirmations) == 1, "adapter did not confirm exit")
    shield.sample(mode="AEGIS", veto=False, speed=0.4)
    ack = arena.confirmations[0]
    assert (ack.agent, ack.zone, ack.gen) == (lease.agent, lease.zone, lease.gen)

    if ack_before_pose:
        arena.exit.publish(ack)
        arena.hold(0.15)
        assert arena.grants == [lease]
        arena.place_ego(1.50, adapter=False)
    else:
        arena.place_ego(1.50, adapter=False)
        arena.exit.publish(ExitAck(agent=ack.agent, zone=ack.zone, gen=ack.gen + 1))
        arena.hold(0.15)
        assert arena.grants == [lease]
        arena.exit.publish(ack)
    arena.wait_grants(2)
    assert (arena.grants[1].agent, arena.grants[1].zone, arena.grants[1].gen) == (1, "Z1", 2)


@pytest.mark.parametrize(("last_east_x", "winner"), [(2.1, 5), (2.0, 1)])
def test_concurrent_requests_use_rank_and_require_a_unique_queue_head(shield, last_east_x, winner):
    arena = Arena(shield)
    arena.start_arbiter([1, 5, 7])
    for agent in (1, 7, 5):
        assert not arena.request_z1(agent).granted
    arena.place_peers((1, 0.25, -2.0, math.pi / 2),
                      (5, 2.0, 0.25, math.pi), (7, last_east_x, 0.4, math.pi))
    arena.wait_grants(1)
    assert arena.grants[0].agent == winner
    response = arena.request_z1(winner)
    assert response.granted and response.lease == arena.grants[0]


def test_reserved_lease_expires_and_cannot_authorize_crossing(shield):
    arena = Arena(shield)
    arena.start_arbiter([1, 5], ttl=30)
    for agent in (1, 5):
        assert not arena.request_z1(agent).granted
    arena.place_peers((1, 0.25, -2.0, math.pi / 2), (5, 2.0, 0.25, math.pi))
    arena.wait_grants(2)
    old, current = arena.grants
    assert (old.agent, current.agent, current.gen) == (5, 1, old.gen + 1)
    assert not arena.try_cross(old)
    assert arena.try_cross(current)


def test_follow_limits_the_nearest_inbound_leader_and_preserves_steering(shield):
    arena = Arena(shield)
    arena.start_adapter()
    shield.wait(lambda: arena.v2v.get_subscription_count() == 1
                and arena.odom.get_subscription_count() == 1, "Follow input subscribers missing")
    shield.send_command(steering=-0.31)
    arena.place_ego(-3.2, arbiter=False)
    shield.sample(mode="AEGIS", veto=False, speed=0.4, steering=-0.31)

    arena.place_peers((0, -3.1, -0.25, 0.0), (2, -2.0, -0.25, 0.0), (1, -2.57, -0.25, 0.0))
    shield.sample(mode="AEGIS", veto=True, speed=0.27794532113948117, steering=-0.31)
    arena.set_speed(0.2)
    arena.place_peers((1, -2.57, -0.25, 0.0), speed=0.15)
    shield.sample(mode="AEGIS", veto=True, speed=0.14940321853217706, steering=-0.31)

    arena.place_peers((1, -1.6, -0.25, 0.0), frame="odom")
    arena.hold(0.10)
    shield.sample(mode="AEGIS", veto=True, speed=0.14940321853217706, steering=-0.31)
    arena.place_peers((1, -1.6, -0.25, 0.0))
    shield.sample(mode="AEGIS", veto=False, speed=0.4, steering=-0.31)
    arena.place_peers((1, -2.57, -0.25, 0.0))
    shield.sample(mode="AEGIS", veto=True, speed=0.14940321853217706, steering=-0.31)
    arena.place_peers((1, 0.25, -2.0, math.pi / 2),
                      (2, -2.57, 0.25, math.pi), (3, -3.4, -0.25, 0.0))
    shield.sample(mode="AEGIS", veto=False, speed=0.4, steering=-0.31)


def test_brake_envelope_uses_odometry_and_reduces_speed_toward_the_line(shield):
    arena = Arena(shield)
    arena.start_adapter("-p", "enable_brake_envelope:=true", "-p", "enable_follow:=false")
    shield.wait(lambda: arena.odom.get_subscription_count() == 1, "brake odometry subscriber missing")
    shield.send_command(steering=0.37)
    arena.place_ego(-2.165, arbiter=False)  # 0.30 m from the line.
    shield.sample(mode="AEGIS", veto=False, speed=0.4, steering=0.37)

    arena.set_speed(0.3)
    shield.sample(mode="AEGIS", veto=True, speed=0.2999760820568215, steering=0.37)
    arena.place_ego(-2.065, arbiter=False)
    shield.sample(mode="AEGIS", veto=True, speed=0.16167776012012025, steering=0.37)
    arena.place_ego(-2.015, arbiter=False)
    shield.sample(mode="AEGIS", veto=True, speed=0.0, steering=0.37)
    assert arena.grants == []


def test_missed_ego_crossing_holds_on_entry_arm_even_with_valid_ack(shield):
    arena = Arena(shield)
    arena.start_arbiter([0, 1])
    arena.place_ego(-1.9, adapter=False)
    assert not arena.request_z1(0).granted
    arena.wait_grants(1)
    lease = arena.grants[0]
    assert arena.try_cross(lease)

    arena.place_peers((1, 2.0, 0.25, math.pi))
    assert not arena.request_z1(1).granted
    arena.exit.publish(ExitAck(agent=lease.agent, zone=lease.zone, gen=lease.gen))
    arena.hold(0.15)
    assert arena.grants == [lease]

    arena.place_ego(1.50, adapter=False)  # No pose received from inside Z1.
    arena.wait_grants(2)
    assert (arena.grants[1].agent, arena.grants[1].zone, arena.grants[1].gen) == (1, "Z1", lease.gen + 1)


def test_missed_peer_turn_releases_only_with_matching_ack(shield):
    arena = Arena(shield)
    arena.start_arbiter([1, 2])
    arena.place_peers((1, -2.95, -0.25, 0.0))
    assert not arena.request_z1(1).granted
    arena.wait_grants(1)
    lease = arena.grants[0]
    assert arena.try_cross(lease)

    successor = (2, 2.0, 0.25, math.pi)
    arena.place_peers(successor)  # Peer 1 disappears for the entire crossing.
    assert not arena.request_z1(2).granted
    arena.place_peers((1, -0.25, -4.25, -math.pi / 2), successor)
    arena.exit.publish(ExitAck(agent=lease.agent, zone=lease.zone, gen=lease.gen + 1))
    arena.hold(0.15)
    assert arena.grants == [lease]

    arena.exit.publish(ExitAck(agent=lease.agent, zone=lease.zone, gen=lease.gen))
    arena.wait_grants(2)
    assert (arena.grants[1].agent, arena.grants[1].zone, arena.grants[1].gen) == (2, "Z1", lease.gen + 1)


@pytest.mark.parametrize(
    ("topology", "variant", "b", "arms"),
    [("3way", "NE", 1.4, ("E", "S", "W")), ("5way", "'1'", 2.0, ("1", "2", "3"))],
    ids=["three_way", "five_way"],
)
def test_topology_rank_veto_follow_and_release(shield, topology, variant, b, arms):
    peer_arm, ego_arm, probe_arm = arms

    def lane(arm, along, side=0.25, *, inbound=True):
        angle = {"E": 0.0, "S": -math.pi / 2, "W": math.pi}[arm] if topology == "3way" else (
            -2 * math.pi * int(arm) / 5
        )
        nx, ny = math.cos(angle), math.sin(angle)
        heading = math.atan2(-ny, -nx) if inbound else angle
        return along * nx - side * ny, along * ny + side * nx, heading

    arena = Arena(shield)
    topology_parameter = ("-p", f"topology:={topology}")
    arena.start_arbiter([0, 1, 2], parameters=(*topology_parameter, "-p", f"landmark_quadrant:={variant}"))
    entry = ego_arm if topology == "3way" else f"'{ego_arm}'"
    arena.start_adapter(*topology_parameter, entry_arm=entry)
    shield.wait(lambda: arena.v2v.get_subscription_count() == 2 and arena.odom.get_subscription_count() == 1,
                "topology Follow inputs missing")
    shield.send_command(steering=-0.31)

    arena.place_ego_pose(lane(ego_arm, b + 2.0), arbiter=False)
    shield.sample(mode="AEGIS", veto=False, speed=0.4, steering=-0.31)
    arena.place_peers((1, *lane(ego_arm, b + 2.0, 0.10)))
    arena.hold(0.10)
    shield.sample(mode="AEGIS", veto=False, speed=0.4, steering=-0.31)
    arena.set_speed(0.2)
    arena.place_peers((1, *lane(ego_arm, b + 1.37)), speed=0.15)
    shield.sample(mode="AEGIS", veto=True, speed=0.1494032185321768, steering=-0.31)
    arena.set_speed(0.0)
    arena.place_peers()

    approach = lane(ego_arm, b + 0.505)
    arena.place_ego_pose(approach, arbiter=False)
    shield.sample(mode="AEGIS", veto=True, speed=0.0, steering=-0.31)
    assert not arena.request_z1(2).granted
    assert not arena.request_z1(1).granted
    probe = (2, *lane(probe_arm, b + 0.6))
    arena.place_peers(probe, (1, *lane(peer_arm, b + 0.505)))
    arena.wait_grants(1)
    peer_lease = arena.grants[0]
    assert (peer_lease.agent, peer_lease.zone, peer_lease.gen) == (1, "Z1", 1)
    assert arena.try_cross(peer_lease)
    arena.place_ego_pose(approach, adapter=False)

    arena.place_peers(probe, (1, 0.0, 0.0, 0.0))
    arena.hold(0.10)
    shield.sample(mode="AEGIS", veto=True, speed=0.0, steering=-0.31)
    assert arena.grants == [peer_lease]
    arena.place_peers(probe, (1, *lane(probe_arm, b + 0.3, -0.25, inbound=False)))
    arena.hold(0.10)
    assert arena.grants == [peer_lease]
    arena.exit.publish(ExitAck(agent=1, zone="Z1", gen=1))

    arena.wait_grants(2)
    ego_lease = arena.grants[1]
    assert (ego_lease.agent, ego_lease.zone, ego_lease.gen) == (0, "Z1", 2)
    shield.sample(mode="AEGIS", veto=False, lease_gen=2, speed=0.4, steering=-0.31)
    arena.place_ego_pose((0.0, 0.0, 0.0))
    arena.hold(0.10)
    assert arena.confirmations == []
    arena.place_ego_pose(lane(peer_arm, b + 0.0395, -0.25, inbound=False))
    arena.hold(0.10)
    assert arena.confirmations == []
    arena.place_ego_pose(lane(peer_arm, b + 0.1, -0.25, inbound=False))
    shield.wait(lambda: len(arena.confirmations) == 1, "adapter did not confirm topology exit")
    ack = arena.confirmations[0]
    assert (ack.agent, ack.zone, ack.gen) == (0, "Z1", 2)
    assert arena.grants == [peer_lease, ego_lease]
    arena.exit.publish(ack)
    arena.wait_grants(3)
    assert (arena.grants[2].agent, arena.grants[2].zone, arena.grants[2].gen) == (2, "Z1", 3)
