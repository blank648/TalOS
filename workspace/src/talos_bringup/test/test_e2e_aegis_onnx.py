"""Exercise the installed AEGIS stack with the default D3 policy over DDS.

Replay and live WORLD-1 checks retain their historical D2 metric labels.
"""

import bisect
import math
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from talos_msgs.msg import ExitAck, Lease, Observation, ShieldStatus, V2VState, V2VStateArray
from talos_msgs.srv import LeaseRequest, TryCross


DT = 0.02
SCAN_TICKS = 5
TAU_V = 0.30
WHEELBASE = 0.180
MAX_SPEED = 0.50
MIN_SPEED = 0.02
MAX_STEER = 0.4614
CHASSIS_OFFSET = LASER_OFFSET = 0.090
HALF_LENGTH, HALF_WIDTH = 0.259 / 2, 0.223 / 2
PLAZA, LANE, ARM = 1.40, 0.50, 3.0
STOP_LINE = PLAZA + 0.2455
FINISH = PLAZA + ARM
RANGE_MIN, RANGE_MAX = 0.05, 6.0
RAY_ANGLES = np.deg2rad(np.arange(360))
TOL = 1e-5


def stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def command_ns(msg):
    return stamp_ns(msg.header.stamp)


def actions(msg):
    return msg.drive.speed, msg.drive.steering_angle


def lease_key(msg):
    return msg.agent, msg.zone, msg.gen


class Stack(Node):
    def __init__(self, process, log):
        super().__init__("aegis_onnx_e2e")
        self.process, self.log = process, log
        self.observations = []
        self.policy = []
        self.applied = []
        self.status = {}
        self.grants = []
        self.exits = []
        self.event_qos = QoSProfile(history=HistoryPolicy.KEEP_ALL)
        self.create_subscription(Observation, "/talos/obs", self.observe, 100)
        self.create_subscription(AckermannDriveStamped, "/talos/cmd_policy", self.policy.append, 100)
        self.create_subscription(AckermannDriveStamped, "/talos/cmd_applied", self.applied.append, 100)
        self.create_subscription(ShieldStatus, "/talos/shield/status", self.on_status, 100)
        self.create_subscription(Lease, "/aegis/grants", self.grants.append, self.event_qos)
        self.create_subscription(ExitAck, "/aegis/exit_confirm", self.exits.append, self.event_qos)

    def observe(self, msg):
        self.observations.append((time.monotonic(), msg))

    def on_status(self, msg):
        self.status[command_ns(msg)] = msg

    def wait(self, ready, description, timeout=5.0):
        deadline = time.monotonic() + timeout
        while not ready():
            assert self.process.poll() is None, self.log.read_text()
            assert time.monotonic() < deadline, f"{description}\n{self.log.read_text()}"
            rclpy.spin_once(self, timeout_sec=0.02)

    def call(self, client, request):
        result = client.call_async(request)
        self.wait(result.done, f"no response from {client.srv_name}")
        return result.result()


@pytest.fixture
def launch_stack(monkeypatch, tmp_path):
    # Other package tests use domains 10–189. Keep these robot topics local to the container.
    monkeypatch.setenv("ROS_DOMAIN_ID", str(190 + os.getpid() % 30))
    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "1")
    log = tmp_path / "launch.log"
    with log.open("w") as stream:
        rclpy.init()
        process = None
        node = None

        def start(*args):
            nonlocal process, node
            process = subprocess.Popen(
                ["ros2", "launch", "talos_bringup", "aegis_onnx.launch.py", *args],
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
            )
            node = Stack(process, log)
            return node

        try:
            yield start
        finally:
            if node is not None:
                node.destroy_node()
            rclpy.shutdown()
            if process is not None:
                if process.poll() is None:
                    process.send_signal(signal.SIGINT)
                    try:
                        process.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                assert "process has died" not in log.read_text(), log.read_text()


def test_aegis_onnx_replay(launch_stack, capsys):
    # ep_small starts on the east approach, with ego facing west.
    stack = launch_stack("entry_arm:=E")
    stack.wait(lambda: len(stack.observations) >= 210, "missing replay observations", timeout=9)
    first, last = stack.observations[0][0], stack.observations[-1][0]
    rate = (len(stack.observations) - 1) / (last - first)
    assert 45.0 <= rate <= 55.0, f"observation rate {rate:.2f} Hz"
    assert {obs.obs_version for _, obs in stack.observations} == {"obs56-v1"}
    assert len({stamp_ns(obs.stamp_scan) for _, obs in stack.observations}) >= 30
    assert {status.mode for status in stack.status.values()} == {"AEGIS"}

    commands = [actions(cmd) for cmd in stack.policy]
    assert len(commands) >= 190
    assert all(0 <= v <= MAX_SPEED + TOL and abs(delta) <= MAX_STEER + TOL
               for v, delta in commands)
    assert max(v for v, _ in commands) > 0.02
    assert max(abs(delta) for _, delta in commands) > 0.001

    # Status and applied command have identical stamps. Policy is a separate 50 Hz
    # publisher; the shield may still be using the previous policy sample when
    # a new one is in flight. Its selected policy sample must advance monotonically.
    policy_times = [command_ns(cmd) for cmd in stack.policy]
    first_candidate = 0
    veto_samples = paired = 0
    for cmd in stack.applied:
        stamp = command_ns(cmd)
        if stamp not in stack.status:
            continue
        paired += 1
        status = stack.status[stamp]
        if not status.veto:
            continue
        veto_samples += 1
        v, delta = actions(cmd)
        assert v >= 0.0
        start = bisect.bisect_left(policy_times, stamp - 100_000_000, lo=first_candidate)
        end = bisect.bisect_right(policy_times, stamp)
        match = next((i for i in range(start, end)
                      if abs(delta - commands[i][1]) <= TOL and v <= commands[i][0] + TOL), None)
        assert match is not None, f"veto command {actions(cmd)} at {stamp}, policy {commands[start:end]}"
        first_candidate = match
    assert paired >= 0.95 * len(stack.applied)
    assert veto_samples >= 20
    assert stack.process.wait(timeout=12) == 0, stack.log.read_text()
    with capsys.disabled():
        print(f"\n[AEGIS D2 replay] {rate:.2f} Hz, {len(commands)} policy commands, "
              f"{veto_samples} paired veto commands")


def axes(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array(((c, s), (-s, c)))


def box(center, basis, half_size):
    corners = np.array(((-1, -1), (1, -1), (1, 1), (-1, 1)))
    return center + (corners * half_size) @ basis


def edges(corners):
    return np.stack((corners, np.roll(corners, -1, axis=0)), axis=1)


def world_segments():
    walls = []
    for outward in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        outward = np.array(outward)
        lateral = np.array((-outward[1], outward[0]))
        for side in (-lateral, lateral):
            mouth = PLAZA * outward + LANE * side
            walls.extend(((mouth, FINISH * outward + LANE * side),
                          (mouth, PLAZA * (outward + side))))
    landmark_ne = box(np.array((0.75, 0.75)), np.eye(2), (0.05, 0.05))
    return np.concatenate((np.array(walls), edges(landmark_ne)))


STATIC = world_segments()
ZONE = box(np.zeros(2), np.eye(2), (PLAZA, PLAZA))


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def scan_ranges(ego, peer_body, static):
    segments = np.concatenate((static, edges(peer_body)))
    origin = np.array((ego.x, ego.y)) + LASER_OFFSET * axes(ego.theta)[0]
    relative = segments[:, 0] - origin
    lines = segments[:, 1] - segments[:, 0]
    angles = RAY_ANGLES + ego.theta
    rays = np.column_stack((np.cos(angles), np.sin(angles)))[:, None, :]
    divisor = cross(rays, lines)
    crosses = np.abs(divisor) > 1e-12
    divisor = np.where(crosses, divisor, 1.0)
    distance = cross(relative, lines) / divisor
    fraction = cross(relative, rays) / divisor
    hits = crosses & (distance > 0) & (fraction >= -1e-12) & (fraction <= 1 + 1e-12)
    collinear = ~crosses & (np.abs(cross(relative, rays)) <= 1e-12)
    first = np.sum(relative * rays, axis=-1)
    last = first + np.sum(lines * rays, axis=-1)
    endpoint = np.where(np.minimum(first, last) > 0, np.minimum(first, last), np.maximum(first, last))
    distances = np.where(hits, distance, np.where(collinear & (endpoint > 0), endpoint, RANGE_MAX))
    # Apply the blind zone separately to the physical and virtual scans before composing.
    physical = np.minimum(distances[:, :len(static)].min(axis=1), RANGE_MAX)
    virtual = np.minimum(distances[:, len(static):].min(axis=1), RANGE_MAX)
    physical[physical < RANGE_MIN] = RANGE_MAX
    virtual[virtual < RANGE_MIN] = RANGE_MAX
    return np.minimum(physical, virtual).tolist()


def overlaps(first, second, separating_axes):
    first_proj = first @ separating_axes.T
    second_proj = second @ separating_axes.T
    return np.all(first_proj.min(axis=0) <= second_proj.max(axis=0) + 1e-12) and np.all(
        second_proj.min(axis=0) <= first_proj.max(axis=0) + 1e-12)


@dataclass
class Vehicle:
    x: float
    y: float
    theta: float
    speed: float = 0.0

    def body(self):
        basis = axes(self.theta)
        center = np.array((self.x, self.y)) + CHASSIS_OFFSET * basis[0]
        return box(center, basis, (HALF_LENGTH, HALF_WIDTH))

    def in_zone(self):
        return overlaps(self.body(), ZONE, np.vstack((axes(self.theta), np.eye(2))))

    def advance(self, cmd):
        speed, delta = actions(cmd)
        assert math.isfinite(speed) and math.isfinite(delta)
        speed = float(np.clip(speed, 0.0, MAX_SPEED)) if speed >= MIN_SPEED else 0.0
        delta = float(np.clip(delta, -MAX_STEER, MAX_STEER))

        # Nominal VEH-1: exact discretization of the lag and the Ackermann arc.
        self.speed += (speed - self.speed) * -math.expm1(-DT / TAU_V)
        omega = self.speed * math.tan(delta) / WHEELBASE
        half_turn = omega * DT / 2
        distance = self.speed * DT * (math.sin(half_turn) / half_turn if half_turn else 1.0)
        self.x += distance * math.cos(self.theta + half_turn)
        self.y += distance * math.sin(self.theta + half_turn)
        self.theta = math.remainder(self.theta + 2 * half_turn, 2 * math.pi)

    def as_v2v(self, agent_id, stamp):
        return V2VState(agent_id=agent_id, stamp=stamp, x=self.x, y=self.y,
                        theta=self.theta, v=self.speed)


def set_pose(msg, x, y, theta):
    msg.position.x, msg.position.y = x, y
    msg.orientation.z, msg.orientation.w = math.sin(theta / 2), math.cos(theta / 2)


class LiveWorld:
    def __init__(self, stack, ego, peer, target, segments=STATIC):
        self.stack = stack
        self.ego, self.peer = ego, peer
        self.segments = segments
        self.steps = 0
        self.pose = stack.create_publisher(PoseWithCovarianceStamped, "/talos/pose", 10)
        self.v2v = stack.create_publisher(V2VStateArray, "/talos/v2v", 10)
        self.scan = stack.create_publisher(LaserScan, "/talos/scan_composed", qos_profile_sensor_data)
        self.goal = stack.create_publisher(PoseStamped, "/talos/goal",
                                           QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.ack = stack.create_publisher(ExitAck, "/aegis/exit_confirm", stack.event_qos)
        self.request = stack.create_client(LeaseRequest, "/aegis/request")
        self.cross = stack.create_client(TryCross, "/aegis/try_cross")
        stack.wait(lambda: self.pose.get_subscription_count() == 3
                   and self.v2v.get_subscription_count() == 3
                   and self.scan.get_subscription_count() == 1
                   and self.goal.get_subscription_count() == 1
                   and self.ack.get_subscription_count() == 2
                   and stack.count_publishers("/aegis/exit_confirm") == 2
                   and stack.count_publishers("/aegis/grants") == 1
                   and self.request.service_is_ready() and self.cross.service_is_ready(),
                   "live stack endpoints did not discover each other", timeout=15)
        assert all(stack.count_publishers(topic) == 1 for topic in (
            "/talos/pose", "/talos/v2v", "/talos/scan_composed", "/talos/goal",
        ))

        goal = PoseStamped()
        goal.header.frame_id = "map"
        set_pose(goal.pose, *target)
        self.goal.publish(goal)

    def publish_v2v(self, *, probe=None):
        stamp = self.stack.get_clock().now().to_msg()
        v2v = V2VStateArray()
        v2v.header.stamp, v2v.header.frame_id = stamp, "map"
        v2v.states = [self.ego.as_v2v(0, stamp), self.peer.as_v2v(1, stamp)]
        if probe is not None:
            v2v.states.append(probe.as_v2v(2, stamp))
        self.v2v.publish(v2v)
        return stamp

    def publish_inputs(self):
        stamp = self.publish_v2v()
        if self.steps % SCAN_TICKS == 0:
            pose = PoseWithCovarianceStamped()
            pose.header.stamp, pose.header.frame_id = stamp, "map"
            set_pose(pose.pose.pose, self.ego.x, self.ego.y, self.ego.theta)
            self.pose.publish(pose)

            msg = LaserScan()
            msg.header.stamp, msg.header.frame_id = stamp, "laser"
            msg.angle_min, msg.angle_max, msg.angle_increment = 0.0, math.radians(359), math.radians(1)
            msg.scan_time = DT * SCAN_TICKS
            msg.range_min, msg.range_max = RANGE_MIN, RANGE_MAX
            msg.ranges = scan_ranges(self.ego, self.peer.body(), self.segments)
            self.scan.publish(msg)
        return stamp_ns(stamp)

    def check_contacts(self):
        ego_body = self.ego.body()
        peer_body = self.peer.body()
        assert not overlaps(ego_body, peer_body, np.vstack((axes(self.ego.theta), axes(self.peer.theta)))), (
            f"robot contact at step {self.steps}: {self.ego}, {self.peer}"
        )
        for vehicle, body in ((self.ego, ego_body), (self.peer, peer_body)):
            basis = axes(vehicle.theta)
            for segment in self.segments:
                dx, dy = segment[1] - segment[0]
                assert not overlaps(body, segment, np.vstack((basis, (-dy, dx)))), (
                    f"wall/landmark contact at step {self.steps}: {vehicle}, segment {segment}"
                )

    def step(self, *, next_peer=None):
        index = len(self.stack.applied)
        input_stamp = self.publish_inputs()

        def have_output():
            nonlocal index
            while index < len(self.stack.applied):
                stamp = command_ns(self.stack.applied[index])
                if stamp >= input_stamp:
                    return stamp in self.stack.status
                index += 1
            return False

        self.stack.wait(have_output, f"no paired shield output for step {self.steps}", timeout=2)
        cmd = self.stack.applied[index]
        status = self.stack.status[command_ns(cmd)]
        assert status.mode == "AEGIS"
        self.ego.advance(cmd)
        if next_peer is not None:
            self.peer = next_peer
        self.steps += 1
        self.check_contacts()
        return status, cmd


def test_aegis_onnx_live_two_agents(launch_stack, capsys):
    stack = launch_stack("use_sim_bridge:=false", "agent_ids:=[0, 1, 2]", "duration:=65.0")
    # The ego starts at the brake envelope, 2 cm before the west stop line.
    world = LiveWorld(stack, Vehicle(-STOP_LINE - CHASSIS_OFFSET - HALF_LENGTH - 0.02, -0.25, 0.0),
                      Vehicle(0.25, -1.90, math.pi / 2), (FINISH, -0.25, 0.0))
    world.check_contacts()
    world.publish_v2v()
    stack.call(world.request, LeaseRequest.Request(agent=1, zone="Z1"))
    stack.wait(lambda: len(stack.grants) >= 1, "peer never received Z1")
    peer_lease = stack.grants[0]
    assert lease_key(peer_lease) == (1, "Z1", 1)
    assert stack.call(world.cross, TryCross.Request(lease=peer_lease)).ok

    # Hold the ego at the line for the peer's entire traversal, including
    # a short interval after the footprint has cleared but before its ExitAck.
    started = time.monotonic()
    peer_inside_ticks = 0
    while world.peer.y < 2.4:
        was_inside = world.peer.in_zone()
        # The peer remains sensed after parking in the north outbound lane.
        y = min(2.4, world.peer.y + MAX_SPEED * DT)
        status, cmd = world.step(next_peer=Vehicle(0.25, y, math.pi / 2, MAX_SPEED if y < 2.4 else 0.0))
        assert status.veto and cmd.drive.speed == 0.0 and status.lease.zone == ""
        assert world.ego.body()[:, 0].max() <= -STOP_LINE + TOL, world.ego
        assert not world.ego.in_zone()
        assert stack.grants == [peer_lease]
        peer_inside_ticks += int(was_inside or world.peer.in_zone())
    assert peer_inside_ticks > 100 and not world.peer.in_zone()
    peer_ack = ExitAck(agent=1, zone="Z1", gen=peer_lease.gen)
    world.ack.publish(peer_ack)
    release_step = world.steps

    inside_step = None
    clear_step = None
    occupied_step = None
    while world.ego.x < FINISH and world.steps < release_step + 1750:
        status, cmd = world.step()
        if status.lease.zone:
            assert lease_key(status.lease) == (0, "Z1", peer_lease.gen + 1)
            assert not status.veto and cmd.drive.speed > 0.0
            if occupied_step is None:
                occupied_step = world.steps
        if occupied_step is None:
            assert world.ego.body()[:, 0].max() <= -STOP_LINE + TOL, world.ego
        if world.ego.in_zone():
            assert status.lease.zone == "Z1", f"unauthorized entry at step {world.steps}"
            if inside_step is None:
                inside_step = world.steps
        elif inside_step is not None and clear_step is None:
            clear_step = world.steps
    assert occupied_step is not None, f"ego never became OCCUPIED: {world.ego}, grants {stack.grants}"
    assert inside_step is not None and clear_step is not None, f"ego never cleared Z1: {world.ego}"
    assert world.ego.x >= FINISH and -LANE < world.ego.y < 0.0, f"ego missed the finish: {world.ego}"
    assert occupied_step <= inside_step < clear_step < world.steps
    assert [lease_key(grant) for grant in stack.grants] == [(1, "Z1", 1), (0, "Z1", 2)]
    stack.wait(lambda: len(stack.exits) >= 2, "missing ego ExitAck")
    assert [lease_key(ack) for ack in stack.exits] == [(1, "Z1", 1), (0, "Z1", 2)]
    finish_steps = world.steps
    wall_time = time.monotonic() - started

    # The probe never participates in the simulated traversal or LiDAR.
    # A subsequent grant distinguishes arbiter release from the adapter's local exit.
    world.publish_v2v(probe=Vehicle(2.0, 0.25, math.pi))
    stack.call(world.request, LeaseRequest.Request(agent=2, zone="Z1"))
    stack.wait(lambda: len(stack.grants) >= 3, "Z1 did not become available after ego ExitAck")
    assert [lease_key(grant) for grant in stack.grants] == [(1, "Z1", 1), (0, "Z1", 2), (2, "Z1", 3)]
    with capsys.disabled():
        print(f"\n[AEGIS D2 live] {finish_steps} steps / {finish_steps * DT:.2f} s simulated "
              f"({wall_time:.2f} s wall), veto {peer_inside_ticks}/{peer_inside_ticks} ticks with peer in Z1, "
              f"ego Z1 entry/clear steps {inside_step}/{clear_step}, finish x={world.ego.x:.3f} m, "
              "0 collisions, 0 unauthorized entries, Z1 released (probe grant gen=3)")


@pytest.mark.parametrize(
    ("topology", "variant", "ego_arms", "peer_arms", "probe_arm"),
    [("3way", "NE", ("W", "E"), ("S", "W"), "E"),
     ("5way", 0, (2, 1), (0, 3), 4)],
    ids=["three_way", "five_way"],
)
def test_aegis_d3_live_topology(launch_stack, monkeypatch, capsys, topology, variant, ego_arms, peer_arms, probe_arm):
    thesis_dir = Path(os.environ.get("THESIS_DIR", "/thesis"))
    monkeypatch.syspath_prepend(str(thesis_dir))
    from sim2d.topo_geometry import topology_world
    from sim2d.world import Pose

    geometry = topology_world(f"topo_{topology}", variant)
    ego_route = geometry.routes[ego_arms]
    peer_route = geometry.routes[peer_arms]
    stack = launch_stack("use_sim_bridge:=false", "agent_ids:=[0, 1, 2]", "duration:=65.0",
                         f"topology:={topology}", f"entry_arm:={ego_route.entry}", f"landmark_quadrant:={variant}")
    stop_progress = geometry.A - geometry.d_line - geometry.front_offset
    peer_progress = stop_progress - 0.04
    peer_finish = peer_route.length - 1.65  # Park 1.35 m past the outbound mouth.
    world = LiveWorld(stack, Vehicle(*ego_route.pose_at(stop_progress - 0.02)),
                      Vehicle(*peer_route.pose_at(peer_progress)), ego_route.pose_at(ego_route.length),
                      np.asarray(geometry.static_segments).reshape(-1, 2, 2))
    world.check_contacts()
    entry_normal = np.asarray(geometry.normals[ego_route.entry])
    exit_normal = np.asarray(geometry.normals[ego_route.exit])

    def in_zone(vehicle):
        return geometry.intersects_z1(Pose(vehicle.x, vehicle.y, vehicle.theta))

    def assert_behind_stop_line():
        assert (world.ego.body() @ entry_normal).min() >= geometry.b + geometry.d_line - TOL, world.ego
        assert not in_zone(world.ego), f"unauthorized ego entry at step {world.steps}"

    # Grant and occupy Z1 for the scripted peer before publishing ego's first pose.
    world.publish_v2v()
    stack.call(world.request, LeaseRequest.Request(agent=1, zone="Z1"))
    stack.wait(lambda: len(stack.grants) >= 1, "peer never received Z1")
    peer_lease = stack.grants[0]
    assert lease_key(peer_lease) == (1, "Z1", 1)
    assert stack.call(world.cross, TryCross.Request(lease=peer_lease)).ok
    assert not in_zone(world.peer)

    started = time.monotonic()
    peer_inside_ticks = 0
    while peer_progress < peer_finish:
        peer_was_inside = in_zone(world.peer)
        peer_progress = min(peer_finish, peer_progress + MAX_SPEED * DT)
        next_peer = Vehicle(*peer_route.pose_at(peer_progress), MAX_SPEED if peer_progress < peer_finish else 0.0)
        status, cmd = world.step(next_peer=next_peer)
        assert status.veto and cmd.drive.speed == 0.0 and not status.lease.zone
        assert_behind_stop_line()
        assert stack.grants == [peer_lease]
        peer_inside_ticks += int(peer_was_inside or in_zone(world.peer))
    assert peer_inside_ticks > 100 and not in_zone(world.peer)
    assert any(cmd.drive.speed > MIN_SPEED for cmd in stack.policy), "D3 never requested motion during the hold"

    peer_ack = ExitAck(agent=1, zone="Z1", gen=peer_lease.gen)
    world.ack.publish(peer_ack)
    release_step = world.steps
    inside_step = clear_step = occupied_step = None
    finish_line = geometry.b + geometry.A
    along = 0.0
    while along < finish_line and world.steps < release_step + 1750:
        status, cmd = world.step()
        if status.lease.zone:
            assert lease_key(status.lease) == (0, "Z1", 2)
            assert not status.veto and cmd.drive.speed > 0.0
            if occupied_step is None:
                occupied_step = world.steps
        if occupied_step is None:
            assert_behind_stop_line()
        if in_zone(world.ego):
            assert lease_key(status.lease) == (0, "Z1", 2), f"unauthorized ego entry at step {world.steps}"
            if inside_step is None:
                inside_step = world.steps
        elif inside_step is not None and clear_step is None:
            clear_step = world.steps
        along = np.dot((world.ego.x, world.ego.y), exit_normal)

    assert occupied_step is not None, f"ego never occupied Z1: {world.ego}, grants {stack.grants}"
    assert inside_step is not None and clear_step is not None, f"ego never made a full Z1 traversal: {world.ego}"
    assert occupied_step <= inside_step < clear_step < world.steps
    side = np.dot((world.ego.x, world.ego.y), (-exit_normal[1], exit_normal[0]))
    assert along >= finish_line and -geometry.w < side < 0, f"ego missed the {ego_route.exit} finish: {world.ego}"
    assert any(obs.data[0] > MIN_SPEED for _, obs in stack.observations), "odometry never reflected ego motion"
    assert [lease_key(grant) for grant in stack.grants] == [(1, "Z1", 1), (0, "Z1", 2)]
    stack.wait(lambda: len(stack.exits) >= 2, "missing ego ExitAck")
    assert [lease_key(ack) for ack in stack.exits] == [(1, "Z1", 1), (0, "Z1", 2)]

    # Present the probe only after the N=2 closed loop has finished.
    probe_x, probe_y = geometry.arm_point(probe_arm, geometry.b + 0.6, geometry.w / 2)
    nx, ny = geometry.normals[probe_arm]
    world.publish_v2v(probe=Vehicle(probe_x, probe_y, math.atan2(-ny, -nx)))
    stack.call(world.request, LeaseRequest.Request(agent=2, zone="Z1"))
    stack.wait(lambda: len(stack.grants) >= 3, "Z1 did not become available after ego ExitAck")
    assert [lease_key(grant) for grant in stack.grants] == [(1, "Z1", 1), (0, "Z1", 2), (2, "Z1", 3)]
    with capsys.disabled():
        print(f"\n[AEGIS D3 {topology} live] {world.steps} steps ({time.monotonic() - started:.2f} s wall), "
              f"veto {peer_inside_ticks}/{peer_inside_ticks} ticks with peer in Z1, "
              f"ego Z1 entry/clear steps {inside_step}/{clear_step}, finish progress {along:.3f} m, "
              "0 collisions, 0 unauthorized entries, Z1 released (probe grant gen=3)")
