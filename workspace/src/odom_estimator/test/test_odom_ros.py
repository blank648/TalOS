"""Exercise the installed odometry node and the unmodified TalOS chain over DDS."""

from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import signal
import struct
import subprocess
import time

from ackermann_msgs.msg import AckermannDriveStamped
from ament_index_python.packages import get_package_prefix
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Vector3Stamped
from nav_msgs.msg import Odometry
import pytest
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Imu, LaserScan
from talos_msgs.msg import Observation, ShieldStatus, V2VStateArray


FIXTURES = Path(__file__).with_name("fixtures")
TICK_NS = 20_000_000
SAMPLE_NS = TICK_NS // 2


def ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def argv(package, executable, **parameters):
    command = [str(Path(get_package_prefix(package)) / "lib" / package / executable), "--ros-args"]
    for key, value in parameters.items():
        command.extend(("-p", f"{key}:={value}"))
    return command


def paths(mode):
    settings = {"mode": mode, "norm_path": FIXTURES / "norm_k20.json"}
    if mode == "ridge":
        settings["ridge_path"] = FIXTURES / "ridge_k20.json"
    if mode == "mlp":
        settings.update(mlp_path=FIXTURES / "mlp_k20_s0.onnx", mlp_metadata_path=FIXTURES / "mlp_k20_s0.json")
    return settings


def odom_argv(**parameters):
    return argv("odom_estimator", "odom_estimator_node", **parameters)


class Probe:
    def __init__(self, node, directory):
        self.node = node
        self.directory = directory
        self.processes = []

    def start(self, command):
        log = self.directory / f"process-{len(self.processes)}.log"
        with log.open("w") as stream:
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        self.processes.append((process, log))

    def wait(self, predicate, timeout=8):
        limit = time.monotonic() + timeout
        while not predicate():
            for process, log in self.processes:
                assert process.poll() is None, log.read_text()
            assert time.monotonic() < limit, "\n".join(log.read_text() for _, log in self.processes)
            rclpy.spin_once(self.node, timeout_sec=0.005)

    def spin_until(self, deadline):
        self.wait(lambda: self.node.get_clock().now().nanoseconds >= deadline)

    def close(self):
        for process, _ in reversed(self.processes):
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
        for process, _ in self.processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@pytest.fixture
def probe(monkeypatch, tmp_path):
    monkeypatch.setenv("ROS_DOMAIN_ID", str(170 + os.getpid() % 15))
    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "1")
    rclpy.init()
    instance = Probe(rclpy.create_node("ccr09_odom_probe"), tmp_path)
    try:
        yield instance
    finally:
        instance.close()
        instance.node.destroy_node()
        rclpy.shutdown()


def test_startup_rejects_bad_artifacts_and_modes(tmp_path):
    ridge = paths("ridge")
    mlp = paths("mlp")
    norm = json.loads(ridge["norm_path"].read_text())
    weights = json.loads(ridge["ridge_path"].read_text())
    metadata = json.loads(mlp["mlp_metadata_path"].read_text())

    def write_json(name, data):
        file = tmp_path / name
        file.write_text(json.dumps(data))
        return file

    bad_norm = write_json("norm.json", norm | {"scale": [0.0] * 50})
    bad_schema = write_json("schema.json", weights | {"schema": "unknown"})
    bad_dimensions = write_json("dimensions.json", weights | {"beta": [1.0, 2.0]})
    bad_ridge_weights = write_json("weights.json", weights | {"beta": [float("inf")] * 102})
    onnx = bytearray(mlp["mlp_path"].read_bytes())
    # The audited fixture stores the first layer as 12800 bytes of float32.
    marker = b"layers.0.weight\x4a\x80\x64"
    offset = onnx.index(marker) + len(marker)
    onnx[offset:offset + 4] = struct.pack("<f", float("nan"))
    bad_onnx = tmp_path / "weights.onnx"
    bad_onnx.write_bytes(onnx)
    bad_sidecar = write_json("sidecar.json", metadata | {"onnx_sha256": sha256(onnx).hexdigest()})

    cases = [
        ({"mode": "bad"}, "mode must be"),
        (ridge | {"ridge_path": tmp_path / "missing"}, "Cannot open"),
        (mlp | {"mlp_path": tmp_path / "missing.onnx"}, "Cannot open"),
        (ridge | {"norm_path": bad_norm}, "normalization scale"),
        (ridge | {"ridge_path": bad_schema}, "Ridge schema"),
        (ridge | {"ridge_path": bad_dimensions}, "model dimensions"),
        (ridge | {"ridge_path": bad_ridge_weights}, "Invalid model JSON"),
        (mlp | {"mlp_path": bad_onnx, "mlp_metadata_path": bad_sidecar}, "Nonfinite ONNX initializer"),
        (mlp | {"mlp_path": bad_onnx}, "model or normalization digest"),
    ]
    for settings, reason in cases:
        result = subprocess.run(odom_argv(**settings), capture_output=True, text=True, timeout=7)
        assert result.returncode == 1 and reason in result.stderr, result.stderr


def twist(msg):
    return msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.angular.z


def finite(msg):
    p, q = msg.pose.pose.position, msg.pose.pose.orientation
    return all(map(math.isfinite, (*twist(msg), p.x, p.y, q.z, q.w)))


def test_nominal_default_without_imu_or_model(probe):
    node = probe.node
    output = []
    node.create_subscription(Odometry, "/talos/odom_est", output.append, 50)
    command = node.create_publisher(AckermannDriveStamped, "/talos/cmd_applied", 10)
    probe.start(odom_argv())
    probe.wait(lambda: command.get_subscription_count() == 1 and len(output) >= 2)
    msg = AckermannDriveStamped()
    msg.header.stamp = node.get_clock().now().to_msg()
    msg.drive.speed = 0.5
    command.publish(msg)
    probe.wait(lambda: sum(twist(item)[0] > 0 for item in output) >= 5)
    moving = [item for item in output if twist(item)[0] > 0]
    alpha = -math.expm1(-0.02 / 0.30)
    for index, item in enumerate(moving, 1):
        assert twist(item) == pytest.approx((0.5 * (1 - (1 - alpha) ** index), 0.0, 0.0), abs=1e-12)
        assert item.header.frame_id == "odom" and item.child_frame_id == "base_link" and finite(item)
    assert all(ns(right.header.stamp) - ns(left.header.stamp) == TICK_NS for left, right in zip(moving, moving[1:]))
    info, = node.get_publishers_info_by_topic("/talos/odom_est")
    assert info.qos_profile.reliability == ReliabilityPolicy.RELIABLE
    cmd_info, = node.get_subscriptions_info_by_topic("/talos/cmd_applied")
    assert cmd_info.qos_profile.reliability == ReliabilityPolicy.RELIABLE


def publish_pair(imu, lia, stamp_ns, gyro, acceleration, *, omit_lia=False):
    stamp = Time(nanoseconds=stamp_ns).to_msg()
    imu_msg = Imu()
    imu_msg.header.stamp = stamp
    imu_msg.header.frame_id = "base_link"
    imu_msg.angular_velocity.z, imu_msg.orientation.w, imu_msg.orientation.x, imu_msg.orientation.y, imu_msg.orientation.z = gyro
    imu_msg.linear_acceleration.x = 200.0  # Total acceleration is deliberately different.
    imu.publish(imu_msg)
    if not omit_lia:
        lia_msg = Vector3Stamped()
        lia_msg.header = imu_msg.header
        lia_msg.vector.x, lia_msg.vector.y = acceleration
        lia.publish(lia_msg)


@pytest.mark.parametrize("mode", ["ridge", "mlp"])
def test_stamped_imu_pairing_twist_and_recovery(probe, mode):
    node = probe.node
    output, diagnostics = {}, {}
    node.create_subscription(Odometry, "/talos/odom_est", lambda msg: output.update({ns(msg.header.stamp): msg}), 100)
    node.create_subscription(DiagnosticArray, "/talos/odom_est/diagnostics",
                             lambda msg: diagnostics.update({ns(msg.header.stamp): msg.status[0]}), 100)
    command = node.create_publisher(AckermannDriveStamped, "/talos/cmd_applied", 10)
    imu = node.create_publisher(Imu, "/imu/data", qos_profile_sensor_data)
    lia = node.create_publisher(Vector3Stamped, "/imu/linear_accel", qos_profile_sensor_data)
    probe.start(odom_argv(**paths(mode), tick_origin_ns=0))
    probe.wait(lambda: all(pub.get_subscription_count() == 1 for pub in (imu, lia, command)) and bool(output))
    for topic in ("/imu/data", "/imu/linear_accel"):
        info, = node.get_subscriptions_info_by_topic(topic)
        assert info.qos_profile.reliability == ReliabilityPolicy.BEST_EFFORT

    reference = json.loads((FIXTURES / "python_reference.json").read_text())["trajectories"][0]
    origin = (node.get_clock().now().nanoseconds // TICK_NS + 8) * TICK_NS
    gap = 24
    count = 50
    for i in range(count):
        elapsed = origin + i * TICK_NS
        probe.spin_until(elapsed - 40_000_000)
        msg = AckermannDriveStamped()
        msg.header.stamp = Time(nanoseconds=elapsed).to_msg()
        msg.drive.speed, msg.drive.steering_angle = reference["cmd"][i]
        command.publish(msg)
        for j in (0, 1):
            index = 2 * i + j
            publish_pair(imu, lia, elapsed + (j + 1) * SAMPLE_NS, reference["imu"][index],
                         reference["lia"][index], omit_lia=i == gap and j == 0)
    end = origin + count * TICK_NS
    probe.wait(lambda: end in output and end in diagnostics)

    for i in range(count):
        ts = origin + (i + 1) * TICK_NS
        odom = output[ts]
        assert finite(odom)
        if i == gap:
            reason = "missing_or_stale_pair"
        elif i < 9 or gap < i < gap + 10:
            reason = "warm_up"
        else:
            reason = "none"
        assert diagnostics[ts].message == reason
        model = mode if reason == "none" else "nominal"
        assert twist(odom) == pytest.approx(reference["twist"][model][i], abs=1e-5)
    before = diagnostics[origin].values[0]
    after = diagnostics[end].values[0]
    assert before.key == after.key == "nominal_fallback_ticks"
    assert int(after.value) - int(before.value) == 19
    assert any(abs(twist(msg)[1]) > 1e-6 for msg in output.values())


def test_authoritative_live_chain(probe):
    node = probe.node
    output, obs, policy, applied, status = [], [], [], [], []
    topics = {
        "/talos/odom_est": (Odometry, output, "odom_estimator", {"obs_builder", "shield_adapter_node"}),
        "/talos/obs": (Observation, obs, "obs_builder", {"policy_node"}),
        "/talos/cmd_policy": (AckermannDriveStamped, policy, "policy_node", {"shield_adapter_node"}),
        "/talos/cmd_applied": (AckermannDriveStamped, applied, "shield_adapter_node", {"obs_builder", "odom_estimator"}),
    }
    for topic, (msg_type, records, _, _) in topics.items():
        node.create_subscription(msg_type, topic, records.append, 100)
    node.create_subscription(ShieldStatus, "/talos/shield/status", status.append, 100)
    pose = node.create_publisher(PoseWithCovarianceStamped, "/talos/pose", 10)
    peers = node.create_publisher(V2VStateArray, "/talos/v2v", 10)
    scan = node.create_publisher(LaserScan, "/talos/scan_composed", qos_profile_sensor_data)
    goal = node.create_publisher(PoseStamped, "/talos/goal",
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    imu = node.create_publisher(Imu, "/imu/data", qos_profile_sensor_data)
    lia = node.create_publisher(Vector3Stamped, "/imu/linear_accel", qos_profile_sensor_data)

    policy_fixture = FIXTURES.parents[2] / "policy_node/test/fixtures/d3_uniform_0_u10872.onnx"
    probe.start(odom_argv(**paths("mlp"), tick_origin_ns=0))
    probe.start(argv("obs_builder", "obs_builder_node"))
    probe.start(argv("policy_node", "policy_node", model_path=policy_fixture))
    probe.start(argv("safety_shield", "aegis_arbiter_node"))
    probe.start(argv("safety_shield", "shield_adapter_node", mode="aegis"))

    def has_chain():
        return all(node.count_publishers(topic) == 1 and
                   consumers <= {info.node_name for info in node.get_subscriptions_info_by_topic(topic)}
                   for topic, (_, _, _, consumers) in topics.items())

    probe.wait(lambda: has_chain() and all(pub.get_subscription_count() >= 1
                                          for pub in (pose, peers, scan, goal, imu, lia)))
    target = PoseStamped()
    target.header.frame_id = "map"
    target.pose.position.x = 3.2
    target.pose.orientation.w = 1.0
    goal.publish(target)

    first = (node.get_clock().now().nanoseconds // TICK_NS + 6) * TICK_NS
    for i in range(120):
        time_ns = first + i * SAMPLE_NS
        probe.spin_until(time_ns - 30_000_000)
        publish_pair(imu, lia, time_ns, (0.125, 1.0, 0.0, 0.0, 0.0), (0.1, 0.3))
        if i % 10 == 0:
            world_pose = PoseWithCovarianceStamped()
            world_pose.header.frame_id = "map"
            world_pose.header.stamp = node.get_clock().now().to_msg()
            world_pose.pose.pose.position.x = -3.25
            world_pose.pose.pose.position.y = -0.5
            world_pose.pose.pose.orientation.w = 1.0
            pose.publish(world_pose)
            others = V2VStateArray()
            others.header = world_pose.header
            peers.publish(others)
            ray = LaserScan()
            ray.header.stamp = world_pose.header.stamp
            ray.header.frame_id = "laser"
            ray.angle_increment = math.radians(1)
            ray.angle_max = math.radians(359)
            ray.range_min, ray.range_max = 0.05, 6.0
            ray.ranges = [6.0] * 360
            scan.publish(ray)

    probe.wait(lambda: all(len(records) >= 20 for _, records, _, _ in topics.values()))
    publishers = {topic: [info.node_name for info in node.get_publishers_info_by_topic(topic)] for topic in topics}
    consumers = {topic: sorted({info.node_name for info in node.get_subscriptions_info_by_topic(topic)} - {node.get_name()})
                 for topic in topics}
    assert publishers == {topic: [owner] for topic, (_, _, owner, _) in topics.items()}
    learned = [twist(msg) for msg in output if abs(twist(msg)[1]) > 1e-6]
    assert learned and all(map(finite, output))
    assert any(any(max(abs(left - right) for left, right in zip(candidate, msg.data[:3])) <= 1e-6
                   for candidate in learned) for msg in obs)
    assert any(msg.drive.speed > 0.02 for msg in policy)
    assert any(msg.drive.speed > 0.02 for msg in applied)
    assert Counter(msg.mode for msg in status)["AEGIS"] == len(status) > 0
    assert any(abs(entry.data[3] - cmd.drive.speed) <= 1e-6 and entry.data[3] > 0.02
               for entry in obs for cmd in applied)
    evidence = os.environ.get("CCR09_ROS_EVIDENCE")
    if evidence:
        Path(evidence, "live_chain.json").write_text(json.dumps({
            "publishers": publishers, "consumers": consumers,
            "message_counts": {topic: len(records) for topic, (_, records, _, _) in topics.items()},
            "learned_odometry_ticks": len(learned), "odom_mode": "mlp", "shield_mode": "AEGIS",
            "policy": "d3_uniform_0_u10872.onnx", "observation_twist_match": True,
            "command_feedback_observed": True,
        }, sort_keys=True) + "\n")
