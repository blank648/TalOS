"""Exercise the installed C++ node over ROS topics with the D2 and D3 fixtures."""

import hashlib
import json
import math
import re
import secrets
import signal
import statistics
import subprocess
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import pytest
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from ament_index_python.packages import get_package_prefix
from talos_msgs.msg import Observation


FIXTURES = Path(__file__).parent / "fixtures"
MODEL = FIXTURES / "d2_uniform_0_u3603.onnx"
D3_MODEL = FIXTURES / "d3_uniform_0_u10872.onnx"
TOL = 1e-5


def _command(*ros_args):
    executable = Path(get_package_prefix("policy_node")) / "lib/policy_node/policy_node"
    return [str(executable), "--ros-args", *ros_args]


@contextmanager
def _running_policy(log, *ros_args):
    with log.open("w") as stream:
        proc = subprocess.Popen(_command(*ros_args), stdout=stream, stderr=subprocess.STDOUT)
        try:
            yield proc
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


@pytest.fixture
def ros(monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", str(20 + secrets.randbelow(80)))
    rclpy.init()
    node = rclpy.create_node("policy_test")
    commands = []
    node.create_subscription(AckermannDriveStamped, "/talos/cmd_policy", commands.append, 10)
    publisher = node.create_publisher(Observation, "/talos/obs", 10)
    try:
        yield node, publisher, commands
    finally:
        node.destroy_node()
        rclpy.shutdown()


def _spin_until(node, proc, log, ready, description, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not ready():
        assert proc.poll() is None, log.read_text()
        assert time.monotonic() < deadline, description
        rclpy.spin_once(node, timeout_sec=0.05)


def _wait_for_topics(ros, proc, log):
    node, publisher, _ = ros
    _spin_until(node, proc, log,
                lambda: publisher.get_subscription_count() == 1 and node.count_publishers("/talos/cmd_policy") == 1,
                "policy topics did not discover each other", timeout=10.0)


def _stamp_ns(command):
    stamp = command.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def _send_observation(ros, proc, log, obs56, count=10):
    node, publisher, commands = ros
    observation = Observation()
    observation.obs_version = "obs56-v1"
    observation.data = obs56
    publisher.publish(observation)
    commands.clear()
    _spin_until(node, proc, log, lambda: len(commands) >= count, "missing policy commands")
    # Allow for commands that were queued before the C++ executor received the new observation.
    settled = commands[3:]
    assert all(cmd.header.frame_id == "base_link" and _stamp_ns(cmd) > 0 for cmd in settled)
    return settled


def _actions(command):
    return command.drive.speed, command.drive.steering_angle


def _median_period_ms(commands):
    stamps = [_stamp_ns(command) for command in commands]
    return statistics.median(b - a for a, b in zip(stamps, stamps[1:])) / 1e6


def test_d2_policy_parity_and_latency(ros, tmp_path, capsys):
    # D2/train (shard, row): (0, 0), (0, 15001), (1, 12345), (2, 23456),
    # (3, 34567), (4, 27182), (5, 31415), (6, 7807).
    reference = json.loads((FIXTURES / "reference_cases.json").read_text())
    assert reference["onnx_sha256"] == hashlib.sha256(MODEL.read_bytes()).hexdigest()
    cases = reference["cases"]
    assert len(cases) >= 3

    log = tmp_path / "policy.log"
    with _running_policy(log, "-p", f"model_path:={MODEL}", "--log-level", "policy_node:=debug") as proc:
        _wait_for_topics(ros, proc, log)
        worst = 0.0
        first_actions = None
        for case in cases:
            commands = _send_observation(ros, proc, log, case["obs56"])
            actual = [_actions(cmd) for cmd in commands]
            if first_actions is None:
                first_actions = actual[-1]
            expected = case["expected_actions"]
            for actions in actual:
                assert actions == pytest.approx(expected, rel=0, abs=TOL)
                worst = max(worst, *(abs(a - b) for a, b in zip(actions, expected)))
        assert _median_period_ms(commands) == pytest.approx(20.0, abs=5.0)

        # Start from a different case so a stale command cannot satisfy the mask check.
        assert max(abs(a - b) for a, b in zip(actual[-1], first_actions)) > TOL
        masked = cases[0]["obs56"].copy()
        masked[3] += 1.0
        commands = _send_observation(ros, proc, log, masked, count=30)
        assert all(_actions(cmd) == first_actions for cmd in commands)

    samples = sorted(float(ms) for ms in re.findall(r"Policy inference: (\d+\.\d+) ms", log.read_text()))
    assert len(samples) >= 50
    p95 = samples[math.ceil(0.95 * len(samples)) - 1]
    with capsys.disabled():
        print(f"\n[D2 parity] {len(cases)} real obs56 frames + masked probe, max_abs_err={worst:.9g}")
        print(f"[ONNX latency] {len(samples)} inferences, median={statistics.median(samples):.6f} ms, "
              f"p95={p95:.6f} ms")
    assert p95 < 20.0


def test_d3_policy_parity_and_latency(ros, tmp_path, capsys):
    reference = json.loads((FIXTURES / "reference_cases_d3.json").read_text())
    metadata = json.loads(D3_MODEL.with_suffix(".json").read_text())
    assert reference["onnx_sha256"] == metadata["onnx_sha256"] == hashlib.sha256(D3_MODEL.read_bytes()).hexdigest()
    assert reference["norm_sha256"] == metadata["norm_sha256"]
    cases = reference["cases"]
    counts = Counter(case["topology"] for case in cases)
    assert set(counts) == {"3-way", "4-way", "5-way"}
    assert all(count >= 3 for count in counts.values())
    assert reference["obs0_scale"] > 0.0

    log = tmp_path / "policy_d3.log"
    worst = 0.0
    periods = []
    active_changes = []
    with _running_policy(log, "-p", f"model_path:={D3_MODEL}", "--log-level", "policy_node:=debug") as proc:
        _wait_for_topics(ros, proc, log)
        for case in cases:
            obs = case["obs56"]
            expected = case["expected_actions"]
            label = f"{case['topology']} {case['shard']} row {case['row']}"
            commands = _send_observation(ros, proc, log, obs)
            for cmd in commands:
                actions = _actions(cmd)
                assert actions == pytest.approx(expected, rel=0, abs=TOL), label
                worst = max(worst, *(abs(a - b) for a, b in zip(actions, expected)))
            baseline = _actions(commands[-1])
            period = _median_period_ms(commands)
            assert period == pytest.approx(20.0, rel=0, abs=5.0), label
            periods.append(period)

            # Move away from the baseline before checking the mask so stale commands fail.
            active = obs.copy()
            active[0] += reference["obs0_scale"]
            for cmd in _send_observation(ros, proc, log, active):
                change = max(abs(a - b) for a, b in zip(_actions(cmd), baseline))
                assert change > TOL, label
                active_changes.append(change)

            masked = obs.copy()
            masked[3] += 1.0
            assert all(_actions(cmd) == baseline for cmd in _send_observation(ros, proc, log, masked)), label

    samples = sorted(float(ms) for ms in re.findall(r"Policy inference: (\d+\.\d+) ms", log.read_text()))
    assert len(samples) >= 50
    p95 = samples[math.ceil(0.95 * len(samples)) - 1]
    with capsys.disabled():
        print(f"\n[D3 parity] {len(cases)} real obs56 frames across 3-way, 4-way and 5-way, "
              f"max_abs_err={worst:.9g}, exact obs56[3] invariance, min obs56[0] change={min(active_changes):.9g}")
        print(f"[D3 timing] median publish period={statistics.median(periods):.6f} ms, "
              f"{len(samples)} inferences, median={statistics.median(samples):.6f} ms, p95={p95:.6f} ms")
    assert p95 < 20.0


def test_stub_waits_for_observation_and_publishes_zero(ros, tmp_path):
    log = tmp_path / "stub.log"
    with _running_policy(log, "-p", "rate_hz:=25.0") as proc:
        _wait_for_topics(ros, proc, log)
        node, _, commands = ros
        deadline = time.monotonic() + 0.16
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.02)
        assert not commands

        commands = _send_observation(ros, proc, log, [1.0] * 56)
        assert all(_actions(cmd) == (0.0, 0.0) for cmd in commands)
        assert _median_period_ms(commands) == pytest.approx(40.0, abs=8.0)


@pytest.mark.parametrize("problem", ["missing", "malformed", "wrong_name"])
def test_invalid_model_fails_at_startup(tmp_path, problem):
    path = tmp_path / "policy.onnx"
    if problem == "malformed":
        path.write_text("invalid ONNX")
    if problem == "wrong_name":
        path.write_bytes(MODEL.read_bytes().replace(b"obs56", b"wrong"))
    proc = subprocess.run(_command("-p", f"model_path:={path}"), capture_output=True, text=True, timeout=10)
    assert proc.returncode == 1
    assert f"cannot load model_path '{path}'" in proc.stderr
    if problem == "missing":
        assert "does not exist" in proc.stderr
    if problem == "wrong_name":
        assert "expected input named obs56 and output named actions" in proc.stderr
