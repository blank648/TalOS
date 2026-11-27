"""S1-20: end-to-end parity of /talos/obs (sim_bridge -> obs_builder) against the D0 reference.

The fixture ep_parity_d0.npz holds one D0 episode re-run from its seed. Its scan360 is the
composed *noisy* scan that produced obs56 (not the clean scan stored in the D0 shards).
"""

import json
import os
import random
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sim_bridge.sim_bridge_node import SimBridge
from talos_msgs.msg import Observation

THESIS = Path(os.environ.get("THESIS_DIR", "/thesis"))
FIXTURE = THESIS / "tests/fixtures/ep_parity_d0.npz"
D0 = THESIS / "data/d0"
MIN_MSGS = 500
DT_NS = 20_000_000
SCAN_PERIOD = 5
FIXTURE_SHARD_TOL = 1e-6
OBS_TOL = 1e-5


def _load_fixture():
    with np.load(FIXTURE) as f:
        return {k: f[k] for k in f.files}


def test_fixture_matches_d0_shard():
    """The fixture's obs56 equals the real D0 shard rows on every sampled tick of (ep_id, agent_id)."""
    fx = _load_fixture()
    ep_id, agent_id = int(fx["ep_id"]), int(fx["agent_id"])
    with (D0 / "episodes.jsonl").open() as stream:
        episode, = (row for row in map(json.loads, stream) if row["ep_id"] == ep_id)
    assert episode["split"] in ("train", "val") and episode["N"] >= 3
    assert len(fx["tick"]) >= 600
    np.testing.assert_array_equal(fx["tick"], np.arange(len(fx["tick"])))
    # The sector convention is [-5,5), [5,15), ... in degrees.
    sectors = np.roll(fx["scan360"], 5, axis=1).reshape(-1, 36, 10).min(axis=2)
    shards = sorted((D0 / episode["split"]).glob("shard_*.npz"))
    matched, worst = 0, 0.0
    for path in shards:
        with np.load(path) as shard:
            mask = (shard["ep_id"] == ep_id) & (shard["agent_id"] == agent_id)
            if not mask.any():
                continue
            ticks = shard["tick"][mask]
            ref = shard["obs56"][mask].astype(np.float64)
        assert ticks.max() < len(fx["tick"]), "fixture shorter than the sampled ticks"
        errors = np.abs(fx["obs56"][ticks] - ref)
        scan_errors = np.abs(sectors[ticks] - ref[:, 8:44])
        assert np.isfinite(errors).all() and np.isfinite(scan_errors).all()
        worst = max(worst, errors.max(), scan_errors.max())
        matched += len(ticks)
    assert matched >= 100, f"only {matched} sampled ticks found in the shards"
    print(f"\n[parity] fixture vs shard: {matched} ticks, max abs err {worst:.3e}")
    assert worst <= FIXTURE_SHARD_TOL


class _Collector(Node):
    def __init__(self):
        super().__init__("obs_parity_collector")
        self.msg = None
        qos = QoSProfile(depth=2000, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Observation, "/talos/obs", self.receive, qos)

    def receive(self, msg):
        self.msg = msg


def _stamp_ns(t):
    return int(t.sec) * 1_000_000_000 + int(t.nanosec)


def _spawn(cmd, env):
    # Own session: `ros2 run` forks the node, so signals must reach the whole process group.
    return subprocess.Popen(cmd, env=env, start_new_session=True)


def _signal_group(p, sig):
    try:
        os.killpg(p.pid, sig)
    except ProcessLookupError:
        pass


def _terminate(procs):
    for p in procs:
        _signal_group(p, signal.SIGINT)
    deadline = time.monotonic() + 8
    for p in procs:
        try:
            p.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
        _signal_group(p, signal.SIGKILL)  # reap any orphaned node of the group
        p.wait()


def test_obs_parity_e2e(monkeypatch):
    fx = _load_fixture()
    ref = fx["obs56"]
    ego = int(fx["ego_id"])
    monkeypatch.setenv("ROS_DOMAIN_ID", str(random.Random(os.getpid()).randint(10, 99)))
    env = os.environ.copy()
    rclpy.init(args=["--ros-args", "-p", f"sim_bridge:ego_id:={ego}",
                     "-p", f"sim_bridge:episode:={FIXTURE}", "-p", "sim_bridge:publish_proprio:=true"])
    node = _Collector()
    bridge = SimBridge()
    bridge.timer.cancel()
    procs = []

    def wait_for(predicate, description, timeout):
        deadline = time.monotonic() + timeout
        while not predicate():
            assert all(p.poll() is None for p in procs), "a replay node exited early"
            assert time.monotonic() < deadline, description
            rclpy.spin_once(node, timeout_sec=0.05)

    try:
        procs.append(_spawn(["ros2", "run", "obs_builder", "obs_builder_node", "--ros-args",
                             "-p", f"ego_id:={ego}"], env))
        publishers = (bridge.pub_pose, bridge.pub_v2v, bridge.pub_scan, bridge.pub_goal,
                      bridge.pub_odom, bridge.pub_cmd)
        wait_for(lambda: all(p.get_subscription_count() == 1 for p in publishers)
                 and node.count_publishers("/talos/obs") == 1,
                 "DDS endpoints did not discover each other", 15)

        worst = np.zeros(2)
        fresh = zoh = 0
        previous = np.zeros(5, dtype=np.float32)
        previous_scan = None
        for i in range(MIN_MSGS):
            # Drive the real bridge timer callback in lockstep. All six input
            # topics still cross DDS to the independently spinning C++ builder.
            node.msg = None
            bridge.timer.callback()
            scan_tick = int(fx["scan_tick"][i])
            expected_stamp = scan_tick * DT_NS
            current = ref[i, :5].astype(np.float32)
            changed = [cols for cols in (slice(0, 3), slice(3, 5))
                       if not np.array_equal(current[cols], previous[cols])]

            sent = time.monotonic()

            def updated():
                nonlocal sent
                # SensorDataQoS is best effort. Re-send the same scan frame if
                # discovery or transport dropped it, keeping replay time fixed.
                if (scan_tick == i and time.monotonic() - sent > 0.25
                        and (node.msg is None or _stamp_ns(node.msg.stamp_scan) != expected_stamp)):
                    bridge.count = i
                    bridge.timer.callback()
                    sent = time.monotonic()
                if node.msg is None or _stamp_ns(node.msg.stamp_scan) != expected_stamp:
                    return False
                # Each changed latch must advance past its previous value.
                # The new value itself is checked independently below.
                data = np.asarray(node.msg.data)
                return all(not np.array_equal(data[cols], previous[cols]) for cols in changed)

            wait_for(updated, f"inputs did not advance at tick {i}", 4)
            msg = node.msg
            assert msg.obs_version == "obs56-v1"
            data = np.asarray(msg.data, dtype=np.float64)
            source_tick = _stamp_ns(msg.stamp_scan) // DT_NS
            error = (np.abs(data[:5] - ref[i, :5]).max(),
                     np.abs(data[5:] - ref[source_tick, 5:]).max())
            assert np.all(np.asarray(error) <= OBS_TOL), f"tick {i}, scan {source_tick}: {error}"
            worst = np.maximum(worst, error)
            if source_tick == previous_scan:
                zoh += 1
            else:
                fresh += 1
            previous = data[:5].copy()
            previous_scan = source_tick
        assert fresh == MIN_MSGS // SCAN_PERIOD and fresh + zoh == MIN_MSGS
        print(f"\n[parity] {MIN_MSGS} ticks, {fresh} scans, {zoh} ZOH frames; "
              f"max err [0:5] = {worst[0]:.3e}, [5:56] = {worst[1]:.3e}")
    finally:
        _terminate(procs)
        bridge.destroy_node()
        node.destroy_node()
        rclpy.shutdown()
