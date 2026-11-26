#!/usr/bin/env python3
"""Smoke checks for sim_replay: /talos/obs rate, shield mode and /talos/cmd_applied."""

import sys
import time

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from rclpy.node import Node
from talos_msgs.msg import Observation, ShieldStatus

WINDOW_S = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
TIMEOUT_S = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0


class Check(Node):
    def __init__(self):
        super().__init__("smoke_check")
        self.obs_times, self.modes, self.cmds, self.versions = [], set(), 0, set()
        self.create_subscription(Observation, "/talos/obs", self.on_obs, 100)
        self.create_subscription(ShieldStatus, "/talos/shield/status", lambda m: self.modes.add(m.mode), 100)
        self.create_subscription(AckermannDriveStamped, "/talos/cmd_applied", self.on_cmd, 100)

    def on_obs(self, m):
        self.obs_times.append(time.monotonic())
        self.versions.add(m.obs_version)

    def on_cmd(self, _):
        self.cmds += 1


def main():
    rclpy.init()
    node = Check()
    start = time.monotonic()
    first = None
    while time.monotonic() - start < TIMEOUT_S:
        rclpy.spin_once(node, timeout_sec=0.05)
        if first is None and node.obs_times:
            first = node.obs_times[0]
        if first is not None and time.monotonic() - first >= WINDOW_S:
            break
    n = len(node.obs_times)
    hz = (n - 1) / (node.obs_times[-1] - node.obs_times[0]) if n > 1 else 0.0
    ok_a = 45.0 <= hz <= 55.0
    ok_b = node.modes == {"PASSTHROUGH"}
    ok_c = node.cmds >= 1
    print(f"[smoke] (a) /talos/obs rate = {hz:.2f} Hz over {n} msgs: {'OK' if ok_a else 'FAIL'}")
    print(f"[smoke] (b) shield modes = {sorted(node.modes)}: {'OK' if ok_b else 'FAIL'}")
    print(f"[smoke] (c) /talos/cmd_applied msgs = {node.cmds}: {'OK' if ok_c else 'FAIL'}")
    print(f"[smoke] obs_version = {sorted(node.versions)}")
    node.destroy_node()
    rclpy.shutdown()
    sys.exit(0 if (ok_a and ok_b and ok_c) else 1)


if __name__ == "__main__":
    main()
