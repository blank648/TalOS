import os
import random
import signal
import subprocess
import time

import pytest
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from rclpy.node import Node
from talos_msgs.msg import ShieldStatus


class ShieldHarness(Node):
    def __init__(self):
        super().__init__("shield_integration")
        self.processes = []
        self.status = None
        self.applied = None
        self.commands = self.create_publisher(AckermannDriveStamped, "/talos/cmd_policy", 10)
        self.create_subscription(ShieldStatus, "/talos/shield/status", self._status, 10)
        self.create_subscription(AckermannDriveStamped, "/talos/cmd_applied", self._applied, 10)

    def _status(self, msg):
        self.status = msg

    def _applied(self, msg):
        self.applied = msg

    def spawn(self, executable, *ros_args):
        self.processes.append(subprocess.Popen(
            ["ros2", "run", "safety_shield", executable, "--ros-args", *ros_args],
            start_new_session=True,
        ))

    def wait(self, predicate, description, timeout=10.0):
        deadline = time.monotonic() + timeout
        while not predicate():
            assert all(p.poll() is None for p in self.processes), "a shield process exited early"
            assert time.monotonic() < deadline, description
            rclpy.spin_once(self, timeout_sec=0.02)

    def sample(self, *, mode, veto, lease_gen=0, speed, steering=0.2):
        def matches():
            return (self.status is not None and self.applied is not None
                    and self.status.header.stamp == self.applied.header.stamp
                    and self.status.mode == mode and self.status.veto == veto
                    and self.status.lease.gen == lease_gen
                    and abs(self.applied.drive.speed - speed) < 1e-6
                    and abs(self.applied.drive.steering_angle - steering) < 1e-6)

        self.wait(matches, f"no matching {mode} command/status, veto={veto}, gen={lease_gen}")
        return self.status, self.applied

    def send_command(self, speed=0.4, steering=0.2):
        msg = AckermannDriveStamped()
        msg.header.frame_id = "base_link"
        msg.drive.speed = speed
        msg.drive.steering_angle = steering
        msg.drive.steering_angle_velocity = 0.1
        msg.drive.acceleration = 0.3
        msg.drive.jerk = 0.05
        self.commands.publish(msg)

    def stop(self):
        for process in self.processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
        for process in self.processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


@pytest.fixture
def shield(monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", str(random.Random(os.getpid()).randint(100, 189)))
    rclpy.init()
    node = ShieldHarness()
    try:
        yield node
    finally:
        node.stop()
        node.destroy_node()
        rclpy.shutdown()
