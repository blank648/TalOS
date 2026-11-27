"""Replay one sim2d episode (.npz fixture) at rate_hz, looping when it runs out."""

import math

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from talos_msgs.msg import V2VState, V2VStateArray


def _stamp(msg_stamp, t):
    msg_stamp.sec = int(t)
    msg_stamp.nanosec = int(round((t - int(t)) * 1e9))
    if msg_stamp.nanosec >= 1_000_000_000:
        msg_stamp.sec += 1
        msg_stamp.nanosec -= 1_000_000_000


def _quat_z(theta):
    return math.sin(theta / 2.0), math.cos(theta / 2.0)


class SimBridge(Node):
    def __init__(self):
        super().__init__("sim_bridge")
        episode = self.declare_parameter("episode", "/thesis/tests/fixtures/ep_small.npz").value
        self.ego_id = int(self.declare_parameter("ego_id", 0).value)
        self.rate_hz = float(self.declare_parameter("rate_hz", 50.0).value)
        ep = np.load(episode)
        self.ep = {k: ep[k] for k in ep.files}
        self.frames = len(self.ep["tick"])
        self.dt = 1.0 / self.rate_hz
        self.scan_period = int(round(self.rate_hz / 10.0))
        self.count = 0
        self.publish_proprio = bool(self.declare_parameter("publish_proprio", False).value)

        self.pub_scan = self.create_publisher(LaserScan, "/talos/scan_composed", qos_profile_sensor_data)
        self.pub_pose = self.create_publisher(PoseWithCovarianceStamped, "/talos/pose", 10)
        self.pub_v2v = self.create_publisher(V2VStateArray, "/talos/v2v", 10)
        self.pub_goal = self.create_publisher(
            PoseStamped, "/talos/goal",
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))
        if self.publish_proprio:  # lazy imports: the default path needs neither package
            from ackermann_msgs.msg import AckermannDriveStamped
            from nav_msgs.msg import Odometry
            self._odom_cls, self._cmd_cls = Odometry, AckermannDriveStamped
            self.pub_odom = self.create_publisher(Odometry, "/talos/odom_est", 10)
            self.pub_cmd = self.create_publisher(AckermannDriveStamped, "/talos/cmd_applied", 10)
        self._publish_goal()
        self.timer = self.create_timer(self.dt, self._tick)
        self.get_logger().info(f"replaying {episode}: {self.frames} frames, ego {self.ego_id}")

    def _publish_goal(self):
        gx, gy, gth = (float(v) for v in self.ep["goal"])
        msg = PoseStamped()
        msg.header.frame_id = "map"
        msg.pose.position.x, msg.pose.position.y = gx, gy
        msg.pose.orientation.z, msg.pose.orientation.w = _quat_z(gth)
        self.pub_goal.publish(msg)

    def _tick(self):
        i = self.count % self.frames
        t = self.count * self.dt  # monotonic sim time, continues across loops
        ep = self.ep

        if self.publish_proprio:
            odom = self._odom_cls()
            _stamp(odom.header.stamp, t)
            odom.header.frame_id = "map"
            odom.child_frame_id = "base_link"
            odom.twist.twist.linear.x, odom.twist.twist.linear.y, odom.twist.twist.angular.z = (
                float(v) for v in ep["twist"][i])
            self.pub_odom.publish(odom)
            cmd = self._cmd_cls()
            _stamp(cmd.header.stamp, t)
            # Pose and twist describe the start of tick i. At that instant the
            # last applied command is from i-1 (rest at each episode start).
            if i > 0:
                cmd.drive.speed, cmd.drive.steering_angle = (float(v) for v in ep["u_app"][i - 1])
            self.pub_cmd.publish(cmd)

        x, y, th = (float(v) for v in ep["base_pose"][i])
        pose = PoseWithCovarianceStamped()
        _stamp(pose.header.stamp, t)
        pose.header.frame_id = "map"
        pose.pose.pose.position.x, pose.pose.pose.position.y = x, y
        pose.pose.pose.orientation.z, pose.pose.pose.orientation.w = _quat_z(th)
        self.pub_pose.publish(pose)

        arr = V2VStateArray()
        _stamp(arr.header.stamp, t)
        arr.header.frame_id = "map"
        for aid, st in zip(ep["v2v_ids"][i], ep["v2v_state"][i]):
            if aid < 0:
                continue
            s = V2VState()
            s.agent_id = int(aid)
            _stamp(s.stamp, t)
            s.x, s.y, s.theta, s.v = (float(v) for v in st)
            arr.states.append(s)
        self.pub_v2v.publish(arr)

        if i % self.scan_period == 0:  # published last so pose/V2V of the same stamp precede it
            scan = LaserScan()
            _stamp(scan.header.stamp, t)
            scan.header.frame_id = "laser"
            scan.angle_min = 0.0
            scan.angle_increment = math.pi / 180.0
            scan.angle_max = 359.0 * math.pi / 180.0
            scan.time_increment = 0.0
            scan.scan_time = 1.0 / 10.0
            scan.range_min = 0.05
            scan.range_max = 6.0
            scan.ranges = [float(v) for v in ep["scan360"][i]]
            self.pub_scan.publish(scan)
        self.count += 1


def main(args=None):
    rclpy.init(args=args)
    node = SimBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
