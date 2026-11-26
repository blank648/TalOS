from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, TimerAction
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    episode = LaunchConfiguration("episode")
    duration = LaunchConfiguration("duration")
    return LaunchDescription([
        DeclareLaunchArgument("episode", default_value="/thesis/tests/fixtures/ep_small.npz"),
        DeclareLaunchArgument("duration", default_value="10.0"),
        Node(package="sim_bridge", executable="sim_bridge_node", name="sim_bridge",
             parameters=[{"episode": episode, "ego_id": 0, "rate_hz": 50.0}]),
        Node(package="odom_estimator", executable="odom_estimator_node", name="odom_estimator",
             parameters=[{"mode": "nominal"}]),
        Node(package="obs_builder", executable="obs_builder_node", name="obs_builder",
             parameters=[{"ego_id": 0}]),
        Node(package="policy_node", executable="policy_node", name="policy_node"),
        Node(package="safety_shield", executable="aegis_arbiter_node", name="aegis_arbiter_node"),
        Node(package="safety_shield", executable="shield_adapter_node", name="shield_adapter_node"),
        TimerAction(period=duration, actions=[EmitEvent(event=Shutdown(reason="duration elapsed"))]),
    ])
