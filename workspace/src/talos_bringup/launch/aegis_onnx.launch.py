from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, TimerAction
from launch.conditions import IfCondition
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    model = PathJoinSubstitution([
        FindPackageShare("talos_bringup"), "fixtures", "d3_uniform_0_u10872.onnx",
    ])
    defaults = {
        "use_sim_bridge": "true",
        "model_path": model,
        "shield_mode": "aegis",
        "topology": "4way",
        "enable_follow": "true",
        "enable_brake_envelope": "true",
        "ego_id": "0",
        "entry_arm": "W",
        "landmark_quadrant": "NE",
        "agent_ids": "[0]",
        "ttl_ticks": "150",
        "episode": "/thesis/tests/fixtures/ep_small.npz",
        "duration": "10.0",
    }
    args = {name: LaunchConfiguration(name) for name in defaults}
    ego_id = ParameterValue(args["ego_id"], value_type=int)
    topology = ParameterValue(args["topology"], value_type=str)

    return LaunchDescription([
        *(DeclareLaunchArgument(name, default_value=value) for name, value in defaults.items()),
        Node(
            package="sim_bridge", executable="sim_bridge_node", name="sim_bridge",
            condition=IfCondition(args["use_sim_bridge"]),
            parameters=[{
                "episode": ParameterValue(args["episode"], value_type=str),
                "ego_id": ego_id,
                "rate_hz": 50.0,
            }],
        ),
        Node(package="odom_estimator", executable="odom_estimator_node", name="odom_estimator",
             parameters=[{"mode": "nominal"}]),
        Node(package="obs_builder", executable="obs_builder_node", name="obs_builder",
             parameters=[{"ego_id": ego_id, "topology": topology}]),
        Node(package="policy_node", executable="policy_node", name="policy_node",
             parameters=[{"model_path": ParameterValue(args["model_path"], value_type=str)}]),
        Node(
            package="safety_shield", executable="aegis_arbiter_node", name="aegis_arbiter_node",
            parameters=[{
                "ego_id": ego_id,
                "topology": topology,
                "landmark_quadrant": ParameterValue(args["landmark_quadrant"], value_type=str),
                "agent_ids": args["agent_ids"],
                "ttl_ticks": ParameterValue(args["ttl_ticks"], value_type=int),
            }],
        ),
        Node(
            package="safety_shield", executable="shield_adapter_node", name="shield_adapter_node",
            parameters=[{
                "mode": ParameterValue(args["shield_mode"], value_type=str),
                "ego_id": ego_id,
                "topology": topology,
                "entry_arm": ParameterValue(args["entry_arm"], value_type=str),
                "enable_follow": ParameterValue(args["enable_follow"], value_type=bool),
                "enable_brake_envelope": ParameterValue(args["enable_brake_envelope"], value_type=bool),
            }],
        ),
        TimerAction(period=args["duration"], actions=[
            EmitEvent(event=Shutdown(reason="duration elapsed")),
        ]),
    ])
