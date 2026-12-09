from pathlib import Path
import subprocess
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    bringup = Path(get_package_share_directory("rebotarm_bringup"))
    share = Path(get_package_share_directory("rebotarm_assistive_sim"))
    urdf = bringup / "description/DM/urdf/ReBot_Arm_DM.urdf"
    robot_description = subprocess.check_output(
        [sys.executable, str(bringup / "launch/rviz_urdf_compat.py"), str(urdf)],
        text=True,
    )
    positions = {"cup_x": "0.32", "cup_y": "-0.135", "tray_x": "0.35", "tray_y": "0.135"}
    sync_hardware = LaunchConfiguration("sync_hardware")
    use_moveit = LaunchConfiguration("use_moveit")
    execute = LaunchConfiguration("execute_hardware")
    live = PythonExpression(["'", sync_hardware, "'.lower() in ('true', '1') or '",
                             execute, "'.lower() in ('true', '1')"])
    arm_namespace = LaunchConfiguration("arm_namespace")
    hardware_stop = PythonExpression([
        "'/", arm_namespace, "/safety_stop' if ", live, " else ''",
    ])
    camera = LaunchConfiguration("camera_device")
    return LaunchDescription([
        *[DeclareLaunchArgument(name, default_value=value, description="Coordinate in base_link, metres")
          for name, value in positions.items()],
        DeclareLaunchArgument("auto_start", default_value="false", description="Start a transfer once inputs are ready"),
        DeclareLaunchArgument("use_rviz", default_value="true", description="Show the physics scene in RViz"),
        DeclareLaunchArgument("use_moveit", default_value="true", description="Plan with the DM MoveIt 2 hardware configuration"),
        DeclareLaunchArgument("sync_hardware", default_value="false",
                              description="Use live joints as the start state and display hardware feedback"),
        DeclareLaunchArgument("execute_hardware", default_value="false",
                              description="Return the physical arm to home, then preview and execute the transfer"),
        DeclareLaunchArgument("arm_namespace", default_value="rebotarm"),
        DeclareLaunchArgument("hardware_joint_states_topic", default_value=["/", arm_namespace, "/joint_states"],
                              description="JointState topic for the physical arm"),
        DeclareLaunchArgument("camera_device", default_value="", description="Optional overhead camera device"),
        DeclareLaunchArgument("show_camera_preview", default_value=LaunchConfiguration("use_rviz"),
                              description="Open the overhead camera preview when the detector is launched"),
        DeclareLaunchArgument("vision_topic", default_value=PythonExpression([
            "'/tabletop/detections' if '", execute, "'.lower() in ('true','1') or '", camera, "' else ''",
        ])),
        DeclareLaunchArgument("calibration_file", default_value="", description="Overhead camera tabletop calibration"),
        DeclareLaunchArgument("tray_rim_height_m", default_value="0.020"),
        GroupAction([IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(Path(get_package_share_directory("rebotarm_moveit_config"))
                                               / "launch/hardware.launch.py")),
            condition=IfCondition(use_moveit),
            launch_arguments={"model": "dm", "use_rviz": "false", "publish_state_tf": "false",
                              "joint_states_topic": "/cup_transfer/planning_joint_states",
                              "allow_trajectory_execution": "false"}.items(),
        )]),
        Node(
            package="rebotarm_vision", executable="tabletop_detector_node", output="screen",
            condition=IfCondition(PythonExpression(["bool('", camera, "')"])),
            parameters=[{"camera_device": camera, "calibration_file": LaunchConfiguration("calibration_file"),
                         "use_orange_cup_marker": True, "show_preview": ParameterValue(
                             LaunchConfiguration("show_camera_preview"), value_type=bool),
                         "tray_rim_height_m": ParameterValue(LaunchConfiguration("tray_rim_height_m"), value_type=float)}],
        ),
        Node(
            package="rebotarm_assistive_sim", executable="cup_transfer",
            namespace="cup_transfer", output="screen",
            parameters=[{
                **{name: ParameterValue(LaunchConfiguration(name), value_type=float) for name in positions},
                "auto_start": ParameterValue(LaunchConfiguration("auto_start"), value_type=bool),
                "hardware_stop_service": ParameterValue(hardware_stop, value_type=str),
                "use_moveit": ParameterValue(use_moveit, value_type=bool),
                "sync_hardware": ParameterValue(live, value_type=bool),
                "execute_hardware": ParameterValue(execute, value_type=bool),
                "hardware_joint_states_topic": LaunchConfiguration("hardware_joint_states_topic"),
                "arm_namespace": arm_namespace,
                "vision_topic": ParameterValue(LaunchConfiguration("vision_topic"), value_type=str),
            }],
        ),
        Node(
            package="robot_state_publisher", executable="robot_state_publisher",
            namespace="cup_transfer", parameters=[{"robot_description": robot_description}],
        ),
        Node(
            package="robot_state_publisher", executable="robot_state_publisher",
            namespace="cup_transfer/hardware", condition=IfCondition(live),
            parameters=[{"robot_description": robot_description, "frame_prefix": "hardware/"}],
            remappings=[("joint_states", PythonExpression([
                "'/cup_transfer/hardware/joint_states' if '", use_moveit, "'.lower() in ('true', '1') else '",
                LaunchConfiguration("hardware_joint_states_topic"), "'",
            ]))],
        ),
        Node(
            package="tf2_ros", executable="static_transform_publisher", namespace="cup_transfer/hardware",
            condition=IfCondition(live),
            arguments=["--frame-id", "base_link", "--child-frame-id", "hardware/base_link"],
        ),
        Node(
            package="rviz2", executable="rviz2",
            arguments=["-d", str(share / "rviz/cup_transfer.rviz")],
            condition=IfCondition(LaunchConfiguration("use_rviz")),
            on_exit=[EmitEvent(event=Shutdown(reason="Cup transfer RViz window closed"))],
        ),
    ])
