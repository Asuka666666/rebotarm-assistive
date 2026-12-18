"""Dry simulation only. No controller, arm driver or motor command topics."""
from pathlib import Path
import subprocess
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent
from launch.conditions import IfCondition
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    bringup = Path(get_package_share_directory("rebotarm_bringup"))
    share = Path(get_package_share_directory("rebotarm_assistive_sim"))
    urdf = bringup / "description/DM/urdf/ReBot_Arm_DM.urdf"
    description = subprocess.check_output(
        [sys.executable, str(bringup / "launch/rviz_urdf_compat.py"), str(urdf)], text=True)
    return LaunchDescription([
        DeclareLaunchArgument("use_rviz", default_value="true"),
        DeclareLaunchArgument("use_vision", default_value="false"),
        Node(package="rebotarm_assistive_sim", executable="cup_pour", namespace="cup_pour",
             parameters=[{"use_vision": ParameterValue(LaunchConfiguration("use_vision"), value_type=bool)}]),
        Node(package="robot_state_publisher", executable="robot_state_publisher", namespace="cup_pour",
             parameters=[{"robot_description": description, "frame_prefix": "pour_sim/"}]),
        Node(package="rviz2", executable="rviz2", arguments=["-d", str(share / "rviz/cup_pour.rviz")],
             condition=IfCondition(LaunchConfiguration("use_rviz")),
             on_exit=[EmitEvent(event=Shutdown(reason="Preview closed"))]),
    ])
