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
    robot_description = subprocess.check_output(
        [sys.executable, str(bringup / "launch/rviz_urdf_compat.py"), str(urdf)],
        text=True,
    )
    positions = {"cup_x": "0.32", "cup_y": "-0.135", "tray_x": "0.35", "tray_y": "0.135"}
    return LaunchDescription([
        *[DeclareLaunchArgument(name, default_value=value, description="Coordinate in base_link, metres")
          for name, value in positions.items()],
        DeclareLaunchArgument("auto_start", default_value="true", description="Start the first transfer on launch"),
        DeclareLaunchArgument("use_rviz", default_value="true", description="Show the physics scene in RViz"),
        Node(
            package="rebotarm_assistive_sim", executable="cup_transfer",
            namespace="cup_transfer", output="screen",
            parameters=[{
                **{name: ParameterValue(LaunchConfiguration(name), value_type=float) for name in positions},
                "auto_start": ParameterValue(LaunchConfiguration("auto_start"), value_type=bool),
            }],
        ),
        Node(
            package="robot_state_publisher", executable="robot_state_publisher",
            namespace="cup_transfer", parameters=[{"robot_description": robot_description}],
        ),
        Node(
            package="rviz2", executable="rviz2",
            arguments=["-d", str(share / "rviz/cup_transfer.rviz")],
            condition=IfCondition(LaunchConfiguration("use_rviz")),
            on_exit=[EmitEvent(event=Shutdown(reason="Cup transfer RViz window closed"))],
        ),
    ])
