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
    cup_pair_mode = LaunchConfiguration("cup_pair_mode")
    publish_cup_pair = LaunchConfiguration("publish_cup_pair")
    aruco_layout = LaunchConfiguration("aruco_layout_file")
    wrist_camera = LaunchConfiguration("wrist_camera_device")
    wrist_ibvs = LaunchConfiguration("wrist_ibvs_calibration_file")
    wrist_ibvs_steep = LaunchConfiguration("wrist_ibvs_steep_calibration_file")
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
        DeclareLaunchArgument("show_camera_preview", default_value="false",
                              description="Open separate OpenCV camera preview windows (disabled by default since RViz embeds both feeds)"),
        DeclareLaunchArgument("calibration_file", default_value="", description="Overhead camera tabletop calibration"),
        DeclareLaunchArgument("aruco_layout_file", default_value="",
                              description="Optional tabletop ArUco layout JSON for online overhead extrinsic updates"),
        DeclareLaunchArgument("cup_pair_mode", default_value="false",
                              description="Detect two identical cups (A/B) on /tabletop/cup_pair only"),
        DeclareLaunchArgument("publish_cup_pair", default_value=PythonExpression([
            "'true' if bool('", aruco_layout, "') else 'false'",
        ]), description="Also publish /tabletop/cup_pair alongside /tabletop/detections for RViz pouring"),
        DeclareLaunchArgument("vision_topic", default_value=PythonExpression([
            "'' if '", cup_pair_mode, "'.lower() in ('true', '1') else ("
            "'/tabletop/detections' if '", execute, "'.lower() in ('true','1') or '", camera, "' else '')",
        ])),
        DeclareLaunchArgument("cup_pair_topic", default_value=PythonExpression([
            "'/tabletop/cup_pair' if '", cup_pair_mode, "'.lower() in ('true', '1') or "
            "('", publish_cup_pair, "'.lower() in ('true', '1') and bool('", aruco_layout, "')) else ''",
        ])),
        DeclareLaunchArgument("pour_tilt_deg", default_value="95.0",
                              description="Maximum pouring tilt angle in degrees (45-105)"),
        DeclareLaunchArgument("pour_radial_offset_m", default_value=PythonExpression([
            "'-0.015' if '", execute, "'.lower() in ('true', '1') else '0.0'",
        ]), description="Radial offset in metres applied to the pouring pivot (- = closer to base)"),
        DeclareLaunchArgument("wrist_camera_device", default_value="",
                              description="Optional wrist RGB camera device (e.g. RealSense D435i RGB /dev/v4l/by-path/...)"),
        DeclareLaunchArgument("wrist_ibvs_calibration_file", default_value="",
                              description="Optional wrist IBVS Jacobian calibration JSON for fine alignment"),
        DeclareLaunchArgument("wrist_ibvs_steep_calibration_file", default_value="",
                              description="Optional 45-deg steep wrist IBVS calibration JSON for close-range grasps"),
        DeclareLaunchArgument("wrist_extrinsics_file", default_value="",
                              description="Optional wrist camera 3D hand-eye extrinsics JSON for head/mouth localization"),
        DeclareLaunchArgument("enable_wrist_mouth_detection", default_value="true",
                              description="Enable wrist RealSense RGB-D 3D mouth detection alongside cup IBVS"),
        DeclareLaunchArgument("auto_locate_head_before_serve", default_value="true",
                              description="Automatically scan and lock user mouth 3D pose with wrist D435i before serving"),
        DeclareLaunchArgument("wrist_vision_topic", default_value=PythonExpression([
            "'/wrist/detections' if bool('", wrist_camera, "') or bool('", wrist_ibvs, "') or bool('", wrist_ibvs_steep, "') else ''",
        ])),
        DeclareLaunchArgument("grasp_pitch_deg", default_value="0.0",
                              description="Grasp pitch angle in degrees (0=auto recommended, 20-75=manual)"),
        DeclareLaunchArgument("grasp_z_offset_m", default_value="0.0",
                              description="Vertical offset in metres added to grasp height (e.g. 0.010 for wrist camera droop)"),
        DeclareLaunchArgument("serve_z_offset_m", default_value="0.0",
                              description="Independent vertical trim in metres for the cup rim at the serving pose"),
        DeclareLaunchArgument("place_z_offset_m", default_value="0.0",
                              description="Vertical offset in metres added to tray release height (e.g. 0.028 for gentle drop)"),
        DeclareLaunchArgument("grasp_radial_offset_m", default_value="0.0",
                              description="Radial forward offset in metres along cup direction at grasp (+ = reach further forward)"),
        DeclareLaunchArgument("motion_speed_scale", default_value="1.0",
                              description="Arm motion speed multiplier (0.5 = 50% slow, 1.0 = default, 2.5 = 250% fast)"),
        DeclareLaunchArgument("grasp_close_margin_m", default_value="0.008",
                              description="Gripper per-jaw closing margin below cup nominal radius in metres"),
        DeclareLaunchArgument("allow_soft_cup_grasp", default_value="false",
                              description="Proceed to lift after reaching grasp target width even if flexible cup torque < 0.35 Nm"),
        DeclareLaunchArgument("auto_home_after_transfer", default_value="true",
                              description="Automatically return the physical arm to home after placing the cup on the tray"),
        DeclareLaunchArgument("enable_voice", default_value="true",
                              description="Launch offline Whisper voice controller for cup transfer"),
        DeclareLaunchArgument("voice_model_size", default_value="small",
                              description="Offline faster-whisper model size (e.g. small, base)"),
        DeclareLaunchArgument("voice_llm_language", default_value="zh",
                              description="Whisper language code when routing voice to LLM (e.g. zh, en, or empty for auto)"),
        DeclareLaunchArgument("enable_llm", default_value="true",
                              description="Launch local Ollama LLM natural-language action planner"),
        DeclareLaunchArgument("llm_model", default_value="qwen3:8b",
                              description="Local Ollama model tag for natural-language robot control"),
        DeclareLaunchArgument("llm_confirm_policy", default_value="none",
                              description="Confirmation policy for LLM actions (none, high_risk, all)"),
        DeclareLaunchArgument("enable_user_vision", default_value="true",
                              description="Launch front-camera hand gesture and facial action controller"),
        DeclareLaunchArgument("user_camera_device", default_value="",
                              description="Optional front user-facing camera device (auto-excludes overhead and RealSense)"),
        DeclareLaunchArgument("start_gesture_enabled", default_value="false",
                              description="Enable hand gesture recognition immediately at launch"),
        DeclareLaunchArgument("start_face_enabled", default_value="false",
                              description="Enable facial action recognition immediately at launch"),
        DeclareLaunchArgument("tray_rim_height_m", default_value="0.020"),
        DeclareLaunchArgument("user_settings_file", default_value="",
                              description="Optional JSON file for persisting panel parameter adjustments across restarts"),
        DeclareLaunchArgument("user_settings_profile", default_value="",
                              description="Profile key in user_settings_file (e.g. sim, real_dual, real_overhead)"),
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
                         "aruco_layout_file": LaunchConfiguration("aruco_layout_file"),
                         "use_orange_cup_marker": True,
                         "cup_pair_mode": ParameterValue(cup_pair_mode, value_type=bool),
                         "publish_cup_pair": ParameterValue(publish_cup_pair, value_type=bool),
                         "show_preview": ParameterValue(
                             LaunchConfiguration("show_camera_preview"), value_type=bool),
                         "tray_rim_height_m": ParameterValue(LaunchConfiguration("tray_rim_height_m"), value_type=float)}],
        ),
        Node(
            package="rebotarm_vision", executable="wrist_detector_node", output="screen",
            condition=IfCondition(PythonExpression(["bool('", wrist_camera, "')"])),
            parameters=[{"camera_device": PythonExpression([
                             "'' if '", wrist_camera, "'.lower() == 'auto' else '", wrist_camera, "'",
                         ]),
                         "ibvs_calibration_file": wrist_ibvs,
                         "steep_ibvs_calibration_file": wrist_ibvs_steep,
                         "enable_mouth_detection": ParameterValue(
                             LaunchConfiguration("enable_wrist_mouth_detection"), value_type=bool),
                         "show_preview": ParameterValue(
                             LaunchConfiguration("show_camera_preview"), value_type=bool)}],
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
                "cup_pair_topic": ParameterValue(LaunchConfiguration("cup_pair_topic"), value_type=str),
                "pour_tilt_deg": ParameterValue(LaunchConfiguration("pour_tilt_deg"), value_type=float),
                "pour_radial_offset_m": ParameterValue(LaunchConfiguration("pour_radial_offset_m"), value_type=float),
                "wrist_vision_topic": ParameterValue(LaunchConfiguration("wrist_vision_topic"), value_type=str),
                "wrist_ibvs_calibration_file": ParameterValue(wrist_ibvs, value_type=str),
                "wrist_ibvs_steep_calibration_file": ParameterValue(wrist_ibvs_steep, value_type=str),
                "wrist_extrinsics_file": ParameterValue(LaunchConfiguration("wrist_extrinsics_file"), value_type=str),
                "auto_locate_head_before_serve": ParameterValue(
                    LaunchConfiguration("auto_locate_head_before_serve"), value_type=bool),
                "grasp_pitch_deg": ParameterValue(LaunchConfiguration("grasp_pitch_deg"), value_type=float),
                "grasp_z_offset_m": ParameterValue(LaunchConfiguration("grasp_z_offset_m"), value_type=float),
                "serve_z_offset_m": ParameterValue(LaunchConfiguration("serve_z_offset_m"), value_type=float),
                "place_z_offset_m": ParameterValue(LaunchConfiguration("place_z_offset_m"), value_type=float),
                "grasp_radial_offset_m": ParameterValue(LaunchConfiguration("grasp_radial_offset_m"), value_type=float),
                "motion_speed_scale": ParameterValue(LaunchConfiguration("motion_speed_scale"), value_type=float),
                "grasp_close_margin_m": ParameterValue(LaunchConfiguration("grasp_close_margin_m"), value_type=float),
                "allow_soft_cup_grasp": ParameterValue(LaunchConfiguration("allow_soft_cup_grasp"), value_type=bool),
                "auto_home_after_transfer": ParameterValue(LaunchConfiguration("auto_home_after_transfer"), value_type=bool),
                "user_settings_file": ParameterValue(LaunchConfiguration("user_settings_file"), value_type=str),
                "user_settings_profile": ParameterValue(LaunchConfiguration("user_settings_profile"), value_type=str),
            }],
        ),
        Node(
            package="rebotarm_voice", executable="assistive_voice_node",
            namespace="cup_transfer", output="screen",
            condition=IfCondition(LaunchConfiguration("enable_voice")),
            parameters=[{
                "cup_namespace": "cup_transfer",
                "model_size": LaunchConfiguration("voice_model_size"),
                "model_device": "cpu",
                "compute_type": "int8",
                "route_to_llm": ParameterValue(LaunchConfiguration("enable_llm"), value_type=bool),
                "llm_language": LaunchConfiguration("voice_llm_language"),
            }],
        ),
        Node(
            package="rebotarm_voice", executable="assistive_llm_node",
            namespace="cup_transfer", output="screen",
            condition=IfCondition(LaunchConfiguration("enable_llm")),
            parameters=[{
                "cup_namespace": "cup_transfer",
                "model": LaunchConfiguration("llm_model"),
                "confirm_policy": LaunchConfiguration("llm_confirm_policy"),
            }],
        ),
        Node(
            package="rebotarm_vision", executable="assistive_vision_node",
            namespace="cup_transfer", output="screen",
            condition=IfCondition(LaunchConfiguration("enable_user_vision")),
            parameters=[{
                "cup_namespace": "cup_transfer",
                "camera_device": LaunchConfiguration("user_camera_device"),
                "start_gesture_enabled": ParameterValue(
                    LaunchConfiguration("start_gesture_enabled"), value_type=bool
                ),
                "start_face_enabled": ParameterValue(
                    LaunchConfiguration("start_face_enabled"), value_type=bool
                ),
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
