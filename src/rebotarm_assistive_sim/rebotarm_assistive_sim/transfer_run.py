"""Run a planned cup transfer in MuJoCo, optionally with the physical controller."""

import json
import math
from pathlib import Path
import threading
import time
from types import SimpleNamespace

from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory, GripperCommand
import mujoco
import numpy as np
from ament_index_python.packages import get_package_share_directory
from rcl_interfaces.msg import ParameterType, SetParametersResult
from rcl_interfaces.srv import GetParameters
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rebotarm_msgs.msg import ArmStatus, JointMotorState
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
import yaml

from .atomic_primitives import (
    MIN_CUP_SEPARATION_M,
    TABLE_REGION_COORDS_M,
    clamp_table_xy,
    find_free_table_spot,
    validate_air_xyz,
)
from .moveit_transfer import (
    DEFAULT_MOUTH_SAFETY_DIST_M,
    DEFAULT_RADIAL_PITCH_DEG,
    HOME,
    MAX_GRASP_PITCH_DEG,
    MAX_MOUTH_SAFETY_DIST_M,
    MAX_SPEED_SCALE,
    MIN_GRASP_PITCH_DEG,
    MIN_MOUTH_SAFETY_DIST_M,
    MIN_SPEED_SCALE,
    SIDE_PUSH_MAX_PITCH_DEG,
    GraspAngleRecommendation,
    MoveItTransfer,
    effective_place_radial_offset,
    effective_radial_offset,
    effective_z_offset,
    joint_state,
    recommend_grasp_pitch,
    validate_serve_z_offset,
)
from .physics import (
    ARM_JOINTS,
    CUP_BOTTOM_RADIUS,
    CUP_HEIGHT,
    CUP_RIM_RADIUS,
    DT,
    GRASP_HEIGHT,
    OPEN,
    TABLE_HALF,
    TABLE_XY,
    TRAY_HALF,
    CupTransfer,
    point_inside_tray,
)
from .pour_target import PairSnapshot, PairWindow, stamp_ns
from .pouring import match_relocated_pair, plan_pour_layout, plan_relative_pour

HARDWARE_POSITION_TOLERANCE = 0.045
HOME_POSITION_TOLERANCE = 0.060
OBJECT_SHIFT_TOLERANCE = 0.045  # m; tolerates ArUco/glint jitter while still catching real cup/tray moves
GRASP_EFFORT = 0.35  # Nm of gripper motor feedback
GRASP_CLOSE_MARGIN = 0.008  # m per jaw below the cup's nominal radius
GRASP_RADIUS = CUP_BOTTOM_RADIUS + (CUP_RIM_RADIUS - CUP_BOTTOM_RADIUS) * GRASP_HEIGHT / CUP_HEIGHT
METRES_PER_MOTOR_RAD = 0.01  # nominal DM rack travel for each finger
PHASE_LABELS = {
    "Open": "张开夹爪",
    "Transit": "移动至预抓取位",
    "PrePushLower": "侧推前下降",
    "HorizontalPushIn": "水平侧推对准",
    "Approach": "下降接近杯子",
    "Grasp": "闭合夹爪抓取",
    "Lift": "垂直抬升",
    "Transfer": "搬运至托盘上方",
    "Lower": "下降放置杯子",
    "Release": "松开夹爪",
    "Retreat": "垂直撤离",
    "Settle": "静置确认",
    "Home": "自动回正",
    "TransferToMouth": "平稳抬升至嘴部前方",
    "NearFaceApproach": "近脸安全限速接近",
    "HoldAtMouth": "嘴边稳态保持（请饮水）",
    "MoveToAirHold": "平稳移至空中悬停位",
    "HoldInAir": "空中稳态保持",
    "MoveHeldCup": "空中移动手中杯子",
    "PlaceTransfer": "携杯移至放置位上方",
    "NearFaceRetract": "近脸安全限速后撤",
    "ReturnTransfer": "携杯返回桌面",
    "HeadObserve": "移动至头部观测位",
    "Clearance": "抬升至安全倒水高度",
    "Carry": "平稳移至目标杯上方",
    "Tilt": "缓慢倾倒",
    "Upright": "缓慢回正",
    "Return": "携杯返回原位上方",
    "Descend": "下降至放杯预备位",
}

HEAD_LOCK_TTL_SEC = 15.0
MOUTH_X_BOUNDS = (0.25, 1.10)
MOUTH_Y_BOUNDS = (-0.50, 0.50)
MOUTH_Z_BOUNDS = (0.15, 0.78)


class TransferRun:
    grasp_pitch_deg = 0.0
    grasp_z_offset_m = 0.0
    serve_z_offset_m = 0.0
    place_z_offset_m = 0.0
    grasp_radial_offset_m = 0.0
    motion_speed_scale = 1.0
    grasp_close_margin_m = GRASP_CLOSE_MARGIN
    allow_soft_cup_grasp = False
    auto_home_after_transfer = True
    auto_locate_head_before_serve = True
    wrist_ibvs = None
    wrist_ibvs_steep = None
    wrist_extrinsics = None
    wrist_has_depth = False
    head_lock_source = "manual"
    head_locked_at = None
    head_locked_xyz = None
    head_locked_spread_m = None
    live_mouth_base = None
    error_reason = ""
    in_motion = False
    mouth_context = None
    cup_pair_topic = ""
    pour_tilt_deg = 95.0
    pour_radial_offset_m = 0.0

    def __init__(self, node, urdf, use_feedback):
        self.node = node
        self.urdf = urdf
        self.use_feedback = use_feedback
        self.stop = threading.Event()
        self.lock = threading.RLock()
        self.vision_lock = threading.RLock()
        self.thread = None
        self.stage = ""
        self.message = ""
        self.error_reason = ""
        self.segment = None
        self.arm_state = None
        self.motor = None
        self.status = None
        self.objects = {}
        self.locked_objects = None
        self.pair_window = PairWindow(window_ns=1_000_000_000)
        self.locked_pair = None
        self.last_pair_info = None
        self._pair_display_cache = None
        self._last_ibvs_tangential_m = 0.0
        self.last_detection_stamp = -1
        self.wrist_cup = None
        self.wrist_mouth = None
        self.wrist_has_depth = False
        self.last_wrist_stamp = -1
        self.head_lock_source = "manual"
        self.head_locked_at = None
        self.head_locked_xyz = None
        self.head_locked_spread_m = None
        self.live_mouth_base = None
        self._fk_lock = threading.Lock()
        self._fk_sim = None
        self._fk_data = None
        self.sent_motion = False
        self.in_motion = False
        self.mouth_context = None
        self.completed_seq = 0
        self._recommend_sim = None
        self._recommend_cache = None
        node.declare_parameter("hardware_joint_states_topic", "/rebotarm/joint_states")
        node.declare_parameter("vision_topic", "")
        node.declare_parameter("cup_pair_topic", "")
        node.declare_parameter("pour_tilt_deg", 95.0)
        node.declare_parameter("pour_radial_offset_m", 0.0)
        node.declare_parameter("wrist_vision_topic", "")
        node.declare_parameter("wrist_ibvs_calibration_file", "")
        node.declare_parameter("wrist_ibvs_steep_calibration_file", "")
        node.declare_parameter("wrist_extrinsics_file", "")
        node.declare_parameter("auto_locate_head_before_serve", True)
        node.declare_parameter("serve_z_offset_m", 0.0)
        node.declare_parameter("grasp_pitch_deg", 0.0)
        node.declare_parameter("grasp_z_offset_m", 0.0)
        node.declare_parameter("place_z_offset_m", 0.0)
        node.declare_parameter("grasp_radial_offset_m", 0.0)
        node.declare_parameter("motion_speed_scale", 1.0)
        node.declare_parameter("grasp_close_margin_m", GRASP_CLOSE_MARGIN)
        node.declare_parameter("allow_soft_cup_grasp", False)
        node.declare_parameter("auto_home_after_transfer", True)
        node.declare_parameter("arm_namespace", "rebotarm")
        node.declare_parameter("driver_node", "/reBotArmController")
        self.execute = node.get_parameter("execute_hardware").value
        self.vision_topic = node.get_parameter("vision_topic").value
        self.cup_pair_topic = node.get_parameter("cup_pair_topic").value
        self.pour_tilt_deg = float(node.get_parameter("pour_tilt_deg").value)
        if not math.isfinite(self.pour_tilt_deg) or not 45.0 <= self.pour_tilt_deg <= 105.0:
            raise ValueError("pour_tilt_deg must be in [45, 105]")
        self.pour_radial_offset_m = float(node.get_parameter("pour_radial_offset_m").value)
        if not math.isfinite(self.pour_radial_offset_m) or not -0.06 <= self.pour_radial_offset_m <= 0.06:
            raise ValueError("pour_radial_offset_m must be in [-0.06, 0.06]")
        self.wrist_vision_topic = node.get_parameter("wrist_vision_topic").value
        self.grasp_pitch_deg = float(node.get_parameter("grasp_pitch_deg").value)
        if self.grasp_pitch_deg != 0.0 and not MIN_GRASP_PITCH_DEG <= self.grasp_pitch_deg <= MAX_GRASP_PITCH_DEG:
            raise ValueError(
                f"grasp_pitch_deg must be 0 (auto) or in [{MIN_GRASP_PITCH_DEG:.0f}, {MAX_GRASP_PITCH_DEG:.0f}]"
            )
        self.grasp_z_offset_m = float(node.get_parameter("grasp_z_offset_m").value)
        self.place_z_offset_m = float(node.get_parameter("place_z_offset_m").value)
        self.grasp_radial_offset_m = float(node.get_parameter("grasp_radial_offset_m").value)
        self.motion_speed_scale = float(node.get_parameter("motion_speed_scale").value)
        if not math.isfinite(self.motion_speed_scale) or not MIN_SPEED_SCALE <= self.motion_speed_scale <= MAX_SPEED_SCALE:
            raise ValueError(f"motion_speed_scale must be in [{MIN_SPEED_SCALE}, {MAX_SPEED_SCALE}]")
        self.grasp_close_margin_m = float(node.get_parameter("grasp_close_margin_m").value)
        self.allow_soft_cup_grasp = bool(node.get_parameter("allow_soft_cup_grasp").value)
        self.auto_home_after_transfer = bool(node.get_parameter("auto_home_after_transfer").value)
        self.auto_locate_head_before_serve = bool(node.get_parameter("auto_locate_head_before_serve").value)
        self.serve_z_offset_m = validate_serve_z_offset(node.get_parameter("serve_z_offset_m").value)
        node.add_on_set_parameters_callback(self._on_parameters)
        wrist_ibvs_file = node.get_parameter("wrist_ibvs_calibration_file").value
        wrist_ibvs_steep_file = node.get_parameter("wrist_ibvs_steep_calibration_file").value
        wrist_extrinsics_file = node.get_parameter("wrist_extrinsics_file").value
        self.wrist_extrinsics_file = str(wrist_extrinsics_file or "")
        self.wrist_ibvs = None
        self.wrist_ibvs_steep = None
        try:
            from rebotarm_vision.wrist_mouth_detector import WristCameraExtrinsics
            if wrist_extrinsics_file:
                self.wrist_extrinsics = WristCameraExtrinsics.load(wrist_extrinsics_file)
                node.get_logger().info(
                    f"Wrist camera extrinsics loaded ({wrist_extrinsics_file}, "
                    f"t={self.wrist_extrinsics.translation_m}, rpy={self.wrist_extrinsics.rpy_deg})"
                )
            else:
                self.wrist_extrinsics = None if self.execute else WristCameraExtrinsics()
        except Exception as exc:
            self.wrist_extrinsics = None
            node.get_logger().warning(f"Wrist mouth extrinsics unavailable: {exc}")
        if wrist_ibvs_file and Path(wrist_ibvs_file).is_file():
            from rebotarm_vision.wrist_cup_detector import WristIBVSCalibration
            self.wrist_ibvs = WristIBVSCalibration.load(wrist_ibvs_file)
            if not self.wrist_vision_topic:
                self.wrist_vision_topic = "/wrist/detections"
            node.get_logger().info(
                f"Wrist IBVS enabled ({wrist_ibvs_file}, pitch={self.wrist_ibvs.obs_pitch_deg:.0f}deg, "
                f"tol={self.wrist_ibvs.stop_tolerance_px:.1f}px, max_iters={self.wrist_ibvs.max_iterations})"
            )
        if wrist_ibvs_steep_file and Path(wrist_ibvs_steep_file).is_file():
            from rebotarm_vision.wrist_cup_detector import WristIBVSCalibration
            self.wrist_ibvs_steep = WristIBVSCalibration.load(wrist_ibvs_steep_file)
            if not self.wrist_vision_topic:
                self.wrist_vision_topic = "/wrist/detections"
            node.get_logger().info(
                f"Steep Wrist IBVS enabled ({wrist_ibvs_steep_file}, pitch={self.wrist_ibvs_steep.obs_pitch_deg:.0f}deg, "
                f"z={self.wrist_ibvs_steep.obs_height_m*1000:.0f}mm, tol={self.wrist_ibvs_steep.stop_tolerance_px:.1f}px)"
            )
        self.gripper_zero_m = 0.0
        if use_feedback:
            path = Path(get_package_share_directory("rebotarm_bringup")) / "config/rebotarm_hardware.yaml"
            limits = yaml.safe_load(path.read_text(encoding="utf-8"))["models"]["dm"]["overrides"]["gripper"]["position_limits"]
            if "max_open_finger_m" in limits:
                q_open = float(limits["max_open_finger_m"])
                motor_open = float(limits["max_open"])
                if not 0.0 < q_open <= 0.05 or not math.isfinite(motor_open):
                    raise ValueError("Invalid DM gripper opening calibration")
                self.gripper_zero_m = q_open + METRES_PER_MOTOR_RAD * motor_open
        prefix = "/" + node.get_parameter("arm_namespace").value.strip("/")
        self.group = ReentrantCallbackGroup()
        self.planner = MoveItTransfer(node, self.group, self._wait)
        self.planner.speed_scale = self.motion_speed_scale
        self.planning_joints = node.create_publisher(JointState, "planning_joint_states", 10)
        if use_feedback:
            self.visual_joints = node.create_publisher(JointState, "hardware/joint_states", qos_profile_sensor_data)
            node.create_subscription(JointState, node.get_parameter("hardware_joint_states_topic").value,
                                     self._joints, qos_profile_sensor_data, callback_group=self.group)
        if self.vision_topic:
            node.create_subscription(String, self.vision_topic, self._detections, qos_profile_sensor_data,
                                     callback_group=self.group)
        if self.cup_pair_topic:
            node.create_subscription(String, self.cup_pair_topic, self._cup_pair, qos_profile_sensor_data,
                                     callback_group=self.group)
        if self.wrist_vision_topic:
            node.create_subscription(String, self.wrist_vision_topic, self._wrist_detections, qos_profile_sensor_data,
                                     callback_group=self.group)
        if self.execute:
            if not use_feedback or not (self.vision_topic or self.cup_pair_topic) or node.hardware_stop_client is None:
                raise ValueError("Physical execution requires hardware feedback, calibrated detections and software stop")
            self.arm = ActionClient(node, FollowJointTrajectory, prefix + "/follow_joint_trajectory",
                                    callback_group=self.group)
            self.jaw = ActionClient(node, GripperCommand, prefix + "/gripper/command", callback_group=self.group)
            self.release = node.create_client(Trigger, prefix + "/safety_release", callback_group=self.group)
            self.enable = node.create_client(Trigger, prefix + "/enable", callback_group=self.group)
            self.disable = node.create_client(Trigger, prefix + "/disable", callback_group=self.group)
            driver_node = node.get_parameter("driver_node").value.rstrip("/")
            self.driver_parameters = node.create_client(GetParameters, driver_node + "/get_parameters",
                                                        callback_group=self.group)
            node.create_subscription(ArmStatus, prefix + "/arm_status",
                                     lambda msg: setattr(self, "status", (time.monotonic(), msg)),
                                     QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
                                     callback_group=self.group)
            node.create_subscription(JointMotorState, prefix + "/gripper/state",
                                     lambda msg: setattr(self, "motor", (time.monotonic(), msg)),
                                     qos_profile_sensor_data, callback_group=self.group)

    def _on_parameters(self, params):
        updates = {}
        for param in params:
            name, value = param.name, param.value
            if name == "grasp_pitch_deg":
                val = float(value)
                if not math.isfinite(val) or (val != 0.0 and not MIN_GRASP_PITCH_DEG <= val <= MAX_GRASP_PITCH_DEG):
                    return SetParametersResult(
                        successful=False,
                        reason=f"grasp_pitch_deg 须为 0（自动）或在 {MIN_GRASP_PITCH_DEG:.0f}~{MAX_GRASP_PITCH_DEG:.0f}° 之间",
                    )
                updates[name] = val
            elif name in ("grasp_z_offset_m", "place_z_offset_m"):
                val = float(value)
                if not math.isfinite(val) or not -0.05 <= val <= 0.12:
                    return SetParametersResult(successful=False, reason=f"{name} 须在 -0.05~0.12 m 之间")
                updates[name] = val
            elif name == "grasp_radial_offset_m":
                val = float(value)
                if not math.isfinite(val) or not -0.035 <= val <= 0.050:
                    return SetParametersResult(successful=False, reason="grasp_radial_offset_m 须在 -35~+50 mm 之间")
                updates[name] = val
            elif name == "motion_speed_scale":
                val = float(value)
                if not math.isfinite(val) or not MIN_SPEED_SCALE <= val <= MAX_SPEED_SCALE:
                    return SetParametersResult(
                        successful=False,
                        reason=f"motion_speed_scale 须在 {MIN_SPEED_SCALE * 100:.0f}%~{MAX_SPEED_SCALE * 100:.0f}% 之间",
                    )
                updates[name] = val
            elif name == "serve_z_offset_m":
                try:
                    updates[name] = validate_serve_z_offset(value)
                except (ValueError, TypeError) as exc:
                    return SetParametersResult(successful=False, reason=str(exc))
            elif name == "grasp_close_margin_m":
                val = float(value)
                if not math.isfinite(val) or not 0.0 <= val <= 0.025:
                    return SetParametersResult(successful=False, reason="grasp_close_margin_m 须在 0~0.025 m 之间")
                updates[name] = val
            elif name == "pour_tilt_deg":
                val = float(value)
                if not math.isfinite(val) or not 45.0 <= val <= 105.0:
                    return SetParametersResult(successful=False, reason="pour_tilt_deg 须在 45~105° 之间")
                updates[name] = val
            elif name == "pour_radial_offset_m":
                val = float(value)
                if not math.isfinite(val) or not -0.06 <= val <= 0.06:
                    return SetParametersResult(successful=False, reason="pour_radial_offset_m 须在 -60~+60 mm 之间")
                updates[name] = val
            elif name in ("allow_soft_cup_grasp", "auto_home_after_transfer", "auto_locate_head_before_serve"):
                updates[name] = bool(value)
        changed = {}
        for name, val in updates.items():
            prev = getattr(self, name, None)
            if isinstance(val, float) and isinstance(prev, (int, float)):
                if abs(val - float(prev)) > 1e-9:
                    changed[name] = val
            elif prev != val:
                changed[name] = val
            setattr(self, name, val)
        if "motion_speed_scale" in updates:
            self.planner.speed_scale = float(self.motion_speed_scale)
        if changed and hasattr(self.node, "persist_user_settings"):
            self.node.persist_user_settings(changed)
        if updates:
            self._recommend_cache = None
            if hasattr(self.node, "_scene_dirty"):
                self.node._scene_dirty = True
            summary = ", ".join(f"{k}={v}" for k, v in updates.items())
            self.node.get_logger().info(f"Updated transfer parameters: {summary}")
        return SetParametersResult(successful=True)

    def recommend_angle(
        self,
        pick,
        tray,
        *,
        target=None,
        pick_on_tray=None,
        place_on_tray=None,
        exact=False,
    ):
        if pick is None or tray is None:
            return GraspAngleRecommendation(None, "", "等待识别杯子和托盘", 0.0, 0.0)
        place_xy = tray if target is None else target
        if pick_on_tray is None:
            pick_on_tray = point_inside_tray(pick, tray, margin=0.002)
        if place_on_tray is None:
            place_on_tray = (target is None) or point_inside_tray(place_xy, tray, margin=0.004)
        prefer_side_push = (not self.execute) or (self.wrist_ibvs is not None)
        auto_radial_comp = bool(self.execute)
        if exact:
            q_xy = lambda v: round(float(v), 3)
        else:
            # Quantize UI recommendation lookup to 5 mm so minor overhead camera jitter
            # does not trigger repeated MuJoCo IK sweeps on every frame.
            q_xy = lambda v: round(float(v) * 200.0) / 200.0
        key = (
            q_xy(pick[0]), q_xy(pick[1]),
            q_xy(place_xy[0]), q_xy(place_xy[1]),
            round(float(self.grasp_z_offset_m), 3), round(float(self.place_z_offset_m), 3),
            round(float(self.grasp_radial_offset_m), 3),
            prefer_side_push,
            auto_radial_comp,
            bool(pick_on_tray),
            bool(place_on_tray),
        )
        if self._recommend_cache is not None and self._recommend_cache[0] == key:
            return self._recommend_cache[1]
        if self._recommend_sim is None:
            self._recommend_sim = CupTransfer(
                self.urdf, (0.32, -0.135), (0.35, 0.135), local_plan=False, moveit_home=True, table_only=True,
            )
        rec = recommend_grasp_pitch(
            self._recommend_sim, pick, place_xy,
            grasp_z_offset_m=self.grasp_z_offset_m,
            place_z_offset_m=self.place_z_offset_m,
            grasp_radial_offset_m=self.grasp_radial_offset_m,
            prefer_side_push=prefer_side_push,
            auto_radial_compensation=auto_radial_comp,
            pick_on_tray=bool(pick_on_tray),
            place_on_tray=bool(place_on_tray),
        )
        self._recommend_cache = (key, rec)
        return rec

    def _resolve_grasp_pitch(self, pick, tray, *, target=None, pick_on_tray=None, place_on_tray=None):
        if self.grasp_pitch_deg > 0.0:
            return float(self.grasp_pitch_deg), False
        rec = self.recommend_angle(
            pick, tray, target=target, pick_on_tray=pick_on_tray, place_on_tray=place_on_tray, exact=True,
        )
        if rec.pitch_deg is None:
            raise RuntimeError(f"当前位置无可行抓取角度（{rec.reason}）")
        return float(rec.pitch_deg), True

    @staticmethod
    def _resolve_goal(pick, tray, *, target_xy=None, relative_delta=None):
        """Resolve and validate placement target XY and whether it lands inside the tray."""
        if relative_delta is not None:
            goal = (round(float(pick[0]) + float(relative_delta[0]), 4),
                    round(float(pick[1]) + float(relative_delta[1]), 4))
        elif target_xy is not None:
            goal = (round(float(target_xy[0]), 4), round(float(target_xy[1]), 4))
        else:
            goal = (float(tray[0]), float(tray[1]))

        if math.hypot(goal[0] - float(pick[0]), goal[1] - float(pick[1])) < 0.018:
            raise RuntimeError("杯子已在目标位置附近，无需重复搬运")
        margin = np.array((CUP_BOTTOM_RADIUS, CUP_BOTTOM_RADIUS))
        if np.any(np.abs(np.asarray(goal) - np.asarray(TABLE_XY)) + margin > np.asarray(TABLE_HALF)):
            raise RuntimeError(
                f"目标位置 ({goal[0] * 100:.1f}, {goal[1] * 100:.1f}) cm 超出桌面范围，请减小步长或换个方向"
            )
        if math.hypot(goal[0], goal[1]) < 0.135:
            raise RuntimeError(
                f"目标位置 ({goal[0] * 100:.1f}, {goal[1] * 100:.1f}) cm 距机械臂底座过近（<13.5 cm），无法放置"
            )
        if point_inside_tray(goal, tray, margin=0.004):
            return goal, True
        overlap_thresh = np.array(TRAY_HALF) + CUP_RIM_RADIUS + 0.014
        if np.all(np.abs(np.asarray(goal) - np.asarray(tray)) < overlap_thresh):
            raise RuntimeError("目标位置会碰到托盘边缘，请调整移动方向、步长或目标点")
        return goal, False

    def _apply_radial_offset(self, pick):
        offset = float(self.grasp_radial_offset_m)
        px, py = float(pick[0]), float(pick[1])
        if abs(offset) < 1e-6:
            return (px, py)
        radius = math.hypot(px, py)
        if radius < 1e-6:
            return (px, py)
        scale = (radius + offset) / radius
        return (px * scale, py * scale)

    def _joints(self, msg):
        positions = dict(zip(msg.name, msg.position))
        if all(name in positions and math.isfinite(positions[name]) for name in ARM_JOINTS):
            opening = positions.get("finger_left")
            opening = OPEN if opening is None else opening + self.gripper_zero_m
            if not math.isfinite(opening):
                return
            arm = np.array([positions[name] for name in ARM_JOINTS])
            opening = float(np.clip(opening, 0.0, 0.05))
            self.arm_state = (time.monotonic(), arm, opening)
            visual = joint_state(arm, opening)
            visual.header = msg.header
            self.visual_joints.publish(visual)

    def _jaw_motor_position(self, finger_position):
        return (self.gripper_zero_m - finger_position) / METRES_PER_MOTOR_RAD

    def _detections(self, msg):
        try:
            data = json.loads(msg.data)
            stamp = data["stamp"]
            captured = int(stamp["sec"]) * 1_000_000_000 + int(stamp["nanosec"])
            coordinates = {}
            for record in data["detections"]:
                label = record["label"]
                if label in ("cup", "tray") and record.get("base_frame") == "base_link":
                    if label in coordinates:
                        return
                    xy = tuple(record["base_xyz_m"][:2])
                    if len(xy) == 2 and all(math.isfinite(v) for v in xy):
                        coordinates[label] = xy
            with self.vision_lock:
                if captured <= self.last_detection_stamp:
                    return
                self.last_detection_stamp = captured
                self.objects.update({label: (captured, xy) for label, xy in coordinates.items()})
        except (KeyError, ValueError, TypeError, OverflowError):
            return

    def _cup_pair(self, msg):
        try:
            data = json.loads(msg.data)
            now_ns = self.node.get_clock().now().nanoseconds
        except (ValueError, TypeError):
            return
        with self.vision_lock:
            self.pair_window.observe(data, now_ns)
            aruco = data.get("aruco_pose") or {}
            marker_ids = aruco.get("marker_ids") or []
            cups = {}
            for rec in data.get("detections") or []:
                cid = rec.get("cup_id")
                if cid in ("A", "B") and rec.get("base_frame") == "base_link":
                    xyz = rec.get("base_xyz_m") or []
                    if len(xyz) >= 2 and all(math.isfinite(float(v)) for v in xyz[:2]):
                        cups[cid] = (float(xyz[0]), float(xyz[1]))
            self.last_pair_info = {
                "stamp_ns": stamp_ns(data) if isinstance(data.get("stamp"), dict) else 0,
                "pair_ready": bool(data.get("pair_ready")),
                "candidate_count": int(data.get("candidate_count", 0)),
                "aruco_live": bool(aruco.get("live")),
                "marker_count": len({int(m) for m in marker_ids}) if isinstance(marker_ids, list) else 0,
                "cups": cups,
            }

    def live_pair_status(self):
        with self.vision_lock:
            if self.locked_pair is not None:
                return {
                    "locked": True,
                    "ready": True,
                    "four_tag_ready": True,
                    "direction": self.locked_pair["direction"],
                    "A_xy_m": list(self.locked_pair["A"]),
                    "B_xy_m": list(self.locked_pair["B"]),
                }
            info = dict(self.last_pair_info) if self.last_pair_info else {}
            now_ns = self.node.get_clock().now().nanoseconds
            try:
                snap = self.pair_window.snapshot(now_ns)
            except ValueError:
                snap = None
        if snap is not None:
            result = {
                "locked": False,
                "ready": True,
                "four_tag_ready": bool(snap.four_tag_ready()),
                "marker_count": int(snap.marker_count),
                "spread_mm": round(snap.spread_m * 1000.0, 2),
                "A_xy_m": [round(float(v), 4) for v in snap.centers[0]],
                "B_xy_m": [round(float(v), 4) for v in snap.centers[1]],
            }
            with self.vision_lock:
                self._pair_display_cache = (time.monotonic(), result)
            return result
        with self.vision_lock:
            cached = self._pair_display_cache
        if cached is not None and (time.monotonic() - cached[0]) <= 1.5:
            return dict(cached[1])
        cups = info.get("cups") or {}
        return {
            "locked": False,
            "ready": False,
            "four_tag_ready": False,
            "marker_count": int(info.get("marker_count", 0)),
            "candidate_count": int(info.get("candidate_count", 0)),
            "aruco_live": bool(info.get("aruco_live", False)),
            "A_xy_m": [round(v, 4) for v in cups["A"]] if "A" in cups else None,
            "B_xy_m": [round(v, 4) for v in cups["B"]] if "B" in cups else None,
        }

    def _fresh_pair(self, *, after_ns=None, require_four_tags=True):
        with self.vision_lock:
            now_ns = self.node.get_clock().now().nanoseconds
            try:
                pair = self.pair_window.snapshot(now_ns, after_ns=after_ns)
            except ValueError as exc:
                raise RuntimeError("等待顶视相机稳定识别 A、B 两个杯子（需 1.0 秒内连续 3 帧有效观测）") from exc
        if require_four_tags and not pair.four_tag_ready():
            raise RuntimeError(
                f"倒水前需 4 个 ArUco 标记同时在线且相对波动 <= 5 mm"
                f"（当前 {pair.marker_count} 个标记，波动 {pair.spread_m * 1000:.1f} mm）"
            )
        return pair

    def _wait_fresh_pair(self, *, after_ns=None, require_four_tags=True, timeout=2.5):
        deadline = time.monotonic() + float(timeout)
        last_error = None
        while True:
            self._check_stop()
            if self.execute:
                self._hardware_ready()
            try:
                return self._fresh_pair(after_ns=after_ns, require_four_tags=require_four_tags)
            except RuntimeError as exc:
                last_error = exc
            if time.monotonic() >= deadline:
                raise RuntimeError(str(last_error))
            time.sleep(0.03)

    def _pair_after_home(self, *, require_four_tags=True):
        settled = self.node.get_clock().now().nanoseconds
        try:
            return self._wait_fresh_pair(after_ns=settled, require_four_tags=require_four_tags, timeout=4.0)
        except RuntimeError as exc:
            raise RuntimeError(f"回正后未收到稳定的双杯定位：{exc}") from exc

    def _check_pair_unchanged(self, source_xy, receiver_xy, direction, *, max_shift_m=0.015):
        pair = self._wait_fresh_pair(require_four_tags=True, timeout=2.5)
        live = pair.resolve(direction)
        src_shift = float(np.linalg.norm(live.source - np.asarray(source_xy, dtype=float)))
        dst_shift = float(np.linalg.norm(live.receiver - np.asarray(receiver_xy, dtype=float)))
        if src_shift > max_shift_m or dst_shift > max_shift_m:
            raise RuntimeError(
                f"规划期间检测到杯子位置变化（源杯 {src_shift * 1000:.1f} mm，目标杯 {dst_shift * 1000:.1f} mm），已停止启动"
            )

    def _verify_pour_return(self, expected_source, expected_receiver, direction):
        finished = self.node.get_clock().now().nanoseconds
        deadline = time.monotonic() + 4.0
        last_pair = None
        while time.monotonic() < deadline:
            self._check_stop()
            self._hardware_ready()
            try:
                pair = self._fresh_pair(after_ns=finished, require_four_tags=False)
            except RuntimeError:
                time.sleep(0.03)
                continue
            last_pair = pair
            live = pair.resolve(direction)
            src_err = float(np.linalg.norm(live.source - np.asarray(expected_source, dtype=float)))
            dst_err = float(np.linalg.norm(live.receiver - np.asarray(expected_receiver, dtype=float)))
            if src_err <= 0.038 and dst_err <= 0.025:
                return
            time.sleep(0.03)
        if last_pair is None:
            raise RuntimeError("俯视相机未确认倒水后两个杯子均已稳妥停放桌面")
        live = last_pair.resolve(direction)
        src_err = float(np.linalg.norm(live.source - np.asarray(expected_source, dtype=float))) * 1000.0
        dst_err = float(np.linalg.norm(live.receiver - np.asarray(expected_receiver, dtype=float))) * 1000.0
        raise RuntimeError(
            f"俯视相机检测到倒水后杯位偏移较大（源杯偏差 {src_err:.1f} mm，目标杯偏差 {dst_err:.1f} mm）"
        )

    def clear_head_lock(self):
        with self.vision_lock:
            self.head_lock_source = "manual"
            self.head_locked_at = None
            self.head_locked_xyz = None
            self.head_locked_spread_m = None

    def _compute_end_link_fk(self, q):
        with self._fk_lock:
            if self._fk_sim is None:
                self._fk_sim = CupTransfer(
                    self.urdf, (0.32, -0.135), (0.35, 0.135),
                    local_plan=False, moveit_home=True, table_only=True,
                )
                self._fk_data = mujoco.MjData(self._fk_sim.model)
            self._fk_data.qpos[self._fk_sim.arm_qpos] = np.asarray(q, dtype=float)
            self._fk_data.qpos[self._fk_sim.finger_qpos] = (OPEN, -OPEN)
            mujoco.mj_kinematics(self._fk_sim.model, self._fk_data)
            ee = self._fk_data.body("end_link")
            return ee.xpos.copy(), ee.xmat.reshape(3, 3).copy()

    def _wrist_detections(self, msg):
        try:
            data = json.loads(msg.data)
            stamp = data["stamp"]
            captured = int(stamp["sec"]) * 1_000_000_000 + int(stamp["nanosec"])
            size = tuple(int(v) for v in data["image_size_px"])
            has_depth = bool(data.get("has_depth", False))
            cup = data.get("cup")
            center = None
            if cup is not None:
                xy = tuple(float(v) for v in cup["center_px"])
                if len(xy) == 2 and all(math.isfinite(v) for v in xy):
                    center = xy
            new_sample = data.get("mouth_fresh", True)
            mouth = data.get("mouth") if new_sample else None
            mouth_info = None
            if mouth is not None:
                cam_xyz = tuple(float(v) for v in mouth["cam_xyz_m"])
                depth_m = float(mouth["depth_m"])
                if len(cam_xyz) == 3 and all(math.isfinite(v) for v in cam_xyz) and math.isfinite(depth_m) and depth_m > 0.0:
                    mouth_info = {
                        "cam_xyz_m": cam_xyz,
                        "depth_m": depth_m,
                        "confidence": float(mouth.get("confidence", 0.0)),
                        "valid_depth_ratio": float(mouth.get("valid_depth_ratio", 0.0)),
                    }
            live_base = None
            extrinsics = self.wrist_extrinsics
            if mouth_info is not None and has_depth and extrinsics is not None:
                arm = self.arm_state
                if arm is not None and time.monotonic() - arm[0] <= self.joint_feedback_timeout:
                    ee_pos, ee_rot = self._compute_end_link_fk(arm[1])
                    base_pt = extrinsics.optical_to_base(mouth_info["cam_xyz_m"], ee_pos, ee_rot)
                    if np.all(np.isfinite(base_pt)):
                        live_base = (time.monotonic(), tuple(round(float(v), 4) for v in base_pt))
            with self.vision_lock:
                if captured <= self.last_wrist_stamp:
                    return
                self.last_wrist_stamp = captured
                self.wrist_has_depth = has_depth
                self.wrist_cup = (captured, center, size)
                if new_sample or not has_depth:
                    self.wrist_mouth = (captured, mouth_info if has_depth else None)
                if live_base is not None and extrinsics is self.wrist_extrinsics:
                    self.live_mouth_base = live_base
        except (KeyError, ValueError, TypeError, OverflowError):
            return

    def live_wrist_mouth_status(self):
        now = time.monotonic()
        with self.vision_lock:
            live = self.live_mouth_base
            has_live = live is not None and (now - live[0] <= 1.5)
            locked_age = (now - self.head_locked_at) if self.head_locked_at is not None else None
            return {
                "wrist_depth_available": bool(self.wrist_has_depth),
                "wrist_mouth_detected": bool(has_live),
                "wrist_mouth_base_xyz_m": list(live[1]) if has_live else None,
                "head_lock_source": self.head_lock_source,
                "head_locked_age_sec": round(float(locked_age), 1) if locked_age is not None else None,
                "head_locked_spread_mm": (
                    round(float(self.head_locked_spread_m) * 1000.0, 1)
                    if self.head_locked_spread_m is not None else None
                ),
                "auto_locate_head_before_serve": bool(self.auto_locate_head_before_serve),
            }

    def _sample_head_base_xyz(self, *, after_ns, min_samples=6, timeout=4.5):
        from rebotarm_vision.wrist_mouth_detector import aggregate_base_mouth_samples

        if self.wrist_extrinsics is None:
            raise RuntimeError("腕部相机手眼外参模块未加载，无法转换嘴部 3D 坐标")
        deadline = time.monotonic() + float(timeout)
        samples = []
        last_seen = int(after_ns)
        while time.monotonic() < deadline and len(samples) < max(min_samples + 2, 8):
            self._check_stop()
            if self.execute:
                self._hardware_ready()
            with self.vision_lock:
                item = self.wrist_mouth
            if item is not None and item[0] > last_seen:
                last_seen = item[0]
                mouth_info = item[1]
                if mouth_info is not None:
                    q_live, _ = self._live_joints()
                    ee_pos, ee_rot = self._compute_end_link_fk(q_live)
                    base_pt = self.wrist_extrinsics.optical_to_base(mouth_info["cam_xyz_m"], ee_pos, ee_rot)
                    if np.all(np.isfinite(base_pt)):
                        samples.append(base_pt)
            time.sleep(0.03)

        locked, stats = aggregate_base_mouth_samples(
            samples, min_samples=min_samples, max_inlier_dist_m=0.035, max_spread_m=0.025,
        )
        if locked is None:
            if stats["count"] < min_samples:
                raise RuntimeError(
                    f"腕部相机未稳定识别到人脸/嘴部（仅采集 {stats['count']}/{min_samples} 帧，请正对机械臂 35~65 cm 处保持无遮挡）"
                )
            raise RuntimeError(
                f"头部晃动或深度抖动过大（分布 {stats['spread_m'] * 100:.1f} cm > 2.5 cm），请短暂保持头部静止后重试"
            )
        mx, my, mz = locked
        if not MOUTH_X_BOUNDS[0] <= mx <= MOUTH_X_BOUNDS[1]:
            hint = "请身体稍向后退" if mx < MOUTH_X_BOUNDS[0] else "请身体稍向前倾"
            raise RuntimeError(
                f"检测到嘴部 X={mx * 100:.1f} cm 超出安全可达范围 ({MOUTH_X_BOUNDS[0]*100:.0f}~{MOUTH_X_BOUNDS[1]*100:.0f} cm)，{hint}"
            )
        if not MOUTH_Y_BOUNDS[0] <= my <= MOUTH_Y_BOUNDS[1]:
            hint = "请向机械臂中心居中微调"
            raise RuntimeError(
                f"检测到嘴部 Y={my * 100:.1f} cm 超出左右可达范围 ({MOUTH_Y_BOUNDS[0]*100:.0f}~{MOUTH_Y_BOUNDS[1]*100:.0f} cm)，{hint}"
            )
        if not MOUTH_Z_BOUNDS[0] <= mz <= MOUTH_Z_BOUNDS[1]:
            hint = "请适当抬高坐姿" if mz < MOUTH_Z_BOUNDS[0] else "请适当降低头部高度"
            raise RuntimeError(
                f"检测到嘴部高度 Z={mz * 100:.1f} cm 超出可达范围 ({MOUTH_Z_BOUNDS[0]*100:.0f}~{MOUTH_Z_BOUNDS[1]*100:.0f} cm)，{hint}"
            )
        return locked, stats

    def _fresh_wrist_cup(self, *, after_ns, samples=4, timeout=2.0, cal=None):
        active_cal = cal if cal is not None else (self.wrist_ibvs or self.wrist_ibvs_steep)
        deadline = time.monotonic() + timeout
        collected = []
        last_seen = after_ns
        while time.monotonic() < deadline and len(collected) < samples:
            self._check_stop()
            self._hardware_ready()
            with self.vision_lock:
                item = self.wrist_cup
            if item is not None and item[0] > last_seen:
                last_seen = item[0]
                if item[1] is not None:
                    if active_cal is not None and tuple(item[2]) != active_cal.image_size_px:
                        raise RuntimeError(
                            f"腕部相机分辨率 {item[2]} 与 IBVS 标定 {active_cal.image_size_px} 不一致"
                        )
                    collected.append(item[1])
            time.sleep(0.02)
        if not collected:
            return None
        return tuple(np.median(np.asarray(collected, dtype=np.float64), axis=0).tolist())

    def visible_objects(self, *, after=0):
        now = self.node.get_clock().now().nanoseconds
        with self.vision_lock:
            return {label: xy for label, (stamp, xy) in self.objects.items()
                    if stamp > after and 0 <= now - stamp <= 1_000_000_000}

    def last_tray_xy(self):
        with self.vision_lock:
            entry = self.objects.get("tray")
            return entry[1] if entry is not None else None

    @staticmethod
    def _tray_fits_table(xy) -> bool:
        tray_margin = np.array((max(0.03, TRAY_HALF[0] - 0.020), max(0.03, TRAY_HALF[1] - 0.020)))
        return bool(np.all(np.abs(np.asarray(xy, dtype=float) - np.asarray(TABLE_XY)) + tray_margin <= np.asarray(TABLE_HALF)))

    def _fallback_tray_xy(self, pick, *, target=None):
        """Return last known tray XY when occluded (e.g. cup sitting inside tray), or a safe placeholder."""
        remembered = self.last_tray_xy()
        if remembered is not None and self._tray_fits_table(remembered):
            return remembered
        overlap = np.array(TRAY_HALF) + CUP_RIM_RADIUS + 0.020
        avoid = [np.asarray(pick, dtype=float)]
        if target is not None:
            avoid.append(np.asarray(target, dtype=float))
        for cand in ((0.35, 0.135), (0.35, -0.135), (0.16, 0.14), (0.16, -0.14), (0.35, 0.0)):
            c = np.asarray(cand, dtype=float)
            if all(not np.all(np.abs(c - p) < overlap) for p in avoid):
                return cand
        return (0.35, 0.135)

    def _fresh_objects(self, *, require_tray=True, target_xy=None):
        visible = self.visible_objects()
        if require_tray:
            missing = [name for label, name in (("cup", "杯子"), ("tray", "托盘")) if label not in visible]
            if missing:
                raise RuntimeError("等待相机识别：" + "、".join(missing))
            return visible["cup"], visible["tray"]
        if "cup" not in visible:
            raise RuntimeError("等待相机识别：杯子")
        cup = visible["cup"]
        tray = visible.get("tray")
        if tray is None or (not self._tray_fits_table(tray) and not point_inside_tray(cup, tray)):
            tray = self._fallback_tray_xy(cup, target=target_xy)
        return cup, tray

    def _check_objects_unchanged(self, pick, tray, *, check_tray=True):
        new_pick, new_tray = self._fresh_objects(require_tray=check_tray)
        cup_shift = float(np.linalg.norm(np.subtract(pick, new_pick)))
        tray_shift = float(np.linalg.norm(np.subtract(tray, new_tray))) if check_tray else 0.0
        if max(cup_shift, tray_shift) > OBJECT_SHIFT_TOLERANCE:
            raise RuntimeError(
                f"规划期间视觉定位漂移：杯子偏移 {cup_shift * 1000:.1f} mm，托盘偏移 {tray_shift * 1000:.1f} mm"
                f"（阈值 {OBJECT_SHIFT_TOLERANCE * 1000:.0f} mm）"
            )

    def _objects_after_home(self, *, require_tray=True, target_xy=None):
        # Allow overhead ArUco EMA and camera exposure to settle briefly after homing.
        settle_until = time.monotonic() + 0.35
        while time.monotonic() < settle_until:
            self._check_stop()
            self._hardware_ready()
            time.sleep(0.02)
        finished = self.node.get_clock().now().nanoseconds
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            self._check_stop()
            self._hardware_ready()
            visible = self.visible_objects(after=finished)
            if self.status[1].state_machine == "IDLE" and "cup" in visible:
                if require_tray:
                    if "tray" in visible:
                        return visible["cup"], visible["tray"]
                else:
                    cup = visible["cup"]
                    tray = visible.get("tray")
                    if tray is None or (not self._tray_fits_table(tray) and not point_inside_tray(cup, tray)):
                        tray = self._fallback_tray_xy(cup, target=target_xy)
                    return cup, tray
            time.sleep(0.02)
        raise RuntimeError("回正后未收到新的杯子和托盘检测" if require_tray else "回正后未收到新的杯子检测")

    def _live_joints(self):
        state = self.arm_state
        if state is None:
            raise RuntimeError("真机关节反馈超时（未收到反馈）")
        age = time.monotonic() - state[0]
        if age > self.joint_feedback_timeout:
            raise RuntimeError(f"真机关节反馈超时（{age:.2f}s 未更新）")
        return state[1:]

    @property
    def joint_feedback_timeout(self):
        return 0.85 if self.execute else 1.0

    def controller_status(self):
        status = self.status
        if status is None or time.monotonic() - status[0] > 1.5:
            return None
        return status[1]

    def controller_state(self):
        status = self.controller_status()
        return status.state_machine if status is not None else "OFFLINE"

    def _hardware_ready(self, *, idle=False):
        self._live_joints()
        status, motor = self.status, self.motor
        now = time.monotonic()
        if status is None or now - status[0] > 1.5 or motor is None or now - motor[0] > 0.85:
            raise RuntimeError("Physical controller or gripper feedback is stale")
        msg = status[1]
        if not msg.enabled or not msg.control_loop_active or msg.error_codes or (
            msg.state_machine not in (("IDLE",) if idle else ("IDLE", "TRAJ_RUNNING"))
        ):
            raise RuntimeError(f"Physical controller is unavailable ({msg.state_machine}, {list(msg.error_codes)})")
        if (not all(code == 1 for code in msg.per_joint_status_code)
                or len(msg.per_joint_status_code) != len(ARM_JOINTS) or motor[1].status_code != 1):
            raise RuntimeError(f"DM drives not enabled and healthy: {list(msg.per_joint_status_code)}, jaw={motor[1].status_code}")
        if not -5.05 <= motor[1].position <= 0.05:
            raise RuntimeError(f"Gripper motor feedback outside the calibrated branch ({motor[1].position:.3f} rad)")
        return motor[1]

    def _hardware_start_ready(self):
        self._hardware_ready(idle=True)
        if not (self.arm.server_is_ready() and self.jaw.server_is_ready()
                and self.node.hardware_stop_client.service_is_ready()):
            raise RuntimeError("Physical trajectory, gripper or stop interface unavailable")

    def ready_for_auto_start(self):
        if not self.planner.ready():
            return False
        try:
            if self.vision_topic:
                self._fresh_objects()
            if self.execute:
                self._hardware_start_ready()
            elif self.use_feedback:
                self._live_joints()
        except RuntimeError:
            return False
        return True

    def _wait(self, future, timeout, label, *, ignore_stop=False, monitor=False, tracking_check=None):
        deadline = time.monotonic() + timeout
        while not future.done():
            if not ignore_stop:
                self._check_stop()
            if monitor:
                self._hardware_ready()
                if self.node.sim.result and not self.node.sim.result.startswith("Success:"):
                    raise RuntimeError(self.node.sim.result)
                if tracking_check:
                    tracking_check()
            if time.monotonic() >= deadline:
                raise RuntimeError(f"{label} timed out")
            time.sleep(0.01)
        if not ignore_stop:
            self._check_stop()
        result = future.result()
        if result is None:
            raise RuntimeError(f"{label} returned no response")
        return result

    def _check_stop(self):
        if self.stop.is_set():
            raise RuntimeError("Stopped")

    def publish_planning_state(self, sim_joints):
        actual = self.arm_state
        if self.use_feedback:
            if actual is None or time.monotonic() - actual[0] > self.joint_feedback_timeout:
                return
            msg = joint_state(actual[1], float(np.clip(actual[2], 0.0, 0.05)))
        else:
            msg = sim_joints
        msg.header.stamp = self.node.get_clock().now().to_msg()
        self.planning_joints.publish(msg)

    def start(self, positions, *, home_only=False, target_xy=None, relative_delta=None, task_label="",
              serve_mouth_xyz=None, mouth_safety_dist_m=DEFAULT_MOUTH_SAFETY_DIST_M, retract_mouth=False,
              locate_head=False, pour_direction=None, primitive_spec=None):
        with self.lock:
            if self.node.safety_latched:
                raise RuntimeError("已触发软件急停锁止，请先点击「解除软件锁止」")
            if self.node.power_transition:
                raise RuntimeError("正在切换真机电机使能状态")
            if self.thread and self.thread.is_alive():
                raise RuntimeError("夹取任务正在运行中")
            if not self.planner.ready():
                raise RuntimeError("正在等待 MoveIt 2 规划服务就绪")
            prim_op = (primitive_spec or {}).get("op") if isinstance(primitive_spec, dict) else None
            allows_while_holding = bool(
                retract_mouth or home_only or prim_op in ("move_held_cup", "move_arm", "place_held_cup")
            )
            if self.mouth_context is not None and not allows_while_holding:
                raise RuntimeError("机械臂当前正持杯悬停中，请先放下或缩回杯子")
            if prim_op in ("move_held_cup", "place_held_cup") and self.mouth_context is None:
                raise RuntimeError("当前未持杯，无法移动或放下手中的杯子")
            if primitive_spec is not None:
                pass
            elif pour_direction is not None:
                if pour_direction not in ("AB", "BA"):
                    raise RuntimeError(f"无效的倒水方向：{pour_direction}（仅支持 AB 或 BA）")
                if self.execute:
                    if not self.cup_pair_topic:
                        raise RuntimeError("真机倒水需要启用双杯视觉模式 (cup_pair_mode:=true)")
                    if self.wrist_ibvs is None:
                        raise RuntimeError("真机倒水需要 25° 腕部相机 IBVS 标定文件")
                    pair_now = self._fresh_pair(require_four_tags=True)
                    target_now = pair_now.resolve(pour_direction)
                    CupTransfer(
                        self.urdf, target_now.source, target_now.receiver,
                        target=target_now.source, local_plan=False, moveit_home=True,
                        place_on_tray=False, receiver_xy=target_now.receiver,
                    )
                elif self.cup_pair_topic:
                    pair_now = self._fresh_pair(require_four_tags=False)
                    target_now = pair_now.resolve(pour_direction)
                    CupTransfer(
                        self.urdf, target_now.source, target_now.receiver,
                        target=target_now.source, local_plan=False, moveit_home=True,
                        place_on_tray=False, receiver_xy=target_now.receiver,
                    )
                else:
                    src, dst = positions if pour_direction == "AB" else (positions[1], positions[0])
                    CupTransfer(
                        self.urdf, src, dst, target=src, local_plan=False, moveit_home=True,
                        place_on_tray=False, receiver_xy=dst,
                    )
            elif not home_only and not retract_mouth and not locate_head and serve_mouth_xyz is None:
                need_tray = (target_xy is None and relative_delta is None)
                if self.vision_topic:
                    pick_now, tray_now = self._fresh_objects(require_tray=need_tray, target_xy=target_xy)
                    self._resolve_goal(pick_now, tray_now, target_xy=target_xy, relative_delta=relative_delta)
                else:
                    self._resolve_goal(positions[0], positions[1], target_xy=target_xy, relative_delta=relative_delta)
            elif serve_mouth_xyz is not None and self.vision_topic:
                self._fresh_objects(require_tray=False)
            if self.execute:
                self._hardware_start_ready()
            if home_only and self.mouth_context is not None:
                retract_mouth = True
            self.stop.clear()
            if primitive_spec is not None:
                self.stage = f"正在规划原子动作：{primitive_spec.get('label', primitive_spec.get('op', ''))}"
            elif retract_mouth:
                self.stage = "正在规划安全缩回与放回路径"
            elif locate_head:
                self.stage = "正在移动至腕部头部观测位"
            elif pour_direction is not None:
                self.stage = f"正在检查倒水（{pour_direction[0]} → {pour_direction[1]}）回正与前置条件"
            else:
                self.stage = "正在检查回正路径"
            self.message = ""
            self.error_reason = ""
            if not retract_mouth and prim_op not in ("move_held_cup", "move_arm", "place_held_cup"):
                self.node.sim.result = None
            self.sent_motion = False
            self.in_motion = False
            self.thread = threading.Thread(
                target=self._run,
                args=(positions, home_only, target_xy, relative_delta, task_label,
                      serve_mouth_xyz, mouth_safety_dist_m, retract_mouth, locate_head,
                      pour_direction, primitive_spec),
                daemon=True,
            )
            self.thread.start()

    def _run(self, positions, home_only, target_xy=None, relative_delta=None, task_label="",
             serve_mouth_xyz=None, mouth_safety_dist_m=DEFAULT_MOUTH_SAFETY_DIST_M, retract_mouth=False,
             locate_head=False, pour_direction=None, primitive_spec=None):
        try:
            if primitive_spec is not None:
                self._run_primitive(positions, primitive_spec)
            elif retract_mouth:
                if self.mouth_context is None:
                    if self.execute:
                        sim = CupTransfer(
                            self.urdf, *positions, local_plan=False, moveit_home=True,
                            table_only=True, allow_pick_on_tray=True,
                        )
                        self._home(sim, table_only=True)
                    else:
                        self._home_sim(positions)
                    self.message = "机械臂已安全缩回并归位"
                else:
                    self._retract_from_mouth()
            elif locate_head:
                self._locate_head(positions, set_final_message=True)
            elif home_only:
                self.mouth_context = None
                if self.execute:
                    sim = CupTransfer(
                        self.urdf, *positions, local_plan=False, moveit_home=True,
                        table_only=True, allow_pick_on_tray=True,
                    )
                    self._home(sim, table_only=True)
                    self.message = "真机已归位，六轴反馈在零位容差内"
                else:
                    self._home_sim(positions)
                    self.message = "机械臂已归位，六轴在零位容差内"
            elif serve_mouth_xyz is not None:
                self._serve_to_mouth(positions, serve_mouth_xyz, mouth_safety_dist_m)
            elif pour_direction is not None:
                self._pour(positions, pour_direction, task_label=task_label)
            else:
                self._transfer(
                    positions, target_xy=target_xy, relative_delta=relative_delta, task_label=task_label,
                )
        except Exception as exc:
            self.error_reason = str(exc)
            self.message = str(exc)
            self.node.get_logger().error(self.message)
            need_latch = self.in_motion or (
                self.execute and self.sent_motion and self.controller_state() not in ("IDLE", "OFFLINE")
            )
            if need_latch and not self.stop.is_set():
                response = self.node._safety_stop(None, Trigger.Response())
                self.message += " / " + response.message
        finally:
            with self.lock:
                keep_holding = bool(
                    self.mouth_context is not None
                    and not self.execute
                    and getattr(self.node.sim, "holding_at_mouth", False)
                    and not self.stop.is_set()
                )
                if not keep_holding:
                    self.node.active = False
                self.segment = None
                self.stage = ""
                self.locked_objects = None
                self.locked_pair = None
                self.in_motion = False
                self.completed_seq += 1

    def _home_sim(self, positions):
        cur_sim = self.node.sim
        actual = cur_sim.data.qpos[cur_sim.arm_qpos].copy()
        opening = float(np.clip(cur_sim.data.qpos[cur_sim.finger_qpos[0]], 0.0, 0.05))
        sim = CupTransfer(
            self.urdf, *positions, local_plan=False, moveit_home=True,
            table_only=True, allow_pick_on_tray=True,
        )
        self.stage = "正在检查回正路径"
        home_step = self.planner.plan_home(sim, actual, opening, table_only=True)
        sim.phases = (home_step.phase,)
        sim.reset()
        with self.lock:
            self._check_stop()
            self.node.sim = sim
            self.node.geometry = self.node._scene_geometries()
            self.stage = "正在低速回正"
            self.node.active = True
        while not sim.result:
            self._check_stop()
            time.sleep(0.02)
        if not sim.result.startswith("Success:"):
            raise RuntimeError(sim.result)

    def _home(self, sim, *, table_only=False, cup_on_tray=False, cup_xy=None, check_tray=True, check_objects=True):
        self._hardware_start_ready()
        actual, opening = self._live_joints()
        home = self.planner.plan_home(
            sim, actual, float(np.clip(opening, 0.0, 0.05)),
            table_only=table_only, cup_on_tray=cup_on_tray, cup_xy=cup_xy,
        )
        if check_objects and not table_only and not cup_on_tray and cup_xy is None:
            self._check_objects_unchanged(sim.pick, sim.tray, check_tray=check_tray)
        self._hardware_ready(idle=True)
        self.stage = "正在低速回正"
        self._arm_step(None, home, measured_start=actual, homing=True)

    def _transfer(self, positions, *, target_xy=None, relative_delta=None, task_label="",
                  home_after=None, require_home_start=True):
        if self.execute:
            self._check_gripper_opening()
        need_tray = (target_xy is None and relative_delta is None)
        do_home = self.auto_home_after_transfer if home_after is None else bool(home_after)
        pick, tray = (
            self._fresh_objects(require_tray=need_tray, target_xy=target_xy)
            if self.vision_topic else positions
        )
        goal_xy, place_on_tray = self._resolve_goal(
            pick, tray, target_xy=target_xy, relative_delta=relative_delta,
        )
        sim = CupTransfer(
            self.urdf, pick, tray, local_plan=False, moveit_home=True,
            target=goal_xy, place_on_tray=place_on_tray, allow_pick_on_tray=True,
        )
        actual_start = None
        if self.execute:
            self._home(sim, check_tray=need_tray)
            self.stage = "正在读取回正后的相机和关节反馈"
            pick, tray = self._objects_after_home(require_tray=need_tray, target_xy=target_xy)
            goal_xy, place_on_tray = self._resolve_goal(
                pick, tray, target_xy=target_xy, relative_delta=relative_delta,
            )
            actual, opening = self._live_joints()
            if np.max(np.abs(actual - HOME)) > HOME_POSITION_TOLERANCE:
                raise RuntimeError("真机六轴未保持在初始零位")
            sim = CupTransfer(
                self.urdf, pick, tray, local_plan=False, moveit_home=True,
                target=goal_xy, place_on_tray=place_on_tray, allow_pick_on_tray=True,
            )
            start = self.planner.bounded_start(sim, actual)
            actual_start = actual
        elif self.use_feedback:
            start, opening = self._live_joints()
        else:
            cur = self.node.sim
            raw_start = cur.data.qpos[cur.arm_qpos].copy()
            if require_home_start and np.max(np.abs(raw_start - HOME)) > HOME_POSITION_TOLERANCE:
                self._home_sim(positions)
                cur = self.node.sim
                raw_start = cur.data.qpos[cur.arm_qpos].copy()
            start = self.planner.bounded_start(sim, raw_start)
            opening = float(np.clip(cur.data.qpos[cur.finger_qpos[0]], 0.0, 0.05))
        if self.execute and (self.wrist_ibvs is not None or self.wrist_ibvs_steep is not None):
            self._transfer_with_wrist_ibvs(
                sim, start, float(np.clip(opening, 0.0, 0.05)),
                pick, tray, goal_xy=goal_xy, place_on_tray=place_on_tray,
                task_label=task_label, actual_start=actual_start, check_tray=need_tray,
            )
            return
        effective_pitch, _ = self._resolve_grasp_pitch(
            pick, tray, target=goal_xy, pick_on_tray=sim.pick_on_tray, place_on_tray=place_on_tray,
        )
        strategy = "水平侧推" if effective_pitch <= SIDE_PUSH_MAX_PITCH_DEG else "斜上抓取"
        if self.execute:
            self._transfer_overhead_radial(
                sim, start, float(np.clip(opening, 0.0, 0.05)),
                pick, tray, effective_pitch, goal_xy=goal_xy, place_on_tray=place_on_tray,
                task_label=task_label, actual_start=actual_start, check_tray=need_tray,
            )
            return
        prefix = f"{task_label} · " if task_label else ""
        self.stage = f"{prefix}规划路径 ({effective_pitch:.0f}° {strategy})"
        try:
            steps = self.planner.plan_from_pregrasp(
                sim, start, None,
                grasp_z_offset_m=self.grasp_z_offset_m,
                place_z_offset_m=self.place_z_offset_m,
                grasp_radial_offset_m=self.grasp_radial_offset_m,
                place_center_xy=goal_xy,
                radial_pitch_deg=effective_pitch,
                from_home=True,
                actual_opening=float(np.clip(opening, 0.0, 0.05)),
                actual_start=actual_start,
                auto_radial_compensation=False,
                place_on_tray=place_on_tray,
            )
        except Exception:
            if require_home_start or np.max(np.abs(start - HOME)) <= HOME_POSITION_TOLERANCE:
                raise
            self._home_sim(positions)
            cur = self.node.sim
            start = self.planner.bounded_start(sim, cur.data.qpos[cur.arm_qpos].copy())
            opening = float(np.clip(cur.data.qpos[cur.finger_qpos[0]], 0.0, 0.05))
            steps = self.planner.plan_from_pregrasp(
                sim, start, None,
                grasp_z_offset_m=self.grasp_z_offset_m,
                place_z_offset_m=self.place_z_offset_m,
                grasp_radial_offset_m=self.grasp_radial_offset_m,
                place_center_xy=goal_xy,
                radial_pitch_deg=effective_pitch,
                from_home=True,
                actual_opening=opening,
                actual_start=None,
                auto_radial_compensation=False,
                place_on_tray=place_on_tray,
            )
        if do_home:
            home_step = self.planner.plan_home(
                sim, steps[-1].phase.path[-1], OPEN, cup_on_tray=place_on_tray, cup_xy=goal_xy,
            )
            steps = [*steps, home_step]
        sim.phases = tuple(step.phase for step in steps)
        sim.reset()
        self.stage = f"{prefix}正在进行 MuJoCo 物理碰撞预检"
        max_ticks = math.ceil(sum(step.phase.seconds for step in steps) / DT) + 2 * len(steps)
        for tick in range(max_ticks):
            if tick % 25 == 0:
                self._check_stop()
            sim.step()
            if sim.result:
                break
        if not sim.result or not sim.result.startswith("Success:"):
            raise RuntimeError(sim.result or "MuJoCo 轨迹预检未完成")
        sim.reset()
        with self.lock:
            self._check_stop()
            self.node.sim = sim
            self.node.geometry = self.node._scene_geometries()
            self.stage = f"{prefix}执行中 ({effective_pitch:.0f}° {strategy})：{PHASE_LABELS.get(sim.phase, sim.phase)}"
            self.node.active = True
        while not sim.result:
            self._check_stop()
            self.stage = f"{prefix}执行中 ({effective_pitch:.0f}° {strategy})：{PHASE_LABELS.get(sim.phase, sim.phase)}"
            time.sleep(0.02)
        if not sim.result.startswith("Success:"):
            raise RuntimeError(sim.result)
        settled_xy = (
            round(float(sim.data.body("cup").xpos[0]), 4),
            round(float(sim.data.body("cup").xpos[1]), 4),
        )
        if hasattr(self.node, "on_cup_relocated"):
            self.node.on_cup_relocated(settled_xy, tray)
        place_desc = (
            "杯子已稳妥放入托盘"
            if place_on_tray
            else f"杯子已平稳移至 ({settled_xy[0] * 100:.1f}, {settled_xy[1] * 100:.1f}) cm"
        )
        suffix = f"并已自动回正，{place_desc}" if do_home else f"（未回正，就绪等待下一步），{place_desc}"
        self.message = f"{prefix}{effective_pitch:.0f}° ({strategy}) 执行完毕{suffix}"

    def _reload_wrist_extrinsics(self):
        path = getattr(self, "wrist_extrinsics_file", "")
        if not path and not self.execute:
            return
        try:
            from rebotarm_vision.wrist_mouth_detector import WristCameraExtrinsics
            if not path:
                raise ValueError("未指定 wrist_extrinsics_file")
            current = WristCameraExtrinsics.load(path)
        except Exception as exc:
            with self.vision_lock:
                self.wrist_extrinsics = None
                self.live_mouth_base = None
                self.clear_head_lock()
            raise RuntimeError(f"腕部相机外参不可用，已停止头部定位和自动送杯：{path} {exc}") from exc
        with self.vision_lock:
            if current == self.wrist_extrinsics:
                return
            self.wrist_extrinsics = current
            self.live_mouth_base = None
            self.clear_head_lock()
        self.node.get_logger().info(
            f"[Wrist-Head] 外参已更新，旧锁定已清除：t={current.translation_m}, rpy={current.rpy_deg}"
        )

    def _locate_head(self, positions, *, set_final_message=True):
        """Move to the unobstructed front-facing wrist-camera observation pose and lock 3D mouth XYZ."""
        self._reload_wrist_extrinsics()
        self.clear_head_lock()
        obs_xyz = (
            self.wrist_extrinsics.head_observe_xyz_m
            if self.wrist_extrinsics is not None else (0.18, 0.0, 0.38)
        )
        obs_pitch = (
            self.wrist_extrinsics.head_observe_pitch_deg
            if self.wrist_extrinsics is not None else -12.0
        )
        sim = CupTransfer(
            self.urdf, *positions, local_plan=False, moveit_home=True,
            table_only=True, allow_pick_on_tray=True,
        )
        if not self.execute:
            cur_sim = self.node.sim
            actual = cur_sim.data.qpos[cur_sim.arm_qpos].copy()
            opening = float(np.clip(cur_sim.data.qpos[cur_sim.finger_qpos[0]], 0.0, 0.05))
            self.stage = "仿真：正在规划至头部观测位"
            steps, _ = self.planner.plan_head_observe(
                sim, actual, opening, observe_xyz=obs_xyz, observe_pitch_deg=obs_pitch, table_only=True,
            )
            if steps:
                sim.phases = tuple(step.phase for step in steps)
                sim.reset()
                with self.lock:
                    self._check_stop()
                    self.node.sim = sim
                    self.node.geometry = self.node._scene_geometries()
                    self.stage = "仿真：正在移动至头部观测位"
                    self.node.active = True
                while self.node.active:
                    self._check_stop()
                    time.sleep(0.02)
            mx, my, mz = self.node.mouth_xyz
            if set_final_message:
                self.message = (
                    f"仿真模式已到达头部观测位（当前嘴部目标 ({mx * 100:.1f}, {my * 100:.1f}, {mz * 100:.1f}) cm，"
                    "连接真机双相机后将启用腕部 D435i 实时 3D 识别）"
                )
            return self.node.mouth_xyz

        if not self.wrist_vision_topic or not self.wrist_has_depth:
            raise RuntimeError("未检测到腕部 RealSense D435i 深度流，请以双相机模式连接真机后再识别头部")

        self._hardware_ready(idle=True)
        actual, opening = self._live_joints()
        self.stage = "头部识别：正在规划至正面观测位"
        try:
            steps, _ = self.planner.plan_head_observe(
                sim, actual, opening, observe_xyz=obs_xyz, observe_pitch_deg=obs_pitch, table_only=True,
            )
        except RuntimeError:
            # If starting from a shallow folded-home contact, cleanly home first then move to observe pose
            self._home(sim, table_only=True)
            actual, opening = self._live_joints()
            steps, _ = self.planner.plan_head_observe(
                sim, actual, opening, observe_xyz=obs_xyz, observe_pitch_deg=obs_pitch, table_only=True,
            )

        if steps:
            self._sweep_table_check(positions[0], positions[1], steps)
            self._hardware_ready(idle=True)
            for step in steps:
                self._check_stop()
                self._hardware_ready()
                self.stage = f"头部识别：{PHASE_LABELS.get(step.phase.name, step.phase.name)}"
                self._arm_step(None, step)

        self.stage = "头部识别：腕部 D435i 正在采集稳定嘴部 3D 坐标..."
        # Brief settle pause for arm vibrations and FaceMesh tracking stability
        settle_until = time.monotonic() + 0.35
        while time.monotonic() < settle_until:
            self._check_stop()
            time.sleep(0.03)
        after_ns = self.node.get_clock().now().nanoseconds
        locked_xyz, stats = self._sample_head_base_xyz(after_ns=after_ns, min_samples=6, timeout=4.5)
        self.node._set_mouth_position(locked_xyz, sync_markers=True, sync_params=True, from_vision=True)
        with self.vision_lock:
            self.head_lock_source = "wrist_rgbd"
            self.head_locked_at = time.monotonic()
            self.head_locked_xyz = locked_xyz
            self.head_locked_spread_m = stats["spread_m"]
        mx, my, mz = locked_xyz
        self.node.get_logger().info(
            f"[Wrist-Head] Locked mouth base_link=({mx:.4f}, {my:.4f}, {mz:.4f}) m "
            f"(inliers={stats['inliers']}/{stats['count']}, spread={stats['spread_m'] * 1000:.1f} mm)"
        )
        if set_final_message:
            self.message = (
                f"腕部已锁定嘴部 3D 位置 ({mx * 100:.1f}, {my * 100:.1f}, {mz * 100:.1f}) cm"
                f"（抖动 {stats['spread_m'] * 1000:.1f} mm，RViz 假人已同步）"
            )
        return locked_xyz

    def _serve_to_mouth(self, positions, mouth_xyz, safety_dist_m):
        """Pick up the cup and deliver it upright to mouth_xyz with mandatory near-face speed/distance limits."""
        if self.execute:
            self._check_gripper_opening()
            if self.auto_locate_head_before_serve and self.wrist_vision_topic:
                self._reload_wrist_extrinsics()
                with self.vision_lock:
                    fresh_lock = (
                        self.head_lock_source == "wrist_rgbd"
                        and self.head_locked_xyz is not None
                        and self.head_locked_at is not None
                        and (time.monotonic() - self.head_locked_at) <= HEAD_LOCK_TTL_SEC
                    )
                    locked_xyz = self.head_locked_xyz
                    frame_age_ns = self.node.get_clock().now().nanoseconds - self.last_wrist_stamp
                    depth_ok = self.wrist_has_depth and 0 <= frame_age_ns <= 1_000_000_000
                if not depth_ok:
                    self.clear_head_lock()
                    raise RuntimeError("腕部深度不可用，已停止自动送杯，请检查相机并重新识别头部")
                if fresh_lock:
                    mouth_xyz = tuple(locked_xyz)
                    self.node.get_logger().info(
                        f"[Wrist-Head] Reusing recent wrist-locked mouth_xyz={mouth_xyz}"
                    )
                else:
                    mouth_xyz = self._locate_head(positions, set_final_message=False)
        pick, tray = self._fresh_objects(require_tray=False) if self.vision_topic else positions
        sim = CupTransfer(
            self.urdf, pick, tray, local_plan=False, moveit_home=True,
            allow_pick_on_tray=True, hold_at_end=True,
        )
        actual_start = None
        if self.execute:
            self._home(sim, check_tray=False)
            self.stage = "正在读取回正后的相机和关节反馈"
            pick, tray = self._objects_after_home(require_tray=False)
            actual, opening = self._live_joints()
            if np.max(np.abs(actual - HOME)) > HOME_POSITION_TOLERANCE:
                raise RuntimeError("真机六轴未保持在初始零位")
            sim = CupTransfer(
                self.urdf, pick, tray, local_plan=False, moveit_home=True,
                allow_pick_on_tray=True, hold_at_end=True,
            )
            start = self.planner.bounded_start(sim, actual)
            actual_start = actual
        elif self.use_feedback:
            start, opening = self._live_joints()
        else:
            cur = self.node.sim
            raw_start = cur.data.qpos[cur.arm_qpos].copy()
            if np.max(np.abs(raw_start - HOME)) > HOME_POSITION_TOLERANCE:
                self._home_sim(positions)
                cur = self.node.sim
                raw_start = cur.data.qpos[cur.arm_qpos].copy()
            start = self.planner.bounded_start(sim, raw_start)
            opening = float(np.clip(cur.data.qpos[cur.finger_qpos[0]], 0.0, 0.05))

        effective_pitch, _ = self._resolve_grasp_pitch(
            pick, tray, target=tray, pick_on_tray=sim.pick_on_tray, place_on_tray=True,
        )
        strategy = "水平侧推" if effective_pitch <= SIDE_PUSH_MAX_PITCH_DEG else "斜上抓取"
        self.stage = f"送杯到嘴边 · 规划路径 ({effective_pitch:.0f}° {strategy}，安全距 {safety_dist_m * 100:.0f} cm)"
        steps, ctx = self.planner.plan_serve_to_mouth(
            sim,
            start,
            mouth_xyz,
            safety_dist_m=safety_dist_m,
            grasp_z_offset_m=self.grasp_z_offset_m,
            grasp_radial_offset_m=self.grasp_radial_offset_m,
            radial_pitch_deg=effective_pitch,
            actual_opening=float(np.clip(opening, 0.0, 0.05)),
            actual_start=actual_start,
            auto_radial_compensation=bool(self.execute),
            serve_z_offset_m=self.serve_z_offset_m,
        )
        self.node.get_logger().info(
            f"[Serve] 嘴部 Y={mouth_xyz[1]*100:+.1f} Z={mouth_xyz[2]*100:.1f} cm，"
            f"计划杯口 Z={ctx['rim_target_z']*100:.1f} cm，送杯补偿={ctx['serve_z_offset_m']*1000:+.1f} mm"
        )
        if self.execute:
            self._sweep_table_check(pick, tray, steps)
            self._check_objects_unchanged(pick, tray, check_tray=False)
            self._hardware_ready(idle=True)
            actual, _ = self._live_joints()
            if (np.max(np.abs(actual - start)) > HOME_POSITION_TOLERANCE
                    or np.max(np.abs(actual - HOME)) > HOME_POSITION_TOLERANCE):
                raise RuntimeError("真机在送杯规划期间离开了初始零位")
            for step in steps:
                self._check_stop()
                self._hardware_ready()
                self.stage = f"送杯到嘴边：{PHASE_LABELS.get(step.phase.name, step.phase.name)}"
                if step.trajectory is None:
                    if step.phase.name != "HoldAtMouth":
                        self._gripper(step.phase.name)
                else:
                    self._arm_step(None, step)
            self.mouth_context = ctx
            self.message = (
                f"杯子已送至嘴边（安全距 {safety_dist_m * 100:.1f} cm，近脸限速生效）· 请饮水后点击「安全缩回」"
            )
            return

        sim.phases = tuple(step.phase for step in steps)
        sim.reset()
        self.stage = "送杯到嘴边 · 正在进行 MuJoCo 物理碰撞预检"
        max_ticks = math.ceil(sum(step.phase.seconds for step in steps) / DT) + 2 * len(steps)
        for tick in range(max_ticks):
            if tick % 25 == 0:
                self._check_stop()
            sim.step()
            if sim.result or sim.holding_at_mouth:
                break
        if sim.result and not sim.result.startswith("Success:"):
            raise RuntimeError(sim.result)
        if not sim.holding_at_mouth:
            raise RuntimeError("MuJoCo 送杯预检未进入嘴边稳态保持")
        sim.reset()
        with self.lock:
            self._check_stop()
            self.node.sim = sim
            self.node.geometry = self.node._scene_geometries()
            self.stage = f"送杯到嘴边：{PHASE_LABELS.get(sim.phase, sim.phase)}"
            self.node.active = True
        while not sim.holding_at_mouth and not sim.result:
            self._check_stop()
            self.stage = f"送杯到嘴边：{PHASE_LABELS.get(sim.phase, sim.phase)}"
            time.sleep(0.02)
        if sim.result and not sim.result.startswith("Success:"):
            raise RuntimeError(sim.result)
        self.mouth_context = ctx
        self.message = (
            f"杯子已送至嘴边（安全距 {safety_dist_m * 100:.1f} cm，近脸限速生效）· 请饮水后点击「安全缩回」"
        )

    def _retract_from_mouth(self):
        """Slowly pull cup straight away from face, return it upright to original spot, and home."""
        ctx = self.mouth_context
        return_xy = tuple(ctx["return_xy"])
        return_on_tray = bool(ctx["return_on_tray"])
        tray_xy = tuple(ctx["tray_xy"])
        if self.execute:
            actual, _ = self._live_joints()
            sim_plan = CupTransfer(
                self.urdf, return_xy, tray_xy, local_plan=False, moveit_home=True,
                target=return_xy, place_on_tray=return_on_tray, allow_pick_on_tray=True,
            )
            start = self.planner.bounded_start(sim_plan, actual)
            self.stage = "安全缩回 · 规划近脸低速后撤与放回路径"
            steps = self.planner.plan_retract_from_mouth(
                sim_plan, start, ctx,
                place_z_offset_m=self.place_z_offset_m,
                grasp_radial_offset_m=self.grasp_radial_offset_m,
            )
            self._sweep_table_check(return_xy, tray_xy, steps)
            for step in steps:
                self._check_stop()
                self._hardware_ready()
                self.stage = f"安全缩回：{PHASE_LABELS.get(step.phase.name, step.phase.name)}"
                if step.trajectory is None:
                    self._gripper(step.phase.name)
                else:
                    self._arm_step(None, step)
            if self.auto_home_after_transfer:
                self.stage = "杯子已放回，正在自动回正"
                sim_home = CupTransfer(
                    self.urdf, return_xy, tray_xy, local_plan=False, moveit_home=True,
                    table_only=True, allow_pick_on_tray=True,
                )
                self._home(sim_home, cup_on_tray=return_on_tray, cup_xy=return_xy)
            self.mouth_context = None
            self.stage = "正在通过顶视相机确认放回结果"
            self._verify_placement(return_xy, tray=tray_xy, place_on_tray=return_on_tray)
            self.message = "已安全缩回并将杯子放回原位，真机已自动回正"
            return

        live_sim = self.node.sim
        with self.lock:
            raw_start = live_sim.data.qpos[live_sim.arm_qpos].copy()
        start = self.planner.bounded_start(live_sim, raw_start)
        self.stage = "安全缩回 · 规划近脸低速后撤与放回路径"
        steps = self.planner.plan_retract_from_mouth(
            live_sim, start, ctx,
            place_z_offset_m=self.place_z_offset_m,
            grasp_radial_offset_m=self.grasp_radial_offset_m,
        )
        if self.auto_home_after_transfer:
            home_step = self.planner.plan_home(
                live_sim, steps[-1].phase.path[-1], OPEN, cup_on_tray=return_on_tray, cup_xy=return_xy,
            )
            steps = [*steps, home_step]
        phases = [step.phase for step in steps]
        self.stage = "安全缩回 · 正在进行 MuJoCo 物理碰撞预检"
        with self.lock:
            preview_res = live_sim.preview_continuation(
                phases, target=return_xy, place_on_tray=return_on_tray,
            )
        if not preview_res or not preview_res.startswith("Success:"):
            raise RuntimeError(preview_res or "MuJoCo 安全缩回预检未完成")
        with self.lock:
            self._check_stop()
            live_sim.continue_phases(phases, target=return_xy, place_on_tray=return_on_tray, hold_at_end=False)
            self.mouth_context = None
            self.stage = f"安全缩回：{PHASE_LABELS.get(live_sim.phase, live_sim.phase)}"
            self.node.active = True
        while not live_sim.result:
            self._check_stop()
            self.stage = f"安全缩回：{PHASE_LABELS.get(live_sim.phase, live_sim.phase)}"
            time.sleep(0.02)
        if not live_sim.result.startswith("Success:"):
            raise RuntimeError(live_sim.result)
        settled_xy = (
            round(float(live_sim.data.body("cup").xpos[0]), 4),
            round(float(live_sim.data.body("cup").xpos[1]), 4),
        )
        if hasattr(self.node, "on_cup_relocated"):
            self.node.on_cup_relocated(settled_xy, tray_xy)
        suffix = "并已自动回正" if self.auto_home_after_transfer else ""
        self.message = f"已安全缩回并将杯子放回原位 ({settled_xy[0] * 100:.1f}, {settled_xy[1] * 100:.1f}) cm{suffix}"

    def _resolve_cup_and_obstacle(self, positions, cup_id: str):
        """Resolve (pick_xy, other_xy, is_dual) for cup_id in {'cup', 'A', 'B'}."""
        cid = str(cup_id or "cup").strip().upper()
        if cid in ("A", "B"):
            if self.cup_pair_topic:
                pair_now = self._fresh_pair(require_four_tags=bool(self.execute))
                a_xy = tuple(float(v) for v in pair_now.cup_a)
                b_xy = tuple(float(v) for v in pair_now.cup_b)
            else:
                a_xy = tuple(float(v) for v in positions[0])
                b_xy = tuple(float(v) for v in positions[1])
            return (a_xy, b_xy, True) if cid == "A" else (b_xy, a_xy, True)
        if self.vision_topic:
            pick_xy, tray_xy = self._fresh_objects(require_tray=False)
            return pick_xy, tray_xy, False
        return tuple(float(v) for v in positions[0]), tuple(float(v) for v in positions[1]), False

    def _run_primitive(self, positions, spec: dict):
        """Execute a unified atomic motion primitive in simulation or on hardware."""
        op = str(spec.get("op", "")).strip()
        if op == "pick_and_hold":
            self._primitive_pick_and_hold(positions, spec)
        elif op == "move_held_cup":
            self._primitive_move_held_cup(spec)
        elif op == "move_arm":
            self._primitive_move_arm(positions, spec)
        elif op == "place_held_cup":
            self._primitive_place_held_cup(spec)
        elif op == "pick_and_place_cup":
            self._primitive_pick_and_place_cup(positions, spec)
        else:
            raise RuntimeError(f"不支持的原子动作: {op}")

    def _primitive_pick_and_hold(self, positions, spec: dict):
        cup_id = str(spec.get("cup", "cup")).strip()
        pick_xy, other_xy, is_dual = self._resolve_cup_and_obstacle(positions, cup_id)
        if spec.get("height_above_table_m") is not None:
            height_m = float(spec["height_above_table_m"]) + GRASP_HEIGHT
        else:
            height_m = float(spec.get("height_m", 0.22))
        if spec.get("target_xyz") is not None:
            raw_x, raw_y, raw_z = spec["target_xyz"]
        else:
            raw_x = float(spec.get("x_m", pick_xy[0]))
            raw_y = float(spec.get("y_m", pick_xy[1]))
            raw_z = height_m
        target_xyz = validate_air_xyz(raw_x, raw_y, raw_z)
        sim = CupTransfer(
            self.urdf, pick_xy, other_xy, local_plan=False, moveit_home=True,
            allow_pick_on_tray=not is_dual, hold_at_end=True,
            receiver_xy=other_xy if is_dual else None,
        )
        actual_start = None
        if self.execute:
            self._check_gripper_opening()
            self._home(sim, check_tray=False, check_objects=False)
            if is_dual and self.cup_pair_topic:
                pair_now = self._fresh_pair(require_four_tags=True)
                a_xy = tuple(float(v) for v in pair_now.cup_a)
                b_xy = tuple(float(v) for v in pair_now.cup_b)
                pick_xy, other_xy = (a_xy, b_xy) if cup_id.upper() == "A" else (b_xy, a_xy)
                if spec.get("target_xyz") is None and "x_m" not in spec and "y_m" not in spec:
                    target_xyz = validate_air_xyz(pick_xy[0], pick_xy[1], height_m)
                sim = CupTransfer(
                    self.urdf, pick_xy, other_xy, local_plan=False, moveit_home=True,
                    allow_pick_on_tray=False, hold_at_end=True, receiver_xy=other_xy,
                )
            elif self.vision_topic and not is_dual:
                pick_xy, other_xy = self._objects_after_home(require_tray=False)
                if spec.get("target_xyz") is None and "x_m" not in spec and "y_m" not in spec:
                    target_xyz = validate_air_xyz(pick_xy[0], pick_xy[1], height_m)
                sim = CupTransfer(
                    self.urdf, pick_xy, other_xy, local_plan=False, moveit_home=True,
                    allow_pick_on_tray=True, hold_at_end=True,
                )
            actual, opening = self._live_joints()
            if np.max(np.abs(actual - HOME)) > HOME_POSITION_TOLERANCE:
                raise RuntimeError("真机六轴未保持在初始零位")
            start = self.planner.bounded_start(sim, actual)
            actual_start = actual
        elif self.use_feedback:
            start, opening = self._live_joints()
        else:
            cur = self.node.sim
            raw_start = cur.data.qpos[cur.arm_qpos].copy()
            start = self.planner.bounded_start(sim, raw_start)
            opening = float(np.clip(cur.data.qpos[cur.finger_qpos[0]], 0.0, 0.05))

        effective_pitch, _ = self._resolve_grasp_pitch(
            pick_xy, other_xy, target=other_xy, pick_on_tray=sim.pick_on_tray, place_on_tray=False,
        )
        self.stage = f"原子动作：抓起杯子并悬停至 ({target_xyz[0]*100:.0f}, {target_xyz[1]*100:.0f}, {target_xyz[2]*100:.0f}) cm"
        try:
            steps, ctx = self.planner.plan_pick_and_hold(
                sim, start, target_xyz,
                grasp_z_offset_m=self.grasp_z_offset_m,
                grasp_radial_offset_m=self.grasp_radial_offset_m,
                radial_pitch_deg=effective_pitch,
                actual_opening=float(np.clip(opening, 0.0, 0.05)),
                actual_start=actual_start,
                auto_radial_compensation=bool(self.execute),
            )
        except Exception:
            if self.execute or np.max(np.abs(start - HOME)) <= HOME_POSITION_TOLERANCE:
                raise
            self._home_sim(positions)
            cur = self.node.sim
            start = self.planner.bounded_start(sim, cur.data.qpos[cur.arm_qpos].copy())
            opening = float(np.clip(cur.data.qpos[cur.finger_qpos[0]], 0.0, 0.05))
            steps, ctx = self.planner.plan_pick_and_hold(
                sim, start, target_xyz,
                grasp_z_offset_m=self.grasp_z_offset_m,
                grasp_radial_offset_m=self.grasp_radial_offset_m,
                radial_pitch_deg=effective_pitch,
                actual_opening=opening,
                actual_start=None,
                auto_radial_compensation=False,
            )
        ctx["cup_id"] = cup_id
        ctx["is_dual"] = is_dual
        ctx["other_xy"] = other_xy

        if self.execute:
            self._sweep_table_check(pick_xy, other_xy, steps, receiver_xy=other_xy if is_dual else None)
            if self.vision_topic and not is_dual:
                self._check_objects_unchanged(pick_xy, other_xy, check_tray=False)
            self._hardware_ready(idle=True)
            for step in steps:
                self._check_stop()
                self._hardware_ready()
                self.stage = f"空中悬停：{PHASE_LABELS.get(step.phase.name, step.phase.name)}"
                if step.trajectory is None:
                    if step.phase.name not in ("HoldInAir", "HoldAtMouth", "Settle"):
                        self._gripper(step.phase.name)
                else:
                    self._arm_step(None, step)
            self.mouth_context = ctx
            self.message = f"杯子已举至空中 ({target_xyz[0]*100:.1f}, {target_xyz[1]*100:.1f}, {target_xyz[2]*100:.1f}) cm 并稳态保持"
            return

        sim.phases = tuple(step.phase for step in steps)
        sim.reset()
        max_ticks = math.ceil(sum(step.phase.seconds for step in steps) / DT) + 2 * len(steps)
        for tick in range(max_ticks):
            if tick % 25 == 0:
                self._check_stop()
            sim.step()
            if sim.result or sim.holding_at_mouth:
                break
        if not sim.holding_at_mouth:
            raise RuntimeError(sim.result or "空中举杯仿真预检未到达保持态")
        sim.reset()
        with self.lock:
            self._check_stop()
            self.node.sim = sim
            self.node.geometry = self.node._scene_geometries()
            self.node.active = True
        while not sim.holding_at_mouth and not sim.result:
            self._check_stop()
            self.stage = f"空中举杯：{PHASE_LABELS.get(sim.phase, sim.phase)}"
            time.sleep(0.02)
        if not sim.holding_at_mouth:
            raise RuntimeError(sim.result or "空中举杯未完成")
        self.mouth_context = ctx
        self.message = f"杯子已举至空中 ({target_xyz[0]*100:.1f}, {target_xyz[1]*100:.1f}, {target_xyz[2]*100:.1f}) cm 并稳态保持"

    def _primitive_move_held_cup(self, spec: dict):
        ctx = self.mouth_context
        cur_xyz = tuple(float(v) for v in ctx.get("held_xyz", ctx["serve_mouth"]))
        if spec.get("target_xyz") is not None:
            raw_x, raw_y, raw_z = spec["target_xyz"]
        else:
            dx, dy, dz = spec.get("delta_xyz", (0.0, 0.0, 0.0))
            raw_x = float(spec.get("x_m", cur_xyz[0] + float(dx)))
            raw_y = float(spec.get("y_m", cur_xyz[1] + float(dy)))
            if spec.get("height_above_table_m") is not None:
                raw_z = float(spec["height_above_table_m"]) + GRASP_HEIGHT
            else:
                raw_z = float(spec.get("height_m", cur_xyz[2] + float(dz)))
        target_xyz = validate_air_xyz(raw_x, raw_y, raw_z)
        if self.execute:
            actual, _ = self._live_joints()
            return_xy = tuple(ctx["return_xy"])
            tray_xy = tuple(ctx["tray_xy"])
            sim_plan = CupTransfer(
                self.urdf, return_xy, tray_xy, local_plan=False, moveit_home=True,
                allow_pick_on_tray=not ctx.get("is_dual", False), hold_at_end=True,
                receiver_xy=tuple(ctx["other_xy"]) if ctx.get("is_dual") else None,
            )
            start = self.planner.bounded_start(sim_plan, actual)
            steps, new_ctx = self.planner.plan_move_held_cup(
                sim_plan, start, ctx, target_xyz, grasp_radial_offset_m=self.grasp_radial_offset_m,
            )
            self._sweep_table_check(
                return_xy, tray_xy, steps, receiver_xy=tuple(ctx["other_xy"]) if ctx.get("is_dual") else None,
            )
            for step in steps:
                self._check_stop()
                self._hardware_ready()
                self.stage = f"空中移杯：{PHASE_LABELS.get(step.phase.name, step.phase.name)}"
                if step.trajectory is not None:
                    self._arm_step(None, step)
            self.mouth_context = new_ctx
            self.message = f"已将手中杯子移至空中 ({target_xyz[0]*100:.1f}, {target_xyz[1]*100:.1f}, {target_xyz[2]*100:.1f}) cm"
            return

        live_sim = self.node.sim
        with self.lock:
            raw_start = live_sim.data.qpos[live_sim.arm_qpos].copy()
        start = self.planner.bounded_start(live_sim, raw_start)
        steps, new_ctx = self.planner.plan_move_held_cup(
            live_sim, start, ctx, target_xyz, grasp_radial_offset_m=self.grasp_radial_offset_m,
        )
        phases = [step.phase for step in steps]
        with self.lock:
            preview_res = live_sim.preview_continuation(phases, hold_at_end=True)
        if not preview_res or not preview_res.startswith("Success:"):
            raise RuntimeError(preview_res or "空中移杯碰撞预检未通过")
        with self.lock:
            self._check_stop()
            live_sim.continue_phases(phases, hold_at_end=True)
            self.node.active = True
        while not live_sim.holding_at_mouth and not live_sim.result:
            self._check_stop()
            time.sleep(0.02)
        if not live_sim.holding_at_mouth:
            raise RuntimeError(live_sim.result or "空中移杯未完成")
        self.mouth_context = new_ctx
        self.message = f"已将手中杯子移至空中 ({target_xyz[0]*100:.1f}, {target_xyz[1]*100:.1f}, {target_xyz[2]*100:.1f}) cm"

    def _primitive_move_arm(self, positions, spec: dict):
        """Move the arm TCP directly from its live pose without requiring camera cup detection or touching gripper."""
        if self.mouth_context is not None:
            self._primitive_move_held_cup(spec)
            return
        delta_xyz = tuple(float(v) for v in spec.get("delta_xyz", (0.0, 0.0, 0.0)))
        target_xyz_arg = spec.get("target_xyz")
        height_m = (
            float(spec["height_above_table_m"]) + GRASP_HEIGHT
            if spec.get("height_above_table_m") is not None
            else (float(spec["height_m"]) if spec.get("height_m") is not None else None)
        )
        if self.execute:
            actual, opening = self._live_joints()
            sim_plan = CupTransfer(
                self.urdf, *positions, local_plan=False, moveit_home=True, table_only=True,
            )
            start = self.planner.bounded_start(sim_plan, actual)
            steps, dst_xyz = self.planner.plan_move_arm_relative(
                sim_plan,
                start,
                opening,
                delta_xyz=delta_xyz,
                target_xyz=target_xyz_arg,
                height_m=height_m,
            )
            self._sweep_table_check(positions[0], positions[1], steps)
            self._hardware_ready(idle=True)
            for step in steps:
                self._check_stop()
                self._hardware_ready()
                self.stage = f"移动机械臂：{PHASE_LABELS.get(step.phase.name, step.phase.name)}"
                if step.trajectory is not None:
                    self._arm_step(None, step)
            self.message = f"机械臂已移至 ({dst_xyz[0]*100:.1f}, {dst_xyz[1]*100:.1f}, {dst_xyz[2]*100:.1f}) cm"
            return

        live_sim = self.node.sim
        with self.lock:
            raw_start = live_sim.data.qpos[live_sim.arm_qpos].copy()
            opening = float(np.clip(live_sim.data.qpos[live_sim.finger_qpos[0]], 0.0, 0.05))
        start = self.planner.bounded_start(live_sim, raw_start)
        steps, dst_xyz = self.planner.plan_move_arm_relative(
            live_sim,
            start,
            opening,
            delta_xyz=delta_xyz,
            target_xyz=target_xyz_arg,
            height_m=height_m,
        )
        phases = [step.phase for step in steps]
        with self.lock:
            self._check_stop()
            live_sim.continue_phases(phases, hold_at_end=bool(live_sim.holding_at_mouth))
            self.node.active = True
        while self.node.active and not live_sim.result:
            self._check_stop()
            time.sleep(0.02)
            if live_sim.holding_at_mouth:
                break
        if live_sim.result and not live_sim.result.startswith("Success:"):
            raise RuntimeError(live_sim.result)
        self.message = f"机械臂已移至 ({dst_xyz[0]*100:.1f}, {dst_xyz[1]*100:.1f}, {dst_xyz[2]*100:.1f}) cm"

    def _primitive_place_held_cup(self, spec: dict):
        ctx = self.mouth_context
        tray_xy = tuple(ctx["tray_xy"])
        target_xy = spec.get("target_xy")
        if spec.get("free_spot"):
            occupied = [ctx["other_xy"]] if ctx.get("is_dual") and ctx.get("other_xy") is not None else []
            dest_xy = find_free_table_spot(occupied)
            place_on_tray = False
        elif spec.get("below_current"):
            cur_xyz = tuple(float(v) for v in ctx.get("held_xyz", ctx["serve_mouth"]))
            dest_xy = clamp_table_xy(cur_xyz[0], cur_xyz[1])
            if ctx.get("is_dual") and ctx.get("other_xy") is not None:
                ox, oy = ctx["other_xy"]
                if math.hypot(dest_xy[0] - ox, dest_xy[1] - oy) < 0.090:
                    raise RuntimeError("当前正下方已有另一个杯子，无法原地放下")
            place_on_tray = bool(
                not ctx.get("is_dual", False) and point_inside_tray(dest_xy, tray_xy, margin=0.004)
            )
        elif target_xy is not None:
            dest_xy = clamp_table_xy(float(target_xy[0]), float(target_xy[1]))
            if spec.get("place_on_tray") is not None:
                place_on_tray = bool(spec["place_on_tray"])
            else:
                place_on_tray = bool(not ctx.get("is_dual", False) and point_inside_tray(dest_xy, tray_xy, margin=0.004))
            if not ctx.get("is_dual", False) and not place_on_tray and point_inside_tray(dest_xy, tray_xy, margin=0.004):
                place_on_tray = True
        elif spec.get("place_on_tray"):
            dest_xy = tray_xy
            place_on_tray = True
        else:
            dest_xy = tuple(ctx["return_xy"])
            place_on_tray = bool(ctx["return_on_tray"])

        do_home = bool(spec.get("home_after", False))
        if self.execute:
            actual, _ = self._live_joints()
            sim_plan = CupTransfer(
                self.urdf, dest_xy, tray_xy, local_plan=False, moveit_home=True,
                target=dest_xy, place_on_tray=place_on_tray, allow_pick_on_tray=not ctx.get("is_dual", False),
                receiver_xy=tuple(ctx["other_xy"]) if ctx.get("is_dual") else None,
            )
            start = self.planner.bounded_start(sim_plan, actual)
            steps = self.planner.plan_place_held_cup(
                sim_plan, start, ctx, target_xy=dest_xy, place_on_tray=place_on_tray,
                place_z_offset_m=self.place_z_offset_m, grasp_radial_offset_m=self.grasp_radial_offset_m,
            )
            self._sweep_table_check(
                dest_xy, tray_xy, steps, receiver_xy=tuple(ctx["other_xy"]) if ctx.get("is_dual") else None,
            )
            for step in steps:
                self._check_stop()
                self._hardware_ready()
                if step.trajectory is None:
                    self._gripper(step.phase.name)
                else:
                    self._arm_step(None, step)
            if do_home:
                sim_home = CupTransfer(
                    self.urdf, dest_xy, tray_xy, local_plan=False, moveit_home=True,
                    table_only=True, allow_pick_on_tray=True,
                )
                self._home(sim_home, cup_on_tray=place_on_tray, cup_xy=dest_xy)
            self.mouth_context = None
            suffix = "并回正" if do_home else "（已抬起撤离，未回正）"
            self.message = f"已将手中杯子放至 ({dest_xy[0]*100:.1f}, {dest_xy[1]*100:.1f}) cm{suffix}"
            return

        live_sim = self.node.sim
        with self.lock:
            raw_start = live_sim.data.qpos[live_sim.arm_qpos].copy()
        start = self.planner.bounded_start(live_sim, raw_start)
        steps = self.planner.plan_place_held_cup(
            live_sim, start, ctx, target_xy=dest_xy, place_on_tray=place_on_tray,
            place_z_offset_m=self.place_z_offset_m, grasp_radial_offset_m=self.grasp_radial_offset_m,
        )
        if do_home:
            home_step = self.planner.plan_home(
                live_sim, steps[-1].phase.path[-1], OPEN, cup_on_tray=place_on_tray, cup_xy=dest_xy,
            )
            steps = [*steps, home_step]
        phases = [step.phase for step in steps]
        with self.lock:
            preview_res = live_sim.preview_continuation(phases, target=dest_xy, place_on_tray=place_on_tray)
        if not preview_res or not preview_res.startswith("Success:"):
            raise RuntimeError(preview_res or "放下杯子碰撞预检未通过")
        with self.lock:
            self._check_stop()
            live_sim.continue_phases(phases, target=dest_xy, place_on_tray=place_on_tray, hold_at_end=False)
            self.mouth_context = None
            self.node.active = True
        while not live_sim.result:
            self._check_stop()
            time.sleep(0.02)
        if not live_sim.result.startswith("Success:"):
            raise RuntimeError(live_sim.result)
        settled_xy = (
            round(float(live_sim.data.body("cup").xpos[0]), 4),
            round(float(live_sim.data.body("cup").xpos[1]), 4),
        )
        cid = str(ctx.get("cup_id", "cup")).upper()
        if hasattr(self.node, "on_cup_relocated"):
            if ctx.get("is_dual") and cid == "B":
                self.node.on_cup_relocated(tuple(ctx["other_xy"]), settled_xy)
            else:
                self.node.on_cup_relocated(settled_xy, tray_xy)
        self.message = f"已将手中杯子放至 ({settled_xy[0]*100:.1f}, {settled_xy[1]*100:.1f}) cm"

    def _primitive_pick_and_place_cup(self, positions, spec: dict):
        cup_id = str(spec.get("cup", "cup")).strip()
        cid = cup_id.upper()
        pick_xy, other_xy, is_dual = self._resolve_cup_and_obstacle(positions, cup_id)
        if spec.get("free_spot"):
            dest_xy = find_free_table_spot([pick_xy, other_xy])
        elif spec.get("target_xy") is not None:
            dest_xy = clamp_table_xy(float(spec["target_xy"][0]), float(spec["target_xy"][1]))
        else:
            raise RuntimeError("pick_and_place_cup 缺少 target_xy 或 free_spot")

        do_home = bool(spec.get("home_after", False))
        if not is_dual:
            self._transfer(
                positions,
                target_xy=dest_xy if not spec.get("place_on_tray") else None,
                task_label=f"搬运杯子至 ({dest_xy[0]*100:.0f}, {dest_xy[1]*100:.0f}) cm",
                home_after=do_home,
                require_home_start=False,
            )
            return

        if math.hypot(dest_xy[0] - other_xy[0], dest_xy[1] - other_xy[1]) < 0.090:
            raise RuntimeError("目标位置与另一个杯子过近，存在碰撞风险")
        pitch_deg, _ = self._resolve_grasp_pitch(
            pick_xy, other_xy, target=dest_xy, pick_on_tray=False, place_on_tray=False,
        )
        move = SimpleNamespace(
            from_xy=pick_xy,
            to_xy=dest_xy,
            pitch_deg=pitch_deg,
            reason=f"移至 ({dest_xy[0]*100:.0f}, {dest_xy[1]*100:.0f}) cm",
        )
        if self.execute:
            self._check_gripper_opening()
            sim_h = CupTransfer(
                self.urdf, pick_xy, other_xy, target=dest_xy,
                local_plan=False, moveit_home=True, place_on_tray=False, receiver_xy=other_xy,
            )
            self._home(sim_h, check_objects=False)
            actual, opening = self._live_joints()
            start = self.planner.bounded_start(sim_h, actual)
            self._relocate_cup_for_pour_hardware(
                move, other_xy, cid, start=start, opening=opening, actual_start=actual,
                stage_prefix="原子搬运：",
            )
            self.message = f"已将 {cid} 杯搬运至 ({dest_xy[0]*100:.1f}, {dest_xy[1]*100:.1f}) cm"
            return

        try:
            self._relocate_cup_for_pour_sim(
                move, other_xy, cid, stage_prefix="原子搬运：",
                home_after=do_home, require_home_start=False,
            )
        except RuntimeError as exc:
            if pitch_deg <= SIDE_PUSH_MAX_PITCH_DEG and "PrePush" in str(exc):
                fallback_move = SimpleNamespace(
                    from_xy=pick_xy,
                    to_xy=dest_xy,
                    pitch_deg=50.0,
                    reason=f"改用 50° 斜上避障抓取移至 ({dest_xy[0]*100:.0f}, {dest_xy[1]*100:.0f}) cm",
                )
                self._relocate_cup_for_pour_sim(
                    fallback_move, other_xy, cid, stage_prefix="原子搬运（避障重试）：",
                    home_after=do_home, require_home_start=False,
                )
            else:
                raise
        settled_xy = (
            round(float(self.node.sim.data.body("cup").xpos[0]), 4),
            round(float(self.node.sim.data.body("cup").xpos[1]), 4),
        )
        if hasattr(self.node, "on_cup_relocated"):
            if cid == "A":
                self.node.on_cup_relocated(settled_xy, other_xy)
            else:
                self.node.on_cup_relocated(other_xy, settled_xy)
        self.message = f"已将 {cid} 杯搬运至 ({settled_xy[0]*100:.1f}, {settled_xy[1]*100:.1f}) cm"

    def _sweep_table_check(self, pick, tray, steps, *, receiver_xy=None):
        # Fast kinematic collision sweep against table in MuJoCo (~30 ms instead of 22 s dynamics freeze);
        # MoveIt already validated full link, tray/receiver, and attached-cup collision geometry.
        sim_table = CupTransfer(
            self.urdf, pick, tray, local_plan=False, moveit_home=True,
            table_only=True, allow_pick_on_tray=True, receiver_xy=receiver_xy,
        )
        sweep_data = sim_table.data
        for step in steps:
            if step.trajectory is None:
                continue
            jaw = step.phase.jaw_start
            sweep_data.qpos[sim_table.finger_qpos] = (jaw, -jaw)
            for first, last in zip(step.phase.path, step.phase.path[1:]):
                if collision := sim_table.sweep_collision(
                    self.planner._samples(first, last), sweep_data, environment_only=True,
                ):
                    raise RuntimeError(f"MuJoCo 桌面碰撞预检未通过 ({step.phase.name})：{collision}")

    def _transfer_overhead_radial(self, sim, start, opening, pick, tray, pitch_deg, *,
                                  goal_xy=None, place_on_tray=True, task_label="", actual_start=None,
                                  check_tray=True, raw_pick=None, verify_target=None):
        """Pure-overhead hardware execution at any chosen pitch angle (<=35 deg side push-in, >35 deg angled top-down)."""
        place_xy = tray if goal_xy is None else goal_xy
        check_pick = pick if raw_pick is None else raw_pick
        verify_xy = place_xy if verify_target is None else verify_target
        strategy = "水平侧推" if pitch_deg <= SIDE_PUSH_MAX_PITCH_DEG else "斜上抓取"
        prefix = f"{task_label} · " if task_label else ""
        r_cup = math.hypot(float(pick[0]), float(pick[1]))
        eff_radial = effective_radial_offset(self.grasp_radial_offset_m, pitch_deg)
        eff_place_radial = effective_place_radial_offset(self.grasp_radial_offset_m, pitch_deg)
        r_place = math.hypot(float(place_xy[0]), float(place_xy[1])) + eff_place_radial
        eff_gz = effective_z_offset(self.grasp_z_offset_m, r_cup, pitch_deg, eff_radial)
        eff_pz = effective_z_offset(self.place_z_offset_m, r_place, pitch_deg, eff_place_radial)
        self.node.get_logger().info(
            f"[Auto-Z] pitch={pitch_deg:.0f}°, r_cup={r_cup*100:.1f}cm -> grasp_z_off={eff_gz*1000:.1f}mm "
            f"(base {self.grasp_z_offset_m*1000:.1f}mm); r_place={r_place*100:.1f}cm -> place_z_off={eff_pz*1000:.1f}mm "
            f"(base {self.place_z_offset_m*1000:.1f}mm), eff_radial={eff_radial*1000:+.1f}mm, "
            f"place_radial={eff_place_radial*1000:+.1f}mm"
        )
        self.locked_objects = {"cup": pick, "tray": tray}
        self.stage = f"{prefix}纯顶视规划 ({pitch_deg:.0f}° {strategy})"
        steps = self.planner.plan_from_pregrasp(
            sim, start, None,
            grasp_z_offset_m=self.grasp_z_offset_m,
            place_z_offset_m=self.place_z_offset_m,
            grasp_radial_offset_m=self.grasp_radial_offset_m,
            place_center_xy=place_xy,
            radial_pitch_deg=pitch_deg,
            from_home=True,
            actual_opening=opening,
            actual_start=actual_start,
            place_on_tray=place_on_tray,
        )
        self._sweep_table_check(pick, tray, steps)
        self._check_objects_unchanged(check_pick, tray, check_tray=check_tray)
        self._hardware_ready(idle=True)
        actual, _ = self._live_joints()
        if (np.max(np.abs(actual - start)) > HOME_POSITION_TOLERANCE
                or np.max(np.abs(actual - HOME)) > HOME_POSITION_TOLERANCE):
            raise RuntimeError("真机在夹取规划期间离开了初始零位")
        for step in steps:
            self._check_stop()
            self._hardware_ready()
            self.stage = f"{prefix}执行中 ({pitch_deg:.0f}° {strategy})：{PHASE_LABELS.get(step.phase.name, step.phase.name)}"
            if step.trajectory is None:
                self._gripper(step.phase.name)
            else:
                self._arm_step(None, step)
        if self.auto_home_after_transfer:
            self.stage = "任务完成，正在自动回正"
            sim_home = CupTransfer(
                self.urdf, pick, tray, local_plan=False, moveit_home=True,
                table_only=True, allow_pick_on_tray=True,
            )
            self._home(sim_home, cup_on_tray=place_on_tray, cup_xy=place_xy)
        self.stage = "正在通过顶视相机确认放置结果"
        self._verify_placement(verify_xy, tray=tray, place_on_tray=place_on_tray)
        place_desc = (
            "俯视相机确认杯子位于托盘内"
            if place_on_tray
            else f"俯视相机确认杯子已移至 ({verify_xy[0] * 100:.1f}, {verify_xy[1] * 100:.1f}) cm"
        )
        suffix = f"并已自动回正，{place_desc}" if self.auto_home_after_transfer else f"，{place_desc}"
        self.message = f"{prefix}{pitch_deg:.0f}° ({strategy}) 执行完毕{suffix}"

    def _transfer_with_wrist_ibvs(self, sim, start, opening, initial_pick, tray, *,
                                  goal_xy=None, place_on_tray=True, task_label="", actual_start=None,
                                  check_tray=True):
        """Two-stage coarse-to-fine execution: 25-deg or 45-deg wrist IBVS -> grasp at chosen pitch."""
        place_target = tray if goal_xy is None else goal_xy
        prefix = f"{task_label} · " if task_label else ""
        self.locked_objects = {"cup": initial_pick, "tray": tray}
        initial_pitch, _ = self._resolve_grasp_pitch(
            initial_pick, tray, target=place_target, pick_on_tray=sim.pick_on_tray, place_on_tray=place_on_tray,
        )
        use_steep_ibvs = (
            (initial_pitch > SIDE_PUSH_MAX_PITCH_DEG and self.wrist_ibvs_steep is not None)
            or (self.wrist_ibvs is None and self.wrist_ibvs_steep is not None)
        )
        cal = self.wrist_ibvs_steep if use_steep_ibvs else self.wrist_ibvs
        obs_pitch = float(cal.obs_pitch_deg)
        obs_height = float(cal.obs_height_m)
        view_offset_0 = cal.view_offset_xy_m
        self.stage = f"{prefix}阶段一：规划 {obs_pitch:.0f}° 顶视粗定位预抓取路径"
        try:
            pregrasp_steps, orientation, yaw_rad, world_view_offset = self.planner.plan_pregrasp(
                sim, start, opening, actual_start=actual_start,
                view_offset_xy=view_offset_0, obs_height_m=obs_height, radial_pitch_deg=obs_pitch,
            )
        except (ValueError, RuntimeError) as exc:
            self.node.get_logger().warning(
                f"{obs_pitch:.0f}-deg wrist observation pose unreachable ({exc}); "
                f"falling back to overhead pick at {initial_pitch:.0f} deg"
            )
            adj_pick = initial_pick
            adj_target = place_target
            cached_t = float(getattr(self, "_last_ibvs_tangential_m", 0.0))
            if abs(cached_t) > 1e-4:
                pyaw = math.atan2(float(initial_pick[1]), float(initial_pick[0]))
                adj_pick = (
                    float(initial_pick[0] - math.sin(pyaw) * cached_t),
                    float(initial_pick[1] + math.cos(pyaw) * cached_t),
                )
                tyaw = math.atan2(float(place_target[1]), float(place_target[0]))
                adj_target = (
                    float(place_target[0] - math.sin(tyaw) * cached_t),
                    float(place_target[1] + math.cos(tyaw) * cached_t),
                )
                self.node.get_logger().info(
                    f"[Fallback Hand-Eye] Applied cached tangential offset t={cached_t * 1000:+.1f} mm -> "
                    f"pick=({adj_pick[0]:.3f}, {adj_pick[1]:.3f}), target=({adj_target[0]:.3f}, {adj_target[1]:.3f})"
                )
            sim_adj = CupTransfer(
                self.urdf, adj_pick, tray, local_plan=False, moveit_home=True,
                target=adj_target, place_on_tray=place_on_tray, allow_pick_on_tray=True,
            )
            self._transfer_overhead_radial(
                sim_adj, start, opening, adj_pick, tray, initial_pitch,
                goal_xy=adj_target, place_on_tray=place_on_tray, task_label=task_label, actual_start=actual_start,
                check_tray=check_tray, raw_pick=initial_pick, verify_target=place_target,
            )
            return
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)
        rot2d = np.array([[c, -s], [s, c]], dtype=np.float64)
        self._check_objects_unchanged(initial_pick, tray, check_tray=check_tray)
        self._hardware_ready(idle=True)
        actual, _ = self._live_joints()
        if (np.max(np.abs(actual - start)) > HOME_POSITION_TOLERANCE
                or np.max(np.abs(actual - HOME)) > HOME_POSITION_TOLERANCE):
            raise RuntimeError("真机在预抓取规划期间离开了初始零位")

        self.stage = f"阶段一：移动至 {obs_pitch:.0f}° 腕部观测位" if use_steep_ibvs else "阶段一：移动至侧后方观测位"
        for step in pregrasp_steps:
            self._check_stop()
            self._hardware_ready()
            if step.trajectory is None:
                self._gripper(step.phase.name)
            else:
                self._arm_step(None, step)

        current_pick = np.asarray(initial_pick, dtype=np.float64)
        overhead_arr = np.asarray(initial_pick, dtype=np.float64)
        prev_err_px = None
        prev_step_m = 0.0
        ibvs_valid = False
        max_initial_raw_m = max(cal.max_total_correction_m * 1.4, 0.075)
        max_iters = max(int(cal.max_iterations), 7)
        for iteration in range(1, max_iters + 1):
            self.stage = f"阶段二：{obs_pitch:.0f}° 腕部视觉伺服对中 ({iteration}/{max_iters})"
            time.sleep(0.25)
            after_ns = self.node.get_clock().now().nanoseconds
            observed_px = self._fresh_wrist_cup(after_ns=after_ns, cal=cal)
            if observed_px is None:
                self.node.get_logger().warning("Wrist camera did not detect cup near target; falling back to overhead pick")
                current_pick = overhead_arr.copy()
                ibvs_valid = False
                break
            raw_delta_xy, err_px = cal.compute_correction(observed_px, gain=1.0, max_step_m=10.0)
            raw_dist_m = float(np.linalg.norm(raw_delta_xy))
            if iteration == 1 and raw_dist_m > max_initial_raw_m:
                self.node.get_logger().warning(
                    f"Wrist IBVS initial offset too large (err={err_px:.1f} px, ~{raw_dist_m * 1000:.1f} mm > "
                    f"{max_initial_raw_m * 1000:.1f} mm); likely background distraction — falling back to overhead pick"
                )
                current_pick = overhead_arr.copy()
                ibvs_valid = False
                break
            if prev_err_px is not None and prev_step_m >= 0.012:
                # A real cup at table distance shifts ~2.5-3.0 px/mm; a distant background object shifts much less
                # or diverges. If a >=12 mm step reduced pixel error by <20% of expected, abort IBVS and use overhead.
                expected_drop_px = prev_step_m * 2200.0
                actual_drop_px = prev_err_px - err_px
                if actual_drop_px < 0.25 * expected_drop_px and err_px > cal.stop_tolerance_px * 3.0:
                    self.node.get_logger().warning(
                        f"Wrist IBVS stalled on distant/invalid target (err {prev_err_px:.1f} -> {err_px:.1f} px "
                        f"after {prev_step_m * 1000:.1f} mm step); falling back to overhead pick"
                    )
                    current_pick = overhead_arr.copy()
                    ibvs_valid = False
                    break
            local_delta_xy, err_px = cal.compute_correction(observed_px)
            delta_xy = rot2d @ local_delta_xy
            self.node.get_logger().info(
                f"Wrist IBVS ({obs_pitch:.0f}deg) iter {iteration}: err={err_px:.1f} px, "
                f"dXY=({delta_xy[0]*1000:+.1f}, {delta_xy[1]*1000:+.1f}) mm"
            )
            ibvs_valid = True
            if err_px <= cal.stop_tolerance_px:
                self.node.get_logger().info(f"Wrist IBVS ({obs_pitch:.0f}deg) converged at {err_px:.1f} px")
                break
            candidate_pick = current_pick + delta_xy
            total_shift = float(np.linalg.norm(candidate_pick - overhead_arr))
            if total_shift > cal.max_total_correction_m:
                raise RuntimeError(
                    f"腕部伺服累计修正 {total_shift * 1000:.1f} mm 超出安全上限 {cal.max_total_correction_m * 1000:.1f} mm"
                )
            sim_shift = CupTransfer(
                self.urdf, candidate_pick, tray, local_plan=False, moveit_home=True, table_only=True,
            )
            actual_q, _ = self._live_joints()
            try:
                shift_step = self.planner.plan_ibvs_shift(
                    sim_shift, actual_q, candidate_pick, orientation, jaw=OPEN,
                    view_offset_xy=world_view_offset, obs_height_m=obs_height,
                )
            except (ValueError, RuntimeError) as exc:
                # Observation pose reached the inner/outer workspace limit (e.g. cup at r=16 cm
                # with -55 mm pullback hits r_obs=11.9 cm < 12.0 cm). Apply the remaining
                # camera-measured correction open-loop and proceed directly to Stage 3 grasp.
                rem_local, _ = cal.compute_correction(observed_px, gain=1.0, max_step_m=cal.max_step_m)
                rem_world = rot2d @ rem_local
                rem_cand = current_pick + rem_world
                if float(np.linalg.norm(rem_cand - overhead_arr)) <= cal.max_total_correction_m:
                    current_pick = rem_cand
                else:
                    current_pick = candidate_pick
                self.node.get_logger().warning(
                    f"Wrist IBVS ({obs_pitch:.0f}deg) iter {iteration} hit observation reach limit ({exc}); "
                    f"applying residual camera offset open-loop and proceeding to grasp"
                )
                break
            self._arm_step(None, shift_step, measured_start=actual_q)
            prev_err_px = err_px
            prev_step_m = float(np.linalg.norm(delta_xy))
            current_pick = candidate_pick

        # Cross-validate Wrist IBVS against the unoccluded Overhead ArUco initial_pick.
        # Decompose into gripper-local (radial, tangential): tangential centering has no height-sag
        # parallax and must NOT be truncated when radial parallax is larger at close radii (r < 30 cm).
        diff_vec = current_pick - overhead_arr
        diff_m = float(np.linalg.norm(diff_vec))
        local_raw = rot2d.T @ diff_vec
        self.node.get_logger().info(
            f"[Cross-Check/{obs_pitch:.0f}deg] Overhead=({initial_pick[0]:.3f}, {initial_pick[1]:.3f}), "
            f"Wrist=({current_pick[0]:.3f}, {current_pick[1]:.3f}), diff={diff_m * 1000:.1f} mm "
            f"(local r={local_raw[0] * 1000:+.1f} mm, t={local_raw[1] * 1000:+.1f} mm)"
        )
        max_diff_m = max(0.065, cal.max_total_correction_m + 0.005) if use_steep_ibvs else 0.055
        if diff_m > max_diff_m:
            raise RuntimeError(
                f"顶视与腕部相机交叉校验偏差过大 ({diff_m * 1000:.1f} mm > {max_diff_m * 1000:.0f} mm)，已中止抓取"
            )
        r_overhead = math.hypot(float(initial_pick[0]), float(initial_pick[1]))
        if use_steep_ibvs:
            # 45-deg IBVS directly encodes the angled fingertip center (~+18..22 mm forward of overhead TCP),
            # so allow full calibrated radial adjustment without height-sag truncation.
            clamped_r = float(np.clip(local_raw[0], -0.030, 0.035))
        else:
            # At close radii (<28 cm), 25-deg wrist camera sits higher than at the 38 cm calibration point,
            # creating negative radial parallax; at far radii (>42 cm), extra arm sag lowers the camera
            # and creates positive radial parallax that would over-push into the cup.
            min_r_clamp = -0.002 if r_overhead < 0.28 else -0.010
            max_r_clamp = 0.004 if r_overhead > 0.42 else 0.010
            clamped_r = float(np.clip(local_raw[0], min_r_clamp, max_r_clamp))
        clamped_t = float(np.clip(local_raw[1], -0.028, 0.028))
        if ibvs_valid:
            self._last_ibvs_tangential_m = clamped_t
        if abs(clamped_r - local_raw[0]) > 1e-4 or abs(clamped_t - local_raw[1]) > 1e-4:
            self.node.get_logger().warning(
                f"Cross-check clamped local wrist offset from "
                f"(r={local_raw[0] * 1000:+.1f}, t={local_raw[1] * 1000:+.1f}) mm to "
                f"(r={clamped_r * 1000:+.1f}, t={clamped_t * 1000:+.1f}) mm"
            )
            current_pick = overhead_arr + rot2d @ np.array([clamped_r, clamped_t], dtype=np.float64)

        refined_pick = (float(current_pick[0]), float(current_pick[1]))
        effective_pitch, _ = self._resolve_grasp_pitch(
            refined_pick, tray, target=place_target, pick_on_tray=sim.pick_on_tray, place_on_tray=place_on_tray,
        )
        steep_aligned = bool(use_steep_ibvs and ibvs_valid and abs(effective_pitch - obs_pitch) <= 5.0)
        # Transfer the J1/gripper-local hand-eye offset measured by Wrist IBVS onto the placement target
        # symmetrically so the held cup lands dead-center on place_target.
        place_center_xy = (float(place_target[0]), float(place_target[1]))
        if ibvs_valid:
            local_hand_eye = rot2d.T @ (current_pick - overhead_arr)
            if steep_aligned:
                r_transfer = float(np.clip(local_hand_eye[0], -0.030, 0.030))
                t_transfer = float(np.clip(local_hand_eye[1], -0.028, 0.028))
            else:
                # Cap hand-eye transfer in 25 deg mode so local ArUco/perspective distortion at one
                # corner of the table (e.g. +21 mm tangential) never shifts the tray on the other side.
                r_transfer = float(np.clip(local_hand_eye[0], -0.004, 0.010))
                t_transfer = float(np.clip(local_hand_eye[1], -0.008, 0.008))
            local_transfer = np.array([r_transfer, t_transfer], dtype=np.float64)
            target_yaw = math.atan2(float(place_target[1]), float(place_target[0]))
            ct, st = math.cos(target_yaw), math.sin(target_yaw)
            target_shift = np.array([[ct, -st], [st, ct]], dtype=np.float64) @ local_transfer
            place_center_xy = (float(place_target[0] + target_shift[0]), float(place_target[1] + target_shift[1]))
            self.node.get_logger().info(
                f"[Place-Center] target=({place_target[0]:.3f}, {place_target[1]:.3f}) + hand_eye(r={local_transfer[0]*1000:+.1f}, "
                f"t={local_transfer[1]*1000:+.1f})mm -> ({place_center_xy[0]:.3f}, {place_center_xy[1]:.3f}), "
                f"steep_aligned={steep_aligned}, symmetric_radial={self.grasp_radial_offset_m*1000:+.1f}mm"
            )
        r_cup = math.hypot(refined_pick[0], refined_pick[1])
        eff_radial = effective_radial_offset(
            self.grasp_radial_offset_m, effective_pitch, auto_compensate=not steep_aligned,
        )
        eff_place_radial = effective_place_radial_offset(
            self.grasp_radial_offset_m, effective_pitch, auto_compensate=not steep_aligned,
            place_compensate=True,
        )
        r_tray = math.hypot(place_center_xy[0], place_center_xy[1]) + eff_place_radial
        eff_gz = effective_z_offset(self.grasp_z_offset_m, r_cup, effective_pitch, eff_radial)
        eff_pz = effective_z_offset(self.place_z_offset_m, r_tray, effective_pitch, eff_place_radial)
        self.node.get_logger().info(
            f"[Auto-Z] pitch={effective_pitch:.0f}°, r_cup={r_cup*100:.1f}cm -> grasp_z_off={eff_gz*1000:.1f}mm "
            f"(base {self.grasp_z_offset_m*1000:.1f}mm); r_place={r_tray*100:.1f}cm -> place_z_off={eff_pz*1000:.1f}mm "
            f"(base {self.place_z_offset_m*1000:.1f}mm), eff_radial={eff_radial*1000:+.1f}mm, "
            f"place_radial={eff_place_radial*1000:+.1f}mm (steep_aligned={steep_aligned})"
        )
        strategy = "水平侧推" if effective_pitch <= SIDE_PUSH_MAX_PITCH_DEG else "斜上抓取"
        self.stage = f"{prefix}阶段三：规划 {effective_pitch:.0f}° {strategy}与放置路径"
        self.locked_objects = {"cup": refined_pick, "tray": tray}
        try:
            sim_fine = CupTransfer(
                self.urdf, refined_pick, tray, local_plan=False, moveit_home=True,
                target=place_center_xy, place_on_tray=place_on_tray, allow_pick_on_tray=True,
            )
        except ValueError as exc:
            if "overlap" not in str(exc):
                raise
            self.node.get_logger().warning(
                f"Refined pick/place grazed tray margin ({exc}); planning with table-only support"
            )
            sim_fine = CupTransfer(
                self.urdf, refined_pick, tray, local_plan=False, moveit_home=True,
                target=place_center_xy, place_on_tray=place_on_tray, allow_pick_on_tray=True, table_only=True,
            )
        actual_q, _ = self._live_joints()
        bounded_q = self.planner.bounded_start(sim_fine, actual_q)
        fine_steps = self.planner.plan_from_pregrasp(
            sim_fine, bounded_q, orientation,
            view_offset_xy=world_view_offset,
            obs_height_m=obs_height,
            grasp_z_offset_m=self.grasp_z_offset_m,
            place_z_offset_m=self.place_z_offset_m,
            grasp_radial_offset_m=self.grasp_radial_offset_m,
            place_center_xy=place_center_xy,
            radial_pitch_deg=effective_pitch,
            auto_radial_offset=not steep_aligned,
            place_on_tray=place_on_tray,
        )
        self._sweep_table_check(refined_pick, tray, fine_steps)

        for step in fine_steps:
            self._check_stop()
            self._hardware_ready()
            self.stage = f"{prefix}阶段三 ({effective_pitch:.0f}° {strategy})：{PHASE_LABELS.get(step.phase.name, step.phase.name)}"
            if step.trajectory is None:
                self._gripper(step.phase.name)
            else:
                self._arm_step(None, step)
        if self.auto_home_after_transfer:
            self.stage = "任务完成，正在自动回正"
            sim_home = CupTransfer(
                self.urdf, refined_pick, tray, local_plan=False, moveit_home=True,
                table_only=True, allow_pick_on_tray=True,
            )
            self._home(sim_home, cup_on_tray=place_on_tray, cup_xy=place_center_xy)
        self.stage = "正在通过顶视相机确认放置结果"
        self._verify_placement(place_target, tray=tray, place_on_tray=place_on_tray)
        place_desc = (
            "俯视相机确认杯子位于托盘内"
            if place_on_tray
            else f"俯视相机确认杯子已移至 ({place_target[0] * 100:.1f}, {place_target[1] * 100:.1f}) cm"
        )
        suffix = f"并已自动回正，{place_desc}" if self.auto_home_after_transfer else f"，{place_desc}"
        self.message = f"{prefix}双相机精对中 + {effective_pitch:.0f}° ({strategy}) 执行完毕{suffix}"

    def _relocate_cup_for_pour_sim(self, move, other_xy, cup_label, *, stage_prefix="",
                                   home_after=True, require_home_start=True):
        """Move one cup in simulation while treating the other cup as an obstacle."""
        sim = CupTransfer(
            self.urdf, move.from_xy, other_xy, target=move.to_xy, local_plan=False,
            moveit_home=True, place_on_tray=False, receiver_xy=other_xy,
        )
        cur = self.node.sim
        raw_start = cur.data.qpos[cur.arm_qpos].copy()
        if require_home_start and np.max(np.abs(raw_start - HOME)) > HOME_POSITION_TOLERANCE:
            self._home_sim((move.from_xy, other_xy))
            cur = self.node.sim
            raw_start = cur.data.qpos[cur.arm_qpos].copy()
        start = self.planner.bounded_start(sim, raw_start)
        opening = float(np.clip(cur.data.qpos[cur.finger_qpos[0]], 0.0, 0.05))
        self.stage = f"{stage_prefix}自动调整杯子 {cup_label}（{move.reason}，{move.pitch_deg:.0f}° 抓取）"
        try:
            steps = self.planner.plan_from_pregrasp(
                sim, start, None,
                grasp_z_offset_m=self.grasp_z_offset_m,
                place_z_offset_m=self.place_z_offset_m,
                grasp_radial_offset_m=self.grasp_radial_offset_m,
                place_center_xy=move.to_xy,
                radial_pitch_deg=move.pitch_deg,
                from_home=True,
                actual_opening=opening,
                auto_radial_compensation=False,
                place_on_tray=False,
                preview_pour=False,
            )
        except Exception:
            if require_home_start or np.max(np.abs(start - HOME)) <= HOME_POSITION_TOLERANCE:
                raise
            self._home_sim((move.from_xy, other_xy))
            cur = self.node.sim
            start = self.planner.bounded_start(sim, cur.data.qpos[cur.arm_qpos].copy())
            opening = float(np.clip(cur.data.qpos[cur.finger_qpos[0]], 0.0, 0.05))
            steps = self.planner.plan_from_pregrasp(
                sim, start, None,
                grasp_z_offset_m=self.grasp_z_offset_m,
                place_z_offset_m=self.place_z_offset_m,
                grasp_radial_offset_m=self.grasp_radial_offset_m,
                place_center_xy=move.to_xy,
                radial_pitch_deg=move.pitch_deg,
                from_home=True,
                actual_opening=opening,
                auto_radial_compensation=False,
                place_on_tray=False,
                preview_pour=False,
            )
        if home_after:
            home_step = self.planner.plan_home(
                sim, steps[-1].phase.path[-1], OPEN, cup_on_tray=False, cup_xy=move.to_xy,
            )
            steps = [*steps, home_step]
        sim.phases = tuple(step.phase for step in steps)
        sim.reset()
        self.stage = f"{stage_prefix}自动调整杯子 {cup_label}：MuJoCo 碰撞预检"
        max_ticks = math.ceil(sum(step.phase.seconds for step in steps) / DT) + 2 * len(steps)
        for tick in range(max_ticks):
            if tick % 25 == 0:
                self._check_stop()
            sim.step()
            if sim.result:
                break
        if not sim.result or not sim.result.startswith("Success:"):
            raise RuntimeError(sim.result or f"自动调整杯子 {cup_label} 仿真碰撞预检未完成")
        sim.reset()
        with self.lock:
            self._check_stop()
            self.node.sim = sim
            self.node.geometry = self.node._scene_geometries()
            self.stage = f"{stage_prefix}调整杯子 {cup_label}：{PHASE_LABELS.get(sim.phase, sim.phase)}"
            self.node.active = True
        while not sim.result:
            self._check_stop()
            self.stage = f"{stage_prefix}调整杯子 {cup_label}：{PHASE_LABELS.get(sim.phase, sim.phase)}"
            time.sleep(0.02)
        if not sim.result.startswith("Success:"):
            raise RuntimeError(sim.result)

    def _relocate_cup_for_pour_hardware(self, move, other_xy, cup_label, *,
                                        start, opening, actual_start=None,
                                        check_home_pair=None, stage_prefix=""):
        """Relocate one cup on real hardware into the pouring zone, then home to clear overhead view."""
        pitch = float(move.pitch_deg)
        use_steep = pitch > SIDE_PUSH_MAX_PITCH_DEG
        cal = self.wrist_ibvs_steep if (use_steep and pitch <= 48.0) else (None if use_steep else self.wrist_ibvs)
        self.locked_objects = {"cup": move.from_xy}
        refined_pick = move.from_xy
        orientation = None
        world_view_offset = (0.0, 0.0)
        obs_height = 0.175
        from_home = True
        steep_aligned = False

        if cal is not None:
            obs_height = float(cal.obs_height_m)
            try:
                refined_pick, orientation, world_view_offset = self._align_cup_with_wrist_ibvs(
                    move.from_xy, other_xy, cup_label,
                    start=start, opening=opening, actual_start=actual_start,
                    include_open=True, check_home_pair=check_home_pair,
                    cal=cal, allow_neighbor_fallback=True,
                    stage_prefix=f"{stage_prefix}调整杯子 {cup_label}（{move.reason}）：",
                )
                from_home = False
                steep_aligned = bool(use_steep and abs(pitch - float(cal.obs_pitch_deg)) <= 5.0)
            except (ValueError, RuntimeError) as exc:
                if not use_steep:
                    # During relocation of two very close/collinear cups, wrist view can be
                    # contaminated by the neighboring cup; fall back to 4-tag overhead pick.
                    self.node.get_logger().warning(
                        f"[Pour Relocate/{cup_label}] 25-deg wrist IBVS failed ({exc}); "
                        f"falling back to {pitch:.0f} deg 4-tag overhead relocation"
                    )
                else:
                    # For steep (>35 deg) relocation where 45 deg obs pose is out of reach, fall back to overhead pick.
                    self.node.get_logger().warning(
                        f"[Pour Relocate/{cup_label}] Steep wrist IBVS unavailable ({exc}); "
                        f"falling back to {pitch:.0f} deg overhead relocation"
                    )
                actual_now, _ = self._live_joints()
                if np.max(np.abs(actual_now - HOME)) > HOME_POSITION_TOLERANCE:
                    sim_h = CupTransfer(
                        self.urdf, move.from_xy, other_xy, target=move.from_xy,
                        local_plan=False, moveit_home=True, place_on_tray=False, receiver_xy=other_xy,
                    )
                    self._home(sim_h, check_objects=False)
                refined_pick = move.from_xy
                orientation = None
                world_view_offset = (0.0, 0.0)
                from_home = True
                steep_aligned = False

        sim_reloc = CupTransfer(
            self.urdf, refined_pick, other_xy, target=move.to_xy,
            local_plan=False, moveit_home=True, place_on_tray=False, receiver_xy=other_xy,
        )
        actual_q, actual_open = self._live_joints()
        bounded_q = self.planner.bounded_start(sim_reloc, actual_q)
        self.stage = (
            f"{stage_prefix}规划杯子 {cup_label} 自动移位路径 "
            f"({pitch:.0f}° -> X={move.to_xy[0]*100:.0f}, Y={move.to_xy[1]*100:+.0f} cm)"
        )
        steps = self.planner.plan_from_pregrasp(
            sim_reloc, bounded_q, orientation,
            view_offset_xy=world_view_offset,
            obs_height_m=obs_height,
            grasp_z_offset_m=self.grasp_z_offset_m,
            place_z_offset_m=self.place_z_offset_m,
            grasp_radial_offset_m=self.grasp_radial_offset_m,
            place_center_xy=move.to_xy,
            radial_pitch_deg=pitch,
            from_home=from_home,
            actual_opening=float(np.clip(actual_open, 0.0, 0.05)),
            actual_start=actual_q if from_home else None,
            auto_radial_compensation=True,
            auto_radial_offset=not steep_aligned,
            place_on_tray=False,
            preview_pour=False,
        )
        self._sweep_table_check(refined_pick, move.to_xy, steps, receiver_xy=other_xy)
        for step in steps:
            self._check_stop()
            self._hardware_ready()
            self.stage = f"{stage_prefix}调整杯子 {cup_label}：{PHASE_LABELS.get(step.phase.name, step.phase.name)}"
            if step.trajectory is None:
                self._gripper(step.phase.name)
            else:
                self._arm_step(None, step)
        self.stage = f"{stage_prefix}杯子 {cup_label} 移位完成，正在回正复核双杯位置"
        sim_home = CupTransfer(
            self.urdf, move.to_xy, other_xy, target=move.to_xy,
            local_plan=False, moveit_home=True, place_on_tray=False, receiver_xy=other_xy,
        )
        self._home(sim_home, cup_on_tray=False, cup_xy=move.to_xy, check_objects=False)

    def _pour(self, positions, direction, *, task_label=""):
        label = task_label or f"倒水 {direction[0]} → {direction[1]}"
        prefix = f"{label} · "
        src_label, dst_label = direction[0], direction[1]
        if self.execute:
            self._check_gripper_opening()
            pair0 = self._wait_fresh_pair(require_four_tags=True, timeout=2.5)
            t0 = pair0.resolve(direction)
            sim0 = CupTransfer(
                self.urdf, t0.source, t0.receiver, target=t0.source,
                local_plan=False, moveit_home=True, place_on_tray=False, receiver_xy=t0.receiver,
            )
            self._home(sim0, check_objects=False)
            self.stage = f"{prefix}正在读取回正后的双杯观测和关节反馈"
            pair = self._pair_after_home(require_four_tags=True)
            t_init = pair.resolve(direction)
            cur_src = (float(t_init.source[0]), float(t_init.source[1]))
            cur_dst = (float(t_init.receiver[0]), float(t_init.receiver[1]))
            eff_direction = direction
            reloc_count = 0

            self.stage = f"{prefix}正在检查双杯位置与倒水可行性"
            layout = plan_pour_layout(
                self.urdf, cur_src, cur_dst,
                grasp_z_offset_m=self.grasp_z_offset_m,
                place_z_offset_m=self.place_z_offset_m,
                grasp_radial_offset_m=self.grasp_radial_offset_m,
                pour_tilt_deg=self.pour_tilt_deg,
                pour_radial_offset_m=self.pour_radial_offset_m,
                auto_radial_compensation=True,
                check_wrist_obs=True,
                wrist_view_offset_xy=self.wrist_ibvs.view_offset_xy_m,
                wrist_obs_height_m=self.wrist_ibvs.obs_height_m,
                source_label=src_label,
                receiver_label=dst_label,
            )
            for reloc_idx in range(2):
                if layout.ready:
                    break
                move = layout.moves[0]
                move_label = src_label if move.role == "source" else dst_label
                other_xy = cur_dst if move.role == "source" else cur_src
                self.node.get_logger().info(
                    f"[Pour Layout/{direction}] step {reloc_idx + 1}: relocating {move.role} ({move_label}) "
                    f"({move.from_xy[0]*100:.1f}, {move.from_xy[1]*100:+.1f}) -> "
                    f"({move.to_xy[0]*100:.1f}, {move.to_xy[1]*100:+.1f}) cm at {move.pitch_deg:.0f} deg ({move.reason})"
                )
                actual, opening = self._live_joints()
                if np.max(np.abs(actual - HOME)) > HOME_POSITION_TOLERANCE:
                    raise RuntimeError("真机六轴未保持在初始零位")
                sim_start = CupTransfer(
                    self.urdf, move.from_xy, other_xy, target=move.to_xy,
                    local_plan=False, moveit_home=True, place_on_tray=False, receiver_xy=other_xy,
                )
                start_q = self.planner.bounded_start(sim_start, actual)
                self._relocate_cup_for_pour_hardware(
                    move, other_xy, move_label,
                    start=start_q, opening=float(np.clip(opening, 0.0, 0.05)),
                    actual_start=actual,
                    check_home_pair=(cur_src, cur_dst, eff_direction),
                    stage_prefix=prefix,
                )
                reloc_count += 1
                exp_src = move.to_xy if move.role == "source" else cur_src
                exp_dst = move.to_xy if move.role == "receiver" else cur_dst
                pair = self._pair_after_home(require_four_tags=True)
                cur_src, cur_dst, eff_direction = match_relocated_pair(
                    pair, exp_src, exp_dst, moved_role=move.role,
                )
                self.node.get_logger().info(
                    f"[Pour Layout/{direction}] post-relocate verified: src=({cur_src[0]*100:.1f}, {cur_src[1]*100:+.1f}) cm, "
                    f"dst=({cur_dst[0]*100:.1f}, {cur_dst[1]*100:+.1f}) cm, eff_direction={eff_direction}"
                )
                layout = plan_pour_layout(
                    self.urdf, cur_src, cur_dst,
                    grasp_z_offset_m=self.grasp_z_offset_m,
                    place_z_offset_m=self.place_z_offset_m,
                    grasp_radial_offset_m=self.grasp_radial_offset_m,
                    pour_tilt_deg=self.pour_tilt_deg,
                    pour_radial_offset_m=self.pour_radial_offset_m,
                    auto_radial_compensation=True,
                    check_wrist_obs=True,
                    wrist_view_offset_xy=self.wrist_ibvs.view_offset_xy_m,
                    wrist_obs_height_m=self.wrist_ibvs.obs_height_m,
                    source_label=src_label,
                    receiver_label=dst_label,
                )
            if not layout.ready:
                raise RuntimeError("自动调整杯位后仍未达到可倒水布局，请手动微调杯子位置")

            actual, opening = self._live_joints()
            if np.max(np.abs(actual - HOME)) > HOME_POSITION_TOLERANCE:
                raise RuntimeError("真机六轴未保持在初始零位")
            sim = CupTransfer(
                self.urdf, cur_src, cur_dst, target=cur_src,
                local_plan=False, moveit_home=True, place_on_tray=False, receiver_xy=cur_dst,
            )
            start = self.planner.bounded_start(sim, actual)
            self._pour_with_wrist_ibvs(
                sim, start, float(np.clip(opening, 0.0, 0.05)), pair, eff_direction,
                task_label=label, actual_start=actual,
                display_labels=(src_label, dst_label), relocated_count=reloc_count,
            )
            return

        if self.cup_pair_topic:
            pair = self._fresh_pair(require_four_tags=False)
            t_sim = pair.resolve(direction)
            src = (float(t_sim.source[0]), float(t_sim.source[1]))
            dst = (float(t_sim.receiver[0]), float(t_sim.receiver[1]))
        else:
            src, dst = positions if direction == "AB" else (positions[1], positions[0])
        self.stage = f"{prefix}正在检查双杯位置与倒水可行性"
        layout = plan_pour_layout(
            self.urdf, src, dst,
            grasp_z_offset_m=self.grasp_z_offset_m,
            place_z_offset_m=self.place_z_offset_m,
            grasp_radial_offset_m=self.grasp_radial_offset_m,
            pour_tilt_deg=self.pour_tilt_deg,
            pour_radial_offset_m=self.pour_radial_offset_m,
            auto_radial_compensation=False,
            check_wrist_obs=False,
            source_label=src_label,
            receiver_label=dst_label,
        )
        reloc_count = 0
        for move in layout.moves:
            move_label = src_label if move.role == "source" else dst_label
            other_xy = dst if move.role == "source" else src
            self._relocate_cup_for_pour_sim(move, other_xy, move_label, stage_prefix=prefix)
            if move.role == "source":
                src = move.to_xy
            else:
                dst = move.to_xy
            reloc_count += 1
        sim = CupTransfer(
            self.urdf, src, dst, target=src, local_plan=False, moveit_home=True,
            place_on_tray=False, receiver_xy=dst,
        )
        if self.use_feedback:
            start, opening = self._live_joints()
        else:
            cur = self.node.sim
            raw_start = cur.data.qpos[cur.arm_qpos].copy()
            if np.max(np.abs(raw_start - HOME)) > HOME_POSITION_TOLERANCE:
                self._home_sim(positions)
                cur = self.node.sim
                raw_start = cur.data.qpos[cur.arm_qpos].copy()
            start = self.planner.bounded_start(sim, raw_start)
            opening = float(np.clip(cur.data.qpos[cur.finger_qpos[0]], 0.0, 0.05))
        self.stage = f"{prefix}规划仿真倒水路径 (25° 水平侧推)"
        steps = self.planner.plan_from_pregrasp(
            sim, start, None,
            grasp_z_offset_m=self.grasp_z_offset_m,
            place_z_offset_m=self.place_z_offset_m,
            grasp_radial_offset_m=self.grasp_radial_offset_m,
            place_center_xy=src,
            radial_pitch_deg=25.0,
            from_home=True,
            actual_opening=float(np.clip(opening, 0.0, 0.05)),
            auto_radial_compensation=False,
            place_on_tray=False,
            preview_pour=True,
            pour_tilt_deg=self.pour_tilt_deg,
        )
        if self.auto_home_after_transfer:
            home_step = self.planner.plan_home(
                sim, steps[-1].phase.path[-1], OPEN, cup_on_tray=False, cup_xy=src,
            )
            steps = [*steps, home_step]
        sim.phases = tuple(step.phase for step in steps)
        sim.reset()
        self.stage = f"{prefix}正在进行 MuJoCo 物理碰撞预检"
        max_ticks = math.ceil(sum(step.phase.seconds for step in steps) / DT) + 2 * len(steps)
        for tick in range(max_ticks):
            if tick % 25 == 0:
                self._check_stop()
            sim.step()
            if sim.result:
                break
        if not sim.result or not sim.result.startswith("Success:"):
            raise RuntimeError(sim.result or "MuJoCo 倒水轨迹预检未完成")
        sim.reset()
        with self.lock:
            self._check_stop()
            self.node.sim = sim
            self.node.geometry = self.node._scene_geometries()
            self.stage = f"{prefix}仿真执行中：{PHASE_LABELS.get(sim.phase, sim.phase)}"
            self.node.active = True
        while not sim.result:
            self._check_stop()
            self.stage = f"{prefix}仿真执行中：{PHASE_LABELS.get(sim.phase, sim.phase)}"
            time.sleep(0.02)
        if not sim.result.startswith("Success:"):
            raise RuntimeError(sim.result)
        adj_note = f"（已自动调整 {reloc_count} 次杯位）" if reloc_count else ""
        self.message = f"{label} 仿真倒水执行完毕{adj_note}"

    def _align_cup_with_wrist_ibvs(self, target_xy, other_xy, cup_label, *,
                                   start, opening, actual_start=None,
                                   include_open=True, check_home_pair=None, cal=None,
                                   allow_neighbor_fallback=False, stage_prefix=""):
        """Move to 25-deg or 45-deg observation pose behind target_xy and converge with verified Wrist IBVS."""
        cal = self.wrist_ibvs if cal is None else cal
        if cal is None:
            raise RuntimeError("真机倒水需要 25° 腕部相机 IBVS 标定文件")
        obs_pitch = float(cal.obs_pitch_deg)
        obs_height = float(cal.obs_height_m)
        use_steep_ibvs = obs_pitch > SIDE_PUSH_MAX_PITCH_DEG
        sim_obs = CupTransfer(
            self.urdf, target_xy, other_xy, target=target_xy,
            local_plan=False, moveit_home=True, place_on_tray=False, receiver_xy=other_xy,
        )
        self.stage = f"{stage_prefix}规划 {obs_pitch:.0f}° 腕部观测路径"
        pregrasp_steps, orientation, yaw_rad, world_view_offset = self.planner.plan_pregrasp(
            sim_obs, start, opening, actual_start=actual_start,
            view_offset_xy=cal.view_offset_xy_m, obs_height_m=obs_height,
            radial_pitch_deg=obs_pitch, include_open=include_open,
        )
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)
        rot2d = np.array([[c, -s], [s, c]], dtype=np.float64)
        if check_home_pair is not None:
            self._check_pair_unchanged(*check_home_pair)
            self._hardware_ready(idle=True)
            actual, _ = self._live_joints()
            if (np.max(np.abs(actual - start)) > HOME_POSITION_TOLERANCE
                    or np.max(np.abs(actual - HOME)) > HOME_POSITION_TOLERANCE):
                raise RuntimeError("真机在预抓取规划期间离开了初始零位")
        else:
            self._hardware_ready(idle=True)

        self.stage = f"{stage_prefix}移动至杯子 {cup_label} 侧后方观测位"
        for step in pregrasp_steps:
            self._check_stop()
            self._hardware_ready()
            if step.trajectory is None:
                self._gripper(step.phase.name)
            else:
                self._arm_step(None, step)

        current_pick = np.asarray(target_xy, dtype=np.float64)
        overhead_arr = np.asarray(target_xy, dtype=np.float64)
        other_arr = np.asarray(other_xy, dtype=np.float64)
        best_pick = current_pick.copy()
        best_err_px = None
        prev_err_px = None
        prev_step_m = 0.0
        ibvs_valid = False
        max_initial_raw_m = max(cal.max_total_correction_m * 1.4, 0.075)
        max_iters = max(int(cal.max_iterations), 7)
        stop_tol_px = max(float(cal.stop_tolerance_px), 6.5)
        for iteration in range(1, max_iters + 1):
            self.stage = f"{stage_prefix}杯子 {cup_label} 腕部视觉伺服对中 ({iteration}/{max_iters})"
            time.sleep(0.15)
            after_ns = self.node.get_clock().now().nanoseconds
            observed_px = self._fresh_wrist_cup(after_ns=after_ns, cal=cal)
            if observed_px is None:
                if best_err_px is not None and best_err_px <= 20.0:
                    current_pick = best_pick.copy()
                    break
                raise RuntimeError(f"腕部相机未检测到杯子 {cup_label}，已中止倒水")
            raw_delta_xy, err_px = cal.compute_correction(observed_px, gain=1.0, max_step_m=10.0)
            raw_dist_m = float(np.linalg.norm(raw_delta_xy))
            if best_err_px is not None and err_px > max(28.0, best_err_px * 2.5):
                # Sudden large jump after converging (e.g. close collinear orange cups merging in wrist view).
                self.node.get_logger().warning(
                    f"[Pour IBVS/{cup_label}] iter {iteration}: sudden jump {best_err_px:.1f} -> {err_px:.1f} px "
                    f"(likely neighboring cup distraction); keeping best aligned center"
                )
                current_pick = best_pick.copy()
                break
            if iteration == 1 and raw_dist_m > max_initial_raw_m:
                raise RuntimeError(
                    f"杯子 {cup_label} 腕部首次偏差过大 ({raw_dist_m * 1000:.1f} mm > "
                    f"{max_initial_raw_m * 1000:.1f} mm)，已中止倒水"
                )
            if prev_err_px is not None and prev_step_m >= 0.012:
                expected_drop_px = prev_step_m * 2200.0
                actual_drop_px = prev_err_px - err_px
                if actual_drop_px < 0.25 * expected_drop_px and err_px > stop_tol_px * 2.5:
                    if best_err_px is not None and best_err_px <= 18.0:
                        current_pick = best_pick.copy()
                        break
                    raise RuntimeError(
                        f"杯子 {cup_label} 腕部伺服未收敛（误差 {prev_err_px:.1f} -> {err_px:.1f} px），已中止倒水"
                    )
            local_delta_xy, err_px = cal.compute_correction(observed_px)
            delta_xy = rot2d @ local_delta_xy
            self.node.get_logger().info(
                f"[Pour IBVS/{cup_label}] iter {iteration}: err={err_px:.1f} px, "
                f"dXY=({delta_xy[0]*1000:+.1f}, {delta_xy[1]*1000:+.1f}) mm"
            )
            ibvs_valid = True
            if best_err_px is None or err_px < best_err_px:
                best_err_px = err_px
                best_pick = current_pick.copy()
            if err_px <= stop_tol_px:
                # Apply the tiny residual (<~1.6 mm) open-loop so we save 2-3 slow mechanical nudges.
                residual_world = rot2d @ raw_delta_xy
                if float(np.linalg.norm(residual_world)) <= 0.003:
                    cand_final = current_pick + residual_world
                    if (
                        float(np.linalg.norm(cand_final - overhead_arr)) <= cal.max_total_correction_m
                        and float(np.linalg.norm(cand_final - other_arr)) >= CUP_RIM_RADIUS * 2 + 0.004
                    ):
                        current_pick = cand_final
                self.node.get_logger().info(f"[Pour IBVS/{cup_label}] converged at {err_px:.1f} px")
                break
            candidate_pick = current_pick + delta_xy
            dist_other = float(np.linalg.norm(candidate_pick - other_arr))
            if dist_other < CUP_RIM_RADIUS * 2 + 0.004:
                self.node.get_logger().warning(
                    f"[Pour IBVS/{cup_label}] iter {iteration}: candidate shift moves within "
                    f"{dist_other * 1000:.1f} mm of neighboring cup; keeping best center"
                )
                current_pick = best_pick.copy()
                if allow_neighbor_fallback and best_err_px > 24.0:
                    current_pick = overhead_arr.copy()
                break
            total_shift = float(np.linalg.norm(candidate_pick - overhead_arr))
            if total_shift > cal.max_total_correction_m:
                if best_err_px is not None and best_err_px <= 20.0:
                    current_pick = best_pick.copy()
                    break
                raise RuntimeError(
                    f"杯子 {cup_label} 腕部伺服累计修正 {total_shift * 1000:.1f} mm "
                    f"超出安全上限 {cal.max_total_correction_m * 1000:.1f} mm"
                )
            try:
                sim_shift = CupTransfer(
                    self.urdf, candidate_pick, other_xy, target=candidate_pick,
                    local_plan=False, moveit_home=True, table_only=True,
                    place_on_tray=False, receiver_xy=other_xy,
                )
            except ValueError as exc:
                self.node.get_logger().warning(
                    f"[Pour IBVS/{cup_label}] iter {iteration}: candidate shift outside safe layout ({exc}); "
                    f"keeping best center"
                )
                current_pick = best_pick.copy()
                break
            actual_q, _ = self._live_joints()
            try:
                shift_step = self.planner.plan_ibvs_shift(
                    sim_shift, actual_q, candidate_pick, orientation, jaw=OPEN,
                    view_offset_xy=world_view_offset, obs_height_m=obs_height,
                )
            except (ValueError, RuntimeError) as exc:
                rem_local, _ = cal.compute_correction(observed_px, gain=1.0, max_step_m=cal.max_step_m)
                rem_world = rot2d @ rem_local
                rem_cand = current_pick + rem_world
                if float(np.linalg.norm(rem_cand - overhead_arr)) <= cal.max_total_correction_m:
                    current_pick = rem_cand
                else:
                    current_pick = candidate_pick
                self.node.get_logger().warning(
                    f"[Pour IBVS/{cup_label}] iter {iteration} hit observation reach limit ({exc}); "
                    f"applying residual camera offset open-loop"
                )
                break
            self._arm_step(None, shift_step, measured_start=actual_q)
            prev_err_px = err_px
            prev_step_m = float(np.linalg.norm(delta_xy))
            current_pick = candidate_pick

        if not ibvs_valid:
            raise RuntimeError(f"腕部相机未完成杯子 {cup_label} 对中，已中止倒水")

        diff_vec = current_pick - overhead_arr
        diff_m = float(np.linalg.norm(diff_vec))
        local_raw = rot2d.T @ diff_vec
        self.node.get_logger().info(
            f"[Pour Cross-Check/{cup_label}] Overhead=({target_xy[0]:.3f}, {target_xy[1]:.3f}), "
            f"Wrist=({current_pick[0]:.3f}, {current_pick[1]:.3f}), diff={diff_m * 1000:.1f} mm "
            f"(local r={local_raw[0] * 1000:+.1f} mm, t={local_raw[1] * 1000:+.1f} mm)"
        )
        max_diff_m = max(0.065, cal.max_total_correction_m + 0.005) if use_steep_ibvs else 0.055
        if diff_m > max_diff_m:
            raise RuntimeError(
                f"杯子 {cup_label} 顶视与腕部交叉校验偏差过大 ({diff_m * 1000:.1f} mm > {max_diff_m * 1000:.0f} mm)，已中止倒水"
            )
        r_overhead = math.hypot(float(target_xy[0]), float(target_xy[1]))
        if use_steep_ibvs:
            clamped_r = float(np.clip(local_raw[0], -0.030, 0.035))
        else:
            min_r_clamp = -0.002 if r_overhead < 0.28 else -0.010
            max_r_clamp = 0.004 if r_overhead > 0.42 else 0.010
            clamped_r = float(np.clip(local_raw[0], min_r_clamp, max_r_clamp))
        clamped_t = float(np.clip(local_raw[1], -0.028, 0.028))
        self._last_ibvs_tangential_m = clamped_t
        if abs(clamped_r - local_raw[0]) > 1e-4 or abs(clamped_t - local_raw[1]) > 1e-4:
            self.node.get_logger().warning(
                f"[Pour Cross-Check/{cup_label}] Clamped local wrist offset from "
                f"(r={local_raw[0] * 1000:+.1f}, t={local_raw[1] * 1000:+.1f}) mm to "
                f"(r={clamped_r * 1000:+.1f}, t={clamped_t * 1000:+.1f}) mm"
            )
            current_pick = overhead_arr + rot2d @ np.array([clamped_r, clamped_t], dtype=np.float64)
        return (float(current_pick[0]), float(current_pick[1])), orientation, world_view_offset

    def _pour_with_wrist_ibvs(self, sim, start, opening, pair, direction, *, task_label="", actual_start=None,
                              display_labels=None, relocated_count=0):
        """Hardware dry-pour using dual-cup 25-deg wrist IBVS (receiver first, then source)."""
        prefix = f"{task_label} · " if task_label else ""
        src_disp, dst_disp = display_labels if display_labels is not None else (direction[0], direction[1])
        cal = self.wrist_ibvs
        if cal is None:
            raise RuntimeError("真机倒水需要 25° 腕部相机 IBVS 标定文件")
        obs_pitch = float(cal.obs_pitch_deg)
        obs_height = float(cal.obs_height_m)
        effective_pitch = obs_pitch if self.grasp_pitch_deg == 0.0 else float(self.grasp_pitch_deg)
        if effective_pitch > SIDE_PUSH_MAX_PITCH_DEG:
            raise RuntimeError(
                f"倒水动作需要 <= {SIDE_PUSH_MAX_PITCH_DEG:.0f}° 侧向抓取姿态（当前设定 {effective_pitch:.0f}°）"
            )
        t_init = pair.resolve(direction)
        initial_source = (float(t_init.source[0]), float(t_init.source[1]))
        initial_receiver = (float(t_init.receiver[0]), float(t_init.receiver[1]))
        self.locked_objects = {"cup": initial_source}
        self.locked_pair = {
            "A": (float(pair.centers[0][0]), float(pair.centers[0][1])),
            "B": (float(pair.centers[1][0]), float(pair.centers[1][1])),
            "direction": direction,
        }

        # Stage 1: Wrist IBVS on receiver cup first (arm is empty and camera view is clear).
        verified_receiver, _, _ = self._align_cup_with_wrist_ibvs(
            initial_receiver, initial_source, dst_disp,
            start=start, opening=opening, actual_start=actual_start,
            include_open=True,
            check_home_pair=(initial_source, initial_receiver, direction),
            stage_prefix=f"{prefix}阶段一（定位目标杯 {dst_disp}）：",
        )

        # Stage 2: Transit directly to source cup and run Wrist IBVS so arm finishes at source pregrasp pose.
        actual_q, _ = self._live_joints()
        sim_to_src = CupTransfer(
            self.urdf, initial_source, verified_receiver, target=initial_source,
            local_plan=False, moveit_home=True, place_on_tray=False, receiver_xy=verified_receiver,
        )
        bounded_to_src = self.planner.bounded_start(sim_to_src, actual_q)
        refined_source, orientation, world_view_offset = self._align_cup_with_wrist_ibvs(
            initial_source, verified_receiver, src_disp,
            start=bounded_to_src, opening=OPEN,
            include_open=False,
            stage_prefix=f"{prefix}阶段二（定位源杯 {src_disp}）：",
        )

        wrist_vec = np.asarray(verified_receiver) - np.asarray(refined_source)
        ov_vec = np.asarray(initial_receiver) - np.asarray(initial_source)
        self.node.get_logger().info(
            f"[Pour Target/{direction}] dual-wrist source=({refined_source[0]*1000:.1f}, {refined_source[1]*1000:.1f}) mm, "
            f"receiver=({verified_receiver[0]*1000:.1f}, {verified_receiver[1]*1000:.1f}) mm | "
            f"wrist dst-src=({wrist_vec[0]*1000:+.1f}, {wrist_vec[1]*1000:+.1f}) mm vs "
            f"overhead=({ov_vec[0]*1000:+.1f}, {ov_vec[1]*1000:+.1f}) mm | "
            f"pour_radial_offset={self.pour_radial_offset_m*1000:+.1f} mm, tilt={self.pour_tilt_deg:.0f}°"
        )
        self.stage = f"{prefix}阶段三：规划 {effective_pitch:.0f}° 抓取、倾倒 ({self.pour_tilt_deg:.0f}°) 与放回路径"
        self.locked_objects = {"cup": refined_source}
        self.locked_pair = {
            "A": refined_source if direction == "AB" else verified_receiver,
            "B": verified_receiver if direction == "AB" else refined_source,
            "direction": direction,
        }
        sim_fine = CupTransfer(
            self.urdf, refined_source, verified_receiver, target=refined_source,
            local_plan=False, moveit_home=True, place_on_tray=False, receiver_xy=verified_receiver,
        )
        actual_q, _ = self._live_joints()
        bounded_q = self.planner.bounded_start(sim_fine, actual_q)
        fine_steps = plan_relative_pour(
            self.planner, self.urdf, pair, direction, bounded_q, orientation,
            refined_source_xy=refined_source,
            verified_receiver_xy=verified_receiver,
            require_receiver_check=True,
            view_offset_xy=world_view_offset,
            obs_height_m=obs_height,
            grasp_z_offset_m=self.grasp_z_offset_m,
            place_z_offset_m=self.place_z_offset_m,
            grasp_radial_offset_m=self.grasp_radial_offset_m,
            radial_pitch_deg=effective_pitch,
            auto_radial_offset=True,
            pour_tilt_deg=self.pour_tilt_deg,
            pour_radial_offset_m=self.pour_radial_offset_m,
        )
        self._sweep_table_check(refined_source, verified_receiver, fine_steps, receiver_xy=verified_receiver)

        for step in fine_steps:
            self._check_stop()
            self._hardware_ready()
            self.stage = f"{prefix}阶段三：{PHASE_LABELS.get(step.phase.name, step.phase.name)}"
            if step.trajectory is None:
                self._gripper(step.phase.name)
            else:
                self._arm_step(None, step)
        if self.auto_home_after_transfer:
            self.stage = f"{prefix}倒水完成，正在自动回正"
            sim_home = CupTransfer(
                self.urdf, refined_source, verified_receiver, target=refined_source,
                local_plan=False, moveit_home=True, place_on_tray=False, receiver_xy=verified_receiver,
            )
            self._home(sim_home, cup_on_tray=False, cup_xy=refined_source, check_objects=False)
        self.stage = f"{prefix}正在通过顶视相机确认双杯回位结果"
        self._verify_pour_return(initial_source, initial_receiver, direction)
        suffix = "并已自动回正，顶视相机确认双杯稳妥停放" if self.auto_home_after_transfer else "，顶视相机确认双杯稳妥停放"
        adj_note = f"（已先自动调整 {relocated_count} 次杯位）" if relocated_count else ""
        self.message = f"{prefix}双杯腕部精对中 + {self.pour_tilt_deg:.0f}° 倒水执行完毕{adj_note}{suffix}"

    def _check_gripper_opening(self):
        if not self.driver_parameters.service_is_ready():
            raise RuntimeError("无法读取真机夹爪最大开口限位")
        request = GetParameters.Request(names=["gripper_max_open_position"])
        result = self._wait(self.driver_parameters.call_async(request), 2.0, "真机夹爪最大开口限位")
        if len(result.values) != 1 or result.values[0].type != ParameterType.PARAMETER_DOUBLE:
            raise RuntimeError("真机驱动未公布夹爪最大开口限位")
        max_open = result.values[0].double_value
        if not math.isfinite(max_open) or not -5.05 <= max_open <= 0.0:
            raise RuntimeError("真机夹爪最大开口限位无效")
        required = self._jaw_motor_position(OPEN)
        if max_open > required:
            available_mm = max(0.0, self.gripper_zero_m - METRES_PER_MOTOR_RAD * max_open) * 1000
            raise RuntimeError(f"夹指单边可张开 {available_mm:.1f} mm，夹杯路径需要 {OPEN * 1000:.1f} mm")
        if self._jaw_motor_position(GRASP_RADIUS - self.grasp_close_margin_m) > 0.0:
            raise RuntimeError("当前夹爪标定的闭合行程不足，无法安全夹取该杯子")

    def _verify_placement(self, planned_target, *, tray=None, place_on_tray=True):
        finished = last_cup = self.node.get_clock().now().nanoseconds
        deadline = time.monotonic() + 3.0
        hits = 0
        last_seen_cup = None
        last_seen_tray = None
        planned_tray = planned_target if tray is None else tray
        limit = np.array(TRAY_HALF) - CUP_BOTTOM_RADIUS + 0.010
        while time.monotonic() < deadline:
            self._check_stop()
            self._hardware_ready()
            with self.vision_lock:
                visible = self.visible_objects(after=finished)
                stamp = self.objects.get("cup", (0, None))[0]
            if "cup" in visible and stamp > last_cup:
                last_cup = stamp
                cup = visible["cup"]
                last_seen_cup = cup
                live_tray = visible.get("tray")
                last_seen_tray = live_tray
                if place_on_tray:
                    # When the orange cup sits inside the metal tray it can occlude tray edges;
                    # use the live tray when visible and consistent, otherwise fall back to planned_tray.
                    ref_tray = planned_tray
                    tray_ok = True
                    if live_tray is not None:
                        tray_ok = np.linalg.norm(np.subtract(live_tray, planned_tray)) < 0.025
                        if tray_ok:
                            ref_tray = live_tray
                    centered = np.all(np.abs(np.subtract(cup, ref_tray)) < limit)
                    hits = hits + 1 if centered and tray_ok else 0
                else:
                    on_target = float(np.linalg.norm(np.subtract(cup, planned_target))) < 0.038
                    hits = hits + 1 if on_target else 0
                if hits == 3:
                    return
            time.sleep(0.02)
        if last_seen_cup is None:
            raise RuntimeError("俯视相机未确认杯子已放稳（放杯后未检测到杯子）")
        ref = (last_seen_tray if (place_on_tray and last_seen_tray is not None) else planned_target)
        dx, dy = (np.subtract(last_seen_cup, ref) * 1000.0).tolist()
        label = "托盘中心" if place_on_tray else "目标点"
        raise RuntimeError(
            f"俯视相机未确认杯子已放至{label}（杯心距{label} dx={dx:+.1f} mm, dy={dy:+.1f} mm）"
        )

    def _send(self, client, goal, label, *, feedback=None, tracking_check=None, timeout=7.0):
        with self.lock:
            self._check_stop()
            self.sent_motion = True
            self.in_motion = True
            future = client.send_goal_async(goal, feedback_callback=feedback)
        handle = self._wait(future, 2.0, label, monitor=True)
        if not handle.accepted:
            raise RuntimeError(f"真机控制器拒绝执行 {label}")
        try:
            result = self._wait(handle.get_result_async(), timeout, label, monitor=True,
                                tracking_check=tracking_check)
        except Exception:
            handle.cancel_goal_async()
            raise
        if result.status != GoalStatus.STATUS_SUCCEEDED:
            raise RuntimeError(f"真机执行 {label} 失败 (action status {result.status})")
        self.in_motion = False
        return result.result

    def _arm_step(self, index, step, *, measured_start=None, homing=False):
        tolerance = HOME_POSITION_TOLERANCE if homing else HARDWARE_POSITION_TOLERANCE
        # Allow generous dynamic tracking lag for the wrist-mounted RealSense D435i payload.
        tracking_tolerance = 0.18 if homing else 0.25
        actual, _ = self._live_joints()
        expected = step.phase.path[0] if measured_start is None else measured_start
        if np.max(np.abs(actual - expected)) > (0.050 if homing else tolerance):
            raise RuntimeError(f"Physical start mismatch at {step.phase.name}")
        feedback = None
        first_error = None
        last_feedback = time.monotonic()

        def arrived(msg):
            nonlocal feedback, first_error, last_feedback
            feedback = msg.feedback
            last_feedback = time.monotonic()
            errors = feedback.error.positions
            if len(errors) != len(ARM_JOINTS) or not all(math.isfinite(err) for err in errors):
                first_error = 0.0
            elif max(map(abs, errors)) > tracking_tolerance:
                first_error = last_feedback if first_error is None else first_error
            else:
                first_error = None
            if index is not None and not self.stop.is_set() and self.node.sim.phase_index == index:
                self.segment = index

        def verify_tracking():
            now = time.monotonic()
            if now - last_feedback > 1.20:
                raise RuntimeError(
                    f"Physical trajectory tracking error at {step.phase.name} (feedback timeout {now - last_feedback:.2f}s)"
                )
            if first_error is not None and now - first_error > 0.60:
                detail = ""
                if feedback is not None and len(feedback.error.positions) == len(ARM_JOINTS):
                    errs = [abs(float(e)) for e in feedback.error.positions]
                    worst = int(np.argmax(errs))
                    detail = f" ({ARM_JOINTS[worst]} lag {errs[worst]:.3f} rad > {tracking_tolerance:.2f} rad)"
                raise RuntimeError(f"Physical trajectory tracking error at {step.phase.name}{detail}")

        result = self._send(self.arm, FollowJointTrajectory.Goal(trajectory=step.trajectory), step.phase.name,
                            feedback=arrived, tracking_check=verify_tracking, timeout=step.phase.seconds + 3.0)
        if feedback is None or result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            raise RuntimeError(f"No valid physical execution result for {step.phase.name}: {result.error_string}")
        completed = time.monotonic()
        deadline = completed + 0.8
        while time.monotonic() < deadline:
            self._check_stop()
            self._hardware_ready()
            stamp, actual, _ = self.arm_state
            if (not homing or stamp > completed) and np.max(np.abs(actual - step.phase.path[-1])) <= tolerance:
                return
            time.sleep(0.02)
        raise RuntimeError(f"Physical joint target was not reached at {step.phase.name}")

    def _confirm_grasp_contact(self, earliest, latest):
        deadline = time.monotonic() + 0.30
        contact_since = None
        last_stamp = 0.0
        while time.monotonic() < deadline:
            self._check_stop()
            self._hardware_ready()
            stamp, motor = self.motor
            if stamp > last_stamp:
                last_stamp = stamp
                if abs(motor.torque) >= GRASP_EFFORT and abs(motor.velocity) <= 0.06:
                    contact_since = stamp if contact_since is None else contact_since
                    if stamp - contact_since >= 0.10:
                        if earliest <= motor.position <= latest:
                            return True
                        raise RuntimeError("夹爪在杯径范围外遇到阻力，已停止夹取")
                else:
                    contact_since = None
            time.sleep(0.01)
        return False

    def _gripper(self, name):
        if name in ("Settle", "HoldAtMouth", "HoldInAir"):
            return
        if name not in ("Grasp", "Open", "Release"):
            raise RuntimeError(f"Unknown gripper phase {name!r}; refusing to actuate physical gripper")
        motor = self._hardware_ready()
        # Allow extra travel for the physical pads and require settled motor load before lifting.
        grasping = name == "Grasp"
        target = self._jaw_motor_position(GRASP_RADIUS - self.grasp_close_margin_m if grasping else OPEN)
        earliest_contact = self._jaw_motor_position(GRASP_RADIUS) - 0.45
        latest_contact = target + 0.12
        steps = math.ceil(abs(target - motor.position) / (0.14 if grasping else 0.18))
        for value in np.linspace(motor.position, target, steps + 1)[1:]:
            current = self._hardware_ready()
            if abs(value - current.position) > 0.32:
                raise RuntimeError(f"Physical gripper tracking error at {name}")
            goal = GripperCommand.Goal()
            goal.command.position = float(value)
            goal.command.max_effort = GRASP_EFFORT
            sent = time.monotonic()
            result = self._send(self.jaw, goal, name)
            if not result.reached_goal:
                if grasping and result.stalled and self._confirm_grasp_contact(earliest_contact, latest_contact):
                    return
                raise RuntimeError(f"Physical gripper did not reach {name}")
            deadline = time.monotonic() + 0.35
            while self.motor[0] <= sent or abs(self.motor[1].position - result.position) > 0.08:
                self._check_stop()
                self._hardware_ready()
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Physical gripper feedback did not settle at {name}")
                time.sleep(0.01)
            if (grasping and max(abs(result.effort), abs(self.motor[1].torque)) >= GRASP_EFFORT
                    and self._confirm_grasp_contact(earliest_contact, latest_contact)):
                return
        if grasping and not self._confirm_grasp_contact(earliest_contact, latest_contact):
            if self.allow_soft_cup_grasp:
                self.node.get_logger().info(
                    f"Soft-cup grasp mode: gripper reached target width ({self.motor[1].position:.3f} rad, "
                    f"torque={self.motor[1].torque:+.3f} Nm); proceeding to lift"
                )
                return
            raise RuntimeError("夹爪已达到本次最小开口，仍未确认夹住杯子")
