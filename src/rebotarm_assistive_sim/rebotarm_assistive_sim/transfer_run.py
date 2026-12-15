"""Run a planned cup transfer in MuJoCo, optionally with the physical controller."""

import json
import math
from pathlib import Path
import threading
import time

from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory, GripperCommand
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
    effective_radial_offset,
    effective_z_offset,
    joint_state,
    recommend_grasp_pitch,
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

HARDWARE_POSITION_TOLERANCE = 0.012
HOME_POSITION_TOLERANCE = 0.015
OBJECT_SHIFT_TOLERANCE = 0.022  # m; tolerates minor ArUco/glint jitter while catching real bumps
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
    "NearFaceRetract": "近脸安全限速后撤",
    "ReturnTransfer": "携杯返回桌面",
}


class TransferRun:
    grasp_pitch_deg = 0.0
    grasp_z_offset_m = 0.0
    place_z_offset_m = 0.0
    grasp_radial_offset_m = 0.0
    motion_speed_scale = 1.0
    grasp_close_margin_m = GRASP_CLOSE_MARGIN
    allow_soft_cup_grasp = False
    auto_home_after_transfer = True
    wrist_ibvs = None
    error_reason = ""
    in_motion = False
    mouth_context = None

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
        self.last_detection_stamp = -1
        self.wrist_cup = None
        self.last_wrist_stamp = -1
        self.sent_motion = False
        self.in_motion = False
        self.mouth_context = None
        self._recommend_sim = None
        self._recommend_cache = None
        node.declare_parameter("hardware_joint_states_topic", "/rebotarm/joint_states")
        node.declare_parameter("vision_topic", "")
        node.declare_parameter("wrist_vision_topic", "")
        node.declare_parameter("wrist_ibvs_calibration_file", "")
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
        node.add_on_set_parameters_callback(self._on_parameters)
        wrist_ibvs_file = node.get_parameter("wrist_ibvs_calibration_file").value
        self.wrist_ibvs = None
        if wrist_ibvs_file:
            from rebotarm_vision.wrist_cup_detector import WristIBVSCalibration
            self.wrist_ibvs = WristIBVSCalibration.load(wrist_ibvs_file)
            if not self.wrist_vision_topic:
                self.wrist_vision_topic = "/wrist/detections"
            node.get_logger().info(
                f"Wrist IBVS enabled ({wrist_ibvs_file}, tol={self.wrist_ibvs.stop_tolerance_px:.1f}px, "
                f"max_iters={self.wrist_ibvs.max_iterations})"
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
        if self.wrist_vision_topic:
            node.create_subscription(String, self.wrist_vision_topic, self._wrist_detections, qos_profile_sensor_data,
                                     callback_group=self.group)
        if self.execute:
            if not use_feedback or not self.vision_topic or node.hardware_stop_client is None:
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
            elif name == "grasp_close_margin_m":
                val = float(value)
                if not math.isfinite(val) or not 0.0 <= val <= 0.025:
                    return SetParametersResult(successful=False, reason="grasp_close_margin_m 须在 0~0.025 m 之间")
                updates[name] = val
            elif name in ("allow_soft_cup_grasp", "auto_home_after_transfer"):
                updates[name] = bool(value)
        for name, val in updates.items():
            setattr(self, name, val)
        if "motion_speed_scale" in updates:
            self.planner.speed_scale = float(self.motion_speed_scale)
        if updates:
            self._recommend_cache = None
            summary = ", ".join(f"{k}={v}" for k, v in updates.items())
            self.node.get_logger().info(f"Updated transfer parameters: {summary}")
        return SetParametersResult(successful=True)

    def recommend_angle(self, pick, tray, *, target=None, pick_on_tray=None, place_on_tray=None):
        if pick is None or tray is None:
            return GraspAngleRecommendation(None, "", "等待识别杯子和托盘", 0.0, 0.0)
        place_xy = tray if target is None else target
        if pick_on_tray is None:
            pick_on_tray = point_inside_tray(pick, tray, margin=0.002)
        if place_on_tray is None:
            place_on_tray = (target is None) or point_inside_tray(place_xy, tray, margin=0.004)
        prefer_side_push = (not self.execute) or (self.wrist_ibvs is not None)
        auto_radial_comp = bool(self.execute)
        key = (
            round(float(pick[0]), 3), round(float(pick[1]), 3),
            round(float(place_xy[0]), 3), round(float(place_xy[1]), 3),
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
            pick, tray, target=target, pick_on_tray=pick_on_tray, place_on_tray=place_on_tray,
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
        margin = np.array((CUP_RIM_RADIUS, CUP_RIM_RADIUS))
        if np.any(np.abs(np.asarray(goal) - np.asarray(TABLE_XY)) + margin + 0.006 > np.asarray(TABLE_HALF)):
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

    def _wrist_detections(self, msg):
        try:
            data = json.loads(msg.data)
            stamp = data["stamp"]
            captured = int(stamp["sec"]) * 1_000_000_000 + int(stamp["nanosec"])
            size = tuple(int(v) for v in data["image_size_px"])
            cup = data.get("cup")
            center = None
            if cup is not None:
                xy = tuple(float(v) for v in cup["center_px"])
                if len(xy) == 2 and all(math.isfinite(v) for v in xy):
                    center = xy
            with self.vision_lock:
                if captured <= self.last_wrist_stamp:
                    return
                self.last_wrist_stamp = captured
                self.wrist_cup = (captured, center, size)
        except (KeyError, ValueError, TypeError, OverflowError):
            return

    def _fresh_wrist_cup(self, *, after_ns, samples=4, timeout=2.0):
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
                    if tuple(item[2]) != self.wrist_ibvs.image_size_px:
                        raise RuntimeError(
                            f"腕部相机分辨率 {item[2]} 与 IBVS 标定 {self.wrist_ibvs.image_size_px} 不一致"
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

    def _fresh_objects(self):
        visible = self.visible_objects()
        missing = [name for label, name in (("cup", "杯子"), ("tray", "托盘")) if label not in visible]
        if missing:
            raise RuntimeError("等待相机识别：" + "、".join(missing))
        return visible["cup"], visible["tray"]

    def _check_objects_unchanged(self, pick, tray):
        new_pick, new_tray = self._fresh_objects()
        cup_shift = float(np.linalg.norm(np.subtract(pick, new_pick)))
        tray_shift = float(np.linalg.norm(np.subtract(tray, new_tray)))
        if max(cup_shift, tray_shift) > OBJECT_SHIFT_TOLERANCE:
            raise RuntimeError(
                f"规划期间视觉定位漂移：杯子偏移 {cup_shift * 1000:.1f} mm，托盘偏移 {tray_shift * 1000:.1f} mm"
                f"（阈值 {OBJECT_SHIFT_TOLERANCE * 1000:.0f} mm）"
            )

    def _objects_after_home(self):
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
            if self.status[1].state_machine == "IDLE" and "cup" in visible and "tray" in visible:
                return visible["cup"], visible["tray"]
            time.sleep(0.02)
        raise RuntimeError("回正后未收到新的杯子和托盘检测")

    def _live_joints(self):
        state = self.arm_state
        if state is None or time.monotonic() - state[0] > self.joint_feedback_timeout:
            raise RuntimeError("真机关节反馈超时")
        return state[1:]

    @property
    def joint_feedback_timeout(self):
        return 0.35 if self.execute else 0.75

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
        if status is None or now - status[0] > 1.5 or motor is None or now - motor[0] > 0.35:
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
              serve_mouth_xyz=None, mouth_safety_dist_m=DEFAULT_MOUTH_SAFETY_DIST_M, retract_mouth=False):
        with self.lock:
            if self.node.safety_latched:
                raise RuntimeError("已触发软件急停锁止，请先点击「解除软件锁止」")
            if self.node.power_transition:
                raise RuntimeError("正在切换真机电机使能状态")
            if self.thread and self.thread.is_alive():
                raise RuntimeError("夹取任务正在运行中")
            if not self.planner.ready():
                raise RuntimeError("正在等待 MoveIt 2 规划服务就绪")
            if self.mouth_context is not None and not retract_mouth and not home_only:
                raise RuntimeError("杯子当前正保持在嘴边，请先点击「安全缩回」放回杯子")
            if not home_only and not retract_mouth and serve_mouth_xyz is None:
                if self.vision_topic:
                    pick_now, tray_now = self._fresh_objects()
                    self._resolve_goal(pick_now, tray_now, target_xy=target_xy, relative_delta=relative_delta)
                else:
                    self._resolve_goal(positions[0], positions[1], target_xy=target_xy, relative_delta=relative_delta)
            elif serve_mouth_xyz is not None and self.vision_topic:
                self._fresh_objects()
            if self.execute:
                self._hardware_start_ready()
            if home_only and self.mouth_context is not None:
                retract_mouth = True
            self.stop.clear()
            self.stage = "正在规划安全缩回与放回路径" if retract_mouth else "正在检查回正路径"
            self.message = ""
            self.error_reason = ""
            if not retract_mouth:
                self.node.sim.result = None
            self.sent_motion = False
            self.in_motion = False
            self.thread = threading.Thread(
                target=self._run,
                args=(positions, home_only, target_xy, relative_delta, task_label,
                      serve_mouth_xyz, mouth_safety_dist_m, retract_mouth),
                daemon=True,
            )
            self.thread.start()

    def _run(self, positions, home_only, target_xy=None, relative_delta=None, task_label="",
             serve_mouth_xyz=None, mouth_safety_dist_m=DEFAULT_MOUTH_SAFETY_DIST_M, retract_mouth=False):
        try:
            if retract_mouth:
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
                self.in_motion = False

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

    def _home(self, sim, *, table_only=False, cup_on_tray=False, cup_xy=None):
        self._hardware_start_ready()
        actual, opening = self._live_joints()
        home = self.planner.plan_home(
            sim, actual, float(np.clip(opening, 0.0, 0.05)),
            table_only=table_only, cup_on_tray=cup_on_tray, cup_xy=cup_xy,
        )
        if not table_only and not cup_on_tray and cup_xy is None:
            self._check_objects_unchanged(sim.pick, sim.tray)
        self._hardware_ready(idle=True)
        self.stage = "正在低速回正"
        self._arm_step(None, home, measured_start=actual, homing=True)

    def _transfer(self, positions, *, target_xy=None, relative_delta=None, task_label=""):
        if self.execute:
            self._check_gripper_opening()
        pick, tray = self._fresh_objects() if self.vision_topic else positions
        goal_xy, place_on_tray = self._resolve_goal(
            pick, tray, target_xy=target_xy, relative_delta=relative_delta,
        )
        sim = CupTransfer(
            self.urdf, pick, tray, local_plan=False, moveit_home=True,
            target=goal_xy, place_on_tray=place_on_tray, allow_pick_on_tray=True,
        )
        actual_start = None
        if self.execute:
            self._home(sim)
            self.stage = "正在读取回正后的相机和关节反馈"
            pick, tray = self._objects_after_home()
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
            if np.max(np.abs(raw_start - HOME)) > HOME_POSITION_TOLERANCE:
                self._home_sim(positions)
                cur = self.node.sim
                raw_start = cur.data.qpos[cur.arm_qpos].copy()
            start = self.planner.bounded_start(sim, raw_start)
            opening = float(np.clip(cur.data.qpos[cur.finger_qpos[0]], 0.0, 0.05))
        if self.execute and self.wrist_ibvs is not None:
            self._transfer_with_wrist_ibvs(
                sim, start, float(np.clip(opening, 0.0, 0.05)),
                pick, tray, goal_xy=goal_xy, place_on_tray=place_on_tray,
                task_label=task_label, actual_start=actual_start,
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
                task_label=task_label, actual_start=actual_start,
            )
            return
        prefix = f"{task_label} · " if task_label else ""
        self.stage = f"{prefix}规划路径 ({effective_pitch:.0f}° {strategy})"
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
        if self.auto_home_after_transfer:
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
        suffix = f"并已自动回正，{place_desc}" if self.auto_home_after_transfer else f"，{place_desc}"
        self.message = f"{prefix}{effective_pitch:.0f}° ({strategy}) 执行完毕{suffix}"

    def _serve_to_mouth(self, positions, mouth_xyz, safety_dist_m):
        """Pick up the cup and deliver it upright to mouth_xyz with mandatory near-face speed/distance limits."""
        if self.execute:
            self._check_gripper_opening()
        pick, tray = self._fresh_objects() if self.vision_topic else positions
        sim = CupTransfer(
            self.urdf, pick, tray, local_plan=False, moveit_home=True,
            allow_pick_on_tray=True, hold_at_end=True,
        )
        actual_start = None
        if self.execute:
            self._home(sim)
            self.stage = "正在读取回正后的相机和关节反馈"
            pick, tray = self._objects_after_home()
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
        )
        if self.execute:
            self._sweep_table_check(pick, tray, steps)
            self._check_objects_unchanged(pick, tray)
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

    def _sweep_table_check(self, pick, tray, steps):
        # Fast kinematic collision sweep against table in MuJoCo (~30 ms instead of 22 s dynamics freeze);
        # MoveIt already validated full link, tray, and attached-cup collision geometry.
        sim_table = CupTransfer(
            self.urdf, pick, tray, local_plan=False, moveit_home=True,
            table_only=True, allow_pick_on_tray=True,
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
                                  goal_xy=None, place_on_tray=True, task_label="", actual_start=None):
        """Pure-overhead hardware execution at any chosen pitch angle (<=35 deg side push-in, >35 deg angled top-down)."""
        place_xy = tray if goal_xy is None else goal_xy
        strategy = "水平侧推" if pitch_deg <= SIDE_PUSH_MAX_PITCH_DEG else "斜上抓取"
        prefix = f"{task_label} · " if task_label else ""
        r_cup = math.hypot(float(pick[0]), float(pick[1]))
        r_place = math.hypot(float(place_xy[0]), float(place_xy[1]))
        eff_radial = effective_radial_offset(self.grasp_radial_offset_m, pitch_deg)
        eff_gz = effective_z_offset(self.grasp_z_offset_m, r_cup, pitch_deg, eff_radial)
        eff_pz = effective_z_offset(self.place_z_offset_m, r_place, pitch_deg, eff_radial)
        self.node.get_logger().info(
            f"[Auto-Z] pitch={pitch_deg:.0f}°, r_cup={r_cup*100:.1f}cm -> grasp_z_off={eff_gz*1000:.1f}mm "
            f"(base {self.grasp_z_offset_m*1000:.1f}mm); r_place={r_place*100:.1f}cm -> place_z_off={eff_pz*1000:.1f}mm "
            f"(base {self.place_z_offset_m*1000:.1f}mm), eff_radial={eff_radial*1000:+.1f}mm"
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
        self._check_objects_unchanged(pick, tray)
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
        self._verify_placement(place_xy, tray=tray, place_on_tray=place_on_tray)
        place_desc = (
            "俯视相机确认杯子位于托盘内"
            if place_on_tray
            else f"俯视相机确认杯子已移至 ({place_xy[0] * 100:.1f}, {place_xy[1] * 100:.1f}) cm"
        )
        suffix = f"并已自动回正，{place_desc}" if self.auto_home_after_transfer else f"，{place_desc}"
        self.message = f"{prefix}{pitch_deg:.0f}° ({strategy}) 执行完毕{suffix}"

    def _transfer_with_wrist_ibvs(self, sim, start, opening, initial_pick, tray, *,
                                  goal_xy=None, place_on_tray=True, task_label="", actual_start=None):
        """Two-stage coarse-to-fine execution: calibrated 25-deg wrist IBVS -> decoupled grasp at chosen pitch."""
        place_target = tray if goal_xy is None else goal_xy
        prefix = f"{task_label} · " if task_label else ""
        cal = self.wrist_ibvs
        view_offset_0 = cal.view_offset_xy_m
        self.locked_objects = {"cup": initial_pick, "tray": tray}
        initial_pitch, _ = self._resolve_grasp_pitch(
            initial_pick, tray, target=place_target, pick_on_tray=sim.pick_on_tray, place_on_tray=place_on_tray,
        )
        self.stage = f"{prefix}阶段一：规划顶视粗定位预抓取路径"
        try:
            pregrasp_steps, orientation, yaw_rad, world_view_offset = self.planner.plan_pregrasp(
                sim, start, opening, actual_start=actual_start, view_offset_xy=view_offset_0,
            )
        except (ValueError, RuntimeError) as exc:
            self.node.get_logger().warning(
                f"25-deg wrist observation pose unreachable ({exc}); falling back to overhead pick at {initial_pitch:.0f} deg"
            )
            self._transfer_overhead_radial(
                sim, start, opening, initial_pick, tray, initial_pitch,
                goal_xy=place_target, place_on_tray=place_on_tray, task_label=task_label, actual_start=actual_start,
            )
            return
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)
        rot2d = np.array([[c, -s], [s, c]], dtype=np.float64)
        self._check_objects_unchanged(initial_pick, tray)
        self._hardware_ready(idle=True)
        actual, _ = self._live_joints()
        if (np.max(np.abs(actual - start)) > HOME_POSITION_TOLERANCE
                or np.max(np.abs(actual - HOME)) > HOME_POSITION_TOLERANCE):
            raise RuntimeError("真机在预抓取规划期间离开了初始零位")

        self.stage = "阶段一：移动至侧后方观测位"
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
        for iteration in range(1, cal.max_iterations + 1):
            self.stage = f"阶段二：腕部视觉伺服对中 ({iteration}/{cal.max_iterations})"
            time.sleep(0.25)
            after_ns = self.node.get_clock().now().nanoseconds
            observed_px = self._fresh_wrist_cup(after_ns=after_ns)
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
                f"Wrist IBVS iter {iteration}: err={err_px:.1f} px, "
                f"dXY=({delta_xy[0]*1000:+.1f}, {delta_xy[1]*1000:+.1f}) mm"
            )
            ibvs_valid = True
            if err_px <= cal.stop_tolerance_px:
                self.node.get_logger().info(f"Wrist IBVS converged at {err_px:.1f} px")
                break
            candidate_pick = current_pick + delta_xy
            total_shift = float(np.linalg.norm(candidate_pick - overhead_arr))
            if total_shift > cal.max_total_correction_m:
                raise RuntimeError(
                    f"腕部伺服累计修正 {total_shift * 1000:.1f} mm 超出安全上限 {cal.max_total_correction_m * 1000:.1f} mm"
                )
            sim_shift = CupTransfer(
                self.urdf, candidate_pick, tray, local_plan=False, moveit_home=True, allow_pick_on_tray=True,
            )
            actual_q, _ = self._live_joints()
            shift_step = self.planner.plan_ibvs_shift(
                sim_shift, actual_q, candidate_pick, orientation, jaw=OPEN, view_offset_xy=world_view_offset,
            )
            self._arm_step(None, shift_step, measured_start=actual_q)
            prev_err_px = err_px
            prev_step_m = float(np.linalg.norm(delta_xy))
            current_pick = candidate_pick

        # Cross-validate Wrist IBVS against the unoccluded Overhead ArUco initial_pick
        diff_vec = current_pick - overhead_arr
        diff_m = float(np.linalg.norm(diff_vec))
        self.node.get_logger().info(
            f"[Cross-Check] Overhead=({initial_pick[0]:.3f}, {initial_pick[1]:.3f}), "
            f"Wrist=({current_pick[0]:.3f}, {current_pick[1]:.3f}), diff={diff_m * 1000:.1f} mm"
        )
        if diff_m > 0.045:
            raise RuntimeError(f"顶视与腕部相机交叉校验偏差过大 ({diff_m * 1000:.1f} mm > 45 mm)，已中止抓取")
        if diff_m > 0.022:
            self.node.get_logger().warning(
                f"Cross-check clamped wrist offset from {diff_m * 1000:.1f} mm to 22.0 mm"
            )
            current_pick = overhead_arr + diff_vec * (0.022 / diff_m)

        refined_pick = (float(current_pick[0]), float(current_pick[1]))
        # Transfer the J1/gripper-local hand-eye offset measured by Wrist IBVS onto the tray target
        # (radial clamped to +-8 mm to avoid height-sag coupling, tangential clamped to +-22 mm),
        # and apply grasp_radial_offset_m symmetrically inside plan_from_pregrasp so the cup lands dead-center.
        place_center_xy = (float(place_target[0]), float(place_target[1]))
        if ibvs_valid:
            local_hand_eye = rot2d.T @ (current_pick - overhead_arr)
            local_transfer = np.array([
                float(np.clip(local_hand_eye[0], -0.008, 0.008)),
                float(np.clip(local_hand_eye[1], -0.022, 0.022)),
            ], dtype=np.float64)
            target_yaw = math.atan2(float(place_target[1]), float(place_target[0]))
            ct, st = math.cos(target_yaw), math.sin(target_yaw)
            target_shift = np.array([[ct, -st], [st, ct]], dtype=np.float64) @ local_transfer
            place_center_xy = (float(place_target[0] + target_shift[0]), float(place_target[1] + target_shift[1]))
            self.node.get_logger().info(
                f"[Place-Center] target=({place_target[0]:.3f}, {place_target[1]:.3f}) + hand_eye(r={local_transfer[0]*1000:+.1f}, "
                f"t={local_transfer[1]*1000:+.1f})mm -> ({place_center_xy[0]:.3f}, {place_center_xy[1]:.3f}), "
                f"symmetric_radial={self.grasp_radial_offset_m*1000:+.1f}mm"
            )
        effective_pitch, _ = self._resolve_grasp_pitch(
            refined_pick, tray, target=place_center_xy, pick_on_tray=sim.pick_on_tray, place_on_tray=place_on_tray,
        )
        r_cup = math.hypot(refined_pick[0], refined_pick[1])
        r_tray = math.hypot(place_center_xy[0], place_center_xy[1])
        eff_radial = effective_radial_offset(self.grasp_radial_offset_m, effective_pitch)
        eff_gz = effective_z_offset(self.grasp_z_offset_m, r_cup, effective_pitch, eff_radial)
        eff_pz = effective_z_offset(self.place_z_offset_m, r_tray, effective_pitch, eff_radial)
        self.node.get_logger().info(
            f"[Auto-Z] pitch={effective_pitch:.0f}°, r_cup={r_cup*100:.1f}cm -> grasp_z_off={eff_gz*1000:.1f}mm "
            f"(base {self.grasp_z_offset_m*1000:.1f}mm); r_place={r_tray*100:.1f}cm -> place_z_off={eff_pz*1000:.1f}mm "
            f"(base {self.place_z_offset_m*1000:.1f}mm), eff_radial={eff_radial*1000:+.1f}mm"
        )
        strategy = "水平侧推" if effective_pitch <= SIDE_PUSH_MAX_PITCH_DEG else "斜上抓取"
        self.stage = f"{prefix}阶段三：规划 {effective_pitch:.0f}° {strategy}与放置路径"
        self.locked_objects = {"cup": refined_pick, "tray": tray}
        sim_fine = CupTransfer(
            self.urdf, refined_pick, tray, local_plan=False, moveit_home=True,
            target=place_center_xy, place_on_tray=place_on_tray, allow_pick_on_tray=True,
        )
        actual_q, _ = self._live_joints()
        bounded_q = self.planner.bounded_start(sim_fine, actual_q)
        fine_steps = self.planner.plan_from_pregrasp(
            sim_fine, bounded_q, orientation,
            view_offset_xy=world_view_offset,
            grasp_z_offset_m=self.grasp_z_offset_m,
            place_z_offset_m=self.place_z_offset_m,
            grasp_radial_offset_m=self.grasp_radial_offset_m,
            place_center_xy=place_center_xy,
            radial_pitch_deg=effective_pitch,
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
        # Allow slightly larger dynamic tracking lag for the wrist-mounted RealSense D435i payload.
        tracking_tolerance = 0.065 if homing else 0.12
        actual, _ = self._live_joints()
        expected = step.phase.path[0] if measured_start is None else measured_start
        if np.max(np.abs(actual - expected)) > (0.008 if homing else tolerance):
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
            if now - last_feedback > 0.60 or (first_error is not None and now - first_error > 0.25):
                raise RuntimeError(f"Physical trajectory tracking error at {step.phase.name}")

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
        if name == "Settle":
            return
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
