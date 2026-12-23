"""Publish the MuJoCo arm and scene to RViz over ROS 2."""

import json
import math
import os
from pathlib import Path
import random
import signal
from threading import Event
import time

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point, Pose
import mujoco
import rclpy
from rcl_interfaces.msg import SetParametersResult
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from rebotarm_msgs.msg import ArmStatus
from std_msgs.msg import Header, String
from std_srvs.srv import Trigger
from visualization_msgs.msg import (
    InteractiveMarker,
    InteractiveMarkerControl,
    InteractiveMarkerFeedback,
    Marker,
    MarkerArray,
)

from .physics import (
    ARM_JOINTS,
    CUP_HEIGHT,
    CUP_RIM_RADIUS,
    DT,
    FINGERS,
    TABLE_HALF,
    TABLE_XY,
    TRAY_HALF,
    CupTransfer,
)
from .user_settings import load_profile_settings, save_profile_settings

try:
    from interactive_markers import InteractiveMarkerServer
except ImportError:  # pragma: no cover
    InteractiveMarkerServer = None


class CupTransferNode(Node):
    def __init__(self):
        super().__init__("physics")
        self.session_id = f"{os.getpid()}-{time.monotonic_ns()}"
        self.declare_parameter("cup_x", 0.32)
        self.declare_parameter("cup_y", -0.135)
        self.declare_parameter("tray_x", 0.35)
        self.declare_parameter("tray_y", 0.135)
        self.declare_parameter("target_x", 0.26)
        self.declare_parameter("target_y", 0.0)
        self.declare_parameter("move_step_m", 0.08)
        self.declare_parameter("mouth_x", 0.52)
        self.declare_parameter("mouth_y", 0.0)
        self.declare_parameter("mouth_z", 0.30)
        self.declare_parameter("mouth_safety_distance_m", 0.10)
        self.declare_parameter("auto_start", True)
        self.declare_parameter("hardware_stop_service", "")
        self.declare_parameter("use_moveit", True)
        self.declare_parameter("sync_hardware", False)
        self.declare_parameter("execute_hardware", False)
        self.declare_parameter("user_settings_file", "")
        self.declare_parameter("user_settings_profile", "")
        pick = tuple(self.get_parameter(f"cup_{axis}").value for axis in "xy")
        tray = tuple(self.get_parameter(f"tray_{axis}").value for axis in "xy")
        self.target_xy = (
            float(self.get_parameter("target_x").value),
            float(self.get_parameter("target_y").value),
        )
        self.move_step_m = float(self.get_parameter("move_step_m").value)
        self.mouth_xyz = (
            float(self.get_parameter("mouth_x").value),
            float(self.get_parameter("mouth_y").value),
            float(self.get_parameter("mouth_z").value),
        )
        self.mouth_safety_dist_m = float(self.get_parameter("mouth_safety_distance_m").value)
        urdf = Path(get_package_share_directory("rebotarm_bringup")) / "description/DM/urdf/ReBot_Arm_DM.urdf"
        self.positions = (pick, tray)
        self.default_positions = (pick, tray)
        self._syncing_scene_params = False
        self.im_server = None
        use_moveit = self.get_parameter("use_moveit").value
        if self.get_parameter("execute_hardware").value and not use_moveit:
            raise ValueError("Physical cup transfer requires the MoveIt planner")
        self.sim = CupTransfer(urdf, pick, tray, local_plan=not use_moveit)
        self.active = self.get_parameter("auto_start").value and not use_moveit
        self.safety_latched = False
        self.power_transition = False
        hardware_stop = self.get_parameter("hardware_stop_service").value
        self.hardware_stop_client = (
            self.create_client(Trigger, hardware_stop, callback_group=ReentrantCallbackGroup())
            if hardware_stop else None
        )
        self.runner = None
        self.auto_pending = use_moveit and self.get_parameter("auto_start").value
        self._restoring_settings = False
        self._settings_file = str(self.get_parameter("user_settings_file").value or "").strip()
        self._settings_profile = str(self.get_parameter("user_settings_profile").value or "").strip()
        if use_moveit:
            from .transfer_run import TransferRun
            self.runner = TransferRun(self, urdf, self.get_parameter("sync_hardware").value)
        if self._settings_file and not self._settings_profile:
            if self.runner and self.runner.execute:
                self._settings_profile = "real_dual" if self.runner.wrist_ibvs is not None else "real_overhead"
            else:
                self._settings_profile = "sim"
        self._restore_user_settings()
        self.last_phase = ""
        self._last_markers_pub_t = 0.0
        self._last_status_pub_t = 0.0
        self._last_status_sig = None
        self._scene_dirty = True
        self.steps_per_frame = 10
        self.geometry = self._scene_geometries()
        self.joints_pub = self.create_publisher(JointState, "joint_states", 10)
        latest = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.markers_pub = self.create_publisher(MarkerArray, "scene", latest)
        self.status_pub = self.create_publisher(String, "status", latest)
        self.arm_status_pub = self.create_publisher(ArmStatus, "arm_status", latest)
        self.create_service(Trigger, "replay", self._replay)
        if self.runner:
            self.create_service(Trigger, "home", self._home)
            # Perspective B (user seated across from robot arm):
            # Forward (push away toward base) = -X, Backward (pull closer to user) = +X,
            # Left (user's left) = -Y, Right (user's right) = +Y.
            self.create_service(Trigger, "move_forward",
                                lambda _, res: self._move_relative(res, -1.0, 0.0, "向前移动（推远）"))
            self.create_service(Trigger, "move_backward",
                                lambda _, res: self._move_relative(res, 1.0, 0.0, "向后移动（拉近）"))
            self.create_service(Trigger, "move_left",
                                lambda _, res: self._move_relative(res, 0.0, -1.0, "向左移动"))
            self.create_service(Trigger, "move_right",
                                lambda _, res: self._move_relative(res, 0.0, 1.0, "向右移动"))
            self.create_service(Trigger, "move_to_target", self._move_to_target)
            self.create_service(Trigger, "locate_head", self._locate_head)
            self.create_service(Trigger, "serve_to_mouth", self._serve_to_mouth)
            self.create_service(Trigger, "retract_from_mouth", self._retract_from_mouth)
            self.create_service(Trigger, "pour_ab", lambda _, res: self._pour(res, "AB"))
            self.create_service(Trigger, "pour_ba", lambda _, res: self._pour(res, "BA"))
        if self.runner and self.runner.execute:
            power_group = MutuallyExclusiveCallbackGroup()
            self.create_service(Trigger, "enable", lambda _, response: self._set_power(response, enable=True),
                                callback_group=power_group)
            self.create_service(Trigger, "disable", lambda _, response: self._set_power(response, enable=False),
                                callback_group=power_group)
        self.create_service(Trigger, "safety_stop", self._safety_stop)
        self.create_service(Trigger, "safety_release", self._safety_release)
        self.primitive_result_pub = self.create_publisher(String, "primitive/result", latest)
        self.create_subscription(String, "primitive/command", self._on_primitive_command, 10)
        self.scene_editable = not (
            self.runner and (self.runner.execute or self.runner.vision_topic or self.runner.cup_pair_topic)
        )
        self.add_on_set_parameters_callback(self._on_scene_parameters)
        if self.scene_editable:
            self.create_service(Trigger, "randomize_scene", self._randomize_scene)
        self._init_interactive_markers()
        self.create_timer(DT * self.steps_per_frame, self._tick)
        self.get_logger().info(f"DM MuJoCo scene ready. Cup XY {pick}, tray XY {tray} (metres).")

    def _restore_user_settings(self):
        if not self._settings_file or not self._settings_profile:
            return
        saved = load_profile_settings(self._settings_file, self._settings_profile)
        if not saved:
            return
        self._restoring_settings = True
        try:
            applied = {}
            params_to_set = []
            if "move_step_m" in saved:
                self.move_step_m = float(saved["move_step_m"])
                applied["move_step_m"] = self.move_step_m
                params_to_set.append(Parameter("move_step_m", value=self.move_step_m))
            if "mouth_safety_distance_m" in saved:
                self.mouth_safety_dist_m = float(saved["mouth_safety_distance_m"])
                applied["mouth_safety_distance_m"] = self.mouth_safety_dist_m
                params_to_set.append(Parameter("mouth_safety_distance_m", value=self.mouth_safety_dist_m))
            if self.runner is not None:
                for key in (
                    "grasp_pitch_deg",
                    "grasp_radial_offset_m",
                    "grasp_z_offset_m",
                    "place_z_offset_m",
                    "grasp_close_margin_m",
                    "motion_speed_scale",
                    "serve_z_offset_m",
                    "pour_tilt_deg",
                    "pour_radial_offset_m",
                    "auto_locate_head_before_serve",
                ):
                    if key in saved and hasattr(self.runner, key):
                        setattr(self.runner, key, saved[key])
                        applied[key] = saved[key]
                        params_to_set.append(Parameter(key, value=saved[key]))
                if "motion_speed_scale" in applied:
                    self.runner.planner.speed_scale = float(self.runner.motion_speed_scale)
                self.runner._recommend_cache = None
            if params_to_set:
                try:
                    self.set_parameters(params_to_set)
                except Exception:
                    pass
            if applied:
                summary = ", ".join(f"{k}={v}" for k, v in applied.items())
                self.get_logger().info(f"Loaded local settings [{self._settings_profile}]: {summary}")
        finally:
            self._restoring_settings = False

    def persist_user_settings(self, updates: dict):
        if self._restoring_settings or not self._settings_file or not self._settings_profile or not updates:
            return
        try:
            save_profile_settings(self._settings_file, self._settings_profile, updates)
        except Exception as exc:
            self.get_logger().warning(f"Failed to save local settings: {exc}")

    def _scene_busy(self):
        return bool(
            (self.active and not getattr(self.sim, "holding_at_mouth", False))
            or self.power_transition
            or (self.runner and self.runner.thread and self.runner.thread.is_alive())
        )

    @staticmethod
    def _clamp_xy(xy, margin_xy, min_radius):
        x, y = float(xy[0]), float(xy[1])
        pad = 0.008
        min_x = TABLE_XY[0] - TABLE_HALF[0] + margin_xy[0] + pad
        max_x = TABLE_XY[0] + TABLE_HALF[0] - margin_xy[0] - pad
        min_y = TABLE_XY[1] - TABLE_HALF[1] + margin_xy[1] + pad
        max_y = TABLE_XY[1] + TABLE_HALF[1] - margin_xy[1] - pad
        x = max(min_x, min(max_x, x))
        y = max(min_y, min(max_y, y))
        r = math.hypot(x, y)
        if r < min_radius:
            if r < 1e-6:
                x, y = min_radius, 0.0
            else:
                scale = min_radius / r
                x = max(min_x, min(max_x, x * scale))
                y = max(min_y, min(max_y, y * scale))
        return (round(x, 4), round(y, 4))

    def on_cup_relocated(self, settled_xy, tray_xy):
        """Update simulated scene positions after a transfer finishes so consecutive moves work seamlessly."""
        if not self.scene_editable:
            return
        pick = (round(float(settled_xy[0]), 4), round(float(settled_xy[1]), 4))
        tray = (round(float(tray_xy[0]), 4), round(float(tray_xy[1]), 4))
        self.positions = (pick, tray)
        self._sync_interactive_markers()
        self._sync_scene_parameters(pick, tray)

    def _set_target_position(self, target_xy, *, sync_markers=True, sync_params=False):
        tx, ty = round(float(target_xy[0]), 4), round(float(target_xy[1]), 4)
        margin = (CUP_RIM_RADIUS, CUP_RIM_RADIUS)
        if (abs(tx - TABLE_XY[0]) + margin[0] + 0.006 > TABLE_HALF[0]
                or abs(ty - TABLE_XY[1]) + margin[1] + 0.006 > TABLE_HALF[1]):
            raise ValueError("目标点超出桌面范围")
        if math.hypot(tx, ty) < 0.135:
            raise ValueError("目标点距离机械臂底座过近（至少 13.5 cm）")
        self.target_xy = (tx, ty)
        if sync_markers:
            self._sync_interactive_markers()
        if sync_params:
            self._sync_target_parameters(self.target_xy)

    def _sync_target_parameters(self, target_xy):
        self._syncing_scene_params = True
        try:
            self.set_parameters([
                Parameter("target_x", Parameter.Type.DOUBLE, float(target_xy[0])),
                Parameter("target_y", Parameter.Type.DOUBLE, float(target_xy[1])),
            ])
        except Exception:
            pass
        finally:
            self._syncing_scene_params = False

    def _set_mouth_position(self, mouth_xyz, *, sync_markers=True, sync_params=False, from_vision=False):
        mx = round(float(mouth_xyz[0]), 4)
        my = round(float(mouth_xyz[1]), 4)
        mz = round(float(mouth_xyz[2]), 4)
        if not 0.25 <= mx <= 1.10:
            raise ValueError("嘴部 X 坐标须在 25.0~110.0 cm 之间")
        if not -0.50 <= my <= 0.50:
            raise ValueError("嘴部 Y 坐标须在 -50.0~50.0 cm 之间")
        if not 0.15 <= mz <= 0.78:
            raise ValueError("嘴部高度 Z 须在 15.0~78.0 cm 之间")
        changed = any(abs(a - b) > 5e-4 for a, b in zip((mx, my, mz), self.mouth_xyz))
        self.mouth_xyz = (mx, my, mz)
        if not from_vision and changed and self.runner is not None and hasattr(self.runner, "clear_head_lock"):
            self.runner.clear_head_lock()
        if sync_markers:
            self._sync_interactive_markers()
        if sync_params:
            self._sync_mouth_parameters(self.mouth_xyz)

    def _sync_mouth_parameters(self, mouth_xyz):
        self._syncing_scene_params = True
        try:
            self.set_parameters([
                Parameter("mouth_x", Parameter.Type.DOUBLE, float(mouth_xyz[0])),
                Parameter("mouth_y", Parameter.Type.DOUBLE, float(mouth_xyz[1])),
                Parameter("mouth_z", Parameter.Type.DOUBLE, float(mouth_xyz[2])),
            ])
        except Exception:
            pass
        finally:
            self._syncing_scene_params = False

    def _set_scene_positions(self, pick, tray, *, sync_markers=True, sync_params=False):
        pick = (float(pick[0]), float(pick[1]))
        tray = (float(tray[0]), float(tray[1]))
        if math.hypot(*pick) < 0.13:
            raise ValueError("杯子距离机械臂底座过近（至少 13 cm）")
        if math.hypot(*tray) < 0.155:
            raise ValueError("托盘距离机械臂底座过近（至少 15.5 cm）")
        if self.runner:
            with self.runner.lock:
                if self._scene_busy():
                    raise RuntimeError("任务运行中无法移动杯子或托盘，请等待任务结束")
                self.sim.move_scene_objects(pick, tray, allow_pick_on_tray=True)
                self.positions = (pick, tray)
                self.runner.message = ""
                self.runner.error_reason = ""
        else:
            if self._scene_busy():
                raise RuntimeError("任务运行中无法移动杯子或托盘，请等待任务结束")
            self.sim.move_scene_objects(pick, tray, allow_pick_on_tray=True)
            self.positions = (pick, tray)
        if sync_markers:
            self._sync_interactive_markers()
        if sync_params:
            self._sync_scene_parameters(pick, tray)

    def _sync_scene_parameters(self, pick, tray):
        self._syncing_scene_params = True
        try:
            self.set_parameters([
                Parameter("cup_x", Parameter.Type.DOUBLE, float(pick[0])),
                Parameter("cup_y", Parameter.Type.DOUBLE, float(pick[1])),
                Parameter("tray_x", Parameter.Type.DOUBLE, float(tray[0])),
                Parameter("tray_y", Parameter.Type.DOUBLE, float(tray[1])),
            ])
        except Exception:
            pass
        finally:
            self._syncing_scene_params = False

    def _on_scene_parameters(self, params):
        if self._syncing_scene_params:
            return SetParametersResult(successful=True)
        scene_keys = {"cup_x", "cup_y", "tray_x", "tray_y"}
        target_keys = {"target_x", "target_y"}
        mouth_keys = {"mouth_x", "mouth_y", "mouth_z"}
        extra_keys = {"move_step_m", "mouth_safety_distance_m"}
        all_keys = scene_keys | target_keys | mouth_keys | extra_keys
        updates = {p.name: float(p.value) for p in params if p.name in all_keys}
        if not updates:
            return SetParametersResult(successful=True)
        if not all(math.isfinite(v) for v in updates.values()):
            return SetParametersResult(successful=False, reason="坐标或距离参数必须为有限数值")
        persisted = {}
        if "move_step_m" in updates:
            step = updates["move_step_m"]
            if not 0.03 <= step <= 0.20:
                return SetParametersResult(successful=False, reason="移动步长须在 3.0~20.0 cm 之间")
            if abs(step - self.move_step_m) > 1e-9:
                persisted["move_step_m"] = step
            self.move_step_m = step
        if "mouth_safety_distance_m" in updates:
            dist = updates["mouth_safety_distance_m"]
            if not 0.06 <= dist <= 0.18:
                return SetParametersResult(successful=False, reason="近脸安全距离须在 6.0~18.0 cm 之间")
            if abs(dist - self.mouth_safety_dist_m) > 1e-9:
                persisted["mouth_safety_distance_m"] = dist
            self.mouth_safety_dist_m = dist
        if mouth_keys & updates.keys():
            new_mouth = (
                updates.get("mouth_x", self.mouth_xyz[0]),
                updates.get("mouth_y", self.mouth_xyz[1]),
                updates.get("mouth_z", self.mouth_xyz[2]),
            )
            try:
                self._set_mouth_position(new_mouth, sync_markers=True, sync_params=False)
            except ValueError as exc:
                return SetParametersResult(successful=False, reason=str(exc))
        if target_keys & updates.keys():
            new_target = (
                updates.get("target_x", self.target_xy[0]),
                updates.get("target_y", self.target_xy[1]),
            )
            try:
                self._set_target_position(new_target, sync_markers=True, sync_params=False)
            except ValueError as exc:
                return SetParametersResult(successful=False, reason=str(exc))
        if scene_keys & updates.keys():
            if not self.scene_editable:
                return SetParametersResult(successful=False, reason="真机模式下杯子和托盘由顶视相机实时定位")
            cur_pick, cur_tray = self.positions
            new_pick = (updates.get("cup_x", cur_pick[0]), updates.get("cup_y", cur_pick[1]))
            new_tray = (updates.get("tray_x", cur_tray[0]), updates.get("tray_y", cur_tray[1]))
            try:
                self._set_scene_positions(new_pick, new_tray, sync_markers=True, sync_params=False)
            except (ValueError, RuntimeError) as exc:
                return SetParametersResult(successful=False, reason=str(exc))
        if persisted:
            self.persist_user_settings(persisted)
        self._scene_dirty = True
        return SetParametersResult(successful=True)

    @staticmethod
    def _planar_marker(name, description, xy, shape, base_scale_xyz, hit_scale_xyz, hit_z, rgba):
        im = InteractiveMarker()
        im.header.frame_id = "base_link"
        im.name = name
        im.description = ""
        im.scale = 0.14
        im.pose.position.x = float(xy[0])
        im.pose.position.y = float(xy[1])
        im.pose.position.z = 0.0
        im.pose.orientation.w = 1.0

        ctrl = InteractiveMarkerControl()
        ctrl.name = f"drag_{name}"
        ctrl.interaction_mode = InteractiveMarkerControl.MOVE_PLANE
        ctrl.always_visible = True
        # Rotate local X onto world -Z so MOVE_PLANE slides purely in the horizontal XY tabletop plane.
        ctrl.orientation.w = math.sqrt(0.5)
        ctrl.orientation.x = 0.0
        ctrl.orientation.y = math.sqrt(0.5)
        ctrl.orientation.z = 0.0

        # Thin tabletop pad (clean visual cue, zero ghost cylinder over the cup).
        base = Marker()
        base.type = shape
        base.pose.position.z = 0.0025
        base.pose.orientation.w = 1.0
        base.scale.x, base.scale.y, base.scale.z = map(float, base_scale_xyz)
        base.color.r, base.color.g, base.color.b, base.color.a = map(float, rgba)
        ctrl.markers.append(base)

        # Nearly invisible clickable hit-volume matching the object so clicking anywhere on it drags smoothly.
        hit = Marker()
        hit.type = shape
        hit.pose.position.z = float(hit_z)
        hit.pose.orientation.w = 1.0
        hit.scale.x, hit.scale.y, hit.scale.z = map(float, hit_scale_xyz)
        hit.color.r, hit.color.g, hit.color.b, hit.color.a = (rgba[0], rgba[1], rgba[2], 0.02)
        ctrl.markers.append(hit)

        im.controls.append(ctrl)
        return im

    @staticmethod
    def _head_interactive_marker(mouth_xyz):
        mx, my, mz = map(float, mouth_xyz)
        im = InteractiveMarker()
        im.header.frame_id = "base_link"
        im.name = "head"
        im.description = ""
        im.scale = 0.22
        im.pose.position.x = mx
        im.pose.position.y = my
        im.pose.position.z = mz
        im.pose.orientation.w = 1.0

        # Control 1: Drag head directly in horizontal XY plane.
        xy_ctrl = InteractiveMarkerControl()
        xy_ctrl.name = "drag_head_xy"
        xy_ctrl.interaction_mode = InteractiveMarkerControl.MOVE_PLANE
        xy_ctrl.always_visible = True
        xy_ctrl.orientation.w = math.sqrt(0.5)
        xy_ctrl.orientation.y = math.sqrt(0.5)
        hit = Marker()
        hit.type = Marker.SPHERE
        hit.pose.position.x = 0.095
        hit.pose.position.z = 0.040
        hit.pose.orientation.w = 1.0
        hit.scale.x, hit.scale.y, hit.scale.z = (0.19, 0.17, 0.22)
        hit.color.r, hit.color.g, hit.color.b, hit.color.a = (0.2, 0.8, 0.9, 0.03)
        xy_ctrl.markers.append(hit)
        im.controls.append(xy_ctrl)

        # Control 2: Vertical Z-axis arrow to raise/lower head height.
        z_ctrl = InteractiveMarkerControl()
        z_ctrl.name = "drag_head_z"
        z_ctrl.interaction_mode = InteractiveMarkerControl.MOVE_AXIS
        z_ctrl.always_visible = True
        z_ctrl.orientation.w = math.sqrt(0.5)
        z_ctrl.orientation.y = -math.sqrt(0.5)
        im.controls.append(z_ctrl)
        return im

    def _init_interactive_markers(self):
        if InteractiveMarkerServer is None:
            return
        self.im_server = InteractiveMarkerServer(self, "scene_controls")
        pick, tray = self.positions
        if self.scene_editable:
            cup_im = self._planar_marker(
                "cup",
                "拖拽移动杯子",
                pick,
                Marker.CYLINDER,
                (CUP_RIM_RADIUS * 2.35, CUP_RIM_RADIUS * 2.35, 0.003),
                (CUP_RIM_RADIUS * 2.10, CUP_RIM_RADIUS * 2.10, CUP_HEIGHT),
                CUP_HEIGHT * 0.5,
                (1.0, 0.55, 0.12, 0.35),
            )
            tray_im = self._planar_marker(
                "tray",
                "拖拽移动托盘",
                tray,
                Marker.CUBE,
                (TRAY_HALF[0] * 2.08, TRAY_HALF[1] * 2.08, 0.003),
                (TRAY_HALF[0] * 2.04, TRAY_HALF[1] * 2.04, 0.026),
                0.013,
                (0.20, 0.65, 0.95, 0.25),
            )
            self.im_server.insert(cup_im, feedback_callback=self._on_marker_feedback)
            self.im_server.insert(tray_im, feedback_callback=self._on_marker_feedback)
        target_im = self._planar_marker(
            "target",
            "拖拽目标放置点",
            self.target_xy,
            Marker.CYLINDER,
            (CUP_RIM_RADIUS * 2.35, CUP_RIM_RADIUS * 2.35, 0.004),
            (CUP_RIM_RADIUS * 2.35, CUP_RIM_RADIUS * 2.35, 0.045),
            0.022,
            (0.18, 0.80, 0.35, 0.40),
        )
        head_im = self._head_interactive_marker(self.mouth_xyz)
        self.im_server.insert(target_im, feedback_callback=self._on_marker_feedback)
        self.im_server.insert(head_im, feedback_callback=self._on_marker_feedback)
        self.im_server.applyChanges()

    def _sync_interactive_markers(self, *, apply=True):
        if self.im_server is None:
            return
        pick, tray = self.positions
        items = [("target", (*self.target_xy, 0.0)), ("head", self.mouth_xyz)]
        if self.scene_editable:
            items.extend((("cup", (*pick, 0.0)), ("tray", (*tray, 0.0))))
        for name, xyz in items:
            pose = Pose()
            pose.position.x = float(xyz[0])
            pose.position.y = float(xyz[1])
            pose.position.z = float(xyz[2])
            pose.orientation.w = 1.0
            self.im_server.setPose(name, pose)
        if apply:
            self.im_server.applyChanges()

    def _on_marker_feedback(self, feedback):
        if feedback.event_type not in (
            InteractiveMarkerFeedback.POSE_UPDATE,
            InteractiveMarkerFeedback.MOUSE_UP,
        ):
            return
        if self._scene_busy():
            self._sync_interactive_markers(apply=False)
            return
        is_drop = feedback.event_type == InteractiveMarkerFeedback.MOUSE_UP
        raw_xy = (feedback.pose.position.x, feedback.pose.position.y)
        if feedback.marker_name == "head":
            mx = max(0.25, min(1.10, float(feedback.pose.position.x)))
            my = max(-0.50, min(0.50, float(feedback.pose.position.y)))
            mz = max(0.15, min(0.78, float(feedback.pose.position.z)))
            try:
                self._set_mouth_position((mx, my, mz), sync_markers=False, sync_params=is_drop)
                self._scene_dirty = True
            except ValueError:
                pass
            self._sync_interactive_markers(apply=False)
            return
        if feedback.marker_name == "target":
            new_target = self._clamp_xy(raw_xy, (CUP_RIM_RADIUS, CUP_RIM_RADIUS), 0.135)
            try:
                self._set_target_position(new_target, sync_markers=False, sync_params=is_drop)
                self._scene_dirty = True
            except ValueError:
                pass
            self._sync_interactive_markers(apply=False)
            return
        if not self.scene_editable:
            self._sync_interactive_markers(apply=False)
            return
        cur_pick, cur_tray = self.positions
        if feedback.marker_name == "cup":
            new_pick = self._clamp_xy(raw_xy, (CUP_RIM_RADIUS, CUP_RIM_RADIUS), 0.135)
            new_tray = cur_tray
        elif feedback.marker_name == "tray":
            new_pick = cur_pick
            new_tray = self._clamp_xy(raw_xy, TRAY_HALF, 0.165)
        else:
            return
        try:
            self._set_scene_positions(new_pick, new_tray, sync_markers=False, sync_params=is_drop)
            self._scene_dirty = True
        except (ValueError, RuntimeError):
            pass
        # Keep the 3D handle tightly aligned with the clamped/valid tabletop position.
        self._sync_interactive_markers(apply=False)

    def _randomize_scene(self, _request, response):
        if self._scene_busy():
            response.message = "任务运行中无法随机摆放，请等待任务结束"
            return response
        for _ in range(80):
            pick = (round(random.uniform(0.18, 0.42), 3), round(random.uniform(-0.22, 0.22), 3))
            tray = (round(random.uniform(0.19, 0.40), 3), round(random.uniform(-0.20, 0.20), 3))
            if math.hypot(*pick) < 0.17 or math.hypot(*tray) < 0.18:
                continue
            if abs(pick[0] - tray[0]) < (TRAY_HALF[0] + CUP_RIM_RADIUS + 0.025) and abs(pick[1] - tray[1]) < (
                TRAY_HALF[1] + CUP_RIM_RADIUS + 0.025
            ):
                continue
            if self.runner is not None:
                rec = self.runner.recommend_angle(pick, tray)
                if rec.pitch_deg is None:
                    continue
            try:
                self._set_scene_positions(pick, tray, sync_markers=True, sync_params=True)
            except (ValueError, RuntimeError):
                continue
            response.success = True
            response.message = (
                f"已随机摆放：杯子 ({pick[0] * 100:.1f}, {pick[1] * 100:.1f}) cm，"
                f"托盘 ({tray[0] * 100:.1f}, {tray[1] * 100:.1f}) cm"
            )
            return response
        response.message = "未找到可达的随机摆放位置，请重试"
        return response

    def _scene_geometries(self):
        model = self.sim.model
        geometries = []
        for i in range(model.ngeom):
            name = model.geom(i).name
            if name == "table":
                color = model.geom(i).rgba.tolist()
            elif name.startswith("tray_"):
                color = (0.09, 0.38, 0.68, 1.0) if name == "tray_floor" else (0.19, 0.59, 0.84, 1.0)
            elif name.startswith("cup_"):
                color = (1.0, 0.45, 0.12, 1.0)
            elif name.startswith("receiver_"):
                color = (0.10, 0.60, 1.0, 1.0)
            else:
                continue
            geom_type = model.geom_type[i]
            if geom_type == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.mesh(int(model.geom_dataid[i]))
                vertex_start, vertex_count = int(mesh.vertadr[0]), int(mesh.vertnum[0])
                face_start, face_count = int(mesh.faceadr[0]), int(mesh.facenum[0])
                vertices = model.mesh_vert[vertex_start:vertex_start + vertex_count]
                triangles = model.mesh_face[face_start:face_start + face_count]
                mesh_points = [Point(x=x, y=y, z=z) for x, y, z in vertices[triangles].reshape(-1, 3).tolist()]
                geometries.append((i, color, Marker.TRIANGLE_LIST, mesh_points))
            else:
                shape = Marker.CYLINDER if geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER else Marker.CUBE
                geometries.append((i, color, shape, []))
        return geometries

    def _replay(self, _request, response):
        if self.safety_latched:
            response.message = "已触发软件急停锁止，请先点击「解除软件锁止」"
            return response
        if self.active:
            response.message = "夹取任务正在运行中"
            return response
        if self.runner:
            try:
                self.runner.start(self.positions)
            except RuntimeError as exc:
                response.message = str(exc)
                return response
            self.auto_pending = False
            response.success = True
            response.message = "已启动夹取任务，正在检查回正与规划路径"
            return response
        self.sim.reset()
        self.last_phase = ""
        self.active = True
        response.success = True
        response.message = "Reset the simulated cup and started a new transfer"
        return response

    def _locate_head(self, _request, response):
        if self.safety_latched:
            response.message = "已触发软件急停锁止，请先点击「解除软件锁止」"
            return response
        if self._scene_busy():
            response.message = "机械臂正在运行中，请稍候"
            return response
        try:
            self.runner.start(self.positions, locate_head=True)
        except RuntimeError as exc:
            response.message = str(exc)
            return response
        self.auto_pending = False
        response.success = True
        response.message = "已启动腕部头部 3D 识别（正在移动至观测位并锁定嘴部位置）"
        return response

    def _serve_to_mouth(self, _request, response):
        if self.safety_latched:
            response.message = "已触发软件急停锁止，请先点击「解除软件锁止」"
            return response
        if self._scene_busy():
            response.message = "夹取任务正在运行中"
            return response
        mx, my, mz = self.mouth_xyz
        try:
            self.runner.start(
                self.positions,
                serve_mouth_xyz=(mx, my, mz),
                mouth_safety_dist_m=float(self.mouth_safety_dist_m),
            )
        except RuntimeError as exc:
            response.message = str(exc)
            return response
        self.auto_pending = False
        response.success = True
        response.message = (
            f"已启动送杯到嘴边（嘴部 ({mx * 100:.0f}, {my * 100:.0f}, {mz * 100:.0f}) cm，"
            f"近脸安全距 {self.mouth_safety_dist_m * 100:.0f} cm）"
        )
        return response

    def _retract_from_mouth(self, _request, response):
        if self.safety_latched:
            response.message = "已触发软件急停锁止，请先点击「解除软件锁止」"
            return response
        if self._scene_busy():
            response.message = "机械臂正在运行中，请稍候"
            return response
        try:
            self.runner.start(self.positions, retract_mouth=True)
        except RuntimeError as exc:
            response.message = str(exc)
            return response
        self.auto_pending = False
        response.success = True
        response.message = "已启动安全缩回（近脸低速后撤并放回桌面）"
        return response

    def _pour(self, response, direction):
        if self.safety_latched:
            response.message = "已触发软件急停锁止，请先点击「解除软件锁止」"
            return response
        if self._scene_busy():
            response.message = "机械臂正在运行中，请稍候"
            return response
        label = f"倒水 {direction[0]} → {direction[1]}"
        try:
            self.runner.start(self.positions, pour_direction=direction, task_label=label)
        except RuntimeError as exc:
            response.message = str(exc)
            return response
        self.auto_pending = False
        response.success = True
        response.message = f"已启动：{label}"
        return response

    def _on_primitive_command(self, msg: String):
        req_id = ""
        try:
            payload = json.loads(msg.data)
            if not isinstance(payload, dict):
                raise ValueError("原子动作指令必须为 JSON 对象")
            req_id = str(payload.get("request_id", ""))
            if self.runner is None:
                raise RuntimeError("当前未启用 MoveIt 规划器，无法执行原子动作")
            self.runner.start(self.positions, primitive_spec=payload)
            self.auto_pending = False
            self.primitive_result_pub.publish(String(data=json.dumps({
                "request_id": req_id,
                "accepted": True,
                "op": payload.get("op", ""),
                "message": f"已启动原子动作: {payload.get('label', payload.get('op', ''))}",
            }, ensure_ascii=False)))
        except Exception as exc:
            self.primitive_result_pub.publish(String(data=json.dumps({
                "request_id": req_id,
                "accepted": False,
                "message": str(exc),
            }, ensure_ascii=False)))

    def _safety_stop(self, _request, response):
        if self.runner:
            with self.runner.lock:
                self.runner.stop.set()
                still_holding_hw = bool(
                    self.runner.execute
                    and self.runner.mouth_context is not None
                    and self.runner.arm_state is not None
                    and float(self.runner.arm_state[2]) < 0.038
                )
                if not still_holding_hw:
                    self.runner.mouth_context = None
                    self.sim.holding_at_mouth = False
                self._latch_stop()
        else:
            self._latch_stop()
        response.success = True
        response.message = "仿真已停止并锁止"
        return self._forward_stop(response)

    def _move_relative(self, response, sign_x, sign_y, label):
        if self.safety_latched:
            response.message = "已触发软件急停锁止，请先点击「解除软件锁止」"
            return response
        if self.active:
            response.message = "夹取任务正在运行中"
            return response
        step = float(self.move_step_m)
        delta = (sign_x * step, sign_y * step)
        try:
            self.runner.start(
                self.positions,
                relative_delta=delta,
                task_label=f"{label} {step * 100:.0f} cm",
            )
        except RuntimeError as exc:
            response.message = str(exc)
            return response
        self.auto_pending = False
        response.success = True
        response.message = f"已启动：{label} {step * 100:.1f} cm"
        return response

    def _move_to_target(self, _request, response):
        if self.safety_latched:
            response.message = "已触发软件急停锁止，请先点击「解除软件锁止」"
            return response
        if self.active:
            response.message = "夹取任务正在运行中"
            return response
        tx, ty = self.target_xy
        try:
            self.runner.start(
                self.positions,
                target_xy=(tx, ty),
                task_label=f"移至目标 ({tx * 100:.0f}, {ty * 100:.0f}) cm",
            )
        except RuntimeError as exc:
            response.message = str(exc)
            return response
        self.auto_pending = False
        response.success = True
        response.message = f"已启动：将杯子移至 ({tx * 100:.1f}, {ty * 100:.1f}) cm"
        return response

    def _home(self, _request, response):
        returning_cup = bool(self.runner and self.runner.mouth_context is not None)
        try:
            self.runner.start(self.positions, home_only=True)
        except RuntimeError as exc:
            response.message = str(exc)
            return response
        self.auto_pending = False
        response.success = True
        response.message = "正在安全缩回并将杯子放回原位后归位" if returning_cup else "正在检查归位路径"
        return response

    def _latch_stop(self):
        self.active = False
        self.safety_latched = True
        self.auto_pending = False

    def _forward_stop(self, response):
        client = self.hardware_stop_client
        if client is None:
            return response
        if not client.service_is_ready():
            response.success = False
            response.message += "；真机停止接口离线"
            return response
        try:
            hardware = client.call(Trigger.Request(), timeout_sec=1.5)
            response.success = hardware is not None and hardware.success
            if response.success:
                response.message += "；真机控制器确认软件停止"
            else:
                response.message += "；真机停止未确认"
        except Exception as exc:
            self.get_logger().warning(f"Hardware stop was not confirmed: {exc}")
            response.success = False
            response.message += "；真机停止未确认"
        return response

    def _safety_release(self, _request, response):
        if self.runner and self.runner.execute:
            if self.runner.thread and self.runner.thread.is_alive():
                response.message = "任务尚未停止"
                return response
            state = self.runner.controller_state()
            if state == "SAFETY_STOPPED":
                try:
                    hardware = self.runner.release.call(Trigger.Request(), timeout_sec=1.5)
                except Exception:
                    hardware = None
                if hardware is None or not hardware.success:
                    response.message = hardware.message if hardware is not None else "真机未确认解除锁止"
                    return response
            elif state != "IDLE":
                response.message = f"真机状态为 {state}，无法解除锁止"
                return response
        self.safety_latched = False
        if self.runner:
            self.runner.message = ""
            self.runner.error_reason = ""
        response.success = True
        response.message = "软件锁止已解除，机械臂保持当前位置"
        return response

    def _set_power(self, response, *, enable):
        runner = self.runner
        with runner.lock:
            if self.safety_latched or runner.controller_state() != "IDLE":
                response.message = "电机切换需要真机在线、空闲且已解除软件锁止"
                return response
            if self.active or (runner.thread and runner.thread.is_alive()):
                response.message = "请等待当前任务结束"
                return response
            client = runner.enable if enable else runner.disable
            if not client.service_is_ready():
                response.message = "真机电机使能接口离线"
                return response
            self.auto_pending = False
            self.power_transition = True
        try:
            reply = client.call(Trigger.Request(), timeout_sec=5.0)
            if reply is None:
                response.message = "未收到真机确认，请检查电机状态"
            elif reply.success:
                response.success = True
                response.message = "真机驱动已确认使能" if enable else "真机驱动已确认失能"
            else:
                response.message = reply.message
        except Exception as exc:
            response.message = f"未收到真机确认：{exc}"
        finally:
            with runner.lock:
                self.power_transition = False
        return response

    @staticmethod
    def _marker(stamp, index, shape):
        marker = Marker()
        marker.header.frame_id = "base_link"
        marker.header.stamp = stamp
        marker.ns = "cup_transfer"
        marker.id = index
        marker.type = shape
        marker.pose.orientation.w = 1.0
        return marker

    def _markers(self, stamp, observed):
        model, data = self.sim.model, self.sim.data
        has_pair_topic = bool(self.runner and self.runner.cup_pair_topic and not self.active)
        pair_status = self.runner.live_pair_status() if has_pair_topic else None
        pair_mode = bool(
            has_pair_topic
            and (
                not self.runner.vision_topic
                or (pair_status and (pair_status.get("ready") or pair_status.get("locked")))
            )
        )
        markers = []
        for geom_id, color, shape, mesh_points in self.geometry:
            marker = self._marker(stamp, geom_id, shape)
            x, y, z = map(float, data.geom_xpos[geom_id])
            label = model.geom(geom_id).name.split("_", 1)[0]
            if pair_mode and label in ("cup", "tray", "receiver"):
                marker.action = Marker.DELETE
                markers.append(marker)
                continue
            if observed is not None and label in ("cup", "tray"):
                if label not in observed:
                    marker.action = Marker.DELETE
                    markers.append(marker)
                    continue
                body_x, body_y = data.body(label).xpos[:2]
                x += float(observed[label][0] - body_x)
                y += float(observed[label][1] - body_y)
            marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = x, y, z
            marker.pose.orientation.x, marker.pose.orientation.y, marker.pose.orientation.z, marker.pose.orientation.w = (
                Rotation.from_matrix(data.geom_xmat[geom_id].reshape(3, 3)).as_quat().tolist()
            )
            if shape == Marker.TRIANGLE_LIST:
                marker.points = mesh_points
                marker.scale.x = marker.scale.y = marker.scale.z = 1.0
            else:
                x, y, z = map(float, model.geom_size[geom_id] * 2)
                marker.scale.x, marker.scale.y, marker.scale.z = (x, x, y) if shape == Marker.CYLINDER else (x, y, z)
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = color
            markers.append(marker)

        ring = self._marker(stamp, model.ngeom, Marker.LINE_STRIP)
        ring.scale.x = 0.0025
        ring.color.r, ring.color.g, ring.color.b, ring.color.a = (1.0, 0.65, 0.28, 1.0)
        cup = None if pair_mode else (self.sim.pick if observed is None else observed.get("cup"))
        if cup is None:
            ring.action = Marker.DELETE
        else:
            for i in range(41):
                angle = math.tau * i / 40
                radius = CUP_RIM_RADIUS + 0.012
                ring.points.append(Point(x=float(cup[0]) + radius * math.cos(angle),
                                         y=float(cup[1]) + radius * math.sin(angle), z=0.001))
        markers.append(ring)

        trim = self._marker(stamp, model.ngeom + 1, Marker.LINE_STRIP)
        trim.scale.x = 0.008
        trim.color.r, trim.color.g, trim.color.b, trim.color.a = (0.11, 0.14, 0.18, 1.0)
        table = model.geom("table")
        half_x, half_y, half_z = table.size
        table_x, table_y, table_z = data.geom_xpos[table.id]
        for a, b in ((-1, -1), (-1, 1), (1, 1), (1, -1), (-1, -1)):
            trim.points.append(Point(
                x=float(table_x + a * (half_x - trim.scale.x / 2)),
                y=float(table_y + b * (half_y - trim.scale.x / 2)),
                z=float(table_z + half_z + 0.001),
            ))
        markers.append(trim)

        target_ring = self._marker(stamp, model.ngeom + 2, Marker.LINE_STRIP)
        target_ring.scale.x = 0.003
        target_ring.color.r, target_ring.color.g, target_ring.color.b, target_ring.color.a = (0.18, 0.85, 0.38, 1.0)
        tx, ty = self.target_xy
        for i in range(41):
            angle = math.tau * i / 40
            radius = CUP_RIM_RADIUS + 0.010
            target_ring.points.append(Point(x=float(tx) + radius * math.cos(angle),
                                            y=float(ty) + radius * math.sin(angle), z=0.002))
        markers.append(target_ring)

        # Dummy human head & face landmarks (facing -X toward the robot arm) + near-face safety cue.
        mx, my, mz = self.mouth_xyz
        base_id = model.ngeom + 10

        def add_body_marker(offset_id, shape, pos, scale, rgba):
            m = self._marker(stamp, base_id + offset_id, shape)
            m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, pos)
            m.scale.x, m.scale.y, m.scale.z = map(float, scale)
            m.color.r, m.color.g, m.color.b, m.color.a = map(float, rgba)
            markers.append(m)

        # Head ellipsoid
        add_body_marker(0, Marker.SPHERE, (mx + 0.095, my, mz + 0.040), (0.175, 0.150, 0.205), (0.91, 0.78, 0.66, 0.94))
        # Neck & shoulders
        neck_h = max(0.08, mz - 0.12)
        add_body_marker(1, Marker.CYLINDER, (mx + 0.105, my, mz - 0.085), (0.082, 0.082, 0.115), (0.86, 0.73, 0.61, 0.92))
        add_body_marker(2, Marker.CYLINDER, (mx + 0.115, my, max(0.03, mz - 0.185)), (0.12, 0.28, max(0.08, neck_h)), (0.25, 0.36, 0.50, 0.88))
        # Left & right eyes facing -X
        add_body_marker(3, Marker.SPHERE, (mx + 0.016, my - 0.032, mz + 0.068), (0.018, 0.020, 0.016), (0.12, 0.14, 0.18, 1.0))
        add_body_marker(4, Marker.SPHERE, (mx + 0.016, my + 0.032, mz + 0.068), (0.018, 0.020, 0.016), (0.12, 0.14, 0.18, 1.0))
        # Nose
        add_body_marker(5, Marker.SPHERE, (mx + 0.004, my, mz + 0.036), (0.024, 0.022, 0.028), (0.88, 0.72, 0.59, 1.0))
        # Mouth target (red/coral)
        add_body_marker(6, Marker.CUBE, (mx, my, mz), (0.014, 0.044, 0.014), (0.88, 0.24, 0.28, 1.0))
        # Cup-stop safety ring in front of mouth at mouth_safety_dist_m
        stop_ring = self._marker(stamp, base_id + 7, Marker.LINE_STRIP)
        stop_ring.scale.x = 0.003
        stop_ring.color.r, stop_ring.color.g, stop_ring.color.b, stop_ring.color.a = (0.15, 0.82, 0.95, 0.95)
        stop_x = mx - float(self.mouth_safety_dist_m)
        stop_z = mz - 0.015
        for i in range(37):
            angle = math.tau * i / 36
            stop_ring.points.append(Point(
                x=float(stop_x + CUP_RIM_RADIUS * math.cos(angle)),
                y=float(my + CUP_RIM_RADIUS * math.sin(angle)),
                z=float(stop_z),
            ))
        markers.append(stop_ring)
        # Safety-distance indicator bar from mouth to cup-stop rim
        bar = self._marker(stamp, base_id + 8, Marker.LINE_STRIP)
        bar.scale.x = 0.003
        bar.color.r, bar.color.g, bar.color.b, bar.color.a = (0.15, 0.82, 0.95, 0.85)
        bar.points.append(Point(x=float(mx), y=float(my), z=float(mz)))
        bar.points.append(Point(x=float(stop_x + CUP_RIM_RADIUS), y=float(my), z=float(stop_z)))
        markers.append(bar)

        pair_base_id = base_id + 20
        for idx, (cid, rgba) in enumerate((("A", (0.09, 0.78, 0.49, 0.92)), ("B", (0.10, 0.60, 1.0, 0.92)))):
            xy = pair_status.get(f"{cid}_xy_m") if (pair_mode and pair_status) else None
            cyl = self._marker(stamp, pair_base_id + idx * 2, Marker.CYLINDER)
            lbl = self._marker(stamp, pair_base_id + idx * 2 + 1, Marker.TEXT_VIEW_FACING)
            if xy is None:
                cyl.action = Marker.DELETE
                lbl.action = Marker.DELETE
            else:
                cyl.pose.position.x, cyl.pose.position.y, cyl.pose.position.z = float(xy[0]), float(xy[1]), CUP_HEIGHT / 2.0
                cyl.scale.x = cyl.scale.y = CUP_RIM_RADIUS * 2.0
                cyl.scale.z = CUP_HEIGHT
                cyl.color.r, cyl.color.g, cyl.color.b, cyl.color.a = rgba
                lbl.pose.position.x, lbl.pose.position.y, lbl.pose.position.z = float(xy[0]), float(xy[1]), CUP_HEIGHT + 0.045
                lbl.scale.z = 0.036
                lbl.color.r, lbl.color.g, lbl.color.b, lbl.color.a = rgba
                lbl.text = cid
            markers.extend((cyl, lbl))

        return MarkerArray(markers=markers)

    def _tick(self):
        if self.runner:
            with self.runner.lock:
                self._update()
        else:
            self._update()

    def _update(self):
        if self.auto_pending and self.runner.ready_for_auto_start():
            self._replay(None, Trigger.Response())
        if self.active:
            for _ in range(self.steps_per_frame):
                if self.runner and self.runner.execute and self.runner.segment != self.sim.phase_index:
                    break
                self.sim.step()
            if self.sim.result:
                self.active = False
                cup = self.sim.data.body("cup").xpos.round(4).tolist()
                self.get_logger().info(f"{self.sim.result}. Cup XYZ {cup} m.")

        observed = (
            self.runner.locked_objects
            if self.runner and self.runner.locked_objects is not None
            else (self.runner.visible_objects() if self.runner and self.runner.vision_topic and not self.active else None)
        )
        phase = self.sim.phase if self.active or self.sim.result else "就绪，等待启动"
        if observed is not None:
            pair_info = (
                self.runner.live_pair_status()
                if self.runner and self.runner.cup_pair_topic and not self.active
                else None
            )
            if pair_info and pair_info.get("four_tag_ready") and "tray" not in observed:
                phase = "顶视已稳定定位 A/B 双杯（4 标记就绪，可倒水）"
            else:
                missing = [name for label, name in (("cup", "杯子"), ("tray", "托盘")) if label not in observed]
                phase = "等待相机识别：" + "、".join(missing) if missing else "相机已定位杯子和托盘"
        elif self.runner and self.runner.cup_pair_topic and not self.active:
            pair_info = self.runner.live_pair_status()
            if pair_info.get("four_tag_ready"):
                phase = "顶视已稳定定位 A/B 杯（4 标记就绪）"
            elif pair_info.get("ready"):
                phase = f"双杯已定位（当前 {pair_info.get('marker_count', 0)} 个标记，等待 4 标记稳定）"
            else:
                phase = "等待顶视相机识别 A、B 两个杯子"
        if self.runner:
            phase = self.runner.stage or phase
            if not self.active and self.runner.message:
                phase = self.runner.message
        hardware_mode = bool(self.runner and self.runner.execute)
        driver_status = self.runner.controller_status() if hardware_mode else None
        controller = driver_status.state_machine if driver_status is not None else ("OFFLINE" if hardware_mode else None)
        locked = self.safety_latched or controller in ("SAFETY_STOPPED", "SAFETY_FAULT", "SAFETY_HOMING")
        message = self.runner.message if self.runner else ""
        if locked:
            phase = "软件锁止 · " + message if message else "软件锁止"
        elif controller == "OFFLINE":
            phase = "等待真机控制器反馈"
        if phase != self.last_phase:
            self.get_logger().info(phase)
            self.last_phase = phase
        stamp = self.get_clock().now().to_msg()
        data = self.sim.data
        if hardware_mode and not self.active and self.runner.arm_state is not None:
            _, live_arm, live_jaw = self.runner.arm_state
            data.qpos[self.sim.arm_qpos] = live_arm
            data.qpos[self.sim.finger_qpos] = (live_jaw, -live_jaw)
            mujoco.mj_fwdPosition(self.sim.model, data)
        joints = JointState(
            header=Header(stamp=stamp),
            name=list(ARM_JOINTS + FINGERS),
            position=data.qpos[self.sim.arm_qpos + self.sim.finger_qpos].tolist(),
            velocity=data.qvel[self.sim.arm_dofs + self.sim.finger_dofs].tolist(),
        )
        self.joints_pub.publish(joints)
        if self.runner:
            self.runner.publish_planning_state(joints)
        now_mono = time.monotonic()
        marker_period = 0.05 if self.active else 0.10
        if self._scene_dirty or (now_mono - self._last_markers_pub_t) >= marker_period:
            self.markers_pub.publish(self._markers(stamp, observed))
            self._last_markers_pub_t = now_mono
        holding_at_mouth = bool(
            self.runner
            and self.runner.mouth_context is not None
            and not (self.runner.thread and self.runner.thread.is_alive())
        )
        busy_now = (
            (self.active and not holding_at_mouth)
            or self.power_transition
            or (self.runner and bool(self.runner.stage))
            or controller not in (None, "IDLE")
        )
        state_machine = controller if controller in ("SAFETY_FAULT", "SAFETY_HOMING", "OFFLINE") else (
            "SAFETY_STOPPED" if locked else ("RUNNING" if busy_now else "IDLE"))
        self.arm_status_pub.publish(ArmStatus(
            header=Header(stamp=stamp), mode="hardware" if hardware_mode else "simulation",
            enabled=driver_status.enabled if driver_status is not None else not hardware_mode,
            control_loop_active=driver_status.control_loop_active if driver_status is not None else not hardware_mode,
            error_codes=[phase],
            state_machine=state_machine,
        ))
        error_reason = ""
        if self.runner and getattr(self.runner, "error_reason", ""):
            error_reason = self.runner.error_reason
        elif self.sim.result and not self.sim.result.startswith("Success:"):
            error_reason = self.sim.result
        runner_alive = bool(self.runner and self.runner.thread and self.runner.thread.is_alive())
        completed_seq = int(getattr(self.runner, "completed_seq", 0)) if self.runner else 0
        status_sig = (phase, error_reason, holding_at_mouth, locked, busy_now, runner_alive, completed_seq, state_machine)
        if not self._scene_dirty and status_sig == self._last_status_sig and (now_mono - self._last_status_pub_t) < 0.20:
            return
        self._scene_dirty = False
        self._last_status_sig = status_sig
        self._last_status_pub_t = now_mono
        hold_ctx = self.runner.mouth_context if (self.runner and self.runner.mouth_context) else None
        holding_mode = (
            str(hold_ctx.get("mode", "mouth"))
            if (holding_at_mouth and hold_ctx is not None)
            else ""
        )
        held_xyz_m = None
        if holding_at_mouth and hold_ctx is not None:
            raw_held = hold_ctx.get("held_xyz") or hold_ctx.get("serve_mouth")
            if raw_held is not None:
                held_xyz_m = [round(float(v), 4) for v in raw_held]
        status_payload = {
            "session_id": self.session_id,
            "hardware_mode": bool(hardware_mode),
            "phase": phase,
            "busy": bool(busy_now or runner_alive),
            "state_machine": state_machine,
            "completed_seq": completed_seq,
            "result": self.sim.result,
            "workflow_message": self.runner.message if self.runner else "",
            "error_reason": error_reason,
            "planner": "MoveIt 2 / OMPL / RRTConnect" if self.runner else "local simulation",
            "cup_xyz_m": (data.body("cup").xpos.tolist() if observed is None else
                          [*observed["cup"], 0.0] if "cup" in observed else None),
            "cup_target_xy_m": [float(self.positions[0][0]), float(self.positions[0][1])],
            "tray_target_xy_m": [float(self.positions[1][0]), float(self.positions[1][1])],
            "cup_a_xy_m": [float(self.positions[0][0]), float(self.positions[0][1])],
            "cup_b_xy_m": [float(self.positions[1][0]), float(self.positions[1][1])],
            "place_target_xy_m": [float(self.target_xy[0]), float(self.target_xy[1])],
            "move_step_m": float(self.move_step_m),
            "mouth_xyz_m": [float(v) for v in self.mouth_xyz],
            "mouth_safety_distance_m": float(self.mouth_safety_dist_m),
            "holding_at_mouth": holding_at_mouth,
            "holding_cup": holding_at_mouth,
            "holding_mode": holding_mode,
            "held_cup_id": str(hold_ctx.get("cup_id", "cup")) if (holding_at_mouth and hold_ctx) else "",
            "held_xyz_m": held_xyz_m,
            "scene_editable": bool(self.scene_editable),
            "peak_cup_base_z_m": self.sim.peak_lift,
            "safety_latched": locked,
            "hardware_stop_available": bool(self.hardware_stop_client and self.hardware_stop_client.service_is_ready()),
        }
        if self.runner is not None:
            if busy_now and self.runner._recommend_cache is not None:
                rec = self.runner._recommend_cache[1]
            else:
                rec_pick = (observed.get("cup") if observed is not None else self.positions[0])
                rec_tray = (
                    (observed.get("tray") or self.runner.last_tray_xy() or self.positions[1])
                    if observed is not None else self.positions[1]
                )
                rec = self.runner.recommend_angle(rec_pick, rec_tray)
            manual_pitch = float(self.runner.grasp_pitch_deg)
            status_payload.update({
                "grasp_pitch_mode": "manual" if manual_pitch > 0.0 else "auto",
                "grasp_pitch_deg": manual_pitch,
                "recommended_pitch_deg": rec.pitch_deg,
                "recommended_strategy": rec.strategy,
                "recommended_reason": rec.reason,
                "effective_pitch_deg": manual_pitch if manual_pitch > 0.0 else rec.pitch_deg,
                "grasp_z_offset_m": float(self.runner.grasp_z_offset_m),
                "place_z_offset_m": float(self.runner.place_z_offset_m),
                "grasp_radial_offset_m": float(self.runner.grasp_radial_offset_m),
                "grasp_close_margin_m": float(self.runner.grasp_close_margin_m),
                "motion_speed_scale": float(self.runner.motion_speed_scale),
                "pour_tilt_deg": float(self.runner.pour_tilt_deg),
                "pour_radial_offset_m": float(self.runner.pour_radial_offset_m),
                "ibvs_enabled": self.runner.wrist_ibvs is not None,
                **(
                    {"cup_pair": self.runner.live_pair_status()}
                    if getattr(self.runner, "cup_pair_topic", "") else {}
                ),
                **(
                    self.runner.live_wrist_mouth_status()
                    if hasattr(self.runner, "live_wrist_mouth_status") else {}
                ),
            })
        self.status_pub.publish(String(data=json.dumps(status_payload)))


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    exiting = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: exiting.set())
    node = None
    executor = MultiThreadedExecutor(num_threads=6)
    try:
        node = CupTransferNode()
        executor.add_node(node)
        while rclpy.ok() and not exiting.is_set():
            executor.spin_once(timeout_sec=0.1)
    except (ExternalShutdownException, KeyboardInterrupt):
        pass
    finally:
        if node is not None and node.im_server is not None and rclpy.ok():
            try:
                node.im_server.clear()
                node.im_server.applyChanges()
            except Exception:
                pass
        if node is not None and node.runner is not None:
            runner = node.runner
            with runner.lock:
                is_executing = runner.execute and runner.sent_motion and runner.thread.is_alive()
                runner.stop.set()
                node.active = False
            if is_executing and rclpy.ok():
                client = node.hardware_stop_client
                if client.service_is_ready():
                    stopped = client.call_async(Trigger.Request())
                    executor.spin_until_future_complete(stopped, timeout_sec=1.5)
                    if not stopped.done() or stopped.result() is None or not stopped.result().success:
                        node.get_logger().error("Physical stop was not confirmed during shutdown")
                else:
                    node.get_logger().error("Physical stop interface unavailable during shutdown")
        executor.shutdown()
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
