"""Unified hand gesture + facial action controller for B601 DM assistive cup transfer.

Works identically in simulation and on real hardware by invoking the shared
/cup_transfer/* Trigger services. Uses the user-facing front webcam (auto-selected
to exclude overhead JYU2C and wrist RealSense cameras) and opens the camera lazily
only while gesture or face control is enabled.
"""
from __future__ import annotations

import json
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rebotarm_msgs.msg import ArmStatus
from sensor_msgs.msg import Image
from std_msgs.msg import String
from std_srvs.srv import Trigger

from .assistive_face_classifier import (
    FACE_ACTION_SPECS,
    LIP_PAIRS,
    MOUTH_LEFT,
    MOUTH_RIGHT,
    NOSE_TIP,
    FaceActionDetector,
    FaceDetectorOutput,
    extract_face_metrics,
)
from .assistive_gesture_classifier import (
    GESTURE_SPECS,
    GestureHoldTracker,
    GestureTrackerOutput,
    classify_assistive_gesture,
)
from .camera_selection import find_user_camera
from .latest_frame import LatestFrame


ACTION_SERVICES = {
    "safety_stop": "safety_stop",
    "safety_release": "safety_release",
    "serve_to_mouth": "serve_to_mouth",
    "retract_from_mouth": "retract_from_mouth",
    "move_to_tray": "replay",
    "home": "home",
    "move_forward": "move_forward",
    "move_backward": "move_backward",
    "move_left": "move_left",
    "move_right": "move_right",
}

GESTURE_ASCII = {
    "open_palm": "OPEN_PALM -> STOP",
    "fist": "FIST -> UNLOCK",
    "thumb_up": "THUMB_UP -> DRINK",
    "ok": "OK -> RETRACT",
    "victory": "VICTORY -> TRAY",
    "three_fingers": "THREE -> HOME",
    "point_up": "POINT_UP -> FORWARD",
    "point_down": "POINT_DOWN -> BACK",
    "point_left": "POINT_LEFT -> LEFT",
    "point_right": "POINT_RIGHT -> RIGHT",
    "none": "NONE",
}

ACTION_ASCII = {
    "safety_stop": "SAFETY_STOP",
    "safety_release": "UNLOCK",
    "serve_to_mouth": "SERVE_TO_MOUTH",
    "retract_from_mouth": "RETRACT",
    "move_to_tray": "MOVE_TO_TRAY",
    "home": "HOME",
    "move_forward": "MOVE_FORWARD",
    "move_backward": "MOVE_BACKWARD",
    "move_left": "MOVE_LEFT",
    "move_right": "MOVE_RIGHT",
}


def resolve_vision_action(
    source: str,
    event_name: str,
    *,
    arm_state_machine: str,
    holding_at_mouth: bool,
) -> tuple[str | None, str, str | None]:
    """Map a triggered gesture or face event to (action_key, label_zh, skip_reason)."""
    arm_sm = (arm_state_machine or "").upper()
    is_moving = arm_sm not in ("", "IDLE", "SAFETY_STOPPED", "OFFLINE")

    if source == "gesture":
        spec = GESTURE_SPECS.get(event_name)
        if spec is None:
            return None, "", f"未知手势事件: {event_name}"
        action = spec.action
        if action == "safety_stop":
            if arm_sm == "SAFETY_STOPPED":
                return None, spec.label_zh, "当前已处于急停锁止状态"
            if not is_moving and not holding_at_mouth:
                return None, spec.label_zh, "机械臂当前静止空闲，无需急停（避免举手过渡误锁止）"
            return action, spec.label_zh, None
        if action == "safety_release":
            if arm_sm and arm_sm != "SAFETY_STOPPED":
                return None, spec.label_zh, "当前未处于急停锁止状态"
            return action, spec.label_zh, None
        if arm_sm == "SAFETY_STOPPED":
            return None, spec.label_zh, "当前已急停锁止，请先握拳或点击解除锁止"
        if is_moving:
            return None, spec.label_zh, "机械臂正在运动中（张掌可立即急停）"
        if action == "serve_to_mouth" and holding_at_mouth:
            return None, spec.label_zh, "杯子已在嘴边，请比 OK 或摇头安全缩回"
        if action == "retract_from_mouth" and not holding_at_mouth:
            return None, spec.label_zh, "当前未在嘴边持杯，无需缩回"
        if holding_at_mouth and action not in ("retract_from_mouth", "home"):
            return None, spec.label_zh, "嘴边持杯中，请先安全缩回或归位"
        return action, spec.label_zh, None

    if source == "face":
        spec = FACE_ACTION_SPECS.get(event_name)
        if spec is None:
            return None, "", f"未知面部事件: {event_name}"
        if event_name == "head_shake":
            if is_moving:
                return "safety_stop", "↔️ 摇头紧急停止", None
            if arm_sm == "SAFETY_STOPPED":
                return None, spec.label_zh, "当前已处于急停锁止状态"
            if holding_at_mouth:
                return "retract_from_mouth", "↔️ 摇头安全缩回", None
            return None, spec.label_zh, "当前未在运动或嘴边持杯"
        if arm_sm == "SAFETY_STOPPED":
            return None, spec.label_zh, "当前已急停锁止，请先解除锁止"
        if is_moving:
            return None, spec.label_zh, "机械臂正在运动中（摇头或张掌可急停）"
        if event_name == "mouth_open":
            if holding_at_mouth:
                return None, spec.label_zh, "杯子已在嘴边（摇头或比 OK 可安全缩回）"
            return "serve_to_mouth", spec.label_zh, None
        if event_name == "head_nod":
            if holding_at_mouth:
                return None, spec.label_zh, "嘴边持杯中，摇头或比 OK 可安全缩回"
            return "move_to_tray", spec.label_zh, None

    return None, "", f"未知事件来源: {source}"


def render_hud_frame(
    frame: np.ndarray,
    *,
    gesture_enabled: bool,
    face_enabled: bool,
    gesture_out: GestureTrackerOutput | None,
    face_out: FaceDetectorOutput | None,
    last_banner: str,
    last_banner_ok: bool,
    hand_landmarks_px: list[list[tuple[float, float]]] | None = None,
    face_landmarks_px: list[tuple[float, float]] | None = None,
) -> np.ndarray:
    """Draw crisp ASCII HUD, progress bars, and landmarks onto the mirrored BGR frame."""
    vis = frame.copy()
    h, w = vis.shape[:2]

    # Draw simplified hand skeleton highlights if landmarks supplied
    if hand_landmarks_px:
        for pts in hand_landmarks_px:
            for idx in (4, 8, 12, 16, 20):
                if idx < len(pts):
                    cv2.circle(vis, (int(pts[idx][0]), int(pts[idx][1])), 6, (0, 230, 255), -1)

    # Draw inner mouth & nose anchor points if face landmarks supplied
    if face_landmarks_px and len(face_landmarks_px) > MOUTH_RIGHT:
        lip_color = (0, 140, 255) if (face_out and face_out.mouth_open_progress > 0.0) else (80, 230, 120)
        for u, d in LIP_PAIRS:
            p1 = (int(face_landmarks_px[u][0]), int(face_landmarks_px[u][1]))
            p2 = (int(face_landmarks_px[d][0]), int(face_landmarks_px[d][1]))
            cv2.line(vis, p1, p2, lip_color, 2)
        ml = (int(face_landmarks_px[MOUTH_LEFT][0]), int(face_landmarks_px[MOUTH_LEFT][1]))
        mr = (int(face_landmarks_px[MOUTH_RIGHT][0]), int(face_landmarks_px[MOUTH_RIGHT][1]))
        cv2.line(vis, ml, mr, lip_color, 1)
        nose = (int(face_landmarks_px[NOSE_TIP][0]), int(face_landmarks_px[NOSE_TIP][1]))
        cv2.circle(vis, nose, 5, (255, 220, 40), -1)

    # Top translucent status header
    header_h = 64
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, header_h), (18, 22, 30), -1)
    cv2.addWeighted(overlay, 0.72, vis, 0.28, 0.0, vis)

    g_txt = "GESTURE:ON" if gesture_enabled else "GESTURE:OFF"
    f_txt = "FACE:ON" if face_enabled else "FACE:OFF"
    cv2.putText(
        vis, g_txt, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56,
        (90, 240, 130) if gesture_enabled else (150, 160, 175), 2, cv2.LINE_AA,
    )
    cv2.putText(
        vis, f_txt, (160, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56,
        (90, 210, 255) if face_enabled else (150, 160, 175), 2, cv2.LINE_AA,
    )

    # Live gesture progress bar
    if gesture_enabled and gesture_out is not None and gesture_out.active_gesture != "none":
        g_label = GESTURE_ASCII.get(gesture_out.active_gesture, gesture_out.active_gesture.upper())
        is_stop = gesture_out.active_gesture == "open_palm"
        bar_color = (40, 60, 240) if is_stop else (60, 220, 120)
        cv2.putText(
            vis, f"HAND: {g_label}", (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
            (255, 255, 255), 1, cv2.LINE_AA,
        )
        bx1, by1, bx2, by2 = w - 170, 34, w - 12, 52
        cv2.rectangle(vis, (bx1, by1), (bx2, by2), (70, 78, 92), -1)
        fill_w = int((bx2 - bx1) * max(0.0, min(1.0, gesture_out.progress)))
        cv2.rectangle(vis, (bx1, by1), (bx1 + fill_w, by2), bar_color, -1)
        cv2.rectangle(vis, (bx1, by1), (bx2, by2), (220, 225, 235), 1)
    elif face_enabled and face_out is not None:
        if face_out.face_detected and face_out.metrics is not None:
            m = face_out.metrics
            stat = f"MAR:{m.mar:.2f} YAW:{face_out.yaw_delta:+.2f} PIT:{face_out.pitch_delta:+.2f}"
            cv2.putText(
                vis, stat, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (215, 235, 255), 1, cv2.LINE_AA,
            )
            if face_out.mouth_open_progress > 0.0:
                bx1, by1, bx2, by2 = w - 170, 34, w - 12, 52
                cv2.rectangle(vis, (bx1, by1), (bx2, by2), (70, 78, 92), -1)
                fill_w = int((bx2 - bx1) * max(0.0, min(1.0, face_out.mouth_open_progress)))
                cv2.rectangle(vis, (bx1, by1), (bx1 + fill_w, by2), (0, 170, 255), -1)
                cv2.rectangle(vis, (bx1, by1), (bx2, by2), (220, 225, 235), 1)
        else:
            cv2.putText(
                vis, "FACE: NO FACE DETECTED", (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.50,
                (170, 180, 195), 1, cv2.LINE_AA,
            )

    # Bottom banner with last triggered action
    if last_banner:
        bar_h = 30
        ov2 = vis.copy()
        bg = (30, 95, 48) if last_banner_ok else (36, 48, 128)
        cv2.rectangle(ov2, (0, h - bar_h), (w, h), bg, -1)
        cv2.addWeighted(ov2, 0.80, vis, 0.20, 0.0, vis)
        cv2.putText(
            vis, last_banner[:64], (10, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.50,
            (255, 255, 255), 1, cv2.LINE_AA,
        )

    return vis


class AssistiveVisionNode(Node):
    def __init__(self):
        super().__init__("assistive_vision")
        self.declare_parameter("cup_namespace", "cup_transfer")
        self.declare_parameter("camera_device", "")
        self.declare_parameter("frame_width", 640)
        self.declare_parameter("frame_height", 480)
        self.declare_parameter("camera_fps", 30)
        self.declare_parameter("rate_hz", 20.0)
        self.declare_parameter("start_gesture_enabled", False)
        self.declare_parameter("start_face_enabled", False)
        self.declare_parameter("gesture_hold_scale", 1.0)
        self.declare_parameter("mouth_open_threshold", 0.40)
        self.declare_parameter("mouth_hold_sec", 0.85)
        self.declare_parameter("hand_model_complexity", 0)

        self.ns = "/" + str(self.get_parameter("cup_namespace").value).strip("/")
        self.camera_device_param = str(self.get_parameter("camera_device").value).strip()
        self.frame_width = int(self.get_parameter("frame_width").value)
        self.frame_height = int(self.get_parameter("frame_height").value)
        self.camera_fps = int(self.get_parameter("camera_fps").value)
        self.rate_hz = max(5.0, min(30.0, float(self.get_parameter("rate_hz").value)))
        self.hand_model_complexity = int(self.get_parameter("hand_model_complexity").value)

        self.cb = ReentrantCallbackGroup()
        self.lock = threading.RLock()

        self.gesture_enabled = False
        self.face_enabled = False
        self.camera_ready = False
        self.active_camera_device = ""
        self.current_gesture = "none"
        self.current_gesture_zh = ""
        self.gesture_progress = 0.0
        self.face_detected = False
        self.mouth_open_progress = 0.0
        self.face_hint = ""
        self.last_source = ""
        self.last_event = ""
        self.last_action = ""
        self.last_result = "待机中（点击下方按钮开启前置相机手势或面部控制）"
        self.error = ""
        self._last_banner = ""
        self._last_banner_ok = True
        self._last_banner_until = 0.0

        self.cup_status: dict = {}
        self.arm_state_machine: str = "IDLE"

        self._gesture_tracker = GestureHoldTracker(
            hold_scale=float(self.get_parameter("gesture_hold_scale").value),
        )
        self._face_detector = FaceActionDetector(
            mouth_open_threshold=float(self.get_parameter("mouth_open_threshold").value),
            mouth_hold_sec=float(self.get_parameter("mouth_hold_sec").value),
        )

        self._frames: LatestFrame | None = None
        self._hands_det = None
        self._face_mesh = None
        self._mp_draw = None
        self._mp_hands_conn = None
        self._mp_face_tessel = None
        self._stop_event = threading.Event()
        self._active_event = threading.Event()
        self._worker_lock = threading.Lock()
        self._worker_thread = threading.Thread(target=self._vision_loop, name="assistive-vision", daemon=True)
        self._worker_thread.start()

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        preview_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.state_pub = self.create_publisher(String, f"{self.ns}/vision/state", latched)
        self.image_pub = self.create_publisher(Image, f"{self.ns}/vision/annotated_image", preview_qos)

        self.create_subscription(
            String, f"{self.ns}/status", self._on_cup_status, latched, callback_group=self.cb
        )
        self.create_subscription(
            ArmStatus, f"{self.ns}/arm_status", self._on_arm_status, latched, callback_group=self.cb
        )
        self.create_subscription(
            String, f"{self.ns}/vision/simulate_event", self._on_simulated_event, 10, callback_group=self.cb
        )

        self.service_clients = {
            key: self.create_client(Trigger, f"{self.ns}/{srv}", callback_group=self.cb)
            for key, srv in ACTION_SERVICES.items()
        }

        self.create_service(
            Trigger, f"{self.ns}/vision/toggle_gesture", self._srv_toggle_gesture, callback_group=self.cb
        )
        self.create_service(
            Trigger, f"{self.ns}/vision/toggle_face", self._srv_toggle_face, callback_group=self.cb
        )

        self._publish_state()
        self.create_timer(0.35, self._publish_state, callback_group=self.cb)

        start_g = bool(self.get_parameter("start_gesture_enabled").value)
        start_f = bool(self.get_parameter("start_face_enabled").value)
        if start_g or start_f:
            threading.Thread(target=self._apply_initial_modes, args=(start_g, start_f), daemon=True).start()

    def _apply_initial_modes(self, start_g: bool, start_f: bool):
        if start_g:
            self._set_modes(gesture=True)
        if start_f:
            self._set_modes(face=True)

    def _on_cup_status(self, msg: String):
        try:
            data = json.loads(msg.data)
            if isinstance(data, dict):
                with self.lock:
                    self.cup_status = data
        except Exception:
            pass

    def _on_arm_status(self, msg: ArmStatus):
        with self.lock:
            self.arm_state_machine = str(msg.state_machine or "")

    def _publish_state(self):
        with self.lock:
            payload = {
                "camera_ready": self.camera_ready,
                "camera_device": self.active_camera_device,
                "gesture_enabled": self.gesture_enabled,
                "face_enabled": self.face_enabled,
                "active": self.gesture_enabled or self.face_enabled,
                "current_gesture": self.current_gesture,
                "current_gesture_zh": self.current_gesture_zh,
                "gesture_progress": round(self.gesture_progress, 2),
                "face_detected": self.face_detected,
                "mouth_open_progress": round(self.mouth_open_progress, 2),
                "face_hint": self.face_hint,
                "last_source": self.last_source,
                "last_event": self.last_event,
                "last_action": self.last_action,
                "last_result": self.last_result,
                "error": self.error,
            }
        self.state_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))

    def _open_camera_locked(self) -> tuple[bool, str]:
        if self._frames is not None:
            return True, self.active_camera_device
        source = find_user_camera(self.camera_device_param)
        if source == "":
            return False, "未检测到可用前置摄像头（已排除顶视/腕部相机）"
        cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            cap.release()
            return False, f"无法打开前置摄像头 {source}（可能被占用或无权限）"
        try:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
            cap.set(cv2.CAP_PROP_FPS, self.camera_fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._frames = LatestFrame(cap, lambda: self.get_clock().now().to_msg())
            self.active_camera_device = str(source)
            self.camera_ready = True
            self.get_logger().info(f"[Vision] Front user camera opened: {source}")
            return True, str(source)
        except Exception as exc:
            cap.release()
            return False, f"前置摄像头初始化失败: {exc}"

    def _close_camera_locked(self):
        if self._frames is not None:
            try:
                self._frames.close()
            except Exception:
                pass
            self._frames = None
        self.camera_ready = False
        self.current_gesture = "none"
        self.current_gesture_zh = ""
        self.gesture_progress = 0.0
        self.face_detected = False
        self.mouth_open_progress = 0.0
        self.face_hint = ""

    def _ensure_mediapipe(self, need_hands: bool, need_face: bool):
        if not need_hands and not need_face:
            return
        import mediapipe as mp

        if self._mp_draw is None:
            self._mp_draw = mp.solutions.drawing_utils
            self._mp_hands_conn = mp.solutions.hands.HAND_CONNECTIONS
            self._mp_face_tessel = mp.solutions.face_mesh.FACEMESH_CONTOURS
        if need_hands and self._hands_det is None:
            self._hands_det = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                model_complexity=self.hand_model_complexity,
                min_detection_confidence=0.68,
                min_tracking_confidence=0.55,
            )
            self.get_logger().info("[Vision] MediaPipe Hands initialized.")
        if need_face and self._face_mesh is None:
            self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=0.60,
                min_tracking_confidence=0.55,
            )
            self.get_logger().info("[Vision] MediaPipe FaceMesh initialized.")

    def _set_modes(self, *, gesture: bool | None = None, face: bool | None = None) -> tuple[bool, str]:
        with self._worker_lock:
            with self.lock:
                new_g = self.gesture_enabled if gesture is None else bool(gesture)
                new_f = self.face_enabled if face is None else bool(face)

            want_active = new_g or new_f
            if want_active:
                ok, info = self._open_camera_locked()
                if not ok:
                    with self.lock:
                        self.error = info
                        self.last_result = info
                    self._publish_state()
                    return False, info

            with self.lock:
                if new_g and not self.gesture_enabled:
                    self._gesture_tracker.reset()
                if new_f and not self.face_enabled:
                    self._face_detector.reset()
                self.gesture_enabled = new_g
                self.face_enabled = new_f
                self.error = ""
                if not new_g:
                    self.current_gesture = "none"
                    self.current_gesture_zh = ""
                    self.gesture_progress = 0.0
                if not new_f:
                    self.face_detected = False
                    self.mouth_open_progress = 0.0
                    self.face_hint = ""

                active_modes = []
                if new_g:
                    active_modes.append("手势控制")
                if new_f:
                    active_modes.append("面部控制")
                if active_modes:
                    msg = f"已开启{' + '.join(active_modes)}（前置相机已就绪）"
                else:
                    msg = "已关闭手势与面部控制（前置相机已释放）"
                self.last_result = msg

            if want_active:
                self._active_event.set()
            else:
                self._active_event.clear()
                self._close_camera_locked()

            self._publish_state()
            return True, msg

    def _srv_toggle_gesture(self, _req, res):
        with self.lock:
            target = not self.gesture_enabled
        ok, msg = self._set_modes(gesture=target)
        res.success, res.message = ok, msg
        return res

    def _srv_toggle_face(self, _req, res):
        with self.lock:
            target = not self.face_enabled
        ok, msg = self._set_modes(face=target)
        res.success, res.message = ok, msg
        return res

    def _call_trigger(self, action_key: str) -> tuple[bool, str]:
        cli = self.service_clients.get(action_key)
        if cli is None or not cli.service_is_ready():
            return False, f"控制服务 {action_key} 不可用"
        fut = cli.call_async(Trigger.Request())
        deadline = time.monotonic() + 5.0
        while not fut.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not fut.done() or fut.result() is None:
            return False, f"服务 {action_key} 响应超时"
        r = fut.result()
        return bool(r.success), str(r.message)

    def _dispatch_event(self, source: str, event_name: str):
        with self.lock:
            arm_sm = self.arm_state_machine
            holding_at_mouth = bool(self.cup_status.get("holding_at_mouth", False))

        action_key, label_zh, skip_reason = resolve_vision_action(
            source,
            event_name,
            arm_state_machine=arm_sm,
            holding_at_mouth=holding_at_mouth,
        )

        if skip_reason is not None or action_key is None:
            with self.lock:
                self.last_source = source
                self.last_event = event_name
                self.last_action = label_zh or event_name
                self.last_result = f"已忽略：{skip_reason}"
                self._last_banner = f"SKIP: {event_name.upper()}"
                self._last_banner_ok = False
                self._last_banner_until = time.monotonic() + 2.5
            self.get_logger().info(f"[Vision/{source}] {event_name} ignored: {skip_reason}")
            self._publish_state()
            return

        ok, msg = self._call_trigger(action_key)
        result = f"已执行：{msg}" if ok else f"未执行：{msg}"
        with self.lock:
            self.last_source = source
            self.last_event = event_name
            self.last_action = label_zh
            self.last_result = result
            self._last_banner = f"{'OK' if ok else 'FAIL'}: {ACTION_ASCII.get(action_key, action_key.upper())}"
            self._last_banner_ok = ok
            self._last_banner_until = time.monotonic() + 3.0
        self.get_logger().info(f"[Vision/{source}] {event_name} -> {action_key} ({label_zh}) => {result}")
        self._publish_state()

    def _on_simulated_event(self, msg: String):
        raw = msg.data.strip()
        if not raw:
            return
        if ":" in raw:
            source, event_name = [part.strip().lower() for part in raw.split(":", 1)]
        elif raw.lower() in GESTURE_SPECS:
            source, event_name = "gesture", raw.lower()
        elif raw.lower() in FACE_ACTION_SPECS:
            source, event_name = "face", raw.lower()
        else:
            with self.lock:
                self.last_result = f"无法解析模拟视觉事件: {raw}"
            self._publish_state()
            return
        threading.Thread(target=self._dispatch_event, args=(source, event_name), daemon=True).start()

    def _vision_loop(self):
        period = 1.0 / self.rate_hz
        try:
            while not self._stop_event.is_set():
                if not self._active_event.wait(timeout=0.2):
                    continue
                if self._stop_event.is_set():
                    break
                t0 = time.monotonic()
                with self.lock:
                    g_on = self.gesture_enabled
                    f_on = self.face_enabled
                    frames = self._frames
                if not (g_on or f_on) or frames is None:
                    time.sleep(0.02)
                    continue

                try:
                    self._ensure_mediapipe(g_on, f_on)
                except Exception as exc:
                    with self.lock:
                        self.gesture_enabled = False
                        self.face_enabled = False
                        self.error = f"MediaPipe 初始化失败: {exc}"
                        self.last_result = self.error
                    self.get_logger().error(self.error)
                    self._active_event.clear()
                    self._close_camera_locked()
                    self._publish_state()
                    continue

                item = frames.take()
                if item is None:
                    time.sleep(0.015)
                    continue

                frame, stamp = item
                frame = cv2.flip(frame, 1)  # Mirrored natural view
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                now = time.monotonic()

                gesture_out: GestureTrackerOutput | None = None
                face_out: FaceDetectorOutput | None = None
                hand_lms_px: list[list[tuple[float, float]]] = []
                face_lms_px: list[tuple[float, float]] | None = None
                need_image = self.image_pub.get_subscription_count() > 0

                # 1. Hand gesture detection
                if g_on and self._hands_det is not None:
                    h_res = self._hands_det.process(rgb)
                    if h_res.multi_hand_landmarks:
                        for hl in h_res.multi_hand_landmarks:
                            if need_image and self._mp_draw is not None:
                                self._mp_draw.draw_landmarks(frame, hl, self._mp_hands_conn)
                            hand_lms_px.append([(lm.x * w, lm.y * h) for lm in hl.landmark])
                    raw_g = classify_assistive_gesture(hand_lms_px)
                    gesture_out = self._gesture_tracker.update(raw_g, now)
                    with self.lock:
                        self.current_gesture = gesture_out.active_gesture
                        spec = GESTURE_SPECS.get(gesture_out.active_gesture)
                        self.current_gesture_zh = spec.label_zh if spec else ""
                        self.gesture_progress = gesture_out.progress
                    if gesture_out.triggered_spec is not None:
                        threading.Thread(
                            target=self._dispatch_event,
                            args=("gesture", gesture_out.triggered_spec.name),
                            daemon=True,
                        ).start()

                # 2. Facial action detection
                if f_on and self._face_mesh is not None:
                    f_res = self._face_mesh.process(rgb)
                    metrics = None
                    if f_res.multi_face_landmarks:
                        fl = f_res.multi_face_landmarks[0]
                        if need_image and self._mp_draw is not None:
                            self._mp_draw.draw_landmarks(
                                frame,
                                fl,
                                self._mp_face_tessel,
                                landmark_drawing_spec=None,
                            )
                        face_lms_px = [(lm.x * w, lm.y * h) for lm in fl.landmark]
                        metrics = extract_face_metrics(face_lms_px)
                    face_out = self._face_detector.update(metrics, now)
                    with self.lock:
                        self.face_detected = face_out.face_detected
                        self.mouth_open_progress = face_out.mouth_open_progress
                        self.face_hint = face_out.active_hint
                    if face_out.triggered_spec is not None:
                        threading.Thread(
                            target=self._dispatch_event,
                            args=("face", face_out.triggered_spec.name),
                            daemon=True,
                        ).start()

                # 3. Publish annotated image for RViz CameraPanel
                if need_image:
                    with self.lock:
                        banner = self._last_banner if now <= self._last_banner_until else ""
                        banner_ok = self._last_banner_ok
                    vis = render_hud_frame(
                        frame,
                        gesture_enabled=g_on,
                        face_enabled=f_on,
                        gesture_out=gesture_out,
                        face_out=face_out,
                        last_banner=banner,
                        last_banner_ok=banner_ok,
                        hand_landmarks_px=hand_lms_px,
                        face_landmarks_px=face_lms_px,
                    )
                    pub_vis = vis
                    ph, pw = pub_vis.shape[:2]
                    if pw > 400:
                        scale = 400.0 / pw
                        pub_vis = cv2.resize(pub_vis, (400, max(1, round(ph * scale))), interpolation=cv2.INTER_AREA)
                    img_msg = Image()
                    img_msg.header.stamp = stamp
                    img_msg.header.frame_id = "user_camera"
                    img_msg.height, img_msg.width = pub_vis.shape[:2]
                    img_msg.encoding = "bgr8"
                    img_msg.step = img_msg.width * 3
                    img_msg.data = pub_vis.tobytes()
                    self.image_pub.publish(img_msg)

                dt = time.monotonic() - t0
                if dt < period:
                    time.sleep(period - dt)
        finally:
            for det in (self._hands_det, self._face_mesh):
                if det is not None:
                    try:
                        det.close()
                    except Exception:
                        pass
            self._hands_det = None
            self._face_mesh = None

    def destroy_node(self):
        self._stop_event.set()
        self._active_event.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
        self._close_camera_locked()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = AssistiveVisionNode()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
