#!/usr/bin/env python3
"""Stdio JSON-lines ROS 2 bridge for rebotarm-assistive controls, parameters, and camera feeds."""
from __future__ import annotations

import base64
import json
import math
import signal
import sys
import threading
import time

import cv2
import numpy as np
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rebotarm_msgs.msg import ArmStatus
from sensor_msgs.msg import Image
from std_msgs.msg import String
from std_srvs.srv import Trigger


ALLOWED_ACTIONS = {
    'replay': ('/cup_transfer/replay', 12.0),
    'home': ('/cup_transfer/home', 12.0),
    'safety_stop': ('/cup_transfer/safety_stop', 8.0),
    'safety_release': ('/cup_transfer/safety_release', 8.0),
    'enable': ('/cup_transfer/enable', 12.0),
    'disable': ('/cup_transfer/disable', 12.0),
    'move_forward': ('/cup_transfer/move_forward', 12.0),
    'move_backward': ('/cup_transfer/move_backward', 12.0),
    'move_left': ('/cup_transfer/move_left', 12.0),
    'move_right': ('/cup_transfer/move_right', 12.0),
    'move_to_target': ('/cup_transfer/move_to_target', 12.0),
    'locate_head': ('/cup_transfer/locate_head', 15.0),
    'serve_to_mouth': ('/cup_transfer/serve_to_mouth', 12.0),
    'retract_from_mouth': ('/cup_transfer/retract_from_mouth', 12.0),
    'pour_ab': ('/cup_transfer/pour_ab', 12.0),
    'pour_ba': ('/cup_transfer/pour_ba', 12.0),
    'randomize_scene': ('/cup_transfer/randomize_scene', 8.0),
    'switch_simulation': ('/cup_transfer/switch_simulation', 20.0),
    'connect_hardware_dual': ('/cup_transfer/connect_hardware_dual', 28.0),
    'connect_hardware_overhead': ('/cup_transfer/connect_hardware_overhead', 28.0),
    'voice_listen': ('/cup_transfer/voice/listen', 10.0),
    'voice_listen_llm': ('/cup_transfer/voice/listen_llm', 10.0),
    'voice_toggle_continuous': ('/cup_transfer/voice/toggle_continuous', 10.0),
    'vision_toggle_gesture': ('/cup_transfer/vision/toggle_gesture', 10.0),
    'vision_toggle_face': ('/cup_transfer/vision/toggle_face', 10.0),
    'llm_cancel': ('/cup_transfer/llm/cancel', 8.0),
    'llm_confirm': ('/cup_transfer/llm/confirm', 8.0),
}

DOUBLE_PARAM_LIMITS = {
    'grasp_pitch_deg': (0.0, 75.0),
    'grasp_radial_offset_m': (-0.035, 0.050),
    'grasp_z_offset_m': (-0.050, 0.120),
    'place_z_offset_m': (-0.050, 0.120),
    'grasp_close_margin_m': (0.0, 0.025),
    'motion_speed_scale': (0.5, 2.5),
    'cup_x': (-0.045, 0.465),
    'cup_y': (-0.255, 0.255),
    'tray_x': (-0.010, 0.430),
    'tray_y': (-0.228, 0.228),
    'move_step_m': (0.030, 0.200),
    'target_x': (-0.045, 0.465),
    'target_y': (-0.255, 0.255),
    'mouth_x': (0.250, 1.100),
    'mouth_y': (-0.500, 0.500),
    'mouth_z': (0.150, 0.780),
    'mouth_safety_distance_m': (0.060, 0.180),
    'pour_tilt_deg': (45.0, 105.0),
    'pour_radial_offset_m': (-0.060, 0.060),
}

BOOL_PARAMS = frozenset({'auto_locate_head_before_serve'})

CAMERA_TOPICS = {
    'user': '/cup_transfer/vision/annotated_image',
    'overhead': '/tabletop/annotated_image',
    'wrist': '/wrist/annotated_image',
}


def _decode_json_text(raw: str):
    text = (raw or '').strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        return {'raw': text}


def _image_to_jpeg(msg: Image) -> bytes | None:
    if msg.width == 0 or msg.height == 0 or not msg.data:
        return None
    enc = (msg.encoding or '').lower()
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    h, w, step = int(msg.height), int(msg.width), int(msg.step)
    if enc in ('bgr8', 'rgb8') and step >= w * 3 and raw.size >= h * step:
        arr = raw[: h * step].reshape((h, step))[:, : w * 3].reshape((h, w, 3))
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if enc == 'rgb8' else arr
    elif enc in ('bgra8', 'rgba8') and step >= w * 4 and raw.size >= h * step:
        arr = raw[: h * step].reshape((h, step))[:, : w * 4].reshape((h, w, 4))
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR if enc == 'rgba8' else cv2.COLOR_BGRA2BGR)
    elif enc in ('mono8', '8uc1') and step >= w and raw.size >= h * step:
        bgr = raw[: h * step].reshape((h, step))[:, :w]
    else:
        return None
    ok, buf = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    return buf.tobytes() if ok else None


class AssistiveRosBridge(Node):
    def __init__(self):
        super().__init__('rebotarm_web_assistive_bridge')
        self.write_lock = threading.Lock()
        self.cb = ReentrantCallbackGroup()
        self.should_exit = threading.Event()
        self.last_cam_sent = {name: 0.0 for name in CAMERA_TOPICS}
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)

        self.prompt_pub = self.create_publisher(String, '/cup_transfer/llm/prompt', 10)
        self.clients_map = {
            name: (self.create_client(Trigger, srv_name, callback_group=self.cb), timeout_s)
            for name, (srv_name, timeout_s) in ALLOWED_ACTIONS.items()
        }
        self.set_params_client = self.create_client(
            SetParameters, '/cup_transfer/physics/set_parameters', callback_group=self.cb
        )

        for key, topic in (
            ('cup_status', '/cup_transfer/status'),
            ('mode_state', '/cup_transfer/mode_state'),
            ('llm_state', '/cup_transfer/llm/state'),
            ('voice_state', '/cup_transfer/voice/state'),
            ('vision_state', '/cup_transfer/vision/state'),
        ):
            self.create_subscription(
                String,
                topic,
                lambda msg, k=key: self._emit_topic(k, msg.data),
                latched,
                callback_group=self.cb,
            )

        self.create_subscription(
            ArmStatus,
            '/cup_transfer/arm_status',
            self._on_arm_status,
            latched,
            callback_group=self.cb,
        )

        for cam_name, cam_topic in CAMERA_TOPICS.items():
            self.create_subscription(
                Image,
                cam_topic,
                lambda msg, c=cam_name: self._on_camera(c, msg),
                qos_profile_sensor_data,
                callback_group=self.cb,
            )

    def emit(self, payload: dict):
        line = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        with self.write_lock:
            try:
                sys.stdout.write(line + '\n')
                sys.stdout.flush()
            except BrokenPipeError:
                self.should_exit.set()

    def _emit_topic(self, key: str, raw: str):
        self.emit({'type': 'topic', 'topic': key, 'data': _decode_json_text(raw)})

    def _on_arm_status(self, msg: ArmStatus):
        self.emit({
            'type': 'topic',
            'topic': 'arm_status',
            'data': {
                'mode': msg.mode,
                'state_machine': msg.state_machine,
                'enabled': bool(msg.enabled),
                'control_loop_active': bool(msg.control_loop_active),
                'error_codes': list(msg.error_codes),
            },
        })

    def _on_camera(self, cam_name: str, msg: Image):
        now = time.monotonic()
        if now - self.last_cam_sent[cam_name] < 0.08:
            return
        self.last_cam_sent[cam_name] = now
        try:
            jpeg = _image_to_jpeg(msg)
        except Exception:
            return
        if not jpeg:
            return
        self.emit({
            'type': 'camera',
            'camera': cam_name,
            'jpeg_b64': base64.b64encode(jpeg).decode('ascii'),
        })

    def _build_parameters(self, params: dict) -> list[Parameter]:
        if not isinstance(params, dict) or not params:
            raise ValueError('参数对象不能为空。')
        built: list[Parameter] = []
        for name, value in params.items():
            if name in BOOL_PARAMS:
                if not isinstance(value, bool):
                    raise ValueError(f'参数 {name} 必须为布尔值。')
                built.append(Parameter(
                    name=name,
                    value=ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=value),
                ))
            elif name in DOUBLE_PARAM_LIMITS:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f'参数 {name} 必须为有限数值。')
                fval = float(value)
                lo, hi = DOUBLE_PARAM_LIMITS[name]
                if name == 'grasp_pitch_deg' and fval != 0.0 and not (20.0 <= fval <= 75.0):
                    raise ValueError('抓取俯仰角须为 0（自动）或 20°–75°。')
                if not (lo - 1e-6 <= fval <= hi + 1e-6):
                    raise ValueError(f'参数 {name} 超出允许范围 [{lo}, {hi}]。')
                fval = min(hi, max(lo, fval))
                built.append(Parameter(
                    name=name,
                    value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=fval),
                ))
            else:
                raise ValueError(f'不支持的参数：{name}')
        return built

    def handle_command(self, request: dict):
        req_id = str(request.get('id', ''))
        op = request.get('op')
        if op == 'prompt':
            text = str(request.get('text', '')).strip()
            if not text:
                self.emit({'type': 'reply', 'id': req_id, 'success': False, 'message': '指令不能为空。'})
                return
            payload = json.dumps({'prompt': text, 'auto_confirm': True}, ensure_ascii=False)
            self.prompt_pub.publish(String(data=payload))
            self.emit({'type': 'reply', 'id': req_id, 'success': True, 'message': f'已发送：「{text}」'})
            return

        if op == 'params':
            try:
                ros_params = self._build_parameters(request.get('params'))
            except ValueError as exc:
                self.emit({'type': 'reply', 'id': req_id, 'success': False, 'message': str(exc)})
                return
            if not self.set_params_client.wait_for_service(timeout_sec=2.5):
                self.emit({'type': 'reply', 'id': req_id, 'success': False, 'message': '参数服务尚未就绪。'})
                return
            srv_req = SetParameters.Request(parameters=ros_params)
            future = self.set_params_client.call_async(srv_req)
            done = threading.Event()
            future.add_done_callback(lambda _: done.set())
            if not done.wait(timeout=6.0):
                self.emit({'type': 'reply', 'id': req_id, 'success': False, 'message': '同步参数超时。'})
                return
            try:
                resp = future.result()
                for res in resp.results:
                    if not res.successful:
                        self.emit({
                            'type': 'reply',
                            'id': req_id,
                            'success': False,
                            'message': f'参数设置被拒绝：{res.reason}',
                        })
                        return
                self.emit({'type': 'reply', 'id': req_id, 'success': True, 'message': '参数已更新。'})
            except Exception as exc:
                self.emit({'type': 'reply', 'id': req_id, 'success': False, 'message': f'参数同步异常：{exc}'})
            return

        if op == 'action':
            action = str(request.get('action', ''))
            entry = self.clients_map.get(action)
            if entry is None:
                self.emit({'type': 'reply', 'id': req_id, 'success': False, 'message': f'不支持的操作：{action}'})
                return
            client, timeout_s = entry
            srv_name = ALLOWED_ACTIONS[action][0]
            if not client.wait_for_service(timeout_sec=2.5):
                self.emit({
                    'type': 'reply',
                    'id': req_id,
                    'success': False,
                    'message': f'服务 {srv_name} 当前不可用（请确认系统已就绪或处于对应模式）。',
                })
                return
            future = client.call_async(Trigger.Request())
            done = threading.Event()
            future.add_done_callback(lambda _: done.set())
            if not done.wait(timeout=timeout_s):
                self.emit({'type': 'reply', 'id': req_id, 'success': False, 'message': '等待服务响应超时。'})
                return
            try:
                response = future.result()
                self.emit({
                    'type': 'reply',
                    'id': req_id,
                    'success': bool(response.success),
                    'message': response.message or ('已受理。' if response.success else '执行被拒绝。'),
                })
            except Exception as exc:
                self.emit({'type': 'reply', 'id': req_id, 'success': False, 'message': f'服务调用失败：{exc}'})
            return

        self.emit({'type': 'reply', 'id': req_id, 'success': False, 'message': f'未知请求类型：{op}'})


def main():
    rclpy.init()
    node = AssistiveRosBridge()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    def _stop(_signum, _frame):
        node.should_exit.set()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    def _read_stdin():
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except Exception:
                continue
            threading.Thread(target=node.handle_command, args=(req,), daemon=True).start()
        node.should_exit.set()

    threading.Thread(target=_read_stdin, name='assistive-bridge-stdin', daemon=True).start()
    node.emit({'type': 'ready'})

    try:
        while rclpy.ok() and not node.should_exit.is_set():
            executor.spin_once(timeout_sec=0.05)
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
