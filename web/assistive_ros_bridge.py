#!/usr/bin/env python3
"""Lightweight stdio JSON-lines bridge for the rebotarm_assistive_sim ROS 2 domain."""
from __future__ import annotations

import json
import signal
import sys
import threading

import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from std_srvs.srv import Trigger


ALLOWED_ACTIONS = {
    'replay': '/cup_transfer/replay',
    'home': '/cup_transfer/home',
    'serve_to_mouth': '/cup_transfer/serve_to_mouth',
    'retract_from_mouth': '/cup_transfer/retract_from_mouth',
    'pour_ab': '/cup_transfer/pour_ab',
    'pour_ba': '/cup_transfer/pour_ba',
    'randomize_scene': '/cup_transfer/randomize_scene',
    'safety_stop': '/cup_transfer/safety_stop',
    'safety_release': '/cup_transfer/safety_release',
    'switch_simulation': '/cup_transfer/switch_simulation',
    'connect_hardware_dual': '/cup_transfer/connect_hardware_dual',
    'connect_hardware_overhead': '/cup_transfer/connect_hardware_overhead',
    'llm_cancel': '/cup_transfer/llm/cancel',
    'llm_confirm': '/cup_transfer/llm/confirm',
}


def _decode_json_text(raw: str):
    text = (raw or '').strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        return {'raw': text}


class AssistiveRosBridge(Node):
    def __init__(self):
        super().__init__('rebotarm_web_assistive_bridge')
        self.write_lock = threading.Lock()
        self.cb = ReentrantCallbackGroup()
        self.should_exit = threading.Event()
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)

        self.prompt_pub = self.create_publisher(String, '/cup_transfer/llm/prompt', 10)
        self.clients_map = {
            name: self.create_client(Trigger, srv_name, callback_group=self.cb)
            for name, srv_name in ALLOWED_ACTIONS.items()
        }

        self.create_subscription(
            String,
            '/cup_transfer/status',
            lambda msg: self._emit_topic('cup_status', msg.data),
            latched,
            callback_group=self.cb,
        )
        self.create_subscription(
            String,
            '/cup_transfer/mode_state',
            lambda msg: self._emit_topic('mode_state', msg.data),
            latched,
            callback_group=self.cb,
        )
        self.create_subscription(
            String,
            '/cup_transfer/llm/state',
            lambda msg: self._emit_topic('llm_state', msg.data),
            latched,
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

    def handle_command(self, request: dict):
        req_id = str(request.get('id', ''))
        op = request.get('op')
        if op == 'prompt':
            text = str(request.get('text', '')).strip()
            if not text:
                self.emit({'type': 'reply', 'id': req_id, 'success': False, 'message': '指令不能为空。'})
                return
            self.prompt_pub.publish(String(data=text))
            self.emit({'type': 'reply', 'id': req_id, 'success': True, 'message': '已发送到大模型规划节点。'})
            return

        if op == 'action':
            action = str(request.get('action', ''))
            client = self.clients_map.get(action)
            if client is None:
                self.emit({'type': 'reply', 'id': req_id, 'success': False, 'message': f'不支持的操作：{action}'})
                return
            if not client.wait_for_service(timeout_sec=2.5):
                self.emit({
                    'type': 'reply',
                    'id': req_id,
                    'success': False,
                    'message': f'服务 {ALLOWED_ACTIONS[action]} 尚未就绪，请等待仿真初始化完成。',
                })
                return
            future = client.call_async(Trigger.Request())
            done = threading.Event()
            future.add_done_callback(lambda _: done.set())
            if not done.wait(timeout=8.0):
                self.emit({'type': 'reply', 'id': req_id, 'success': False, 'message': '调用服务超时，请查看 RViz 状态。'})
                return
            try:
                response = future.result()
                self.emit({
                    'type': 'reply',
                    'id': req_id,
                    'success': bool(response.success),
                    'message': response.message or ('已提交。' if response.success else '执行被拒绝。'),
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
            executor.spin_once(timeout_sec=0.1)
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
