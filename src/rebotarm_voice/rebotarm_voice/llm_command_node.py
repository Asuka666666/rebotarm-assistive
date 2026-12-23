"""ROS 2 local LLM atomic-skill dispatcher node for B601 DM assistive robot arm.

Receives free-form Chinese/English prompts on /cup_transfer/llm/prompt,
plans sequences of atomic motion primitives via local Ollama (qwen3:8b),
enforces safety-stop bypass and optional confirmation for high-risk motions,
and dispatches /cup_transfer/primitive/command + /cup_transfer/* services.
"""
from __future__ import annotations

import json
import math
import signal
import threading
import time
from typing import Any
import uuid

import rclpy
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from std_srvs.srv import Trigger

from .llm_planner import (
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    OllamaToolPlanner,
    PlannedAction,
    PlanResult,
    TABLE_REGION_COORDS_M,
)


TRIGGER_SERVICE_MAP = {
    "safety_stop": "safety_stop",
    "safety_release": "safety_release",
    "serve_to_mouth": "serve_to_mouth",
    "retract_from_mouth": "retract_from_mouth",
    "move_to_tray": "replay",
    "move_to_target": "move_to_target",
    "home": "home",
    "locate_head": "locate_head",
    "pour_ab": "pour_ab",
    "pour_ba": "pour_ba",
    "move_forward": "move_forward",
    "move_backward": "move_backward",
    "move_left": "move_left",
    "move_right": "move_right",
}

IDLE_PHASES = frozenset({"", "idle", "ready", "completed", "done", "holding_at_mouth", "stopped", "error"})


class AssistiveLLMNode(Node):
    def __init__(self):
        super().__init__("assistive_llm")
        self.declare_parameter("cup_namespace", "cup_transfer")
        self.declare_parameter("ollama_url", DEFAULT_OLLAMA_URL)
        self.declare_parameter("model", DEFAULT_MODEL)
        self.declare_parameter("think", False)
        self.declare_parameter("num_ctx", 8192)
        self.declare_parameter("temperature", 0.1)
        self.declare_parameter("timeout_sec", 30.0)
        self.declare_parameter("confirm_policy", "none")  # none | high_risk | all
        self.declare_parameter("step_wait_timeout_sec", 60.0)

        self.ns = "/" + str(self.get_parameter("cup_namespace").value).strip("/")
        self.step_wait_timeout_sec = float(self.get_parameter("step_wait_timeout_sec").value)
        self.planner = OllamaToolPlanner(
            base_url=str(self.get_parameter("ollama_url").value),
            model=str(self.get_parameter("model").value),
            think=bool(self.get_parameter("think").value),
            num_ctx=int(self.get_parameter("num_ctx").value),
            temperature=float(self.get_parameter("temperature").value),
            timeout_sec=float(self.get_parameter("timeout_sec").value),
            confirm_policy=str(self.get_parameter("confirm_policy").value),
        )

        self.cb = ReentrantCallbackGroup()
        self.lock = threading.RLock()
        self.cup_status: dict[str, Any] = {}
        self.ready = False
        self.busy = False
        self.last_prompt = ""
        self.last_reply = ""
        self.last_latency_ms = 0.0
        self.last_plan: list[dict[str, Any]] = []
        self.last_execution: list[dict[str, Any]] = []
        self.pending_actions: list[PlannedAction] = []
        self.pending_prompt = ""
        self.status_message = "正在检查本地 Ollama 服务…"
        self._abort_sequence = threading.Event()
        self._primitive_acks: dict[str, dict[str, Any]] = {}
        self._primitive_event = threading.Event()

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.state_pub = self.create_publisher(String, f"{self.ns}/llm/state", latched)
        self.primitive_cmd_pub = self.create_publisher(String, f"{self.ns}/primitive/command", 10)
        self.create_subscription(String, f"{self.ns}/status", self._on_cup_status, latched, callback_group=self.cb)
        self.create_subscription(String, f"{self.ns}/primitive/result", self._on_primitive_result, latched, callback_group=self.cb)
        self.create_subscription(String, f"{self.ns}/llm/prompt", self._on_prompt, 10, callback_group=self.cb)

        self.service_clients = {
            key: self.create_client(Trigger, f"{self.ns}/{srv}", callback_group=self.cb)
            for key, srv in TRIGGER_SERVICE_MAP.items()
        }
        self.param_client = self.create_client(
            SetParameters, f"{self.ns}/physics/set_parameters", callback_group=self.cb
        )

        self.create_service(Trigger, f"{self.ns}/llm/confirm", self._srv_confirm, callback_group=self.cb)
        self.create_service(Trigger, f"{self.ns}/llm/cancel", self._srv_cancel, callback_group=self.cb)

        ok, msg = self.planner.check_health()
        self.ready = ok
        self.status_message = msg
        self.get_logger().info(f"[LLM] {msg}")
        self._publish_state()
        self.create_timer(1.0, self._publish_state, callback_group=self.cb)
        if ok:
            threading.Thread(target=self._warmup_model, daemon=True).start()

    def _warmup_model(self):
        ok, ms, err = self.planner.warmup(timeout_sec=90.0)
        with self.lock:
            if ok:
                self.status_message = f"Ollama ({self.planner.model}) 已预热进显存 ({ms:.0f} ms)"
            else:
                self.status_message = f"模型预热失败: {err}"
        self.get_logger().info(f"[LLM] {self.status_message}")
        self._publish_state()

    def _on_cup_status(self, msg: String):
        try:
            self.cup_status = json.loads(msg.data)
        except Exception:
            pass

    def _on_primitive_result(self, msg: String):
        try:
            data = json.loads(msg.data)
            req_id = str(data.get("request_id", ""))
            if req_id:
                with self.lock:
                    self._primitive_acks[req_id] = data
                self._primitive_event.set()
        except Exception:
            pass

    def _publish_state(self):
        with self.lock:
            payload = {
                "ready": self.ready,
                "busy": self.busy,
                "model": self.planner.model,
                "confirm_policy": self.planner.confirm_policy,
                "status_message": self.status_message,
                "last_prompt": self.last_prompt,
                "last_reply": self.last_reply,
                "last_latency_ms": round(self.last_latency_ms, 1),
                "last_plan": list(self.last_plan),
                "pending_prompt": self.pending_prompt,
                "pending_actions": [a.to_dict() for a in self.pending_actions],
                "last_execution": list(self.last_execution),
            }
        self.state_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))

    def _call_set_params(self, pairs: dict[str, float]) -> tuple[bool, str]:
        if not self.param_client.service_is_ready():
            return False, "参数服务未就绪"
        req = SetParameters.Request(parameters=[
            Parameter(name=k, value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=float(v)))
            for k, v in pairs.items()
        ])
        fut = self.param_client.call_async(req)
        deadline = time.monotonic() + 3.0
        while not fut.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not fut.done() or fut.result() is None:
            return False, "参数设置超时"
        for res in fut.result().results:
            if not res.successful:
                return False, str(res.reason)
        return True, "ok"

    def _call_trigger(self, key: str) -> tuple[bool, str]:
        cli = self.service_clients.get(key)
        if cli is None or not cli.service_is_ready():
            return False, f"控制服务 {key} 未就绪"
        fut = cli.call_async(Trigger.Request())
        deadline = time.monotonic() + 5.0
        while not fut.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not fut.done() or fut.result() is None:
            return False, f"服务 {key} 响应超时"
        r = fut.result()
        return bool(r.success), str(r.message)

    def _call_primitive(self, spec: dict[str, Any]) -> tuple[bool, str]:
        req_id = uuid.uuid4().hex[:12]
        payload = dict(spec)
        payload["request_id"] = req_id
        self._primitive_event.clear()
        self.primitive_cmd_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            with self.lock:
                ack = self._primitive_acks.pop(req_id, None)
            if ack is not None:
                return bool(ack.get("accepted")), str(ack.get("message", ""))
            self._primitive_event.wait(timeout=0.05)
            self._primitive_event.clear()
        return False, "原子动作指令响应超时（请确认 cup_transfer 节点已启动）"

    @staticmethod
    def _direction_unit_xy(direction: str) -> tuple[float, float]:
        diag = math.sqrt(0.5)
        vectors = {
            "forward": (-1.0, 0.0),
            "backward": (1.0, 0.0),
            "left": (0.0, -1.0),
            "right": (0.0, 1.0),
            "forward_left": (-diag, -diag),
            "forward_right": (-diag, diag),
            "backward_left": (diag, -diag),
            "backward_right": (diag, diag),
        }
        return vectors[direction]

    @staticmethod
    def _clamp_target_xy(x: float, y: float) -> tuple[float, float]:
        nx = max(-0.04, min(0.46, float(x)))
        ny = max(-0.25, min(0.25, float(y)))
        r = math.hypot(nx, ny)
        if r < 0.145:
            if r < 1e-6:
                nx, ny = 0.18, 0.0
            else:
                scale = 0.145 / r
                nx = max(-0.04, min(0.46, nx * scale))
                ny = max(-0.25, min(0.25, ny * scale))
        return round(nx, 4), round(ny, 4)

    def _snapshot_cup_origins(self) -> dict[str, tuple[float, float]]:
        """Capture initial A/B cup positions before a multi-step sequence (e.g. 2-cup swap)."""
        origins: dict[str, tuple[float, float]] = {}
        pair = self.cup_status.get("cup_pair")
        if isinstance(pair, dict):
            if isinstance(pair.get("cup_a"), list) and len(pair["cup_a"]) >= 2:
                origins["A"] = (float(pair["cup_a"][0]), float(pair["cup_a"][1]))
            if isinstance(pair.get("cup_b"), list) and len(pair["cup_b"]) >= 2:
                origins["B"] = (float(pair["cup_b"][0]), float(pair["cup_b"][1]))
        if "A" not in origins:
            a_xy = self.cup_status.get("cup_a_xy_m") or self.cup_status.get("cup_target_xy_m") or [0.32, -0.135]
            origins["A"] = (float(a_xy[0]), float(a_xy[1]))
        if "B" not in origins:
            b_xy = self.cup_status.get("cup_b_xy_m") or self.cup_status.get("tray_target_xy_m") or [0.35, 0.135]
            origins["B"] = (float(b_xy[0]), float(b_xy[1]))
        return origins

    def _execute_single_action(
        self,
        action: PlannedAction,
        origins: dict[str, tuple[float, float]],
    ) -> tuple[bool, str]:
        name = action.name
        args = action.arguments

        if name == "tune_speed":
            mode = args["mode"]
            if mode == "set":
                new_val = round(float(args["speed_percent"]) / 100.0, 2)
            else:
                cur = float(self.cup_status.get("motion_speed_scale", 1.0))
                delta = -0.20 if mode == "slower" else 0.20
                new_val = round(max(0.5, min(2.5, cur + delta)), 2)
            ok, msg = self._call_set_params({"motion_speed_scale": new_val})
            return ok, (f"速度已调至 {new_val * 100:.0f}%" if ok else f"速度调节失败: {msg}")

        if name == "tune_mouth_safety_distance":
            mode = args["mode"]
            if mode == "set":
                new_val = round(float(args["distance_cm"]) / 100.0, 3)
            else:
                cur = float(self.cup_status.get("mouth_safety_distance_m", 0.10))
                delta = -0.02 if mode == "closer" else 0.02
                new_val = round(max(0.06, min(0.18, cur + delta)), 3)
            ok, msg = self._call_set_params({"mouth_safety_distance_m": new_val})
            return ok, (f"近脸安全距已调至 {new_val * 100:.1f} cm" if ok else f"安全距调节失败: {msg}")

        if name == "adjust_target_point":
            cur_xy = self.cup_status.get("place_target_xy_m", [0.26, 0.0])
            step = (
                float(args["distance_cm"]) / 100.0
                if "distance_cm" in args
                else float(self.cup_status.get("move_step_m", 0.08))
            )
            ux, uy = self._direction_unit_xy(args["direction"])
            nx, ny = self._clamp_target_xy(float(cur_xy[0]) + ux * step, float(cur_xy[1]) + uy * step)
            ok, msg = self._call_set_params({"target_x": nx, "target_y": ny})
            return ok, (f"绿点目标已移至 ({nx * 100:.1f}, {ny * 100:.1f}) cm" if ok else f"目标点调整失败: {msg}")

        if name == "wait":
            secs = float(args["seconds"])
            deadline = time.monotonic() + secs
            while time.monotonic() < deadline:
                if self._abort_sequence.is_set() or self.cup_status.get("safety_latched"):
                    return False, "等待期间触发急停或取消"
                time.sleep(0.05)
            return True, f"已稳态等待 {secs:g} 秒"

        if name == "pick_and_hold":
            already_holding = bool(
                self.cup_status.get("holding_cup", self.cup_status.get("holding_at_mouth", False))
            )
            if args.get("anchor") == "face":
                mouth = self.cup_status.get("mouth_xyz_m") or [0.52, 0.0, 0.30]
                safety_dist = float(self.cup_status.get("mouth_safety_distance_m", 0.10))
                off_cm = args.get("face_offset_base_cm") or [0.0, 0.0, 0.0]
                # Keep safe horizontal distance from user's face; rim is ~4.5 cm above TCP.
                base_x = float(mouth[0]) - safety_dist
                base_y = float(mouth[1])
                base_z = float(mouth[2]) - 0.045
                tx = round(min(float(mouth[0]) - 0.06, base_x + float(off_cm[0]) / 100.0), 4)
                ty = round(base_y + float(off_cm[1]) / 100.0, 4)
                tz = round(max(0.08, base_z + float(off_cm[2]) / 100.0), 4)
                spec: dict[str, Any] = {
                    "op": "move_held_cup" if already_holding else "pick_and_hold",
                    "cup": args.get("cup", "cup"),
                    "target_xyz": [tx, ty, tz],
                    "label": action.label_zh,
                }
                return self._call_primitive(spec)

            spec = {
                "op": "move_held_cup" if already_holding else "pick_and_hold",
                "cup": args.get("cup", "cup"),
                "height_above_table_m": float(args.get("height_cm", 15.0)) / 100.0,
                "label": action.label_zh,
            }
            if "region" in args and args["region"] in TABLE_REGION_COORDS_M:
                tx, ty = TABLE_REGION_COORDS_M[args["region"]]
                spec["x_m"] = tx
                spec["y_m"] = ty
            return self._call_primitive(spec)

        if name in ("move_held_cup", "move_arm"):
            already_holding = bool(
                self.cup_status.get("holding_cup", self.cup_status.get("holding_at_mouth", False))
            )
            delta_cm = args.get("delta_base_cm") or [0.0, 0.0, 0.0]
            spec = {
                "op": "move_held_cup" if already_holding else "move_arm",
                "delta_xyz": [float(delta_cm[0]) / 100.0, float(delta_cm[1]) / 100.0, float(delta_cm[2]) / 100.0],
                "label": action.label_zh,
            }
            if "height_cm" in args:
                spec["height_above_table_m"] = float(args["height_cm"]) / 100.0
            return self._call_primitive(spec)

        if name == "place_held_cup":
            dest = args.get("destination", "here")
            holding_mode = str(self.cup_status.get("holding_mode", ""))
            if dest == "original" and holding_mode == "mouth":
                return self._call_trigger("retract_from_mouth")
            spec = {"op": "place_held_cup", "home_after": False, "label": action.label_zh}
            if dest == "here":
                spec["below_current"] = True
            elif dest == "tray":
                spec["place_on_tray"] = True
            elif dest == "free_spot":
                spec["free_spot"] = True
            elif dest in TABLE_REGION_COORDS_M:
                tx, ty = TABLE_REGION_COORDS_M[dest]
                spec["target_xy"] = [tx, ty]
                spec["place_on_tray"] = False
            return self._call_primitive(spec)

        if name == "serve_to_mouth":
            already_holding = bool(
                self.cup_status.get("holding_cup", self.cup_status.get("holding_at_mouth", False))
            )
            if already_holding:
                mouth = self.cup_status.get("mouth_xyz_m") or [0.52, 0.0, 0.30]
                safety_dist = float(self.cup_status.get("mouth_safety_distance_m", 0.10))
                tx = round(float(mouth[0]) - safety_dist, 4)
                ty = round(float(mouth[1]), 4)
                tz = round(max(0.08, float(mouth[2]) - 0.045), 4)
                return self._call_primitive({
                    "op": "move_held_cup",
                    "target_xyz": [tx, ty, tz],
                    "label": "将手中杯子移至嘴边悬停",
                })
            return self._call_trigger("serve_to_mouth")

        if name == "pick_and_place":
            already_holding = bool(
                self.cup_status.get("holding_cup", self.cup_status.get("holding_at_mouth", False))
            )
            cup = args.get("cup", "cup")
            dest = args["destination"]
            if already_holding:
                spec = {"op": "place_held_cup", "home_after": False, "label": action.label_zh}
                if dest == "tray":
                    spec["place_on_tray"] = True
                elif dest == "free_spot":
                    spec["free_spot"] = True
                elif dest == "green_target":
                    spec["target_xy"] = list(self.cup_status.get("place_target_xy_m", [0.26, 0.0]))
                    spec["place_on_tray"] = False
                elif dest in TABLE_REGION_COORDS_M:
                    spec["target_xy"] = list(TABLE_REGION_COORDS_M[dest])
                    spec["place_on_tray"] = False
                return self._call_primitive(spec)
            spec = {"op": "pick_and_place_cup", "cup": cup, "home_after": False, "label": action.label_zh}
            if dest == "free_spot":
                spec["free_spot"] = True
            elif dest == "cup_a_origin":
                spec["target_xy"] = list(origins["A"])
            elif dest == "cup_b_origin":
                spec["target_xy"] = list(origins["B"])
            elif dest == "tray":
                spec["place_on_tray"] = True
                spec["target_xy"] = list(self.cup_status.get("tray_target_xy_m", [0.35, 0.135]))
            elif dest == "green_target":
                spec["target_xy"] = list(self.cup_status.get("place_target_xy_m", [0.26, 0.0]))
            elif dest in TABLE_REGION_COORDS_M:
                spec["target_xy"] = list(TABLE_REGION_COORDS_M[dest])
            return self._call_primitive(spec)

        if name == "move_cup_relative":
            already_holding = bool(
                self.cup_status.get("holding_cup", self.cup_status.get("holding_at_mouth", False))
            )
            cup = args.get("cup", "cup")
            direction = args["direction"]
            step = (
                float(args["distance_cm"]) / 100.0
                if "distance_cm" in args
                else float(self.cup_status.get("move_step_m", 0.08))
            )
            ux, uy = self._direction_unit_xy(direction)
            if already_holding:
                return self._call_primitive({
                    "op": "move_held_cup",
                    "delta_xyz": [ux * step, uy * step, 0.0],
                    "label": f"空中移动手中杯子：{action.label_zh}",
                })
            if cup == "A":
                base_xy = self.cup_status.get("cup_a_xy_m") or origins["A"]
            elif cup == "B":
                base_xy = self.cup_status.get("cup_b_xy_m") or origins["B"]
            else:
                base_xy = self.cup_status.get("cup_xyz_m") or self.cup_status.get("cup_target_xy_m") or [0.32, -0.135]
            nx, ny = self._clamp_target_xy(float(base_xy[0]) + ux * step, float(base_xy[1]) + uy * step)
            return self._call_primitive({
                "op": "pick_and_place_cup",
                "cup": cup,
                "target_xy": [nx, ny],
                "home_after": False,
                "label": action.label_zh,
            })

        if name == "pour_water":
            key = "pour_ab" if args["direction"] == "AB" else "pour_ba"
            return self._call_trigger(key)

        return self._call_trigger(name)

    def _wait_until_motion_idle(self, prev_completed_seq: int) -> tuple[bool, str]:
        """Wait for an asynchronous arm motion to complete before starting the next atomic step."""
        deadline = time.monotonic() + self.step_wait_timeout_sec
        saw_busy = False
        start_t = time.monotonic()
        while time.monotonic() < deadline:
            if self._abort_sequence.is_set():
                return False, "动作序列被急停或取消中断"
            if self.cup_status.get("safety_latched"):
                return False, "机械臂处于急停锁止状态，中止后续动作"
            busy = self.cup_status.get("busy")
            seq = int(self.cup_status.get("completed_seq", 0))
            err = str(self.cup_status.get("error_reason", "")).strip()
            if busy is True:
                saw_busy = True
            # Primary reliable completion signal: TransferRun incremented completed_seq and is no longer busy.
            if seq > prev_completed_seq and busy is not True:
                if err:
                    return False, f"上一步执行出错: {err}"
                time.sleep(0.15)
                return True, ""
            # Fallback for older status publishers without completed_seq: busy went True -> False.
            if "completed_seq" not in self.cup_status and saw_busy and busy is False:
                if err:
                    return False, f"上一步执行出错: {err}"
                time.sleep(0.15)
                return True, ""
            if "busy" not in self.cup_status and (time.monotonic() - start_t) > 1.0:
                phase = str(self.cup_status.get("phase", "")).lower()
                if phase in IDLE_PHASES:
                    return True, ""
            time.sleep(0.1)
        return False, "等待上一步机械臂动作完成超时"

    def _run_action_sequence(self, actions: list[PlannedAction], prompt: str):
        self._abort_sequence.clear()
        origins = self._snapshot_cup_origins()
        logs: list[dict[str, Any]] = []
        with self.lock:
            self.busy = True
            self.last_execution = []
            self.status_message = f"正在执行 {len(actions)} 步原子动作…"
        self._publish_state()
        try:
            for idx, act in enumerate(actions):
                if self._abort_sequence.is_set():
                    logs.append({"action": act.name, "label_zh": act.label_zh, "ok": False, "message": "已中止"})
                    break
                prev_seq = int(self.cup_status.get("completed_seq", 0))
                ok, msg = self._execute_single_action(act, origins)
                logs.append({"action": act.name, "label_zh": act.label_zh, "ok": ok, "message": msg})
                self.get_logger().info(f"[LLM Exec {idx + 1}/{len(actions)}] {act.label_zh} -> ok={ok} ({msg})")
                with self.lock:
                    self.last_execution = list(logs)
                self._publish_state()
                if not ok:
                    break
                if act.risk == "high":
                    settled, wait_err = self._wait_until_motion_idle(prev_seq)
                    if not settled:
                        logs[-1] = {
                            "action": act.name,
                            "label_zh": act.label_zh,
                            "ok": False,
                            "message": wait_err,
                        }
                        break
                    done_msg = str(self.cup_status.get("workflow_message", "")).strip()
                    if done_msg:
                        logs[-1] = {
                            "action": act.name,
                            "label_zh": act.label_zh,
                            "ok": True,
                            "message": done_msg,
                        }
        finally:
            all_ok = bool(logs) and all(item["ok"] for item in logs)
            with self.lock:
                self.busy = False
                self.last_execution = list(logs)
                self.status_message = (
                    f"已完成指令: {prompt}" if all_ok else f"执行结束（存在未完成步骤）: {prompt}"
                )
            self._publish_state()

    def _handle_prompt(self, text: str, *, auto_confirm: bool | None = None):
        plan: PlanResult = self.planner.plan(text, cup_status=dict(self.cup_status))
        if plan.source == "hard_safety_rule":
            self._abort_sequence.set()
            with self.lock:
                self.pending_actions = []
                self.pending_prompt = ""
                self.last_prompt = text
                self.last_reply = plan.assistant_reply
                self.last_latency_ms = plan.latency_ms
                self.last_plan = [a.to_dict() for a in plan.actions]
            ok, msg = self._call_trigger("safety_stop")
            with self.lock:
                self.last_execution = [{
                    "action": "safety_stop",
                    "label_zh": "软件急停（硬规则直通）",
                    "ok": ok,
                    "message": msg,
                }]
                self.status_message = f"硬规则急停: {msg}"
            self.get_logger().warning(f"[LLM HardStop] {text!r} -> ok={ok} ({msg})")
            self._publish_state()
            return

        with self.lock:
            self.last_prompt = text
            self.last_latency_ms = plan.latency_ms
            self.last_plan = [a.to_dict() for a in plan.actions]
            self.last_reply = plan.assistant_reply or plan.error

        if plan.error:
            with self.lock:
                self.status_message = plan.error
            self.get_logger().error(f"[LLM] {plan.error}")
            self._publish_state()
            return

        if not plan.actions:
            with self.lock:
                self.last_execution = []
                self.status_message = plan.assistant_reply or "未触发任何机械臂操作"
            self.get_logger().info(f"[LLM] No tool call for {text!r}: {plan.assistant_reply}")
            self._publish_state()
            return

        needs_confirm = any(a.requires_confirmation for a in plan.actions)
        if auto_confirm is True:
            needs_confirm = False
        elif auto_confirm is False:
            needs_confirm = True
        if needs_confirm:
            summary = " → ".join(a.label_zh for a in plan.actions)
            with self.lock:
                self.pending_actions = list(plan.actions)
                self.pending_prompt = text
                self.status_message = f"待确认执行：{summary}（调用 /cup_transfer/llm/confirm 确认）"
            self.get_logger().info(f"[LLM Pending Confirm] {text!r} => {summary}")
            self._publish_state()
            return

        self._run_action_sequence(plan.actions, text)

    def _on_prompt(self, msg: String):
        raw = msg.data.strip()
        if not raw:
            return
        text = raw
        auto_confirm: bool | None = None
        if raw.startswith("{"):
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict) and "prompt" in obj:
                    text = str(obj.get("prompt") or "").strip()
                    if "auto_confirm" in obj:
                        auto_confirm = bool(obj["auto_confirm"])
            except Exception:
                pass
        if not text:
            return
        threading.Thread(
            target=self._handle_prompt,
            args=(text,),
            kwargs={"auto_confirm": auto_confirm},
            daemon=True,
        ).start()

    def _srv_confirm(self, _req, res):
        with self.lock:
            if not self.pending_actions:
                res.success, res.message = False, "当前没有待确认的动作计划"
                return res
            actions = list(self.pending_actions)
            prompt = self.pending_prompt
            self.pending_actions = []
            self.pending_prompt = ""
        threading.Thread(target=self._run_action_sequence, args=(actions, prompt), daemon=True).start()
        summary = " → ".join(a.label_zh for a in actions)
        res.success, res.message = True, f"已确认开始执行：{summary}"
        return res

    def _srv_cancel(self, _req, res):
        self._abort_sequence.set()
        with self.lock:
            had_pending = bool(self.pending_actions)
            self.pending_actions = []
            self.pending_prompt = ""
            self.status_message = "已取消待执行计划"
        self._publish_state()
        res.success = True
        res.message = "已取消待确认动作计划" if had_pending else "已发送取消信号"
        return res


def main():
    rclpy.init()
    node = AssistiveLLMNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    exiting = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: exiting.set())
    try:
        while rclpy.ok() and not exiting.is_set():
            executor.spin_once(timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
