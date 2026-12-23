"""Offline English Whisper voice controller for B601 DM assistive cup transfer.

Works identically in simulation and on real hardware by invoking the shared
/cup_transfer/* Trigger services and /cup_transfer/physics/set_parameters.
Supports both push-to-talk (/cup_transfer/voice/listen) and hands-free
continuous VAD listening (/cup_transfer/voice/toggle_continuous).
"""
from __future__ import annotations

from collections import deque
import json
import threading
import time

import numpy as np
import rclpy
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from std_srvs.srv import Trigger

from .assistive_commands import ENGLISH_INITIAL_PROMPT, ParsedVoiceCommand, parse_assistive_command
from .llm_planner import check_hard_safety_stop

LLM_ZH_INITIAL_PROMPT = (
    "以下是辅助机械臂控制语音指令，请输出简体中文："
    "把杯子送到我面前，把杯子举到半空中，把杯子放到我的脸的右上方，向左下移5厘米，"
    "把两个杯子交换位置，把A杯的水倒进B杯，放到托盘上，放到右上角，放回去，机械臂归位，急停，停下来，stop。"
)


ACTION_SERVICES = {
    "safety_stop": "safety_stop",
    "safety_release": "safety_release",
    "serve_to_mouth": "serve_to_mouth",
    "retract_from_mouth": "retract_from_mouth",
    "move_to_tray": "replay",
    "move_to_target": "move_to_target",
    "home": "home",
    "move_forward": "move_forward",
    "move_backward": "move_backward",
    "move_left": "move_left",
    "move_right": "move_right",
}


class AssistiveVoiceNode(Node):
    def __init__(self):
        super().__init__("assistive_voice")
        self.declare_parameter("cup_namespace", "cup_transfer")
        self.declare_parameter("model_size", "base")
        self.declare_parameter("model_device", "cpu")
        self.declare_parameter("compute_type", "int8")
        self.declare_parameter("model_cache", "")
        self.declare_parameter("cpu_threads", 4)
        self.declare_parameter("sample_rate", 16000)
        self.declare_parameter("audio_device", "")
        self.declare_parameter("min_rms", 0.012)
        self.declare_parameter("record_seconds", 5.5)
        self.declare_parameter("silence_seconds", 0.65)
        self.declare_parameter("min_speech_seconds", 0.18)
        self.declare_parameter("wake_word", "")
        self.declare_parameter("min_avg_logprob", -1.1)
        self.declare_parameter("max_no_speech_prob", 0.65)
        self.declare_parameter("route_to_llm", False)
        self.declare_parameter("llm_language", "zh")

        self.ns = "/" + self.get_parameter("cup_namespace").value.strip("/")
        self.model_size = str(self.get_parameter("model_size").value)
        self.model_device = str(self.get_parameter("model_device").value)
        self.compute_type = str(self.get_parameter("compute_type").value)
        self.model_cache = str(self.get_parameter("model_cache").value)
        self.cpu_threads = int(self.get_parameter("cpu_threads").value)
        self.sample_rate = int(self.get_parameter("sample_rate").value)
        self.audio_device = str(self.get_parameter("audio_device").value)
        self.min_rms = float(self.get_parameter("min_rms").value)
        self.record_seconds = float(self.get_parameter("record_seconds").value)
        self.silence_seconds = float(self.get_parameter("silence_seconds").value)
        self.min_speech_seconds = float(self.get_parameter("min_speech_seconds").value)
        self.wake_word = str(self.get_parameter("wake_word").value)
        self.min_avg_logprob = float(self.get_parameter("min_avg_logprob").value)
        self.max_no_speech_prob = float(self.get_parameter("max_no_speech_prob").value)
        self.route_to_llm = bool(self.get_parameter("route_to_llm").value)
        self.llm_language = str(self.get_parameter("llm_language").value).strip()

        self.cb = ReentrantCallbackGroup()
        self.lock = threading.RLock()
        self.model = None
        self.model_ready = False
        self.mode = "loading"
        self.continuous = False
        self.last_transcript = ""
        self.last_action = ""
        self.last_result = "正在加载离线 Whisper 英文语音模型…"
        self.error = ""
        self.cup_status: dict = {}

        self._stop_event = threading.Event()
        self._continuous_stop = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._continuous_thread: threading.Thread | None = None

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.state_pub = self.create_publisher(String, f"{self.ns}/voice/state", latched)
        self.transcript_pub = self.create_publisher(String, f"{self.ns}/voice/transcript", 10)
        self.llm_prompt_pub = self.create_publisher(String, f"{self.ns}/llm/prompt", 10)
        self.create_subscription(String, f"{self.ns}/status", self._on_cup_status, latched, callback_group=self.cb)
        self.create_subscription(String, f"{self.ns}/voice/simulate_text", self._on_simulated_text, 10,
                                 callback_group=self.cb)

        self.service_clients = {
            key: self.create_client(Trigger, f"{self.ns}/{srv}", callback_group=self.cb)
            for key, srv in ACTION_SERVICES.items()
        }
        self.param_client = self.create_client(
            SetParameters, f"{self.ns}/physics/set_parameters", callback_group=self.cb
        )

        self.create_service(Trigger, f"{self.ns}/voice/listen", self._srv_listen, callback_group=self.cb)
        self.create_service(Trigger, f"{self.ns}/voice/listen_llm", self._srv_listen_llm, callback_group=self.cb)
        self.create_service(Trigger, f"{self.ns}/voice/toggle_continuous", self._srv_toggle_continuous,
                            callback_group=self.cb)

        self._publish_state()
        self.create_timer(0.5, self._publish_state, callback_group=self.cb)
        threading.Thread(target=self._load_model, daemon=True).start()

    def _on_cup_status(self, msg: String):
        try:
            self.cup_status = json.loads(msg.data)
        except Exception:
            pass

    def _publish_state(self):
        with self.lock:
            payload = {
                "model_ready": self.model_ready,
                "model_size": self.model_size,
                "mode": self.mode,
                "continuous": self.continuous,
                "route_to_llm": self.route_to_llm,
                "llm_listening": self.mode == "listening_llm",
                "last_transcript": self.last_transcript,
                "last_action": self.last_action,
                "last_result": self.last_result,
                "error": self.error,
            }
        self.state_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))

    def _load_model(self):
        try:
            from faster_whisper import WhisperModel
            try:
                model = WhisperModel(
                    self.model_size,
                    device=self.model_device,
                    compute_type=self.compute_type,
                    download_root=self.model_cache or None,
                    cpu_threads=self.cpu_threads,
                    local_files_only=True,
                )
            except Exception as offline_exc:
                self.get_logger().warning(
                    f"Local Whisper cache for '{self.model_size}' unavailable ({offline_exc}); "
                    "attempting one-time online download..."
                )
                with self.lock:
                    self.last_result = f"本地未缓存 Whisper ({self.model_size})，正在尝试联网下载…"
                self._publish_state()
                model = WhisperModel(
                    self.model_size,
                    device=self.model_device,
                    compute_type=self.compute_type,
                    download_root=self.model_cache or None,
                    cpu_threads=self.cpu_threads,
                    local_files_only=False,
                )
            with self.lock:
                self.model = model
                self.model_ready = True
                self.mode = "idle"
                self.error = ""
                lang_tag = "中英/LLM" if self.route_to_llm else "EN"
                self.last_result = f"离线 Whisper ({self.model_size}, {lang_tag}) 已就绪"
            self.get_logger().info(f"Offline Whisper model '{self.model_size}' loaded (route_to_llm={self.route_to_llm}).")
        except Exception as exc:
            with self.lock:
                self.model_ready = False
                self.mode = "error"
                self.error = (
                    f"离线语音模型加载失败: {exc} "
                    f"（可先执行: HF_ENDPOINT=https://hf-mirror.com python3 -c "
                    f"\"from faster_whisper.utils import download_model; download_model('{self.model_size}')\"）"
                )
                self.last_result = self.error
            self.get_logger().error(self.error)
        self._publish_state()

    def _resolved_device(self):
        dev = self.audio_device.strip()
        if not dev:
            return None
        return int(dev) if dev.isdigit() else dev

    def _transcribe_waveform(self, waveform: np.ndarray, *, for_llm: bool = False) -> tuple[str, str]:
        if self.model is None:
            return "", "Whisper 模型尚未就绪"
        if for_llm:
            lang = self.llm_language or None
            init_prompt = LLM_ZH_INITIAL_PROMPT
        else:
            lang = "en"
            init_prompt = ENGLISH_INITIAL_PROMPT
        segments, _ = self.model.transcribe(
            waveform,
            language=lang,
            initial_prompt=init_prompt,
            beam_size=3,
            temperature=0.0,
            repetition_penalty=1.15,
            no_repeat_ngram_size=2,
            condition_on_previous_text=False,
            vad_filter=True,
            vad_parameters=dict(min_speech_duration_ms=150, min_silence_duration_ms=350),
        )
        segments = list(segments)
        text = " ".join(s.text.strip() for s in segments if s.text.strip()).strip()
        if not text:
            return "", "未检测到清晰语音" if for_llm else "未检测到清晰英文语音"
        min_lp = min(s.avg_logprob for s in segments)
        max_nsp = max(s.no_speech_prob for s in segments)
        if min_lp < self.min_avg_logprob or max_nsp > self.max_no_speech_prob:
            return text, f"置信度偏低已忽略 (logprob={min_lp:.2f}, no_speech={max_nsp:.2f})"
        return text, ""

    def _record_single_utterance(self) -> tuple[np.ndarray | None, str]:
        import sounddevice as sd
        block = max(1, int(0.1 * self.sample_rate))
        total_frames = int(self.record_seconds * self.sample_rate)
        pre_roll = deque(maxlen=3)
        chunks: list[np.ndarray] = []
        speech_frames = 0
        quiet_frames = 0
        recorded = 0
        started = False
        try:
            with sd.InputStream(
                samplerate=self.sample_rate, channels=1, dtype="int16",
                device=self._resolved_device(), blocksize=block,
            ) as stream:
                while recorded < total_frames and not self._stop_event.is_set():
                    chunk, _overflow = stream.read(min(block, total_frames - recorded))
                    chunk = chunk.copy()
                    recorded += len(chunk)
                    rms = float(np.sqrt(np.mean((chunk.astype(np.float32) / 32768.0) ** 2)))
                    if not started:
                        pre_roll.append(chunk)
                        if rms >= self.min_rms:
                            started = True
                            chunks.extend(pre_roll)
                            speech_frames += len(chunk)
                            quiet_frames = 0
                    else:
                        chunks.append(chunk)
                        if rms >= self.min_rms:
                            speech_frames += len(chunk)
                            quiet_frames = 0
                        else:
                            quiet_frames += len(chunk)
                            if (speech_frames >= self.min_speech_seconds * self.sample_rate
                                    and quiet_frames >= self.silence_seconds * self.sample_rate):
                                break
        except Exception as exc:
            return None, f"麦克风录音失败: {exc}"
        if not chunks or speech_frames < self.min_speech_seconds * self.sample_rate:
            return None, "未听到语音输入（请靠近麦克风清晰说出英文指令）"
        audio = np.concatenate(chunks, axis=0).reshape(-1).astype(np.float32) / 32768.0
        return audio, ""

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
        return True, ""

    def _call_set_param(self, name: str, value: float) -> tuple[bool, str]:
        return self._call_set_params({name: value})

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

    def _dispatch_command(self, cmd: ParsedVoiceCommand, transcript: str):
        with self.lock:
            self.last_transcript = transcript
            self.last_action = cmd.label_zh
            self.error = ""

        # Parameter tuning commands
        if cmd.action in ("slower", "faster"):
            cur = float(self.cup_status.get("motion_speed_scale", 1.0))
            delta = -0.20 if cmd.action == "slower" else 0.20
            new_val = round(max(0.5, min(2.5, cur + delta)), 2)
            ok, msg = self._call_set_param("motion_speed_scale", new_val)
            result = f"运动速度已调整为 {new_val * 100:.0f}%" if ok else f"速度调节失败: {msg}"
        elif cmd.action in ("mouth_closer", "mouth_further"):
            cur = float(self.cup_status.get("mouth_safety_distance_m", 0.10))
            delta = -0.02 if cmd.action == "mouth_closer" else 0.02
            new_val = round(max(0.06, min(0.18, cur + delta)), 3)
            ok, msg = self._call_set_param("mouth_safety_distance_m", new_val)
            result = f"近脸安全距已调整为 {new_val * 100:.0f} cm" if ok else f"安全距调节失败: {msg}"
        elif cmd.action in ("target_forward", "target_backward", "target_left", "target_right"):
            cur_xy = self.cup_status.get("place_target_xy_m", [0.26, 0.0])
            step = (
                cmd.distance_cm / 100.0
                if cmd.distance_cm is not None
                else float(self.cup_status.get("move_step_m", 0.08))
            )
            deltas = {
                "target_forward": (-step, 0.0),
                "target_backward": (step, 0.0),
                "target_left": (0.0, -step),
                "target_right": (0.0, step),
            }
            dx, dy = deltas[cmd.action]
            nx = round(max(-0.04, min(0.46, float(cur_xy[0]) + dx)), 4)
            ny = round(max(-0.25, min(0.25, float(cur_xy[1]) + dy)), 4)
            ok, msg = self._call_set_params({"target_x": nx, "target_y": ny})
            result = (
                f"绿点目标已移至 ({nx * 100:.1f}, {ny * 100:.1f}) cm"
                if ok
                else f"绿点目标移动失败: {msg}"
            )
        else:
            # Optional distance parameter for directional moves
            if cmd.distance_cm is not None:
                ok_p, msg_p = self._call_set_param("move_step_m", cmd.distance_cm / 100.0)
                if not ok_p:
                    with self.lock:
                        self.last_result = f"步长设置失败: {msg_p}"
                    self._publish_state()
                    return
            ok, msg = self._call_trigger(cmd.action)
            result = f"已执行：{msg}" if ok else f"未执行：{msg}"

        with self.lock:
            self.last_result = result
        self.get_logger().info(f"[Voice] {transcript!r} -> {cmd.action} ({cmd.label_zh}) => {result}")
        self._publish_state()

    def _handle_transcript(self, text: str, rejection: str = "", *, for_llm: bool = False):
        self.transcript_pub.publish(String(data=text))
        if rejection:
            with self.lock:
                self.last_transcript = text
                self.last_action = ""
                self.last_result = rejection
            self._publish_state()
            return
        if for_llm:
            # Always keep millisecond hard safety stop bypass before LLM.
            if check_hard_safety_stop(text):
                self._dispatch_command(
                    ParsedVoiceCommand("safety_stop", "软件急停", is_safety=True),
                    text,
                )
                return
            payload = json.dumps({"prompt": text, "auto_confirm": True, "source": "voice"}, ensure_ascii=False)
            self.llm_prompt_pub.publish(String(data=payload))
            with self.lock:
                self.last_transcript = text
                self.last_action = "转交本地大模型"
                self.last_result = f"已语音发送给大模型：「{text}」"
            self.get_logger().info(f"[Voice->LLM] {text!r}")
            self._publish_state()
            return
        cmd = parse_assistive_command(text, wake_word=self.wake_word)
        if cmd is None:
            with self.lock:
                self.last_transcript = text
                self.last_action = "未匹配指令"
                self.last_result = f"已忽略非指令语音：\"{text}\""
            self._publish_state()
            return
        self._dispatch_command(cmd, text)

    def _on_simulated_text(self, msg: String):
        text = msg.data.strip()
        if not text:
            return
        use_llm = self.route_to_llm
        if text.lower().startswith("llm:"):
            text = text[4:].strip()
            use_llm = True
        if not text:
            return
        threading.Thread(
            target=self._handle_transcript,
            args=(text, ""),
            kwargs={"for_llm": use_llm},
            daemon=True,
        ).start()

    def _single_listen_worker(self, *, for_llm: bool = False):
        try:
            with self.lock:
                self.mode = "listening_llm" if for_llm else "listening"
                self.error = ""
                self.last_result = (
                    "正在聆听大模型语音指令（请说中文或英文）…"
                    if for_llm else "正在聆听，请说英文指令…"
                )
            self._publish_state()

            waveform, err = self._record_single_utterance()
            if waveform is None:
                with self.lock:
                    self.last_result = err
                return
            with self.lock:
                self.mode = "transcribing"
                self.last_result = "正在离线 Whisper 识别…"
            self._publish_state()
            text, rej = self._transcribe_waveform(waveform, for_llm=for_llm)
            self._handle_transcript(text, rej, for_llm=for_llm)
        finally:
            with self.lock:
                self.mode = "continuous" if self.continuous else ("idle" if self.model_ready else "error")
            self._publish_state()

    def _continuous_loop(self):
        import sounddevice as sd
        block = max(1, int(0.1 * self.sample_rate))
        max_utterance_frames = int(4.5 * self.sample_rate)
        pre_roll = deque(maxlen=3)
        chunks: list[np.ndarray] = []
        speech_frames = 0
        quiet_frames = 0
        capturing = False

        try:
            with sd.InputStream(
                samplerate=self.sample_rate, channels=1, dtype="int16",
                device=self._resolved_device(), blocksize=block,
            ) as stream:
                while not self._continuous_stop.is_set() and not self._stop_event.is_set():
                    chunk, _overflow = stream.read(block)
                    chunk = chunk.copy()
                    rms = float(np.sqrt(np.mean((chunk.astype(np.float32) / 32768.0) ** 2)))
                    if not capturing:
                        pre_roll.append(chunk)
                        if rms >= self.min_rms:
                            capturing = True
                            chunks = list(pre_roll)
                            speech_frames = len(chunk)
                            quiet_frames = 0
                            with self.lock:
                                self.mode = "listening"
                                self.last_result = "检测到语音，正在接收…"
                            self._publish_state()
                    else:
                        chunks.append(chunk)
                        if rms >= self.min_rms:
                            speech_frames += len(chunk)
                            quiet_frames = 0
                        else:
                            quiet_frames += len(chunk)
                        total_len = sum(len(c) for c in chunks)
                        done_silence = (
                            speech_frames >= self.min_speech_seconds * self.sample_rate
                            and quiet_frames >= self.silence_seconds * self.sample_rate
                        )
                        if done_silence or total_len >= max_utterance_frames:
                            audio = np.concatenate(chunks, axis=0).reshape(-1).astype(np.float32) / 32768.0
                            capturing = False
                            chunks = []
                            pre_roll.clear()
                            if speech_frames >= self.min_speech_seconds * self.sample_rate:
                                with self.lock:
                                    self.mode = "transcribing"
                                self._publish_state()
                                text, rej = self._transcribe_waveform(audio, for_llm=self.route_to_llm)
                                self._handle_transcript(text, rej, for_llm=self.route_to_llm)
                            with self.lock:
                                self.mode = "continuous" if self.continuous else "idle"
                            self._publish_state()
        except Exception as exc:
            with self.lock:
                self.continuous = False
                self.mode = "error"
                self.error = f"持续语音监听异常: {exc}"
                self.last_result = self.error
            self.get_logger().error(self.error)
            self._publish_state()

    def _srv_listen(self, _req, res):
        return self._start_single_listen(res, for_llm=self.route_to_llm)

    def _srv_listen_llm(self, _req, res):
        return self._start_single_listen(res, for_llm=True)

    def _start_single_listen(self, res, *, for_llm: bool):
        with self.lock:
            if not self.model_ready:
                res.success, res.message = False, "离线 Whisper 模型仍在加载中，请稍候"
                return res
            if self.continuous:
                res.success, res.message = True, (
                    "当前已开启持续免手监听，请直接说话"
                    if for_llm else "当前已开启持续免手监听，请直接说英文指令"
                )
                return res
            if self._worker_thread and self._worker_thread.is_alive():
                res.success, res.message = False, "正在聆听或识别中，请稍候"
                return res
            self._worker_thread = threading.Thread(
                target=self._single_listen_worker,
                kwargs={"for_llm": for_llm},
                daemon=True,
            )
            self._worker_thread.start()
        res.success = True
        res.message = (
            "开始录音，请直接说出中文或英文指令（识别后自动交给本地大模型）"
            if for_llm else "开始录音，请清晰说出英文指令（如 drink / tray / left / stop）"
        )
        return res

    def _srv_toggle_continuous(self, _req, res):
        with self.lock:
            if not self.model_ready:
                res.success, res.message = False, "离线 Whisper 模型仍在加载中，请稍候"
                return res
            if self.continuous:
                self.continuous = False
                self._continuous_stop.set()
                self.mode = "idle"
                self.last_result = "已关闭持续免手语音监听"
                res.success, res.message = True, self.last_result
            else:
                self.continuous = True
                self._continuous_stop.clear()
                self.mode = "continuous"
                self.error = ""
                self.last_result = "持续免手监听已开启，可直接说英文指令（含急停 stop）"
                self._continuous_thread = threading.Thread(target=self._continuous_loop, daemon=True)
                self._continuous_thread.start()
                res.success, res.message = True, self.last_result
        self._publish_state()
        return res

    def destroy_node(self):
        self._stop_event.set()
        self._continuous_stop.set()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = AssistiveVoiceNode()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
