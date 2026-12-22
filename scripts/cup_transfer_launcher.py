#!/usr/bin/env python3
"""Interactive mode-switching supervisor for B601 DM cup transfer (defaults to real hardware with sim fallback).

Tries to connect real hardware + cameras on startup and falls back automatically to MuJoCo + MoveIt 2 + RViz
simulation if hardware or overhead camera is not detected. Exposes /cup_transfer/connect_hardware* and
/cup_transfer/switch_simulation Trigger services (plus terminal keys d/o/s/q) for same-window mode switching.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import select
import shutil
import signal
import subprocess
import sys
import threading
import time

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rebotarm_msgs.msg import ArmStatus
from std_msgs.msg import String
from std_srvs.srv import Trigger


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CALIBRATION_DIR = PROJECT_DIR / "config/calibration"
USER_SETTINGS_FILE = PROJECT_DIR / "build/cup-transfer-user-settings.json"


def _resolve_calibration_file(filename: str) -> Path:
    """Prefer local build/<filename> overrides, falling back to tracked config/calibration/<filename>."""
    local_path = PROJECT_DIR / "build" / filename
    if local_path.is_file():
        return local_path
    default_path = DEFAULT_CALIBRATION_DIR / filename
    if default_path.is_file():
        return default_path
    return local_path


def _ensure_user_settings_file() -> Path:
    """Seed build/cup-transfer-user-settings.json from tracked defaults on fresh clones."""
    if not USER_SETTINGS_FILE.is_file():
        default_settings = DEFAULT_CALIBRATION_DIR / "cup-transfer-user-settings.json"
        if default_settings.is_file():
            try:
                USER_SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(default_settings, USER_SETTINGS_FILE)
            except Exception:
                return default_settings
    return USER_SETTINGS_FILE


def _driver_pid_file() -> Path:
    domain = os.environ.get("ROS_DOMAIN_ID", "0").strip() or "0"
    return Path(f"/tmp/rebotarm_driver_domain_{domain}.pid")


def _kill_pid_group(pid: int, *, wait_sec: float = 2.5):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return
    except Exception:
        return
    try:
        pgid = os.getpgid(pid)
    except Exception:
        pgid = None
    for sig, timeout in ((signal.SIGINT, wait_sec), (signal.SIGTERM, 1.5), (signal.SIGKILL, 1.0)):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        try:
            if pgid is not None:
                os.killpg(pgid, sig)
            else:
                os.kill(pid, sig)
        except Exception:
            try:
                os.kill(pid, sig)
            except Exception:
                pass
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.1)


def _stop_driver_by_pid_file():
    pid_path = _driver_pid_file()
    if not pid_path.exists():
        return
    try:
        old_pid = int(pid_path.read_text(encoding="utf-8").strip())
    except Exception:
        old_pid = None
    if old_pid:
        _kill_pid_group(old_pid, wait_sec=2.0)
    try:
        pid_path.unlink(missing_ok=True)
    except Exception:
        pass


def _stop_any_rebotarm_driver():
    """Terminate any orphaned reBotArmController / driver.launch.py left over from earlier sessions."""
    _stop_driver_by_pid_file()
    for pattern in ("rebotarm_bringup driver.launch.py", "reBotArmController"):
        try:
            res = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True, timeout=2.0)
            for line in res.stdout.splitlines():
                pid = int(line.strip())
                if pid != os.getpid():
                    _kill_pid_group(pid, wait_sec=2.0)
        except Exception:
            pass


def find_overhead_camera() -> str:
    by_id = Path("/dev/v4l/by-id")
    if not by_id.is_dir():
        return ""
    for candidate in sorted(by_id.glob("*JYU2C*video-index0")):
        if candidate.exists():
            return str(candidate)
    return ""


def _parse_rviz_extra_args(extra_args: list[str]) -> tuple[bool, list[str]]:
    use_rviz = True
    filtered: list[str] = []
    for arg in extra_args:
        if arg.startswith("use_rviz:="):
            val = arg.split(":=", 1)[1].strip().lower()
            use_rviz = val in ("true", "1", "yes")
        else:
            filtered.append(arg)
    return use_rviz, filtered


class CupTransferSupervisor(Node):
    def __init__(self, *, vision_mode: str, initial_target: str, extra_args: list[str]):
        super().__init__("cup_transfer_mode_manager")
        self.vision_mode = vision_mode  # "dual" | "overhead"
        self.use_rviz, self.extra_args = _parse_rviz_extra_args(list(extra_args))
        self.lock = threading.RLock()
        self.proc_lock = threading.Lock()
        self.current_target = "stopped"  # "sim" | "real" | "stopped"
        self.switching = False
        self.should_exit = threading.Event()
        self.rviz_proc: subprocess.Popen | None = None
        self.launch_proc: subprocess.Popen | None = None
        self.driver_proc: subprocess.Popen | None = None
        self.driver_arm_status: ArmStatus | None = None

        cb = ReentrantCallbackGroup()
        self.stop_client = self.create_client(Trigger, "/cup_transfer/safety_stop", callback_group=cb)
        self.mode_state_pub = self.create_publisher(
            String,
            "/cup_transfer/mode_state",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.create_subscription(
            ArmStatus,
            "/rebotarm/arm_status",
            self._on_driver_status,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
            callback_group=cb,
        )
        self.create_service(Trigger, "/cup_transfer/connect_hardware", self._srv_connect_hw, callback_group=cb)
        self.create_service(Trigger, "/cup_transfer/connect_hardware_dual", self._srv_connect_hw_dual, callback_group=cb)
        self.create_service(Trigger, "/cup_transfer/connect_hardware_overhead", self._srv_connect_hw_overhead, callback_group=cb)
        self.create_service(Trigger, "/cup_transfer/switch_simulation", self._srv_switch_sim, callback_group=cb)

        self._start_initial(initial_target)
        self.create_timer(0.5, self._monitor_child)

    def _publish_mode_state(
        self,
        *,
        switching: bool,
        target: str | None = None,
        vision_mode: str | None = None,
        message: str = "",
    ):
        payload = {
            "switching": bool(switching),
            "target": target or self.current_target,
            "vision_mode": vision_mode or self.vision_mode,
            "message": message,
        }
        try:
            self.mode_state_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))
        except Exception:
            pass

    @staticmethod
    def _rviz_config_path() -> Path:
        try:
            cfg = Path(get_package_share_directory("rebotarm_assistive_sim")) / "rviz/cup_transfer.rviz"
            if cfg.is_file():
                return cfg
        except Exception:
            pass
        return PROJECT_DIR / "src/rebotarm_assistive_sim/rviz/cup_transfer.rviz"

    def _ensure_rviz(self):
        if not self.use_rviz or self.should_exit.is_set():
            return
        if self.rviz_proc is not None and self.rviz_proc.poll() is None:
            return
        rviz_cfg = self._rviz_config_path()
        self.rviz_proc = subprocess.Popen(
            ["rviz2", "-d", str(rviz_cfg)],
            cwd=str(PROJECT_DIR),
            start_new_session=True,
        )

    def _start_initial(self, target: str):
        if target == "real":
            ok, msg = self.switch_to_hardware(initial=True)
            if not ok:
                print(f"\n[警告] {msg}", flush=True)
                print("[提示] 自动回退到仿真模式，接好硬件后可在 RViz 面板点击「连接真机」或按 r 键切换。\n", flush=True)
                self.switch_to_simulation()
        else:
            self.switch_to_simulation()

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen | None, *, wait_sec: float = 2.5):
        if proc is None or proc.poll() is not None:
            return
        try:
            pgid = os.getpgid(proc.pid)
        except Exception:
            pgid = None
        for sig, timeout in ((signal.SIGINT, wait_sec), (signal.SIGTERM, 1.5), (signal.SIGKILL, 1.0)):
            if proc.poll() is not None:
                return
            try:
                if pgid is not None:
                    os.killpg(pgid, sig)
                else:
                    proc.send_signal(sig)
            except Exception:
                try:
                    proc.send_signal(sig)
                except Exception:
                    pass
            deadline = time.monotonic() + timeout
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.1)

    def _on_driver_status(self, msg: ArmStatus):
        self.driver_arm_status = msg

    def _controller_online(self) -> bool:
        try:
            nodes = self.get_node_names()
            return "reBotArmController" in nodes
        except Exception:
            return False

    def _ensure_driver(self) -> tuple[bool, str]:
        if self._controller_online():
            state = (self.driver_arm_status.state_machine if self.driver_arm_status is not None else "")
            if state == "SAFETY_FAULT":
                print("[reBotArm] 检测到已有 /reBotArmController 处于故障态 (SAFETY_FAULT)，正在自动重启真机驱动...", flush=True)
                self._terminate_proc(self.driver_proc, wait_sec=2.5)
                self.driver_proc = None
                _stop_any_rebotarm_driver()
                self.driver_arm_status = None
                time.sleep(0.5)
            else:
                print("[reBotArm] 检测到 /reBotArmController 已在运行且状态正常，直接复用。", flush=True)
                return True, "复用已有真机驱动"
        print("[reBotArm] 正在自动识别串口并启动 B601 DM 真机驱动...", flush=True)
        proc = subprocess.Popen(
            ["ros2", "launch", "rebotarm_bringup", "driver.launch.py"],
            cwd=str(PROJECT_DIR),
            start_new_session=True,
        )
        self.driver_proc = proc
        try:
            _driver_pid_file().write_text(str(proc.pid), encoding="utf-8")
        except Exception:
            pass
        for _ in range(30):
            if proc.poll() is not None:
                self.driver_proc = None
                _driver_pid_file().unlink(missing_ok=True)
                return False, "真机驱动启动失败，请检查机械臂 24V 电源与 USB 串口连接。"
            if self._controller_online():
                return True, "真机驱动已上线"
            time.sleep(0.5)
        self._terminate_proc(proc, wait_sec=3.0)
        self.driver_proc = None
        _driver_pid_file().unlink(missing_ok=True)
        return False, "等待真机驱动 /reBotArmController 超时，请检查电源与 USB 串口。"

    def _launch_args_for(self, target: str, overhead_cam: str = "") -> list[str]:
        profile = "sim" if target == "sim" else ("real_dual" if self.vision_mode == "dual" else "real_overhead")
        settings_file = _ensure_user_settings_file()
        if target == "sim":
            args = [
                "execute_hardware:=false",
                "sync_hardware:=false",
                "auto_start:=false",
                "use_rviz:=false",
                "use_moveit:=true",
                "auto_home_after_transfer:=true",
                f"user_settings_file:={settings_file}",
                f"user_settings_profile:={profile}",
            ]
        else:
            args = [
                "execute_hardware:=true",
                "auto_start:=false",
                "use_rviz:=false",
                f"camera_device:={overhead_cam}",
                f"calibration_file:={_resolve_calibration_file('overhead-table-calibration-current.json')}",
                f"aruco_layout_file:={_resolve_calibration_file('aruco_table_layout.json')}",
                "grasp_close_margin_m:=0.009",
                "grasp_radial_offset_m:=0.0",
                "allow_soft_cup_grasp:=true",
                "auto_home_after_transfer:=true",
                f"user_settings_file:={settings_file}",
                f"user_settings_profile:={profile}",
            ]
            if self.vision_mode == "dual":
                args += [
                    "wrist_camera_device:=auto",
                    f"wrist_ibvs_calibration_file:={_resolve_calibration_file('wrist-ibvs-calibration.json')}",
                    "grasp_z_offset_m:=0.045",
                    "place_z_offset_m:=0.037",
                    "pour_radial_offset_m:=-0.015",
                ]
                steep_cal = _resolve_calibration_file("wrist-ibvs-calibration-45.json")
                if steep_cal.is_file():
                    args.append(f"wrist_ibvs_steep_calibration_file:={steep_cal}")
                wrist_ext = _resolve_calibration_file("wrist-camera-extrinsics.json")
                args.append(f"wrist_extrinsics_file:={wrist_ext}")
        return args + self.extra_args

    def _spawn_cup_transfer(self, target: str, overhead_cam: str = ""):
        if self.should_exit.is_set():
            return
        self._ensure_rviz()
        args = self._launch_args_for(target, overhead_cam)
        cmd = ["ros2", "launch", "rebotarm_assistive_sim", "cup_transfer.launch.py", *args]
        print("", flush=True)
        print("==================================================", flush=True)
        if target == "sim":
            print(f"  reBot Arm B601 DM 仿真模式 (MoveIt 2 + MuJoCo + RViz)", flush=True)
            print("  提示: 在 RViz 左侧选择单/双相机并点击「连接真机」，或在本终端按 d(双相机)/o(单相机) 回车切换", flush=True)
        else:
            desc = "双相机：顶视 ArUco + 腕部 IBVS" if self.vision_mode == "dual" else "单相机：纯顶视 ArUco"
            print(f"  reBot Arm B601 DM 真机模式 ({desc})", flush=True)
            print(f"  顶部相机: {overhead_cam}", flush=True)
            print("  提示: 可在 RViz 左侧切换单/双相机或点击「切回仿真」，或在终端按 s 回车切回仿真", flush=True)
        print("==================================================", flush=True)
        self.launch_proc = subprocess.Popen(cmd, cwd=str(PROJECT_DIR), start_new_session=True)
        self.current_target = target

    def _stop_current_launch(self, *, stop_driver: bool = False):
        if self.current_target == "real" and self.stop_client.service_is_ready():
            try:
                fut = self.stop_client.call_async(Trigger.Request())
                deadline = time.monotonic() + 1.5
                while not fut.done() and time.monotonic() < deadline:
                    time.sleep(0.05)
            except Exception:
                pass
        self._terminate_proc(self.launch_proc, wait_sec=2.5)
        self.launch_proc = None
        if stop_driver:
            self._terminate_proc(self.driver_proc, wait_sec=2.5)
            self.driver_proc = None
            _stop_driver_by_pid_file()

    def switch_to_simulation(self) -> tuple[bool, str]:
        with self.lock:
            if self.switching:
                return False, "正在切换运行模式，请稍候"
            if self.current_target == "sim" and self.launch_proc and self.launch_proc.poll() is None:
                return True, "当前已在仿真模式"
            self.switching = True
        self._publish_mode_state(switching=True, target="sim", message="正在当前窗口切回仿真模式，请稍候…")
        try:
            with self.proc_lock:
                self._stop_current_launch(stop_driver=True)
                self._spawn_cup_transfer("sim")
            return True, "已切换至仿真模式（当前窗口自动刷新）"
        finally:
            with self.lock:
                self.switching = False
            self._publish_mode_state(switching=False)

    def switch_to_hardware(self, *, initial: bool = False, vision_mode: str | None = None) -> tuple[bool, str]:
        requested_mode = vision_mode if vision_mode in ("dual", "overhead") else self.vision_mode
        overhead_cam = find_overhead_camera()
        if not overhead_cam:
            return False, "未找到顶部相机 (JoyandAI JYU2C-2083)，请先接好顶部相机 USB。"
        with self.lock:
            if self.switching:
                return False, "正在切换运行模式，请稍候"
            if (self.current_target == "real" and self.vision_mode == requested_mode
                    and self.launch_proc and self.launch_proc.poll() is None):
                return True, f"当前已连接真机（{'双相机' if requested_mode == 'dual' else '单相机纯顶视'}）"
            self.switching = True
        try:
            ok, msg = self._ensure_driver()
            if not ok:
                with self.lock:
                    self.switching = False
                return False, msg
            self.vision_mode = requested_mode
            mode_label = "双相机（顶视+腕部）" if requested_mode == "dual" else "单相机（纯顶视）"
            if initial:
                self._publish_mode_state(
                    switching=True,
                    target="real",
                    vision_mode=requested_mode,
                    message=f"正在启动真机 · {mode_label}…",
                )
                with self.proc_lock:
                    self._stop_current_launch(stop_driver=False)
                    self._spawn_cup_transfer("real", overhead_cam)
                with self.lock:
                    self.switching = False
                self._publish_mode_state(switching=False)
                return True, f"真机驱动与相机已就绪，正在启动{mode_label}真机模式"

            # Keep the existing RViz window open and swap only the backend launch nodes asynchronously.
            self._publish_mode_state(
                switching=True,
                target="real",
                vision_mode=requested_mode,
                message=f"正在当前窗口切换至真机 · {mode_label}，请稍候…",
            )

            def _deferred_restart():
                time.sleep(0.05)
                try:
                    with self.proc_lock:
                        self._stop_current_launch(stop_driver=False)
                        self._spawn_cup_transfer("real", overhead_cam)
                finally:
                    with self.lock:
                        self.switching = False
                    self._publish_mode_state(switching=False)

            threading.Thread(target=_deferred_restart, daemon=True).start()
            return True, f"硬件与相机已就绪，正在当前窗口切换至真机 · {mode_label}…"
        except Exception as exc:
            with self.lock:
                self.switching = False
            self._publish_mode_state(switching=False)
            return False, str(exc)

    def _srv_connect_hw(self, _req, res):
        ok, msg = self.switch_to_hardware(initial=False)
        res.success, res.message = ok, msg
        return res

    def _srv_connect_hw_dual(self, _req, res):
        ok, msg = self.switch_to_hardware(initial=False, vision_mode="dual")
        res.success, res.message = ok, msg
        return res

    def _srv_connect_hw_overhead(self, _req, res):
        ok, msg = self.switch_to_hardware(initial=False, vision_mode="overhead")
        res.success, res.message = ok, msg
        return res

    def _srv_switch_sim(self, _req, res):
        with self.lock:
            if self.switching:
                res.success, res.message = False, "正在切换运行模式，请稍候"
                return res
            if self.current_target == "sim" and self.launch_proc and self.launch_proc.poll() is None:
                res.success, res.message = True, "当前已在仿真模式"
                return res
            self.switching = True

        self._publish_mode_state(switching=True, target="sim", message="正在当前窗口断开真机并切回仿真模式，请稍候…")

        def _deferred():
            time.sleep(0.05)
            try:
                with self.proc_lock:
                    self._stop_current_launch(stop_driver=True)
                    self._spawn_cup_transfer("sim")
            finally:
                with self.lock:
                    self.switching = False
                self._publish_mode_state(switching=False)

        threading.Thread(target=_deferred, daemon=True).start()
        res.success, res.message = True, "正在当前窗口断开真机并切回仿真模式…"
        return res

    def _monitor_child(self):
        with self.lock:
            if self.rviz_proc is not None:
                rviz_code = self.rviz_proc.poll()
                if rviz_code is not None:
                    print(f"\n[reBotArm] RViz 窗口已关闭 (code={rviz_code})，正在退出系统。", flush=True)
                    self.should_exit.set()
                    return
            if self.switching or self.launch_proc is None:
                return
            code = self.launch_proc.poll()
            if code is not None:
                print(f"\n[reBotArm] 后台任务进程已退出 (code={code})。", flush=True)
                self.should_exit.set()

    def shutdown(self):
        self.should_exit.set()
        with self.lock:
            self.switching = True
        with self.proc_lock:
            self._stop_current_launch(stop_driver=True)
            self._terminate_proc(self.rviz_proc, wait_sec=2.5)
            self.rviz_proc = None


def _stdin_loop(supervisor: CupTransferSupervisor):
    if not sys.stdin or not sys.stdin.isatty():
        return
    print("[快捷控制] 在本终端输入后按回车：d = 连接真机(双相机) | o = 连接真机(单相机纯顶视) | s = 切回仿真 | q = 退出\n", flush=True)
    while not supervisor.should_exit.is_set():
        ready, _, _ = select.select([sys.stdin], [], [], 0.3)
        if not ready:
            continue
        line = sys.stdin.readline()
        if not line:
            break
        cmd = line.strip().lower()
        if cmd in ("d", "dual", "r", "real"):
            ok, msg = supervisor.switch_to_hardware(initial=False, vision_mode="dual")
            print(f"[切换真机·双相机] {'成功' if ok else '失败'}: {msg}", flush=True)
        elif cmd in ("o", "overhead"):
            ok, msg = supervisor.switch_to_hardware(initial=False, vision_mode="overhead")
            print(f"[切换真机·单相机] {'成功' if ok else '失败'}: {msg}", flush=True)
        elif cmd in ("s", "sim"):
            ok, msg = supervisor.switch_to_simulation()
            print(f"[切换仿真] {'成功' if ok else '失败'}: {msg}", flush=True)
        elif cmd in ("q", "quit", "exit"):
            supervisor.should_exit.set()
            break


def _pid_file() -> Path:
    domain = os.environ.get("ROS_DOMAIN_ID", "0").strip() or "0"
    return Path(f"/tmp/rebotarm_cup_transfer_domain_{domain}.pid")


def _stop_previous_instance():
    pid_path = _pid_file()
    if not pid_path.exists():
        _stop_driver_by_pid_file()
        return
    try:
        old_pid = int(pid_path.read_text(encoding="utf-8").strip())
    except Exception:
        old_pid = None
    if old_pid and old_pid != os.getpid():
        try:
            os.kill(old_pid, 0)
            print(f"[reBotArm] 检测到已有抓杯系统实例 (PID {old_pid})，正在自动关闭旧实例避免画面闪烁与冲突...", flush=True)
            os.kill(old_pid, signal.SIGTERM)
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                try:
                    os.kill(old_pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
        except ProcessLookupError:
            pass
        except Exception:
            pass
    _stop_driver_by_pid_file()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dual", "overhead"), default="dual")
    parser.add_argument("--target", choices=("sim", "real"), default="real")
    args, extra = parser.parse_known_args()

    _stop_previous_instance()
    pid_path = _pid_file()
    try:
        pid_path.write_text(str(os.getpid()), encoding="utf-8")
    except Exception:
        pass

    rclpy.init()
    supervisor = CupTransferSupervisor(vision_mode=args.mode, initial_target=args.target, extra_args=extra)
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(supervisor)

    def _sig(_signum, _frame):
        supervisor.should_exit.set()

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, _sig)

    stdin_thread = threading.Thread(target=_stdin_loop, args=(supervisor,), daemon=True)
    stdin_thread.start()

    try:
        while rclpy.ok() and not supervisor.should_exit.is_set():
            executor.spin_once(timeout_sec=0.1)
    finally:
        supervisor.shutdown()
        executor.shutdown()
        supervisor.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        try:
            if pid_path.exists() and pid_path.read_text(encoding="utf-8").strip() == str(os.getpid()):
                pid_path.unlink()
        except Exception:
            pass
    _stop_driver_by_pid_file()


if __name__ == "__main__":
    main()
