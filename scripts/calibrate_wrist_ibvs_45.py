#!/usr/bin/env python3
"""Guided 45-degree close-range wrist-camera IBVS calibration for B601 DM.

Moves the arm to the 45-degree grasp pose so the user can center the cup
between the open fingertips, lifts straight up to the 45-degree observation
height (z = 190 mm, view_offset_xy = (0, 0)), captures 5 wrist-camera samples
(center + +/-30 mm along X and Y), fits the local pixel-to-base Jacobian,
saves build/wrist-ibvs-calibration-45.json, and smoothly returns to HOME.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory, GripperCommand
import cv2
import mujoco
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rebotarm_msgs.msg import ArmStatus
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
import yaml

from rebotarm_assistive_sim.moveit_transfer import HOME
from rebotarm_assistive_sim.physics import ARM_JOINTS, OPEN, CupTransfer
from rebotarm_vision.camera_selection import select_camera
from rebotarm_vision.wrist_cup_detector import WristCupDetector, WristIBVSCalibration, annotate_wrist


PROJECT_DIR = Path(__file__).resolve().parents[1]
METRES_PER_MOTOR_RAD = 0.01


def _duration(seconds: float) -> Duration:
    sec = int(math.floor(seconds))
    nanosec = int(round((seconds - sec) * 1_000_000_000))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    return Duration(sec=sec, nanosec=nanosec)


def _cosine_trajectory(q_start: np.ndarray, q_goal: np.ndarray, duration_s: float, steps: int = 30) -> JointTrajectory:
    traj = JointTrajectory()
    traj.joint_names = list(ARM_JOINTS)
    for i in range(1, steps + 1):
        u = i / steps
        s = 0.5 * (1.0 - math.cos(math.pi * u))
        q = q_start + s * (q_goal - q_start)
        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in q]
        pt.time_from_start = _duration(duration_s * u)
        traj.points.append(pt)
    return traj


def compute_calibration_waypoints(
    urdf_path: Path,
    *,
    x_m: float = 0.235,
    y_m: float = 0.0,
    grasp_z_m: float = 0.090,
    obs_z_m: float = 0.215,
    view_offset_x_m: float = -0.055,
    pitch_deg: float = 45.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, CupTransfer]:
    """Solve DM IK for (q_obs, q_lift, q_grasp) and verify table clearance in MuJoCo."""
    sim = CupTransfer(
        Path(urdf_path), (x_m, y_m), (0.35, 0.135),
        local_plan=False, moveit_home=True, table_only=True,
    )
    limits = np.array([sim.model.joint(name).range for name in ARM_JOINTS])
    data = mujoco.MjData(sim.model)
    data.qpos[sim.finger_qpos] = (OPEN, -OPEN)

    yaw_rad = math.atan2(y_m, x_m)
    ori = Rotation.from_euler("ZY", [math.degrees(yaw_rad), float(pitch_deg)], degrees=True).as_matrix()
    seed = np.array([yaw_rad, -0.85, -1.0, 0.35, 0.0, 0.0], dtype=np.float64)

    obs_x_m = x_m + view_offset_x_m
    q_obs = sim._solve(np.array([obs_x_m, y_m, obs_z_m]), ori, seed, data, limits)
    q_lift = sim._solve(np.array([x_m, y_m, obs_z_m]), ori, q_obs, data, limits)
    q_grasp = sim._solve(np.array([x_m, y_m, grasp_z_m]), ori, q_lift, data, limits)

    for label, a, b in (
        ("HOME->obs", HOME, q_obs),
        ("obs->lift", q_obs, q_lift),
        ("lift->grasp", q_lift, q_grasp),
        ("grasp->lift", q_grasp, q_lift),
        ("lift->obs", q_lift, q_obs),
    ):
        samples = np.linspace(a, b, 40)
        if collision := sim.sweep_collision(samples, data, environment_only=True):
            raise RuntimeError(f"标定路径 {label} 存在桌面碰撞：{collision}")
    return q_obs, q_lift, q_grasp, sim


class CalibArmClient(Node):
    def __init__(self, arm_namespace: str = "rebotarm"):
        super().__init__("wrist_ibvs_45_calibrator")
        self.prefix = "/" + arm_namespace.strip("/")
        self.cb = ReentrantCallbackGroup()
        self.arm_state: tuple[float, np.ndarray] | None = None
        self.status: tuple[float, ArmStatus] | None = None

        path = Path(get_package_share_directory("rebotarm_bringup")) / "config/rebotarm_hardware.yaml"
        limits = yaml.safe_load(path.read_text(encoding="utf-8"))["models"]["dm"]["overrides"]["gripper"]["position_limits"]
        self.gripper_zero_m = float(limits["max_open_finger_m"]) + METRES_PER_MOTOR_RAD * float(limits["max_open"])

        self.arm = ActionClient(self, FollowJointTrajectory, self.prefix + "/follow_joint_trajectory", callback_group=self.cb)
        self.jaw = ActionClient(self, GripperCommand, self.prefix + "/gripper/command", callback_group=self.cb)
        self.stop_client = self.create_client(Trigger, self.prefix + "/safety_stop", callback_group=self.cb)

        self.create_subscription(
            JointState, self.prefix + "/joint_states", self._on_joints,
            qos_profile_sensor_data, callback_group=self.cb,
        )
        self.create_subscription(
            ArmStatus, self.prefix + "/arm_status",
            lambda msg: setattr(self, "status", (time.monotonic(), msg)),
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
            callback_group=self.cb,
        )

    def _on_joints(self, msg: JointState):
        pos = dict(zip(msg.name, msg.position))
        if all(j in pos and math.isfinite(pos[j]) for j in ARM_JOINTS):
            self.arm_state = (time.monotonic(), np.array([pos[j] for j in ARM_JOINTS], dtype=np.float64))

    def controller_online(self) -> bool:
        try:
            return "reBotArmController" in self.get_node_names()
        except Exception:
            return False

    def wait_ready(self, timeout_s: float = 15.0):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if (
                self.arm.server_is_ready()
                and self.jaw.server_is_ready()
                and self.arm_state is not None
                and self.status is not None
                and time.monotonic() - self.arm_state[0] < 0.5
            ):
                st = self.status[1]
                if st.enabled and st.control_loop_active and not st.error_codes and st.state_machine == "IDLE":
                    return
            time.sleep(0.1)
        st_desc = "无状态" if self.status is None else f"{self.status[1].state_machine}, errors={list(self.status[1].error_codes)}"
        raise RuntimeError(f"等待真机控制器就绪超时（当前状态：{st_desc}）。请确认急停未按下、电机已使能且处于 IDLE。")

    def current_joints(self) -> np.ndarray:
        if self.arm_state is None or time.monotonic() - self.arm_state[0] > 0.6:
            raise RuntimeError("真机关节反馈超时")
        return self.arm_state[1].copy()

    def _wait_future(self, future, timeout_s: float, label: str):
        deadline = time.monotonic() + timeout_s
        while not future.done():
            if time.monotonic() > deadline:
                raise RuntimeError(f"{label} 超时")
            time.sleep(0.02)
        res = future.result()
        if res is None:
            raise RuntimeError(f"{label} 无返回")
        return res

    def open_gripper(self):
        motor_pos = (self.gripper_zero_m - OPEN) / METRES_PER_MOTOR_RAD
        goal = GripperCommand.Goal()
        goal.command.position = float(motor_pos)
        goal.command.max_effort = 2.5
        handle = self._wait_future(self.jaw.send_goal_async(goal), 5.0, "张开夹爪目标发送")
        if not handle.accepted:
            raise RuntimeError("真机拒绝张开夹爪命令")
        self._wait_future(handle.get_result_async(), 6.0, "张开夹爪执行")

    def move_to(self, q_goal: np.ndarray, duration_s: float):
        q_start = self.current_joints()
        max_delta = float(np.max(np.abs(q_goal - q_start)))
        if max_delta < 0.004:
            return
        dur = max(float(duration_s), max_delta / 0.45)
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = _cosine_trajectory(q_start, q_goal, dur, steps=max(20, int(dur * 15)))
        handle = self._wait_future(self.arm.send_goal_async(goal), 5.0, "发送机械臂轨迹")
        if not handle.accepted:
            raise RuntimeError("真机控制器拒绝轨迹目标")
        res = self._wait_future(handle.get_result_async(), dur + 6.0, "执行机械臂轨迹")
        if res.result.error_code != 0:
            raise RuntimeError(f"机械臂轨迹执行失败 (error_code={res.result.error_code}, {res.result.error_string})")

    def emergency_stop(self):
        if self.stop_client.service_is_ready():
            try:
                fut = self.stop_client.call_async(Trigger.Request())
                self._wait_future(fut, 1.5, "急停")
            except Exception:
                pass


def _terminate_proc(proc: subprocess.Popen | None):
    if proc is None or proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
    except Exception:
        pgid = None
    for sig, timeout in ((signal.SIGINT, 2.5), (signal.SIGTERM, 1.5), (signal.SIGKILL, 1.0)):
        if proc.poll() is not None:
            return
        try:
            if pgid is not None:
                os.killpg(pgid, sig)
            else:
                proc.send_signal(sig)
        except Exception:
            pass
        deadline = time.monotonic() + timeout
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.1)


def _open_wrist_camera(device: str, width: int, height: int):
    source = select_camera("manual" if device else "real", device)
    capture = cv2.VideoCapture(source, cv2.CAP_V4L2)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(
            f"无法打开腕部 RealSense 相机 ({source})。\n"
            "如果当前开着 RViz / start_cup_transfer.sh，请先关闭它释放相机后再运行本标定脚本！"
        )
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_FPS, 30)
    ok, frame = capture.read()
    if not ok or frame is None:
        capture.release()
        raise RuntimeError(
            f"腕部相机 ({source}) 已打开但读不到画面，可能正被其他程序占用。请先关闭 RViz 后重试。"
        )
    return capture, source


def _capture_stable_center(
    capture,
    detector: WristCupDetector,
    window: str,
    overlay_text: str,
    cn_prompt: str,
    *,
    samples: int = 12,
    ref_px: tuple[float, float] | None = None,
):
    print(f"\n>>> {cn_prompt}", flush=True)
    while True:
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError("腕部相机画面中断")
        det = detector.detect(frame)
        vis = annotate_wrist(frame, det)
        if ref_px is not None:
            rx, ry = int(round(ref_px[0])), int(round(ref_px[1]))
            cv2.drawMarker(vis, (rx, ry), (255, 200, 60), cv2.MARKER_CROSS, 24, 2, cv2.LINE_AA)
        cv2.rectangle(vis, (8, vis.shape[0] - 44), (vis.shape[1] - 8, vis.shape[0] - 8), (24, 26, 31), -1)
        cv2.putText(vis, overlay_text, (14, vis.shape[0] - 19), cv2.FONT_HERSHEY_SIMPLEX,
                    0.50, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(window, vis)
        key = cv2.waitKey(15) & 0xFF
        if key in (27, ord("q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            return None, None
        if key == 32:  # Space
            pts = []
            for _ in range(samples * 3):
                ok, f = capture.read()
                if not ok:
                    continue
                d = detector.detect(f)
                if d is not None:
                    pts.append(d.center_px)
                if len(pts) >= samples:
                    break
            if len(pts) < samples:
                print("  [提示] 未稳定检测到橘色杯子，请确保杯子完整在视野内且光线清晰后重试按【空格】。", flush=True)
                continue
            mean_px = tuple(np.median(np.asarray(pts), axis=0).tolist())
            h, w = frame.shape[:2]
            print(f"  [已采集] ({mean_px[0]:.2f}, {mean_px[1]:.2f}) px", flush=True)
            return mean_px, (w, h)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="", help="Optional wrist camera device path (auto-detects RealSense RGB)")
    parser.add_argument("--x-mm", type=float, default=235.0, help="Calibration cup X position in mm (default: 235)")
    parser.add_argument("--grasp-z-mm", type=float, default=90.0, help="45-deg grasp TCP Z height in mm (default: 90)")
    parser.add_argument("--obs-z-mm", type=float, default=215.0, help="45-deg observation TCP Z height in mm (default: 215)")
    parser.add_argument("--view-offset-x-mm", type=float, default=-55.0,
                        help="Observation radial pullback from cup in mm so cup sits in center of wrist FOV (default: -55)")
    parser.add_argument("--pitch-deg", type=float, default=45.0, help="Observation & grasp pitch in deg (default: 45)")
    parser.add_argument("--step-mm", type=float, default=30.0, help="Cup slide step in mm along +/-X, +/-Y (default: 30)")
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "build/wrist-ibvs-calibration-45.json")
    args = parser.parse_args()

    bringup = Path(get_package_share_directory("rebotarm_bringup"))
    urdf_path = bringup / "description/DM/urdf/ReBot_Arm_DM.urdf"

    print("============================================================", flush=True)
    print(f"  reBot Arm B601 DM · {args.pitch_deg:.0f}° 腕部 IBVS 引导标定", flush=True)
    print("============================================================", flush=True)

    # 1. Verify wrist camera is free before touching hardware
    capture, source = _open_wrist_camera(args.device, 640, 480)
    print(f"[1/4] 腕部相机就绪: {source}", flush=True)

    # 2. Pre-solve DM IK and verify table clearance in MuJoCo
    q_obs, q_lift, q_grasp, _ = compute_calibration_waypoints(
        urdf_path,
        x_m=args.x_mm / 1000.0,
        y_m=0.0,
        grasp_z_m=args.grasp_z_mm / 1000.0,
        obs_z_m=args.obs_z_mm / 1000.0,
        view_offset_x_m=args.view_offset_x_mm / 1000.0,
        pitch_deg=args.pitch_deg,
    )
    print(
        f"[2/4] IK 与桌面防撞校验通过: cup_X={args.x_mm:.0f}mm, grasp_Z={args.grasp_z_mm:.0f}mm, "
        f"obs=({args.x_mm + args.view_offset_x_mm:.0f}mm, Z={args.obs_z_mm:.0f}mm), pitch={args.pitch_deg:.0f}°",
        flush=True,
    )

    rclpy.init()
    node = CalibArmClient()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    driver_proc: subprocess.Popen | None = None
    at_grasp = False
    moved_arm = False
    try:
        # 3. Ensure B601 DM driver is running
        time.sleep(0.5)
        if node.controller_online():
            print("[3/4] 检测到 /reBotArmController 已在线，直接连接。", flush=True)
        else:
            print("[3/4] 正在启动 B601 DM 真机驱动...", flush=True)
            driver_proc = subprocess.Popen(
                ["ros2", "launch", "rebotarm_bringup", "driver.launch.py"],
                cwd=str(PROJECT_DIR),
                start_new_session=True,
            )
            deadline = time.monotonic() + 18.0
            while time.monotonic() < deadline:
                if driver_proc.poll() is not None:
                    raise RuntimeError("真机驱动启动失败，请检查机械臂 24V 电源和 USB 串口。")
                if node.controller_online():
                    break
                time.sleep(0.5)
        node.wait_ready(timeout_s=15.0)
        print(f"[4/4] 真机控制器已就绪！请确保桌面底座正前方 (X≈{args.x_mm / 10.0:.1f}cm) 区域空旷无杂物。", flush=True)
        input(f"按【回车键】开始移动机械臂到 {args.pitch_deg:.0f}° 对准位（随时按 Ctrl+C 可急停）...")

        print("\n-> 正在张开夹爪...", flush=True)
        node.open_gripper()
        print(f"-> 正在平稳移动至 {args.pitch_deg:.0f}° 预备高度 (X={args.x_mm:.0f}mm, Z={args.obs_z_mm:.0f}mm)...", flush=True)
        moved_arm = True
        node.move_to(q_lift, duration_s=3.5)
        print(f"-> 正在垂直下降至 {args.pitch_deg:.0f}° 抓杯参考位 (Z={args.grasp_z_mm:.0f}mm)...", flush=True)
        node.move_to(q_grasp, duration_s=2.5)
        at_grasp = True

        print("\n============================================================", flush=True)
        print("  [步骤 A] 请把橘色杯子摆在两根黑指内侧夹持面的正中间！", flush=True)
        print("    1. 想象两指原地合拢能稳稳抱住杯身的位置（左右居中，前后离夹爪横梁留 1-2 cm）", flush=True)
        print("    2. 在杯底位置轻轻做个中心记号（后面滑动 ±30 mm 需要回到中心）", flush=True)
        print("============================================================", flush=True)
        input(f"摆好后保持杯子不动，按【回车键】垂直抬升并后退至 {args.pitch_deg:.0f}° 观测位...")

        print(f"\n-> 正在垂直抬升离开杯子 (Z={args.obs_z_mm:.0f}mm)...", flush=True)
        node.move_to(q_lift, duration_s=2.2)
        at_grasp = False
        print(
            f"-> 正在后退 {abs(args.view_offset_x_mm):.0f}mm 至 {args.pitch_deg:.0f}° 腕部观测位 "
            f"(X={args.x_mm + args.view_offset_x_mm:.0f}mm, Z={args.obs_z_mm:.0f}mm)...",
            flush=True,
        )
        node.move_to(q_obs, duration_s=1.8)

        print("\n============================================================", flush=True)
        print("  [步骤 B] 现在会弹出腕部相机画面，按【空格键】依次采集 5 个点", flush=True)
        print("  （点击 OpenCV 画面窗口确保焦点在画面上，按 ESC/q 可取消）", flush=True)
        print("============================================================", flush=True)

        detector = WristCupDetector(min_area_px=900.0)
        window = f"{args.pitch_deg:.0f}-deg Wrist IBVS Calibration"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 800, 600)

        step_mm = float(args.step_mm)
        step_m = step_mm / 1000.0

        ref_px, image_size = _capture_stable_center(
            capture, detector, window,
            "1/5: Cup at CENTER mark (0, 0) -> Press SPACE",
            "1/5：保持杯子在刚才指尖正中间的【中心记号】不动，按【空格键】采集",
        )
        if ref_px is None:
            print("已取消标定。", flush=True)
            return 1

        prompts = [
            (
                (+step_m, 0.0),
                f"2/5: Slide +{step_mm:.0f}mm +X (AWAY from base) -> Press SPACE",
                f"2/5：从中心记号往【远离底座方向 (+X)】滑动 {step_mm:.0f} mm (3 cm)，按【空格键】采集",
            ),
            (
                (-step_m, 0.0),
                f"3/5: From CENTER slide -{step_mm:.0f}mm -X (TOWARD base) -> Press SPACE",
                f"3/5：先回到中心记号，再往【靠近底座方向 (-X)】滑动 {step_mm:.0f} mm (3 cm)，按【空格键】采集",
            ),
            (
                (0.0, +step_m),
                f"4/5: From CENTER slide +{step_mm:.0f}mm +Y (robot LEFT) -> Press SPACE",
                f"4/5：先回到中心记号，再往【机械臂左侧 (+Y)】滑动 {step_mm:.0f} mm (3 cm)，按【空格键】采集",
            ),
            (
                (0.0, -step_m),
                f"5/5: From CENTER slide -{step_mm:.0f}mm -Y (robot RIGHT) -> Press SPACE",
                f"5/5：先回到中心记号，再往【机械臂右侧 (-Y)】滑动 {step_mm:.0f} mm (3 cm)，按【空格键】采集",
            ),
        ]
        obs_pixels = []
        offsets_xy = []
        for offset, overlay_text, cn_prompt in prompts:
            px, _ = _capture_stable_center(
                capture, detector, window, overlay_text, cn_prompt, ref_px=ref_px,
            )
            if px is None:
                print("已取消标定。", flush=True)
                return 1
            obs_pixels.append(px)
            offsets_xy.append(offset)

        calibration = WristIBVSCalibration.fit(
            image_size,
            ref_px,
            obs_pixels,
            offsets_xy,
            stop_tolerance_px=4.0,
            gain=0.72,
            max_step_m=0.025,
            max_total_correction_m=0.060,
            max_iterations=6,
            view_offset_xy_m=(float(args.view_offset_x_mm) / 1000.0, 0.0),
            obs_pitch_deg=float(args.pitch_deg),
            obs_height_m=float(args.obs_z_mm) / 1000.0,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(calibration.as_dict(), indent=2) + "\n", encoding="utf-8")

        print("\n============================================================", flush=True)
        print(f"  {args.pitch_deg:.0f}° 腕部 IBVS 标定完成！已保存至: {args.output}", flush=True)
        print(f"  目标像素 target_px: ({calibration.target_px[0]:.2f}, {calibration.target_px[1]:.2f})", flush=True)
        print(f"  拟合误差 fit_rms_mm: {calibration.fit_rms_mm:.2f} mm", flush=True)
        print(f"  雅可比矩阵 pixel_to_base_xy (m/px):\n{calibration.pixel_to_base_xy}", flush=True)
        if calibration.fit_rms_mm > 6.0:
            print("  [警告] 拟合误差 > 6 mm，建议检查滑动方向/距离后重新跑一遍标定。", flush=True)
        else:
            print(f"  [优秀] 拟合精度良好！下次启动 start_cup_transfer.sh 将自动启用 {args.pitch_deg:.0f}° 腕部 IBVS。", flush=True)
        print("============================================================", flush=True)
        return 0

    except KeyboardInterrupt:
        print("\n[中断] 收到 Ctrl+C，正在发送急停...", flush=True)
        node.emergency_stop()
        moved_arm = False
        return 130
    finally:
        capture.release()
        cv2.destroyAllWindows()
        if moved_arm:
            try:
                if at_grasp:
                    print("\n-> 正在抬升离开杯子...", flush=True)
                    node.move_to(q_lift, duration_s=2.5)
                print("-> 正在平稳回正到 HOME...", flush=True)
                node.move_to(HOME, duration_s=4.0)
                print("-> 机械臂已回正。", flush=True)
            except Exception as exc:
                print(f"[警告] 自动回正未完成: {exc}", flush=True)
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        _terminate_proc(driver_proc)


if __name__ == "__main__":
    raise SystemExit(main())
