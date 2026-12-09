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
from rcl_interfaces.msg import ParameterType
from rcl_interfaces.srv import GetParameters
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rebotarm_msgs.msg import ArmStatus, JointMotorState
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
import yaml

from .moveit_transfer import HOME, MoveItTransfer, joint_state
from .physics import ARM_JOINTS, CUP_BOTTOM_RADIUS, CUP_HEIGHT, CUP_RIM_RADIUS, DT, GRASP_HEIGHT, OPEN, TRAY_HALF, CupTransfer

HARDWARE_POSITION_TOLERANCE = 0.012
HOME_POSITION_TOLERANCE = 0.015
GRASP_EFFORT = 0.35  # Nm of gripper motor feedback
GRASP_CLOSE_MARGIN = 0.008  # m per jaw below the cup's nominal radius
GRASP_RADIUS = CUP_BOTTOM_RADIUS + (CUP_RIM_RADIUS - CUP_BOTTOM_RADIUS) * GRASP_HEIGHT / CUP_HEIGHT
METRES_PER_MOTOR_RAD = 0.01  # nominal DM rack travel for each finger


class TransferRun:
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
        self.segment = None
        self.arm_state = None
        self.motor = None
        self.status = None
        self.objects = {}
        self.last_detection_stamp = -1
        self.sent_motion = False
        node.declare_parameter("hardware_joint_states_topic", "/rebotarm/joint_states")
        node.declare_parameter("vision_topic", "")
        node.declare_parameter("arm_namespace", "rebotarm")
        node.declare_parameter("driver_node", "/reBotArmController")
        self.execute = node.get_parameter("execute_hardware").value
        self.vision_topic = node.get_parameter("vision_topic").value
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
        self.planning_joints = node.create_publisher(JointState, "planning_joint_states", 10)
        if use_feedback:
            self.visual_joints = node.create_publisher(JointState, "hardware/joint_states", qos_profile_sensor_data)
            node.create_subscription(JointState, node.get_parameter("hardware_joint_states_topic").value,
                                     self._joints, qos_profile_sensor_data, callback_group=self.group)
        if self.vision_topic:
            node.create_subscription(String, self.vision_topic, self._detections, qos_profile_sensor_data,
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
        if max(np.linalg.norm(np.subtract(a, b)) for a, b in ((pick, new_pick), (tray, new_tray))) > 0.012:
            raise RuntimeError("Cup or tray moved during planning")

    def _objects_after_home(self):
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

    def start(self, positions, *, home_only=False):
        with self.lock:
            if self.node.safety_latched:
                raise RuntimeError("Simulation stop is latched; release it before replaying")
            if self.node.power_transition:
                raise RuntimeError("正在切换真机电机使能状态")
            if self.thread and self.thread.is_alive():
                raise RuntimeError("A transfer is already running")
            if not self.planner.ready():
                raise RuntimeError("Waiting for the MoveIt 2 planning services")
            if self.vision_topic and not home_only:
                self._fresh_objects()
            if self.execute:
                self._hardware_start_ready()
            self.stop.clear()
            self.stage = "正在检查回正路径" if self.execute else "Planning (MoveIt 2 / OMPL)"
            self.message = ""
            self.node.sim.result = None
            self.sent_motion = False
            self.thread = threading.Thread(target=self._run, args=(positions, home_only), daemon=True)
            self.thread.start()

    def _run(self, positions, home_only):
        try:
            if home_only:
                sim = CupTransfer(self.urdf, *positions, local_plan=False, moveit_home=True, table_only=True)
                self._home(sim, table_only=True)
                self.message = "真机已归位，六轴反馈在零位容差内"
            else:
                self._transfer(positions)
        except Exception as exc:
            self.message = str(exc)
            self.node.get_logger().error(self.message)
            if self.sent_motion and not self.stop.is_set():
                response = self.node._safety_stop(None, Trigger.Response())
                self.message += " / " + response.message
        finally:
            with self.lock:
                self.node.active = False
                self.segment = None
                self.stage = ""

    def _home(self, sim, *, table_only=False):
        self._hardware_start_ready()
        actual, opening = self._live_joints()
        home = self.planner.plan_home(sim, actual, float(np.clip(opening, 0.0, 0.05)), table_only=table_only)
        if not table_only:
            self._check_objects_unchanged(sim.pick, sim.tray)
        self._hardware_ready(idle=True)
        self.stage = "正在低速回正"
        self._arm_step(None, home, measured_start=actual)

    def _transfer(self, positions):
        if self.execute:
            self._check_gripper_opening()
        pick, tray = self._fresh_objects() if self.vision_topic else positions
        sim = CupTransfer(self.urdf, pick, tray, local_plan=False, moveit_home=self.execute)
        actual_start = None
        if self.execute:
            self._home(sim)
            self.stage = "正在读取回正后的相机和关节反馈"
            pick, tray = self._objects_after_home()
            actual, opening = self._live_joints()
            if np.max(np.abs(actual - HOME)) > HOME_POSITION_TOLERANCE:
                raise RuntimeError("真机六轴未保持在初始零位")
            sim = CupTransfer(self.urdf, pick, tray, local_plan=False, moveit_home=True)
            start = self.planner.bounded_start(sim, actual)
            actual_start = actual
        elif self.use_feedback:
            start, opening = self._live_joints()
        else:
            start, opening = sim.demo_start(), OPEN
        self.stage = "Planning (MoveIt 2 / OMPL)"
        steps = self.planner.plan(sim, start, float(np.clip(opening, 0.0, 0.05)), actual_start=actual_start)
        sim.phases = tuple(step.phase for step in steps)
        sim.reset()
        self.stage = "Checking shared trajectory in MuJoCo"
        max_ticks = math.ceil(sum(step.phase.seconds for step in steps) / DT) + 2 * len(steps)
        for tick in range(max_ticks):
            if tick % 25 == 0:
                self._check_stop()
            sim.step()
            if sim.result:
                break
        if not sim.result or not sim.result.startswith("Success:"):
            raise RuntimeError(sim.result or "MuJoCo preview did not finish")
        if self.execute:
            self._check_objects_unchanged(pick, tray)
            self._hardware_ready(idle=True)
            actual, _ = self._live_joints()
            if (np.max(np.abs(actual - start)) > HOME_POSITION_TOLERANCE
                    or np.max(np.abs(actual - HOME)) > HOME_POSITION_TOLERANCE):
                raise RuntimeError("真机在夹取规划期间离开了初始零位")
        sim.reset()
        with self.lock:
            self._check_stop()
            self.node.sim = sim
            self.node.geometry = self.node._scene_geometries()
            self.stage = ""
            self.node.active = True
        if self.execute:
            for index, step in enumerate(steps):
                self._check_stop()
                self._hardware_ready()
                if step.trajectory is None:
                    self.segment = index
                    self._gripper(step.phase.name)
                else:
                    self._arm_step(index, step)
                deadline = time.monotonic() + step.phase.seconds + 2.0
                while sim.phase_index == index and sim.result is None:
                    self._check_stop()
                    self._hardware_ready()
                    if time.monotonic() > deadline:
                        raise RuntimeError(f"MuJoCo synchronization timed out at {step.phase.name}")
                    time.sleep(0.01)
                if sim.result and not sim.result.startswith("Success:"):
                    raise RuntimeError(sim.result)
            self.stage = "Checking physical placement with overhead camera"
            self._verify_placement(tray)
            self.message = "真机轨迹执行完毕，俯视相机确认杯子位于托盘内"
        else:
            while not sim.result:
                self._check_stop()
                time.sleep(0.02)
            self.message = sim.result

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
        if self._jaw_motor_position(GRASP_RADIUS - GRASP_CLOSE_MARGIN) > 0.0:
            raise RuntimeError("当前夹爪标定的闭合行程不足，无法安全夹取该杯子")

    def _verify_placement(self, planned_tray):
        finished = last_cup = self.node.get_clock().now().nanoseconds
        deadline = time.monotonic() + 3.0
        hits = 0
        while time.monotonic() < deadline:
            self._check_stop()
            self._hardware_ready()
            with self.vision_lock:
                visible = self.visible_objects(after=finished)
                stamp = self.objects.get("cup", (0, None))[0]
            if "cup" in visible and "tray" in visible and stamp > last_cup:
                last_cup = stamp
                cup, tray = visible["cup"], visible["tray"]
                centered = np.all(np.abs(np.subtract(cup, tray)) < np.array(TRAY_HALF) - CUP_BOTTOM_RADIUS)
                hits = hits + 1 if centered and np.linalg.norm(np.subtract(tray, planned_tray)) < 0.018 else 0
                if hits == 3:
                    return
            time.sleep(0.02)
        raise RuntimeError("俯视相机未确认杯子已放进托盘")

    def _send(self, client, goal, label, *, feedback=None, tracking_check=None, timeout=7.0):
        with self.lock:
            self._check_stop()
            self.sent_motion = True
            future = client.send_goal_async(goal, feedback_callback=feedback)
        handle = self._wait(future, 2.0, label, monitor=True)
        if not handle.accepted:
            raise RuntimeError(f"Physical controller rejected {label}")
        try:
            result = self._wait(handle.get_result_async(), timeout, label, monitor=True,
                                tracking_check=tracking_check)
        except Exception:
            handle.cancel_goal_async()
            raise
        if result.status != GoalStatus.STATUS_SUCCEEDED:
            raise RuntimeError(f"Physical {label} failed (action status {result.status})")
        return result.result

    def _arm_step(self, index, step, *, measured_start=None):
        homing = index is None
        tolerance = HOME_POSITION_TOLERANCE if homing else HARDWARE_POSITION_TOLERANCE
        tracking_tolerance = 0.025 if homing else 0.07
        actual, _ = self._live_joints()
        expected = step.phase.path[0] if measured_start is None else measured_start
        if np.max(np.abs(actual - expected)) > (0.004 if homing else tolerance):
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
            if not homing and not self.stop.is_set() and self.node.sim.phase_index == index:
                self.segment = index

        def verify_tracking():
            now = time.monotonic()
            if now - last_feedback > 0.35 or (first_error is not None and now - first_error > 0.15):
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
        target = self._jaw_motor_position(GRASP_RADIUS - GRASP_CLOSE_MARGIN if grasping else OPEN)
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
            raise RuntimeError("夹爪已达到本次最小开口，仍未确认夹住杯子")
