"""Publish the MuJoCo arm and scene to RViz over ROS 2."""

import json
import math
from pathlib import Path
import signal
from threading import Event

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point
import mujoco
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from rebotarm_msgs.msg import ArmStatus
from std_msgs.msg import Header, String
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker, MarkerArray

from .physics import ARM_JOINTS, CUP_RIM_RADIUS, DT, FINGERS, CupTransfer


class CupTransferNode(Node):
    def __init__(self):
        super().__init__("physics")
        self.declare_parameter("cup_x", 0.32)
        self.declare_parameter("cup_y", -0.135)
        self.declare_parameter("tray_x", 0.35)
        self.declare_parameter("tray_y", 0.135)
        self.declare_parameter("auto_start", True)
        self.declare_parameter("hardware_stop_service", "")
        self.declare_parameter("use_moveit", True)
        self.declare_parameter("sync_hardware", False)
        self.declare_parameter("execute_hardware", False)
        pick = tuple(self.get_parameter(f"cup_{axis}").value for axis in "xy")
        tray = tuple(self.get_parameter(f"tray_{axis}").value for axis in "xy")
        urdf = Path(get_package_share_directory("rebotarm_bringup")) / "description/DM/urdf/ReBot_Arm_DM.urdf"
        self.positions = (pick, tray)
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
        if use_moveit:
            from .transfer_run import TransferRun
            self.runner = TransferRun(self, urdf, self.get_parameter("sync_hardware").value)
        self.last_phase = ""
        self.steps_per_frame = 10
        self.geometry = self._scene_geometries()
        self.joints_pub = self.create_publisher(JointState, "joint_states", 10)
        latest = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.markers_pub = self.create_publisher(MarkerArray, "scene", latest)
        self.status_pub = self.create_publisher(String, "status", latest)
        self.arm_status_pub = self.create_publisher(ArmStatus, "arm_status", latest)
        self.create_service(Trigger, "replay", self._replay)
        if self.runner and self.runner.execute:
            self.create_service(Trigger, "home", self._home)
            power_group = MutuallyExclusiveCallbackGroup()
            self.create_service(Trigger, "enable", lambda _, response: self._set_power(response, enable=True),
                                callback_group=power_group)
            self.create_service(Trigger, "disable", lambda _, response: self._set_power(response, enable=False),
                                callback_group=power_group)
        self.create_service(Trigger, "safety_stop", self._safety_stop)
        self.create_service(Trigger, "safety_release", self._safety_release)
        self.create_timer(DT * self.steps_per_frame, self._tick)
        self.get_logger().info(f"DM MuJoCo scene ready. Cup XY {pick}, tray XY {tray} (metres).")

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
            response.message = "Simulation stop is latched; release it before replaying"
            return response
        if self.active:
            response.message = "Cup transfer already running"
            return response
        if self.runner:
            try:
                self.runner.start(self.positions)
            except RuntimeError as exc:
                response.message = str(exc)
                return response
            self.auto_pending = False
            response.success = True
            response.message = "已启动夹取任务，正在检查回正路径" if self.runner.execute else "MoveIt 2 / OMPL planning started"
            return response
        self.sim.reset()
        self.last_phase = ""
        self.active = True
        response.success = True
        response.message = "Reset the simulated cup and started a new transfer"
        return response

    def _safety_stop(self, _request, response):
        if self.runner:
            with self.runner.lock:
                self.runner.stop.set()
                self._latch_stop()
        else:
            self._latch_stop()
        response.success = True
        response.message = "仿真已停止并锁止"
        return self._forward_stop(response)

    def _home(self, _request, response):
        try:
            self.runner.start(self.positions, home_only=True)
        except RuntimeError as exc:
            response.message = str(exc)
            return response
        self.auto_pending = False
        response.success = True
        response.message = "正在检查真机归位路径"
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
        markers = []
        for geom_id, color, shape, mesh_points in self.geometry:
            marker = self._marker(stamp, geom_id, shape)
            x, y, z = map(float, data.geom_xpos[geom_id])
            label = model.geom(geom_id).name.split("_", 1)[0]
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
        cup = self.sim.pick if observed is None else observed.get("cup")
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

        observed = self.runner.visible_objects() if self.runner and self.runner.vision_topic and not self.active else None
        phase = self.sim.phase if self.active or self.sim.result else "Ready to start"
        if observed is not None:
            missing = [name for label, name in (("cup", "杯子"), ("tray", "托盘")) if label not in observed]
            phase = "等待相机识别：" + "、".join(missing) if missing else "相机已定位杯子和托盘"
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
        joints = JointState(
            header=Header(stamp=stamp),
            name=list(ARM_JOINTS + FINGERS),
            position=data.qpos[self.sim.arm_qpos + self.sim.finger_qpos].tolist(),
            velocity=data.qvel[self.sim.arm_dofs + self.sim.finger_dofs].tolist(),
        )
        self.joints_pub.publish(joints)
        if self.runner:
            self.runner.publish_planning_state(joints)
        self.markers_pub.publish(self._markers(stamp, observed))
        self.arm_status_pub.publish(ArmStatus(
            header=Header(stamp=stamp), mode="hardware" if hardware_mode else "simulation",
            enabled=driver_status.enabled if driver_status is not None else not hardware_mode,
            control_loop_active=driver_status.control_loop_active if driver_status is not None else not hardware_mode,
            error_codes=[phase],
            state_machine=controller if controller in ("SAFETY_FAULT", "SAFETY_HOMING", "OFFLINE") else (
                "SAFETY_STOPPED" if locked else
                "RUNNING" if (self.active or self.power_transition or (self.runner and self.runner.stage)
                              or controller not in (None, "IDLE")) else "IDLE"),
        ))
        self.status_pub.publish(String(data=json.dumps({
            "phase": phase,
            "result": self.sim.result,
            "workflow_message": self.runner.message if self.runner else "",
            "planner": "MoveIt 2 / OMPL / RRTConnect" if self.runner else "local simulation",
            "cup_xyz_m": (data.body("cup").xpos.tolist() if observed is None else
                          [*observed["cup"], 0.0] if "cup" in observed else None),
            "peak_cup_base_z_m": self.sim.peak_lift,
            "safety_latched": locked,
            "hardware_stop_available": bool(self.hardware_stop_client and self.hardware_stop_client.service_is_ready()),
        })))


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    exiting = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: exiting.set())
    node = None
    executor = MultiThreadedExecutor(num_threads=3)
    try:
        node = CupTransferNode()
        executor.add_node(node)
        while rclpy.ok() and not exiting.is_set():
            executor.spin_once(timeout_sec=0.1)
    except (ExternalShutdownException, KeyboardInterrupt):
        pass
    finally:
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
