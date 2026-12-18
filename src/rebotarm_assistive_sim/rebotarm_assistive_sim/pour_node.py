"""Isolated RViz dry-pour preview. Only publishes simulation state."""

import json
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point
from interactive_markers import InteractiveMarkerServer
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from visualization_msgs.msg import InteractiveMarker, InteractiveMarkerControl, InteractiveMarkerFeedback
from visualization_msgs.msg import Marker, MarkerArray

from .physics import (ARM_JOINTS, CUP_BOTTOM_RADIUS, CUP_HEIGHT, CUP_RIM_RADIUS, DT, FINGERS,
                      TABLE_HALF, TABLE_THICKNESS, TABLE_XY)
from .pouring import PourPreview
from .pour_target import PairSnapshot, PairWindow, read_pair as read_pair

FRAME = "pour_sim/base_link"
COLORS = {"A": (0.09, 0.78, 0.49), "B": (0.10, 0.60, 1.0)}
DEFAULT_AB = [0.39913, -0.08888, 0.39038, 0.12389]


def marker(index, kind, xyz, scale, rgb, text=""):
    m = Marker(id=index, type=kind, text=text)
    m.header.frame_id = FRAME
    m.pose.orientation.w = 1.
    m.pose.position = Point(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]))
    m.scale.x, m.scale.y, m.scale.z = map(float, scale)
    m.color.r, m.color.g, m.color.b, m.color.a = (*rgb, 1.)
    return m


def cup_surface():
    points = []
    for t in np.linspace(0, 2*np.pi, 33):
        c, s = np.cos(t), np.sin(t)
        low = Point(x=CUP_BOTTOM_RADIUS*c, y=CUP_BOTTOM_RADIUS*s, z=0.)
        high = Point(x=CUP_RIM_RADIUS*c, y=CUP_RIM_RADIUS*s, z=CUP_HEIGHT)
        if t > 0:
            points.extend([prev_low, low, high, prev_low, high, prev_high, Point(), low, prev_low])
        prev_low, prev_high = low, high
    return points


class PourNode(Node):
    def __init__(self):
        super().__init__("preview")
        self.urdf = Path(get_package_share_directory("rebotarm_bringup")) / "description/DM/urdf/ReBot_Arm_DM.urdf"
        self.coordinates = np.array(self.declare_parameter("cup_xy", DEFAULT_AB).value).reshape(2, 2)
        self.live = self.declare_parameter("use_vision", False).value
        self.window = PairWindow()
        self.sim_delta = np.asarray(self.declare_parameter("sim_source_delta_m", [0., 0.]).value)
        if self.sim_delta.shape != (2,) or not np.isfinite(self.sim_delta).all():
            raise ValueError("sim_source_delta_m requires two finite offsets")
        if self.live:
            self.create_subscription(String, "/tabletop/cup_pair", self._observe, 1)
        self.joints = self.create_publisher(JointState, "joint_states", 1)
        self.scene = self.create_publisher(MarkerArray, "scene", 1)
        self.status = self.create_publisher(String, "status", 1)
        self.surface = cup_surface()
        self.rim = [Point(x=CUP_RIM_RADIUS*np.cos(t), y=CUP_RIM_RADIUS*np.sin(t), z=CUP_HEIGHT)
                    for t in np.linspace(0., 2*np.pi, 33)]
        self.controls = InteractiveMarkerServer(self, "controls")
        self.sim = None
        self.running = False
        self.message = "Waiting for A + B" if self.live else "Select direction"
        if not self.live:
            self._load("AB", PairSnapshot.from_frames([self.coordinates]))
        for i, (action, label, color) in enumerate((
            ("AB", "A->B", COLORS["A"]), ("BA", "B->A", COLORS["B"]),
            ("reset", "RESET", (0.79, 0.26, 0.20)),
        )):
            self._button(action, label, color, (i-1)*0.163)
            self.create_service(Trigger, action.lower(), lambda req, res, key=action: self._request(key, res))
        self.controls.applyChanges()
        self.create_timer(0.04, self._tick)

    def _button(self, name, label, color, y):
        button = InteractiveMarker(name=name, scale=0.12)
        button.header.frame_id = FRAME
        button.pose.position = Point(x=0.56, y=float(y), z=0.0)
        button.pose.orientation.w = 1.
        control = InteractiveMarkerControl(name=name, always_visible=True,
                                           interaction_mode=InteractiveMarkerControl.BUTTON)
        control.orientation.w = 1.
        box = marker(0, Marker.CUBE, (0, 0, 0), (.065, .145, .012), color)
        caption = marker(1, Marker.TEXT_VIEW_FACING, (0., 0., .024), (0, 0, .026), (1., 1., 1.), label)
        for m in (box, caption):
            m.header.frame_id = ""
            control.markers.append(m)
        button.controls.append(control)
        self.controls.insert(button, feedback_callback=self._click)

    def _observe(self, msg):
        try:
            payload = json.loads(msg.data)
        except ValueError:
            payload = None
        self.window.observe(payload, self.get_clock().now().nanoseconds)

    def _load(self, action, pair):
        source = pair.centers[0 if action == "AB" else 1] + self.sim_delta
        target = pair.resolve(action, refined_source_xy=source)
        self.sim = PourPreview(self.urdf, target.source, target.receiver)
        self.order = action
        self.check_receiver = target.needs_receiver_check
        sensitivity = "unknown" if pair.sensitivity_m is None else f"{pair.sensitivity_m*1000:.2f} mm"
        self.get_logger().info(
            f"Dry {action} source={target.source} receiver={target.receiver} m, "
            f"spread={pair.spread_m*1000:.2f} mm, sensitivity={sensitivity}, "
            f"check receiver={self.check_receiver}, simulated source delta={self.sim_delta} m"
        )

    def _click(self, feedback):
        if feedback.event_type == InteractiveMarkerFeedback.BUTTON_CLICK:
            self._request(feedback.marker_name, Trigger.Response())

    def _request(self, action, response):
        if action == "reset":
            self.running = False
            if self.live:
                self.sim = None
            else:
                self.sim.reset()
            self.message = "Select direction"
        elif self.running:
            response.message = "Busy. Reset before changing direction."
            return response
        else:
            try:
                pair = (self.window.snapshot(self.get_clock().now().nanoseconds) if self.live
                        else PairSnapshot.from_frames([self.coordinates]))
                self._load(action, pair)
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                if self.live:
                    self.sim = None
                self.message = "No valid pair or IK"
                response.message = str(exc)
                self.get_logger().warning(f"Preview rejected: {exc}")
                return response
            self.running = True
            self.message = self.sim.phase
        response.success, response.message = True, self.message
        return response

    def _tick(self):
        if self.running:
            for _ in range(round(.04 / DT)):
                self.sim.step()
                if self.sim.result:
                    self.running = False
                    self.get_logger().info(f"{self.order}: {self.sim.result}")
                    break
            self.message = self.sim.result or self.sim.phase
        items = [marker(0, Marker.CUBE, (*TABLE_XY, -TABLE_THICKNESS/2),
                        (2*TABLE_HALF[0], 2*TABLE_HALF[1], TABLE_THICKNESS), (.75, .80, .84))]
        if self.sim is not None:
            sim = self.sim
            js = JointState()
            js.header.stamp = self.get_clock().now().to_msg()
            js.name = list(ARM_JOINTS + FINGERS)
            js.position = sim.data.qpos[np.r_[sim.arm_qpos, sim.finger_qpos]].tolist()
            self.joints.publish(js)
            for i, body_name in enumerate(("cup", "receiver")):
                name = self.order[i]
                body = sim.data.body(body_name)
                rot = body.xmat.reshape(3, 3)
                cup = marker(1+i, Marker.TRIANGLE_LIST, body.xpos, (1., 1., 1.), COLORS[name])
                cup.points = self.surface
                q = cup.pose.orientation
                q.x, q.y, q.z, q.w = Rotation.from_matrix(rot).as_quat().tolist()
                items.append(cup)
                ring = marker(6+i, Marker.LINE_STRIP, body.xpos, (.003, 0, 0), (.91, .97, 1.))
                ring.pose.orientation = cup.pose.orientation
                ring.points = self.rim
                items.append(ring)
                label = body.xpos + rot[:, 2]*CUP_HEIGHT/2 + [.015, -.065 if name == "A" else .065, 0.]
                items.append(marker(3+i, Marker.TEXT_VIEW_FACING, label, (0, 0, .034), (.07, .11, .17), name))
        else:
            for i in (1, 2, 3, 4, 6, 7):
                items.append(Marker(id=i, action=Marker.DELETE))
        mode = "CAMERA" if self.live else "SNAPSHOT"
        state = self.message
        if self.live and self.sim is None:
            try:
                self.window.snapshot(self.get_clock().now().nanoseconds)
                state = "Select direction"
            except ValueError:
                state = "Waiting for pair"
        text = f"DRY SIM   /   {mode}   /   {state}"
        if self.sim is not None:
            if self.check_receiver:
                text += f"   /   CHECK {self.order[1]} CENTER"
            if self.sim.peak_angle > 45.:
                text += f"   /   peak lip XY {self.sim.max_lip_xy_error*1000:.2f} mm"
            if np.any(self.sim_delta):
                text += "   /   SIMULATED SOURCE OFFSET"
        if state.startswith("Success"):
            state = "Complete"
        elif state.startswith("Failed"):
            state = "Failed"
        direction = self.order if self.sim and (self.running or self.sim.result) else mode
        caption = f"SIM/{direction}/{state.replace(' ', '-')}"
        if self.sim and self.check_receiver and (self.running or self.sim.result):
            caption += f"/CHECK-{self.order[1]}"
        items.append(marker(5, Marker.TEXT_VIEW_FACING, (.12, -.275, .46), (0, 0, .023),
                            (.94, .97, 1.), caption))
        self.scene.publish(MarkerArray(markers=items))
        self.status.publish(String(data=text))


def main(args=None):
    rclpy.init(args=args)
    node = PourNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
