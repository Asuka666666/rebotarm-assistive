"""Publish the MuJoCo arm and scene to RViz over ROS 2."""

import json
import math
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point
import mujoco
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from std_msgs.msg import Header, String
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker, MarkerArray

from .physics import ARM_JOINTS, CUP_RADIUS, DT, FINGERS, CupTransfer


class CupTransferNode(Node):
    def __init__(self):
        super().__init__("physics")
        self.declare_parameter("cup_x", 0.32)
        self.declare_parameter("cup_y", -0.135)
        self.declare_parameter("tray_x", 0.35)
        self.declare_parameter("tray_y", 0.135)
        self.declare_parameter("auto_start", True)
        pick = tuple(self.get_parameter(f"cup_{axis}").value for axis in "xy")
        tray = tuple(self.get_parameter(f"tray_{axis}").value for axis in "xy")
        urdf = Path(get_package_share_directory("rebotarm_bringup")) / "description/DM/urdf/ReBot_Arm_DM.urdf"
        self.sim = CupTransfer(urdf, pick, tray)
        self.active = self.get_parameter("auto_start").value
        self.last_phase = ""
        self.steps_per_frame = 10
        self.geometry = self._scene_geometries()
        self.joints_pub = self.create_publisher(JointState, "joint_states", 10)
        latest = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.markers_pub = self.create_publisher(MarkerArray, "scene", latest)
        self.status_pub = self.create_publisher(String, "status", latest)
        self.create_service(Trigger, "replay", self._replay)
        self.create_timer(DT * self.steps_per_frame, self._tick)
        self.get_logger().info(f"DM MuJoCo scene ready. Cup XY {pick}, tray XY {tray} (metres).")

    def _scene_geometries(self):
        model = self.sim.model
        geometries = []
        for i in range(model.ngeom):
            name = model.geom(i).name
            if name == "table":
                color = (0.40, 0.48, 0.56, 1.0)
            elif name.startswith("tray_"):
                color = (0.09, 0.38, 0.68, 1.0) if name == "tray_floor" else (0.19, 0.59, 0.84, 1.0)
            elif name.startswith("cup_"):
                color = (1.0, 0.45, 0.12, 1.0)
            else:
                continue
            geometries.append((i, color))
        return geometries

    def _replay(self, _request, response):
        if self.active:
            response.message = "Cup transfer already running"
            return response
        self.sim.reset()
        self.last_phase = ""
        self.active = True
        response.success = True
        response.message = "Reset the simulated cup and started a new transfer"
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

    def _markers(self, stamp, phase):
        model, data = self.sim.model, self.sim.data
        markers = []
        for geom_id, color in self.geometry:
            cylinder = model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_CYLINDER
            shape = Marker.CYLINDER if cylinder else Marker.CUBE
            marker = self._marker(stamp, geom_id, shape)
            marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = map(float, data.geom_xpos[geom_id])
            marker.pose.orientation.x, marker.pose.orientation.y, marker.pose.orientation.z, marker.pose.orientation.w = (
                Rotation.from_matrix(data.geom_xmat[geom_id].reshape(3, 3)).as_quat().tolist()
            )
            x, y, z = map(float, model.geom_size[geom_id] * 2)
            marker.scale.x, marker.scale.y, marker.scale.z = (x, x, y) if cylinder else (x, y, z)
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = color
            markers.append(marker)

        ring = self._marker(stamp, model.ngeom, Marker.LINE_STRIP)
        ring.scale.x = 0.0025
        ring.color.r, ring.color.g, ring.color.b, ring.color.a = (1.0, 0.65, 0.28, 1.0)
        for i in range(41):
            angle = math.tau * i / 40
            radius = CUP_RADIUS + 0.012
            ring.points.append(Point(x=float(self.sim.pick[0]) + radius * math.cos(angle),
                                     y=float(self.sim.pick[1]) + radius * math.sin(angle), z=0.001))
        markers.append(ring)

        text = self._marker(stamp, model.ngeom + 1, Marker.TEXT_VIEW_FACING)
        text.pose.position.x, text.pose.position.z = 0.36, 0.46
        text.scale.z = 0.023
        text.color.r, text.color.g, text.color.b, text.color.a = (0.92, 0.96, 1.0, 1.0)
        if self.sim.result:
            text.text = "Placed" if self.sim.result.startswith("Success") else "Failed"
        else:
            text.text = phase if self.active else "Ready"
        markers.append(text)
        return MarkerArray(markers=markers)

    def _tick(self):
        if self.active:
            for _ in range(self.steps_per_frame):
                self.sim.step()
            if self.sim.result:
                self.active = False
                cup = self.sim.data.body("cup").xpos.round(4).tolist()
                self.get_logger().info(f"{self.sim.result}. Cup XYZ {cup} m.")

        phase = self.sim.phase if self.active or self.sim.result else "Ready to start"
        if phase != self.last_phase:
            self.get_logger().info(phase)
            self.last_phase = phase
        stamp = self.get_clock().now().to_msg()
        data = self.sim.data
        self.joints_pub.publish(JointState(
            header=Header(stamp=stamp),
            name=list(ARM_JOINTS + FINGERS),
            position=data.qpos[self.sim.arm_qpos + self.sim.finger_qpos].tolist(),
            velocity=data.qvel[self.sim.arm_dofs + self.sim.finger_dofs].tolist(),
        ))
        self.markers_pub.publish(self._markers(stamp, phase))
        self.status_pub.publish(String(data=json.dumps({
            "phase": phase,
            "result": self.sim.result,
            "cup_xyz_m": data.body("cup").xpos.tolist(),
            "peak_cup_base_z_m": self.sim.peak_lift,
        })))


def main():
    rclpy.init()
    node = None
    try:
        node = CupTransferNode()
        rclpy.spin(node)
    except (ExternalShutdownException, KeyboardInterrupt):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
