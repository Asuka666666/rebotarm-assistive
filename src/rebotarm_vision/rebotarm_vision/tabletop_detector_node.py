"""Live read-only tabletop perception using the global camera."""

import json
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String

from .aruco_table_calibration import ArucoTableLayout, ArucoTableTracker, draw_aruco_overlay
from .camera_selection import select_camera
from .latest_frame import LatestFrame
from .tabletop_calibration import CameraIntrinsics, TabletopCalibration
from .tabletop_detector import DEFAULT_TABLE_ROI, TabletopDetector, annotate


PREVIEW = "reBot Arm - Tabletop Detection"


class TabletopDetectorNode(Node):
    def __init__(self):
        super().__init__("tabletop_detector")
        cv2.setNumThreads(2)
        self.declare_parameter("camera_device", "")
        self.declare_parameter("frame_width", 1920)
        self.declare_parameter("frame_height", 1080)
        self.declare_parameter("camera_fps", 30)
        self.declare_parameter("rate_hz", 20.0)
        self.declare_parameter("table_roi", list(DEFAULT_TABLE_ROI))
        self.declare_parameter("show_preview", True)
        self.declare_parameter("calibration_file", "")
        self.declare_parameter("aruco_layout_file", "")
        self.declare_parameter("xy_bias_x_m", 0.0)
        self.declare_parameter("xy_bias_y_m", 0.0)
        self.declare_parameter("cup_rim_height_m", 0.104)
        self.declare_parameter("cup_rim_diameter_m", 0.075)
        self.declare_parameter("use_orange_cup_marker", False)
        self.declare_parameter("tray_rim_height_m", -1.0)

        device = self.get_parameter("camera_device").value
        if not device:
            raise ValueError("Set camera_device to the global camera's /dev/v4l/by-id/...-video-index0")
        source = select_camera("manual", device)
        calibration_file = self.get_parameter("calibration_file").value
        self.intrinsics = None
        self.calibration = None
        if calibration_file:
            cal_data = json.loads(open(calibration_file, encoding="utf-8").read())
            self.intrinsics = CameraIntrinsics.from_dict(cal_data)
            if "base_to_camera_rvec" in cal_data and "base_to_camera_tvec_m" in cal_data:
                self.calibration = TabletopCalibration.load(calibration_file)
        aruco_layout_file = self.get_parameter("aruco_layout_file").value
        self.aruco_tracker = None
        self.xy_bias_m = [
            float(self.get_parameter("xy_bias_x_m").value),
            float(self.get_parameter("xy_bias_y_m").value),
        ]
        if aruco_layout_file:
            if self.intrinsics is None:
                raise ValueError("aruco_layout_file requires calibration_file with camera intrinsics")
            layout = ArucoTableLayout.load(aruco_layout_file)
            self.aruco_tracker = ArucoTableTracker(layout)
            if self.xy_bias_m == [0.0, 0.0]:
                self.xy_bias_m = list(layout.xy_bias_m)
            self.get_logger().info(
                f"Online ArUco tabletop tracking enabled ({len(layout.markers)} markers, min={layout.min_markers})"
            )
        self.feature_heights = {
            name: self.get_parameter(f"{name}_rim_height_m").value for name in ("cup", "tray")
        }
        self.detector = TabletopDetector(
            self.get_parameter("table_roi").value,
            calibration=self.calibration,
            cup_rim_height_m=self.feature_heights["cup"],
            cup_rim_diameter_m=self.get_parameter("cup_rim_diameter_m").value,
            use_orange_cup_marker=self.get_parameter("use_orange_cup_marker").value,
            exclude_robot_base=self.aruco_tracker is not None,
        )
        self.reported_size_mismatch = False
        rate = self.get_parameter("rate_hz").value
        if not 1.0 <= rate <= 60.0:
            raise ValueError("rate_hz must be between 1 and 60")
        self.show_preview = self.get_parameter("show_preview").value
        self.publisher = self.create_publisher(String, "tabletop/detections", 10)
        preview_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.image_pub = self.create_publisher(Image, "tabletop/annotated_image", preview_qos)
        self._last_preview_pub_t = 0.0

        capture = cv2.VideoCapture(source, cv2.CAP_V4L2)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Cannot open global camera {source}. Check permissions and other previews.")
        try:
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.get_parameter("frame_width").value)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.get_parameter("frame_height").value)
            capture.set(cv2.CAP_PROP_FPS, self.get_parameter("camera_fps").value)
            if self.show_preview:
                cv2.namedWindow(PREVIEW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                cv2.resizeWindow(PREVIEW, 1280, 720)
            self.frames = LatestFrame(capture, lambda: self.get_clock().now().to_msg())
        except Exception:
            capture.release()
            raise
        self.last_labels = None
        self.create_timer(1 / rate, self._tick)
        self.get_logger().info(f"Reading {source}; publishing {self.publisher.topic_name}")

    def _tick(self):
        if self.show_preview:
            key = cv2.waitKey(1) & 0xff
            try:
                visible = cv2.getWindowProperty(PREVIEW, cv2.WND_PROP_VISIBLE) >= 1
            except cv2.error:
                visible = False
            if key in (27, ord("q")) or not visible:
                self.show_preview = False
                cv2.destroyAllWindows()
        item = self.frames.take()
        if item is None:
            return
        frame, stamp = item
        h, w = frame.shape[:2]
        aruco_live = False
        if self.aruco_tracker is not None and self.intrinsics is not None:
            estimate = self.aruco_tracker.update(frame, self.intrinsics)
            if estimate is not None:
                self.calibration = estimate.calibration
                self.detector.calibration = estimate.calibration
                self._update_roi_from_aruco(estimate.calibration, w, h)
                aruco_live = True
        detections = self.detector.detect(frame)
        labels = tuple(d.label for d in detections)
        if labels != self.last_labels:
            self.get_logger().info(f"Detected: {', '.join(labels) or 'none'}")
            self.last_labels = labels
        payload = {
            "stamp": {"sec": stamp.sec, "nanosec": stamp.nanosec},
            "image_size_px": [w, h],
            "detections": self._observations(detections, (w, h)),
        }
        if self.aruco_tracker is not None and self.aruco_tracker.last_estimate is not None:
            est = self.aruco_tracker.last_estimate
            payload["aruco_pose"] = {
                "live": aruco_live,
                "marker_ids": list(est.marker_ids),
                "reprojection_rms_px": round(est.reprojection_rms_px, 3),
            }
        self.publisher.publish(String(data=json.dumps(payload)))
        now_mono = time.monotonic()
        want_pub = self.image_pub.get_subscription_count() > 0 and (now_mono - self._last_preview_pub_t) >= 0.10
        need_image = self.show_preview or want_pub
        if need_image:
            vis = annotate(frame, detections)
            if self.aruco_tracker is not None:
                vis = draw_aruco_overlay(vis, self.aruco_tracker.last_estimate, locked=aruco_live)
            if want_pub:
                self._publish_annotated(vis, stamp)
                self._last_preview_pub_t = now_mono
            if self.show_preview:
                cv2.imshow(PREVIEW, vis)

    def _publish_annotated(self, vis, stamp):
        # Keep raw BGR8 preview <= 480x270 (~380 KB) so FastDDS delivers it over SHM
        # instead of fragmenting >512 KB images over UDP loopback and starving /rebotarm/joint_states.
        h, w = vis.shape[:2]
        if w > 480:
            scale = 480.0 / w
            vis = cv2.resize(vis, (480, max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
            h, w = vis.shape[:2]
        msg = Image()
        msg.header.stamp = stamp
        msg.header.frame_id = "table_overhead"
        msg.height = h
        msg.width = w
        msg.encoding = "bgr8"
        msg.step = w * 3
        msg.data = vis.tobytes()
        self.image_pub.publish(msg)

    def _update_roi_from_aruco(self, calibration, width, height):
        """Project physical tabletop bounds around the ArUco markers so camera shifts never clip edges."""
        markers = self.aruco_tracker.layout.markers
        if not markers:
            return
        xs = [m.center_xy_m[0] for m in markers]
        ys = [m.center_xy_m[1] for m in markers]
        margin = 0.09
        x_lo, x_hi = min(xs) - margin, max(xs) + margin
        y_lo, y_hi = min(ys) - margin, max(ys) + margin
        corners_3d = np.array(
            [(x, y, z) for x in (x_lo, x_hi) for y in (y_lo, y_hi) for z in (0.0, 0.105)],
            dtype=np.float64,
        )
        proj, _ = cv2.projectPoints(
            corners_3d,
            calibration.rvec,
            calibration.tvec,
            calibration.intrinsics.matrix,
            calibration.intrinsics.distortion,
        )
        pts = proj.reshape(-1, 2)
        if not np.all(np.isfinite(pts)):
            return
        left = float(np.clip(pts[:, 0].min() / width, 0.005, 0.45))
        right = float(np.clip(pts[:, 0].max() / width, 0.55, 0.995))
        top = float(np.clip(pts[:, 1].min() / height, 0.005, 0.45))
        bottom = float(np.clip(pts[:, 1].max() / height, 0.55, 0.995))
        if left < right - 0.1 and top < bottom - 0.1:
            self.detector.roi = (left, top, right, bottom)

    def _observations(self, detections, image_size):
        records = [d.as_dict() for d in detections]
        if self.calibration is None:
            return records
        if image_size != self.calibration.intrinsics.image_size_px:
            if not self.reported_size_mismatch:
                self.get_logger().error(
                    f"Image size {image_size} differs from calibration; publishing pixels only"
                )
                self.reported_size_mismatch = True
            return records
        for record in records:
            height = self.feature_heights[record["label"]]
            if height < 0:
                continue
            try:
                point = self.calibration.base_point(record["center_px"], height)
            except ValueError:
                continue
            record["base_frame"] = "base_link"
            record["feature_height_above_table_m"] = height
            record["base_xyz_m"] = [
                float(point[0] + self.xy_bias_m[0]),
                float(point[1] + self.xy_bias_m[1]),
                float(point[2]),
            ]
        return records

    def destroy_node(self):
        self.frames.close()
        if self.show_preview:
            cv2.destroyAllWindows()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = TabletopDetectorNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
