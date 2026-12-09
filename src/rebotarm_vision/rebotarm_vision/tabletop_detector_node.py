"""Live read-only tabletop perception using the global camera."""

import json

import cv2
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

from .camera_selection import select_camera
from .latest_frame import LatestFrame
from .tabletop_calibration import TabletopCalibration
from .tabletop_detector import DEFAULT_TABLE_ROI, TabletopDetector, annotate


PREVIEW = "reBot Arm - Tabletop Detection"


class TabletopDetectorNode(Node):
    def __init__(self):
        super().__init__("tabletop_detector")
        self.declare_parameter("camera_device", "")
        self.declare_parameter("frame_width", 1920)
        self.declare_parameter("frame_height", 1080)
        self.declare_parameter("camera_fps", 30)
        self.declare_parameter("rate_hz", 20.0)
        self.declare_parameter("table_roi", list(DEFAULT_TABLE_ROI))
        self.declare_parameter("show_preview", True)
        self.declare_parameter("calibration_file", "")
        self.declare_parameter("cup_rim_height_m", 0.104)
        self.declare_parameter("cup_rim_diameter_m", 0.075)
        self.declare_parameter("use_orange_cup_marker", False)
        self.declare_parameter("tray_rim_height_m", -1.0)

        device = self.get_parameter("camera_device").value
        if not device:
            raise ValueError("Set camera_device to the global camera's /dev/v4l/by-id/...-video-index0")
        source = select_camera("manual", device)
        calibration_file = self.get_parameter("calibration_file").value
        self.calibration = TabletopCalibration.load(calibration_file) if calibration_file else None
        self.feature_heights = {
            name: self.get_parameter(f"{name}_rim_height_m").value for name in ("cup", "tray")
        }
        self.detector = TabletopDetector(
            self.get_parameter("table_roi").value,
            calibration=self.calibration,
            cup_rim_height_m=self.feature_heights["cup"],
            cup_rim_diameter_m=self.get_parameter("cup_rim_diameter_m").value,
            use_orange_cup_marker=self.get_parameter("use_orange_cup_marker").value,
        )
        self.reported_size_mismatch = False
        rate = self.get_parameter("rate_hz").value
        if not 1.0 <= rate <= 60.0:
            raise ValueError("rate_hz must be between 1 and 60")
        self.show_preview = self.get_parameter("show_preview").value
        self.publisher = self.create_publisher(String, "tabletop/detections", 10)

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
        detections = self.detector.detect(frame)
        labels = tuple(d.label for d in detections)
        if labels != self.last_labels:
            self.get_logger().info(f"Detected: {', '.join(labels) or 'none'}")
            self.last_labels = labels
        self.publisher.publish(String(data=json.dumps({
            "stamp": {"sec": stamp.sec, "nanosec": stamp.nanosec},
            "image_size_px": [w, h],
            "detections": self._observations(detections, (w, h)),
        })))
        if self.show_preview:
            cv2.imshow(PREVIEW, annotate(frame, detections))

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
            record["base_xyz_m"] = point.tolist()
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
