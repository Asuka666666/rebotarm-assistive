"""Live wrist-camera cup detection node for IBVS fine alignment."""

import json

import cv2
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from .camera_selection import select_camera
from .latest_frame import LatestFrame
from .wrist_cup_detector import WristCupDetector, WristIBVSCalibration, annotate_wrist

PREVIEW = "reBot Arm - Wrist Camera IBVS"


class WristDetectorNode(Node):
    def __init__(self):
        super().__init__("wrist_detector")
        self.declare_parameter("camera_device", "")
        self.declare_parameter("camera_mode", "real")
        self.declare_parameter("frame_width", 640)
        self.declare_parameter("frame_height", 480)
        self.declare_parameter("camera_fps", 30)
        self.declare_parameter("rate_hz", 20.0)
        self.declare_parameter("show_preview", True)
        self.declare_parameter("ibvs_calibration_file", "")
        self.declare_parameter("min_area_px", 900.0)
        self.declare_parameter("max_target_dist_px", 200.0)

        device = self.get_parameter("camera_device").value
        mode = self.get_parameter("camera_mode").value
        source = select_camera("manual" if device else mode, device)
        cal_file = self.get_parameter("ibvs_calibration_file").value
        self.calibration = WristIBVSCalibration.load(cal_file) if cal_file else None
        self.max_target_dist_px = float(self.get_parameter("max_target_dist_px").value)
        self.detector = WristCupDetector(
            min_area_px=float(self.get_parameter("min_area_px").value),
            target_px=self.calibration.target_px if self.calibration is not None else None,
            max_target_dist_px=self.max_target_dist_px,
        )
        self.show_preview = bool(self.get_parameter("show_preview").value)
        self.publisher = self.create_publisher(String, "wrist/detections", 10)
        self.image_pub = self.create_publisher(Image, "wrist/annotated_image", 1)

        capture = cv2.VideoCapture(source, cv2.CAP_V4L2)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Cannot open wrist camera {source}. Check permissions and other previews.")
        try:
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.get_parameter("frame_width").value))
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.get_parameter("frame_height").value))
            capture.set(cv2.CAP_PROP_FPS, int(self.get_parameter("camera_fps").value))
            if self.show_preview:
                cv2.namedWindow(PREVIEW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                cv2.resizeWindow(PREVIEW, 640, 480)
            self.frames = LatestFrame(capture, lambda: self.get_clock().now().to_msg())
        except Exception:
            capture.release()
            raise

        rate = float(self.get_parameter("rate_hz").value)
        self.create_timer(1.0 / max(1.0, min(60.0, rate)), self._tick)
        self.get_logger().info(f"Wrist camera reading {source}; publishing {self.publisher.topic_name}")

    def _tick(self):
        if self.show_preview:
            key = cv2.waitKey(1) & 0xFF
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
        detection = self.detector.detect(frame)
        payload = {
            "stamp": {"sec": stamp.sec, "nanosec": stamp.nanosec},
            "image_size_px": [w, h],
            "cup": detection.as_dict() if detection is not None else None,
        }
        self.publisher.publish(String(data=json.dumps(payload)))
        need_image = self.show_preview or self.image_pub.get_subscription_count() > 0
        if need_image:
            vis = annotate_wrist(
                frame,
                detection,
                self.calibration,
                max_target_dist_px=self.max_target_dist_px if self.calibration is not None else None,
            )
            if self.image_pub.get_subscription_count() > 0:
                msg = Image()
                msg.header.stamp = stamp
                msg.header.frame_id = "wrist_camera"
                msg.height, msg.width = vis.shape[:2]
                msg.encoding = "bgr8"
                msg.step = msg.width * 3
                msg.data = vis.tobytes()
                self.image_pub.publish(msg)
            if self.show_preview:
                cv2.imshow(PREVIEW, vis)

    def destroy_node(self):
        self.frames.close()
        if self.show_preview:
            cv2.destroyAllWindows()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = WristDetectorNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
