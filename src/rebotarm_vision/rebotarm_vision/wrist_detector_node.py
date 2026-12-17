"""Live wrist-camera cup IBVS + RealSense RGB-D mouth 3D detection node."""

import json
from pathlib import Path
import time

import cv2
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from std_srvs.srv import SetBool

from .camera_selection import select_camera
from .latest_frame import LatestFrame
from .realsense_capture import LatestRealSenseFrame
from .wrist_cup_detector import WristCupDetector, WristIBVSCalibration, annotate_wrist
from .wrist_mouth_detector import WristMouthDetector, annotate_wrist_mouth

PREVIEW = "reBot Arm - Wrist Camera IBVS + Head 3D"


class WristDetectorNode(Node):
    def __init__(self):
        super().__init__("wrist_detector")
        cv2.setNumThreads(2)
        self.declare_parameter("camera_device", "")
        self.declare_parameter("camera_mode", "real")
        self.declare_parameter("frame_width", 640)
        self.declare_parameter("frame_height", 480)
        self.declare_parameter("camera_fps", 30)
        self.declare_parameter("realsense_fps", 15)
        self.declare_parameter("rate_hz", 20.0)
        self.declare_parameter("mouth_rate_hz", 10.0)
        self.declare_parameter("use_realsense_depth", True)
        self.declare_parameter("enable_mouth_detection", True)
        self.declare_parameter("show_preview", True)
        self.declare_parameter("ibvs_calibration_file", "")
        self.declare_parameter("steep_ibvs_calibration_file", "")
        self.declare_parameter("min_area_px", 900.0)
        self.declare_parameter("max_target_dist_px", 200.0)

        device = str(self.get_parameter("camera_device").value or "").strip()
        mode = str(self.get_parameter("camera_mode").value or "real").strip()
        width = int(self.get_parameter("frame_width").value)
        height = int(self.get_parameter("frame_height").value)
        cal_file = self.get_parameter("ibvs_calibration_file").value
        self.calibration = WristIBVSCalibration.load(cal_file) if cal_file and Path(cal_file).is_file() else None
        steep_file = self.get_parameter("steep_ibvs_calibration_file").value
        self.steep_calibration = (
            WristIBVSCalibration.load(steep_file) if steep_file and Path(steep_file).is_file() else None
        )
        self.max_target_dist_px = float(self.get_parameter("max_target_dist_px").value)
        self.detector = WristCupDetector(
            min_area_px=float(self.get_parameter("min_area_px").value),
            target_px=self.calibration.target_px if self.calibration is not None else None,
            extra_targets_px=(
                (self.steep_calibration.target_px,) if self.steep_calibration is not None else ()
            ),
            max_target_dist_px=self.max_target_dist_px,
        )
        self.mouth_enabled = bool(self.get_parameter("enable_mouth_detection").value)
        self.mouth_interval_sec = 1.0 / max(1.0, min(30.0, float(self.get_parameter("mouth_rate_hz").value)))
        self._last_mouth_run = 0.0
        self._last_mouth = None
        self.mouth_detector = WristMouthDetector()

        self.show_preview = bool(self.get_parameter("show_preview").value)
        self.publisher = self.create_publisher(String, "wrist/detections", 10)
        preview_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.image_pub = self.create_publisher(Image, "wrist/annotated_image", preview_qos)
        self._last_preview_pub_t = 0.0
        self.create_service(SetBool, "wrist/set_mouth_detection", self._set_mouth_detection)

        self.has_depth = False
        self.rs_frames = None
        self.v4l_frames = None
        source_desc = ""

        want_realsense = (
            bool(self.get_parameter("use_realsense_depth").value)
            and mode == "real"
            and (not device or "realsense" in device.lower())
        )
        if want_realsense:
            try:
                rs_fps = int(self.get_parameter("realsense_fps").value)
                self.rs_frames = LatestRealSenseFrame(
                    lambda: self.get_clock().now().to_msg(),
                    width=width,
                    height=height,
                    fps=rs_fps,
                )
                self.has_depth = True
                source_desc = (
                    f"{self.rs_frames.device_name} (SN {self.rs_frames.serial_number}, "
                    f"RGB-D {width}x{height}@{self.rs_frames.fps}fps)"
                )
            except Exception as exc:
                self.get_logger().warn(
                    f"RealSense RGB-D unavailable ({exc}); falling back to V4L2 RGB-only wrist capture."
                )

        if self.rs_frames is None:
            source = select_camera("manual" if device else mode, device)
            capture = cv2.VideoCapture(source, cv2.CAP_V4L2)
            if not capture.isOpened():
                capture.release()
                raise RuntimeError(f"Cannot open wrist camera {source}. Check permissions and other previews.")
            try:
                capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                capture.set(cv2.CAP_PROP_FPS, int(self.get_parameter("camera_fps").value))
                self.v4l_frames = LatestFrame(capture, lambda: self.get_clock().now().to_msg())
                source_desc = f"V4L2 {source} (RGB only)"
            except Exception:
                capture.release()
                raise

        if self.show_preview:
            cv2.namedWindow(PREVIEW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(PREVIEW, width, height)

        rate = float(self.get_parameter("rate_hz").value)
        self.create_timer(1.0 / max(1.0, min(60.0, rate)), self._tick)
        self.get_logger().info(
            f"Wrist camera reading {source_desc}; publishing {self.publisher.topic_name} "
            f"(depth={'on' if self.has_depth else 'off'}, mouth={'on' if self.mouth_enabled else 'off'})"
        )

    def _set_mouth_detection(self, request, response):
        self.mouth_enabled = bool(request.data)
        if not self.mouth_enabled:
            self._last_mouth = None
        response.success = True
        response.message = "腕部头部 3D 识别已开启" if self.mouth_enabled else "腕部头部 3D 识别已暂停"
        return response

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

        depth_m = None
        intrinsics = None
        if self.rs_frames is not None:
            item = self.rs_frames.take()
            if item is None:
                return
            frame, depth_m, intrinsics, stamp = item
        else:
            item = self.v4l_frames.take()
            if item is None:
                return
            frame, stamp = item

        h, w = frame.shape[:2]
        detection = self.detector.detect(frame)

        mouth = None
        mouth_fresh = False
        if self.mouth_enabled and self.has_depth and depth_m is not None and intrinsics is not None:
            now = time.monotonic()
            if now - self._last_mouth_run >= self.mouth_interval_sec:
                self._last_mouth_run = now
                self._last_mouth = self.mouth_detector.detect(frame, depth_m, intrinsics)
                mouth_fresh = True
            mouth = self._last_mouth
        else:
            self._last_mouth = None

        payload = {
            "stamp": {"sec": stamp.sec, "nanosec": stamp.nanosec},
            "image_size_px": [w, h],
            "has_depth": bool(self.has_depth and depth_m is not None),
            "intrinsics": intrinsics.as_dict() if intrinsics is not None else None,
            "mouth_enabled": bool(self.mouth_enabled),
            # Cached landmarks keep the preview smooth but are not a new 3D sample.
            "mouth_fresh": mouth_fresh,
            "cup": detection.as_dict() if detection is not None else None,
            "mouth": mouth.as_dict() if mouth is not None else None,
        }
        self.publisher.publish(String(data=json.dumps(payload)))

        now_mono = time.monotonic()
        want_pub = self.image_pub.get_subscription_count() > 0 and (now_mono - self._last_preview_pub_t) >= 0.10
        need_image = self.show_preview or want_pub
        if need_image:
            if mouth is not None:
                # Suppress orange-cup HSV overlay while a human face is tracked (skin hue overlaps orange).
                vis = frame.copy()
            else:
                vis = annotate_wrist(
                    frame,
                    detection,
                    self.calibration,
                    max_target_dist_px=self.max_target_dist_px if self.calibration is not None else None,
                    steep_calibration=self.steep_calibration,
                )
            annotate_wrist_mouth(
                vis,
                mouth,
                has_depth=self.has_depth,
                mouth_enabled=self.mouth_enabled,
            )
            if want_pub:
                # Keep raw BGR8 preview <= 400x300 (~360 KB) so FastDDS delivers it over SHM
                # without UDP fragmentation or RTPS retransmission storms.
                pub_vis = vis
                ph, pw = pub_vis.shape[:2]
                if pw > 400:
                    scale = 400.0 / pw
                    pub_vis = cv2.resize(pub_vis, (400, max(1, round(ph * scale))), interpolation=cv2.INTER_AREA)
                msg = Image()
                msg.header.stamp = stamp
                msg.header.frame_id = "wrist_camera"
                msg.height, msg.width = pub_vis.shape[:2]
                msg.encoding = "bgr8"
                msg.step = msg.width * 3
                msg.data = pub_vis.tobytes()
                self.image_pub.publish(msg)
                self._last_preview_pub_t = now_mono
            if self.show_preview:
                cv2.imshow(PREVIEW, vis)

    def destroy_node(self):
        if self.rs_frames is not None:
            self.rs_frames.close()
        if self.v4l_frames is not None:
            self.v4l_frames.close()
        if self.mouth_detector is not None:
            self.mouth_detector.close()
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
