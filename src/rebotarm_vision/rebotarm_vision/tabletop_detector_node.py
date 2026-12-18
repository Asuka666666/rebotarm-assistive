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
from .cup_pair import CupPairTracker, annotate_pair, relative_sensitivity_m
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
        self.declare_parameter("cup_pair_mode", False)
        self.declare_parameter("publish_cup_pair", False)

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
        self.pair = None
        self.sidecar_pair = None
        if self.get_parameter("cup_pair_mode").value:
            if self.aruco_tracker is None:
                raise ValueError("cup_pair_mode requires calibration_file and aruco_layout_file")
            self.pair = CupPairTracker(self.detector.cup_rim_diameter_m)
        elif self.get_parameter("publish_cup_pair").value and self.aruco_tracker is not None:
            self.sidecar_pair = CupPairTracker(self.detector.cup_rim_diameter_m)
        self.reported_size_mismatch = False
        rate = self.get_parameter("rate_hz").value
        if not 1.0 <= rate <= 60.0:
            raise ValueError("rate_hz must be between 1 and 60")
        self.show_preview = self.get_parameter("show_preview").value
        # Keep pair observations away from the single-cup motion controller.
        topic = "tabletop/cup_pair" if self.pair else "tabletop/detections"
        self.publisher = self.create_publisher(String, topic, 10)
        self.pair_publisher = (
            self.create_publisher(String, "tabletop/cup_pair", 10) if self.sidecar_pair is not None else None
        )
        preview_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        preview = "tabletop/cup_pair_image" if self.pair else "tabletop/annotated_image"
        self.image_pub = self.create_publisher(Image, preview, preview_qos)
        self._last_preview_pub_t = 0.0
        self._last_sidecar_preview = None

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
        estimate = None
        aruco_live = False
        sidecar_aruco_ok = False
        if self.aruco_tracker is not None and self.intrinsics is not None:
            previous = self.aruco_tracker.last_estimate
            estimate = self.aruco_tracker.update(frame, self.intrinsics)
            if estimate is not None:
                self.calibration = estimate.calibration
                self.detector.calibration = estimate.calibration
                self._update_roi_from_aruco(estimate.calibration, w, h)
                # The tracker can return its previous estimate during brief tag loss.
                aruco_live = estimate is not previous
                # In sidecar mode for the fixed overhead camera, tolerate <0.4s single-frame tag blinks
                # while aruco_tracker holds the 4-tag pose so CupPairTracker does not constantly reset.
                best_age = time.monotonic() - getattr(self.aruco_tracker, "_best_count_time", 0.0)
                sidecar_aruco_ok = aruco_live or best_age < 0.40
        sidecar_detections = []
        if self.pair:
            detections = self.detector.detect(frame, cup_pair_mode=True) if aruco_live else []
        elif self.sidecar_pair is not None:
            detections, sidecar_detections = self.detector.detect_with_pair(frame, want_pair=sidecar_aruco_ok)
        else:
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
        if self.pair:
            payload["detections"] = self.pair.update(payload["detections"])
            payload["pair_ready"] = bool(payload["detections"])
            payload["pair_generation"] = self.pair.generation
            payload["candidate_count"] = len(detections)
            if payload["pair_ready"]:
                payload["relative_sensitivity_m"] = relative_sensitivity_m(
                    self.aruco_tracker.layout, estimate, payload["detections"], self.feature_heights["cup"],
                )
        if self.aruco_tracker is not None and self.aruco_tracker.last_estimate is not None:
            est = self.aruco_tracker.last_estimate
            payload["aruco_pose"] = {
                "live": aruco_live,
                "marker_ids": list(est.marker_ids),
                "reprojection_rms_px": round(est.reprojection_rms_px, 3),
            }
        self.publisher.publish(String(data=json.dumps(payload)))
        sidecar_records = []
        if self.sidecar_pair is not None:
            sidecar_obs = self._observations(sidecar_detections, (w, h))
            sidecar_records = self.sidecar_pair.update(sidecar_obs)
            pair_payload = {
                "stamp": {"sec": stamp.sec, "nanosec": stamp.nanosec},
                "image_size_px": [w, h],
                "detections": sidecar_records,
                "pair_ready": bool(sidecar_records),
                "pair_generation": self.sidecar_pair.generation,
                "candidate_count": len(sidecar_detections),
            }
            if "aruco_pose" in payload:
                pair_payload["aruco_pose"] = dict(payload["aruco_pose"], live=sidecar_aruco_ok)
            self.pair_publisher.publish(String(data=json.dumps(pair_payload)))
        now_mono = time.monotonic()
        if sidecar_records:
            self._last_sidecar_preview = (now_mono, sidecar_detections, sidecar_records)
        elif self._last_sidecar_preview is not None and (now_mono - self._last_sidecar_preview[0]) > 1.2:
            self._last_sidecar_preview = None
        want_pub = self.image_pub.get_subscription_count() > 0 and (now_mono - self._last_preview_pub_t) >= 0.10
        need_image = self.show_preview or want_pub
        if need_image:
            if self.pair:
                vis = annotate_pair(frame, detections, payload["detections"])
            elif sidecar_records:
                vis = annotate_pair(frame, sidecar_detections, sidecar_records)
            elif self._last_sidecar_preview is not None:
                _, cached_dets, cached_recs = self._last_sidecar_preview
                vis = annotate_pair(frame, cached_dets, cached_recs)
            else:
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
