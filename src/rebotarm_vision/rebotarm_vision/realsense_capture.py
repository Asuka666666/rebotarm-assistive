"""Threaded Intel RealSense RGB-D aligned frame reader using pyrealsense2."""
from __future__ import annotations

from threading import Event, Lock, Thread
import time

import numpy as np

from .wrist_mouth_detector import CameraIntrinsics


class LatestRealSenseFrame:
    """Continuously drain a RealSense color+depth pipeline and keep only the newest aligned pair."""

    def __init__(
        self,
        clock,
        *,
        width: int = 640,
        height: int = 480,
        fps: int = 15,
        serial_number: str = "",
    ):
        import pyrealsense2 as rs

        self._rs = rs
        self._clock = clock
        self._lock = Lock()
        self._stop = Event()
        self._latest = None
        self._error: Exception | None = None

        ctx = rs.context()
        devices = list(ctx.query_devices())
        if not devices:
            raise RuntimeError("No Intel RealSense device detected via pyrealsense2.")

        self._pipe = rs.pipeline()
        profile = None
        last_exc: Exception | None = None
        fps_candidates = [int(fps)]
        for fallback_fps in (15, 30):
            if fallback_fps not in fps_candidates:
                fps_candidates.append(fallback_fps)

        for try_fps in fps_candidates:
            cfg = rs.config()
            if serial_number:
                cfg.enable_device(str(serial_number))
            cfg.enable_stream(rs.stream.color, int(width), int(height), rs.format.bgr8, try_fps)
            cfg.enable_stream(rs.stream.depth, int(width), int(height), rs.format.z16, try_fps)
            try:
                profile = self._pipe.start(cfg)
                self.fps = try_fps
                break
            except Exception as exc:
                last_exc = exc
                try:
                    self._pipe.stop()
                except Exception:
                    pass
                self._pipe = rs.pipeline()

        if profile is None:
            raise RuntimeError(f"Failed to start RealSense RGB-D pipeline: {last_exc}")

        dev = profile.get_device()
        self.device_name = dev.get_info(rs.camera_info.name) if dev.supports(rs.camera_info.name) else "RealSense"
        self.serial_number = (
            dev.get_info(rs.camera_info.serial_number) if dev.supports(rs.camera_info.serial_number) else ""
        )
        depth_sensor = dev.first_depth_sensor()
        self.depth_scale = float(depth_sensor.get_depth_scale())
        color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = color_profile.get_intrinsics()
        self.intrinsics = CameraIntrinsics(
            width=int(intr.width),
            height=int(intr.height),
            fx=float(intr.fx),
            fy=float(intr.fy),
            cx=float(intr.ppx),
            cy=float(intr.ppy),
        )
        self._align = rs.align(rs.stream.color)
        self._thread = Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                frames = self._pipe.wait_for_frames(timeout_ms=1500)
                if self._stop.is_set():
                    break
                aligned = self._align.process(frames)
                color_frame = aligned.get_color_frame()
                depth_frame = aligned.get_depth_frame()
                if not color_frame or not depth_frame:
                    continue
                stamp = self._clock()
                bgr = np.asanyarray(color_frame.get_data()).copy()
                depth_m = np.asanyarray(depth_frame.get_data(), dtype=np.float32) * self.depth_scale
                with self._lock:
                    self._latest = (bgr, depth_m, self.intrinsics, stamp)
                    self._error = None
            except Exception as exc:
                if self._stop.is_set():
                    break
                with self._lock:
                    self._error = exc
                time.sleep(0.05)

    def take(self):
        with self._lock:
            item = self._latest
            self._latest = None
            return item

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2.0)
        try:
            self._pipe.stop()
        except Exception:
            pass
