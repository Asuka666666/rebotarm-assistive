#!/usr/bin/env python3
"""Standalone live verification tool for wrist RealSense D435i RGB-D 3D mouth localization.

Run without moving the arm to verify FaceMesh + aligned depth detection, camera-frame XYZ,
and projected base_link XYZ using `build/wrist-camera-extrinsics.json`.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

PROJECT_DIR = Path(__file__).resolve().parents[1]
for extra in (PROJECT_DIR / "build/cup-physics-deps", PROJECT_DIR / "src/rebotarm_vision"):
    if extra.is_dir() and str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from rebotarm_vision.realsense_capture import LatestRealSenseFrame
from rebotarm_vision.wrist_mouth_detector import (
    WristCameraExtrinsics,
    WristMouthDetector,
    annotate_wrist_mouth,
)


def main():
    parser = argparse.ArgumentParser(description="Verify wrist RealSense D435i 3D mouth detection.")
    parser.add_argument(
        "--extrinsics",
        default=str(PROJECT_DIR / "build/wrist-camera-extrinsics.json"),
        help="Path to wrist camera extrinsics JSON",
    )
    parser.add_argument("--fps", type=int, default=15, help="RealSense stream FPS (default: 15)")
    parser.add_argument("--no-window", action="store_true", help="Print detections without OpenCV GUI window")
    parser.add_argument("--seconds", type=float, default=0.0, help="Auto-exit after N seconds (0 = until q/ESC)")
    args = parser.parse_args()

    ext_path = Path(args.extrinsics)
    ext = WristCameraExtrinsics.load(ext_path)
    print(f"[Verify] Extrinsics ({ext_path}): t={ext.translation_m} m, rpy={ext.rpy_deg} deg", flush=True)

    # Preview base_link transform assuming end_link is at the configured head_observe pose
    obs_ee_rot = Rotation.from_euler("ZY", [0.0, ext.head_observe_pitch_deg], degrees=True).as_matrix()
    # grasp_center is 16 mm behind end_link along the gripper's local X axis.
    obs_ee_pos = np.asarray(ext.head_observe_xyz_m, dtype=float) + obs_ee_rot[:, 0] * 0.016

    cam = LatestRealSenseFrame(lambda: time.monotonic(), width=640, height=480, fps=args.fps)
    det = WristMouthDetector()
    print(
        f"[Verify] Opened {cam.device_name} (SN {cam.serial_number}) "
        f"640x480@{cam.fps}fps intr={cam.intrinsics.as_dict()}",
        flush=True,
    )
    if not args.no_window:
        cv2.namedWindow("Wrist D435i Head 3D Verify", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow("Wrist D435i Head 3D Verify", 800, 600)

    t0 = time.monotonic()
    last_print = 0.0
    try:
        while True:
            if args.seconds > 0 and (time.monotonic() - t0) >= args.seconds:
                break
            item = cam.take()
            if item is None:
                time.sleep(0.01)
                continue
            bgr, depth_m, intr, _ = item
            mouth = det.detect(bgr, depth_m, intr)
            now = time.monotonic()
            if mouth is not None and now - last_print >= 0.4:
                last_print = now
                base_est = ext.optical_to_base(mouth.cam_xyz_m, obs_ee_pos, obs_ee_rot)
                print(
                    f"  mouth px=({mouth.center_px[0]:.0f},{mouth.center_px[1]:.0f}) "
                    f"depth={mouth.depth_m * 100:.1f}cm (valid={mouth.valid_depth_ratio * 100:.0f}%) "
                    f"cam=({mouth.cam_xyz_m[0]*100:+.1f},{mouth.cam_xyz_m[1]*100:+.1f},{mouth.cam_xyz_m[2]*100:+.1f})cm "
                    f"est_base@obs=({base_est[0]*100:.1f},{base_est[1]*100:+.1f},{base_est[2]*100:.1f})cm",
                    flush=True,
                )
            if not args.no_window:
                vis = annotate_wrist_mouth(bgr.copy(), mouth, has_depth=True, mouth_enabled=True)
                cv2.imshow("Wrist D435i Head 3D Verify", vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
    finally:
        det.close()
        cam.close()
        if not args.no_window:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
