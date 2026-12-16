"""Guided 30-second wrist-camera IBVS calibration without moving the arm."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .camera_selection import select_camera
from .wrist_cup_detector import WristCupDetector, WristIBVSCalibration, annotate_wrist


def _open_wrist_camera(device: str, width: int, height: int):
    source = select_camera("manual" if device else "real", device)
    capture = cv2.VideoCapture(source, cv2.CAP_V4L2)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Cannot open wrist camera {source}")
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_FPS, 30)
    return capture, source


def _capture_stable_center(capture, detector: WristCupDetector, window: str, prompt: str, samples: int = 12):
    """Show live feed; when user presses Space, average `samples` consecutive detections."""
    while True:
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError("Lost wrist camera stream")
        det = detector.detect(frame)
        vis = annotate_wrist(frame, det)
        cv2.rectangle(vis, (8, vis.shape[0] - 42), (vis.shape[1] - 8, vis.shape[0] - 8), (24, 26, 31), -1)
        cv2.putText(vis, prompt, (14, vis.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(window, vis)
        key = cv2.waitKey(15) & 0xFF
        if key in (27, ord("q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            return None, None
        if key == 32:  # Space
            pts = []
            for _ in range(samples * 2):
                ok, f = capture.read()
                if not ok:
                    continue
                d = detector.detect(f)
                if d is not None:
                    pts.append(d.center_px)
                if len(pts) >= samples:
                    break
            if len(pts) < samples:
                print("Cup not stably detected; adjust lighting or position and press Space again.", flush=True)
                continue
            mean_px = tuple(np.median(np.asarray(pts), axis=0).tolist())
            h, w = frame.shape[:2]
            print(f"Captured {prompt} -> ({mean_px[0]:.2f}, {mean_px[1]:.2f}) px", flush=True)
            return mean_px, (w, h)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="", help="Optional wrist camera device path (auto-detects RealSense RGB if omitted)")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--step-mm", type=float, default=30.0,
                        help="Cup slide distance in mm along +/-X and +/-Y (default: 30 mm)")
    parser.add_argument("--view-offset-x-mm", type=float, default=-60.0,
                        help="Arm XY offset from cup during wrist observation in mm (default: -60 mm = 6cm behind cup)")
    parser.add_argument("--view-offset-y-mm", type=float, default=0.0,
                        help="Arm Y offset from cup during wrist observation in mm (default: 0 mm)")
    parser.add_argument("--obs-pitch-deg", type=float, default=25.0,
                        help="Gripper pitch angle during wrist observation in degrees (default: 25)")
    parser.add_argument("--obs-height-mm", type=float, default=175.0,
                        help="Gripper TCP height Z during wrist observation in mm (default: 175)")
    parser.add_argument("--output", type=Path, default=Path("build/wrist-ibvs-calibration.json"))
    args = parser.parse_args()

    step_m = args.step_mm / 1000.0
    capture, source = _open_wrist_camera(args.device, args.width, args.height)
    detector = WristCupDetector()
    window = "Wrist IBVS Calibration"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 800, 600)

    print(f"Opened wrist camera: {source}", flush=True)
    print("Hold the arm at pick_high centered directly above the cup.", flush=True)
    print("Press SPACE to capture each pose, ESC to cancel.", flush=True)

    try:
        ref_px, image_size = _capture_stable_center(
            capture, detector, window,
            "1/5: Center cup directly under open jaws, press SPACE",
        )
        if ref_px is None:
            return

        prompts = [
            ((+step_m, 0.0), f"2/5: Slide cup +{args.step_mm:.0f}mm in +X (away from base), press SPACE"),
            ((-step_m, 0.0), f"3/5: Slide cup -{args.step_mm:.0f}mm in -X (toward base), press SPACE"),
            ((0.0, +step_m), f"4/5: Slide cup +{args.step_mm:.0f}mm in +Y (robot left), press SPACE"),
            ((0.0, -step_m), f"5/5: Slide cup -{args.step_mm:.0f}mm in -Y (robot right), press SPACE"),
        ]
        obs_pixels = []
        offsets_xy = []
        for offset, text in prompts:
            px, _ = _capture_stable_center(capture, detector, window, text)
            if px is None:
                return
            obs_pixels.append(px)
            offsets_xy.append(offset)

        calibration = WristIBVSCalibration.fit(
            image_size,
            ref_px,
            obs_pixels,
            offsets_xy,
            view_offset_xy_m=(args.view_offset_x_mm / 1000.0, args.view_offset_y_mm / 1000.0),
            obs_pitch_deg=float(args.obs_pitch_deg),
            obs_height_m=float(args.obs_height_mm) / 1000.0,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(calibration.as_dict(), indent=2) + "\n", encoding="utf-8")
        print(f"Saved wrist IBVS calibration to {args.output}", flush=True)
        print(f"Target pixel: {calibration.target_px}, fit RMS: {calibration.fit_rms_mm:.2f} mm", flush=True)
        print(f"pixel_to_base_xy (m/px):\n{calibration.pixel_to_base_xy}", flush=True)
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
