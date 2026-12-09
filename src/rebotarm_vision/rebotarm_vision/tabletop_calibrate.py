"""Collect calibration observations for the fixed global camera."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .camera_selection import select_camera
from .tabletop_calibration import CameraIntrinsics, fit_table_pose, validate_table_pose


def _open_camera(device):
    source = select_camera("manual", device)
    capture = cv2.VideoCapture(source, cv2.CAP_V4L2)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Cannot open {source}; close any preview using it")
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    capture.set(cv2.CAP_PROP_FPS, 30)
    return capture


def _read(capture):
    ok, frame = capture.read()
    if not ok:
        raise RuntimeError("No camera frame received")
    return frame


def _show(window, frame, text, scale):
    preview = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.rectangle(preview, (9, 8), (preview.shape[1] - 9, 39), (25, 28, 33), -1)
    cv2.putText(preview, text, (17, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 245, 245),
                1, cv2.LINE_AA)
    cv2.imshow(window, preview)


def _intrinsics(capture, pattern, square_mm):
    window = "Tabletop calibration - checkerboard"
    print("Move the board through the center and corners and tilt it between shots.", flush=True)
    print("Space captures; Enter fits after at least 12 views; Esc cancels.", flush=True)
    world = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    world[:, :2] = np.mgrid[:pattern[0], :pattern[1]].T.reshape(-1, 2) * square_mm / 1000
    samples = []
    while True:
        frame = _read(capture)
        _show(window, frame, f"Checkerboard views: {len(samples)}    Space: capture    Enter: fit    Esc: cancel",
              0.65)
        key = cv2.waitKey(1) & 0xff
        if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            return None
        if key == 32:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            ok, corners = cv2.findChessboardCornersSB(gray, pattern)
            if ok:
                samples.append(corners)
                print(f"Captured view {len(samples)}", flush=True)
            else:
                print("Board corners were not detected. Check inner corner counts and lighting.", flush=True)
        if key in (10, 13) and len(samples) >= 12:
            height, width = frame.shape[:2]
            rms, matrix, distortion, _, _ = cv2.calibrateCamera([world] * len(samples), samples,
                                                               (width, height), None, None)
            print(f"Intrinsic reprojection RMS: {rms:.3f} px", flush=True)
            return {**CameraIntrinsics((width, height), matrix, distortion.ravel()).as_dict(),
                    "intrinsic_reprojection_rms_px": float(rms)}


def _collect_pixels(frame, points):
    window = "Tabletop calibration - reference points"
    scale = 0.65
    clicks = []
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

    def on_click(event, x, y, _flags, _data):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < len(points) and y > 43:
            clicks.append((x / scale, y / scale))
        elif event == cv2.EVENT_RBUTTONDOWN and clicks:
            clicks.pop()

    cv2.setMouseCallback(window, on_click)
    while True:
        marked = frame.copy()
        for index, click in enumerate(clicks, start=1):
            x, y = np.rint(click).astype(int)
            cv2.drawMarker(marked, (x, y), (25, 210, 255), cv2.MARKER_CROSS, 26, 3)
            cv2.putText(marked, str(index), (x + 9, y - 7), cv2.FONT_HERSHEY_SIMPLEX,
                        0.75, (25, 210, 255), 2)
        if len(clicks) < len(points):
            x, y = points[len(clicks)]
            prompt = f"Click point {len(clicks)+1} / {len(points)} at base XY ({x:.3f}, {y:.3f}) m"
        else:
            prompt = "Enter: fit and check    Right click: undo    Esc: cancel"
        _show(window, marked, prompt, scale)
        key = cv2.waitKey(20) & 0xff
        if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            return None
        if key in (10, 13) and len(clicks) == len(points):
            return clicks


def _table_pose(capture, intrinsics_path, reference_path, max_error_mm):
    intrinsics = CameraIntrinsics.from_dict(json.loads(intrinsics_path.read_text(encoding="utf-8")))
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    fit = reference["fit_xy_m"]
    verify = reference["verify_xy_m"]
    if len(fit) < 4 or not verify or {tuple(p) for p in fit} & {tuple(p) for p in verify}:
        raise ValueError("provide at least four fit points and a distinct verification point")
    for _ in range(15):
        frame = _read(capture)
    h, w = frame.shape[:2]
    if (w, h) != intrinsics.image_size_px:
        raise ValueError(f"camera produced {w}x{h}, expected {intrinsics.image_size_px}")
    clicks = _collect_pixels(frame, fit + verify)
    if clicks is None:
        return None
    calibration = fit_table_pose(intrinsics, fit, clicks[:len(fit)], reference.get("table_z_m", 0.0))
    errors = validate_table_pose(calibration, verify, clicks[len(fit):])
    print(f"Independent XY error (mm): {np.round(errors, 2).tolist()}", flush=True)
    if max_error_mm is not None and errors.max() > max_error_mm:
        raise ValueError(f"largest error {errors.max():.2f} mm exceeds requested {max_error_mm:.2f} mm")
    return {**calibration.as_dict(), "verification_errors_mm": errors.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    intrinsics = stages.add_parser("intrinsics")
    intrinsics.add_argument("--inner-corners", nargs=2, type=int, default=(9, 6), metavar=("COLS", "ROWS"))
    intrinsics.add_argument("--square-mm", type=float, required=True)
    table = stages.add_parser("table")
    table.add_argument("--intrinsics", required=True, type=Path)
    table.add_argument("--reference", required=True, type=Path)
    table.add_argument("--max-error-mm", type=float)
    for stage in (intrinsics, table):
        stage.add_argument("--device", required=True)
        stage.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.stage == "intrinsics" and (not np.isfinite(args.square_mm) or args.square_mm <= 0
                                        or min(args.inner_corners) < 3):
        parser.error("use positive square-mm and at least 3 inner corners per side")
    capture = _open_camera(args.device)
    try:
        if args.stage == "intrinsics":
            result = _intrinsics(capture, tuple(args.inner_corners), args.square_mm)
        else:
            result = _table_pose(capture, args.intrinsics, args.reference, args.max_error_mm)
    finally:
        capture.release()
        cv2.destroyAllWindows()
    if result is not None:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
