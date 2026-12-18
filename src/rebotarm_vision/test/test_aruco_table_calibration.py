import json

import cv2
import numpy as np

from rebotarm_vision.aruco_sheet import render_aruco_sheet
from rebotarm_vision.aruco_table_calibration import (
    ARUCO_DICTIONARIES,
    ArucoTableLayout,
    ArucoTableTracker,
)
from rebotarm_vision.tabletop_calibration import CameraIntrinsics


def _render_synthetic_table(layout: ArucoTableLayout, intrinsics: CameraIntrinsics,
                            rvec: np.ndarray, tvec: np.ndarray, visible_ids=None) -> np.ndarray:
    w, h = intrinsics.image_size_px
    canvas = np.full((h, w, 3), 235, dtype=np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICTIONARIES[layout.dictionary])
    marker_px = 240
    src = np.array([[0, 0], [marker_px - 1, 0], [marker_px - 1, marker_px - 1], [0, marker_px - 1]],
                   dtype=np.float32)

    for spec in layout.markers:
        if visible_ids is not None and spec.marker_id not in visible_ids:
            continue
        marker = cv2.aruco.generateImageMarker(dictionary, spec.marker_id, marker_px)
        marker_bgr = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
        world_corners = spec.world_corners(layout.table_z_m)
        dst = cv2.projectPoints(world_corners, rvec, tvec, intrinsics.matrix,
                                intrinsics.distortion)[0].reshape(4, 2).astype(np.float32)
        homography = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(marker_bgr, homography, (w, h), borderValue=(235, 235, 235))
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.rint(dst).astype(np.int32), 255)
        canvas[mask > 0] = warped[mask > 0]
    return canvas


def test_aruco_tracker_recovers_pose_survives_camera_bump_and_occlusion(tmp_path, monkeypatch):
    now = 10.0
    monkeypatch.setattr("rebotarm_vision.aruco_table_calibration.time.monotonic", lambda: now)
    layout = ArucoTableLayout.default(size_m=0.045, table_z_m=0.0)
    layout_path = tmp_path / "layout.json"
    layout_path.write_text(json.dumps(layout.as_dict()), encoding="utf-8")
    loaded = ArucoTableLayout.load(layout_path)

    intrinsics = CameraIntrinsics(
        (1920, 1080),
        np.array([[1050.0, 0.0, 960.0], [0.0, 1050.0, 540.0], [0.0, 0.0, 1.0]]),
        np.zeros(5),
    )
    tracker = ArucoTableTracker(loaded)

    # Initial overhead pose
    rvec1 = np.array([0.0, np.pi - 0.04, 0.02])
    tvec1 = -cv2.Rodrigues(rvec1)[0] @ np.array([0.21, 0.0, 0.65])
    frame1 = _render_synthetic_table(loaded, intrinsics, rvec1, tvec1)
    est1 = tracker.update(frame1, intrinsics)
    assert est1 is not None
    assert set(est1.marker_ids) == {0, 1, 2, 3}
    assert est1.reprojection_rms_px < 1.0

    cup_world = np.array([0.32, -0.11, 0.104])
    cup_px1 = cv2.projectPoints(cup_world.reshape(1, 3), rvec1, tvec1,
                                intrinsics.matrix, intrinsics.distortion)[0].reshape(2)
    recovered1 = est1.calibration.base_point(cup_px1, 0.104)
    assert np.linalg.norm(recovered1 - cup_world) < 0.002

    # Simulate bumping the camera bracket by 2.5 cm and tilting it 3 degrees
    rvec2 = np.array([0.05, np.pi - 0.09, -0.04])
    tvec2 = -cv2.Rodrigues(rvec2)[0] @ np.array([0.235, 0.02, 0.63])
    frame2 = _render_synthetic_table(loaded, intrinsics, rvec2, tvec2)
    est2 = tracker.update(frame2, intrinsics)
    assert est2 is not None
    cup_px2 = cv2.projectPoints(cup_world.reshape(1, 3), rvec2, tvec2,
                                intrinsics.matrix, intrinsics.distortion)[0].reshape(2)
    recovered2 = est2.calibration.base_point(cup_px2, 0.104)
    assert np.linalg.norm(recovered2 - cup_world) < 0.002

    # Simulate arm occluding 2 of the 4 markers
    frame3 = _render_synthetic_table(loaded, intrinsics, rvec2, tvec2, visible_ids={0, 2})
    # A short drop holds the previous solution, which pair mode must not treat as live.
    assert tracker.update(frame3, intrinsics) is est2
    now += 1.6
    est3 = tracker.update(frame3, intrinsics)
    assert est3 is not None
    assert set(est3.marker_ids) == {0, 2}


def test_aruco_sheet_renders_a4():
    layout = ArucoTableLayout.default(size_m=0.04)
    sheet = render_aruco_sheet(layout)
    assert sheet.ndim == 3 and sheet.shape[2] == 3
    assert sheet.shape[0] > 3000 and sheet.shape[1] > 2000
