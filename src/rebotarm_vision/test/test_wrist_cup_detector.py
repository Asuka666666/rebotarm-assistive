import json

import cv2
import numpy as np

from rebotarm_vision.wrist_cup_detector import WristCupDetector, WristIBVSCalibration


def test_wrist_cup_detector_finds_orange_cup():
    frame = np.full((480, 640, 3), 220, dtype=np.uint8)
    # Draw an orange cup rim/body in BGR (orange ≈ B=20, G=120, R=245)
    cv2.circle(frame, (355, 215), 55, (20, 120, 245), -1)
    detector = WristCupDetector()
    det = detector.detect(frame)
    assert det is not None
    assert abs(det.center_px[0] - 355.0) < 1.5
    assert abs(det.center_px[1] - 215.0) < 1.5


def test_wrist_cup_detector_ignores_distant_background_blob():
    frame = np.full((480, 640, 3), 220, dtype=np.uint8)
    # Huge warm/orange distraction far away in upper-left (like wooden desk/box outside table)
    cv2.rectangle(frame, (80, 60), (260, 200), (20, 120, 245), -1)
    # Real cup near calibrated target_px = (471.4, 325.9)
    cv2.circle(frame, (440, 310), 42, (20, 120, 245), -1)
    detector = WristCupDetector(target_px=(471.4, 325.9), max_target_dist_px=200.0)
    det = detector.detect(frame)
    assert det is not None
    assert abs(det.center_px[0] - 440.0) < 2.0
    assert abs(det.center_px[1] - 310.0) < 2.0

    # If only the distant distraction exists, return None instead of chasing it
    frame_bg_only = np.full((480, 640, 3), 220, dtype=np.uint8)
    cv2.rectangle(frame_bg_only, (80, 60), (260, 200), (20, 120, 245), -1)
    assert detector.detect(frame_bg_only) is None


def test_wrist_ibvs_calibration_fit_and_step_clamping(tmp_path):
    target_px = (320.0, 240.0)
    # True Jacobian: camera u points along -Y (0.4 mm/px), camera v points along -X (0.5 mm/px)
    true_j = np.array([
        [0.0, -0.0005],
        [-0.0004, 0.0],
    ])
    offsets = np.array([
        [0.03, 0.0],
        [-0.03, 0.0],
        [0.0, 0.03],
        [0.0, -0.03],
    ])
    inv_j = np.linalg.inv(true_j)
    obs_px = np.array([target_px + inv_j @ off for off in offsets])

    cal = WristIBVSCalibration.fit((640, 480), target_px, obs_px, offsets, gain=0.8, max_step_m=0.025)
    assert cal.fit_rms_mm < 1e-4
    np.testing.assert_allclose(cal.pixel_to_base_xy, true_j, atol=1e-9)

    path = tmp_path / "wrist_ibvs.json"
    path.write_text(json.dumps(cal.as_dict()), encoding="utf-8")
    loaded = WristIBVSCalibration.load(path)

    # Small error: cup shifted +10 mm in X -> dv = -20 px -> correction should be +8 mm in X (gain=0.8)
    delta_xy, err_px = loaded.compute_correction((320.0, 220.0))
    assert abs(err_px - 20.0) < 1e-6
    np.testing.assert_allclose(delta_xy, [0.008, 0.0], atol=1e-6)

    # Large error should be clamped to max_step_m = 0.025 m
    big_delta, _ = loaded.compute_correction((320.0, 40.0))
    assert abs(np.linalg.norm(big_delta) - 0.025) < 1e-6


def test_wrist_cup_detector_accepts_extra_steep_target_and_metadata(tmp_path):
    frame = np.full((480, 640, 3), 220, dtype=np.uint8)
    # Cup near 45-deg target (220, 200), far (>250 px) from 25-deg target (471, 326)
    cv2.circle(frame, (220, 200), 48, (20, 120, 245), -1)

    single = WristCupDetector(target_px=(471.4, 325.9), max_target_dist_px=200.0)
    assert single.detect(frame) is None

    dual = WristCupDetector(
        target_px=(471.4, 325.9),
        extra_targets_px=((225.0, 205.0),),
        max_target_dist_px=200.0,
    )
    det = dual.detect(frame)
    assert det is not None
    assert abs(det.center_px[0] - 220.0) < 2.0
    assert abs(det.center_px[1] - 200.0) < 2.0

    cal45 = WristIBVSCalibration(
        image_size_px=(640, 480),
        target_px=(225.0, 205.0),
        pixel_to_base_xy=np.array([[0.0, -0.0004], [-0.0004, 0.0]]),
        obs_pitch_deg=45.0,
        obs_height_m=0.190,
        view_offset_xy_m=(0.0, 0.0),
    )
    p = tmp_path / "cal45.json"
    p.write_text(json.dumps(cal45.as_dict()), encoding="utf-8")
    loaded = WristIBVSCalibration.load(p)
    assert loaded.obs_pitch_deg == 45.0
    assert abs(loaded.obs_height_m - 0.190) < 1e-6
    assert loaded.view_offset_xy_m == (0.0, 0.0)
