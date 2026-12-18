import cv2
import numpy as np

from rebotarm_vision.cup_pair import CupPairTracker, annotate_pair
from rebotarm_vision.tabletop_calibration import CameraIntrinsics, TabletopCalibration
from rebotarm_vision.tabletop_detector import TabletopDetector


def test_two_calibrated_orange_rims_and_legacy_single_cup():
    matrix = np.array([[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]])
    intrinsics = CameraIntrinsics((1920, 1080), matrix, np.zeros(5))
    calibration = TabletopCalibration(intrinsics, [np.pi, 0, 0], [0, 0, 0.604], 0.0)
    detector = TabletopDetector(calibration=calibration, use_orange_cup_marker=True)
    frame = np.full((1080, 1920, 3), 184, dtype=np.uint8)
    centers = [(660, 320), (610, 770)]
    for x, y in centers:
        cv2.ellipse(frame, (x + 26, y - 10), (102, 82), 0, 0, 360, (30, 133, 220), -1)
        cv2.circle(frame, (x, y), 75, (205, 219, 227), 5, cv2.LINE_AA)
    cups = detector.detect(frame, cup_pair_mode=True)
    assert len(cups) == 2
    np.testing.assert_allclose(sorted([c.center_px for c in cups], key=lambda p: p[1]), centers, atol=4)
    assert [d.label for d in detector.detect(frame)] == ["cup"]
    assert TabletopDetector().detect(frame, cup_pair_mode=True) == []
    assert detector.detect(frame[::2, ::2], cup_pair_mode=True) == []
    records = [dict(c.as_dict(), base_frame="base_link",
                    base_xyz_m=calibration.base_point(c.center_px, 0.104)) for c in cups]
    ready = CupPairTracker(0.075, min_frames=1).update(records)
    assert len(ready) == 2
    assert annotate_pair(frame, cups, ready).shape == frame.shape


def record(x, y, px, py):
    return dict(label="cup", base_frame="base_link", base_xyz_m=[x, y, 0.104], center_px=[px, py])


def test_pair_stays_ordered_with_contour_swaps_and_requires_fresh_confirmation():
    tracker = CupPairTracker(0.075)
    a, b = record(0.4, -0.1, 480, 295), record(0.4, 0.1, 430, 780)
    assert tracker.update([b, a]) == []
    assert tracker.update([a, b]) == []
    ready = tracker.update([b, a])
    assert [r["cup_id"] for r in ready] == ["A", "B"]
    assert ready[0]["center_px"] == a["center_px"]
    assert tracker.update([a, b]) == ready
    assert tracker.update([b]) == []
    assert tracker.update([b, a]) == []
    assert tracker.update([a, b]) == []
    assert tracker.update([a, b]) == ready
    assert tracker.generation == 2
    assert tracker.update([a, record(0.41, 0.1, 410, 780)]) == []


def test_ambiguous_missing_and_uncalibrated_candidates_are_not_ready():
    tracker = CupPairTracker(0.075, min_frames=1)
    a, b = record(0.4, -0.1, 480, 295), record(0.25, -0.1, 760, 305)
    assert tracker.update([b, a])[0]["center_px"] == a["center_px"]
    for records in ([], [a], [b, a, a], [a, a], [a, {}], [a, record(np.nan, 0, 0, 0)]):
        assert tracker.update(records) == []


def test_glared_pale_orange_cup_still_detected_in_pair():
    matrix = np.array([[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]])
    intrinsics = CameraIntrinsics((1920, 1080), matrix, np.zeros(5))
    calibration = TabletopCalibration(intrinsics, [np.pi, 0, 0], [0, 0, 0.604], 0.0)
    detector = TabletopDetector(calibration=calibration, use_orange_cup_marker=True)
    frame = np.full((1080, 1920, 3), 210, dtype=np.uint8)
    # Cup A: vivid orange; Cup B: washed-out glare orange (HSV S ~ 85, still distinct from white table S ~ 0)
    cv2.ellipse(frame, (660, 320), (88, 82), 0, 0, 360, (30, 133, 220), -1)
    cv2.circle(frame, (660, 320), 75, (215, 222, 228), 5, cv2.LINE_AA)
    cv2.ellipse(frame, (610, 770), (88, 82), 0, 0, 360, (145, 178, 220), -1)
    cv2.circle(frame, (610, 770), 75, (220, 225, 230), 5, cv2.LINE_AA)
    _, pair = detector.detect_with_pair(frame)
    assert len(pair) == 2


def test_touching_merged_orange_cups_split_into_two():
    matrix = np.array([[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]])
    intrinsics = CameraIntrinsics((1920, 1080), matrix, np.zeros(5))
    calibration = TabletopCalibration(intrinsics, [np.pi, 0, 0], [0, 0, 0.604], 0.0)
    detector = TabletopDetector(calibration=calibration, use_orange_cup_marker=True)
    frame = np.full((1080, 1920, 3), 184, dtype=np.uint8)
    # Two close cups whose orange sidewalls bridge into a single figure-8 contour.
    centers = [(520, 540), (705, 540)]
    cv2.rectangle(frame, (520, 495), (705, 585), (30, 133, 220), -1)
    for x, y in centers:
        cv2.circle(frame, (x, y), 78, (30, 133, 220), -1)
        cv2.circle(frame, (x, y), 75, (205, 219, 227), 5, cv2.LINE_AA)
    _, pair = detector.detect_with_pair(frame)
    assert len(pair) == 2
    np.testing.assert_allclose(sorted([c.center_px for c in pair], key=lambda p: p[0]), centers, atol=6)




def test_relative_sensitivity_uses_matching_marker_ids_and_rejects_missing_geometry():
    from dataclasses import replace
    from rebotarm_vision.aruco_table_calibration import ArucoPoseEstimate, ArucoTableLayout
    from rebotarm_vision.cup_pair import relative_sensitivity_m

    layout = ArucoTableLayout.default()
    camera = CameraIntrinsics((1920, 1080), np.array([[1100., 0, 960], [0, 1100., 540], [0, 0, 1]]),
                              np.zeros(5))
    cal = TabletopCalibration(camera, [np.pi, 0, 0], [-.21, 0, .75], 0.)
    ids = (3, 0, 2, 1)
    corners = tuple(cv2.projectPoints(layout.markers[i].world_corners(0.), cal.rvec, cal.tvec,
                                      camera.matrix, camera.distortion)[0].reshape(4, 2) for i in ids)
    pose = ArucoPoseEstimate(cal, ids, 0., corners)
    cups = [dict(center_px=[1250, 390]), dict(center_px=[1270, 730])]
    assert relative_sensitivity_m(layout, pose, cups, .104) < 1e-6
    assert relative_sensitivity_m(layout, replace(pose, marker_ids=ids[:3]), cups, .104) is None
    skew = replace(pose, corners_px=(corners[0] + [25, -15], *corners[1:]))
    assert relative_sensitivity_m(layout, skew, cups, .104) > .001
