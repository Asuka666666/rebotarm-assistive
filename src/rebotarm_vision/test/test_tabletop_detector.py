import cv2
import numpy as np

from rebotarm_vision.tabletop_calibration import CameraIntrinsics, TabletopCalibration
from rebotarm_vision.tabletop_detector import TabletopDetector


def tabletop(cup=None, tray=True):
    frame = np.full((1080, 1920, 3), 184, dtype=np.uint8)
    if cup:
        cv2.circle(frame, cup, 74, (170, 170, 170), 4, cv2.LINE_AA)
    if tray:
        cv2.rectangle(frame, (800, 205), (993, 487), (96, 96, 96), -1)
        cv2.rectangle(frame, (815, 220), (978, 472), (136, 136, 136), -1)
        cv2.line(frame, (827, 223), (827, 469), (230, 230, 230), 12)
    return frame


def test_weak_cup_rim_and_tray_can_be_localized():
    detector = TabletopDetector()
    for center in [(660, 330), (1070, 710)]:
        detections = {d.label: d for d in detector.detect(tabletop(cup=center))}
        assert set(detections) == {"cup", "tray"}
        np.testing.assert_allclose(detections["cup"].center_px, center, atol=8)
        np.testing.assert_allclose(detections["tray"].center_px, (897, 346), atol=5)


def test_disappearing_cup_and_tray_are_removed_immediately():
    detector = TabletopDetector()
    assert len(detector.detect(tabletop(cup=(660, 330)))) == 2
    assert [d.label for d in detector.detect(tabletop())] == ["tray"]
    assert detector.detect(tabletop(tray=False)) == []


def test_tray_tracking_uses_the_current_image_when_rim_contour_breaks(monkeypatch):
    detector = TabletopDetector()
    frame = tabletop()
    baseline = detector.detect(frame)[0].center_px
    monkeypatch.setattr(detector, "_tray", lambda *_: None)
    moved = cv2.warpAffine(frame, np.float32([[1, 0, 12], [0, 1, -8]]), (1920, 1080))
    detections = detector.detect(moved)
    assert [d.label for d in detections] == ["tray"]
    np.testing.assert_allclose(detections[0].center_px, np.array(baseline) + [12, -8], atol=2)
    assert detector.detect(tabletop(tray=False)) == []


def test_calibrated_rim_diameter_rejects_a_smaller_round_distractor():
    matrix = np.array([[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]])
    intrinsics = CameraIntrinsics((1920, 1080), matrix, np.zeros(5))
    calibration = TabletopCalibration(intrinsics, [np.pi, 0, 0], [0, 0, 0.604], 0.0)
    detector = TabletopDetector(calibration=calibration)
    for cup in ((660, 330), None):
        frame = tabletop(cup=cup, tray=False)
        cv2.circle(frame, (1070, 710), 48, (157, 157, 157), 4, cv2.LINE_AA)
        detections = detector.detect(frame)
        if cup is None:
            assert detections == []
        else:
            assert [d.label for d in detections] == ["cup"]
            np.testing.assert_allclose(detections[0].center_px, cup, atol=8)


def test_orange_cup_markers_do_not_capture_flat_tape_or_cup_side():
    orange = (30, 133, 220)
    detector = TabletopDetector(use_orange_cup_marker=True)
    frame = tabletop(tray=False)
    cv2.rectangle(frame, (502, 237), (532, 267), orange, -1)
    cv2.rectangle(frame, (1050, 580), (1084, 611), orange, -1)
    for center in ((670, 320), (950, 654)):
        marked_cup = frame.copy()
        cv2.ellipse(marked_cup, center, (76, 70), 12, 0, 360, orange, -1, cv2.LINE_AA)
        side_center = (center[0] + 18, center[1] + 98)
        cv2.ellipse(marked_cup, side_center, (49, 22), 10, 0, 360, orange, -1, cv2.LINE_AA)
        detections = detector.detect(marked_cup)
        assert [d.label for d in detections] == ["cup"]
        np.testing.assert_allclose(detections[0].center_px, center, atol=3)
    assert detector.detect(frame) == []
    assert [d.label for d in detector.detect(tabletop(cup=(660, 330), tray=False))] == ["cup"]


def test_calibrated_orange_fit_uses_lip_instead_of_offset_body():
    matrix = np.array([[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]])
    intrinsics = CameraIntrinsics((1920, 1080), matrix, np.zeros(5))
    calibration = TabletopCalibration(intrinsics, [np.pi, 0, 0], [0, 0, 0.604], 0.0)
    detector = TabletopDetector(calibration=calibration, use_orange_cup_marker=True)
    orange = (30, 133, 220)
    for x, y in ((660, 330), (1070, 710)):
        frame = tabletop(tray=False)
        cv2.ellipse(frame, (x + 26, y - 10), (102, 82), 0, 0, 360, orange, -1)
        cv2.circle(frame, (x, y), 75, (205, 219, 227), 5, cv2.LINE_AA)
        detections = detector.detect(frame)
        assert [d.label for d in detections] == ["cup"]
        np.testing.assert_allclose(detections[0].center_px, (x, y), atol=4)


def test_tray_near_top_table_edge_is_detected_and_cable_arc_is_rejected():
    detector = TabletopDetector()
    # Tray placed very close to the top edge (y=24..184 in 1920x1080, inside top 2..17%)
    frame = tabletop(tray=False)
    cv2.rectangle(frame, (710, 24), (960, 184), (96, 96, 96), -1)
    cv2.rectangle(frame, (728, 40), (942, 168), (136, 136, 136), -1)
    cv2.rectangle(frame, (740, 48), (930, 86), (232, 232, 232), -1)
    detections = {d.label: d for d in detector.detect(frame)}
    assert "tray" in detections
    np.testing.assert_allclose(detections["tray"].center_px, (835, 104), atol=6)

    # Open black cable arc OR closed black wire loop on empty white tabletop should NOT be detected as a tray
    cable_frame = tabletop(tray=False)
    pts = np.array([[1060, 220], [1080, 390], [1240, 380], [1340, 340]], dtype=np.int32)
    cv2.polylines(cable_frame, [pts], False, (25, 25, 25), 16, cv2.LINE_AA)
    cv2.circle(cable_frame, (1180, 330), 26, (25, 25, 25), 12, cv2.LINE_AA)
    assert [d.label for d in detector.detect(cable_frame) if d.label == "tray"] == []

    closed_loop_frame = tabletop(tray=False)
    cv2.rectangle(closed_loop_frame, (1040, 180), (1340, 380), (20, 20, 20), 14)
    assert [d.label for d in detector.detect(closed_loop_frame) if d.label == "tray"] == []
