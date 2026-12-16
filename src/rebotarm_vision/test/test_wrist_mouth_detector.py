"""Unit tests for wrist RGB-D mouth detection and hand-eye extrinsics."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rebotarm_vision.wrist_mouth_detector import (
    CameraIntrinsics,
    LEFT_EYE_OUTER,
    LOWER_LIP_INNER,
    LOWER_LIP_OUTER,
    MOUTH_LEFT,
    MOUTH_RIGHT,
    RIGHT_EYE_OUTER,
    UPPER_LIP_INNER,
    UPPER_LIP_OUTER,
    WristCameraExtrinsics,
    WristMouthDetector,
    aggregate_base_mouth_samples,
    annotate_wrist_mouth,
    sample_mouth_depth_m,
)


def _fake_face_mesh(width: int, height: int, *, center_u: float = 320.0, center_v: float = 240.0):
    lms = [SimpleNamespace(x=center_u / width, y=center_v / height, z=0.0) for _ in range(478)]
    def set_px(idx, u, v):
        lms[idx] = SimpleNamespace(x=u / width, y=v / height, z=0.0)

    set_px(LEFT_EYE_OUTER, center_u - 45, center_v - 45)
    set_px(RIGHT_EYE_OUTER, center_u + 45, center_v - 45)
    set_px(UPPER_LIP_OUTER, center_u, center_v - 8)
    set_px(UPPER_LIP_INNER, center_u, center_v - 3)
    set_px(LOWER_LIP_INNER, center_u, center_v + 5)
    set_px(LOWER_LIP_OUTER, center_u, center_v + 10)
    set_px(MOUTH_LEFT, center_u - 20, center_v + 1)
    set_px(MOUTH_RIGHT, center_u + 20, center_v + 1)

    class _FakeMesh:
        def process(self, _rgb):
            return SimpleNamespace(multi_face_landmarks=[SimpleNamespace(landmark=lms)])

        def close(self):
            pass

    return _FakeMesh()


def test_camera_intrinsics_deproject():
    intr = CameraIntrinsics(width=640, height=480, fx=600.0, fy=600.0, cx=320.0, cy=240.0)
    x, y, z = intr.deproject(380.0, 210.0, 0.50)
    assert z == pytest.approx(0.50)
    assert x == pytest.approx(0.05)   # +60px right at 0.5m / 600 = +0.05m
    assert y == pytest.approx(-0.025)  # -30px up at 0.5m / 600 = -0.025m


def test_extrinsics_optical_to_end_link_and_base(tmp_path: Path):
    ext = WristCameraExtrinsics(
        translation_m=(-0.075, 0.0, 0.055),
        rpy_deg=(0.0, 0.0, 0.0),
    )
    # Camera optical point: 0.40m straight forward, 0.05m right, 0.02m up (y_opt=-0.02)
    p_ee = ext.optical_to_end_link((0.05, -0.02, 0.40))
    # In end_link: X = +z_opt + tx, Y = -x_opt + ty, Z = -y_opt + tz
    assert p_ee == pytest.approx(np.array([0.325, -0.05, 0.075]))

    # With end_link at (0.20, 0.0, 0.30) rotated by yaw=0, pitch=0
    p_base = ext.optical_to_base((0.05, -0.02, 0.40), (0.20, 0.0, 0.30), np.eye(3))
    assert p_base == pytest.approx(np.array([0.525, -0.05, 0.375]))

    # Roundtrip save/load
    out = ext.save(tmp_path / "extrinsics.json")
    loaded = WristCameraExtrinsics.load(out)
    assert loaded == ext


def test_extrinsics_pitch_convention():
    # Positive pitch tilts camera downward (matching _radial_orientation):
    # A point straight along optical Z (0, 0, 1) moves to +X and -Z in end_link.
    ext = WristCameraExtrinsics(translation_m=(0.0, 0.0, 0.0), rpy_deg=(0.0, 30.0, 0.0))
    p_ee = ext.optical_to_end_link((0.0, 0.0, 1.0))
    assert p_ee[0] == pytest.approx(np.cos(np.radians(30.0)), abs=1e-6)
    assert p_ee[1] == pytest.approx(0.0, abs=1e-6)
    assert p_ee[2] == pytest.approx(-np.sin(np.radians(30.0)), abs=1e-6)


def test_sample_mouth_depth_rejects_open_mouth_holes_and_background():
    depth = np.full((480, 640), 0.46, dtype=np.float32)
    # Put a zero-depth hole right at mouth center and background spikes
    depth[238:243, 318:323] = 0.0
    depth[230:234, 318:322] = 1.40  # far background outlier
    anchors = [(320, 232), (320, 250), (300, 241), (340, 241)]
    d, ratio = sample_mouth_depth_m(depth, anchors, patch_radius=3)
    assert d == pytest.approx(0.46, abs=0.005)
    assert ratio > 0.7


def test_wrist_mouth_detector_returns_3d_detection():
    intr = CameraIntrinsics(width=640, height=480, fx=600.0, fy=600.0, cx=320.0, cy=240.0)
    bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    depth = np.full((480, 640), 0.45, dtype=np.float32)
    detector = WristMouthDetector(face_mesh=_fake_face_mesh(640, 480, center_u=350.0, center_v=220.0))

    det = detector.detect(bgr, depth, intr)
    assert det is not None
    assert det.depth_m == pytest.approx(0.45, abs=1e-3)
    assert det.cam_xyz_m[0] == pytest.approx((350.0 - 320.0) * 0.45 / 600.0, abs=1e-3)
    assert det.cam_xyz_m[1] == pytest.approx((220.0 - 240.0) * 0.45 / 600.0, abs=1e-3)
    assert det.cam_xyz_m[2] == pytest.approx(0.45, abs=1e-3)
    assert det.confidence > 0.8

    vis = annotate_wrist_mouth(bgr.copy(), det, has_depth=True, mouth_enabled=True)
    assert vis.shape == bgr.shape


def test_aggregate_base_mouth_samples_filters_outliers():
    samples = [
        (0.510, 0.010, 0.310),
        (0.514, 0.008, 0.312),
        (0.512, 0.012, 0.308),
        (0.513, 0.009, 0.311),
        (0.511, 0.011, 0.309),
        (0.850, -0.200, 0.500),  # single wild outlier
    ]
    locked, stats = aggregate_base_mouth_samples(samples, min_samples=4)
    assert locked is not None
    assert locked[0] == pytest.approx(0.512, abs=0.003)
    assert locked[1] == pytest.approx(0.010, abs=0.003)
    assert locked[2] == pytest.approx(0.310, abs=0.003)
    assert stats["inliers"] == 5
    assert stats["spread_m"] < 0.01


def test_wrist_observation_with_fitted_mount_keeps_lateral_motion():
    ext = WristCameraExtrinsics(translation_m=(-0.095, 0.006, 0.068), rpy_deg=(0.0, 22.5, 4.0))
    rot = Rotation.from_euler("y", -12, degrees=True).as_matrix()
    pos = np.asarray(ext.head_observe_xyz_m) + 0.016 * rot[:, 0]
    center = ext.optical_to_base((0.037, -0.027, 0.44), pos, rot)
    right = ext.optical_to_base((0.087, -0.027, 0.44), pos, rot)
    assert abs(center[1]) < 0.003
    assert center[2] == pytest.approx(0.377, abs=0.005)
    assert right[1] - center[1] == pytest.approx(-0.05, abs=0.001)


@pytest.mark.parametrize("bad_field", [
    {"translation_m": None}, {"rpy_deg": [0, float("nan"), 0]}, {"frame_parent": "base_link"},
    {"frame_child": "unrelated"}, {"head_observe_xyz_m": [0, 1]}, {"head_observe_pitch_deg": float("inf")},
])
def test_wrist_invalid_calibration_fails_closed(tmp_path, bad_field):
    import json

    path = tmp_path / "wrist.json"
    path.write_text(json.dumps({**WristCameraExtrinsics().as_dict(), **bad_field}))
    with pytest.raises(ValueError):
        WristCameraExtrinsics.load(path)
