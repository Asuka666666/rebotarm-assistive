import json

import cv2
import numpy as np
import pytest

from rebotarm_vision.tabletop_calibration import CameraIntrinsics, TabletopCalibration, fit_table_pose, validate_table_pose


def test_recovers_distorted_pixels_on_table_and_cup_rim_plane(tmp_path):
    intrinsics = CameraIntrinsics(
        (1920, 1080),
        np.array([[1300.0, 0, 960], [0, 1295, 540], [0, 0, 1]]),
        np.array([-0.15, 0.03, 0.0002, -0.0005, 0.0]),
    )
    rvec = np.array([np.pi - 0.08, 0.03, -0.04])
    tvec = -cv2.Rodrigues(rvec)[0] @ np.array([0.21, 0.0, 0.85])

    def project(world):
        return cv2.projectPoints(np.asarray(world), rvec, tvec, intrinsics.matrix,
                                 intrinsics.distortion)[0].reshape(-1, 2)

    fit = np.array([[-0.04, -0.25], [0.46, -0.25], [0.46, 0.25], [-0.04, 0.25]])
    estimate = fit_table_pose(intrinsics, fit, project(np.column_stack((fit, [0.0] * len(fit)))), 0.0)
    path = tmp_path / "overhead.json"
    path.write_text(json.dumps(estimate.as_dict()), encoding="utf-8")
    calibration = TabletopCalibration.load(path)
    verification = [[0.21, 0.0], [0.40, -0.11]]
    errors = validate_table_pose(calibration, verification, project([[*point, 0.0] for point in verification]))
    assert np.max(errors) < 0.01

    for expected in [(0.29, -0.14, 0.104), (0.41, 0.12, 0.104), (0.33, 0.17, 0.028)]:
        pixel = project([expected])[0]
        np.testing.assert_allclose(calibration.base_point(pixel, expected[2]), expected, atol=1e-5)
    with pytest.raises(ValueError, match="outside"):
        calibration.base_point((1920, 500), 0.10)
