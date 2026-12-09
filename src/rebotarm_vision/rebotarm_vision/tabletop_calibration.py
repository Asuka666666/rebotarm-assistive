"""Calibrated image rays and pose fitting for the fixed tabletop camera."""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


def _array(values, shape, label):
    array = np.asarray(values, dtype=np.float64)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must have shape {shape} and contain finite values")
    return array


@dataclass
class CameraIntrinsics:
    image_size_px: tuple[int, int]
    matrix: np.ndarray
    distortion: np.ndarray

    @classmethod
    def from_dict(cls, data):
        size = _array(data["image_size_px"], (2,), "image_size_px")
        if np.any(size < 1) or np.any(size != size.astype(int)):
            raise ValueError("image_size_px must contain two positive integers")
        matrix = _array(data["camera_matrix"], (3, 3), "camera_matrix")
        if np.any(matrix.diagonal()[:2] <= 0) or not np.allclose(matrix[2], [0, 0, 1]):
            raise ValueError("camera_matrix must have positive focal lengths and last row [0, 0, 1]")
        distortion = np.asarray(data["distortion_coefficients"], dtype=np.float64).reshape(-1)
        if len(distortion) not in (4, 5, 8, 12, 14) or not np.all(np.isfinite(distortion)):
            raise ValueError("distortion_coefficients must contain 4, 5, 8, 12 or 14 finite values")
        return cls(tuple(size.astype(int).tolist()), matrix, distortion)

    def as_dict(self):
        return {
            "image_size_px": self.image_size_px,
            "camera_matrix": self.matrix.tolist(),
            "distortion_coefficients": self.distortion.tolist(),
        }


class TabletopCalibration:
    def __init__(self, intrinsics, rvec, tvec, table_z_m):
        self.intrinsics = intrinsics
        self.rvec = _array(rvec, (3,), "base_to_camera_rvec")
        self.tvec = _array(tvec, (3,), "base_to_camera_tvec_m")
        self.table_z_m = float(table_z_m)
        camera_to_base = cv2.Rodrigues(self.rvec)[0].T
        self.camera_to_base = camera_to_base
        self.camera_origin = -camera_to_base @ self.tvec
        if (not np.isfinite(self.table_z_m) or self.camera_origin[2] <= self.table_z_m
                or camera_to_base[2, 2] >= 0):
            raise ValueError("calibrated camera must be above the table and point down")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(CameraIntrinsics.from_dict(data), data["base_to_camera_rvec"],
                   data["base_to_camera_tvec_m"], data["table_z_m"])

    def as_dict(self):
        return {
            **self.intrinsics.as_dict(),
            "base_to_camera_rvec": self.rvec.tolist(),
            "base_to_camera_tvec_m": self.tvec.tolist(),
            "table_z_m": self.table_z_m,
        }

    def base_point(self, pixel, height_above_table_m):
        """Intersect a distorted image pixel with a horizontal feature plane."""
        x, y = _array(pixel, (2,), "pixel")
        width, height = self.intrinsics.image_size_px
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("pixel outside the calibrated image")
        uv = np.array([[[x, y]]], dtype=np.float64)
        px, py = cv2.undistortPoints(uv, self.intrinsics.matrix, self.intrinsics.distortion)[0, 0]
        ray = self.camera_to_base @ np.array([px, py, 1.0])
        plane = self.table_z_m + float(height_above_table_m)
        if ray[2] >= -1e-6 or not np.isfinite(plane) or plane >= self.camera_origin[2]:
            raise ValueError("pixel ray does not reach the target plane in front of the camera")
        return self.camera_origin + ray * ((plane - self.camera_origin[2]) / ray[2])


def fit_table_pose(intrinsics, fit_xy, pixels, table_z_m):
    fit_xy = np.asarray(fit_xy, dtype=np.float64)
    if (fit_xy.ndim != 2 or fit_xy.shape[1] != 2 or len(fit_xy) < 4
            or not np.all(np.isfinite(fit_xy)) or np.linalg.matrix_rank(fit_xy - fit_xy.mean(axis=0)) < 2):
        raise ValueError("use at least four finite, non-collinear tabletop XY positions")
    pixels = _array(pixels, fit_xy.shape, "fit pixels")
    world = np.column_stack((fit_xy, np.full(len(fit_xy), table_z_m)))
    ok, rvec, tvec = cv2.solvePnP(world, pixels, intrinsics.matrix, intrinsics.distortion)
    if not ok:
        raise ValueError("could not fit the tabletop pose")
    return TabletopCalibration(intrinsics, rvec.ravel(), tvec.ravel(), table_z_m)


def validate_table_pose(calibration, check_xy, pixels):
    """Return millimetre errors on points that were excluded from the pose fit."""
    check_xy = np.asarray(check_xy, dtype=np.float64)
    if check_xy.ndim != 2 or check_xy.shape[1] != 2 or len(check_xy) < 1:
        raise ValueError("provide at least one independent verification point")
    check_xy = _array(check_xy, check_xy.shape, "verification points")
    pixels = _array(pixels, check_xy.shape, "verification pixels")
    actual_xy = np.array([calibration.base_point(pixel, 0.0)[:2] for pixel in pixels])
    return np.linalg.norm(actual_xy - check_xy, axis=1) * 1000
