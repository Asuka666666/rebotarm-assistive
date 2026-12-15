"""Online tabletop camera pose estimation from fixed ArUco reference markers."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from .tabletop_calibration import CameraIntrinsics, TabletopCalibration

ARUCO_DICTIONARIES = {
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
    "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
    "DICT_6X6_50": cv2.aruco.DICT_6X6_50,
    "DICT_APRILTAG_36h11": cv2.aruco.DICT_APRILTAG_36h11,
}

# Default 4-corner layout matching build/overhead-table-reference.json
DEFAULT_MARKER_COORDS = (
    (0, (-0.04, -0.25)),
    (1, (0.46, -0.25)),
    (2, (0.46, 0.25)),
    (3, (-0.04, 0.25)),
)


@dataclass(frozen=True)
class ArucoMarkerSpec:
    marker_id: int
    center_xy_m: tuple[float, float]
    size_m: float
    yaw_deg: float = 0.0

    def world_corners(self, table_z_m: float) -> np.ndarray:
        """Return the 4 marker corners in base_link matching OpenCV clockwise order.

        With yaw_deg=0, the printed TOP edge (+X arrow) faces base_link +X (away from
        the robot base) and the LEFT edge faces base_link +Y (robot's left).
        OpenCV corner order (viewed from +Z looking down):
          0: top-left (+h, +h)
          1: top-right (+h, -h)
          2: bottom-right (-h, -h)
          3: bottom-left (-h, +h)
        """
        half = self.size_m / 2.0
        local = np.array(
            [
                [half, half],
                [half, -half],
                [-half, -half],
                [-half, half],
            ],
            dtype=np.float64,
        )
        rad = math.radians(self.yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        rotated = local @ rot.T + np.asarray(self.center_xy_m, dtype=np.float64)
        return np.column_stack((rotated, np.full(4, float(table_z_m), dtype=np.float64)))

    @classmethod
    def from_dict(cls, data: dict) -> "ArucoMarkerSpec":
        marker_id = int(data["id"])
        xy = tuple(float(v) for v in data["center_xy_m"])
        size_m = float(data["size_m"])
        yaw_deg = float(data.get("yaw_deg", 0.0))
        if len(xy) != 2 or not all(math.isfinite(v) for v in xy):
            raise ValueError(f"ArUco marker {marker_id} center_xy_m must have 2 finite numbers")
        if not math.isfinite(size_m) or size_m <= 0.0:
            raise ValueError(f"ArUco marker {marker_id} size_m must be positive")
        return cls(marker_id=marker_id, center_xy_m=xy, size_m=size_m, yaw_deg=yaw_deg)

    def as_dict(self) -> dict:
        return {
            "id": self.marker_id,
            "center_xy_m": list(self.center_xy_m),
            "size_m": self.size_m,
            "yaw_deg": self.yaw_deg,
        }


@dataclass(frozen=True)
class ArucoTableLayout:
    dictionary: str
    table_z_m: float
    markers: tuple[ArucoMarkerSpec, ...]
    min_markers: int = 2
    max_reprojection_error_px: float = 3.5
    xy_bias_m: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self):
        if self.dictionary not in ARUCO_DICTIONARIES:
            raise ValueError(f"Unsupported ArUco dictionary: {self.dictionary}")
        if len(self.markers) < 1:
            raise ValueError("ArucoTableLayout requires at least one marker")
        if len({m.marker_id for m in self.markers}) != len(self.markers):
            raise ValueError("Duplicate marker IDs in ArucoTableLayout")
        if not 1 <= self.min_markers <= len(self.markers):
            raise ValueError("min_markers must be between 1 and len(markers)")

    @classmethod
    def default(cls, size_m: float = 0.04, table_z_m: float = 0.0) -> "ArucoTableLayout":
        return cls(
            dictionary="DICT_4X4_50",
            table_z_m=table_z_m,
            markers=tuple(
                ArucoMarkerSpec(marker_id=mid, center_xy_m=xy, size_m=size_m)
                for mid, xy in DEFAULT_MARKER_COORDS
            ),
            min_markers=2,
            max_reprojection_error_px=3.5,
            xy_bias_m=(0.0, 0.0),
        )

    @classmethod
    def load(cls, path: str | Path) -> "ArucoTableLayout":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        markers = tuple(ArucoMarkerSpec.from_dict(item) for item in data["markers"])
        bias = tuple(float(v) for v in data.get("xy_bias_m", (0.0, 0.0)))
        if len(bias) != 2 or not all(math.isfinite(v) for v in bias):
            raise ValueError("xy_bias_m must contain 2 finite numbers")
        return cls(
            dictionary=str(data.get("dictionary", "DICT_4X4_50")),
            table_z_m=float(data.get("table_z_m", 0.0)),
            markers=markers,
            min_markers=int(data.get("min_markers", min(2, len(markers)))),
            max_reprojection_error_px=float(data.get("max_reprojection_error_px", 3.5)),
            xy_bias_m=bias,
        )

    def as_dict(self) -> dict:
        return {
            "dictionary": self.dictionary,
            "table_z_m": self.table_z_m,
            "min_markers": self.min_markers,
            "max_reprojection_error_px": self.max_reprojection_error_px,
            "xy_bias_m": list(self.xy_bias_m),
            "markers": [m.as_dict() for m in self.markers],
        }


@dataclass(frozen=True)
class ArucoPoseEstimate:
    calibration: TabletopCalibration
    marker_ids: tuple[int, ...]
    reprojection_rms_px: float
    corners_px: tuple[np.ndarray, ...]


class ArucoTableTracker:
    """Continuously refines TabletopCalibration from visible tabletop ArUco markers."""

    def __init__(self, layout: ArucoTableLayout, *, ema_alpha: float = 0.15):
        self.layout = layout
        self.ema_alpha = float(ema_alpha)
        self._spec_by_id = {m.marker_id: m for m in layout.markers}
        self._world_by_id = {m.marker_id: m.world_corners(layout.table_z_m) for m in layout.markers}
        dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICTIONARIES[layout.dictionary])
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._detector = cv2.aruco.ArucoDetector(dictionary, params)
        self._rvec: np.ndarray | None = None
        self._tvec: np.ndarray | None = None
        self._best_count: int = 0
        self._best_count_time: float = 0.0
        self.last_estimate: ArucoPoseEstimate | None = None

    def update(self, frame: np.ndarray, intrinsics: CameraIntrinsics) -> ArucoPoseEstimate | None:
        h, w = frame.shape[:2]
        if (w, h) != intrinsics.image_size_px:
            return None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        corners, ids, _ = self._detector.detectMarkers(gray)
        if ids is None or len(ids) == 0:
            return None

        world_pts = []
        image_pts = []
        matched_ids = []
        matched_corners = []
        seen = set()
        for corner, raw_id in zip(corners, ids.ravel()):
            mid = int(raw_id)
            if mid not in self._world_by_id or mid in seen:
                continue
            seen.add(mid)
            matched_ids.append(mid)
            pts = corner.reshape(4, 2).astype(np.float64)
            matched_corners.append(pts)
            world_pts.append(self._world_by_id[mid])
            image_pts.append(pts)

        if len(matched_ids) < self.layout.min_markers:
            return None

        now = time.monotonic()
        if len(matched_ids) >= self._best_count:
            self._best_count = len(matched_ids)
            self._best_count_time = now
        elif now - self._best_count_time < 1.5 and self.last_estimate is not None:
            # Avoid jumping between 4-tag and 3-tag solutions during brief 1-frame flicker.
            return self.last_estimate
        else:
            self._best_count = len(matched_ids)
            self._best_count_time = now

        obj = np.vstack(world_pts)
        img = np.vstack(image_pts)
        use_guess = self._rvec is not None and self._tvec is not None
        rvec_init = self._rvec.reshape(3, 1).copy() if use_guess else None
        tvec_init = self._tvec.reshape(3, 1).copy() if use_guess else None

        ok, rvec, tvec = cv2.solvePnP(
            obj,
            img,
            intrinsics.matrix,
            intrinsics.distortion,
            rvec=rvec_init,
            tvec=tvec_init,
            useExtrinsicGuess=use_guess,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return None

        rvec = rvec.ravel()
        tvec = tvec.ravel()
        projected = cv2.projectPoints(
            obj, rvec, tvec, intrinsics.matrix, intrinsics.distortion
        )[0].reshape(-1, 2)
        rms_px = float(np.sqrt(np.mean(np.sum((projected - img) ** 2, axis=1))))

        # If seeded guess got stuck in a local minimum after a big camera bump, retry fresh.
        if rms_px > self.layout.max_reprojection_error_px and use_guess:
            ok, rvec_fresh, tvec_fresh = cv2.solvePnP(
                obj, img, intrinsics.matrix, intrinsics.distortion, flags=cv2.SOLVEPNP_ITERATIVE
            )
            if ok:
                rvec_f, tvec_f = rvec_fresh.ravel(), tvec_fresh.ravel()
                proj_f = cv2.projectPoints(
                    obj, rvec_f, tvec_f, intrinsics.matrix, intrinsics.distortion
                )[0].reshape(-1, 2)
                rms_f = float(np.sqrt(np.mean(np.sum((proj_f - img) ** 2, axis=1))))
                if rms_f < rms_px:
                    rvec, tvec, rms_px = rvec_f, tvec_f, rms_f

        if rms_px > self.layout.max_reprojection_error_px:
            return None

        # Validate physical geometry before smoothing.
        try:
            TabletopCalibration(intrinsics, rvec, tvec, self.layout.table_z_m)
        except ValueError:
            return None

        if self._rvec is not None and self._tvec is not None:
            t_jump = float(np.linalg.norm(tvec - self._tvec))
            r_jump = float(np.linalg.norm(rvec - self._rvec))
            if t_jump < 0.03 and r_jump < 0.08:
                alpha = self.ema_alpha
                rvec = (1.0 - alpha) * self._rvec + alpha * rvec
                tvec = (1.0 - alpha) * self._tvec + alpha * tvec

        try:
            calibration = TabletopCalibration(intrinsics, rvec, tvec, self.layout.table_z_m)
        except ValueError:
            return None

        self._rvec = rvec
        self._tvec = tvec
        estimate = ArucoPoseEstimate(
            calibration=calibration,
            marker_ids=tuple(matched_ids),
            reprojection_rms_px=rms_px,
            corners_px=tuple(matched_corners),
        )
        self.last_estimate = estimate
        return estimate


def draw_aruco_overlay(image: np.ndarray, estimate: ArucoPoseEstimate | None, *, locked: bool = False) -> np.ndarray:
    """Draw detected ArUco markers and live calibration quality onto an overhead preview."""
    if estimate is None:
        return image
    color = (0, 220, 255) if locked else (180, 180, 180)
    for mid, pts in zip(estimate.marker_ids, estimate.corners_px):
        poly = np.rint(pts).astype(np.int32)
        cv2.polylines(image, [poly], True, color, 2, cv2.LINE_AA)
        center = tuple(np.rint(pts.mean(axis=0)).astype(int).tolist())
        cv2.putText(image, f"ID {mid}", (center[0] - 24, center[1] + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    text = (
        f"ARUCO LIVE ({len(estimate.marker_ids)} tags, RMS {estimate.reprojection_rms_px:.2f} px)"
        if locked
        else f"ARUCO HOLD (last RMS {estimate.reprojection_rms_px:.2f} px)"
    )
    cv2.putText(image, text, (14, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    return image
