"""Wrist-camera cup detection and local Jacobian IBVS calibration."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class WristCupDetection:
    center_px: tuple[float, float]
    bbox_px: tuple[int, int, int, int]
    area_px: float
    contour_px: np.ndarray

    def as_dict(self) -> dict:
        return {
            "center_px": [round(float(self.center_px[0]), 2), round(float(self.center_px[1]), 2)],
            "bbox_px": [int(v) for v in self.bbox_px],
            "area_px": round(float(self.area_px), 1),
        }


class WristCupDetector:
    """Detect the cup in the close-range wrist camera view."""

    def __init__(
        self,
        *,
        hsv_lower: tuple[int, int, int] = (4, 95, 80),
        hsv_upper: tuple[int, int, int] = (26, 255, 255),
        min_area_px: float = 900.0,
        roi: tuple[float, float, float, float] = (0.05, 0.05, 0.95, 0.95),
        target_px: tuple[float, float] | None = None,
        extra_targets_px: tuple[tuple[float, float], ...] = (),
        max_target_dist_px: float = 200.0,
    ):
        self.hsv_lower = np.asarray(hsv_lower, dtype=np.uint8)
        self.hsv_upper = np.asarray(hsv_upper, dtype=np.uint8)
        self.min_area_px = float(min_area_px)
        self.roi = roi
        self.target_px = (float(target_px[0]), float(target_px[1])) if target_px is not None else None
        targets = []
        if self.target_px is not None:
            targets.append(self.target_px)
        for pt in extra_targets_px:
            if pt is not None:
                targets.append((float(pt[0]), float(pt[1])))
        self.targets_px = tuple(targets)
        self.max_target_dist_px = float(max_target_dist_px)

    def detect(self, frame: np.ndarray) -> WristCupDetection | None:
        if frame is None or frame.size == 0:
            return None
        h, w = frame.shape[:2]
        x1 = max(0, int(round(self.roi[0] * w)))
        y1 = max(0, int(round(self.roi[1] * h)))
        x2 = min(w, int(round(self.roi[2] * w)))
        y2 = min(h, int(round(self.roi[3] * h)))
        crop = frame[y1:y2, x1:x2]
        if min(crop.shape[:2]) < 32:
            return None

        blurred = cv2.GaussianBlur(crop, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
        open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None

        best = None
        best_area = 0.0
        best_score = -1.0
        best_center = (0.0, 0.0)
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < self.min_area_px:
                continue
            bx, by, bw, bh = cv2.boundingRect(contour)
            aspect = max(bw, bh) / max(1, min(bw, bh))
            if aspect > 2.6:
                continue
            moments = cv2.moments(contour)
            if moments["m00"] <= 1e-6:
                continue
            cx = moments["m10"] / moments["m00"] + x1
            cy = moments["m01"] / moments["m00"] + y1
            if self.targets_px:
                dist = min(math.hypot(cx - tx, cy - ty) for tx, ty in self.targets_px)
                if self.max_target_dist_px > 0.0 and dist > self.max_target_dist_px:
                    continue
                score = area / (1.0 + (dist / 45.0) ** 2)
            else:
                score = area
            if score <= best_score:
                continue
            best_score = score
            best_area = area
            best_center = (float(cx), float(cy))
            best = contour

        if best is None:
            return None

        cx, cy = best_center
        shifted = best + np.array([[[x1, y1]]], dtype=np.int32)
        bx, by, bw, bh = cv2.boundingRect(shifted)
        return WristCupDetection(
            center_px=(cx, cy),
            bbox_px=(int(bx), int(by), int(bw), int(bh)),
            area_px=best_area,
            contour_px=shifted[:, 0, :],
        )


@dataclass(frozen=True)
class WristIBVSCalibration:
    """Local linear mapping from wrist pixel error (du, dv) to base_link XY correction (m)."""

    image_size_px: tuple[int, int]
    target_px: tuple[float, float]
    pixel_to_base_xy: np.ndarray  # shape (2, 2), metres per pixel
    stop_tolerance_px: float = 8.0
    gain: float = 0.70
    max_step_m: float = 0.030
    max_total_correction_m: float = 0.065
    max_iterations: int = 4
    fit_rms_mm: float = 0.0
    view_offset_xy_m: tuple[float, float] = (0.0, 0.0)
    obs_pitch_deg: float = 25.0
    obs_height_m: float = 0.175

    def __post_init__(self):
        matrix = np.asarray(self.pixel_to_base_xy, dtype=np.float64)
        if matrix.shape != (2, 2) or not np.all(np.isfinite(matrix)):
            raise ValueError("pixel_to_base_xy must be a finite 2x2 matrix")
        if abs(float(np.linalg.det(matrix))) < 1e-12:
            raise ValueError("pixel_to_base_xy must be non-singular")
        object.__setattr__(self, "pixel_to_base_xy", matrix)

    @classmethod
    def fit(
        cls,
        image_size_px: tuple[int, int],
        target_px: tuple[float, float],
        pixel_observations: list[tuple[float, float]] | np.ndarray,
        cup_offsets_xy_m: list[tuple[float, float]] | np.ndarray,
        **kwargs,
    ) -> "WristIBVSCalibration":
        """Fit J such that delta_xy_m ≈ J @ (obs_px - target_px).

        Collect samples by holding the arm at pick_high and sliding the cup on the
        table by known base_link XY offsets relative to the centered reference pose.
        """
        obs = np.asarray(pixel_observations, dtype=np.float64)
        offsets = np.asarray(cup_offsets_xy_m, dtype=np.float64)
        if obs.ndim != 2 or obs.shape[1] != 2 or offsets.shape != obs.shape or len(obs) < 2:
            raise ValueError("Need at least 2 matching (pixel, offset_xy_m) pairs")
        dp = obs - np.asarray(target_px, dtype=np.float64)
        if np.linalg.matrix_rank(dp) < 2:
            raise ValueError("Pixel offsets must span both image axes (non-collinear)")
        # Solve dp @ J.T ≈ offsets -> J = (lstsq(dp, offsets)).T
        jt, _, _, _ = np.linalg.lstsq(dp, offsets, rcond=None)
        matrix = jt.T
        residuals = offsets - (dp @ matrix.T)
        rms_mm = float(np.sqrt(np.mean(np.sum(residuals**2, axis=1))) * 1000.0)
        return cls(
            image_size_px=(int(image_size_px[0]), int(image_size_px[1])),
            target_px=(float(target_px[0]), float(target_px[1])),
            pixel_to_base_xy=matrix,
            fit_rms_mm=rms_mm,
            **kwargs,
        )

    def compute_correction(
        self,
        observed_px: tuple[float, float],
        *,
        gain: float | None = None,
        max_step_m: float | None = None,
    ) -> tuple[np.ndarray, float]:
        """Return (delta_base_xy_m, pixel_error_norm) for one IBVS iteration."""
        obs = np.asarray(observed_px, dtype=np.float64)
        ref = np.asarray(self.target_px, dtype=np.float64)
        err_px = obs - ref
        err_norm = float(np.linalg.norm(err_px))
        g = self.gain if gain is None else float(gain)
        step_limit = self.max_step_m if max_step_m is None else float(max_step_m)
        delta_xy = g * (self.pixel_to_base_xy @ err_px)
        norm = float(np.linalg.norm(delta_xy))
        if norm > step_limit > 0.0:
            delta_xy = delta_xy * (step_limit / norm)
        return delta_xy, err_norm

    @classmethod
    def load(cls, path: str | Path) -> "WristIBVSCalibration":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            image_size_px=tuple(int(v) for v in data["image_size_px"]),
            target_px=(float(data["target_px"][0]), float(data["target_px"][1])),
            pixel_to_base_xy=np.asarray(data["pixel_to_base_xy"], dtype=np.float64),
            stop_tolerance_px=float(data.get("stop_tolerance_px", 8.0)),
            gain=float(data.get("gain", 0.70)),
            max_step_m=float(data.get("max_step_m", 0.030)),
            max_total_correction_m=float(data.get("max_total_correction_m", 0.065)),
            max_iterations=int(data.get("max_iterations", 4)),
            fit_rms_mm=float(data.get("fit_rms_mm", 0.0)),
            view_offset_xy_m=(
                float(data.get("view_offset_xy_m", (0.0, 0.0))[0]),
                float(data.get("view_offset_xy_m", (0.0, 0.0))[1]),
            ),
            obs_pitch_deg=float(data.get("obs_pitch_deg", 25.0)),
            obs_height_m=float(data.get("obs_height_m", 0.175)),
        )

    def as_dict(self) -> dict:
        return {
            "image_size_px": list(self.image_size_px),
            "target_px": [round(self.target_px[0], 3), round(self.target_px[1], 3)],
            "pixel_to_base_xy": self.pixel_to_base_xy.tolist(),
            "stop_tolerance_px": self.stop_tolerance_px,
            "gain": self.gain,
            "max_step_m": self.max_step_m,
            "max_total_correction_m": self.max_total_correction_m,
            "max_iterations": self.max_iterations,
            "fit_rms_mm": round(self.fit_rms_mm, 3),
            "view_offset_xy_m": [round(self.view_offset_xy_m[0], 4), round(self.view_offset_xy_m[1], 4)],
            "obs_pitch_deg": round(float(self.obs_pitch_deg), 1),
            "obs_height_m": round(float(self.obs_height_m), 4),
        }


def annotate_wrist(
    frame: np.ndarray,
    detection: WristCupDetection | None,
    calibration: WristIBVSCalibration | None = None,
    *,
    max_target_dist_px: float | None = None,
    steep_calibration: WristIBVSCalibration | None = None,
) -> np.ndarray:
    """Draw wrist cup detection and IBVS alignment reticle."""
    vis = frame.copy()
    if calibration is not None:
        tx, ty = int(round(calibration.target_px[0])), int(round(calibration.target_px[1]))
        cv2.drawMarker(vis, (tx, ty), (0, 215, 255), cv2.MARKER_CROSS, 26, 2, cv2.LINE_AA)
        cv2.circle(vis, (tx, ty), int(round(calibration.stop_tolerance_px)), (0, 215, 255), 1, cv2.LINE_AA)
        if max_target_dist_px is not None and max_target_dist_px > 0.0:
            cv2.circle(vis, (tx, ty), int(round(max_target_dist_px)), (160, 160, 90), 1, cv2.LINE_AA)
    if steep_calibration is not None:
        sx, sy = int(round(steep_calibration.target_px[0])), int(round(steep_calibration.target_px[1]))
        cv2.drawMarker(vis, (sx, sy), (255, 200, 60), cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
        cv2.circle(vis, (sx, sy), int(round(steep_calibration.stop_tolerance_px)), (255, 200, 60), 1, cv2.LINE_AA)
        cv2.putText(vis, f"{steep_calibration.obs_pitch_deg:.0f}d", (sx + 10, sy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 60), 1, cv2.LINE_AA)

    status = "WRIST CUP: NOT FOUND"
    color = (60, 80, 255)
    if detection is not None:
        cx, cy = int(round(detection.center_px[0])), int(round(detection.center_px[1]))
        x, y, bw, bh = detection.bbox_px
        cv2.polylines(vis, [detection.contour_px], True, (60, 235, 95), 2, cv2.LINE_AA)
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), (60, 235, 95), 1)
        cv2.drawMarker(vis, (cx, cy), (60, 235, 95), cv2.MARKER_TILTED_CROSS, 20, 2, cv2.LINE_AA)
        color = (60, 235, 95)
        active_cal = calibration
        if steep_calibration is not None and (
            active_cal is None
            or math.hypot(detection.center_px[0] - steep_calibration.target_px[0],
                          detection.center_px[1] - steep_calibration.target_px[1])
            < math.hypot(detection.center_px[0] - active_cal.target_px[0],
                         detection.center_px[1] - active_cal.target_px[1])
        ):
            active_cal = steep_calibration
        if active_cal is not None:
            delta_xy, err_px = active_cal.compute_correction(detection.center_px, gain=1.0, max_step_m=1.0)
            tx, ty = int(round(active_cal.target_px[0])), int(round(active_cal.target_px[1]))
            arrow_color = (255, 200, 60) if active_cal is steep_calibration else (0, 215, 255)
            cv2.arrowedLine(vis, (cx, cy), (tx, ty), arrow_color, 2, tipLength=0.25)
            aligned = err_px <= active_cal.stop_tolerance_px
            tag = f"{active_cal.obs_pitch_deg:.0f}d" if steep_calibration is not None else "WRIST"
            status = (
                f"{tag} {'ALIGNED' if aligned else 'OFFSET'}: err={err_px:.1f}px  "
                f"dXY=({delta_xy[0]*1000:+.1f}, {delta_xy[1]*1000:+.1f})mm"
            )
        else:
            status = f"WRIST CUP: ({detection.center_px[0]:.1f}, {detection.center_px[1]:.1f}) px"

    cv2.rectangle(vis, (8, 8), (vis.shape[1] - 8, 38), (24, 26, 31), -1)
    cv2.putText(vis, status, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv2.LINE_AA)
    return vis
