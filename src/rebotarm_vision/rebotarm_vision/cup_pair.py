"""Stable, frame-local observations of two identical cups on a stationary table."""

import cv2
import numpy as np

from .tabletop_calibration import TabletopCalibration
from .tabletop_detector import _label


def relative_sensitivity_m(layout, estimate, records, height):
    """Largest change in B-A when omitting one visible tag. Not a bound on camera error."""
    ids = estimate.marker_ids
    if len(ids) < 4 or len(records) != 2:
        return None
    specs = {m.marker_id: m for m in layout.markers}
    world = np.array([specs[i].world_corners(layout.table_z_m) for i in ids])
    pixels = np.array(estimate.corners_px)
    camera = estimate.calibration.intrinsics

    def vector(calibration):
        a, b = (calibration.base_point(r["center_px"], height) for r in records)
        return b[:2] - a[:2]

    try:
        baseline = vector(estimate.calibration)
        shifts = []
        for omit in range(len(ids)):
            keep = np.arange(len(ids)) != omit
            ok, rv, tv = cv2.solvePnP(world[keep].reshape(-1, 3), pixels[keep].reshape(-1, 2),
                                      camera.matrix, camera.distortion)
            if not ok:
                return None
            cal = TabletopCalibration(camera, rv.ravel(), tv.ravel(), layout.table_z_m)
            shifts.append(np.linalg.norm(vector(cal) - baseline))
        return float(max(shifts)) if np.isfinite(shifts).all() else None
    except (cv2.error, ValueError, np.linalg.LinAlgError):
        return None


class CupPairTracker:
    """Assign A/B to stationary positions, never infer a missing cup's identity."""

    def __init__(self, diameter_m, *, tolerance_m=0.005, min_frames=3):
        self.diameter_m = diameter_m
        self.tolerance_m = tolerance_m
        self.min_frames = min_frames
        self.generation = 0
        self._anchor = None
        self._count = 0

    def update(self, records):
        """Return ordered records only once both positions repeat in consecutive frames."""
        if len(records) != 2 or any(r.get("base_frame") != "base_link" for r in records):
            self._anchor = None
            self._count = 0
            return []
        xy = np.array([r["base_xyz_m"][:2] for r in records])
        if not np.isfinite(xy).all() or np.linalg.norm(xy[0] - xy[1]) < self.diameter_m:
            self._anchor = None
            self._count = 0
            return []
        if self._anchor is not None:
            distances = np.linalg.norm(xy[:, None] - self._anchor[None, :], axis=2)
            order = distances.argmin(axis=0)
            if order[0] == order[1] or distances.min(axis=0).max() > self.tolerance_m:
                self._anchor = None
        if self._anchor is None:
            # Overhead camera can be mounted sideways. Sort on the dominant image axis.
            pixels = np.array([r["center_px"] for r in records])
            axis = np.argmax(abs(pixels[1] - pixels[0]))
            order = np.argsort(pixels[:, axis])
            self._anchor = xy[order]
            self._count = 0
        self._count += 1
        if self._count < self.min_frames:
            return []
        if self._count == self.min_frames:
            self.generation += 1
        return [dict(records[i], cup_id=name) for i, name in zip(order, "AB")]


def annotate_pair(frame, detections, records):
    image = frame.copy()
    by_pixel = {tuple(r["center_px"]): r for r in records}
    for cup in detections:
        record = by_pixel.get(cup.center_px)
        color = (170, 170, 170)
        if record:
            color = (90, 235, 100) if record["cup_id"] == "A" else (255, 208, 60)
        cv2.polylines(image, [cup.outline_px], True, color, 3, cv2.LINE_AA)
        cv2.drawMarker(image, cup.center_px, color, cv2.MARKER_CROSS, 24, 2, cv2.LINE_AA)
        if record:
            x, y, w, _ = cup.bbox_px
            xyz = np.array(record["base_xyz_m"]) * 1000
            text = f'{record["cup_id"]}  X {xyz[0]:.0f}  Y {xyz[1]:+.0f}  Z {xyz[2]:.0f} mm'
            pos = (max(6, min(x + w + 12, image.shape[1] - 370)), max(28, y + 24))
            _label(image, text, pos, color)
    status = "A + B STABLE" if records else f"WAITING  /  {len(detections)} CANDIDATES"
    _label(image, f"CUP PAIR  /  {status}", (14, 32), (255, 255, 255))
    return image
