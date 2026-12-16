"""Wrist RealSense RGB-D mouth 3D localization and hand-eye coordinate transform.

Detects the user's mouth center via MediaPipe FaceMesh on the color stream,
samples robust lip-ring depth from the aligned depth image, deprojects into the
wrist camera optical frame, and transforms into `end_link` / `base_link`.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

# MediaPipe FaceMesh landmark indices for mouth geometry
UPPER_LIP_OUTER = 0
UPPER_LIP_INNER = 13
LOWER_LIP_INNER = 14
LOWER_LIP_OUTER = 17
MOUTH_LEFT = 61
MOUTH_RIGHT = 291
NOSE_TIP = 1
LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263

# Face oval contour for clear RViz preview overlay
FACE_OVAL_INDICES = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)

# Lip ring contour for RViz camera preview overlay
LIP_OUTLINE_INDICES = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146)

# Standard ROS camera optical frame (X=right, Y=down, Z=forward) -> end_link (X=forward, Y=left, Z=up)
CANONICAL_EE_FROM_OPT = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=float,
)


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def deproject(self, u: float, v: float, depth_m: float) -> tuple[float, float, float]:
        z = float(depth_m)
        if not math.isfinite(z) or z <= 0.0:
            raise ValueError(f"depth_m must be finite and positive, got {depth_m}")
        if self.fx <= 0.0 or self.fy <= 0.0:
            raise ValueError("Camera focal lengths must be positive")
        x = (float(u) - float(self.cx)) * z / float(self.fx)
        y = (float(v) - float(self.cy)) * z / float(self.fy)
        return (x, y, z)

    def as_dict(self) -> dict:
        return {
            "width": int(self.width),
            "height": int(self.height),
            "fx": round(float(self.fx), 4),
            "fy": round(float(self.fy), 4),
            "cx": round(float(self.cx), 4),
            "cy": round(float(self.cy), 4),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CameraIntrinsics":
        return cls(
            width=int(data["width"]),
            height=int(data["height"]),
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
        )


@dataclass(frozen=True)
class WristCameraExtrinsics:
    """Rigid mount offset of the RealSense D435i RGB optical frame relative to `end_link`.

    In `end_link`: +X points forward along the gripper, +Y points left, +Z points up.
    `rpy_deg` applies an extra XYZ rotation on top of the canonical optical-to-end_link mapping
    (positive pitch tilts the camera downward, matching `_radial_orientation`).
    """

    translation_m: tuple[float, float, float] = (-0.075, 0.0, 0.055)
    rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    head_observe_xyz_m: tuple[float, float, float] = (0.18, 0.0, 0.38)
    head_observe_pitch_deg: float = -12.0

    def rotation_ee_from_opt(self) -> np.ndarray:
        mount_rot = Rotation.from_euler("xyz", self.rpy_deg, degrees=True).as_matrix()
        return mount_rot @ CANONICAL_EE_FROM_OPT

    def optical_to_end_link(self, cam_xyz: Iterable[float]) -> np.ndarray:
        pt = np.asarray(tuple(cam_xyz), dtype=float).reshape(3)
        if not np.all(np.isfinite(pt)):
            raise ValueError("cam_xyz must contain three finite coordinates")
        return self.rotation_ee_from_opt() @ pt + np.asarray(self.translation_m, dtype=float)

    def optical_to_base(
        self,
        cam_xyz: Iterable[float],
        ee_pos_base: Iterable[float],
        ee_rot_base: np.ndarray,
    ) -> np.ndarray:
        p_ee = self.optical_to_end_link(cam_xyz)
        pos = np.asarray(tuple(ee_pos_base), dtype=float).reshape(3)
        rot = np.asarray(ee_rot_base, dtype=float).reshape(3, 3)
        return rot @ p_ee + pos

    def as_dict(self) -> dict:
        return {
            "frame_parent": "end_link",
            "frame_child": "wrist_camera_color_optical_frame",
            "translation_m": [round(float(v), 5) for v in self.translation_m],
            "rpy_deg": [round(float(v), 3) for v in self.rpy_deg],
            "head_observe_xyz_m": [round(float(v), 4) for v in self.head_observe_xyz_m],
            "head_observe_pitch_deg": round(float(self.head_observe_pitch_deg), 2),
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.as_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "WristCameraExtrinsics":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if (data.get("frame_parent", "end_link") != "end_link"
                or data.get("frame_child", "wrist_camera_color_optical_frame") != "wrist_camera_color_optical_frame"):
            raise ValueError("Unexpected wrist camera frame pair")
        t = data.get("translation_m")
        rpy = data.get("rpy_deg")
        obs_xyz = data.get("head_observe_xyz_m", (0.18, 0.0, 0.38))
        obs_pitch = float(data.get("head_observe_pitch_deg", -12.0))
        for name, values in (("translation_m", t), ("rpy_deg", rpy), ("head_observe_xyz_m", obs_xyz)):
            if (not isinstance(values, (list, tuple)) or len(values) != 3
                    or not all(math.isfinite(float(v)) for v in values)):
                raise ValueError(f"{name} must contain three finite coordinates")
        if not math.isfinite(obs_pitch):
            raise ValueError("head_observe_pitch_deg must be finite")
        return cls(
            translation_m=(float(t[0]), float(t[1]), float(t[2])),
            rpy_deg=(float(rpy[0]), float(rpy[1]), float(rpy[2])),
            head_observe_xyz_m=(float(obs_xyz[0]), float(obs_xyz[1]), float(obs_xyz[2])),
            head_observe_pitch_deg=obs_pitch,
        )


@dataclass(frozen=True)
class WristMouthDetection:
    center_px: tuple[float, float]
    depth_m: float
    cam_xyz_m: tuple[float, float, float]
    valid_depth_ratio: float
    face_width_px: float
    mouth_open_ratio: float
    confidence: float
    lip_points_px: tuple[tuple[int, int], ...] = ()
    face_bbox_px: tuple[int, int, int, int] | None = None
    nose_px: tuple[int, int] | None = None
    eye_points_px: tuple[tuple[int, int], tuple[int, int]] | None = None

    def as_dict(self) -> dict:
        return {
            "center_px": [round(float(self.center_px[0]), 2), round(float(self.center_px[1]), 2)],
            "depth_m": round(float(self.depth_m), 4),
            "cam_xyz_m": [round(float(v), 5) for v in self.cam_xyz_m],
            "valid_depth_ratio": round(float(self.valid_depth_ratio), 3),
            "face_width_px": round(float(self.face_width_px), 1),
            "mouth_open_ratio": round(float(self.mouth_open_ratio), 3),
            "confidence": round(float(self.confidence), 3),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "WristMouthDetection":
        c = data["center_px"]
        xyz = data["cam_xyz_m"]
        return cls(
            center_px=(float(c[0]), float(c[1])),
            depth_m=float(data["depth_m"]),
            cam_xyz_m=(float(xyz[0]), float(xyz[1]), float(xyz[2])),
            valid_depth_ratio=float(data.get("valid_depth_ratio", 0.0)),
            face_width_px=float(data.get("face_width_px", 0.0)),
            mouth_open_ratio=float(data.get("mouth_open_ratio", 0.0)),
            confidence=float(data.get("confidence", 0.0)),
        )


def sample_mouth_depth_m(
    depth_m_image: np.ndarray,
    anchor_points_px: Iterable[tuple[float, float]],
    *,
    patch_radius: int = 3,
    min_depth_m: float = 0.18,
    max_depth_m: float = 1.50,
    min_valid_samples: int = 6,
) -> tuple[float | None, float]:
    """Sample robust lip-ring depth (metres) around multiple mouth landmarks.

    Using lip-ring anchors rather than only the center pixel avoids depth holes
    or throat-depth bias when the user's mouth is open.
    """
    if depth_m_image is None or depth_m_image.ndim != 2:
        return None, 0.0
    h, w = depth_m_image.shape
    if h == 0 or w == 0:
        return None, 0.0

    r = max(0, int(patch_radius))
    total = 0
    valid_vals = []
    for ux, vy in anchor_points_px:
        cx = int(round(float(ux)))
        cy = int(round(float(vy)))
        x0 = max(0, cx - r)
        x1 = min(w, cx + r + 1)
        y0 = max(0, cy - r)
        y1 = min(h, cy + r + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        patch = depth_m_image[y0:y1, x0:x1]
        total += int(patch.size)
        mask = np.isfinite(patch) & (patch >= min_depth_m) & (patch <= max_depth_m)
        if np.any(mask):
            valid_vals.append(patch[mask].astype(float))

    if total == 0 or not valid_vals:
        return None, 0.0
    vals = np.concatenate(valid_vals)
    valid_ratio = float(vals.size) / float(total)
    if vals.size < min_valid_samples:
        return None, valid_ratio

    med = float(np.median(vals))
    # Reject background leakage (>5cm behind lip surface) and close specular spikes (>5cm in front)
    inliers = vals[np.abs(vals - med) <= 0.05]
    if inliers.size >= max(3, min_valid_samples // 2):
        depth = float(np.median(inliers))
    else:
        depth = med
    return depth, valid_ratio


def aggregate_base_mouth_samples(
    samples_xyz: Iterable[Iterable[float]],
    *,
    min_samples: int = 4,
    max_inlier_dist_m: float = 0.035,
    max_spread_m: float = 0.025,
) -> tuple[tuple[float, float, float] | None, dict]:
    """Filter multi-frame `base_link` mouth 3D samples via spatial median and return locked XYZ."""
    pts = [np.asarray(tuple(p), dtype=float).reshape(3) for p in samples_xyz]
    pts = [p for p in pts if np.all(np.isfinite(p))]
    if len(pts) < min_samples:
        return None, {"count": len(pts), "inliers": 0, "spread_m": math.inf}
    arr = np.vstack(pts)
    med = np.median(arr, axis=0)
    dists = np.linalg.norm(arr - med, axis=1)
    inliers = arr[dists <= max_inlier_dist_m]
    if inliers.shape[0] < min_samples:
        return None, {
            "count": int(arr.shape[0]),
            "inliers": int(inliers.shape[0]),
            "spread_m": float(np.max(dists)) if dists.size else math.inf,
        }
    center = np.median(inliers, axis=0)
    spread = float(np.max(np.linalg.norm(inliers - center, axis=1)))
    stats = {
        "count": int(arr.shape[0]),
        "inliers": int(inliers.shape[0]),
        "spread_m": round(spread, 4),
    }
    if spread > max_spread_m:
        return None, stats
    return (round(float(center[0]), 4), round(float(center[1]), 4), round(float(center[2]), 4)), stats


class WristMouthDetector:
    """Detect 3D mouth position in camera optical frame using MediaPipe FaceMesh + aligned depth."""

    def __init__(
        self,
        *,
        min_depth_m: float = 0.18,
        max_depth_m: float = 1.50,
        min_face_width_px: float = 40.0,
        patch_radius: int = 3,
        face_mesh=None,
    ):
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.min_face_width_px = float(min_face_width_px)
        self.patch_radius = int(patch_radius)
        self._face_mesh = face_mesh
        self._owns_mesh = face_mesh is None

    def _ensure_mesh(self):
        if self._face_mesh is None:
            import mediapipe as mp

            self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.55,
                min_tracking_confidence=0.55,
            )
            self._owns_mesh = True
        return self._face_mesh

    def detect(
        self,
        bgr_frame: np.ndarray,
        depth_m_frame: np.ndarray | None,
        intrinsics: CameraIntrinsics | None,
    ) -> WristMouthDetection | None:
        if bgr_frame is None or depth_m_frame is None or intrinsics is None:
            return None
        h, w = bgr_frame.shape[:2]
        if h == 0 or w == 0:
            return None

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        results = self._ensure_mesh().process(rgb)
        faces = getattr(results, "multi_face_landmarks", None)
        if not faces:
            return None
        lms = faces[0].landmark

        def lm_px(idx: int) -> tuple[float, float]:
            lm = lms[idx]
            return (float(lm.x) * w, float(lm.y) * h)

        left_eye = lm_px(LEFT_EYE_OUTER)
        right_eye = lm_px(RIGHT_EYE_OUTER)
        eye_dist = math.hypot(right_eye[0] - left_eye[0], right_eye[1] - left_eye[1])
        face_width_px = eye_dist * 1.45
        if face_width_px < self.min_face_width_px:
            return None

        upper_in = lm_px(UPPER_LIP_INNER)
        lower_in = lm_px(LOWER_LIP_INNER)
        upper_out = lm_px(UPPER_LIP_OUTER)
        lower_out = lm_px(LOWER_LIP_OUTER)
        left_corner = lm_px(MOUTH_LEFT)
        right_corner = lm_px(MOUTH_RIGHT)

        center_u = 0.25 * (upper_in[0] + lower_in[0] + left_corner[0] + right_corner[0])
        center_v = 0.25 * (upper_in[1] + lower_in[1] + left_corner[1] + right_corner[1])
        mouth_w = max(1.0, math.hypot(right_corner[0] - left_corner[0], right_corner[1] - left_corner[1]))
        mouth_h = math.hypot(lower_in[0] - upper_in[0], lower_in[1] - upper_in[1])
        mouth_open_ratio = mouth_h / mouth_w

        anchors = (upper_out, lower_out, upper_in, lower_in, left_corner, right_corner)
        depth_m, valid_ratio = sample_mouth_depth_m(
            depth_m_frame,
            anchors,
            patch_radius=self.patch_radius,
            min_depth_m=self.min_depth_m,
            max_depth_m=self.max_depth_m,
        )
        if depth_m is None:
            return None

        cam_xyz = intrinsics.deproject(center_u, center_v, depth_m)
        lip_pts = tuple((int(round(lm_px(i)[0])), int(round(lm_px(i)[1]))) for i in LIP_OUTLINE_INDICES)
        oval_pts = [lm_px(i) for i in FACE_OVAL_INDICES]
        xs = [p[0] for p in oval_pts]
        ys = [p[1] for p in oval_pts]
        face_bbox = (
            max(0, int(round(min(xs)))),
            max(0, int(round(min(ys)))),
            min(w - 1, int(round(max(xs)))),
            min(h - 1, int(round(max(ys)))),
        )
        nose = lm_px(NOSE_TIP)
        confidence = float(np.clip(0.35 + 0.65 * valid_ratio, 0.0, 1.0))
        return WristMouthDetection(
            center_px=(center_u, center_v),
            depth_m=depth_m,
            cam_xyz_m=cam_xyz,
            valid_depth_ratio=valid_ratio,
            face_width_px=face_width_px,
            mouth_open_ratio=mouth_open_ratio,
            confidence=confidence,
            lip_points_px=lip_pts,
            face_bbox_px=face_bbox,
            nose_px=(int(round(nose[0])), int(round(nose[1]))),
            eye_points_px=(
                (int(round(left_eye[0])), int(round(left_eye[1]))),
                (int(round(right_eye[0])), int(round(right_eye[1]))),
            ),
        )

    def close(self):
        if self._owns_mesh and self._face_mesh is not None:
            try:
                self._face_mesh.close()
            except Exception:
                pass
            self._face_mesh = None


def annotate_wrist_mouth(
    image: np.ndarray,
    mouth: WristMouthDetection | None,
    *,
    has_depth: bool = True,
    mouth_enabled: bool = True,
) -> np.ndarray:
    """Draw mouth detection overlay onto an already-copied wrist preview frame."""
    h, w = image.shape[:2]
    if not mouth_enabled:
        return image
    if not has_depth:
        cv2.putText(
            image,
            "HEAD 3D: NO DEPTH",
            (12, h - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (130, 130, 220),
            1,
            cv2.LINE_AA,
        )
        return image
    if mouth is None:
        cv2.putText(
            image,
            "HEAD 3D: SEARCHING FACE...",
            (12, h - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (180, 210, 220),
            1,
            cv2.LINE_AA,
        )
        return image

    if mouth.face_bbox_px is not None:
        x0, y0, x1, y1 = mouth.face_bbox_px
        cv2.rectangle(image, (x0, y0), (x1, y1), (255, 220, 60), 2, cv2.LINE_AA)
        cv2.putText(
            image,
            f"FACE {mouth.depth_m * 100:.0f}cm",
            (x0, max(18, y0 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 235, 90),
            2,
            cv2.LINE_AA,
        )
    if mouth.eye_points_px is not None:
        for ex, ey in mouth.eye_points_px:
            cv2.circle(image, (ex, ey), 3, (255, 210, 80), -1, cv2.LINE_AA)
    if mouth.nose_px is not None:
        cv2.circle(image, mouth.nose_px, 3, (120, 255, 160), -1, cv2.LINE_AA)

    if len(mouth.lip_points_px) >= 4:
        pts = np.asarray(mouth.lip_points_px, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(image, [pts], True, (0, 240, 255), 2, cv2.LINE_AA)

    u, v = int(round(mouth.center_px[0])), int(round(mouth.center_px[1]))
    cv2.drawMarker(image, (u, v), (0, 255, 255), cv2.MARKER_CROSS, 20, 2, cv2.LINE_AA)
    cv2.circle(image, (u, v), 6, (0, 120, 255), 2, cv2.LINE_AA)

    cx, cy, cz = mouth.cam_xyz_m
    top_banner = f"HEAD 3D LOCKED | MOUTH DEPTH {mouth.depth_m * 100:.1f} cm"
    cv2.rectangle(image, (8, 8), (min(w - 8, 520), 36), (18, 36, 44), -1)
    cv2.putText(
        image,
        top_banner,
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (80, 255, 230),
        2,
        cv2.LINE_AA,
    )
    banner = f"MOUTH cam=({cx * 100:+.1f}, {cy * 100:+.1f}, {cz * 100:.1f}) cm  conf={mouth.confidence * 100:.0f}%"
    cv2.rectangle(image, (8, h - 34), (min(w - 8, 560), h - 6), (20, 26, 34), -1)
    cv2.putText(
        image,
        banner,
        (14, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (80, 255, 230),
        1,
        cv2.LINE_AA,
    )
    return image
