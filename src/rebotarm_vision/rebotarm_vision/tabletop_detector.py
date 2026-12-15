"""Detect a round cup and a shallow metal tray on a light tabletop."""

from dataclasses import dataclass
from functools import partial

import cv2
import numpy as np


DEFAULT_TABLE_ROI = (0.16, 0.01, 0.82, 0.99)
WORK_WIDTH = 960
ANGLES = np.linspace(0, 2 * np.pi, 48, endpoint=False, dtype=np.float32)
RIM_DIRECTIONS = np.array([np.cos(ANGLES), np.sin(ANGLES)])
PLANE_DIRECTIONS = np.column_stack((RIM_DIRECTIONS.T, np.zeros(len(ANGLES))))
REFINE_OFFSETS = np.array([(x, y, 0) for x in (-3, -1.5, 0, 1.5, 3)
                           for y in (-3, -1.5, 0, 1.5, 3)], dtype=np.float32)


@dataclass(frozen=True)
class Detection:
    label: str
    center_px: tuple[int, int]
    bbox_px: tuple[int, int, int, int]
    outline_px: np.ndarray

    def as_dict(self):
        return {"label": self.label, "center_px": self.center_px, "bbox_px": self.bbox_px}


class TabletopDetector:
    def __init__(self, roi=DEFAULT_TABLE_ROI, *, calibration=None, cup_rim_height_m=0.104,
                 cup_rim_diameter_m=0.075, use_orange_cup_marker=False, exclude_robot_base=False):
        left, top, right, bottom = roi
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError("table_roi must be [left, top, right, bottom] in 0..1")
        self.roi = roi
        self.calibration = calibration
        self.cup_rim_height_m = cup_rim_height_m
        self.cup_rim_diameter_m = cup_rim_diameter_m
        self.use_orange_cup_marker = use_orange_cup_marker
        self.exclude_robot_base = exclude_robot_base
        self._image_size = None
        self._last_rim = None
        self._tray_template = None

    def detect(self, frame):
        height, width = frame.shape[:2]
        if (width, height) != self._image_size:
            self._last_rim = None
            self._tray_template = None
            self._image_size = (width, height)
        scale = min(WORK_WIDTH / width, 1.0)
        image = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        h, w = image.shape[:2]
        left, top, right, bottom = self.roi
        x1, y1, x2, y2 = round(left * w), round(top * h), round(right * w), round(bottom * h)
        crop = image[y1:y2, x1:x2]
        if min(crop.shape[:2]) < 32:
            return []
        size = w / WORK_WIDTH
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        offset = np.array([x1, y1])
        calibrated = self.calibration is not None and self.calibration.intrinsics.image_size_px == (width, height)
        tray_size_matches = partial(self._tray_size_matches, offset=offset, scale=scale) if calibrated else None
        tray = self._tray(gray, crop, size, tray_size_matches)
        if tray is None:
            tray = self._track_tray(gray, size)
        else:
            center, outline = tray
            x, y, w_box, h_box = cv2.boundingRect(outline)
            self._tray_template = (gray[y:y + h_box, x:x + w_box].copy(), (x, y), center, outline)
        rim_size_matches = None
        if calibrated and self.cup_rim_height_m >= 0 and self.cup_rim_diameter_m > 0:
            rim_size_matches = partial(self._rim_size_matches, offset=offset, scale=scale)
        cup = None
        if self.use_orange_cup_marker:
            cup = self._orange_cup(crop, size, offset=offset, scale=scale, fit_rim=rim_size_matches is not None)
        if cup is None and not (self.use_orange_cup_marker and rim_size_matches is not None):
            cup = self._cup(gray, tray, size, rim_size_matches)
        detections = []
        for label, candidate in (("cup", cup), ("tray", tray)):
            if candidate is None:
                continue
            center, outline = candidate
            center_px = tuple(np.rint((center + offset) / scale).astype(int).tolist())
            outline_px = np.rint((outline + offset) / scale).astype(np.int32)
            x, y, bw, bh = cv2.boundingRect(outline_px)
            detections.append(Detection(label, center_px, (x, y, bw, bh), outline_px))
        return detections

    def _rim_size_matches(self, rim, *, offset, scale):
        x, y = (rim[:2] + offset) / scale
        radius = rim[2] / scale
        pixels = ((x - radius, y), (x + radius, y), (x, y - radius), (x, y + radius))
        try:
            left, right, top, bottom = (self.calibration.base_point(p, self.cup_rim_height_m)[:2]
                                        for p in pixels)
        except ValueError:
            return False
        diameter = (np.linalg.norm(right - left) + np.linalg.norm(bottom - top)) / 2
        return 0.82 * self.cup_rim_diameter_m <= diameter <= 1.18 * self.cup_rim_diameter_m

    def _orange_cup(self, color, size, *, offset, scale, fit_rim):
        hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (5, 105, 95), (25, 255, 255))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            area = cv2.contourArea(contour)
            if area < 1400 * size**2:
                break
            if len(contour) < 5:
                continue
            center, axes, angle = cv2.fitEllipse(contour)
            short, long = sorted(axes)
            max_axis = (155 if fit_rim else 112) * size
            min_axis = (44 if fit_rim else 48) * size
            max_aspect = 1.75 if fit_rim else 1.35
            min_fill = 0.60 if fit_rim else 0.80
            if not (min_axis <= short <= long <= max_axis and long <= max_aspect * short):
                continue
            radius = np.sqrt(short * long) / 2
            # The mouth has a filled, nearly elliptical orange region. When fit_rim is active,
            # allow a looser seed so orange reflections on the metal tray still reach rim fitting.
            if not min_fill <= area / (np.pi * radius**2) <= 1.05:
                continue
            if fit_rim:
                cup = self._fit_orange_rim(hsv[:, :, 1], mask, center, offset, scale)
                if cup is not None:
                    return cup
                continue
            outline = cv2.ellipse2Poly(tuple(np.rint(center).astype(int)),
                                       tuple(np.rint(np.array(axes) / 2).astype(int)),
                                       round(angle), 0, 360, 8)
            return np.array(center), outline
        return None

    def _fit_orange_rim(self, saturation, orange, seed, offset, scale):
        """Use orange pixels to seed a search for the lip on the cup-mouth plane."""
        cal = self.calibration
        seed = cal.base_point((seed + offset) / scale, self.cup_rim_height_m)
        nominal_radius = self.cup_rim_diameter_m / 2
        # Project the entire search patch once, then score circular arcs in metric space.
        sample_m = 0.0005
        reach = int(np.ceil((nominal_radius * 1.12 + 0.027) / sample_m))
        grid = np.arange(-reach, reach + 1) * sample_m
        x, y = np.meshgrid(grid, grid)
        world = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))) + seed
        pixels = cv2.projectPoints(world, cal.rvec, cal.tvec, cal.intrinsics.matrix, cal.intrinsics.distortion)[0]
        pixels = (pixels.reshape(*x.shape, 2) * scale - offset).astype(np.float32)
        sat = cv2.remap(saturation, pixels, None, cv2.INTER_LINEAR).astype(np.float32)
        mask = cv2.remap(orange, pixels, None, cv2.INTER_NEAREST)

        best = np.array([0.0, 0.0, nominal_radius / sample_m])
        for shifts, radius_offsets in (
            (np.arange(-40.0, 41.0, 4.0), best[2] * np.linspace(-0.12, 0.12, 7)),
            (np.arange(-4.0, 4.1), np.arange(-3.0, 3.1)),
        ):
            dx, dy, radius = (axis.ravel() for axis in np.meshgrid(
                shifts + best[0], shifts + best[1], radius_offsets + best[2],
            ))
            centers = np.column_stack((dx, dy))[:, None, :] + reach

            def sample(image, delta, interpolation=cv2.INTER_LINEAR):
                points = centers + (radius[:, None, None] + delta) * PLANE_DIRECTIONS[None, :, :2]
                return cv2.remap(image, points.astype(np.float32), None, interpolation)

            inner = np.minimum(sample(sat, -14), sample(sat, -8))
            lip = np.minimum.reduce([sample(sat, delta) for delta in (-3, 0, 3)])
            orange_inside = sample(mask, -14, cv2.INTER_NEAREST) != 0
            response = np.where(orange_inside, np.clip(inner - lip, 0, 60), 0)
            support = response >= 16
            sectors = support.reshape(len(radius), 8, -1).mean(axis=-1)
            scores = response.mean(axis=-1) - 0.5 * abs(radius - nominal_radius / sample_m)
            idx = int(np.argmax(scores))
            best = np.array([dx[idx], dy[idx], radius[idx]])
        if support[idx].mean() < 0.62 or np.count_nonzero(sectors[idx] >= 0.33) < 6:
            return None
        center = seed + sample_m * np.array([best[0], best[1], 0.0])
        rim = center + sample_m * best[2] * PLANE_DIRECTIONS
        pixels = cv2.projectPoints(np.vstack((center, rim)), cal.rvec, cal.tvec, cal.intrinsics.matrix,
                                   cal.intrinsics.distortion)[0].reshape(-1, 2)
        return pixels[0] * scale - offset, pixels[1:] * scale - offset

    @staticmethod
    def _tray_from_edges(blur, edge, saturation, size, tray_size_matches=None):
        edge_dil = cv2.dilate(edge, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        table_bg = float(np.percentile(blur, 70))
        contours, _ = cv2.findContours(edge, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        best_score = 0.0
        best_closed = False
        for contour in contours:
            area = cv2.contourArea(contour)
            if not (2400 if tray_size_matches else 2800) * size**2 <= area <= 26000 * size**2:
                continue
            hull = cv2.convexHull(contour)
            rect = cv2.minAreaRect(hull)
            short, long = sorted(rect[1])
            if not (45 * size <= short <= 150 * size and 68 * size <= long <= 200 * size):
                continue
            fill = area / (short * long)
            if not (1.06 <= long / short <= 2.3 and 0.30 <= fill <= 1.01):
                continue
            if tray_size_matches is not None and not tray_size_matches(rect):
                continue
            hull_area = cv2.contourArea(hull)
            closed = fill >= 0.63 and area / hull_area >= 0.78
            if not closed:
                if tray_size_matches is None or hull_area / (short * long) < 0.76:
                    continue
                # Reject open cable/arm arcs whose convex hull bridges across empty tabletop.
                perim_mask = np.zeros_like(blur)
                cv2.polylines(perim_mask, [hull], True, 1, 2)
                perim_px = int(np.count_nonzero(perim_mask))
                if perim_px == 0:
                    continue
                edge_cov = float(np.count_nonzero((perim_mask > 0) & (edge_dil > 0))) / perim_px
                if edge_cov < 0.72:
                    continue
            mask = np.zeros_like(blur)
            cv2.fillConvexPoly(mask, hull, 1)
            inside = mask.astype(bool)
            low, middle, high = np.percentile(blur[inside], [10, 50, 90])
            if high - low < 48 or middle < 75 or high < 130 or np.percentile(saturation[inside], 25) > 65:
                continue
            # Reject closed black-cable / arm-border windows enclosing flat matte white tabletop:
            # a real metal tray's eroded interior is either distinctly darker than the white tabletop
            # or shows bright metallic reflection gradient (bright specular > tabletop + wide spread).
            erode_k = max(7, int(round(short * 0.22)) | 1)
            eroded = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k, erode_k))).astype(bool)
            if np.count_nonzero(eroded) >= 64:
                in_p25, in_p50, in_p90 = np.percentile(blur[eroded], [25, 50, 90])
                is_darker_basin = in_p50 < table_bg - 14.0
                is_brighter_basin = in_p50 > table_bg + 18.0
                is_specular_metal = (in_p90 >= table_bg + 15.0) and (in_p90 - in_p25 >= 45.0)
                if not (is_darker_basin or is_brighter_basin or is_specular_metal):
                    continue
            score = (fill if closed else 0.35 * hull_area / (short * long)) * (high - low) * np.sqrt(area)
            if (closed and not best_closed) or (closed == best_closed and score > best_score):
                best_score = score
                best_closed = closed
                best = np.array(rect[0]), hull[:, 0, :]
        return best, best_closed

    @classmethod
    def _tray(cls, gray, color, size, tray_size_matches=None):
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        saturation = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)[:, :, 1]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edge_closed = cv2.morphologyEx(cv2.Canny(blur, 16, 45, L2gradient=True), cv2.MORPH_CLOSE, kernel)
        best, is_closed = cls._tray_from_edges(blur, edge_closed, saturation, size, tray_size_matches)
        if best is not None and is_closed:
            return best
        # Fallback without morphological closing and with a crisper edge threshold so a tray pressed
        # flush against the black table border stays separated from the border contour.
        edge_crisp = cv2.Canny(blur, 28, 75, L2gradient=True)
        crisp_best, crisp_closed = cls._tray_from_edges(blur, edge_crisp, saturation, size, tray_size_matches)
        if crisp_best is not None and (crisp_closed or best is None):
            return crisp_best
        return best

    def _tray_size_matches(self, rect, *, offset, scale):
        pixels = (cv2.boxPoints(rect) + offset) / scale
        try:
            points = np.array([self.calibration.base_point(pixel, 0.02)[:2] for pixel in pixels])
        except ValueError:
            return False
        edges = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)
        short, long = sorted((edges[::2].mean(), edges[1::2].mean()))
        if not (0.075 <= short <= 0.165 and 0.105 <= long <= 0.200):
            return False
        if self.exclude_robot_base:
            cx, cy = points.mean(axis=0)
            # Reject false contours sitting on top of the robot base / folded arm & cable loop.
            if (cx < 0.11 and abs(cy) < 0.18) or float(np.hypot(cx, cy)) < 0.145:
                return False
            if not (-0.04 <= cx <= 0.51 and abs(cy) <= 0.31):
                return False
        return True

    def _track_tray(self, gray, size):
        if self._tray_template is None:
            return None
        template, (x, y), center, outline = self._tray_template
        h, w = template.shape
        reach = max(1, round(18 * size))
        x0, y0 = max(0, x - reach), max(0, y - reach)
        region = gray[y0:y + h + reach, x0:x + w + reach]
        if region.shape[0] < h or region.shape[1] < w:
            return None
        scores = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
        if score < 0.83:
            return None
        shift = np.array([x0 + dx - x, y0 + dy - y])
        return center + shift, outline + shift

    @staticmethod
    def _rim_scores(gray, candidates, tray, size):
        """Measure a narrow dark rim distributed around a nearly round cup mouth."""
        if len(candidates) == 0:
            return np.empty((0, 4))
        h, w = gray.shape
        x, y, radius = candidates.T
        reach = radius + 13 * size
        valid = (x > reach) & (y > reach) & (x + reach < w) & (y + reach < h)
        if tray is not None:
            contour = tray[1].astype(np.float32)
            valid &= np.array([cv2.pointPolygonTest(contour, (float(u), float(v)), True) < -0.3 * r
                               for u, v, r in candidates])
        x, y, radius = candidates[valid].T
        if len(x) == 0:
            return np.empty((0, 4))
        distances = radius[:, None, None] + size * np.arange(-13, 14, dtype=np.float32)[None, :, None]
        map_x = x[:, None, None] + distances * RIM_DIRECTIONS[0]
        map_y = y[:, None, None] + distances * RIM_DIRECTIONS[1]
        samples = cv2.remap(
            gray.astype(np.float32), map_x.reshape(-1, len(ANGLES)), map_y.reshape(-1, len(ANGLES)),
            cv2.INTER_LINEAR,
        ).reshape(len(x), 27, len(ANGLES))
        # A dark rim gives a stronger response than the bright areas on either side.
        response = 0.5 * (samples[:, 4:] + samples[:, :-4]) - samples[:, 2:-2]
        votes = np.maximum.reduce([response[:, shift:shift + 19] for shift in range(5)])
        support = votes >= 1.30
        coverage = support.mean(axis=-1)
        sectors = support.reshape(len(x), 19, 4, -1).mean(axis=-1).min(axis=-1)
        scores = np.clip(votes, 0, 5).mean(axis=-1) * coverage
        scores[(coverage < 0.56) | (sectors < 0.25)] = 0
        background = np.percentile(gray, 65)
        surface = samples[:, [0, -1], :]
        similar_surface = (
            (np.percentile(surface.reshape(len(x), -1), 12, axis=1) > background - 46)
            & (np.abs(np.median(surface[:, 0], axis=1) - np.median(surface[:, 1], axis=1)) < 23)
        )
        scores[~similar_surface] = 0
        yi, ri = np.nonzero(scores > 0)
        return np.column_stack((x[yi], y[yi], radius[yi] + (ri - 9) * size, scores[yi, ri]))

    def _cup(self, gray, tray, size, rim_size_matches):
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        rim = self._find_rim(blur, tray, size, rim_size_matches)
        self._last_rim = None if rim is None else rim[:3]
        if rim is None:
            return None
        x, y, radius, _ = rim
        center = np.array([x, y])
        return center, center + radius * RIM_DIRECTIONS.T

    @staticmethod
    def _best_rim(scores, rim_size_matches):
        if not len(scores):
            return None
        if rim_size_matches is None:
            return scores[np.argmax(scores[:, 3])]
        ranked = scores[np.argsort(-scores[:, 3], kind="stable")]
        return next((rim for rim in ranked if rim_size_matches(rim)), None)

    def _refine(self, blur, tray, size, seed, rim_size_matches):
        candidates = np.asarray(seed, dtype=np.float32) + size * REFINE_OFFSETS
        return self._best_rim(self._rim_scores(blur, candidates, tray, size), rim_size_matches)

    def _find_rim(self, blur, tray, size, rim_size_matches):
        tracked = None
        track_threshold, detection_threshold = (1.55, 1.35) if rim_size_matches is None else (1.23, 1.12)
        if self._last_rim is not None:
            # The last position proposes a search region. Every reported
            # detection still needs rim evidence in the current frame.
            tracked = self._refine(blur, tray, size, self._last_rim, rim_size_matches)
            if tracked is not None and tracked[3] >= track_threshold:
                return tracked
        for threshold in ((16, 13) if rim_size_matches is None else (16, 13, 10)):
            circles = cv2.HoughCircles(
                blur, cv2.HOUGH_GRADIENT, 1.2, max(14 * size, 5),
                param1=threshold, param2=17, minRadius=max(1, round(24 * size)),
                maxRadius=round(56 * size),
            )
            if circles is None:
                continue
            candidates = circles[0]
            # Batch samples to keep the remap image within OpenCV's dimension limit.
            scores = np.concatenate([
                self._rim_scores(blur, candidates[start:start + 240], tray, size)
                for start in range(0, len(candidates), 240)
            ])
            best = self._best_rim(scores, rim_size_matches)
            if best is None:
                continue
            refined = self._refine(blur, tray, size, best[:3], rim_size_matches)
            if refined is not None and refined[3] > best[3]:
                best = refined
            if best[3] >= detection_threshold:
                return best
            if rim_size_matches is None:
                return None
        if rim_size_matches is not None and tracked is not None and tracked[3] >= detection_threshold:
            return tracked
        return None


def annotate(frame, detections):
    output = frame.copy()
    found = set()
    for detection in detections:
        label = detection.label
        found.add(label)
        color = (50, 230, 85) if label == "cup" else (255, 179, 59)
        x, y, w, h = detection.bbox_px
        cv2.rectangle(output, (x, y), (x + w - 1, y + h - 1), color, 2)
        cv2.polylines(output, [detection.outline_px], True, color, 3, cv2.LINE_AA)
        cv2.drawMarker(output, detection.center_px, color, cv2.MARKER_CROSS, 24, 2, cv2.LINE_AA)
        text = "CUP RIM" if label == "cup" else "TRAY"
        _label(output, text, (x, max(29, y - 8)), color)
    status = "  |  ".join(f"{name.upper()}: {'FOUND' if name in found else 'NOT FOUND'}"
                         for name in ("cup", "tray"))
    _label(output, f"TABLETOP  /  {status}", (14, 32), (255, 255, 255))
    return output


def _label(image, text, position, color):
    x, y = position
    font = cv2.FONT_HERSHEY_SIMPLEX
    (width, height), baseline = cv2.getTextSize(text, font, 0.72, 2)
    cv2.rectangle(image, (x - 4, y - height - 5), (x + width + 5, y + baseline), (24, 26, 31), -1)
    cv2.putText(image, text, position, font, 0.72, color, 2, cv2.LINE_AA)
