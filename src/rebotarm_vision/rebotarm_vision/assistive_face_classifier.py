"""Facial action classifier for hands-free assistive drinking control.

Pure Python geometry over MediaPipe FaceMesh 468 landmarks (pixel or normalized
coordinates). Detects three high-SNR, low-false-positive facial actions:
  mouth_open - deliberate mouth opening held steady -> serve_to_mouth
  head_shake - deliberate left-right head shake oscillation -> retract_from_mouth / safety_stop
  head_nod   - deliberate up-down head nod oscillation -> move_to_tray
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Sequence

# MediaPipe FaceMesh landmark indices
NOSE_TIP = 1
FOREHEAD_TOP = 10
CHIN_BOTTOM = 152
LEFT_CHEEK_EDGE = 234
RIGHT_CHEEK_EDGE = 454
LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263

# Inner lip landmarks for robust Mouth Aspect Ratio (MAR)
MOUTH_LEFT = 78
MOUTH_RIGHT = 308
LIP_PAIRS = (
    (13, 14),    # center inner upper / lower
    (82, 87),    # left-inner upper / lower
    (312, 317),  # right-inner upper / lower
)


@dataclass(frozen=True)
class FaceActionSpec:
    name: str
    default_action: str
    label_zh: str
    cooldown_sec: float


FACE_ACTION_SPECS: dict[str, FaceActionSpec] = {
    "mouth_open": FaceActionSpec("mouth_open", "serve_to_mouth", "😮 张嘴送杯", cooldown_sec=2.5),
    "head_shake": FaceActionSpec("head_shake", "retract_from_mouth", "↔️ 摇头缩回/急停", cooldown_sec=2.0),
    "head_nod": FaceActionSpec("head_nod", "move_to_tray", "↕️ 点头移至托盘", cooldown_sec=2.5),
}


@dataclass(frozen=True)
class FaceMetrics:
    mar: float         # Mouth Aspect Ratio (vertical / horizontal inner mouth)
    yaw: float         # Normalized horizontal nose offset relative to cheek midpoint (-left .. +right)
    pitch: float       # Normalized vertical nose offset relative to forehead-chin midpoint (-up .. +down)
    face_width: float  # Cheek-to-cheek span in input units


@dataclass
class FaceDetectorOutput:
    face_detected: bool
    metrics: FaceMetrics | None
    mouth_open_progress: float
    yaw_delta: float
    pitch_delta: float
    active_hint: str
    triggered_spec: FaceActionSpec | None


def _dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def extract_face_metrics(lm: Sequence[Sequence[float]]) -> FaceMetrics | None:
    """Extract lighting- and scale-invariant MAR, yaw, and pitch proxies from 468 landmarks."""
    if len(lm) <= RIGHT_CHEEK_EDGE:
        return None
    mouth_w = _dist(lm[MOUTH_LEFT], lm[MOUTH_RIGHT])
    face_w = _dist(lm[LEFT_CHEEK_EDGE], lm[RIGHT_CHEEK_EDGE])
    face_h = _dist(lm[FOREHEAD_TOP], lm[CHIN_BOTTOM])
    if mouth_w < 1e-5 or face_w < 1e-5 or face_h < 1e-5:
        return None

    lip_v = sum(_dist(lm[u], lm[d]) for u, d in LIP_PAIRS) / len(LIP_PAIRS)
    mar = lip_v / mouth_w

    cheek_mid_x = 0.5 * (float(lm[LEFT_CHEEK_EDGE][0]) + float(lm[RIGHT_CHEEK_EDGE][0]))
    nose_x = float(lm[NOSE_TIP][0])
    yaw = (nose_x - cheek_mid_x) / face_w

    vert_mid_y = 0.5 * (float(lm[FOREHEAD_TOP][1]) + float(lm[CHIN_BOTTOM][1]))
    nose_y = float(lm[NOSE_TIP][1])
    pitch = (nose_y - vert_mid_y) / face_h

    return FaceMetrics(mar=mar, yaw=yaw, pitch=pitch, face_width=face_w)


def _count_alternating_peaks(
    samples: Sequence[tuple[float, float]],
    threshold: float,
    min_peak_gap_sec: float = 0.14,
) -> tuple[int, float]:
    """Count alternating positive/negative excursions beyond +-threshold and return (count, span)."""
    if len(samples) < 3:
        return 0, 0.0
    vals = [v for _, v in samples]
    span = max(vals) - min(vals)
    last_sign = 0
    last_t = -1e9
    count = 0
    for t, v in samples:
        if v >= threshold:
            sign = 1
        elif v <= -threshold:
            sign = -1
        else:
            continue
        if sign != last_sign and (t - last_t) >= min_peak_gap_sec:
            count += 1
            last_sign = sign
            last_t = t
    return count, span


class FaceActionDetector:
    """Temporal state machine for mouth_open, head_shake, and head_nod."""

    def __init__(
        self,
        *,
        mouth_open_threshold: float = 0.40,
        mouth_close_threshold: float = 0.28,
        mouth_hold_sec: float = 0.85,
        mouth_grace_sec: float = 0.16,
        osc_window_sec: float = 1.6,
        yaw_threshold: float = 0.11,
        yaw_span_min: float = 0.26,
        pitch_threshold: float = 0.055,
        pitch_span_min: float = 0.12,
        min_osc_peaks: int = 3,
        baseline_alpha: float = 0.04,
    ):
        self.mouth_open_threshold = float(mouth_open_threshold)
        self.mouth_close_threshold = float(mouth_close_threshold)
        self.mouth_hold_sec = float(mouth_hold_sec)
        self.mouth_grace_sec = float(mouth_grace_sec)
        self.osc_window_sec = float(osc_window_sec)
        self.yaw_threshold = float(yaw_threshold)
        self.yaw_span_min = float(yaw_span_min)
        self.pitch_threshold = float(pitch_threshold)
        self.pitch_span_min = float(pitch_span_min)
        self.min_osc_peaks = int(min_osc_peaks)
        self.baseline_alpha = float(baseline_alpha)

        self._yaw_base: float | None = None
        self._pitch_base: float | None = None
        self._yaw_hist: deque[tuple[float, float]] = deque()
        self._pitch_hist: deque[tuple[float, float]] = deque()

        self._mouth_start: float | None = None
        self._mouth_last_open: float = 0.0
        self._mouth_latched: bool = False
        self._cooldown_until: float = 0.0

    def reset(self):
        self._yaw_base = None
        self._pitch_base = None
        self._yaw_hist.clear()
        self._pitch_hist.clear()
        self._mouth_start = None
        self._mouth_last_open = 0.0
        self._mouth_latched = False
        self._cooldown_until = 0.0

    def _prune(self, now: float):
        cutoff = now - self.osc_window_sec
        while self._yaw_hist and self._yaw_hist[0][0] < cutoff:
            self._yaw_hist.popleft()
        while self._pitch_hist and self._pitch_hist[0][0] < cutoff:
            self._pitch_hist.popleft()

    def update(self, metrics: FaceMetrics | None, now: float) -> FaceDetectorOutput:
        if metrics is None:
            self._mouth_start = None
            self._mouth_latched = False
            self._yaw_hist.clear()
            self._pitch_hist.clear()
            return FaceDetectorOutput(
                face_detected=False,
                metrics=None,
                mouth_open_progress=0.0,
                yaw_delta=0.0,
                pitch_delta=0.0,
                active_hint="未检测到人脸",
                triggered_spec=None,
            )

        if self._yaw_base is None or self._pitch_base is None:
            self._yaw_base = metrics.yaw
            self._pitch_base = metrics.pitch
        else:
            # Slowly adapt neutral pose baseline only when close to neutral so deliberate
            # head shakes/nods don't drag the baseline away mid-gesture.
            if abs(metrics.yaw - self._yaw_base) < self.yaw_threshold * 1.4:
                self._yaw_base += self.baseline_alpha * (metrics.yaw - self._yaw_base)
            if abs(metrics.pitch - self._pitch_base) < self.pitch_threshold * 1.4:
                self._pitch_base += self.baseline_alpha * (metrics.pitch - self._pitch_base)

        yaw_delta = metrics.yaw - self._yaw_base
        pitch_delta = metrics.pitch - self._pitch_base

        self._yaw_hist.append((now, yaw_delta))
        self._pitch_hist.append((now, pitch_delta))
        self._prune(now)

        # 1. Head shake & head nod detection (checked before mouth_open so head shake
        #    can immediately abort/retract even during mouth movement).
        shake_peaks, yaw_span = _count_alternating_peaks(self._yaw_hist, self.yaw_threshold)
        nod_peaks, pitch_span = _count_alternating_peaks(self._pitch_hist, self.pitch_threshold)

        triggered: FaceActionSpec | None = None
        active_hint = "人脸已跟踪"

        if now >= self._cooldown_until:
            # Prefer head_shake over head_nod if both somehow happen (safety-first).
            if (
                shake_peaks >= self.min_osc_peaks
                and yaw_span >= self.yaw_span_min
                and yaw_span >= pitch_span * 1.15
            ):
                triggered = FACE_ACTION_SPECS["head_shake"]
                self._cooldown_until = now + triggered.cooldown_sec
                self._yaw_hist.clear()
                self._pitch_hist.clear()
                self._mouth_start = None
                return FaceDetectorOutput(
                    face_detected=True,
                    metrics=metrics,
                    mouth_open_progress=0.0,
                    yaw_delta=yaw_delta,
                    pitch_delta=pitch_delta,
                    active_hint=triggered.label_zh,
                    triggered_spec=triggered,
                )

            if (
                nod_peaks >= self.min_osc_peaks
                and pitch_span >= self.pitch_span_min
                and pitch_span >= yaw_span * 0.90
                and metrics.mar < self.mouth_open_threshold
            ):
                triggered = FACE_ACTION_SPECS["head_nod"]
                self._cooldown_until = now + triggered.cooldown_sec
                self._yaw_hist.clear()
                self._pitch_hist.clear()
                self._mouth_start = None
                return FaceDetectorOutput(
                    face_detected=True,
                    metrics=metrics,
                    mouth_open_progress=0.0,
                    yaw_delta=yaw_delta,
                    pitch_delta=pitch_delta,
                    active_hint=triggered.label_zh,
                    triggered_spec=triggered,
                )

        # 2. Deliberate mouth-open hold detection (requires head relatively stable in yaw).
        mouth_progress = 0.0
        head_turning_fast = yaw_span >= self.yaw_span_min * 0.9
        if metrics.mar >= self.mouth_open_threshold and not head_turning_fast:
            self._mouth_last_open = now
            if not self._mouth_latched:
                if self._mouth_start is None:
                    self._mouth_start = now
                if now >= self._cooldown_until:
                    elapsed = max(0.0, now - self._mouth_start)
                    mouth_progress = min(1.0, elapsed / max(self.mouth_hold_sec, 1e-3))
                    active_hint = f"张嘴保持中 {mouth_progress * 100:.0f}%"
                    if elapsed >= self.mouth_hold_sec:
                        triggered = FACE_ACTION_SPECS["mouth_open"]
                        self._mouth_latched = True
                        self._cooldown_until = now + triggered.cooldown_sec
                        active_hint = triggered.label_zh
            else:
                mouth_progress = 1.0
                active_hint = "已触发张嘴送杯（闭嘴后可再次触发）"
        elif metrics.mar <= self.mouth_close_threshold or head_turning_fast:
            if self._mouth_start is not None and (now - self._mouth_last_open) > self.mouth_grace_sec:
                self._mouth_start = None
            if metrics.mar <= self.mouth_close_threshold:
                self._mouth_latched = False
                self._mouth_start = None
        elif self._mouth_start is not None and not self._mouth_latched:
            # Hysteresis band between close and open thresholds
            if (now - self._mouth_last_open) <= self.mouth_grace_sec and now >= self._cooldown_until:
                elapsed = max(0.0, now - self._mouth_start)
                mouth_progress = min(1.0, elapsed / max(self.mouth_hold_sec, 1e-3))
                active_hint = f"张嘴保持中 {mouth_progress * 100:.0f}%"
            else:
                self._mouth_start = None

        if shake_peaks >= 2 and triggered is None and mouth_progress == 0.0:
            active_hint = "检测到摇头动作…"
        elif nod_peaks >= 2 and triggered is None and mouth_progress == 0.0:
            active_hint = "检测到点头动作…"

        return FaceDetectorOutput(
            face_detected=True,
            metrics=metrics,
            mouth_open_progress=mouth_progress,
            yaw_delta=yaw_delta,
            pitch_delta=pitch_delta,
            active_hint=active_hint,
            triggered_spec=triggered,
        )
