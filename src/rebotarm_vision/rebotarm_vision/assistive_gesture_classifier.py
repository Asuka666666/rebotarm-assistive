"""Hand gesture classifier and hold-to-confirm tracker for assistive cup transfer.

Pure Python geometry over MediaPipe Hands 21 landmarks (pixel coordinates on a
mirrored front-camera image). No ROS dependency so it can be unit-tested offline.

Supported gestures:
  open_palm     - 5 fingers extended -> safety_stop (highest priority, fast hold)
  fist          - all fingers curled -> safety_release
  thumb_up      - thumb extended up, 4 fingers curled -> serve_to_mouth
  ok            - thumb & index tips touching, middle/ring/pinky extended -> retract_from_mouth
  victory       - index + middle extended, ring + pinky curled -> move_to_tray
  three_fingers - index + middle + ring extended, pinky curled -> home
  point_up      - index pointing up, others curled -> move_forward
  point_down    - index pointing down, others curled -> move_backward
  point_left    - index pointing left, others curled -> move_left
  point_right   - index pointing right, others curled -> move_right
  none          - neutral / ambiguous
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

# MediaPipe Hands 21-landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20


@dataclass(frozen=True)
class GestureSpec:
    name: str
    action: str
    label_zh: str
    hold_sec: float
    cooldown_sec: float


GESTURE_SPECS: dict[str, GestureSpec] = {
    "open_palm": GestureSpec("open_palm", "safety_stop", "✋ 张掌急停", hold_sec=0.50, cooldown_sec=1.5),
    "fist": GestureSpec("fist", "safety_release", "✊ 握拳解锁", hold_sec=0.85, cooldown_sec=1.8),
    "thumb_up": GestureSpec("thumb_up", "serve_to_mouth", "👍 送杯到嘴边", hold_sec=0.85, cooldown_sec=2.0),
    "ok": GestureSpec("ok", "retract_from_mouth", "👌 安全缩回", hold_sec=0.85, cooldown_sec=2.0),
    "victory": GestureSpec("victory", "move_to_tray", "✌️ 夹杯到托盘", hold_sec=0.85, cooldown_sec=2.0),
    "three_fingers": GestureSpec("three_fingers", "home", "3️⃣ 机械臂归位", hold_sec=0.85, cooldown_sec=2.0),
    "point_up": GestureSpec("point_up", "move_forward", "☝️ 向前移杯", hold_sec=0.80, cooldown_sec=1.8),
    "point_down": GestureSpec("point_down", "move_backward", "👇 向后移杯", hold_sec=0.80, cooldown_sec=1.8),
    "point_left": GestureSpec("point_left", "move_left", "👈 向左移杯", hold_sec=0.80, cooldown_sec=1.8),
    "point_right": GestureSpec("point_right", "move_right", "👉 向右移杯", hold_sec=0.80, cooldown_sec=1.8),
}

DEFAULT_GESTURE_PARAMS: dict[str, float] = {
    "ext_ratio_min": 1.48,
    "curl_ratio_max": 1.24,
    "pip_ext_margin": 1.08,
    "stop_palm_ratio_min": 1.60,
    "stop_palm_bend_max": 28.0,
    "stop_palm_upright_min": 1.10,
    "ok_pinch_max": 0.48,
    "thumb_ext_index_min": 0.52,
    "thumb_ext_pinky_min": 0.95,
    "thumb_up_vy_max": -0.58,
    "thumb_up_tip_margin": 0.20,
    "point_axis_min": 0.62,
}


def _dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def hand_scale(lm: Sequence[Sequence[float]]) -> float:
    """Palm reference length (wrist to middle MCP) for scale-invariant thresholds."""
    return max(_dist(lm[WRIST], lm[MIDDLE_MCP]), 1e-6)


def _pip_bend_deg(lm: Sequence[Sequence[float]], mcp: int, pip: int, tip: int) -> float:
    """Return bend angle in degrees at PIP joint (0 deg = fully straight, >60 deg = curled)."""
    v1x = float(lm[mcp][0]) - float(lm[pip][0])
    v1y = float(lm[mcp][1]) - float(lm[pip][1])
    v2x = float(lm[tip][0]) - float(lm[pip][0])
    v2y = float(lm[tip][1]) - float(lm[pip][1])
    n1 = max(math.hypot(v1x, v1y), 1e-6)
    n2 = max(math.hypot(v2x, v2y), 1e-6)
    cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
    return 180.0 - math.degrees(math.acos(cos_a))


def _finger_state(
    lm: Sequence[Sequence[float]],
    mcp: int,
    pip: int,
    tip: int,
    p: dict[str, float],
) -> str:
    """Return 'extended', 'curled', or 'mid' for one of the four non-thumb fingers."""
    s = hand_scale(lm)
    d_mcp = max(_dist(lm[mcp], lm[WRIST]), 1e-6)
    d_pip = _dist(lm[pip], lm[WRIST])
    d_tip = _dist(lm[tip], lm[WRIST])
    ratio = d_tip / d_mcp
    tip_to_mcp = _dist(lm[tip], lm[mcp]) / s
    bend = _pip_bend_deg(lm, mcp, pip, tip)

    if (ratio >= p["ext_ratio_min"] and d_tip >= d_pip * p["pip_ext_margin"]) or (
        bend <= 32.0 and tip_to_mcp >= 0.78
    ):
        return "extended"
    if ratio <= p["curl_ratio_max"] or d_tip <= d_pip * 1.02:
        return "curled"
    return "mid"


def _thumb_extended(lm: Sequence[Sequence[float]], p: dict[str, float]) -> bool:
    s = hand_scale(lm)
    d_tip_idx = _dist(lm[THUMB_TIP], lm[INDEX_MCP]) / s
    d_tip_pinky = _dist(lm[THUMB_TIP], lm[PINKY_MCP]) / s
    d_ip_pinky = _dist(lm[THUMB_IP], lm[PINKY_MCP]) / s
    d_tip_mcp = _dist(lm[THUMB_TIP], lm[THUMB_MCP]) / s
    return (
        d_tip_mcp >= 0.42
        and d_tip_idx >= p["thumb_ext_index_min"]
        and (d_tip_pinky >= p["thumb_ext_pinky_min"] or d_tip_pinky > d_ip_pinky * 1.08)
    )


def _is_stop_palm(lm: Sequence[Sequence[float]], p: dict[str, float]) -> bool:
    """Require an upright, clearly straightened 5-finger palm to avoid relaxed hand-transition false stops."""
    s = hand_scale(lm)
    # Palm must be raised upright (middle fingertip clearly above wrist in image coords).
    if (float(lm[WRIST][1]) - float(lm[MIDDLE_TIP][1])) < p["stop_palm_upright_min"] * s:
        return False
    for mcp, pip, tip in (
        (INDEX_MCP, INDEX_PIP, INDEX_TIP),
        (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
        (RING_MCP, RING_PIP, RING_TIP),
        (PINKY_MCP, PINKY_PIP, PINKY_TIP),
    ):
        d_mcp = max(_dist(lm[mcp], lm[WRIST]), 1e-6)
        if (_dist(lm[tip], lm[WRIST]) / d_mcp) < p["stop_palm_ratio_min"]:
            return False
        if _pip_bend_deg(lm, mcp, pip, tip) > p["stop_palm_bend_max"]:
            return False
    return _thumb_extended(lm, p)


def _is_thumb_up(lm: Sequence[Sequence[float]], p: dict[str, float]) -> bool:
    s = hand_scale(lm)
    vx = float(lm[THUMB_TIP][0]) - float(lm[THUMB_MCP][0])
    vy = float(lm[THUMB_TIP][1]) - float(lm[THUMB_MCP][1])
    norm = max(math.hypot(vx, vy), 1e-6)
    # Image coordinates: Y points downward, so upward thumb has strongly negative vy/norm.
    if (vy / norm) > p["thumb_up_vy_max"]:
        return False
    if (norm / s) < 0.45:
        return False
    # Thumb tip should clearly sit above the thumb IP and index MCP.
    tip_y = float(lm[THUMB_TIP][1])
    if tip_y >= float(lm[THUMB_IP][1]) - 0.05 * s:
        return False
    if tip_y >= float(lm[INDEX_MCP][1]) - p["thumb_up_tip_margin"] * s:
        return False
    return _dist(lm[THUMB_TIP], lm[INDEX_MCP]) / s >= p["thumb_ext_index_min"]


def _pointing_direction(lm: Sequence[Sequence[float]], p: dict[str, float]) -> str:
    """Classify the direction of an extended index finger on a mirrored image."""
    vx = float(lm[INDEX_TIP][0]) - float(lm[INDEX_MCP][0])
    vy = float(lm[INDEX_TIP][1]) - float(lm[INDEX_MCP][1])
    norm = max(math.hypot(vx, vy), 1e-6)
    ux, uy = vx / norm, vy / norm
    axis_min = p["point_axis_min"]
    if abs(uy) >= abs(ux):
        if uy <= -axis_min:
            return "point_up"
        if uy >= axis_min:
            return "point_down"
    else:
        if ux <= -axis_min:
            return "point_left"
        if ux >= axis_min:
            return "point_right"
    return "none"


def classify_single_hand(
    lm: Sequence[Sequence[float]],
    params: dict[str, float] | None = None,
) -> str:
    """Classify a single hand's 21 pixel landmarks into an assistive gesture label."""
    if len(lm) < 21:
        return "none"
    p = {**DEFAULT_GESTURE_PARAMS, **(params or {})}
    s = hand_scale(lm)

    index_s = _finger_state(lm, INDEX_MCP, INDEX_PIP, INDEX_TIP, p)
    middle_s = _finger_state(lm, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP, p)
    ring_s = _finger_state(lm, RING_MCP, RING_PIP, RING_TIP, p)
    pinky_s = _finger_state(lm, PINKY_MCP, PINKY_PIP, PINKY_TIP, p)
    thumb_ext = _thumb_extended(lm, p)
    pinch_dist = _dist(lm[THUMB_TIP], lm[INDEX_TIP]) / s

    # 1. OK gesture: thumb tip and index tip form a ring while middle, ring, pinky are extended.
    if (
        pinch_dist <= p["ok_pinch_max"]
        and middle_s == "extended"
        and ring_s == "extended"
        and pinky_s == "extended"
    ):
        return "ok"

    # 2. Open palm (emergency stop): upright palm with all 4 fingers clearly straight + thumb extended.
    if (
        index_s == "extended"
        and middle_s == "extended"
        and ring_s == "extended"
        and pinky_s == "extended"
        and _is_stop_palm(lm, p)
    ):
        return "open_palm"

    # 3. Three fingers (home): index + middle + ring extended, pinky curled, not pinching OK.
    if (
        index_s == "extended"
        and middle_s == "extended"
        and ring_s == "extended"
        and pinky_s == "curled"
        and pinch_dist > p["ok_pinch_max"]
    ):
        return "three_fingers"

    # 4. Victory / peace (move to tray): index + middle extended, ring + pinky curled.
    if (
        index_s == "extended"
        and middle_s == "extended"
        and ring_s == "curled"
        and pinky_s == "curled"
    ):
        return "victory"

    # 5. Single index finger pointing (4-way directional cup movement).
    if (
        index_s == "extended"
        and middle_s == "curled"
        and ring_s == "curled"
        and pinky_s == "curled"
    ):
        return _pointing_direction(lm, p)

    # 6. All four fingers curled: distinguish thumb_up vs fist.
    if (
        index_s == "curled"
        and middle_s == "curled"
        and ring_s == "curled"
        and pinky_s == "curled"
    ):
        if _is_thumb_up(lm, p):
            return "thumb_up"
        if not thumb_ext:
            return "fist"
        # Thumb pointing sideways while fingers are curled: avoid confusing with fist or thumb_up.
        return "none"

    return "none"


def classify_assistive_gesture(
    hands: Sequence[Sequence[Sequence[float]]],
    params: dict[str, float] | None = None,
) -> str:
    """Classify 0..2 hands. Safety-first: any open palm in a 2-hand view still triggers stop."""
    if not hands:
        return "none"
    if len(hands) == 1:
        return classify_single_hand(hands[0], params)
    labels = [classify_single_hand(h, params) for h in hands]
    if "open_palm" in labels:
        return "open_palm"
    return "none"


@dataclass
class GestureTrackerOutput:
    raw_gesture: str
    active_gesture: str
    progress: float
    triggered_spec: GestureSpec | None


class GestureHoldTracker:
    """Hold-to-confirm and edge-triggered debouncer for assistive hand gestures."""

    def __init__(self, grace_sec: float = 0.18, hold_scale: float = 1.0):
        self.grace_sec = max(0.0, float(grace_sec))
        self.hold_scale = max(0.2, float(hold_scale))
        self._candidate: str = "none"
        self._start_time: float = 0.0
        self._last_seen_time: float = 0.0
        self._latched_gesture: str = ""
        self._cooldown_until: float = 0.0

    def reset(self):
        self._candidate = "none"
        self._start_time = 0.0
        self._last_seen_time = 0.0
        self._latched_gesture = ""
        self._cooldown_until = 0.0

    def update(self, raw_gesture: str, now: float) -> GestureTrackerOutput:
        spec = GESTURE_SPECS.get(raw_gesture)
        if spec is None:
            # Allow brief single-frame detection dropouts without resetting hold progress.
            if self._candidate != "none" and (now - self._last_seen_time) <= self.grace_sec:
                cand_spec = GESTURE_SPECS[self._candidate]
                hold_req = cand_spec.hold_sec * (1.0 if self._candidate == "open_palm" else self.hold_scale)
                prog = min(1.0, max(0.0, (now - self._start_time) / max(hold_req, 1e-3)))
                return GestureTrackerOutput("none", self._candidate, prog, None)
            self._candidate = "none"
            self._latched_gesture = ""
            return GestureTrackerOutput("none", "none", 0.0, None)

        # Switching to a different gesture clears any prior latch.
        if raw_gesture != self._candidate:
            self._candidate = raw_gesture
            self._start_time = now
            self._last_seen_time = now
            if raw_gesture != self._latched_gesture:
                self._latched_gesture = ""
            return GestureTrackerOutput(raw_gesture, raw_gesture, 0.0, None)

        self._last_seen_time = now

        # Already fired for this hold — wait for user to release or change gesture.
        if self._latched_gesture == raw_gesture:
            return GestureTrackerOutput(raw_gesture, raw_gesture, 1.0, None)

        # Emergency stop ignores normal cooldown (only respects its own short cooldown).
        if raw_gesture != "open_palm" and now < self._cooldown_until:
            return GestureTrackerOutput(raw_gesture, raw_gesture, 0.0, None)

        hold_req = spec.hold_sec * (1.0 if raw_gesture == "open_palm" else self.hold_scale)
        elapsed = max(0.0, now - self._start_time)
        progress = min(1.0, elapsed / max(hold_req, 1e-3))

        if elapsed >= hold_req:
            self._latched_gesture = raw_gesture
            self._cooldown_until = now + spec.cooldown_sec
            return GestureTrackerOutput(raw_gesture, raw_gesture, 1.0, spec)

        return GestureTrackerOutput(raw_gesture, raw_gesture, progress, None)
