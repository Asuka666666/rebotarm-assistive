"""Freeze same-frame cup displacements before the arm occludes the overhead camera."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from .physics import CUP_HEIGHT

WINDOW_NS = 500_000_000
AIM_GOAL_M = .010
FOUR_TAG_MAX_SPREAD_M = .005


def stamp_ns(payload):
    stamp = payload["stamp"]
    return int(stamp["sec"]) * 1_000_000_000 + int(stamp["nanosec"])


def read_pair(payload, now_ns, *, window_ns=WINDOW_NS):
    records = payload["detections"]
    if not (0 <= now_ns - stamp_ns(payload) <= window_ns and payload["pair_ready"] is True
            and payload["aruco_pose"]["live"] is True and len(records) == 2):
        raise ValueError("Waiting for a fresh cup pair")
    cups = {r["cup_id"]: r["base_xyz_m"] for r in records if r["base_frame"] == "base_link"}
    xyz = np.array([cups["A"], cups["B"]], dtype=float)
    if xyz.shape != (2, 3) or not np.isfinite(xyz).all() or not np.allclose(xyz[:, 2], CUP_HEIGHT):
        raise ValueError("Cup geometry mismatch")
    return xyz[:, :2]


def _center(xy):
    point = np.asarray(xy, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError("Expected a finite base_link cup center in metres")
    return point


@dataclass(frozen=True)
class PourTarget:
    source: np.ndarray
    receiver: np.ndarray
    needs_receiver_check: bool


@dataclass(frozen=True)
class PairSnapshot:
    centers: np.ndarray
    ab: np.ndarray
    spread_m: float
    sensitivity_m: float | None
    marker_count: int = 0

    @classmethod
    def from_frames(cls, frames, sensitivity_m=None, *, marker_count=0):
        xy = np.asarray(frames, dtype=float)
        if xy.ndim != 3 or xy.shape[1:] != (2, 2) or not len(xy) or not np.isfinite(xy).all():
            raise ValueError("Invalid A/B positions")
        # Difference first. The median of two independent tracks loses common-mode cancellation.
        offsets = xy[:, 1] - xy[:, 0]
        ab = np.median(offsets, axis=0)
        spread = float(np.max(np.linalg.norm(offsets - ab, axis=1)))
        return cls(np.median(xy, axis=0), ab, spread, sensitivity_m, int(marker_count))

    def four_tag_ready(self, max_spread_m=FOUR_TAG_MAX_SPREAD_M):
        """Return True when every frame in the window saw all 4 ArUco tags with tight relative spread."""
        return self.marker_count >= 4 and self.spread_m <= float(max_spread_m)

    def resolve(self, action, *, refined_source_xy=None, verified_receiver_xy=None):
        """Only pass physical rim centers from this snapshot, never compensated TCP commands."""
        if action not in ("AB", "BA"):
            raise ValueError("Expected AB or BA")
        source = self.centers[0 if action == "AB" else 1] if refined_source_xy is None else _center(refined_source_xy)
        if verified_receiver_xy is not None:
            return PourTarget(source, _center(verified_receiver_xy), False)
        receiver = source + (self.ab if action == "AB" else -self.ab)
        check = (self.sensitivity_m is None or not np.isfinite(self.sensitivity_m)
                 or self.sensitivity_m < 0 or self.sensitivity_m + self.spread_m > AIM_GOAL_M)
        return PourTarget(source, receiver, check)


class PairWindow:
    def __init__(self, *, window_ns=WINDOW_NS):
        self.window_ns = int(window_ns)
        self.frames = deque()
        self.generation = None

    def _expire(self, now_ns):
        while self.frames and now_ns - self.frames[0][0] > self.window_ns:
            self.frames.popleft()

    def observe(self, payload, now_ns):
        try:
            xy = read_pair(payload, now_ns, window_ns=self.window_ns)
            generation = payload["pair_generation"]
            if type(generation) is not int or generation <= 0:
                raise ValueError("Invalid pair generation")
            stamp = stamp_ns(payload)
            sensitivity = payload.get("relative_sensitivity_m")
            if sensitivity is not None and (not np.isfinite(float(sensitivity)) or float(sensitivity) < 0):
                raise ValueError("Invalid calibration sensitivity")
            marker_ids = payload["aruco_pose"].get("marker_ids", ())
            marker_count = len({int(mid) for mid in marker_ids}) if isinstance(marker_ids, (list, tuple)) else 0
        except (ValueError, TypeError, KeyError, OverflowError):
            self.frames.clear()
            return
        if self.frames and stamp <= self.frames[-1][0]:
            return
        if generation != self.generation:
            self.frames.clear()
            self.generation = generation
        self._expire(now_ns)
        self.frames.append((stamp, xy, None if sensitivity is None else float(sensitivity), marker_count))

    def snapshot(self, now_ns, *, after_ns=None):
        self._expire(now_ns)
        valid = [item for item in self.frames if after_ns is None or item[0] > after_ns]
        if len(valid) < 3 or valid[-1][0] > now_ns:
            raise ValueError("Waiting for three fresh observations of the same pair")
        _, frames, sensitivity, counts = zip(*valid)
        return PairSnapshot.from_frames(
            frames,
            None if None in sensitivity else max(sensitivity),
            marker_count=min(counts),
        )
