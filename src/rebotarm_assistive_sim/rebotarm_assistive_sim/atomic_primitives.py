"""Pure geometry and safety bounds helpers for atomic robot motion primitives."""
from __future__ import annotations

import math
from typing import Iterable, Sequence

from .physics import CUP_RIM_RADIUS, TABLE_HALF, TABLE_XY


# Perspective B (user seated across from robot base):
#   top/forward = closer to arm base (-X), bottom/backward = closer to user (+X)
#   left = user's left (-Y), right = user's right (+Y)
TABLE_REGION_COORDS_M: dict[str, tuple[float, float]] = {
    "top_left": (0.18, -0.16),
    "top_center": (0.18, 0.00),
    "top_right": (0.18, 0.16),
    "center_left": (0.27, -0.16),
    "center": (0.27, 0.00),
    "center_right": (0.27, 0.16),
    "bottom_left": (0.36, -0.16),
    "bottom_center": (0.36, 0.00),
    "bottom_right": (0.36, 0.16),
}

MIN_BASE_CLEARANCE_M = 0.145
MIN_CUP_SEPARATION_M = CUP_RIM_RADIUS * 2.0 + 0.065  # >= 14.0 cm center-to-center clearance
MIN_RADIAL_CORRIDOR_M = 0.100  # >= 10.0 cm clearance from base->cup radial approach rays
MIN_AIR_BASE_CLEARANCE_M = 0.12
MIN_AIR_Z_M = 0.08  # keep cup bottom above tabletop; actual reach enforced by IK + MoveIt 2


def _point_to_segment_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    """Euclidean distance from point P to line segment AB."""
    vx, vy = bx - ax, by - ay
    seg_len_sq = vx * vx + vy * vy
    if seg_len_sq <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / seg_len_sq))
    proj_x, proj_y = ax + t * vx, ay + t * vy
    return math.hypot(px - proj_x, py - proj_y)


def clamp_table_xy(x: float, y: float, *, min_radius: float = MIN_BASE_CLEARANCE_M) -> tuple[float, float]:
    """Clamp a tabletop XY point inside safe table bounds and base clearance."""
    margin = CUP_RIM_RADIUS + 0.008
    min_x = TABLE_XY[0] - TABLE_HALF[0] + margin
    max_x = TABLE_XY[0] + TABLE_HALF[0] - margin
    min_y = TABLE_XY[1] - TABLE_HALF[1] + margin
    max_y = TABLE_XY[1] + TABLE_HALF[1] - margin
    nx = max(min_x, min(max_x, float(x)))
    ny = max(min_y, min(max_y, float(y)))
    r = math.hypot(nx, ny)
    if r < min_radius:
        if r < 1e-6:
            nx, ny = max(min_x, min_radius), 0.0
        else:
            scale = min_radius / r
            nx = max(min_x, min(max_x, nx * scale))
            ny = max(min_y, min(max_y, ny * scale))
    return round(nx, 4), round(ny, 4)


def validate_air_xyz(x: float, y: float, z: float) -> tuple[float, float, float]:
    """Basic physical sanity check for mid-air targets; actual reach is validated by IK + MoveIt 2."""
    fx, fy, fz = float(x), float(y), float(z)
    if not all(math.isfinite(v) for v in (fx, fy, fz)):
        raise ValueError("空中目标坐标必须为有限数值")
    if fz < MIN_AIR_Z_M:
        raise ValueError(f"空中目标高度过低（末端 Z={fz * 100:.1f} cm < {MIN_AIR_Z_M * 100:.0f} cm），会撞到桌面")
    if math.hypot(fx, fy) < MIN_AIR_BASE_CLEARANCE_M:
        raise ValueError(f"空中目标距机械臂底座过近（至少 {MIN_AIR_BASE_CLEARANCE_M * 100:.0f} cm）")
    return round(fx, 4), round(fy, 4), round(fz, 4)


def find_free_table_spot(
    occupied_xys: Iterable[Sequence[float]],
    *,
    preferred_xy: Sequence[float] | None = None,
    min_separation_m: float = MIN_CUP_SEPARATION_M,
    min_corridor_m: float = MIN_RADIAL_CORRIDOR_M,
) -> tuple[float, float]:
    """Find a collision-free, reachable tabletop holding spot clear of all radial approach rays."""
    obstacles = [(float(p[0]), float(p[1])) for p in occupied_xys if p is not None and len(p) >= 2]
    candidates: list[tuple[float, float]] = []
    if preferred_xy is not None and len(preferred_xy) >= 2:
        candidates.append(clamp_table_xy(float(preferred_xy[0]), float(preferred_xy[1])))
    for gx in (0.18, 0.21, 0.24, 0.27, 0.30, 0.33, 0.36, 0.39):
        for gy in (-0.22, -0.18, -0.14, -0.10, -0.05, 0.0, 0.05, 0.10, 0.14, 0.18, 0.22):
            candidates.append((gx, gy))

    def _search(req_corridor: float) -> tuple[float, float] | None:
        best_spot: tuple[float, float] | None = None
        best_score = -1.0
        for cx, cy in candidates:
            rx, ry = clamp_table_xy(cx, cy)
            r = math.hypot(rx, ry)
            if not (0.20 <= r <= 0.40):
                continue
            if not obstacles:
                return rx, ry
            min_pt_dist = min(math.hypot(rx - ox, ry - oy) for ox, oy in obstacles)
            if min_pt_dist < min_separation_m:
                continue
            # Ensure candidate neither blocks any obstacle's radial approach ray O->obs
            # nor gets blocked by any obstacle on its own radial approach ray O->candidate.
            min_ray_dist = min(
                min(
                    _point_to_segment_dist(rx, ry, 0.0, 0.0, ox, oy),
                    _point_to_segment_dist(ox, oy, 0.0, 0.0, rx, ry),
                )
                for ox, oy in obstacles
            )
            if min_ray_dist < req_corridor:
                continue
            # Score prioritizes generous radial corridor clearance + comfortable arm reach (~28-32 cm).
            reach_penalty = abs(r - 0.30) * 0.35
            score = min_ray_dist * 1.4 + min_pt_dist * 0.5 - reach_penalty
            if score > best_score:
                best_score = score
                best_spot = (rx, ry)
        return best_spot

    spot = _search(min_corridor_m) or _search(0.080) or _search(0.0)
    if spot is None:
        raise RuntimeError("桌面未找到安全无碰撞的临时中转空位")
    return spot
