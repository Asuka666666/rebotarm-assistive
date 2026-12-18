"""Two free cups and a simulated arm. No robot control interfaces."""

from dataclasses import dataclass
import math

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .pour_target import AIM_GOAL_M
from .physics import (ARM_JOINTS, CLOSED, CUP_HEIGHT, CUP_RIM_RADIUS, GRASP_HEIGHT,
                      OPEN, TABLE_HALF, TABLE_XY, CupTransfer, Phase)

DEFAULT_ARUCO_MARKERS = ((0.0, -0.25), (0.0, 0.25), (0.45, -0.25), (0.45, 0.25))
ARUCO_KEEP_OUT_M = 0.090
MIN_RELOCATE_RADIUS_M = 0.160
MIN_POUR_RADIUS_M = 0.270
SIDE_PUSH_BACKOFF_M = 0.055
MIN_POUR_SPACING_M = 0.135
COLLINEAR_CLEARANCE_M = 0.115
RELOCATE_MIN_SPACING_M = 0.165
RELOCATE_MIN_PERP_M = 0.135
RELOCATE_TRANSIT_CLEARANCE_M = 2.0 * CUP_RIM_RADIUS + 0.025  # 10.0 cm horizontal clearance from stationary cup
_RELOCATE_PITCHES_SIDE_FIRST = (25.0, 35.0, 45.0, 55.0, 65.0, 70.0)
_RELOCATE_PITCHES_STEEP_FIRST = (45.0, 55.0, 65.0, 70.0, 35.0, 25.0)


@dataclass(frozen=True)
class RelocationMove:
    """Single pre-pour cup adjustment move."""
    role: str  # "source" or "receiver"
    from_xy: tuple[float, float]
    to_xy: tuple[float, float]
    pitch_deg: float
    reason: str


@dataclass(frozen=True)
class PourLayoutPlan:
    """Assessment of a two-cup layout and any relocation moves needed before pouring."""
    ready: bool
    moves: tuple[RelocationMove, ...]
    final_source: tuple[float, float]
    final_receiver: tuple[float, float]
    summary: str


def pour_geometry(source, receiver, radial_offset=0.):
    """Return the world pivot, tilt axis and upright TCP-to-lip vector."""
    yaw = math.atan2(receiver[1], receiver[0])
    side = 1 if source[0] * receiver[1] >= source[1] * receiver[0] else -1
    radial = np.array([math.cos(yaw), math.sin(yaw), 0.])
    direction = side * np.array([-math.sin(yaw), math.cos(yaw), 0.])
    lip = direction * CUP_RIM_RADIUS + [0, 0, CUP_HEIGHT - GRASP_HEIGHT] - radial * radial_offset
    return np.r_[receiver, CUP_HEIGHT + 0.130], np.cross([0, 0, 1], direction), lip


def tilt_poses(pivot, axis, lip, upright, degrees=95.):
    for angle in np.linspace(0, math.radians(degrees), 49):
        rot = Rotation.from_rotvec(axis * angle).as_matrix()
        yield pivot - rot @ lip, rot @ upright


def low_pour_geometry(source, receiver, radial_offset=0., *, pour_radial_offset=0.,
                      lip_clearance=0.055, lip_setback=0.015, pre_side_gap=0.098, side=None):
    """Low-height side-approach pouring geometry.

    Approaches upright on the source side of the receiver (pre_side_gap center-to-center)
    at only lip_clearance above the receiver rim, then advances the pouring lip to
    lip_setback behind receiver center during the first 42 deg of tilt so the falling
    water stream lands near dead center with minimal height and sag error.
    """
    yaw = math.atan2(receiver[1], receiver[0])
    if side is None:
        side = 1 if source[0] * receiver[1] >= source[1] * receiver[0] else -1
    else:
        side = 1 if int(side) >= 0 else -1
    radial = np.array([math.cos(yaw), math.sin(yaw), 0.])
    direction = side * np.array([-math.sin(yaw), math.cos(yaw), 0.])
    axis = np.cross([0, 0, 1], direction)
    lip = direction * CUP_RIM_RADIUS + [0, 0, CUP_HEIGHT - GRASP_HEIGHT] - radial * radial_offset
    base_pivot = np.r_[receiver, CUP_HEIGHT + float(lip_clearance)] + radial * float(pour_radial_offset)
    pivot_start = base_pivot - direction * (float(pre_side_gap) - CUP_RIM_RADIUS)
    pivot_end = base_pivot - direction * float(lip_setback)
    return pivot_start, pivot_end, axis, lip


def low_tilt_poses(pivot_start, pivot_end, axis, lip, upright, degrees=95., approach_deg=42.):
    for deg in np.linspace(0., float(degrees), 49):
        u = min(1., deg / float(approach_deg))
        blend = 0.5 - 0.5 * math.cos(math.pi * u)
        pivot = pivot_start + blend * (pivot_end - pivot_start)
        rot = Rotation.from_rotvec(axis * math.radians(deg)).as_matrix()
        yield pivot - rot @ lip, rot @ upright


class PourPreview(CupTransfer):
    """Start above the source and return to that pose after a dry pour."""

    def __init__(self, urdf, source, receiver):
        super().__init__(urdf, source, receiver, target=source, local_plan=False,
                         place_on_tray=False, moveit_home=True, receiver_xy=receiver)
        self.phases = self._pour_path(25.)
        self.reset()

    def reset(self):
        super().reset()
        self.peak_angle = 0.
        self.max_lip_error = 0.
        self.max_lip_xy_error = 0.
        self.max_receiver_shift = 0.

    def step(self):
        if self.result:
            return
        super().step()
        if self.result and self.result.startswith("Failed"):
            return
        receiver = self.data.body("receiver")
        cup = self.data.body("cup")
        shift = np.linalg.norm(receiver.xpos[:2] - self.receiver_xy)
        self.max_receiver_shift = max(self.max_receiver_shift, float(shift))
        normal = cup.xmat.reshape(3, 3)[:, 2]
        angle = math.degrees(math.acos(np.clip(normal[2], -1., 1.)))
        self.peak_angle = max(self.peak_angle, angle)
        if shift > 0.003 or receiver.xmat[8] < 0.999:
            self.result = "Failed: receiver moved"
            return
        if self.phase in ("Carry", "Return") and angle > 4.:
            self.result = "Failed: cup not upright during transport"
            return
        if self.phase in ("Tilt", "Hold", "Upright") and angle > 45.:
            # Measure the lowest actual rim point from the free cup, not commanded FK.
            downhill = normal[2] * normal - np.array([0., 0., 1.])
            lip = cup.xpos + CUP_HEIGHT * normal + CUP_RIM_RADIUS * downhill / np.linalg.norm(downhill)
            error = np.linalg.norm(lip - self.pivot)
            self.max_lip_error = max(self.max_lip_error, float(error))
            center = receiver.xpos + CUP_HEIGHT * receiver.xmat.reshape(3, 3)[:, 2]
            xy_error = float(np.linalg.norm(lip[:2] - center[:2]))
            self.max_lip_xy_error = max(self.max_lip_xy_error, xy_error)
            if error > 0.015 or xy_error > AIM_GOAL_M:
                self.result = "Failed: pouring lip off target"
                return
        if self.result:
            if self.peak_angle < 90. or np.linalg.norm(cup.xpos[:2] - self.pick) > 0.010:
                self.result = "Failed: incomplete tilt or return"
            else:
                self.result = "Success: dry pour complete"

    def _pour_path(self, pitch):
        data = mujoco.MjData(self.model)
        limits = np.array([self.model.joint(j).range for j in ARM_JOINTS])
        ya, yb = (math.atan2(y, x) for x, y in (self.pick, self.receiver_xy))
        q = np.array([ya, -0.85, -1., .35, 0., 0.])

        def radial(yaw):
            return Rotation.from_euler("ZY", [yaw, math.radians(pitch)]).as_matrix()

        def solve(pos, rotation):
            nonlocal q
            q = self._solve(pos, rotation, q, data, limits)
            return q

        # Move the tool around the pouring lip, with the lip fixed over the receiver.
        self.pivot, axis, lip = pour_geometry(self.pick, self.receiver_xy)
        pick = np.r_[self.pick, GRASP_HEIGHT]
        high = np.r_[self.pick, self.pivot[2] - lip[2]]
        approach = np.array([solve(p, radial(ya)) for p in np.linspace(high, pick, 18)])
        carry = np.array([solve(high + t * (self.pivot - lip - high), radial(ya + t * (yb - ya)))
                          for t in np.linspace(0, 1, 29)])
        pour = np.array([solve(p, r) for p, r in tilt_poses(self.pivot, axis, lip, radial(yb))])
        return (
            Phase("Ready", .5, approach[:1], OPEN, OPEN),
            Phase("Approach", 1.7, approach, OPEN, OPEN),
            Phase("Grasp", .8, approach[-1:], OPEN, CLOSED),
            Phase("Lift", 1.8, approach[::-1], CLOSED, CLOSED),
            Phase("Carry", 2.6, carry, CLOSED, CLOSED),
            Phase("Tilt", 3.2, pour, CLOSED, CLOSED),
            Phase("Hold", .6, pour[-1:], CLOSED, CLOSED),
            Phase("Upright", 3.2, pour[::-1], CLOSED, CLOSED),
            Phase("Return", 2.6, carry[::-1], CLOSED, CLOSED),
            Phase("Lower", 1.8, approach, CLOSED, CLOSED),
            Phase("Release", .8, approach[-1:], CLOSED, OPEN),
            Phase("Retreat", 1.7, approach[::-1], OPEN, OPEN),
            Phase("Settle", .5, approach[:1], OPEN, OPEN),
        )


def plan_relative_pour(planner, urdf, pair, action, start, orientation, *,
                       refined_source_xy, verified_receiver_xy=None,
                       require_receiver_check=True, **grasp_options):
    """Planning only. Both visual centers must refer to the frozen pair before pickup."""
    if refined_source_xy is None:
        raise ValueError("Missing refined source center")
    target = pair.resolve(action, refined_source_xy=refined_source_xy,
                          verified_receiver_xy=verified_receiver_xy)
    if require_receiver_check and target.needs_receiver_check:
        raise ValueError(f"Verify cup {action[1]} center before planning")
    if not require_receiver_check and verified_receiver_xy is None and not pair.four_tag_ready():
        raise ValueError(f"Four live ArUco markers and tight relative spread required to infer cup {action[1]}")
    sim = CupTransfer(urdf, target.source, target.receiver, target=target.source, local_plan=False,
                      place_on_tray=False, moveit_home=True, receiver_xy=target.receiver)
    return planner.plan_from_pregrasp(
        sim, start, orientation, preview_pour=True, place_on_tray=False,
        place_center_xy=target.source, **grasp_options,
    )


def _radial_ori(xy, pitch_deg):
    yaw = math.atan2(float(xy[1]), float(xy[0]))
    return yaw, Rotation.from_euler("ZY", [yaw, math.radians(float(pitch_deg))]).as_matrix()


def _shift_radial_xy(xy, offset_m):
    x, y = float(xy[0]), float(xy[1])
    r = math.hypot(x, y)
    if r < 1e-6 or abs(offset_m) < 1e-6:
        return (x, y)
    s = (r + float(offset_m)) / r
    return (x * s, y * s)


def _eff_radial(user_offset_m, pitch_deg, auto_compensate):
    pitch = float(pitch_deg)
    auto = 0.022 * min(1.0, (pitch - 25.0) / 20.0) if (auto_compensate and pitch > 25.0) else 0.0
    return float(user_offset_m) + auto


def _eff_z(base_z_m, radius_m, pitch_deg, auto_compensate):
    base = float(base_z_m)
    if base <= 0.0 or not auto_compensate:
        return base
    r = max(0.10, float(radius_m))
    sag_scale = max(0.50, min(1.20, 0.44 + 0.56 * (r / 0.40) ** 2))
    pitch_drop = 0.008 * min(1.0, (float(pitch_deg) - 25.0) / 20.0) if float(pitch_deg) > 25.0 else 0.0
    return max(0.015, base * sag_scale - pitch_drop)


def _point_to_segment_dist(point, seg_a, seg_b):
    p = np.asarray(point, dtype=float)
    a = np.asarray(seg_a, dtype=float)
    b = np.asarray(seg_b, dtype=float)
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def is_collinear_blocked(cup_a, cup_b, *, clearance_m=COLLINEAR_CLEARANCE_M, min_radial_sep_m=0.025):
    """Return True when one cup sits radially in front of the other along the base's line of sight."""
    a = np.asarray(cup_a, dtype=float)
    b = np.asarray(cup_b, dtype=float)
    ra, rb = float(np.hypot(a[0], a[1])), float(np.hypot(b[0], b[1]))
    near, far, r_near, r_far = (a, b, ra, rb) if ra <= rb else (b, a, rb, ra)
    if r_far < 1e-6 or (r_far - r_near) < float(min_radial_sep_m):
        return False
    # Project near cup onto the ray from base (0, 0) through far cup.
    proj = float(np.dot(near, far) / r_far)
    if proj <= 0.0:
        return False
    perp = abs(float(near[0] * far[1] - near[1] * far[0])) / r_far
    return perp < float(clearance_m)


def front_cup_role(source_xy, receiver_xy):
    """Return 'source' if the source cup is closer to the robot base, else 'receiver'."""
    r_src = math.hypot(float(source_xy[0]), float(source_xy[1]))
    r_dst = math.hypot(float(receiver_xy[0]), float(receiver_xy[1]))
    return "source" if r_src <= r_dst else "receiver"


def match_relocated_pair(pair_snapshot, expected_source, expected_receiver, *,
                         moved_role, stationary_tol_m=0.035, moved_tol_m=0.055):
    """Identify the physical source and receiver after relocation regardless of A/B re-labeling.

    Returns (matched_source_xy, matched_receiver_xy, effective_direction) where
    effective_direction is 'AB' if matched_source is centers[0] else 'BA'.
    """
    centers = np.asarray(pair_snapshot.centers, dtype=float)
    if centers.shape != (2, 2) or not np.isfinite(centers).all():
        raise RuntimeError("重新识别的双杯坐标无效")
    exp_src = np.asarray(expected_source, dtype=float)
    exp_dst = np.asarray(expected_receiver, dtype=float)
    cost_ab = float(np.sum((centers[0] - exp_src) ** 2) + np.sum((centers[1] - exp_dst) ** 2))
    cost_ba = float(np.sum((centers[1] - exp_src) ** 2) + np.sum((centers[0] - exp_dst) ** 2))
    if cost_ab <= cost_ba:
        src_xy, dst_xy, direction = centers[0], centers[1], "AB"
    else:
        src_xy, dst_xy, direction = centers[1], centers[0], "BA"
    src_err = float(np.linalg.norm(src_xy - exp_src))
    dst_err = float(np.linalg.norm(dst_xy - exp_dst))
    src_lim = float(moved_tol_m if moved_role == "source" else stationary_tol_m)
    dst_lim = float(moved_tol_m if moved_role == "receiver" else stationary_tol_m)
    if src_err > src_lim or dst_err > dst_lim:
        raise RuntimeError(
            f"调整杯位后顶视复核位置偏差过大（源杯偏差 {src_err * 1000:.1f} mm，目标杯偏差 {dst_err * 1000:.1f} mm），已停止倒水"
        )
    return (float(src_xy[0]), float(src_xy[1])), (float(dst_xy[0]), float(dst_xy[1])), direction


def _on_table(xy, margin=CUP_RIM_RADIUS):
    arr = np.asarray(xy, dtype=float)
    return bool(arr.shape == (2,) and np.isfinite(arr).all()
                and np.all(np.abs(arr - np.asarray(TABLE_XY)) + float(margin) <= np.asarray(TABLE_HALF)))


def _clear_of_aruco(xy, markers, keep_out_m=ARUCO_KEEP_OUT_M):
    if not markers:
        return True
    p = np.asarray(xy, dtype=float)
    for m in markers:
        if float(np.linalg.norm(p - np.asarray(m, dtype=float))) < float(keep_out_m):
            return False
    return True


def _check_wrist_obs_ik(sim, data, limits, cup_xy, *, obs_pitch=25.0, obs_height=0.175,
                        view_offset_xy=(-0.055, 0.0)):
    yaw, ori = _radial_ori(cup_xy, obs_pitch)
    c, s = math.cos(yaw), math.sin(yaw)
    ox = c * float(view_offset_xy[0]) - s * float(view_offset_xy[1])
    oy = s * float(view_offset_xy[0]) + c * float(view_offset_xy[1])
    pos = np.array((float(cup_xy[0]) + ox, float(cup_xy[1]) + oy, float(obs_height)), dtype=float)
    seed = np.array([yaw, -0.85, -1.0, 0.35, 0.0, 0.0])
    try:
        q = sim._solve(pos, ori, seed, data, limits)
    except ValueError:
        return False
    return sim.sweep_collision([q], data, environment_only=False) is None


def _check_grasp_25_ik(sim, data, limits, cup_xy, *, grasp_z_offset_m, grasp_radial_offset_m,
                       auto_radial_compensation):
    r_cup = math.hypot(float(cup_xy[0]), float(cup_xy[1]))
    if r_cup < MIN_POUR_RADIUS_M:
        return False
    eff_r = _eff_radial(grasp_radial_offset_m, 25.0, auto_radial_compensation)
    pick_xy = _shift_radial_xy(cup_xy, eff_r)
    eff_gz = _eff_z(grasp_z_offset_m, r_cup, 25.0, auto_radial_compensation)
    grasp_z = GRASP_HEIGHT + eff_gz
    pick_high_z = max(0.190, grasp_z + 0.065)
    yaw, ori = _radial_ori(pick_xy, 25.0)
    r_pre = max(0.215, r_cup - SIDE_PUSH_BACKOFF_M)
    seed = np.array([yaw, -0.85, -1.0, 0.35, 0.0, 0.0])
    qs = []
    try:
        for pos in (
            np.array((r_pre * math.cos(yaw), r_pre * math.sin(yaw), pick_high_z)),
            np.array((r_pre * math.cos(yaw), r_pre * math.sin(yaw), grasp_z)),
            np.array((pick_xy[0], pick_xy[1], grasp_z)),
            np.array((pick_xy[0], pick_xy[1], pick_high_z)),
        ):
            seed = sim._solve(pos, ori, seed, data, limits)
            qs.append(seed)
    except ValueError:
        return False
    return sim.sweep_collision(qs, data, environment_only=False) is None


def _check_pour_pair_ik(sim, data, limits, src_xy, dst_xy, *, grasp_z_offset_m, grasp_radial_offset_m,
                        pour_tilt_deg, pour_radial_offset_m, auto_radial_compensation):
    r_dst = math.hypot(float(dst_xy[0]), float(dst_xy[1]))
    if r_dst < MIN_POUR_RADIUS_M:
        return False
    eff_r = _eff_radial(grasp_radial_offset_m, 25.0, auto_radial_compensation)
    eff_pour_z = _eff_z(grasp_z_offset_m, r_dst, 25.0, auto_radial_compensation)
    yb, upright = _radial_ori(dst_xy, 25.0)
    pref_side = 1 if src_xy[0] * dst_xy[1] >= src_xy[1] * dst_xy[0] else -1
    for side in (pref_side, -pref_side):
        pivot_start, pivot_end, axis, lip = low_pour_geometry(
            src_xy, dst_xy, eff_r, pour_radial_offset=pour_radial_offset_m, side=side,
        )
        pivot_start[2] += eff_pour_z
        pivot_end[2] += eff_pour_z
        seed = np.array([yb, -0.85, -1.0, 0.35, 0.0, 0.0])
        poses = list(low_tilt_poses(pivot_start, pivot_end, axis, lip, upright, degrees=float(pour_tilt_deg)))
        # Check every 4th sample + endpoints for speed while preserving continuity check.
        sampled = poses[::4]
        if sampled[-1] is not poses[-1]:
            sampled.append(poses[-1])
        qs = []
        ok = True
        for pos, ori in sampled:
            try:
                q = sim._solve(pos, ori, seed, data, limits)
            except ValueError:
                ok = False
                break
            if qs and float(np.max(np.abs(q - qs[-1]))) > 0.35:
                ok = False
                break
            qs.append(q)
            seed = q
        if ok and sim.sweep_collision(qs, data, environment_only=False) is None:
            return True
    return False


def _choose_relocation_pitch(sim, data, limits, from_xy, to_xy, *, grasp_z_offset_m, place_z_offset_m,
                             grasp_radial_offset_m, auto_radial_compensation):
    """Find the lowest-risk reachable grasp pitch to move a cup from from_xy to to_xy."""
    r_from = math.hypot(float(from_xy[0]), float(from_xy[1]))
    pitches = _RELOCATE_PITCHES_SIDE_FIRST if r_from >= MIN_POUR_RADIUS_M else _RELOCATE_PITCHES_STEEP_FIRST
    for pitch in pitches:
        side_push = pitch <= 35.0
        if side_push and r_from < MIN_POUR_RADIUS_M:
            continue
        eff_r = _eff_radial(grasp_radial_offset_m, pitch, auto_radial_compensation)
        eff_place_r = eff_r + (0.010 if (auto_radial_compensation and pitch <= 26.0) else 0.0)
        pick_xy = _shift_radial_xy(from_xy, eff_r)
        place_xy = _shift_radial_xy(to_xy, eff_place_r)
        r_place = math.hypot(place_xy[0], place_xy[1])
        eff_gz = _eff_z(grasp_z_offset_m, r_from, pitch, auto_radial_compensation)
        eff_pz = _eff_z(place_z_offset_m, r_place, pitch, auto_radial_compensation)
        grasp_z = GRASP_HEIGHT + eff_gz
        place_z = GRASP_HEIGHT + 0.008 + eff_pz
        if not auto_radial_compensation:
            place_z = max(place_z, grasp_z + 0.006)
        pick_high_z = max(0.190, grasp_z + 0.065)
        place_high_z = max(0.190, place_z + 0.050)
        pyaw, pori = _radial_ori(pick_xy, pitch)
        tyaw, tori = _radial_ori(place_xy, pitch)
        pseed = np.array([pyaw, -0.85, -1.0, 0.35, 0.0, 0.0])
        tseed = np.array([tyaw, -0.85, -1.0, 0.35, 0.0, 0.0])
        try:
            q_ph = sim._solve(np.array((*pick_xy, pick_high_z)), pori, pseed, data, limits)
            q_p = sim._solve(np.array((*pick_xy, grasp_z)), pori, q_ph, data, limits)
            qs = [q_ph, q_p]
            if side_push:
                r_pre = max(0.215, r_from - SIDE_PUSH_BACKOFF_M)
                q_preh = sim._solve(np.array((r_pre * math.cos(pyaw), r_pre * math.sin(pyaw), pick_high_z)),
                                    pori, q_ph, data, limits)
                q_pre = sim._solve(np.array((r_pre * math.cos(pyaw), r_pre * math.sin(pyaw), grasp_z)),
                                   pori, q_preh, data, limits)
                qs.extend((q_preh, q_pre))
            q_th = sim._solve(np.array((*place_xy, place_high_z)), tori, tseed, data, limits)
            q_t = sim._solve(np.array((*place_xy, place_z)), tori, q_th, data, limits)
            qs.extend((q_th, q_t))
        except ValueError:
            continue
        if sim.sweep_collision(qs, data, environment_only=False) is None:
            return float(pitch)
    return None


def _candidate_relocation_spots(from_xy, other_xy, *, aruco_markers, min_spacing=RELOCATE_MIN_SPACING_M):
    """Return prioritized candidate XY spots inside the prime pouring zone."""
    fx, fy = float(from_xy[0]), float(from_xy[1])
    ox, oy = float(other_xy[0]), float(other_xy[1])
    candidates = []
    for xi in range(30, 43, 2):
        for yi in range(-18, 20, 2):
            cx, cy = xi / 100.0, yi / 100.0
            r = math.hypot(cx, cy)
            if not (0.295 <= r <= 0.435):
                continue
            if not _on_table((cx, cy), margin=CUP_RIM_RADIUS + 0.015):
                continue
            if not _clear_of_aruco((cx, cy), aruco_markers, keep_out_m=ARUCO_KEEP_OUT_M + 0.005):
                continue
            dist_other = math.hypot(cx - ox, cy - oy)
            if dist_other < float(min_spacing):
                continue
            if is_collinear_blocked((cx, cy), (ox, oy), clearance_m=RELOCATE_MIN_PERP_M):
                continue
            d_start = math.hypot(fx - ox, fy - oy)
            seg_dist = _point_to_segment_dist((ox, oy), (fx, fy), (cx, cy))
            if d_start >= RELOCATE_TRANSIT_CLEARANCE_M:
                if seg_dist < RELOCATE_TRANSIT_CLEARANCE_M:
                    continue
            else:
                # Cups started very close (e.g. 9-10 cm): only allow moving away from the stationary cup.
                if (cx - fx) * (ox - fx) + (cy - fy) * (oy - fy) > 1e-6:
                    continue
            # Prefer short travel, comfortable ~20 cm spacing, centered radius ~36.5 cm, same Y side.
            travel = math.hypot(cx - fx, cy - fy)
            if travel < 0.04:
                continue
            same_side_penalty = 0.0 if (fy == 0.0 or cy * fy >= 0.0) else 0.035
            score = (
                travel
                + 0.45 * abs(dist_other - 0.20)
                + 0.35 * abs(r - 0.365)
                + 0.15 * abs(cy)
                + same_side_penalty
            )
            candidates.append((score, (cx, cy)))
    candidates.sort(key=lambda item: item[0])
    return [xy for _, xy in candidates]


def plan_pour_layout(
    urdf,
    source_xy,
    receiver_xy,
    *,
    grasp_z_offset_m=0.0,
    place_z_offset_m=0.0,
    grasp_radial_offset_m=0.0,
    pour_tilt_deg=95.0,
    pour_radial_offset_m=0.0,
    auto_radial_compensation=False,
    check_wrist_obs=False,
    wrist_view_offset_xy=(-0.055, 0.0),
    wrist_obs_height_m=0.175,
    aruco_markers=DEFAULT_ARUCO_MARKERS,
    source_label="A",
    receiver_label="B",
):
    """Evaluate a two-cup layout and plan up to two cup relocations if pouring directly is unsafe/infeasible.

    Returns a PourLayoutPlan whose `moves` is empty when the layout is already ready for direct pouring.
    Raises RuntimeError with an actionable message if a cup is physically unreachable even with steep grasp.
    """
    src = (float(source_xy[0]), float(source_xy[1]))
    dst = (float(receiver_xy[0]), float(receiver_xy[1]))
    # Table-only MuJoCo model for fast reusable IK & arm-table/self collision evaluation.
    sim = CupTransfer(
        urdf, (0.35, -0.10), (0.35, 0.10), target=(0.35, -0.10),
        local_plan=False, moveit_home=True, table_only=True, place_on_tray=False, receiver_xy=(0.35, 0.10),
    )
    data = mujoco.MjData(sim.model)
    data.qpos[sim.finger_qpos] = (OPEN, -OPEN)
    limits = np.array([sim.model.joint(name).range for name in ARM_JOINTS])

    def cup_single_ok(xy, *, as_receiver=False):
        if not _on_table(xy):
            return False
        if math.hypot(xy[0], xy[1]) < MIN_POUR_RADIUS_M:
            return False
        if check_wrist_obs and not _check_wrist_obs_ik(
            sim, data, limits, xy, obs_pitch=25.0, obs_height=wrist_obs_height_m,
            view_offset_xy=wrist_view_offset_xy,
        ):
            return False
        if not as_receiver and not _check_grasp_25_ik(
            sim, data, limits, xy, grasp_z_offset_m=grasp_z_offset_m,
            grasp_radial_offset_m=grasp_radial_offset_m,
            auto_radial_compensation=auto_radial_compensation,
        ):
            return False
        return True

    def pair_pour_ok(s_xy, d_xy):
        if not (cup_single_ok(s_xy, as_receiver=False) and cup_single_ok(d_xy, as_receiver=True)):
            return False
        if math.hypot(s_xy[0] - d_xy[0], s_xy[1] - d_xy[1]) < MIN_POUR_SPACING_M:
            return False
        if is_collinear_blocked(s_xy, d_xy):
            return False
        return _check_pour_pair_ik(
            sim, data, limits, s_xy, d_xy,
            grasp_z_offset_m=grasp_z_offset_m,
            grasp_radial_offset_m=grasp_radial_offset_m,
            pour_tilt_deg=pour_tilt_deg,
            pour_radial_offset_m=pour_radial_offset_m,
            auto_radial_compensation=auto_radial_compensation,
        )

    if pair_pour_ok(src, dst):
        return PourLayoutPlan(True, (), src, dst, "")

    def describe_reason(role, s_xy, d_xy):
        if is_collinear_blocked(s_xy, d_xy):
            return "两杯在同一直线上，先移开前杯"
        if math.hypot(s_xy[0] - d_xy[0], s_xy[1] - d_xy[1]) < MIN_POUR_SPACING_M:
            return "两杯间距过近，先拉开间距"
        xy = s_xy if role == "source" else d_xy
        r = math.hypot(xy[0], xy[1])
        if r < MIN_POUR_RADIUS_M:
            return f"距底座仅 {r * 100:.0f} cm，先移入 25° 倒水区"
        return "超出 25° 倒水可行区，先移入最佳倒水区"

    def find_single_move(role, s_xy, d_xy, *, require_final_pair_ok=True):
        from_xy = s_xy if role == "source" else d_xy
        other_xy = d_xy if role == "source" else s_xy
        if not _on_table(from_xy) or math.hypot(from_xy[0], from_xy[1]) < MIN_RELOCATE_RADIUS_M:
            return None
        # Do not reach directly across the other cup if the other cup is radially in front.
        if is_collinear_blocked(from_xy, other_xy) and front_cup_role(from_xy, other_xy) == "receiver":
            return None
        for cand in _candidate_relocation_spots(from_xy, other_xy, aruco_markers=aruco_markers):
            new_s, new_d = (cand, d_xy) if role == "source" else (s_xy, cand)
            if require_final_pair_ok:
                if not pair_pour_ok(new_s, new_d):
                    continue
            else:
                if not cup_single_ok(cand, as_receiver=(role == "receiver")):
                    continue
            pitch = _choose_relocation_pitch(
                sim, data, limits, from_xy, cand,
                grasp_z_offset_m=grasp_z_offset_m,
                place_z_offset_m=place_z_offset_m,
                grasp_radial_offset_m=grasp_radial_offset_m,
                auto_radial_compensation=auto_radial_compensation,
            )
            if pitch is not None:
                return RelocationMove(role, from_xy, cand, pitch, describe_reason(role, s_xy, d_xy))
        return None

    src_ok = cup_single_ok(src, as_receiver=False)
    dst_ok = cup_single_ok(dst, as_receiver=True) and _check_pour_pair_ik(
        sim, data, limits, (dst[0], dst[1] - 0.18 if dst[1] >= 0 else dst[1] + 0.18), dst,
        grasp_z_offset_m=grasp_z_offset_m, grasp_radial_offset_m=grasp_radial_offset_m,
        pour_tilt_deg=pour_tilt_deg, pour_radial_offset_m=pour_radial_offset_m,
        auto_radial_compensation=auto_radial_compensation,
    )

    # Try 1-move solutions first in priority order.
    collinear = is_collinear_blocked(src, dst)
    front_role = front_cup_role(src, dst)
    if src_ok and not dst_ok:
        first_try = ("receiver", "source")
    elif dst_ok and not src_ok:
        first_try = ("source", "receiver")
    elif collinear:
        # Always move the front (closer) cup first so the arm never reaches across it.
        first_try = (front_role,)
    else:
        # Prefer moving the empty receiver cup when both cups are individually OK.
        first_try = ("receiver", "source")

    for role in first_try:
        move = find_single_move(role, src, dst, require_final_pair_ok=True)
        if move is not None:
            new_s = move.to_xy if role == "source" else src
            new_d = move.to_xy if role == "receiver" else dst
            cup_name = source_label if role == "source" else receiver_label
            return PourLayoutPlan(
                False, (move,), new_s, new_d,
                f"杯子 {cup_name} {move.reason}（{move.pitch_deg:.0f}° 移至 X={move.to_xy[0]*100:.0f}, Y={move.to_xy[1]*100:+.0f} cm）",
            )

    # Try 2-move solution (e.g., both cups too close to base, or front cup blocks an out-of-range rear cup).
    order_two = (front_role, "receiver" if front_role == "source" else "source")
    move1 = find_single_move(order_two[0], src, dst, require_final_pair_ok=False)
    if move1 is not None:
        mid_s = move1.to_xy if move1.role == "source" else src
        mid_d = move1.to_xy if move1.role == "receiver" else dst
        if pair_pour_ok(mid_s, mid_d):
            cup1 = source_label if move1.role == "source" else receiver_label
            return PourLayoutPlan(
                False, (move1,), mid_s, mid_d,
                f"杯子 {cup1} {move1.reason}",
            )
        move2 = find_single_move(order_two[1], mid_s, mid_d, require_final_pair_ok=True)
        if move2 is not None:
            fin_s = move2.to_xy if move2.role == "source" else mid_s
            fin_d = move2.to_xy if move2.role == "receiver" else mid_d
            cup1 = source_label if move1.role == "source" else receiver_label
            cup2 = source_label if move2.role == "source" else receiver_label
            return PourLayoutPlan(
                False, (move1, move2), fin_s, fin_d,
                f"先调整杯子 {cup1}，再调整杯子 {cup2} 至倒水可行区",
            )

    # Neither 1-move nor 2-move could reach a valid layout — report clearly which cup is unreachable.
    r_src, r_dst = math.hypot(*src), math.hypot(*dst)
    bad = []
    for lbl, xy, r in ((source_label, src, r_src), (receiver_label, dst, r_dst)):
        if not _on_table(xy):
            bad.append(f"杯子 {lbl} 超出桌面边界")
        elif r > 0.47:
            bad.append(f"杯子 {lbl} 距底座 {r * 100:.0f} cm 过远，超出机械臂最大抓取范围")
        elif r < 0.16:
            bad.append(f"杯子 {lbl} 距底座 {r * 100:.0f} cm 过近，超出机械臂最小抓取范围")
    detail = "；".join(bad) if bad else "未能规划出无碰撞的自动调整路径"
    raise RuntimeError(f"当前双杯摆放无法直接倒水且无法自动调整：{detail}，请手动将杯子移至底座前方 28~44 cm 区域")
