"""Tests for pre-pour cup layout assessment, automatic relocation planning, and identity matching."""

from pathlib import Path
import math

import numpy as np
import pytest

from rebotarm_assistive_sim.pour_target import PairSnapshot
from rebotarm_assistive_sim.pouring import (
    ARUCO_KEEP_OUT_M,
    DEFAULT_ARUCO_MARKERS,
    MIN_POUR_RADIUS_M,
    MIN_POUR_SPACING_M,
    is_collinear_blocked,
    low_pour_geometry,
    match_relocated_pair,
    plan_pour_layout,
)

URDF = (
    Path(__file__).resolve().parents[2]
    / "rebotarm_bringup/description/DM/urdf/ReBot_Arm_DM.urdf"
)

REAL_DUAL_OPTS = dict(
    grasp_z_offset_m=0.05,
    place_z_offset_m=0.028,
    grasp_radial_offset_m=0.006,
    pour_tilt_deg=95.0,
    pour_radial_offset_m=-0.015,
    auto_radial_compensation=True,
    check_wrist_obs=True,
)


def _assert_layout_safe(src, dst):
    assert math.hypot(*src) >= MIN_POUR_RADIUS_M
    assert math.hypot(*dst) >= MIN_POUR_RADIUS_M
    assert math.hypot(src[0] - dst[0], src[1] - dst[1]) >= MIN_POUR_SPACING_M
    assert not is_collinear_blocked(src, dst)
    for m in DEFAULT_ARUCO_MARKERS:
        assert math.hypot(src[0] - m[0], src[1] - m[1]) >= ARUCO_KEEP_OUT_M - 1e-6
        assert math.hypot(dst[0] - m[0], dst[1] - m[1]) >= ARUCO_KEEP_OUT_M - 1e-6


def test_valid_layout_needs_no_relocation():
    src, dst = (0.39, -0.10), (0.39, 0.12)
    for opts in ({}, REAL_DUAL_OPTS):
        plan = plan_pour_layout(URDF, src, dst, **opts)
        assert plan.ready is True
        assert plan.moves == ()
        assert plan.final_source == src
        assert plan.final_receiver == dst


def test_collinear_front_source_moves_front_cup_sideways():
    src, dst = (0.29, 0.0), (0.42, 0.0)
    assert is_collinear_blocked(src, dst)
    plan = plan_pour_layout(URDF, src, dst, **REAL_DUAL_OPTS)
    assert plan.ready is False
    assert len(plan.moves) == 1
    move = plan.moves[0]
    assert move.role == "source"
    assert move.pitch_deg <= 35.0
    assert "同一直线" in move.reason
    _assert_layout_safe(plan.final_source, plan.final_receiver)
    # Re-planning the resulting layout must now be directly pour-ready.
    recheck = plan_pour_layout(URDF, plan.final_source, plan.final_receiver, **REAL_DUAL_OPTS)
    assert recheck.ready is True


def test_collinear_front_receiver_moves_empty_front_cup():
    src, dst = (0.42, 0.0), (0.29, 0.0)
    assert is_collinear_blocked(src, dst)
    plan = plan_pour_layout(URDF, src, dst, **REAL_DUAL_OPTS)
    assert plan.ready is False
    assert len(plan.moves) == 1
    assert plan.moves[0].role == "receiver"
    assert plan.final_source == src
    _assert_layout_safe(plan.final_source, plan.final_receiver)
    assert plan_pour_layout(URDF, plan.final_source, plan.final_receiver, **REAL_DUAL_OPTS).ready


def test_too_close_to_base_relocates_with_steep_pitch():
    # Source at R=20.9 cm (< 27 cm) must use steep pitch (>=45 deg) to move into pouring zone.
    src, dst = (0.20, -0.06), (0.38, 0.10)
    plan = plan_pour_layout(URDF, src, dst, **REAL_DUAL_OPTS)
    assert plan.ready is False
    assert len(plan.moves) == 1
    assert plan.moves[0].role == "source"
    assert plan.moves[0].pitch_deg >= 45.0
    _assert_layout_safe(plan.final_source, plan.final_receiver)
    assert plan_pour_layout(URDF, plan.final_source, plan.final_receiver, **REAL_DUAL_OPTS).ready

    # Receiver too close to base: move receiver with steep pitch, leave source untouched.
    src2, dst2 = (0.38, -0.10), (0.20, 0.05)
    plan2 = plan_pour_layout(URDF, src2, dst2, **REAL_DUAL_OPTS)
    assert plan2.ready is False
    assert len(plan2.moves) == 1
    assert plan2.moves[0].role == "receiver"
    assert plan2.moves[0].pitch_deg >= 45.0
    assert plan2.final_source == src2
    _assert_layout_safe(plan2.final_source, plan2.final_receiver)


def test_cups_too_close_together_prefers_moving_empty_receiver():
    src, dst = (0.36, -0.05), (0.36, 0.05)
    plan = plan_pour_layout(URDF, src, dst, **REAL_DUAL_OPTS)
    assert plan.ready is False
    assert len(plan.moves) == 1
    assert plan.moves[0].role == "receiver"
    assert "间距过近" in plan.moves[0].reason
    _assert_layout_safe(plan.final_source, plan.final_receiver)
    assert plan_pour_layout(URDF, plan.final_source, plan.final_receiver, **REAL_DUAL_OPTS).ready


def test_both_cups_too_close_plans_two_moves():
    src, dst = (0.20, -0.07), (0.20, 0.07)
    plan = plan_pour_layout(URDF, src, dst, **REAL_DUAL_OPTS)
    assert plan.ready is False
    assert len(plan.moves) == 2
    assert {m.role for m in plan.moves} == {"source", "receiver"}
    assert all(m.pitch_deg >= 45.0 for m in plan.moves)
    _assert_layout_safe(plan.final_source, plan.final_receiver)
    assert plan_pour_layout(URDF, plan.final_source, plan.final_receiver, **REAL_DUAL_OPTS).ready


def test_physically_unreachable_cup_raises_actionable_error():
    for bad_xy in ((0.55, 0.0), (0.70, 0.0), (0.10, 0.0)):
        with pytest.raises(RuntimeError, match="无法自动调整"):
            plan_pour_layout(URDF, bad_xy, (0.36, 0.10), **REAL_DUAL_OPTS)


def test_low_pour_geometry_explicit_side_flip():
    src, dst = (0.38, -0.10), (0.38, 0.10)
    p1_start, p1_end, axis1, _ = low_pour_geometry(src, dst, side=1)
    p2_start, p2_end, axis2, _ = low_pour_geometry(src, dst, side=-1)
    np.testing.assert_allclose(axis1, -axis2, atol=1e-6)
    assert np.linalg.norm(p1_start - p2_start) > 0.08
    assert np.linalg.norm(p1_end - p2_end) > 0.02


def test_match_relocated_pair_survives_ab_label_flip():
    # Suppose original source moved to (0.36, +0.14) and receiver stayed at (0.38, -0.08).
    # CupPairTracker sorted the new pair so centers[0] is (0.38, -0.08) (A) and centers[1] is (0.36, +0.14) (B).
    frames = np.array([
        [[0.382, -0.081], [0.358, 0.142]],
        [[0.381, -0.080], [0.359, 0.141]],
        [[0.380, -0.079], [0.360, 0.140]],
    ])
    snap = PairSnapshot.from_frames(frames, sensitivity_m=0.002, marker_count=4)
    src, dst, eff_dir = match_relocated_pair(
        snap, expected_source=(0.36, 0.14), expected_receiver=(0.38, -0.08), moved_role="source",
    )
    assert eff_dir == "BA"
    np.testing.assert_allclose(src, [0.359, 0.141], atol=0.002)
    np.testing.assert_allclose(dst, [0.381, -0.080], atol=0.002)

    # If the stationary cup was bumped far away, reject safely.
    with pytest.raises(RuntimeError, match="偏差过大"):
        match_relocated_pair(
            snap, expected_source=(0.36, 0.14), expected_receiver=(0.32, -0.08), moved_role="source",
        )
