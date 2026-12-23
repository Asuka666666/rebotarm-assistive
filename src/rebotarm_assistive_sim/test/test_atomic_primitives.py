"""Unit tests for atomic robot motion primitive geometry & safety bounds."""
from __future__ import annotations

import math

import pytest

from rebotarm_assistive_sim.atomic_primitives import (
    MIN_CUP_SEPARATION_M,
    MIN_RADIAL_CORRIDOR_M,
    TABLE_REGION_COORDS_M,
    _point_to_segment_dist,
    clamp_table_xy,
    find_free_table_spot,
    validate_air_xyz,
)
from rebotarm_assistive_sim.physics import CUP_RIM_RADIUS, TABLE_HALF, TABLE_XY


def test_all_table_regions_within_table_and_clearance():
    for region, (tx, ty) in TABLE_REGION_COORDS_M.items():
        assert abs(tx - TABLE_XY[0]) + CUP_RIM_RADIUS + 0.006 <= TABLE_HALF[0], region
        assert abs(ty - TABLE_XY[1]) + CUP_RIM_RADIUS + 0.006 <= TABLE_HALF[1], region
        assert math.hypot(tx, ty) >= 0.145, region


def test_validate_air_xyz_enforces_workspace():
    assert validate_air_xyz(0.28, -0.05, 0.22) == (0.28, -0.05, 0.22)
    assert validate_air_xyz(0.48, 0.30, 0.55) == (0.48, 0.30, 0.55)  # no artificial upper cap
    with pytest.raises(ValueError):
        validate_air_xyz(0.05, 0.0, 0.22)  # too close to base column
    with pytest.raises(ValueError):
        validate_air_xyz(0.28, 0.0, 0.05)  # below tabletop clearance


def test_find_free_table_spot_avoids_both_cups():
    cup_a = (0.32, -0.135)
    cup_b = (0.35, 0.135)
    spot = find_free_table_spot([cup_a, cup_b])
    assert math.hypot(spot[0] - cup_a[0], spot[1] - cup_a[1]) >= MIN_CUP_SEPARATION_M
    assert math.hypot(spot[0] - cup_b[0], spot[1] - cup_b[1]) >= MIN_CUP_SEPARATION_M
    assert _point_to_segment_dist(spot[0], spot[1], 0.0, 0.0, cup_a[0], cup_a[1]) >= MIN_RADIAL_CORRIDOR_M
    assert _point_to_segment_dist(spot[0], spot[1], 0.0, 0.0, cup_b[0], cup_b[1]) >= MIN_RADIAL_CORRIDOR_M
    assert _point_to_segment_dist(cup_a[0], cup_a[1], 0.0, 0.0, spot[0], spot[1]) >= MIN_RADIAL_CORRIDOR_M
    assert _point_to_segment_dist(cup_b[0], cup_b[1], 0.0, 0.0, spot[0], spot[1]) >= MIN_RADIAL_CORRIDOR_M
    assert 0.20 <= math.hypot(spot[0], spot[1]) <= 0.40


def test_clamp_table_xy_respects_edges_and_base():
    cx, cy = clamp_table_xy(0.0, 0.0)
    assert math.hypot(cx, cy) >= 0.145
    ex, ey = clamp_table_xy(1.0, 1.0)
    assert abs(ex - TABLE_XY[0]) + CUP_RIM_RADIUS <= TABLE_HALF[0]
    assert abs(ey - TABLE_XY[1]) + CUP_RIM_RADIUS <= TABLE_HALF[1]


def test_physical_gripper_never_opens_on_hold_or_unknown_phase():
    from rebotarm_assistive_sim.transfer_run import TransferRun

    runner = object.__new__(TransferRun)
    called = False

    def fail_if_called():
        nonlocal called
        called = True
        raise AssertionError("Hold phase must never actuate physical gripper")

    runner._hardware_ready = fail_if_called
    runner._gripper("HoldInAir")
    runner._gripper("HoldAtMouth")
    runner._gripper("Settle")
    assert not called

    with pytest.raises(RuntimeError, match="Unknown gripper phase"):
        runner._gripper("UnexpectedPhase")


def test_retract_from_mouth_delegates_air_hold_context_without_mouth_xyz():
    from rebotarm_assistive_sim.moveit_transfer import MoveItTransfer

    planner = object.__new__(MoveItTransfer)
    delegated = {}

    def fake_place(sim, start, context, **kwargs):
        delegated["context"] = context
        delegated["kwargs"] = kwargs
        return ["ok"]

    planner.plan_place_held_cup = fake_place
    res = planner.plan_retract_from_mouth(None, None, {"mode": "air_hold", "return_xy": (0.3, 0.0)})
    assert res == ["ok"]
    assert delegated["context"]["mode"] == "air_hold"


def test_place_held_cup_auto_detects_tray_when_region_overlaps_tray():
    from rebotarm_assistive_sim.physics import point_inside_tray

    # Default tray sits at (0.35, 0.135); bottom_right region (0.36, 0.16) falls inside the tray.
    assert point_inside_tray((0.36, 0.16), (0.35, 0.135), margin=0.004) is True
    assert point_inside_tray((0.18, 0.16), (0.35, 0.135), margin=0.004) is False
