"""Unit tests for the local LLM atomic-skill planner (pure Python, no network/ROS)."""
from __future__ import annotations

import math

import pytest

from rebotarm_voice.llm_planner import (
    OllamaToolPlanner,
    TABLE_REGION_COORDS_M,
    check_hard_safety_stop,
    format_robot_context,
    validate_tool_call,
)


@pytest.mark.parametrize(
    "text",
    [
        "停",
        "停下",
        "急停！",
        "紧急停止",
        "别动",
        "不要动了",
        "stop",
        "STOP NOW",
        "emergency stop",
        "halt!",
        "freeze",
    ],
)
def test_hard_safety_stop_triggers_without_llm(text):
    called = False

    def fake_post(*_args, **_kwargs):
        nonlocal called
        called = True
        return {}

    planner = OllamaToolPlanner(http_post=fake_post)
    res = planner.plan(text)
    assert not called
    assert res.source == "hard_safety_rule"
    assert len(res.actions) == 1
    assert res.actions[0].name == "safety_stop"
    assert res.actions[0].requires_confirmation is False


@pytest.mark.parametrize(
    "text",
    [
        "我想喝水",
        "把杯子举到半空中",
        "把两个杯子交换一下位置",
        "bring cup to mouth",
        "move to tray",
    ],
)
def test_non_stop_phrases_do_not_false_trigger_hard_stop(text):
    assert check_hard_safety_stop(text) is False


def test_atomic_pick_and_hold_move_place_validation():
    act, err = validate_tool_call("pick_and_hold", {"cup": "B", "height_cm": 30, "region": "top_right"})
    assert err == ""
    assert act is not None
    assert act.arguments == {"cup": "B", "height_cm": 30.0, "region": "top_right"}
    assert act.risk == "high"

    act_low, err_low = validate_tool_call("pick_and_hold", {"cup": "cup", "height_cm": 10})
    assert err_low == ""
    assert act_low is not None
    assert act_low.arguments == {"cup": "cup", "height_cm": 10.0}

    act_w, err_w = validate_tool_call("wait", {"seconds": 3})
    assert err_w == ""
    assert act_w is not None
    assert act_w.arguments == {"seconds": 3.0}
    assert act_w.risk == "low"

    act_up, err_up = validate_tool_call("move_held_cup", {"direction": "up", "distance_cm": 10})
    assert err_up == ""
    assert act_up is not None
    assert act_up.arguments["delta_base_cm"] == [0.0, 0.0, 10.0]

    # User's upper-left: -Y, +Z
    act_ul, err_ul = validate_tool_call("move_held_cup", {"frame": "user", "directions": ["left", "up"], "distance_cm": 10})
    assert err_ul == ""
    assert act_ul is not None
    assert act_ul.arguments["delta_base_cm"] == [0.0, -7.1, 7.1]

    # Robot's lower-right: robot right is -Y (user left), down is -Z
    act_rr, err_rr = validate_tool_call("move_held_cup", {"frame": "robot", "directions": ["right", "down"], "distance_cm": 10})
    assert err_rr == ""
    assert act_rr is not None
    assert act_rr.arguments["delta_base_cm"] == [0.0, -7.1, -7.1]

    # Robot's front-left-up: robot front is +X, robot left is +Y, up is +Z
    act_3d, err_3d = validate_tool_call(
        "move_held_cup", {"frame": "robot", "directions": ["forward", "left", "up"], "distance_cm": 12}
    )
    assert err_3d == ""
    assert act_3d is not None
    assert act_3d.arguments["delta_base_cm"] == [6.9, 6.9, 6.9]

    act2, err2 = validate_tool_call("move_held_cup", {"direction": "left", "distance_cm": 8, "delta_z_cm": 5})
    assert err2 == ""
    assert act2 is not None
    assert act2.arguments["delta_base_cm"] == [0.0, -8.0, 5.0]

    act3, err3 = validate_tool_call("place_held_cup", {"destination": "top_right"})
    assert err3 == ""
    assert act3 is not None
    assert act3.arguments["destination"] == "top_right"
    assert act3.arguments["target_x_m"] == 0.18
    assert act3.arguments["target_y_m"] == 0.16

    act_here, err_here = validate_tool_call("place_held_cup", {"destination": "here"})
    assert err_here == ""
    assert act_here is not None
    assert act_here.arguments["destination"] == "here"

    act_arm, err_arm = validate_tool_call("move_arm", {"frame": "user", "directions": ["forward"], "distance_cm": 10})
    assert err_arm == ""
    assert act_arm is not None
    assert act_arm.arguments["delta_base_cm"] == [-10.0, 0.0, 0.0]


def test_atomic_pick_and_place_and_swap_validation():
    for region, (tx, ty) in TABLE_REGION_COORDS_M.items():
        assert abs(tx - 0.21) + 0.0375 + 0.006 <= 0.30
        assert abs(ty - 0.0) + 0.0375 + 0.006 <= 0.30
        assert math.hypot(tx, ty) >= 0.135
        act, err = validate_tool_call("pick_and_place", {"cup": "cup", "destination": region})
        assert err == ""
        assert act is not None

    s1, e1 = validate_tool_call("pick_and_place", {"cup": "A", "destination": "free_spot"})
    s2, e2 = validate_tool_call("pick_and_place", {"cup": "B", "destination": "cup_a_origin"})
    s3, e3 = validate_tool_call("pick_and_place", {"cup": "A", "destination": "cup_b_origin"})
    assert not e1 and not e2 and not e3
    assert s1.arguments == {"cup": "A", "destination": "free_spot"}
    assert s2.arguments == {"cup": "B", "destination": "cup_a_origin"}
    assert s3.arguments == {"cup": "A", "destination": "cup_b_origin"}


def test_validate_tool_call_allows_arbitrary_distance_and_rejects_unknown():
    act, err = validate_tool_call("move_cup_relative", {"direction": "forward_right", "distance_cm": 50})
    assert err == ""
    assert act is not None
    assert act.arguments == {"cup": "cup", "direction": "forward_right", "distance_cm": 50.0}

    act_air, err_air = validate_tool_call("pick_and_hold", {"cup": "cup", "height_cm": 60})
    assert err_air == ""
    assert act_air is not None
    assert act_air.arguments == {"cup": "cup", "height_cm": 60.0}

    act_face, err_face = validate_tool_call(
        "pick_and_hold",
        {"cup": "cup", "anchor": "face", "frame": "user", "directions": ["right", "up"], "distance_cm": 60},
    )
    assert err_face == ""
    assert act_face is not None
    assert act_face.arguments["distance_cm"] == 60.0

    bad, bad_err = validate_tool_call("run_shell_command", {"cmd": "rm -rf /"})
    assert bad is None
    assert "未知工具" in bad_err

    clarify, clarify_err = validate_tool_call("pour_water", {"direction": "unknown"})
    assert clarify is None
    assert clarify_err.startswith("CLARIFY:")


def test_multi_step_plan_and_context():
    def fake_post(_url, payload, _timeout):
        assert payload["think"] is False
        assert '"holding_cup": true' in payload["messages"][0]["content"]
        return {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "move_held_cup", "arguments": {"delta_z_cm": 5}}},
                    {"function": {"name": "place_held_cup", "arguments": {"destination": "top_right"}}},
                ],
            }
        }

    planner = OllamaToolPlanner(confirm_policy="high_risk", http_post=fake_post)
    res = planner.plan(
        "抬高5厘米然后放到右上角",
        cup_status={"phase": "holding_at_mouth", "holding_cup": True, "holding_mode": "air_hold"},
    )
    assert res.source == "llm"
    assert [a.name for a in res.actions] == ["move_held_cup", "place_held_cup"]


def test_format_robot_context_compact():
    ctx = format_robot_context({
        "phase": "idle",
        "safety_latched": False,
        "holding_cup": True,
        "holding_mode": "air_hold",
        "held_xyz_m": [0.30, -0.10, 0.22],
        "cup_a_xy_m": [0.32, -0.135],
        "cup_b_xy_m": [0.35, 0.135],
    })
    assert '"holding_cup": true' in ctx
    assert '"held_xyz_cm": [30.0, -10.0, 22.0]' in ctx
    assert '"cup_a_xy_cm": [32.0, -13.5]' in ctx
