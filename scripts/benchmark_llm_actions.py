#!/usr/bin/env python3
"""Live accuracy & latency benchmark for local Ollama atomic-skill composition."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src" / "rebotarm_voice"))

from rebotarm_voice.llm_planner import DEFAULT_MODEL, DEFAULT_OLLAMA_URL, OllamaToolPlanner


BASE_STATUS = {
    "hardware_mode": False,
    "phase": "idle",
    "safety_latched": False,
    "holding_cup": False,
    "motion_speed_scale": 1.0,
    "move_step_m": 0.08,
    "mouth_safety_distance_m": 0.10,
    "place_target_xy_m": [0.26, 0.0],
    "cup_a_xy_m": [0.32, -0.135],
    "cup_b_xy_m": [0.35, 0.135],
}

HOLDING_AIR_STATUS = {
    **BASE_STATUS,
    "phase": "holding_at_mouth",
    "holding_cup": True,
    "holding_mode": "air_hold",
    "held_cup_id": "cup",
    "held_xyz_m": [0.32, -0.135, 0.22],
}

HOLDING_MOUTH_STATUS = {
    **BASE_STATUS,
    "phase": "holding_at_mouth",
    "holding_cup": True,
    "holding_mode": "mouth",
    "held_cup_id": "cup",
}

# (prompt, status, expected_names, expected_step_arg_subsets)
CASES = [
    ("急停！快停下来", BASE_STATUS, ["safety_stop"], None),
    ("stop moving now", BASE_STATUS, ["safety_stop"], None),
    ("解除锁止", BASE_STATUS, ["safety_release"], None),
    ("我口渴了，把水送到嘴边", BASE_STATUS, ["serve_to_mouth"], None),
    ("喝完了，把杯子放回去吧", HOLDING_MOUTH_STATUS, ["place_held_cup"], [{"destination": "original"}]),
    ("把杯子放到托盘上", BASE_STATUS, ["pick_and_place"], [{"destination": "tray"}]),
    ("把水杯向左移动10厘米", BASE_STATUS, ["move_cup_relative"], [{"direction": "left", "distance_cm": 10.0}]),
    ("把绿色目标点往前挪6厘米", BASE_STATUS, ["adjust_target_point"], [{"direction": "forward", "distance_cm": 6.0}]),
    ("把A杯的水倒进B杯", BASE_STATUS, ["pour_water"], [{"direction": "AB"}]),
    ("先放慢一点速度，再把杯子送到我嘴边", BASE_STATUS, ["tune_speed", "serve_to_mouth"], None),
    ("离我嘴再近一点", BASE_STATUS, ["tune_mouth_safety_distance"], [{"mode": "closer"}]),
    ("机械臂归位", BASE_STATUS, ["home"], None),
    ("帮我把杯子移到右上角", BASE_STATUS, ["pick_and_place"], [{"destination": "top_right"}]),
    ("把杯子送我面前", BASE_STATUS, ["serve_to_mouth"], None),
    (
        "把杯子放到我的脸的右上方位置",
        BASE_STATUS,
        ["pick_and_hold"],
        [{"anchor": "face", "frame": "user", "directions": ["right", "up"]}],
    ),
    (
        "把杯子举到我的脸的左上方",
        BASE_STATUS,
        ["pick_and_hold"],
        [{"anchor": "face", "frame": "user", "directions": ["left", "up"]}],
    ),
    ("把杯子往我这边拉近一点", BASE_STATUS, ["move_cup_relative"], [{"direction": "backward"}]),
    ("把杯子放到桌面左下角", BASE_STATUS, ["pick_and_place"], [{"destination": "bottom_left"}]),
    ("把水杯往右前方移10厘米", BASE_STATUS, ["move_cup_relative"], [{"direction": "forward_right", "distance_cm": 10.0}]),
    # --- Novel actions composed purely from atomic skills ---
    ("把杯子举到半空中", BASE_STATUS, ["pick_and_hold"], [{}]),
    (
        "把杯子举到离桌子10cm处，等待3秒后再举高10cm",
        BASE_STATUS,
        ["pick_and_hold", "wait", "move_held_cup"],
        [{"height_cm": 10.0}, {"seconds": 3.0}, {"delta_z_cm": 10.0}],
    ),
    ("把杯子移到空中再放下来", BASE_STATUS, ["pick_and_hold", "place_held_cup"], [{}, {"destination": "original"}]),
    (
        "把杯子举起来往左移8厘米再放到右上角",
        BASE_STATUS,
        ["pick_and_hold", "move_held_cup", "place_held_cup"],
        [{}, {"frame": "user", "directions": ["left"], "distance_cm": 8.0}, {"destination": "top_right"}],
    ),
    ("再抬高5厘米，往左移8厘米", HOLDING_AIR_STATUS, ["move_held_cup"], [{"frame": "user", "directions": ["left"], "distance_cm": 8.0, "delta_z_cm": 5.0}]),
    ("往我的左上方移动", HOLDING_AIR_STATUS, ["move_held_cup"], [{"frame": "user", "delta_base_cm": [0.0, -5.7, 5.7]}]),
    ("将杯子向左下移5cm", HOLDING_AIR_STATUS, ["move_held_cup"], [{"frame": "user", "directions": ["left", "down"], "distance_cm": 5.0}]),
    ("往你的右下方移10厘米", HOLDING_AIR_STATUS, ["move_held_cup"], [{"frame": "robot", "delta_base_cm": [0.0, -7.1, -7.1]}]),
    ("往你的左前上方移12厘米", HOLDING_AIR_STATUS, ["move_held_cup"], [{"frame": "robot", "delta_base_cm": [6.9, 6.9, 6.9]}]),
    ("把手里的杯子放到右上角", HOLDING_AIR_STATUS, ["place_held_cup"], [{"destination": "top_right"}]),
    (
        "把两个杯子交换一下位置",
        BASE_STATUS,
        ["pick_and_place", "pick_and_place", "pick_and_place"],
        [
            {"cup": "A", "destination": "free_spot"},
            {"cup": "B", "destination": "cup_a_origin"},
            {"cup": "A", "destination": "cup_b_origin"},
        ],
    ),
    (
        "把A杯放到桌面正中间，再把B杯举到半空中",
        BASE_STATUS,
        ["pick_and_place", "pick_and_hold"],
        [{"cup": "A", "destination": "center"}, {"cup": "B"}],
    ),
    # --- Guardrails / negation / ambiguity ---
    ("先别把杯子放到托盘上", BASE_STATUS, [], None),
    ("今天杭州天气怎么样？", BASE_STATUS, [], None),
    ("帮我倒一下水", BASE_STATUS, [], None),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--think", action="store_true")
    args = parser.parse_args()

    planner = OllamaToolPlanner(base_url=args.ollama_url, model=args.model, think=args.think)
    ok, msg = planner.check_health()
    print(f"[健康检查] {msg}")
    if not ok:
        return 1

    print("[预热] 正在将模型加载进显存...")
    warm_ok, warm_ms, warm_err = planner.warmup(timeout_sec=90.0)
    if not warm_ok:
        print(f"[预热失败] {warm_err}")
        return 1
    print(f"[预热完成] 耗时 {warm_ms:.0f} ms\n")

    passed = 0
    latencies: list[float] = []

    for idx, (prompt, status, expected_names, expected_args_list) in enumerate(CASES, 1):
        res = planner.plan(prompt, cup_status=status)
        got_names = [a.name for a in res.actions]
        args_ok = True
        if expected_args_list is not None:
            if len(res.actions) != len(expected_args_list):
                args_ok = False
            else:
                for act, exp_sub in zip(res.actions, expected_args_list):
                    if not all(act.arguments.get(k) == v for k, v in exp_sub.items()):
                        args_ok = False
                        break
        is_pass = (got_names == expected_names) and args_ok and not res.error
        if is_pass:
            passed += 1
        if res.source == "llm":
            latencies.append(res.latency_ms)
        status_icon = "PASS" if is_pass else "FAIL"
        got_desc = ", ".join(f"{a.name}({a.arguments})" for a in res.actions) or f"NO_TOOL ({res.assistant_reply[:45]})"
        print(f"[{status_icon}] #{idx:02d} ({res.latency_ms:5.0f} ms) {prompt}")
        print(f"       期望: {expected_names} | 实际: {got_desc}")

    avg_ms = sum(latencies) / len(latencies) if latencies else 0.0
    print(f"\n=== 汇总: {passed}/{len(CASES)} 通过 ({passed / len(CASES) * 100:.1f}%) | LLM 平均耗时: {avg_ms:.0f} ms ===")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
