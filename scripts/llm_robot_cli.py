#!/usr/bin/env python3
"""Interactive / single-shot CLI to control reBot Arm via local Ollama LLM.

Modes:
  --dry-run (default): Plan actions with local Ollama and print JSON/summary without ROS.
  --ros:               Connect to /cup_transfer/* ROS 2 services and execute actions
                       (with interactive confirmation for high-risk motions).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import threading
import time

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src" / "rebotarm_voice"))

from rebotarm_voice.llm_planner import DEFAULT_MODEL, DEFAULT_OLLAMA_URL, OllamaToolPlanner, PlanResult


def _print_plan(plan: PlanResult) -> None:
    print(f"\n[模型: {plan.model} | 来源: {plan.source} | 耗时: {plan.latency_ms:.0f} ms]")
    if plan.error:
        print(f"  错误: {plan.error}")
        return
    if plan.actions:
        print("  计划执行的操作:")
        for idx, act in enumerate(plan.actions, 1):
            arg_str = json.dumps(act.arguments, ensure_ascii=False) if act.arguments else "{}"
            tag = "需确认" if act.requires_confirmation else "自动执行"
            print(f"    {idx}. {act.label_zh}  ->  {act.name}({arg_str})  [{act.risk} / {tag}]")
    else:
        print("  计划执行的操作: 无（不触发机械臂动作）")
    if plan.assistant_reply:
        print(f"  模型回复: {plan.assistant_reply}")
    if plan.rejected_calls:
        print(f"  被拦截的无效调用: {plan.rejected_calls}")


def _run_dry(planner: OllamaToolPlanner, single_prompt: str | None) -> int:
    if single_prompt:
        _print_plan(planner.plan(single_prompt))
        return 0
    print("本地大模型机械臂指令测试 CLI（Dry-Run 模式，不会移动真机/仿真）")
    print("输入中文或英文自然语言指令，输入 quit/exit 退出。\n")
    while True:
        try:
            text = input("Prompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue
        if text.lower() in ("quit", "exit", "q"):
            return 0
        _print_plan(planner.plan(text))


def _run_ros(planner: OllamaToolPlanner, single_prompt: str | None, namespace: str, auto_yes: bool) -> int:
    import rclpy
    from rclpy.executors import MultiThreadedExecutor
    from rebotarm_voice.llm_command_node import AssistiveLLMNode

    rclpy.init()
    node = AssistiveLLMNode()
    node.planner = planner
    node.ns = "/" + namespace.strip("/")
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    stop_spin = threading.Event()
    spin_thread = threading.Thread(
        target=lambda: _spin_loop(executor, stop_spin), daemon=True
    )
    spin_thread.start()
    time.sleep(0.5)

    def handle_one(text: str):
        plan = planner.plan(text, cup_status=dict(node.cup_status))
        _print_plan(plan)
        if plan.error or not plan.actions:
            return
        if plan.source == "hard_safety_rule":
            ok, msg = node._call_trigger("safety_stop")
            print(f"  -> 急停执行结果: ok={ok}, {msg}")
            return
        needs_confirm = any(a.requires_confirmation for a in plan.actions)
        if needs_confirm and not auto_yes:
            ans = input("确认执行以上动作吗？[y/N] ").strip().lower()
            if ans not in ("y", "yes"):
                print("  -> 已取消执行。")
                return
        node._run_action_sequence(plan.actions, text)
        for item in node.last_execution:
            print(f"  -> 执行结果 [{item['label_zh']}]: ok={item['ok']}, {item['message']}")

    try:
        if single_prompt:
            handle_one(single_prompt)
            return 0
        print(f"本地大模型 ROS 2 控制 CLI（命名空间: /{namespace.strip('/')}）")
        print("输入中文或英文自然语言指令，输入 quit/exit 退出。\n")
        while True:
            try:
                text = input("ROS Prompt> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not text:
                continue
            if text.lower() in ("quit", "exit", "q"):
                return 0
            handle_one(text)
    finally:
        stop_spin.set()
        spin_thread.join(timeout=1.0)
        node.destroy_node()
        rclpy.shutdown()


def _spin_loop(executor, stop_event: threading.Event):
    while not stop_event.is_set():
        executor.spin_once(timeout_sec=0.1)


def main() -> int:
    parser = argparse.ArgumentParser(description="本地 Ollama 大模型机械臂指令 CLI")
    parser.add_argument("prompt", nargs="?", help="单次执行的指令；省略则进入交互模式")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama 模型名（默认 {DEFAULT_MODEL}）")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help=f"Ollama 地址（默认 {DEFAULT_OLLAMA_URL}）")
    parser.add_argument("--think", action="store_true", help="开启 Qwen3 思考模式（准确率略升但延迟更高）")
    parser.add_argument(
        "--confirm-policy",
        choices=("none", "high_risk", "all"),
        default="none",
        help="确认策略（默认 none：规划后直接执行）",
    )
    parser.add_argument("--ros", action="store_true", help="连接实时 ROS 2 /cup_transfer/* 服务并执行")
    parser.add_argument("--namespace", default="cup_transfer", help="ROS 2 命名空间（默认 cup_transfer）")
    parser.add_argument("-y", "--yes", action="store_true", help="ROS 模式下跳过终端二次确认")
    args = parser.parse_args()

    planner = OllamaToolPlanner(
        base_url=args.ollama_url,
        model=args.model,
        think=args.think,
        confirm_policy=args.confirm_policy,
    )
    ok, msg = planner.check_health()
    print(f"[健康检查] {msg}")
    if not ok:
        return 1

    if args.ros:
        return _run_ros(planner, args.prompt, args.namespace, args.yes)
    return _run_dry(planner, args.prompt)


if __name__ == "__main__":
    raise SystemExit(main())
