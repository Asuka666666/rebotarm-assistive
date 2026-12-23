"""Local LLM atomic-skill tool-calling planner for B601 DM assistive robot arm.

Pure Python (stdlib-only, zero ROS dependency). Exposes orthogonal atomic
motion primitives (pick_and_hold, move_held_cup, place_held_cup, pick_and_place,
move_cup_relative, pour_water, serve_to_mouth, etc.) so local LLMs can compose
novel multi-step tasks such as mid-air holding/repositioning or swapping two cups.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import re
import time
from typing import Any, Callable
import unicodedata
import urllib.error
import urllib.request


DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3:8b"

# Hard safety-stop patterns: ALWAYS bypass the LLM for sub-10ms latency.
EN_STOP_RE = re.compile(
    r"\b(?:emergency\s+stop|stop(?:\s+now|\s+it|\s+moving|\s+please)?|halt|freeze|abort)\b"
)
ZH_STOP_RE = re.compile(
    r"(?:^[\s停！!。.,]+$|急停|紧急停止|立即停止|立刻停止|马上停止|停下来?|快停|别动|不要动)"
)

HIGH_RISK_TOOLS = frozenset({
    "pick_and_hold",
    "move_held_cup",
    "place_held_cup",
    "pick_and_place",
    "move_cup_relative",
    "serve_to_mouth",
    "pour_water",
    "home",
})

LOW_RISK_TOOLS = frozenset({
    "safety_release",
    "locate_head",
    "wait",
    "adjust_target_point",
    "tune_speed",
    "tune_mouth_safety_distance",
})

AXIS_DIR_ZH = {
    "forward": "前",
    "backward": "后",
    "left": "左",
    "right": "右",
    "up": "上",
    "down": "下",
}

FRAME_ZH = {
    "user": "用户视角",
    "robot": "机械臂视角",
}

# Unit vectors in base_link for each named axis under each perspective:
#   User seated at +X facing -X (toward arm base):
#     user forward = -X, backward = +X, left = -Y, right = +Y, up = +Z, down = -Z
#   Robot at origin facing +X (toward user):
#     robot forward = +X, backward = -X, left = +Y, right = -Y, up = +Z, down = -Z
FRAME_AXIS_VECTORS: dict[str, dict[str, tuple[float, float, float]]] = {
    "user": {
        "forward": (-1.0, 0.0, 0.0),
        "backward": (1.0, 0.0, 0.0),
        "left": (0.0, -1.0, 0.0),
        "right": (0.0, 1.0, 0.0),
        "up": (0.0, 0.0, 1.0),
        "down": (0.0, 0.0, -1.0),
    },
    "robot": {
        "forward": (1.0, 0.0, 0.0),
        "backward": (-1.0, 0.0, 0.0),
        "left": (0.0, 1.0, 0.0),
        "right": (0.0, -1.0, 0.0),
        "up": (0.0, 0.0, 1.0),
        "down": (0.0, 0.0, -1.0),
    },
}

DIRECTION_ZH = {
    "forward": "向前（推远）",
    "backward": "向后（拉近）",
    "left": "向左",
    "right": "向右",
    "forward_left": "向左前方",
    "forward_right": "向右前方",
    "backward_left": "向左后方",
    "backward_right": "向右后方",
}

# Perspective B (user seated across from arm base):
#   top/forward = closer to arm base (-X = 0.18 m), bottom/backward = closer to user (+X = 0.36 m)
#   left = user's left (-Y = -0.16 m), right = user's right (+Y = +0.16 m)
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

TABLE_REGION_ZH: dict[str, str] = {
    "top_left": "桌面左上角",
    "top_center": "桌面正上方（靠近底座）",
    "top_right": "桌面右上角",
    "center_left": "桌面正左侧",
    "center": "桌面正中央",
    "center_right": "桌面正右侧",
    "bottom_left": "桌面左下角",
    "bottom_center": "用户面前（桌面近身正中）",
    "bottom_right": "桌面右下角",
}

PLACE_DEST_ENUM = [
    "tray",
    "green_target",
    "free_spot",
    "cup_a_origin",
    "cup_b_origin",
    *TABLE_REGION_COORDS_M.keys(),
]

HELD_PLACE_DEST_ENUM = [
    "here",
    "original",
    "tray",
    "free_spot",
    *TABLE_REGION_COORDS_M.keys(),
]

DEST_ZH = {
    "here": "当前正下方桌面（原地）",
    "original": "原位",
    "tray": "托盘",
    "green_target": "绿色目标点",
    "free_spot": "临时空位",
    "cup_a_origin": "A 杯原位置",
    "cup_b_origin": "B 杯原位置",
    **TABLE_REGION_ZH,
}

CUP_ID_ZH = {
    "cup": "水杯",
    "A": "A 杯",
    "B": "B 杯",
}

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "safety_stop",
            "description": "立即触发软件急停并锁止机械臂。仅在用户要求停止、急停、中止运动时调用。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "safety_release",
            "description": "解除软件急停锁止，恢复机械臂控制（如“解除锁止”“解锁”“恢复控制”“unlock”）。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pick_and_hold",
            "description": (
                "原子动作：抓起杯子并举到指定空中位置保持稳态（不放下）。支持三种空中定位基准："
                "(1) 默认 anchor='cup'：举到杯子上方或桌面某区域上方离桌面 height_cm 厘米处（如“把杯子举到离桌子10cm处”）；"
                "(2) anchor='face'：以用户的脸/嘴为参照，举到脸的某个相对方向位置（如“把杯子放到我的脸的右上方位置” -> "
                "anchor='face', frame='user', directions=['right','up']；“放到我脸的左上方” -> anchor='face', frame='user', directions=['left','up']）。"
                "注意：如果只是“送我面前/送到嘴边/我要喝水”（无偏离方向），请调用 serve_to_mouth。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "cup": {
                        "type": "string",
                        "enum": ["cup", "A", "B"],
                        "description": "要抓起的杯子：单杯场景填 cup，双杯场景明确指定时填 A 或 B。",
                    },
                    "anchor": {
                        "type": "string",
                        "enum": ["cup", "face"],
                        "description": "空中定位参照物：默认 cup（相对桌面/杯子）；当用户说“我的脸的右上方/左下方/左侧/头顶”等相对脸部的位置时填 face。",
                    },
                    "height_cm": {
                        "type": "number",
                        "description": "当 anchor='cup' 时，杯底离桌面的高度（厘米，默认 15）。",
                    },
                    "region": {
                        "type": "string",
                        "enum": list(TABLE_REGION_COORDS_M.keys()),
                        "description": "当 anchor='cup' 时可选：悬停在桌面的哪个区域上方。",
                    },
                    "frame": {
                        "type": "string",
                        "enum": ["user", "robot"],
                        "description": "当 anchor='face' 时参考视角：“我的”或默认填 user，“你的”填 robot。",
                    },
                    "directions": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["forward", "backward", "left", "right", "up", "down"],
                        },
                        "description": "当 anchor='face' 时，相对脸部的 1~3 个方向分量（如“右上方”->['right','up']，“左下方”->['left','down']）。",
                    },
                    "distance_cm": {
                        "type": "number",
                        "description": "当 anchor='face' 时，偏离脸部中心的距离（厘米，默认 12）。",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wait",
            "description": (
                "原子动作：在当前姿态稳态等待/暂停指定秒数（不改变机械臂位置）。"
                "适用于“等待3秒”“停5秒后再继续”等包含延时的组合指令。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "seconds": {
                        "type": "number",
                        "description": "等待时长（秒，必须为正数）。",
                    },
                },
                "required": ["seconds"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_arm",
            "description": (
                "原子动作：直接将机械臂末端从当前位置向任意三维方向移动一段距离（支持用户视角“我的”与机械臂视角“你的”）。"
                "不需要识别桌面上的杯子，也不改变夹爪开合状态！"
                "凡是主语为“机械臂/末端/夹爪/手臂”或只要求机械臂自身移动（如“机械臂往前移10厘米”“机械臂往上抬5厘米”"
                "“机械臂向左上方移8厘米”“往后退一点”），一律调用本工具，绝对不要调用 move_cup_relative！"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "frame": {
                        "type": "string",
                        "enum": ["user", "robot"],
                        "description": "参考视角：用户说“我的”或未指明视角填 user（向前=推远/-X，向后=拉近/+X，左=-Y，右=+Y）；用户说“你的/机械臂的”填 robot。",
                    },
                    "directions": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["forward", "backward", "left", "right", "up", "down"],
                        },
                        "description": "可选：1~3 个正交方向分量组合成任意 3D 方向（如“往前”->['forward']，“左上方”->['left','up']）。",
                    },
                    "distance_cm": {
                        "type": "number",
                        "description": "可选：沿 directions 合成方向的总移动距离（厘米，默认 8）。",
                    },
                    "delta_z_cm": {
                        "type": "number",
                        "description": "可选：单独指定的垂直高度变化（厘米，正数向上，负数向下）。",
                    },
                    "height_cm": {
                        "type": "number",
                        "description": "可选：直接设定目标离桌高度（厘米）。",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_held_cup",
            "description": (
                "原子动作：将手中正举着的杯子向任意三维方向移动并继续保持（支持用户视角“我的”与机械臂视角“你的”）。"
                "适用场景：(1) 当前已持杯（holding_cup=true）；(2) 同一次多步计划中紧跟在 pick_and_hold / wait 之后。"
                "使用 directions 数组自由组合任意 1D/2D/3D 方向，例如："
                "“往我的左上方移动” -> frame='user', directions=['left','up']；"
                "“往你的右下方移10厘米” -> frame='robot', directions=['right','down'], distance_cm=10；"
                "“再举高10厘米” -> delta_z_cm=10；"
                "“抬高5厘米，往左移8厘米” -> frame='user', directions=['left'], distance_cm=8, delta_z_cm=5。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "frame": {
                        "type": "string",
                        "enum": ["user", "robot"],
                        "description": "参考视角：用户说“我的”或未指明视角填 user；用户说“你的/机械臂的”填 robot。",
                    },
                    "directions": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["forward", "backward", "left", "right", "up", "down"],
                        },
                        "description": "可选：1~3 个正交方向分量组合成任意 3D 方向；包含三轴时必须全部列出，绝不遗漏 up/down（例如“左上方”->['left','up']，“左前上方”->['left','forward','up']）。",
                    },
                    "distance_cm": {
                        "type": "number",
                        "description": "可选：沿 directions 合成方向的总移动距离（厘米，默认 8）。",
                    },
                    "delta_z_cm": {
                        "type": "number",
                        "description": "可选：单独指定的垂直高度变化（厘米，正数抬高/举高，负数降低）。当水平与垂直距离不同时使用。",
                    },
                    "height_cm": {
                        "type": "number",
                        "description": "可选：直接设定杯底离桌面的目标高度（厘米）。",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "place_held_cup",
            "description": (
                "原子动作：将手中悬停或在嘴边保持的杯子放到桌面并抬起撤离（不会自动回正；如需回正请另调 home）。"
                "适用场景：(1) 当前已持杯（holding_cup=true，如“喝完了放回去”“把手里的杯子放到右上角”）；"
                "(2) 同一次多步计划中紧跟在 pick_and_hold 之后（如“把杯子举到空中再放下来” -> 先 pick_and_hold 再 place_held_cup）。"
                "注意：如果未持杯且用户只是要求直接把桌上的杯子搬到托盘/右上角/左下角，不要调用本工具，应直接调用一步 pick_and_place。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "destination": {
                        "type": "string",
                        "enum": HELD_PLACE_DEST_ENUM,
                        "description": (
                            "放置目标：here=原地放下/就地放下/直接往下放（落到当前悬停位置正下方的桌面）；"
                            "original=放回原位/放回去（放回最初抓起杯子的位置）；"
                            "tray=托盘，free_spot=空位，或桌面九宫格区域（如 top_right/center）。"
                        ),
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pick_and_place",
            "description": (
                "原子动作（桌面上杯子的完整搬运）：将桌面上的指定杯子抓起并一步放到桌面目标位置。"
                "适用于“把杯子放到托盘上(tray)”“把杯子放到我身前桌子上/桌面正下方(bottom_center)”"
                "“把杯子移到右上角(top_right)/左下角(bottom_left)/桌面正中间(center)”“移到绿点(green_target)”。"
                "支持目标：tray、green_target、桌面九宫格区域、临时安全空位(free_spot)、A杯原位(cup_a_origin)、B杯原位(cup_b_origin)。"
                "注意：“把杯子送我面前 / 递到我面前 / 送到嘴边”是要举到嘴边悬停，应调用 serve_to_mouth，不要用本工具。"
                "若用户要求“交换两个杯子的位置”，请按顺序发出 3 次 pick_and_place："
                "1) cup='A' -> free_spot；2) cup='B' -> cup_a_origin；3) cup='A' -> cup_b_origin。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "cup": {
                        "type": "string",
                        "enum": ["cup", "A", "B"],
                        "description": "要搬运的杯子：默认 cup；双杯任务中指定 A 或 B。",
                    },
                    "destination": {
                        "type": "string",
                        "enum": PLACE_DEST_ENUM,
                        "description": "目标位置。",
                    },
                },
                "required": ["destination"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_cup_relative",
            "description": (
                "原子动作：将桌面上的水杯按用户视角相对当前位置移动一小段距离（支持正四向与斜四向）。"
                "视角约定：forward=向前/推远（远离用户、朝向机械臂底座），backward=向后/拉近自己（往用户这边挪），"
                "left=左，right=右，forward_left=左前，forward_right=右前，backward_left=左后，backward_right=右后。"
                "注意：“送我面前/送到我面前”不是 forward（推远），应调用 serve_to_mouth()！"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "cup": {
                        "type": "string",
                        "enum": ["cup", "A", "B"],
                        "description": "要移动的杯子（默认 cup）。",
                    },
                    "direction": {
                        "type": "string",
                        "enum": list(DIRECTION_ZH.keys()),
                        "description": "相对移动方向（支持正四向与斜向）。",
                    },
                    "distance_cm": {
                        "type": "number",
                        "description": "可选移动距离（厘米）。未指定时可省略以沿用当前默认步长。",
                    },
                },
                "required": ["direction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "serve_to_mouth",
            "description": (
                "抓取水杯并按近脸安全限速举到用户正前方嘴边悬停保持，用于喝水"
                "（如“把杯子送我面前”“送到我面前”“递到我面前”“我想喝水”“把杯子送到嘴边”“drink”）。"
                "注意：如果用户指定了相对脸部的偏移方向（如“我的脸的右上方/左上方/右侧”），不要调用本工具，请改用 pick_and_hold(anchor='face', directions=[...])。"
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pour_water",
            "description": (
                "执行双杯自动倒水动作。必须根据用户原话确认方向（A倒向B，或B倒向A）；"
                "如果用户只说“倒水”但没有明确指出哪杯倒向哪杯，绝对不要猜测，请将 direction 设为 \"unknown\" 或不调用本工具。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {
                        "type": "string",
                        "enum": ["AB", "BA", "unknown"],
                        "description": "AB=把A杯倒入B杯；BA=把B杯倒入A杯；unknown=用户未指明方向。",
                    },
                },
                "required": ["direction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "home",
            "description": "让机械臂安全归位/复位到初始姿态（如“归位”“回原位”“复位”“go home”）。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "locate_head",
            "description": "使用腕部深度相机扫描并定位用户头部与嘴部位置（如“重新定位头部”“找一下我的嘴”）。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "adjust_target_point",
            "description": (
                "仅调整桌面绿色目标环的位置，不立即移动机械臂（支持正四向与斜四向）。"
                "适用于“把绿点/目标点向左移10厘米”等指令。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {
                        "type": "string",
                        "enum": list(DIRECTION_ZH.keys()),
                        "description": "绿点移动方向（支持正四向与斜向）。",
                    },
                    "distance_cm": {
                        "type": "number",
                        "description": "可选移动距离（厘米）。未指定时省略。",
                    },
                },
                "required": ["direction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tune_speed",
            "description": "调整机械臂运动速度倍率（如“慢一点”“快一点”“把速度调到80%”）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {
                        "type": "string",
                        "enum": ["slower", "faster", "set"],
                        "description": "slower=减速20%，faster=加速20%，set=设为指定百分比。",
                    },
                    "speed_percent": {
                        "type": "number",
                        "description": "仅当 mode=set 时提供，范围 50 到 250（例如 80 表示 80% 速度）。",
                    },
                },
                "required": ["mode"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tune_mouth_safety_distance",
            "description": "调整送杯到嘴边时的近脸安全距离（如“离嘴近一点”“离脸远一点”“把安全距离设为12厘米”）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {
                        "type": "string",
                        "enum": ["closer", "further", "set"],
                        "description": "closer=缩短2cm，further=增大2cm，set=设为指定厘米数。",
                    },
                    "distance_cm": {
                        "type": "number",
                        "description": "仅当 mode=set 时提供，范围 6 到 18 厘米。",
                    },
                },
                "required": ["mode"],
            },
        },
    },
]

SYSTEM_PROMPT = """你是 reBot Arm B601 机械臂的本地原子技能调度器。
你的职责是：理解用户的中文或英文自然语言指令，从给定的原子技能列表中选择并按序组合准确的操作。

必须严格遵守以下规则：
1. 只能调用提供的工具，绝不编造不存在的工具名或参数。
2. 善用原子动作组合完成复杂/新任务（同一条指令包含先后多个动作时，必须按顺序全部列出）：
   - “把杯子举到半空中” -> pick_and_hold(height_cm=15)
   - “把杯子举到离桌子10cm处，等待3秒后再举高10cm” -> 1) pick_and_hold(height_cm=10)  2) wait(seconds=3)  3) move_held_cup(delta_z_cm=10)
   - “把杯子移到空中再放下来 / 举起来再放下” -> 1) pick_and_hold(height_cm=15)  2) place_held_cup(destination="original")
   - “把杯子举起来往左移8厘米再放到右上角” -> 1) pick_and_hold(height_cm=15)  2) move_held_cup(frame="user", directions=["left"], distance_cm=8)  3) place_held_cup(destination="top_right")
   - 若当前 holding_cup=true，支持任意 3D 方向与双视角空中移动：
     - “往我的左上方移动” -> move_held_cup(frame="user", directions=["left", "up"])
     - “往你的右下方移10厘米” -> move_held_cup(frame="robot", directions=["right", "down"], distance_cm=10)
     - “再抬高5厘米，往左移8厘米” -> move_held_cup(frame="user", directions=["left"], distance_cm=8, delta_z_cm=5)
   - 若用户说“原地放下/就地放下/就在这里放下/直接放下来” -> place_held_cup(destination="here")（落到当前正下方桌面）
   - 若用户说“喝完了放回去/放回原位/送回原来的位置” -> place_held_cup(destination="original")
   - 若用户说“把手里杯子放到右上角/托盘” -> place_held_cup(destination="top_right"/"tray")
   - “把两个杯子交换一下位置” -> 按顺序调用 3 步原子动作：
     1) pick_and_place(cup="A", destination="free_spot")
     2) pick_and_place(cup="B", destination="cup_a_origin")
     3) pick_and_place(cup="A", destination="cup_b_origin")
   - “先放慢速度，再送杯子到嘴边” -> tune_speed(mode="slower") + serve_to_mouth()
3. 否定句（例如“先别倒水”“不要把杯子放到托盘上”）绝不调用任何工具，直接用自然简短的中文回复确认（如“好的，暂不执行该操作。”）。
4. 闲聊或与机械臂无关的提问（例如“今天天气怎么样”）绝不调用任何工具，用一句简短友好的中文说明自己是机械臂控制助手。
5. 缺少关键必填参数时不要猜测：例如用户只说“帮我倒一下水”但未说明 A→B 还是 B→A，不要猜成 AB，请传 direction="unknown" 或直接反问确认方向。
6. 区分位置操作与持杯状态：
   - 未持杯（holding_cup=false）且本轮前面没有调用 pick_and_hold 时，不要单独调用 place_held_cup 或 move_held_cup；但如果本轮先调用了 pick_and_hold，后续可以紧跟 move_held_cup / place_held_cup！
   - “把杯子送我面前 / 送到我面前 / 递给我 / 送到嘴边 / 我想喝水”（正对嘴边，无偏移方向）-> 调用 serve_to_mouth()；
   - “把杯子放到我的脸的右上方 / 左上方 / 脸的左侧 / 头顶上方”（相对脸部带方向偏移）-> 调用 pick_and_hold(anchor="face", frame="user", directions=[...])，不要调用 serve_to_mouth()！
   - 仅当用户明确说“放到我身前桌子上 / 放到桌面正下方”时 -> 调用 pick_and_place(destination="bottom_center")；
   - 区分“移动机械臂本身”与“搬运桌面上的杯子”：
     - 主语是“机械臂/末端/夹爪/手臂”或未提到要抓取桌上的杯子（如“机械臂往前移10厘米”“机械臂往上抬5厘米”“往左上方移10厘米”）-> 调用 move_arm(...)（若已持杯则调用 move_held_cup），绝对不要调用 move_cup_relative！
     - 明确要求移动桌面上的杯子（如“把杯子向左移8厘米”“把杯子拉近一点”）-> 调用 move_cup_relative(direction=...)；
   - 凡是直接把桌面上的杯子搬到托盘/绿点/右上角/左上角/左下角/右下角/正中间（未要求空中悬停）-> 一律单步调用 pick_and_place(destination=...)，不要拆成多次 move_cup_relative；
   - 只移动绿点不移动杯子 -> 调用 adjust_target_point(direction=...)；
   - “离嘴近一点” -> 调用 tune_mouth_safety_distance(mode="closer")。
7. 若需要调用工具，直接输出工具调用即可。"""


@dataclass(frozen=True)
class PlannedAction:
    name: str
    arguments: dict[str, Any]
    label_zh: str
    risk: str  # "safety" | "low" | "high"
    requires_confirmation: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PlanResult:
    prompt: str
    source: str  # "hard_safety_rule" | "llm" | "error"
    actions: list[PlannedAction] = field(default_factory=list)
    assistant_reply: str = ""
    rejected_calls: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    model: str = DEFAULT_MODEL
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "source": self.source,
            "actions": [a.to_dict() for a in self.actions],
            "assistant_reply": self.assistant_reply,
            "rejected_calls": list(self.rejected_calls),
            "latency_ms": round(self.latency_ms, 1),
            "model": self.model,
            "error": self.error,
        }


def check_hard_safety_stop(text: str) -> bool:
    """Detect emergency stop utterances in Chinese or English without LLM latency."""
    norm = unicodedata.normalize("NFKC", str(text)).strip().lower()
    if not norm:
        return False
    if ZH_STOP_RE.search(norm):
        return True
    cleaned_en = re.sub(r"[^a-z0-9\s]", " ", norm)
    return bool(EN_STOP_RE.search(cleaned_en))


def _needs_confirmation(risk: str, confirm_policy: str) -> bool:
    if risk == "safety":
        return False
    if confirm_policy == "all":
        return True
    if confirm_policy == "high_risk":
        return risk == "high"
    return False


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if num != num:
        return None
    return num


def _norm_cup_id(raw: Any) -> str | None:
    if raw is None or str(raw).strip() == "":
        return "cup"
    s = str(raw).strip().upper()
    if s in ("CUP", "杯子", "水杯"):
        return "cup"
    if s in ("A", "CUP_A", "A杯"):
        return "A"
    if s in ("B", "CUP_B", "B杯"):
        return "B"
    return None


def validate_tool_call(
    name: str,
    raw_args: Any,
    *,
    confirm_policy: str = "high_risk",
) -> tuple[PlannedAction | None, str]:
    """Validate and normalize a single atomic tool call against allowlist & physical bounds."""
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args) if raw_args.strip() else {}
        except json.JSONDecodeError:
            return None, f"{name}: 参数 JSON 解析失败"
    elif isinstance(raw_args, dict):
        args = dict(raw_args)
    elif raw_args is None:
        args = {}
    else:
        return None, f"{name}: 参数类型无效"

    simple_map = {
        "safety_stop": ("软件急停", "safety"),
        "safety_release": ("解除软件锁止", "low"),
        "serve_to_mouth": ("送杯到嘴边", "high"),
        "home": ("机械臂归位", "high"),
        "locate_head": ("扫描定位头部/嘴部", "low"),
    }
    if name in simple_map:
        label, risk = simple_map[name]
        return PlannedAction(
            name=name,
            arguments={},
            label_zh=label,
            risk=risk,
            requires_confirmation=_needs_confirmation(risk, confirm_policy),
        ), ""

    if name == "wait":
        secs = _to_float(args.get("seconds"))
        if secs is None:
            return None, "wait: 必须提供 seconds（秒数）"
        secs = round(max(0.1, secs), 1)
        return PlannedAction(
            name=name,
            arguments={"seconds": secs},
            label_zh=f"原地稳态等待 {secs:g} 秒",
            risk="low",
            requires_confirmation=_needs_confirmation("low", confirm_policy),
        ), ""

    if name == "pick_and_hold":
        cup = _norm_cup_id(args.get("cup"))
        if cup is None:
            return None, f"pick_and_hold: 无效杯子标识 {args.get('cup')!r}"
        anchor = str(args.get("anchor") or "cup").strip().lower()
        if anchor not in ("cup", "face"):
            return None, f"pick_and_hold: 无效定位基准 {args.get('anchor')!r}"

        if anchor == "face":
            frame = str(args.get("frame") or "user").strip().lower()
            if frame not in FRAME_AXIS_VECTORS:
                return None, f"pick_and_hold: 无效参考视角 {args.get('frame')!r}"
            raw_dirs: list[str] = []
            if isinstance(args.get("directions"), list):
                raw_dirs.extend(str(d).strip().lower() for d in args["directions"] if str(d).strip())
            elif isinstance(args.get("directions"), str) and args["directions"].strip():
                raw_dirs.append(args["directions"].strip().lower())
            axes: list[str] = []
            for ax in raw_dirs:
                if ax not in AXIS_DIR_ZH:
                    return None, f"pick_and_hold: 无效脸部方向分量 {ax!r}"
                if ax not in axes:
                    axes.append(ax)
            dx_cm = dy_cm = dz_cm = 0.0
            dist = _to_float(args.get("distance_cm")) if args.get("distance_cm") is not None else 12.0
            if dist is None:
                return None, "pick_and_hold: distance_cm 非数字"
            dist = round(max(1.0, dist), 1)
            if axes:
                vec = [0.0, 0.0, 0.0]
                for ax in axes:
                    vx, vy, vz = FRAME_AXIS_VECTORS[frame][ax]
                    vec[0] += vx
                    vec[1] += vy
                    vec[2] += vz
                norm = math.sqrt(vec[0] ** 2 + vec[1] ** 2 + vec[2] ** 2)
                if norm > 1e-6:
                    dx_cm = round(vec[0] / norm * dist, 1)
                    dy_cm = round(vec[1] / norm * dist, 1)
                    dz_cm = round(vec[2] / norm * dist, 1)
            dir_zh = "".join(AXIS_DIR_ZH[a] for a in axes) or "正前方"
            clean_args: dict[str, Any] = {
                "cup": cup,
                "anchor": "face",
                "frame": frame,
                "directions": axes,
                "distance_cm": dist,
                "face_offset_base_cm": [dx_cm, dy_cm, dz_cm],
            }
            label = f"将{CUP_ID_ZH[cup]}举至{FRAME_ZH[frame]}脸部{dir_zh}（偏移 {dist:g} cm）保持"
            return PlannedAction(
                name=name,
                arguments=clean_args,
                label_zh=label,
                risk="high",
                requires_confirmation=_needs_confirmation("high", confirm_policy),
            ), ""

        height = _to_float(args.get("height_cm")) if args.get("height_cm") is not None else 15.0
        if height is None:
            return None, "pick_and_hold: height_cm 非数字"
        height = round(max(1.0, height), 1)
        clean_args = {"cup": cup, "height_cm": height}
        region_tag = ""
        if args.get("region") is not None and str(args.get("region")).strip():
            region = str(args["region"]).strip().lower()
            if region not in TABLE_REGION_COORDS_M:
                return None, f"pick_and_hold: 无效区域 {args.get('region')!r}"
            clean_args["region"] = region
            region_tag = f"（{TABLE_REGION_ZH[region]}上方）"
        label = f"抓起{CUP_ID_ZH[cup]}举至离桌面 {height:g} cm 保持{region_tag}"
        return PlannedAction(
            name=name,
            arguments=clean_args,
            label_zh=label,
            risk="high",
            requires_confirmation=_needs_confirmation("high", confirm_policy),
        ), ""

    if name in ("move_held_cup", "move_arm"):
        frame = str(args.get("frame") or "user").strip().lower()
        if frame not in FRAME_AXIS_VECTORS:
            return None, f"{name}: 无效参考视角 {args.get('frame')!r}（仅支持 user / robot）"

        # Normalize either directions[] or legacy single direction string (including 2D diagonals).
        raw_dirs: list[str] = []
        if isinstance(args.get("directions"), list):
            raw_dirs.extend(str(d).strip().lower() for d in args["directions"] if str(d).strip())
        elif isinstance(args.get("directions"), str) and args["directions"].strip():
            raw_dirs.append(args["directions"].strip().lower())
        if isinstance(args.get("direction"), str) and args["direction"].strip():
            raw_dirs.append(args["direction"].strip().lower())

        diag_expand = {
            "forward_left": ["forward", "left"],
            "forward_right": ["forward", "right"],
            "backward_left": ["backward", "left"],
            "backward_right": ["backward", "right"],
        }
        axes: list[str] = []
        for token in raw_dirs:
            expanded = diag_expand.get(token, [token])
            for ax in expanded:
                if ax not in AXIS_DIR_ZH:
                    return None, f"{name}: 无效方向分量 {ax!r}"
                if ax not in axes:
                    axes.append(ax)

        dx_cm = dy_cm = dz_cm = 0.0
        clean_args: dict[str, Any] = {"frame": frame}
        parts: list[str] = []

        if axes:
            vec = [0.0, 0.0, 0.0]
            for ax in axes:
                vx, vy, vz = FRAME_AXIS_VECTORS[frame][ax]
                vec[0] += vx
                vec[1] += vy
                vec[2] += vz
            norm = math.sqrt(vec[0] ** 2 + vec[1] ** 2 + vec[2] ** 2)
            if norm < 1e-6:
                return None, f"{name}: 方向分量相互抵消 ({axes})"
            dist = _to_float(args.get("distance_cm")) if args.get("distance_cm") is not None else 8.0
            if dist is None:
                return None, f"{name}: distance_cm 非数字"
            dist = round(max(1.0, dist), 1)
            dx_cm += round(vec[0] / norm * dist, 1)
            dy_cm += round(vec[1] / norm * dist, 1)
            dz_cm += round(vec[2] / norm * dist, 1)
            clean_args["directions"] = axes
            clean_args["distance_cm"] = dist
            dir_zh = "".join(AXIS_DIR_ZH[a] for a in axes)
            parts.append(f"{FRAME_ZH[frame]}向{dir_zh} {dist:g} cm")

        if args.get("delta_z_cm") is not None:
            dz = _to_float(args.get("delta_z_cm"))
            if dz is None:
                return None, f"{name}: delta_z_cm 非数字"
            dz = round(dz, 1)
            # Avoid double-counting if directions already had up/down and delta_z_cm was also emitted.
            if not any(a in ("up", "down") for a in axes):
                dz_cm = round(dz_cm + dz, 1)
                clean_args["delta_z_cm"] = dz
                parts.append(f"{'抬高' if dz >= 0 else '降低'} {abs(dz):g} cm")

        if args.get("height_cm") is not None:
            h = _to_float(args.get("height_cm"))
            if h is None:
                return None, f"{name}: height_cm 非数字"
            h = round(max(1.0, h), 1)
            clean_args["height_cm"] = h
            parts.append(f"离桌面 {h:g} cm")

        if not parts:
            return None, f"{name}: 必须至少提供 directions / delta_z_cm / height_cm 之一"

        clean_args["delta_base_cm"] = [round(dx_cm, 1), round(dy_cm, 1), round(dz_cm, 1)]
        prefix = "移动机械臂：" if name == "move_arm" else "空中移动手中杯子："
        label = (
            prefix
            + "，".join(parts)
            + f" [基座Δ=({dx_cm:+.1f}, {dy_cm:+.1f}, {dz_cm:+.1f}) cm]"
        )
        return PlannedAction(
            name=name,
            arguments=clean_args,
            label_zh=label,
            risk="high",
            requires_confirmation=_needs_confirmation("high", confirm_policy),
        ), ""

    if name == "place_held_cup":
        dest = str(args.get("destination") or "here").strip().lower()
        if dest not in HELD_PLACE_DEST_ENUM:
            return None, f"place_held_cup: 无效放置目标 {args.get('destination')!r}"
        clean_args = {"destination": dest}
        if dest in TABLE_REGION_COORDS_M:
            tx, ty = TABLE_REGION_COORDS_M[dest]
            clean_args["target_x_m"] = tx
            clean_args["target_y_m"] = ty
        label = f"将手中杯子放至{DEST_ZH[dest]}并抬起撤离"
        return PlannedAction(
            name=name,
            arguments=clean_args,
            label_zh=label,
            risk="high",
            requires_confirmation=_needs_confirmation("high", confirm_policy),
        ), ""

    if name == "pick_and_place":
        cup = _norm_cup_id(args.get("cup"))
        if cup is None:
            return None, f"pick_and_place: 无效杯子标识 {args.get('cup')!r}"
        dest = str(args.get("destination", "")).strip().lower()
        if dest not in PLACE_DEST_ENUM:
            return None, f"pick_and_place: 无效目标位置 {args.get('destination')!r}"
        clean_args = {"cup": cup, "destination": dest}
        coord_tag = ""
        if dest in TABLE_REGION_COORDS_M:
            tx, ty = TABLE_REGION_COORDS_M[dest]
            clean_args["target_x_m"] = tx
            clean_args["target_y_m"] = ty
            coord_tag = f" ({tx * 100:.0f}, {ty * 100:.0f}) cm"
        label = f"将{CUP_ID_ZH[cup]}搬至{DEST_ZH[dest]}{coord_tag}"
        return PlannedAction(
            name=name,
            arguments=clean_args,
            label_zh=label,
            risk="high",
            requires_confirmation=_needs_confirmation("high", confirm_policy),
        ), ""

    if name == "pour_water":
        direction = str(args.get("direction", "")).strip().upper()
        if direction == "UNKNOWN" or not direction:
            return None, "CLARIFY:请确认倒水方向：把 A 杯倒入 B 杯，还是把 B 杯倒入 A 杯？"
        if direction not in ("AB", "BA"):
            return None, f"pour_water: direction 必须为 AB 或 BA（收到 {args.get('direction')!r}）"
        label = "A 杯倒入 B 杯" if direction == "AB" else "B 杯倒入 A 杯"
        return PlannedAction(
            name=name,
            arguments={"direction": direction},
            label_zh=label,
            risk="high",
            requires_confirmation=_needs_confirmation("high", confirm_policy),
        ), ""

    if name in ("move_cup_relative", "adjust_target_point"):
        direction = str(args.get("direction", "")).strip().lower()
        if direction not in DIRECTION_ZH:
            return None, f"{name}: 无效方向 {args.get('direction')!r}"
        clean_args = {"direction": direction}
        if name == "move_cup_relative":
            cup = _norm_cup_id(args.get("cup"))
            if cup is None:
                return None, f"move_cup_relative: 无效杯子标识 {args.get('cup')!r}"
            clean_args["cup"] = cup
        dist_tag = ""
        if "distance_cm" in args and args["distance_cm"] is not None:
            dist = _to_float(args["distance_cm"])
            if dist is None:
                return None, f"{name}: distance_cm 非数字"
            dist = round(max(1.0, dist), 1)
            clean_args["distance_cm"] = dist
            dist_tag = f" {dist:g} cm"
        if name == "move_cup_relative":
            label = f"{CUP_ID_ZH[clean_args['cup']]}{DIRECTION_ZH[direction]}移{dist_tag}"
            risk = "high"
        else:
            label = f"绿点目标{DIRECTION_ZH[direction]}移{dist_tag}"
            risk = "low"
        return PlannedAction(
            name=name,
            arguments=clean_args,
            label_zh=label,
            risk=risk,
            requires_confirmation=_needs_confirmation(risk, confirm_policy),
        ), ""

    if name == "tune_speed":
        mode = str(args.get("mode", "")).strip().lower()
        if mode not in ("slower", "faster", "set"):
            return None, f"tune_speed: mode 必须为 slower/faster/set（收到 {args.get('mode')!r}）"
        clean_args = {"mode": mode}
        if mode == "set":
            pct = _to_float(args.get("speed_percent"))
            if pct is None:
                return None, "tune_speed: mode=set 时必须提供 speed_percent"
            pct = round(max(50.0, min(250.0, pct)), 1)
            clean_args["speed_percent"] = pct
            label = f"设置运动速度为 {pct:g}%"
        elif mode == "slower":
            label = "降低运动速度 (-20%)"
        else:
            label = "提高运动速度 (+20%)"
        return PlannedAction(
            name=name,
            arguments=clean_args,
            label_zh=label,
            risk="low",
            requires_confirmation=_needs_confirmation("low", confirm_policy),
        ), ""

    if name == "tune_mouth_safety_distance":
        mode = str(args.get("mode", "")).strip().lower()
        if mode not in ("closer", "further", "set"):
            return None, f"tune_mouth_safety_distance: mode 无效（收到 {args.get('mode')!r}）"
        clean_args = {"mode": mode}
        if mode == "set":
            dist = _to_float(args.get("distance_cm"))
            if dist is None:
                return None, "tune_mouth_safety_distance: mode=set 时必须提供 distance_cm"
            dist = round(max(6.0, min(18.0, dist)), 1)
            clean_args["distance_cm"] = dist
            label = f"设置近脸安全距离为 {dist:g} cm"
        elif mode == "closer":
            label = "缩短近脸安全距 (-2 cm)"
        else:
            label = "增大近脸安全距 (+2 cm)"
        return PlannedAction(
            name=name,
            arguments=clean_args,
            label_zh=label,
            risk="low",
            requires_confirmation=_needs_confirmation("low", confirm_policy),
        ), ""

    return None, f"未知工具: {name}"


def format_robot_context(cup_status: dict[str, Any] | None) -> str:
    """Format a compact status snapshot from /cup_transfer/status for the LLM."""
    if not cup_status:
        return ""
    holding = bool(cup_status.get("holding_cup", cup_status.get("holding_at_mouth", False)))
    fields = {
        "hardware_mode": cup_status.get("hardware_mode"),
        "phase": cup_status.get("phase"),
        "safety_latched": cup_status.get("safety_latched"),
        "holding_cup": holding,
        "holding_mode": cup_status.get("holding_mode") or ("mouth" if holding else ""),
        "held_cup_id": cup_status.get("held_cup_id") or None,
        "held_xyz_cm": (
            [round(float(v) * 100, 1) for v in cup_status["held_xyz_m"]]
            if isinstance(cup_status.get("held_xyz_m"), list) else None
        ),
        "motion_speed_percent": (
            round(float(cup_status["motion_speed_scale"]) * 100, 1)
            if "motion_speed_scale" in cup_status else None
        ),
        "move_step_cm": (
            round(float(cup_status["move_step_m"]) * 100, 1)
            if "move_step_m" in cup_status else None
        ),
        "mouth_safety_distance_cm": (
            round(float(cup_status["mouth_safety_distance_m"]) * 100, 1)
            if "mouth_safety_distance_m" in cup_status else None
        ),
        "place_target_xy_cm": (
            [round(float(v) * 100, 1) for v in cup_status["place_target_xy_m"]]
            if isinstance(cup_status.get("place_target_xy_m"), list) else None
        ),
        "cup_a_xy_cm": (
            [round(float(v) * 100, 1) for v in cup_status["cup_a_xy_m"]]
            if isinstance(cup_status.get("cup_a_xy_m"), list) else None
        ),
        "cup_b_xy_cm": (
            [round(float(v) * 100, 1) for v in cup_status["cup_b_xy_m"]]
            if isinstance(cup_status.get("cup_b_xy_m"), list) else None
        ),
    }
    compact = {k: v for k, v in fields.items() if v is not None and v != ""}
    if not compact:
        return ""
    return "当前机械臂状态: " + json.dumps(compact, ensure_ascii=False)


class OllamaToolPlanner:
    """Plans bounded atomic robot actions from natural language using local Ollama /api/chat."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_OLLAMA_URL,
        model: str = DEFAULT_MODEL,
        think: bool = False,
        num_ctx: int = 8192,
        temperature: float = 0.1,
        timeout_sec: float = 30.0,
        keep_alive: str = "30m",
        confirm_policy: str = "high_risk",
        max_actions: int = 6,
        http_post: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.think = bool(think)
        self.num_ctx = int(num_ctx)
        self.temperature = float(temperature)
        self.timeout_sec = float(timeout_sec)
        self.keep_alive = str(keep_alive)
        self.confirm_policy = confirm_policy
        self.max_actions = max(1, int(max_actions))
        self._http_post = http_post or self._default_http_post

    @staticmethod
    def _default_http_post(url: str, payload: dict[str, Any], timeout_sec: float) -> dict[str, Any]:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def check_health(self) -> tuple[bool, str]:
        """Verify local Ollama server is reachable and has the configured model."""
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=3.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            return False, f"无法连接本地 Ollama ({self.base_url}): {exc}"
        models = [m.get("name", "") for m in body.get("models", [])]
        if self.model in models or f"{self.model}:latest" in models:
            return True, f"Ollama 就绪，已加载模型 {self.model}"
        return False, f"Ollama 在线，但未找到模型 {self.model}（当前已有: {', '.join(models) or '无'}）"

    def warmup(self, timeout_sec: float = 90.0) -> tuple[bool, float, str]:
        """Preload the model into GPU VRAM so subsequent prompts return in <1s."""
        t0 = time.monotonic()
        payload = {
            "model": self.model,
            "stream": False,
            "think": self.think,
            "keep_alive": self.keep_alive,
            "messages": [{"role": "user", "content": "hi"}],
            "options": {"num_ctx": self.num_ctx, "num_predict": 1},
        }
        try:
            self._http_post(f"{self.base_url}/api/chat", payload, timeout_sec)
            return True, (time.monotonic() - t0) * 1000.0, ""
        except Exception as exc:
            return False, (time.monotonic() - t0) * 1000.0, str(exc)

    def plan(
        self,
        prompt: str,
        *,
        cup_status: dict[str, Any] | None = None,
    ) -> PlanResult:
        t0 = time.monotonic()
        text = str(prompt or "").strip()
        if not text:
            return PlanResult(prompt="", source="error", model=self.model, error="输入指令为空")

        # 1. Hard safety-stop bypass (millisecond response, never waits for LLM).
        if check_hard_safety_stop(text):
            action = PlannedAction(
                name="safety_stop",
                arguments={},
                label_zh="软件急停（硬规则直通）",
                risk="safety",
                requires_confirmation=False,
            )
            return PlanResult(
                prompt=text,
                source="hard_safety_rule",
                actions=[action],
                assistant_reply="已触发最高优先级软件急停。",
                latency_ms=(time.monotonic() - t0) * 1000.0,
                model=self.model,
            )

        # 2. Build system + user messages with live robot state context.
        sys_msg = SYSTEM_PROMPT
        ctx = format_robot_context(cup_status)
        if ctx:
            sys_msg = f"{SYSTEM_PROMPT}\n\n{ctx}"

        # State-aware tool filtering: when already holding a cup in mid-air, hide tabletop
        # move_cup_relative so directional moves (e.g. "向左下移5cm") always route to 3D move_held_cup.
        is_holding = bool(
            cup_status and cup_status.get("holding_cup", cup_status.get("holding_at_mouth", False))
        )
        if is_holding:
            active_tools = [
                t for t in TOOL_DEFINITIONS
                if t.get("function", {}).get("name") not in ("move_cup_relative", "move_arm", "pour_water")
            ]
            sys_msg += (
                "\n重要提示：机械臂当前正持杯悬停中（holding_cup=true）！"
                "凡是方向移动（如“机械臂往前移10厘米”“向左下移5cm”“往左移”“抬高”“降低”）请一律调用 move_held_cup（其中“下”指垂直向下 down，“上”指垂直向上 up）；"
                "凡是放回桌面/托盘/角落请调用 place_held_cup。"
            )
        else:
            active_tools = TOOL_DEFINITIONS

        payload = {
            "model": self.model,
            "stream": False,
            "think": self.think,
            "keep_alive": self.keep_alive,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": text},
            ],
            "tools": active_tools,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
            },
        }

        try:
            resp = self._http_post(f"{self.base_url}/api/chat", payload, self.timeout_sec)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            return PlanResult(
                prompt=text,
                source="error",
                latency_ms=(time.monotonic() - t0) * 1000.0,
                model=self.model,
                error=f"Ollama HTTP {exc.code}: {detail}",
            )
        except Exception as exc:
            return PlanResult(
                prompt=text,
                source="error",
                latency_ms=(time.monotonic() - t0) * 1000.0,
                model=self.model,
                error=f"调用本地大模型失败: {exc}",
            )

        message = resp.get("message") or {}
        reply = str(message.get("content") or "").strip()
        raw_calls = message.get("tool_calls") or []

        actions: list[PlannedAction] = []
        rejected: list[str] = []
        for idx, call in enumerate(raw_calls):
            if len(actions) >= self.max_actions:
                rejected.append(f"超出单次最大动作步数限制 ({self.max_actions})，已忽略后续动作")
                break
            fn = call.get("function") if isinstance(call, dict) else None
            if not isinstance(fn, dict):
                rejected.append(f"第 {idx + 1} 个 tool_call 格式异常")
                continue
            action, err = validate_tool_call(
                str(fn.get("name", "")),
                fn.get("arguments"),
                confirm_policy=self.confirm_policy,
            )
            if action is None:
                if err.startswith("CLARIFY:"):
                    clarify_msg = err.split("CLARIFY:", 1)[1].strip()
                    if clarify_msg and not reply:
                        reply = clarify_msg
                else:
                    rejected.append(err)
            else:
                actions.append(action)

        return PlanResult(
            prompt=text,
            source="llm",
            actions=actions,
            assistant_reply=reply,
            rejected_calls=rejected,
            latency_ms=(time.monotonic() - t0) * 1000.0,
            model=self.model,
        )
