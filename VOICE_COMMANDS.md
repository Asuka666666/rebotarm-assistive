# reBot Arm B601 DM 辅助饮水系统 · 英文语音指令表

本文档对应离线 Whisper 英文语音识别模块（`src/rebotarm_voice/rebotarm_voice/assistive_commands.py`），**仿真模式与真机模式共用同一套指令和底层 ROS 2 接口**。

> **使用方式**：启动系统后，等待 RViz 左侧面板「英文语音控制（端侧 Whisper）」显示「离线 Whisper (base, EN) 已就绪」，点击 **「按一下说话」**（单次录音）或 **「持续免手监听」**（全程免触碰，推荐无障碍场景）后直接说出英文口令即可。

---

## 1. 安全控制（最高优先级）

> 急停口令在**任何状态**（包括机械臂正在运动或持续监听期间）均具有最高优先级，不受否定词限制。

| 功能 | 推荐极简词 | 支持的自然说法 | 对应 ROS 2 服务 |
|---|---|---|---|
| **软件急停** | **`stop`** | `halt`、`freeze`、`abort`、`emergency stop`、`stop now`、`stop moving` | `/cup_transfer/safety_stop` |
| **解除锁止** | **`unlock`** | `release`、`release lock`、`release stop`、`resume`、`clear stop` | `/cup_transfer/safety_release` |

---

## 2. 核心饮水与搬运任务

| 功能 | 推荐极简词 | 支持的自然说法 | 对应 ROS 2 服务 |
|---|---|---|---|
| **送杯到嘴边**（近脸限速限距 + 嘴边稳态保持） | **`drink`** | `water`、`drink water`、`mouth`、`to mouth`、`bring cup`、`bring cup to mouth`、`bring me water` | `/cup_transfer/serve_to_mouth` |
| **安全缩回并放回原位**（近脸低速后撤 → 放回桌面/托盘 → 自动回正） | **`retract`** | `done`、`all done`、`I'm done`、`finished`、`finish`、`put back`、`put it back`、`take away`、`return cup`、`pull back` | `/cup_transfer/retract_from_mouth` |
| **夹杯到托盘** | **`tray`** | `to tray`、`on tray`、`move to tray`、`move cup to tray`、`put on tray`、`place on tray` | `/cup_transfer/replay` |
| **移至绿点目标** | **`target`** | `to target`、`move to target`、`move cup to target`、`put there` | `/cup_transfer/move_to_target` |
| **机械臂归位**（若嘴边正端着杯子，自动先放回原位再归位） | **`home`** | `go home`、`return home`、`reset`、`reset arm`、`home arm` | `/cup_transfer/home` |

---

## 3. 四向相对移动（面向机械臂视角 B，支持自定义厘米数）

- **视角定义（用户坐在机械臂对面）**：
  - **向前（推远 / 朝底座）** = `-X`
  - **向后（拉近自己 / 远离底座）** = `+X`
  - **向左（用户左手边）** = `-Y`
  - **向右（用户右手边）** = `+Y`
- **距离参数**：不带数字时按面板当前步长（默认 `8 cm`）；带数字时支持 **`3~20 cm`**（阿拉伯数字或英文数词 `three`~`twenty` 均可）。

| 功能 | 推荐极简词 | 带距离口令示例 | 对应 ROS 2 服务 |
|---|---|---|---|
| **向前移动（推远）** | **`forward`** / `push` | `move forward 10`、`push away 6 centimeters`、`forward ten cm` | `/cup_transfer/move_forward` |
| **向后移动（拉近）** | **`back`** / `closer` | `move back 8`、`pull closer 5 cm`、`backward twelve` | `/cup_transfer/move_backward` |
| **向左移动** | **`left`** | `move left 10`、`go left 8 centimeters`、`shift left five cm` | `/cup_transfer/move_left` |
| **向右移动** | **`right`** | `move right 10`、`go right 8 centimeters`、`shift right twelve cm` | `/cup_transfer/move_right` |

---

## 4. 调整绿色目标点位置（免鼠标语音选点，视角 B）

> 仅移动桌面上的**绿色目标环**（不立即移动机械臂），调整好后再说 **`move to target`** 或 **`target`** 即可把杯子搬过去。不带数字时按当前步长（默认 `8 cm`），带数字支持 `3~20 cm`。

| 功能 | 推荐极简词 | 带距离口令示例 | 对应参数 |
|---|---|---|---|
| **绿点向前（推远）** | **`target forward`** | `target forward 10`、`move target forward 6 cm` | `target_x` (`-X`) |
| **绿点向后（拉近）** | **`target back`** / `target closer` | `target back 8`、`target closer 5 centimeters` | `target_x` (`+X`) |
| **绿点向左** | **`target left`** | `target left 10`、`move target left 8 cm` | `target_y` (`-Y`) |
| **绿点向右** | **`target right`** | `target right 10`、`shift target right five cm` | `target_y` (`+Y`) |

---

## 5. 参数微调

| 功能 | 支持的说法 | 调整效果 | 对应参数 |
|---|---|---|---|
| **降低速度** | **`slower`**、`slow down`、`go slower`、`decrease speed` | 全局速度 `-20%`（最低 `50%`） | `motion_speed_scale` |
| **提高速度** | **`faster`**、`speed up`、`go faster`、`increase speed` | 全局速度 `+20%`（最高 `250%`，近脸段仍强制限速 `≤0.18 rad/s`） | `motion_speed_scale` |
| **缩短近脸安全距** | **`closer to mouth`**、`nearer to mouth`、`decrease safety distance` | 嘴前安全距 `-2 cm`（最低 `6 cm`） | `mouth_safety_distance_m` |
| **增大近脸安全距** | **`further from mouth`**、`farther from mouth`、`increase safety distance` | 嘴前安全距 `+2 cm`（最高 `18 cm`） | `mouth_safety_distance_m` |

---

## 6. 防误触与容错说明

1. **礼貌语自动过滤**：句首可带 `please / can you / could you / help me / robot`，句尾可带 `please / now / thanks / a bit`，不影响识别。
2. **否定与闲聊拦截**：包含 `don't / do not / not / never / cancel / no / what / why / how / wait` 等词时自动忽略（例如 `"don't move to tray"` 不会误动作），**唯有 `stop` 类急停口令始终生效**。
3. **常见短词谐音纠偏**：内置 Whisper 英文短词常见误拼修正（如 `trey → tray`、`retrack → retract`、`sip → drink`、`farther → further`）。
4. **命令行文本测试接口**（免麦克风调试用）：
   ```bash
   ros2 topic pub --once /cup_transfer/voice/simulate_text std_msgs/msg/String "{data: 'bring cup to mouth'}"
   ```
