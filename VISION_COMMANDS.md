# reBot Arm B601 DM 辅助饮水系统 · 手势与面部识别指令表

本文档对应端侧前置视觉交互模块（`src/rebotarm_vision/rebotarm_vision/assistive_vision_node.py`，基于 MediaPipe Hands + FaceMesh），**仿真模式与真机模式共用同一套手势/面部动作与底层 ROS 2 控制接口**。

> **使用方式**：启动系统（`./scripts/start_cup_transfer.sh`）后，在 RViz 左侧面板的 **「手势与面部控制（前置相机）」** 区域，按需点击 **「开启手势控制」** 或 **「开启面部控制」**（两者可独立开关，也可以与 Whisper 英文语音同时使用）。开启后，右侧相机面板的 **「用户交互相机（手势 + 面部）」** 会实时显示带骨架、唇部网格与保持进度条的镜像预览画面；全部关闭后会自动释放前置摄像头。

---

## 1. 手势识别指令（MediaPipe Hands）

- **摄像头自动选择**：默认自动选用本机前置摄像头（自动避开顶部 `JYU2C` 桌视相机和腕部 `RealSense` 相机），真机双相机模式下也不会冲突。
- **防误触机制**：
  - 除 **张掌急停**（竖直正对镜头展开五指并保持约 `0.50 s`，无视普通冷却时间；**仅在机械臂运动中或嘴边持杯时触发**，空闲静止时自动忽略以防举手过渡误锁止）外，其余手势需稳定保持约 `0.85 s`（画面右上角有进度条）才会触发。
  - **边沿触发**：同一手势触发一次后需放下或切换手势才会再次响应，防止举手期间重复执行。
  - 双手同时入镜时，若任意一只手为张掌，立即触发急停；其余双手姿态默认忽略防歧义。

| 手势 | 动作要点 | 功能 | 对应 ROS 2 服务 |
|---|---|---|---|
| **✋ 五指张开** (`open_palm`) | 掌心竖直面向镜头、五指完全伸直（保持 ~0.50 s） | **软件急停（运动中/嘴边持杯时最高优先级）** | `/cup_transfer/safety_stop` |
| **✊ 握拳** (`fist`) | 五指收拢握紧（保持 ~0.85 s） | **解除软件锁止**（仅急停锁止态生效） | `/cup_transfer/safety_release` |
| **👍 竖大拇指** (`thumb_up`) | 其余四指握拢，大拇指竖直向上 | **送杯到嘴边** | `/cup_transfer/serve_to_mouth` |
| **👌 OK 手势** (`ok`) | 拇指与食指指尖捏合，中/无名/小指伸直 | **安全缩回并放回原位** | `/cup_transfer/retract_from_mouth` |
| **✌️ 比耶 / V 字** (`victory`) | 食指与中指伸直，无名指与小指弯曲 | **夹杯到托盘** | `/cup_transfer/replay` |
| **3️⃣ 三指伸出** (`three_fingers`) | 食指+中指+无名指伸直，小指弯曲 | **机械臂归位**（若嘴边持杯则先放回再归位） | `/cup_transfer/home` |
| **☝️ 食指向上** (`point_up`) | 仅食指伸直向上指 | **水杯向前移（推远 / `-X`）** | `/cup_transfer/move_forward` |
| **👇 食指向下** (`point_down`) | 仅食指伸直向下指 | **水杯向后移（拉近 / `+X`）** | `/cup_transfer/move_backward` |
| **👈 食指向左** (`point_left`) | 仅食指伸直指向自己左侧（镜像画面左侧） | **水杯向左移（`-Y`）** | `/cup_transfer/move_left` |
| **👉 食指向右** (`point_right`) | 仅食指伸直指向自己右侧（镜像画面右侧） | **水杯向右移（`+Y`）** | `/cup_transfer/move_right` |

---

## 2. 面部动作交互指令（MediaPipe FaceMesh，无障碍免手控制）

- **自适应基线**：节点会自动平滑跟踪用户的自然中立头姿，不受坐姿轻微偏移或屏幕仰角影响。
- **防误触设计**：说话/短促打哈欠不会触发张嘴（需持续张嘴约 `0.85 s`，且快速转头期间自动抑制张嘴触发）；摇头与点头需在 `1.6 s` 窗口内完成明确的往返摆动（至少 3 次正负峰值）。

| 面部动作 | 动作要点 | 功能 | 对应 ROS 2 服务 |
|---|---|---|---|
| **😮 张嘴保持** (`mouth_open`) | 面向镜头清晰张嘴保持约 `0.85 s`（画面右上角蓝色进度条满格） | **送杯到嘴边**（嘴边已持杯时自动忽略） | `/cup_transfer/serve_to_mouth` |
| **↔️ 左右摇头** (`head_shake`) | 左右明确摇头 1~2 个来回 | **机械臂运动中：立即软件急停**；**嘴边持杯时：安全缩回并放回原位** | `/cup_transfer/safety_stop` 或 `/cup_transfer/retract_from_mouth` |
| **↕️ 上下点头** (`head_nod`) | 上下明确点头 1~2 个来回（闭嘴状态下） | **夹杯到托盘** | `/cup_transfer/replay` |

---

## 3. ROS 2 话题、服务与免相机测试接口

- **状态话题**：`/cup_transfer/vision/state`（`std_msgs/String`，JSON，TRANSIENT_LOCAL）
- **标注图像话题**：`/cup_transfer/vision/annotated_image`（`sensor_msgs/Image`，`bgr8`）
- **开关服务**：
  - `/cup_transfer/vision/toggle_gesture`（`std_srvs/Trigger`）
  - `/cup_transfer/vision/toggle_face`（`std_srvs/Trigger`）
- **命令行模拟测试接口**（无摄像头环境或自动化验证用）：
  ```bash
  # 模拟手势事件
  ros2 topic pub --once /cup_transfer/vision/simulate_event std_msgs/msg/String "{data: 'gesture:thumb_up'}"
  ros2 topic pub --once /cup_transfer/vision/simulate_event std_msgs/msg/String "{data: 'gesture:open_palm'}"

  # 模拟面部事件
  ros2 topic pub --once /cup_transfer/vision/simulate_event std_msgs/msg/String "{data: 'face:mouth_open'}"
  ros2 topic pub --once /cup_transfer/vision/simulate_event std_msgs/msg/String "{data: 'face:head_shake'}"
  ros2 topic pub --once /cup_transfer/vision/simulate_event std_msgs/msg/String "{data: 'face:head_nod'}"
  ```
- **启动参数覆盖示例**：
  ```bash
  # 指定前置摄像头设备并在启动时自动开启手势与面部控制
  ./scripts/start_cup_transfer.sh user_camera_device:=/dev/video0 start_gesture_enabled:=true start_face_enabled:=true
  ```

## 4. 恢复腕部相机的嘴部定位外参

仓库中的 [D435i 外参快照](src/rebotarm_vision/config/wrist-camera-extrinsics.json) 对应本次验证的 B601 DM 夹爪和腕部支架。双相机启动器读取本机的 `build/wrist-camera-extrinsics.json`。在同一台设备重新检出代码或清理构建目录后，可从仓库根目录执行以下命令恢复缺失的配置。已有标定会保留。

```bash
mkdir -p build
if [ ! -e build/wrist-camera-extrinsics.json ]; then
    cp src/rebotarm_vision/config/wrist-camera-extrinsics.json build/wrist-camera-extrinsics.json
fi
```

更换相机、支架或安装角度后需重新标定。先用固定参照物核对基座坐标系下的左右位置和高度，再验证送杯动作。送杯高度微调参数 `serve_z_offset_m` 默认值为 0 米，与桌面抓取补偿 `grasp_z_offset_m` 独立。
