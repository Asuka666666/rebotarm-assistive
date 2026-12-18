# B601 DM 夹杯转移仿真

RViz 显示同一个 MuJoCo 场景的机械臂关节、杯、桌面和托盘。杯高 104 mm，杯口外径 75 mm、杯底外径 50 mm，按线性锥度建模为中空圆台。模型沿用 58 g 的空杯质量，壁厚和摩擦系数使用仿真假设。杯子使用自由关节，夹爪依靠指尖接触与摩擦搬运杯子，松开后由托盘支撑。默认复用 DM 真机的 MoveIt 2 + OMPL 配置。MoveIt 生成带时间戳的关节轨迹，MuJoCo 用同一轨迹验证抓取和放置。纯仿真可以独立于机械臂运行。

默认试抓位在杯底以上约 70 mm，模型该处外径约 67 mm。这个高度在仿真中给夹爪外壳留出了避开杯沿的空间。真机夹取前需要实测夹持处外径和夹指有效净开口。

## 双杯倒水预演（仅仿真）

完成下方 ROS 2 工作空间构建后，从项目根目录执行 `./scripts/start_cup_pour_sim.sh`。默认使用两只空杯的测量快照，A 位于 (399.13, −88.88) mm，B 位于 (390.38, 123.89) mm。程序只启动 MuJoCo 预演节点、机器人状态发布器和 RViz，不连接真机。新检出代码或修改入口后需重新构建此包。

RViz 选择 Interact 工具，点击桌前绿色 **A->B** 或蓝色 **B->A**，从源杯上方开始预演。**RESET** 可中断并恢复初始状态。运行中切换方向会被拒绝。也可以在同一 ROS 域用 `std_srvs/srv/Trigger` 调用 `/cup_pour/ab`、`/cup_pour/ba` 和 `/cup_pour/reset`，通过 `/cup_pour/status` 查看执行结果。启动脚本默认使用 ROS 域 220，已设置 ROS_DOMAIN_ID 时沿用该值。

如需用新杯位，在同一 ROS 域按 [双杯定位说明](../rebotarm_vision/README.md#双杯定位只读) 启动顶部相机节点，再执行 `./scripts/start_cup_pour_sim.sh use_vision:=true`。点击方向按钮时，取最近 0.5 秒内同一批次至少三帧有效双杯观测。逐帧计算 B − A，再取各分量中位数。A→B 用源杯中心加上该向量，B→A 则减去该向量。缺杯、标定失效或批次变化都会清空观测窗口。启动后锁定快照，防止遮挡导致目标漂移。

预演默认用顶视源杯中心。节点参数 `sim_source_delta_m` 默认 `[0.0, 0.0]`，用于模拟源杯视觉定位修正，单位为米。程序将每帧相对向量到中位向量的最大距离与窗口内最大标定敏感度相加，作为是否复核的参考。该值超过 10 mm 或缺少敏感度数据时，RViz 会显示 `CHECK-B` 或 `CHECK-A`，空杯仿真仍可运行。这个筛查值不能保证落点精度。

`plan_relative_pour` 仅做 MoveIt 预规划，调用原有 `plan_from_pregrasp` 完成抓取与放回。调用方必须提供同一次观测的源杯口精定位结果 `refined_source_xy`，有复核提示时还需提供接收杯口实测中心 `verified_receiver_xy`。两者均为 `base_link` 下补偿前的 XY 坐标，单位为米。抓取补偿只交给原规划器。此入口未接入真机腕部相机或执行器。

预演用逐点逆解生成夹取、直立搬运、绕杯沿倾斜 95°、回正和放回的关节路径。两只杯子均为自由刚体，抓取依赖接触与摩擦。程序检查接收杯位移、两杯碰撞、搬运姿态、实际倾角、倾角超 45° 时最低杯沿到目标点的三维距离（上限 15 mm）、杯沿到接收杯口实际中心的水平距离（上限 10 mm）和放回误差。`/cup_pour/status` 中的 `peak lip XY` 表示仿真中该水平距离的最大值。预演未模拟液体、带水负载或从真机当前姿态到预抓位的运动，也不向控制器发送轨迹。

## 60 cm 方桌

`base_link` 原点取在机械臂底座中心的桌面高度，沿桌面从底座指向桌内为 `+X`，面向桌内时左手方向为 `+Y`。底座距近边 9 cm，沿这条边居中。桌面中心为 `(0.21, 0, 0) m`，工作区为 `X ∈ [-0.09, 0.51] m`、`Y ∈ [-0.30, 0.30] m`，桌面为 `Z = 0`。桌板厚度暂沿用 46 mm 的仿真值，外轮廓按方形近似。MuJoCo 碰撞体与 RViz 桌面使用同一尺寸。杯和托盘需要完整放在桌面内，同时通过逆解和扫掠碰撞检查。

## 俯视摄像头

MuJoCo 场景中的 `table_overhead` 是用于后续视觉验证的固定相机参考位姿。镜头对准桌面中心、垂直向下，位置约为 `(0.21, 0, 0.90) m`。若镜头垂直视场角为 45°，该高度在桌面上覆盖约 0.75 m。实装时应以实际视频模式验证四角、杯和托盘都入镜，采用独立支架固定。

先让机械臂停在能露出取放区域的观察位，定位完再执行。检验放置结果前先移开托盘上方的机械臂。实装后标定相机内参，用已知的桌面标记点估计相机相对于 `base_link` 的位姿。桌面平面映射适用于同一高度的目标点。若从杯口定位杯子，使用已知杯口高度对应的平面，或用深度测量恢复三维点。 [OpenCV 相机标定](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) · [OpenCV 平面映射](https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html)

## ROS 2 Jazzy 启动

在工作空间根目录运行。通过项目内的目录加载 Python 依赖。

```bash
source /opt/ros/jazzy/setup.bash
sudo apt install ros-jazzy-moveit-ros-move-group ros-jazzy-moveit-planners-ompl \
  ros-jazzy-moveit-kinematics ros-jazzy-moveit-configs-utils ros-jazzy-moveit-simple-controller-manager
/usr/bin/python3 -m pip install --target build/cup-physics-deps \
  numpy==1.26.4 scipy==1.15.3 mujoco==3.17.0
colcon --log-base log/cup_transfer build --symlink-install \
  --build-base build/cup_transfer --install-base install/cup_transfer \
  --packages-up-to rebotarm_assistive_sim
source install/cup_transfer/local_setup.bash
export PYTHONPATH="$PWD/build/cup-physics-deps${PYTHONPATH:+:$PYTHONPATH}"
export ROS_DOMAIN_ID=212
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 launch rebotarm_assistive_sim cup_transfer.launch.py \
  cup_x:=0.32 cup_y:=-0.135 tray_x:=0.35 tray_y:=0.135
```

坐标以 `base_link` 为基准，单位为米。杯初始底面接近桌面 `z=0`，托盘底面上表面为 `z=0.008`。示例坐标位于仿真可达范围内。新坐标需要通过桌面布置、逆解和模型碰撞检查。

打开 RViz 后点击「一键夹杯到托盘」。设 `auto_start:=true` 可在输入就绪后自动运行一次，设 `use_rviz:=false` 可无窗口运行。同一 ROS 域下也可通过命令触发任务和查看结果。

```bash
ros2 service call /cup_transfer/replay std_srvs/srv/Trigger '{}'
ros2 topic echo /cup_transfer/status --once
```

成功判据包括双侧指尖接触、实际抬升、在托盘内直立、托盘底面接触和停稳。杯具的摩擦系数和几何是仿真假设，可用于桌面任务验证。

## 用真机关节和相机预演

`sync_hardware:=true` 用真机关节作为规划起点。RViz 的半透明模型显示真机反馈，实色模型显示 MuJoCo。可以用 `hardware_joint_states_topic` 指定只读反馈源。准备好俯视相机标定后，启动示例中的设备名和文件使用现场的实际路径。

```bash
ros2 launch rebotarm_assistive_sim cup_transfer.launch.py \
  sync_hardware:=true \
  camera_device:=/dev/v4l/by-id/usb-JoyandAI_JYU2C-2083_JYU2C-2083-2602021-video-index0 \
  calibration_file:=build/overhead-table-calibration-candidate.json
```

相机由 launch 启动时会采用橙色杯标记检测，托盘口沿高度默认按 20 mm 投影，可用 `tray_rim_height_m` 修改。已有标定检测节点时，可省略相机参数并传入 `vision_topic:=/tabletop/detections`。起点存在碰撞时，面板会给出碰撞连杆。已经无碰撞的起点会根据腕部姿态选取夹杯方向，实际执行的关节轨迹仍由 MoveIt 规划。

相机模式下，RViz 空闲场景跟随最新的标定检测。检测过期的物体会从场景中隐藏，面板会提示缺少哪一个目标。俯视相机移位后需要重新标定相对于桌面和机械臂底座的位姿。

配置了 `camera_device` 时，俯视相机窗口默认随 RViz 一起打开。可用 `show_camera_preview:=false` 关闭预览。任务状态和停机原因显示在 RViz 侧栏。

## 真机与仿真同步

让 DM 驱动在同一个 ROS 域提供 `/rebotarm/joint_states`、`/rebotarm/arm_status`、`/rebotarm/follow_joint_trajectory`、`/rebotarm/gripper/command` 和 `/rebotarm/safety_stop`。使用官方驱动前结束占用串口的只读采样程序。驱动在线后，在上面的相机启动命令加入 `execute_hardware:=true`，然后点击「一键夹杯到托盘」。

每次点击「一键夹杯到托盘」或通过 `auto_start` 触发真机任务时，先检查低速回正路径，再把六个臂关节移动到 MoveIt 的 `home` 姿态（各轴 `0 rad`）。控制器返回成功后，任务还会用新的关节反馈确认每轴偏差在 `0.015 rad`（约 `0.86°`）内，并用回正后拍摄的画面重新定位杯子和托盘，然后规划夹取。

回正起点离零位每轴不超过 `0.25 rad` 时，回正路径可接受 MoveIt 报出的初始接触，`link2/link4` 上限为 `3 mm`，`link2/link5` 上限为 `5 mm`。这段路径逐点使用 MoveIt 三角网格判断自碰撞，原有接触在到达零位时必须解除。深度相对起点增加超过 `0.5 mm`、出现新接触或已经解除的接触再次出现都会中止。MuJoCo 同时检查机械臂与桌面、杯子、托盘的接触。夹取规划继续使用原有的 MoveIt 碰撞检查。MuJoCo 预演对六轴零位附近的 `link2/link4` 和腕部的 `link4/link6` 凸网格接触使用小幅容差。关节反馈明显超出模型限位时，任务会提示检查零位标定。

第三轴靠近折叠零位时接受最高 `+0.035 rad` 的反馈。回正用原始读数检查从实测位置回到模型限位的路径，发送给控制器的第三轴目标仍在原厂 URDF 的范围内。

夹取轨迹先通过 MuJoCo 检查。执行时真机控制器与 MuJoCo 按段使用同一份时间轨迹。夹爪分小步收拢，在杯径对应的位置范围内确认持续夹持负载后再抬杯。达到本次最小开口仍无负载时停止任务。搬运结束后用俯视图确认杯子在托盘内。

红色「急停（软件）」冻结并锁止仿真，同时向在线的真机驱动发停止请求。现场仍需保留物理急停。确认现场安全后点击「解除软件锁止」，由真机驱动检查状态并确认解除，随后可重新发起任务。

真机模式下，RViz 的「归位」按钮仅执行六轴低速回零。归位根据真机关节反馈规划，检查机械臂自碰撞和固定桌面，相机离线时也可使用。按下前确认人员、线缆、杯子和托盘均已离开运动范围。夹取任务忙碌或归位服务离线时按钮不可用。

真机空闲且软件锁止已解除时，RViz 的「电机使能」和「电机失能」按钮可切换关节和夹爪的使能状态。失能前先可靠支撑机械臂并卸下悬空载荷。面板根据真机驱动反馈显示使能状态。

DM 夹爪的最大开口指令由 `rebotarm_hardware.yaml` 的 `position_limits.max_open` 限制，数值为电机角度。`max_open_finger_m` 是该电机角度下对应的单边夹指位置，由俯视画面估算。夹杯任务和 RViz 用此点修正位置零偏，保持原有齿条传动比例。任务开始运动前会读取驱动的实际限位并检查开合行程。重新安装夹指后应重新核对这两个值。
