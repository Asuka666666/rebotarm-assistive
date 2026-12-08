# B601 DM 夹杯转移仿真

RViz 显示同一个 MuJoCo 场景的机械臂关节、杯、桌面和托盘。杯具是 58 g 的空杯模型，使用自由关节、分段杯壁和重力。夹爪依靠指尖接触与摩擦搬运杯子，松开后由托盘支撑。模拟器独立运行，无需 MoveIt 或机械臂驱动。

## ROS 2 Jazzy 启动

在工作空间根目录运行。通过项目内的目录加载 Python 依赖。

```bash
source /opt/ros/jazzy/setup.bash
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

默认会自动执行一次。完成后 RViz 保留最终画面。设 `auto_start:=false` 可先观察初始场景，设 `use_rviz:=false` 可无窗口运行。另一个终端使用同一 ROS 域，可重新布置杯子并回放，或查看当前任务结果：

```bash
ros2 service call /cup_transfer/replay std_srvs/srv/Trigger '{}'
ros2 topic echo /cup_transfer/status --once
```

成功判据包括双侧指尖接触、实际抬升、在托盘内直立、托盘底面接触和停稳。杯具的摩擦系数和几何是仿真假设，可用于桌面任务验证。
