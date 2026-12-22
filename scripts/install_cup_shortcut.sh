#!/usr/bin/env bash
# Install (or remove) the desktop & application-menu shortcut for the cup-transfer / pouring system.
set -eo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
APP_FILENAME="reBotArm_抓杯系统.desktop"
APP_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
DESKTOP_DIR="$(xdg-user-dir DESKTOP 2>/dev/null || true)"

ACTION="install"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --remove)
            ACTION="remove"
            shift
            ;;
        --preview)
            ACTION="preview"
            shift
            ;;
        -h|--help)
            echo "用法: $0 [--preview|--remove]"
            echo "  默认安装桌面与应用菜单快捷方式 (${APP_FILENAME})"
            echo "  --preview  仅打印生成的 .desktop 文件内容，不写入磁盘"
            echo "  --remove   移除桌面与应用菜单中的该快捷方式"
            exit 0
            ;;
        *)
            echo "[错误] 未知参数: $1" >&2
            exit 2
            ;;
    esac
done

if [[ -x /usr/bin/gnome-terminal ]]; then
    EXEC_LINE="/usr/bin/gnome-terminal --title=\"reBotArm 抓杯系统\" -- \"${PROJECT_DIR}/scripts/start_cup_transfer.sh\""
    TERMINAL_FLAG="false"
else
    EXEC_LINE="\"${PROJECT_DIR}/scripts/start_cup_transfer.sh\""
    TERMINAL_FLAG="true"
fi

DESKTOP_CONTENT="[Desktop Entry]
Version=1.0
Type=Application
Name=reBotArm 抓杯系统
Comment=启动夹杯与双杯倒水系统（优先连接真机，未检测到硬件自动回退 MuJoCo + MoveIt 2 + RViz 仿真）
Exec=${EXEC_LINE}
Path=${PROJECT_DIR}
Icon=utilities-terminal
Terminal=${TERMINAL_FLAG}
Categories=Development;Robotics;
StartupNotify=true
"

if [[ "$ACTION" == "preview" ]]; then
    printf '%s' "$DESKTOP_CONTENT"
    exit 0
fi

TARGETS=("$APP_DIR/$APP_FILENAME")
if [[ -n "$DESKTOP_DIR" && -d "$DESKTOP_DIR" && "$DESKTOP_DIR" != "$HOME" ]]; then
    TARGETS+=("$DESKTOP_DIR/$APP_FILENAME")
fi

if [[ "$ACTION" == "remove" ]]; then
    for target in "${TARGETS[@]}"; do
        if [[ -f "$target" ]]; then
            rm -f "$target"
            echo "已移除: $target"
        fi
    done
    exit 0
fi

chmod +x "$PROJECT_DIR/scripts/start_cup_transfer.sh" \
         "$PROJECT_DIR/scripts/start_cup_transfer_dual.sh" \
         "$PROJECT_DIR/scripts/start_cup_transfer_overhead.sh" \
         "$PROJECT_DIR/scripts/start_cup_pour_hardware.sh" \
         "$PROJECT_DIR/scripts/start_cup_pour_sim.sh" \
         "$PROJECT_DIR/scripts/cup_transfer_launcher.py" 2>/dev/null || true

for target in "${TARGETS[@]}"; do
    mkdir -p "$(dirname "$target")"
    printf '%s' "$DESKTOP_CONTENT" > "$target"
    if [[ "$target" == "$DESKTOP_DIR/$APP_FILENAME" ]]; then
        chmod 755 "$target"
        gio set "$target" metadata::trusted true 2>/dev/null || true
    else
        chmod 644 "$target"
    fi
    echo "已安装快捷方式: $target"
done

if [[ ! -f "$PROJECT_DIR/install/setup.bash" ]]; then
    echo ""
    echo "[提示] 尚未检测到 $PROJECT_DIR/install/setup.bash，首次启动前请先编译工作空间："
    echo "  source /opt/ros/jazzy/setup.bash"
    echo "  colcon build --symlink-install --packages-up-to rebotarm_assistive_sim rebotarm_rviz_panel rebotarm_voice rebotarm_vision rebotarm_bringup"
fi
if [[ ! -d "$PROJECT_DIR/build/cup-physics-deps" ]]; then
    echo ""
    echo "[提示] 尚未检测到 $PROJECT_DIR/build/cup-physics-deps，首次启动前请先安装物理仿真依赖："
    echo "  /usr/bin/python3 -m pip install --target build/cup-physics-deps numpy==1.26.4 scipy==1.15.3 mujoco==3.17.0 pyrealsense2"
fi
echo ""
echo "安装完成：双击桌面上的「reBotArm 抓杯系统」即可启动（若 Ubuntu 提示不可信，右键选择“允许运行”）。"
