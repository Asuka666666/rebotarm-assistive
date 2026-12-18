#!/usr/bin/env bash
# Hardware dry-pour stack (top camera cup-pair + wrist D435i IBVS + MoveIt 2 + safety stop).
# Does NOT start or enable the motor driver automatically; start driver.launch.py separately
# (recommended: start_enabled:=false) and explicitly call /cup_transfer/enable before
# triggering /cup_transfer/pour_ab or /cup_transfer/pour_ba.
set -eo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER CONDA_SHLVL

source /opt/ros/jazzy/setup.bash
source "$PROJECT_DIR/install/setup.bash"
export PYTHONPATH="$PROJECT_DIR/build/cup-physics-deps${PYTHONPATH:+:$PYTHONPATH}"

OVERHEAD_CAM=""
for candidate in /dev/v4l/by-id/*JYU2C*video-index0; do
    if [[ -e "$candidate" ]]; then
        OVERHEAD_CAM="$candidate"
        break
    fi
done

if [[ -z "$OVERHEAD_CAM" ]]; then
    echo "[错误] 未找到顶部相机 (JoyandAI JYU2C-2083)，请检查 USB 连接。" >&2
    exit 1
fi

ARGS=(
    "execute_hardware:=true"
    "cup_pair_mode:=true"
    "auto_start:=false"
    "camera_device:=$OVERHEAD_CAM"
    "calibration_file:=$PROJECT_DIR/build/overhead-table-calibration-current.json"
    "aruco_layout_file:=$PROJECT_DIR/build/aruco_table_layout.json"
    "wrist_camera_device:=auto"
    "wrist_ibvs_calibration_file:=$PROJECT_DIR/build/wrist-ibvs-calibration.json"
    "wrist_extrinsics_file:=$PROJECT_DIR/build/wrist-camera-extrinsics.json"
    "grasp_close_margin_m:=0.009"
    "grasp_radial_offset_m:=0.0"
    "grasp_z_offset_m:=0.045"
    "place_z_offset_m:=0.037"
    "pour_radial_offset_m:=-0.015"
    "allow_soft_cup_grasp:=true"
    "auto_home_after_transfer:=true"
    "enable_voice:=false"
    "enable_user_vision:=false"
    "user_settings_file:=$PROJECT_DIR/build/cup-transfer-user-settings.json"
    "user_settings_profile:=real_dual"
)

if [[ -f "$PROJECT_DIR/build/wrist-ibvs-calibration-45.json" ]]; then
    ARGS+=("wrist_ibvs_steep_calibration_file:=$PROJECT_DIR/build/wrist-ibvs-calibration-45.json")
fi

exec ros2 launch rebotarm_assistive_sim cup_transfer.launch.py "${ARGS[@]}" "$@"
