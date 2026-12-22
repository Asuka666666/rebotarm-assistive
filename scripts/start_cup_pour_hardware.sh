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
export ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}"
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

resolve_calib() {
    local name="$1"
    if [[ -f "$PROJECT_DIR/build/$name" ]]; then
        printf '%s' "$PROJECT_DIR/build/$name"
    elif [[ -f "$PROJECT_DIR/config/calibration/$name" ]]; then
        printf '%s' "$PROJECT_DIR/config/calibration/$name"
    else
        printf '%s' "$PROJECT_DIR/build/$name"
    fi
}

USER_SETTINGS="$PROJECT_DIR/build/cup-transfer-user-settings.json"
if [[ ! -f "$USER_SETTINGS" && -f "$PROJECT_DIR/config/calibration/cup-transfer-user-settings.json" ]]; then
    mkdir -p "$PROJECT_DIR/build"
    cp "$PROJECT_DIR/config/calibration/cup-transfer-user-settings.json" "$USER_SETTINGS"
fi

ARGS=(
    "execute_hardware:=true"
    "cup_pair_mode:=true"
    "auto_start:=false"
    "camera_device:=$OVERHEAD_CAM"
    "calibration_file:=$(resolve_calib overhead-table-calibration-current.json)"
    "aruco_layout_file:=$(resolve_calib aruco_table_layout.json)"
    "wrist_camera_device:=auto"
    "wrist_ibvs_calibration_file:=$(resolve_calib wrist-ibvs-calibration.json)"
    "wrist_extrinsics_file:=$(resolve_calib wrist-camera-extrinsics.json)"
    "grasp_close_margin_m:=0.009"
    "grasp_radial_offset_m:=0.0"
    "grasp_z_offset_m:=0.045"
    "place_z_offset_m:=0.037"
    "pour_radial_offset_m:=-0.015"
    "allow_soft_cup_grasp:=true"
    "auto_home_after_transfer:=true"
    "enable_voice:=false"
    "enable_user_vision:=false"
    "user_settings_file:=$USER_SETTINGS"
    "user_settings_profile:=real_dual"
)

STEEP_CAL="$(resolve_calib wrist-ibvs-calibration-45.json)"
if [[ -f "$STEEP_CAL" ]]; then
    ARGS+=("wrist_ibvs_steep_calibration_file:=$STEEP_CAL")
fi

exec ros2 launch rebotarm_assistive_sim cup_transfer.launch.py "${ARGS[@]}" "$@"
