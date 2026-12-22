#!/usr/bin/env bash
set -eo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

MODE="dual"
TARGET="real"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            if [[ $# -lt 2 ]]; then
                echo "用法: $0 [--mode overhead|dual] [--sim|--real] [额外 ros2 launch 参数...]" >&2
                exit 2
            fi
            MODE="$2"
            shift 2
            ;;
        --mode=*)
            MODE="${1#--mode=}"
            shift
            ;;
        overhead|dual)
            MODE="$1"
            shift
            ;;
        --sim|sim)
            TARGET="sim"
            shift
            ;;
        --real|real)
            TARGET="real"
            shift
            ;;
        -h|--help)
            echo "用法: $0 [--mode overhead|dual] [--sim|--real] [额外 ros2 launch 参数...]"
            echo "  默认优先连接真机（未检测到真机或顶部相机时自动回退仿真），运行中可在 RViz 面板随时切换"
            echo "  --mode overhead  真机采用纯顶视 ArUco 定位（不启动腕部相机）"
            echo "  --mode dual      真机采用顶视 ArUco + 腕部 IBVS 双重定位（默认）"
            echo "  --real           默认：启动时优先连接真机（未检测到真机自动回退仿真）"
            echo "  --sim            直接以 MuJoCo + MoveIt 2 + RViz 纯仿真模式启动"
            exit 0
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

if [[ "$MODE" != "overhead" && "$MODE" != "dual" ]]; then
    echo "[错误] 不支持的模式: $MODE（可选: overhead / dual）" >&2
    exit 2
fi

# Avoid Conda library conflicts with ROS 2 Jazzy system libraries
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER CONDA_SHLVL

source /opt/ros/jazzy/setup.bash
source "$PROJECT_DIR/install/setup.bash"
export ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}"
export PYTHONPATH="$PROJECT_DIR/build/cup-physics-deps${PYTHONPATH:+:$PYTHONPATH}"

exec /usr/bin/python3 "$PROJECT_DIR/scripts/cup_transfer_launcher.py" \
    --mode "$MODE" --target "$TARGET" "${EXTRA_ARGS[@]}"
