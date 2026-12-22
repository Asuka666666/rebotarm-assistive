#!/usr/bin/env bash
set -eo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

# Avoid Conda library conflicts with ROS 2 Jazzy system libraries
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER CONDA_SHLVL

source /opt/ros/jazzy/setup.bash
source "$PROJECT_DIR/install/setup.bash"
export ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}"
export PYTHONPATH="$PROJECT_DIR/build/cup-physics-deps${PYTHONPATH:+:$PYTHONPATH}"

exec /usr/bin/python3 "$PROJECT_DIR/scripts/calibrate_wrist_ibvs_45.py" "$@"
