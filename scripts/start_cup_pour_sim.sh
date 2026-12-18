#!/usr/bin/env bash
# Simulation only. No discovery or startup of a hardware driver.
set -eo pipefail
cd "$(dirname "$0")/.."
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
source /opt/ros/jazzy/setup.bash
source install/cup_transfer/local_setup.bash
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-220}"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export PYTHONPATH="$PWD/build/cup-physics-deps${PYTHONPATH:+:$PYTHONPATH}"
exec ros2 launch rebotarm_assistive_sim cup_pour.launch.py "$@"
