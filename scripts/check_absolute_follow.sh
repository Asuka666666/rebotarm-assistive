#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
export PATH=/usr/bin:/bin
unset PYTHONHOME PYTHONPATH
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=217 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
exec /usr/bin/python3 scripts/absolute_follow.py "$@"
