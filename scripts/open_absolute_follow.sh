#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
mkdir -p log/absolute_follow
logfile="log/absolute_follow/$(date +%Y%m%d-%H%M%S).log"
echo "日志 $logfile"
export PYTHONUNBUFFERED=1
exec ./scripts/check_absolute_follow.sh --follow > >(tee -a "$logfile") 2>&1
