#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
mkdir -p log/relative_follow
logfile="log/relative_follow/$(date +%Y%m%d-%H%M%S).log"
echo "日志 $logfile"
export PYTHONUNBUFFERED=1
exec ./scripts/check_absolute_follow.sh --relative "$@" > >(tee -a "$logfile") 2>&1
