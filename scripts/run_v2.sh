#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/game_env.sh
mkdir -p runs/paired_v2
exec 9>runs/paired_v2/run.lock
flock -n 9 || exit 2
exec >>runs/paired_v2/collect.log 2>&1
date
for attempt in 1 2 3; do
    if xvfb-run -a python scripts/recollect.py; then
        python scripts/compare_paired.py
        exit 0
    fi
    sleep 35
done
exit 1
