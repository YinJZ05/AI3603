#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:?actions or choices}
case "$stage" in actions|choices) ;; *) exit 2 ;; esac
source scripts/game_env.sh
out=runs/route4_extended
mkdir -p "$out"
exec 9>"$out/$stage.lock"
flock -n 9 || exit 2
exec >>"$out/$stage.log" 2>&1
for attempt in 1 2 3; do
    date
    if xvfb-run -a python scripts/extend_route4.py "$stage"; then exit 0; fi
    sleep 30
done
exit 1
