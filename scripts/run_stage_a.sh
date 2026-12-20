#!/usr/bin/env bash
# WSL: bash scripts/run_stage_a.sh /path/to/minerl-0.4.4-cp38-cp38-linux_x86_64.whl
set -euo pipefail
wheel=${1:-}
if [[ -n "$wheel" ]]; then wheel=$(realpath "$wheel"); fi
cd "$(dirname "$0")/.."
source scripts/game_env.sh
if [[ -n "$wheel" ]]; then
    echo "23cc9124b72fcb6641a8666174aabac4b98f73ece37645e16193f272770c205d  $wheel" | sha256sum -c -
    python -m pip install "$wheel"
fi
python - <<'PY'
from importlib.metadata import version
from survive_day.survive_specs import require_java8
require_java8()
if version("minerl") != "0.4.4":
    raise SystemExit("Expected MineRL 0.4.4")
PY

run="runs/stage_a/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$run/eval"
echo "Stage A output: $run"
MINERL_DEBUG_LOG=1 xvfb-run -a python - <<'PY'
from survive_day import make_env
env = make_env(2000, action_repeat=8, strip_reward=True)
try:
    obs = env.reset()
    _, _, _, info = env.step(env.action_space.no_op())
    print("REAL_ENV_STEP_OK", sorted(obs), info["survival_steps"])
finally:
    env.close()
PY
xvfb-run -a python scripts/collect_hierarchy.py --run "$run" --steps 3000 --episodes 20 | tee "$run/collect.log"
for agent in noop daytime random_macro; do
    xvfb-run -a python scripts/mcrl.py eval --agent "$agent" --workers 1 \
        --run "$run/eval" --out "$run/eval/$agent.json" | tee "$run/$agent.log"
done
