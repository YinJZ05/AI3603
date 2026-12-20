#!/usr/bin/env bash
# Usage: bash scripts/setup_minerl.sh /path/to/course.whl [new-venv-path]
set -euo pipefail
wheel=$(realpath "${1:?Supply the course MineRL wheel}")
venv=$(realpath -m "${2:-$HOME/ai3603-py38}")
cd "$(dirname "$0")/.."
[[ "$(uname -sm)" == "Linux x86_64" ]] || { echo "Requires x86_64 Linux / WSL2" >&2; exit 1; }
[[ ! -e "$venv" ]] || { echo "Choose a new virtual environment path: $venv" >&2; exit 1; }
echo "23cc9124b72fcb6641a8666174aabac4b98f73ece37645e16193f272770c205d  $wheel" | sha256sum -c -
python3.8 -m venv "$venv"
source "$venv/bin/activate"
python -m pip install pip==24.3.1 setuptools==69.5.1 wheel==0.45.1
python -m pip install --index-url https://download.pytorch.org/whl/cpu --no-deps torch==2.4.1+cpu
python -m pip install -c constraints-minerl.txt -r requirements.txt "$wheel" \
    'typing-extensions>=4.8' sympy networkx fsspec
python -m pip check
source scripts/game_env.sh
python - <<'PY'
from importlib.metadata import version
from survive_day.survive_specs import require_java8
require_java8()
for name in ("minerl", "numpy", "gym", "torch"):
    print(name, version(name))
PY
printf 'Activate with: source "%s/bin/activate"\n' "$venv"
