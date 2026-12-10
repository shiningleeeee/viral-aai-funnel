#!/usr/bin/env bash
# Automated isolated environment installer for viral-aai-funnel (Stage-1 + Boltz-2 + optional Chai-1).
# Usage:
#   bash scripts/setup_envs.sh              # Stage-1 + Boltz-2.2.1
#   WITH_CHAI1=1 bash scripts/setup_envs.sh # + isolated Chai-1 v2 venv
# Optional: PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WITH_CHAI1="${WITH_CHAI1:-0}"
CHAI1_VENV="${CHAI1_VENV:-$REPO_ROOT/.venv_chai1}"

if ! command -v conda >/dev/null 2>&1; then
  echo "[ERROR] conda not found on PATH. Install Miniconda or use the provided Dockerfile." >&2
  exit 1
fi

CONDA_BASE="$(conda info --base)"
PIP_FLAGS=()
if [[ -n "${PIP_INDEX_URL:-}" ]]; then
  PIP_FLAGS+=(-i "$PIP_INDEX_URL")
fi

echo "=== [1/3] Creating Stage-1 env (viral_aai_s1, Python 3.12) ==="
conda create -y -n viral_aai_s1 python=3.12
"$CONDA_BASE/envs/viral_aai_s1/bin/pip" install "${PIP_FLAGS[@]}" -r "$REPO_ROOT/requirements/stage1.txt"
"$CONDA_BASE/envs/viral_aai_s1/bin/pip" install --no-deps -e "$REPO_ROOT"

echo "=== [2/3] Creating Stage-2a Boltz-2 env (viral_aai_boltz, Python 3.11) ==="
conda create -y -n viral_aai_boltz python=3.11
"$CONDA_BASE/envs/viral_aai_boltz/bin/pip" install "${PIP_FLAGS[@]}" -r "$REPO_ROOT/requirements/boltz.txt"

if [[ "$WITH_CHAI1" == "1" ]]; then
  echo "=== [3/3] Creating isolated Chai-1 v2 venv ($CHAI1_VENV, reuses Boltz PyTorch/RDKit) ==="
  "$CONDA_BASE/envs/viral_aai_boltz/bin/python" -m venv --system-site-packages "$CHAI1_VENV"
  "$CHAI1_VENV/bin/pip" install "${PIP_FLAGS[@]}" --no-deps -r "$REPO_ROOT/requirements/chai1.txt"
  "$CHAI1_VENV/bin/python" -c "import chai_lab.chai1; print('Chai-1 import OK!')"
else
  echo "=== [3/3] Skipping optional Chai-1 (re-run with WITH_CHAI1=1 to install) ==="
fi

echo ""
echo "Setup complete! Export env vars before calling scripts/run_pipeline.sh:"
echo "  export STAGE1_PY=$CONDA_BASE/envs/viral_aai_s1/bin/python"
echo "  export BOLTZ_BIN=$CONDA_BASE/envs/viral_aai_boltz/bin/boltz"
[[ "$WITH_CHAI1" == "1" ]] && echo "  export CHAI1_PY=$CHAI1_VENV/bin/python"
