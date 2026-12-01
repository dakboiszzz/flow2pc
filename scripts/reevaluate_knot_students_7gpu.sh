#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
exec "${FLOW2PC_PYTHON:-/data/nvidia/conda_envs/uffm/bin/python}" \
  "$repo_root/scripts/reevaluate_knot_students.py" \
  --gpus "${GPUS:-0,1,2,4,5,6,7}" --max-parallel "${MAX_PARALLEL:-7}" \
  --mode "${WANDB_MODE:-online}" "$@"
