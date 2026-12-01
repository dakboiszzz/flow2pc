#!/usr/bin/env bash
# Four frozen-checkpoint evaluations in ONE shared GPU-7 budgeted queue.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${FLOW2PC_PYTHON:-/data/nvidia/conda_envs/uffm/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
exec "$python_bin" "$repo_root/scripts/run_experiments.py" \
  --experiment e3_all --preset-subdir observed_nll_st \
  --datasets st --methods alicfm otpfm \
  --gpus 7 --gpu-memory-budget-gb 16 \
  --workers-per-gpu 4 --max-parallel 4 --threads 2 \
  --output-root "${ST_OBSERVED_NLL_E3_OUTPUT_ROOT:-/data/lthung/flow2pc/experiments/st-observed-nll-v1}" \
  --mode "${WANDB_MODE:-online}" "$@"
