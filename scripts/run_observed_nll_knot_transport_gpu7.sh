#!/usr/bin/env bash
# 128 fresh students through one budgeted queue; no teacher pretraining.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${FLOW2PC_PYTHON:-/data/nvidia/conda_envs/uffm/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
exec "$python_bin" "$repo_root/scripts/run_source_nll_pilot.py" \
  --nll-scope observed --method both --datasets knot gom beijing \
  --weights 1.5 0.1 0.5 5 --lr-factors 0.25 0.1 0.5 1 \
  --knot-time-features 32 128 --steps 20000 \
  --gpus 7 --gpu-memory-budget-gb 16 \
  --workers-per-gpu 8 --max-parallel 8 --threads 2 --min-free-gb 2 \
  --output-root "${KNOT_TRANSPORT_NLL_OUTPUT_ROOT:-/data/lthung/flow2pc/distill/observed-nll-knot-transport-tune-v1}" \
  --mode "${WANDB_MODE:-offline}" "$@"
