#!/usr/bin/env bash
# Overnight first-pass density-weight sweep; one existing shared GPU queue.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${FLOW2PC_PYTHON:-/data/nvidia/conda_envs/uffm/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
exec "$python_bin" "$repo_root/scripts/run_source_nll_pilot.py" \
  --nll-scope observed --method both --datasets knot cite5 cite50 cite100 \
  --weights 1.5 0.1 0.5 5 --lr-factors 1 --steps 10000 \
  --gpus 7 --gpu-memory-budget-gb 16 \
  --workers-per-gpu 4 --max-parallel 4 --threads 2 --min-free-gb 4 \
  --output-root "${OBSERVED_NLL_MULTIDATA_OUTPUT_ROOT:-/data/lthung/flow2pc/distill/observed-nll-multidata-overnight-v1}" \
  --mode "${WANDB_MODE:-offline}" "$@"
