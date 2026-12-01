#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${FLOW2PC_PYTHON:-/data/nvidia/conda_envs/uffm/bin/python}"
if [[ "${1:-}" == "--otpfm-tune" ]]; then
  shift
  # Selected OTP recipe LR is .002: factors give .0002, .0005, .001, .002.
  sweep_args=(--method otpfm --weights 0.1 0.3 0.5 1 1.5 0.03 --lr-factors 0.1 0.25 0.5 1)
  default_output_root="/data/lthung/flow2pc/distill/st-otpfm-observed-nll-lr-sweep-v1"
else
  sweep_args=(--method both --weights 0.1 0.3 0.5 1 1.5 2 3 5 10 0.03 0.01 0.003)
  default_output_root="/data/lthung/flow2pc/distill/st-observed-nll-sweep-v2-combined"
fi
exec "$python_bin" "$repo_root/scripts/run_source_nll_pilot.py" \
  --nll-scope observed --datasets st "${sweep_args[@]}" \
  --gpus 7 --gpu-memory-budget-gb 16 \
  --workers-per-gpu 4 --max-parallel 4 --threads 2 --min-free-gb 4 \
  --output-root "${ST_OBSERVED_NLL_OUTPUT_ROOT:-$default_output_root}" \
  --mode "${WANDB_MODE:-online}" "$@"
