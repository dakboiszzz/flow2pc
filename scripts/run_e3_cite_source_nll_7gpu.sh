#!/usr/bin/env bash
# Full-model CITE E3 feature queries; existing shared queue, evaluation only.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${FLOW2PC_PYTHON:-/data/nvidia/conda_envs/uffm/bin/python}"
output_root="${CITE_E3_OUTPUT_ROOT:-/data/lthung/flow2pc/experiments/cite-source-nll-v1}"
gpu_list="${GPUS:-0,1,2,4,5,6,7}"
phase=all
preview=false
while (($#)); do
  case "$1" in
    --dry-run) preview=true; shift ;;
    --phase)
      if (($# < 2)); then echo '--phase needs all, e3_1 or e3_2' >&2; exit 2; fi
      phase="$2"; shift 2 ;;
    --output-root)
      if (($# < 2)); then echo '--output-root needs a directory' >&2; exit 2; fi
      output_root="$2"; shift 2 ;;
    --gpus)
      if (($# < 2)); then echo '--gpus needs comma-separated physical IDs' >&2; exit 2; fi
      gpu_list="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
case "$phase" in all|e3_1|e3_2) ;; *) echo '--phase needs all, e3_1 or e3_2' >&2; exit 2 ;; esac
IFS=',' read -r -a devices <<< "$gpu_list"
seen=','
for device in "${devices[@]}"; do
  if [[ ! "$device" =~ ^[0-9]+$ ]] || ((10#$device == 3)); then
    echo 'Use nonnegative physical GPU IDs; GPU 3 is excluded.' >&2; exit 2
  fi
  normalized="$((10#$device))"
  if [[ "$seen" == *",$normalized,"* ]]; then echo 'GPU IDs must be distinct.' >&2; exit 2; fi
  seen+="$normalized,"
done
if [[ "$phase" == all ]] && ((${#devices[@]} < 2)); then
  echo 'Both experiments need at least two GPUs to use disjoint parallel pools.' >&2; exit 2
fi
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}"
phases=()
pools=()
if [[ "$phase" == all ]]; then
  split=$((${#devices[@]} / 2))
  first=("${devices[@]:0:split}")
  second=("${devices[@]:split}")
  phases=(e3_1 e3_2)
  pools=("$(IFS=,; echo "${first[*]}")" "$(IFS=,; echo "${second[*]}")")
else
  phases=("$phase")
  pools=("$gpu_list")
fi
for index in "${!phases[@]}"; do
  experiment="${phases[$index]}"
  IFS=',' read -r -a pool <<< "${pools[$index]}"
  common=(--experiment "$experiment" --preset-subdir source_nll_cite
          --methods alicfm otpfm --datasets cite5 cite50 cite100
          --output-root "$output_root/$experiment" --gpus "${pools[$index]}"
          --max-parallel "${#pool[@]}" --workers-per-gpu 1 --worker-retries 0
          --threads "${CPU_THREADS_PER_RUN:-4}" --mode "${WANDB_MODE:-online}")
  if "$preview"; then
    "$python_bin" "$repo_root/scripts/run_experiments.py" "${common[@]}" --dry-run
  else
    "$python_bin" "$repo_root/scripts/run_experiments.py" "${common[@]}" --dry-run >/dev/null
  fi
done
if "$preview"; then exit 0; fi
mkdir -p "$output_root/_launcher"
pids=()
stop_controllers() {
  for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
  wait || true
  exit 130
}
trap stop_controllers INT TERM
for index in "${!phases[@]}"; do
  experiment="${phases[$index]}"
  IFS=',' read -r -a pool <<< "${pools[$index]}"
  echo "Launching $experiment on physical GPUs ${pools[$index]}; log: $output_root/_launcher/$experiment.log"
  "$python_bin" "$repo_root/scripts/run_experiments.py" \
    --experiment "$experiment" --preset-subdir source_nll_cite \
    --methods alicfm otpfm --datasets cite5 cite50 cite100 \
    --output-root "$output_root/$experiment" --gpus "${pools[$index]}" \
    --max-parallel "${#pool[@]}" --workers-per-gpu 1 --worker-retries 0 \
    --threads "${CPU_THREADS_PER_RUN:-4}" --mode "${WANDB_MODE:-online}" \
    >"$output_root/_launcher/$experiment.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
echo "CITE E3 outputs: $output_root/<e3_1|e3_2>/<alicfm|otpfm>/<cite5|cite50|cite100>/"
exit "$failed"
