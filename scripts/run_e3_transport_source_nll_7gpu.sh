#!/usr/bin/env bash
# Frozen transport students; existing E3 runners and shared GPU queues only.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${FLOW2PC_PYTHON:-/data/nvidia/conda_envs/uffm/bin/python}"
output_root="${TRANSPORT_E3_OUTPUT_ROOT:-/data/lthung/flow2pc/experiments/transport-source-nll-v1}"
gpu_list="${GPUS:-0,1,2,4,5,6,7}"
phase=all
preview=false
while (($#)); do
  case "$1" in
    --dry-run) preview=true; shift ;;
    --phase|--output-root|--gpus)
      if (($# < 2)); then echo "$1 needs a value" >&2; exit 2; fi
      case "$1" in
        --phase) phase="$2" ;;
        --output-root) output_root="$2" ;;
        --gpus) gpu_list="$2" ;;
      esac
      shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
case "$phase" in all|e3_1|e3_2) ;; *) echo '--phase needs all, e3_1 or e3_2' >&2; exit 2 ;; esac
IFS=',' read -r -a devices <<< "$gpu_list"
seen=','
for device in "${devices[@]}"; do
  if [[ ! "$device" =~ ^[0-9]+$ ]] || ((10#$device == 3)); then
    echo 'Use nonnegative physical GPU indices; GPU 3 is excluded.' >&2; exit 2
  fi
  normalized="$((10#$device))"
  if [[ "$seen" == *",$normalized,"* ]]; then echo 'GPU IDs must be distinct.' >&2; exit 2; fi
  seen+="$normalized,"
done
if ((${#devices[@]} < 2)); then
  echo 'The shared queue requires at least two distinct GPUs.' >&2; exit 2
fi
if [[ "$phase" == all ]] && ((${#devices[@]} < 4)); then
  echo 'Both concurrent queues require at least four GPUs, two per pool; or select one --phase.' >&2; exit 2
fi
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ "$phase" == all ]]; then
  split=$(((${#devices[@]} + 1) / 2))
  first=("${devices[@]:0:split}")
  second=("${devices[@]:split}")
  phases=(e3_1 e3_2)
  pools=("$(IFS=,; echo "${first[*]}")" "$(IFS=,; echo "${second[*]}")")
else
  phases=("$phase")
  pools=("$gpu_list")
fi
phase_command() {
  local experiment="$1" pool_ids="$2"
  local -a datasets=(gom) pool=()
  if [[ "$experiment" == e3_1 ]]; then datasets=(beijing gom); fi
  IFS=',' read -r -a pool <<< "$pool_ids"
  run_command=("$python_bin" "$repo_root/scripts/run_experiments.py"
    --experiment "$experiment" --preset-subdir source_nll_transport
    --methods alicfm otpfm --datasets "${datasets[@]}"
    --output-root "$output_root/$experiment" --gpus "$pool_ids"
    --max-parallel "${#pool[@]}" --workers-per-gpu 1 --worker-retries 0
    --threads "${CPU_THREADS_PER_RUN:-4}" --mode "${WANDB_MODE:-online}")
}
for index in "${!phases[@]}"; do
  phase_command "${phases[$index]}" "${pools[$index]}"
  if "$preview"; then "${run_command[@]}" --dry-run
  else "${run_command[@]}" --dry-run >/dev/null; fi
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
  phase_command "$experiment" "${pools[$index]}"
  echo "Launching $experiment on physical GPUs ${pools[$index]}; log: $output_root/_launcher/$experiment.log"
  "${run_command[@]}" >"$output_root/_launcher/$experiment.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
echo "Transport E3 outputs: $output_root/<e3_1|e3_2>/<alicfm|otpfm>/<beijing|gom>/"
exit "$failed"
