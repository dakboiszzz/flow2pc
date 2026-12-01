#!/usr/bin/env bash
# Small GOM/Beijing source-NLL sweep using the existing student GPU queue.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export SOURCE_NLL_OUTPUT_ROOT="${SOURCE_NLL_OUTPUT_ROOT:-/data/lthung/flow2pc/distill/source-nll-transport-v1}"
exec bash "$repo_root/scripts/run_source_nll_multidata_7gpu.sh" \
  --phase train --datasets gom beijing --lr-factors 0.5 1 "$@"
