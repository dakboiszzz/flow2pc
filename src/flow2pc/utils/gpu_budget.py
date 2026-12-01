"""Opt-in single-GPU worker limits, without importing Torch in the controller."""

import csv
import os
import subprocess


def worker_allocation_bytes(budget_gb, slots):
    """Split allocator capacity while leaving explicit non-Torch headroom.

    Preserve the previous one-to-four-worker ceilings. Five-to-eight workers
    reserve >=6 GB total and >=1 GB per worker beyond Torch allocations; the
    process-VRAM guard still monitors actual usage, including CUDA contexts.
    These reserves are planning margins, not measured per-process guarantees.
    """
    if not 4 < budget_gb <= 16 or type(slots) is not int or not 1 <= slots <= 8:
        raise ValueError("GPU 7 budget must be >4 and <=16 GB with one to eight workers")
    overhead = (max(4 * 10**9, slots * 1.5 * 10**9) if slots <= 4 else
                max(6 * 10**9, slots * 10**9))
    limit = int((budget_gb * 10**9 - overhead) // slots)
    if limit < 10**9:
        raise ValueError("Requested workers leave less than 1 GB of Torch memory each; reduce concurrency")
    return limit


def apply_worker_memory_limit(device):
    """Set the Torch allocator ceiling before teacher/student allocations.

    CUDA contexts and allocations outside Torch are not covered by this API;
    the controller separately monitors total process VRAM using nvidia-smi.
    """
    value = os.environ.get("FLOW2PC_CUDA_MEMORY_LIMIT_BYTES")
    if value is None:
        return None
    import torch

    if device not in ("cuda", "cuda:0"):
        raise ValueError("Budgeted worker must use its single visible GPU as cuda:0")
    expected = os.environ.get("FLOW2PC_BUDGET_GPU_UUID")
    if not expected or os.environ.get("CUDA_VISIBLE_DEVICES") != expected:
        raise ValueError("Budgeted worker GPU visibility does not match physical GPU 7")
    limit = int(value)
    if not 0 < limit <= 12 * 10**9:
        raise ValueError("Invalid worker CUDA allocation limit")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(limit / total, 1.0), 0)
    return {"physical_gpu": 7, "gpu_uuid": expected, "allocator_limit_bytes": limit,
            "sweep_budget_bytes": int(os.environ["FLOW2PC_CUDA_TOTAL_BUDGET_BYTES"]),
            "note": "Torch allocator ceiling plus controller process-VRAM guard; not hardware isolation"}


def process_memory_bytes(gpu_uuid, pids):
    """Read total compute-process VRAM for this controller's workers only."""
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=10)
    total = 0
    for row in csv.reader(result.stdout.splitlines()):
        if len(row) != 3:
            continue
        uuid, pid, used = [v.strip() for v in row]
        if uuid == gpu_uuid and pid.isdigit() and int(pid) in pids:
            if not used.isdigit():
                raise ValueError("Cannot measure worker GPU memory; stopping budgeted workers")
            total += int(used) * 2**20
    return total
