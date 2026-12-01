"""Budget regressions; run only with explicit test authorization."""

import sys
from types import SimpleNamespace

import pytest

from flow2pc.utils.gpu_budget import (
    apply_worker_memory_limit, process_memory_bytes, worker_allocation_bytes,
)
from flow2pc.utils.gpu_queue import selected_devices


def test_two_worker_limits_leave_context_headroom():
    assert worker_allocation_bytes(16, 2) == 6_000_000_000
    assert worker_allocation_bytes(16, 1) == 12_000_000_000
    assert worker_allocation_bytes(16, 4) == 2_500_000_000
    assert 4 * worker_allocation_bytes(16, 4) + 6_000_000_000 == 16_000_000_000
    assert worker_allocation_bytes(16, 8) == 1_000_000_000
    assert 8 * worker_allocation_bytes(16, 8) + 8_000_000_000 == 16_000_000_000
    for budget, slots in [(17, 2), (16, 9), (4, 2), (float("nan"), 2), (7, 4), (15, 8)]:
        with pytest.raises(ValueError):
            worker_allocation_bytes(budget, slots)


def test_single_gpu_is_explicit_and_respects_parent_visibility(monkeypatch):
    inventory = {"7": {"uuid": "GPU-seven"}, "3": {"uuid": "GPU-three"}}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-seven")
    assert selected_devices("7", inventory, minimum=1) == ["7"]
    with pytest.raises(ValueError, match="at least two"):
        selected_devices("7", inventory)
    with pytest.raises(ValueError, match="outside"):
        selected_devices("3", inventory, minimum=1)


def test_memory_guard_counts_only_own_workers_on_selected_uuid(monkeypatch):
    import flow2pc.utils.gpu_budget as budget

    monkeypatch.setattr(budget.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=(
        "GPU-seven, 100, 1000\nGPU-seven, 101, 2000\n"
        "GPU-three, 100, 9000\nGPU-seven, 999, 4000\n")))
    assert process_memory_bytes("GPU-seven", {100, 101}) == 3000 * 2**20


def test_allocator_limit_is_applied_before_model_work(monkeypatch):
    calls = []
    cuda = SimpleNamespace(
        get_device_properties=lambda device: SimpleNamespace(total_memory=80_000_000_000),
        set_per_process_memory_fraction=lambda fraction, device: calls.append((fraction, device)))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-seven")
    monkeypatch.setenv("FLOW2PC_BUDGET_GPU_UUID", "GPU-seven")
    monkeypatch.setenv("FLOW2PC_CUDA_MEMORY_LIMIT_BYTES", "6000000000")
    monkeypatch.setenv("FLOW2PC_CUDA_TOTAL_BUDGET_BYTES", "16000000000")
    result = apply_worker_memory_limit("cuda:0")
    assert calls == [(.075, 0)] and result["physical_gpu"] == 7
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-three")
    with pytest.raises(ValueError, match="visibility"):
        apply_worker_memory_limit("cuda:0")
