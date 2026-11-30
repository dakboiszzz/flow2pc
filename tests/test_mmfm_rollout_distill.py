"""Contracts for MMFM teacher-protocol student selection."""

from types import SimpleNamespace

import pytest
import torch

from flow2pc.distill import rollout_validation as rollout


def data(profile, holdouts, dim=5):
    return SimpleNamespace(source_info={"profile": profile}, dim=dim, heldout_indices=holdouts)


def test_single_cell_selection_uses_holdout_and_teacher_evaluation_settings(monkeypatch):
    dataset = data("cite5", [1])
    teacher = SimpleNamespace(metadata={"method": "mmfm"})
    settings = {"samples": 128, "seed": 1234, "ode_substeps": 16, "metric_space": "dataset"}
    protocol = rollout.validation_protocol(dataset, teacher, settings)
    assert protocol["time_indices"] == [1]
    assert protocol["settings"] == {**settings, "time_indices": [1]}
    seen = {}

    def fake_evaluate(student, model, received_data, received_settings, device):
        seen.update(student=student, model=model, data=received_data, settings=received_settings, device=device)
        return {"by_time": {"1": {"teacher_ode_emd": 2.5}}}

    monkeypatch.setattr(rollout, "evaluate", fake_evaluate)
    model = object()
    value, points = rollout.validate_rollout(model, dataset, protocol, "cpu", 128)
    assert value == 2.5 and points == {1: 2.5}
    assert seen["model"] is model and seen["data"] is dataset
    assert seen["settings"] == protocol["settings"] and seen["student"] is None


def test_gom_uses_w2_and_unreviewed_st_is_rejected(monkeypatch):
    teacher = SimpleNamespace(metadata={"method": "mmfm"})
    dataset = data("gom", [1, 3], dim=2)
    protocol = rollout.validation_protocol(dataset, teacher, {"samples": 128})
    monkeypatch.setattr(rollout, "evaluate", lambda *a: {"by_time": {
        "1": {"teacher_ode_w2": 1.0}, "3": {"teacher_ode_w2": 3.0}}})
    assert rollout.validate_rollout(object(), dataset, protocol, "cpu", 128) == (2.0, {1: 1.0, 3: 3.0})
    with pytest.raises(ValueError, match="No reviewed scalar"):
        rollout.validation_protocol(data("st", [1], dim=2), teacher, {})


@pytest.mark.parametrize("profile,count,kind", [
    ("knot", 120, "knot_validation_w1"),
    ("lidar", 2, "lidar_validation_w1"),
])
def test_knot_and_lidar_use_saved_observed_row_protocol(profile, count, kind):
    dataset = data(profile, [], dim=2 if profile == "knot" else 3)
    dataset.times = list(range(count))
    protocol = rollout.validation_protocol(dataset, SimpleNamespace(metadata={"method": "mmfm"}), {})
    assert protocol["kind"] == kind
    assert protocol["source_split"] == protocol["reference_split"] == "validation"
    assert protocol["steps_per_interval"] == 100
    assert protocol["time_indices"] == list(range(1, count))


@pytest.mark.parametrize("time", [0.125, torch.tensor(0.125, dtype=torch.float64)])
def test_rollout_time_is_cast_to_state_dtype(time):
    values = torch.ones(2, 2, dtype=torch.float32)

    class Model:
        def velocity(self, state, model_time):
            assert model_time.dtype == state.dtype
            assert model_time.device == state.device
            return state * model_time

    assert torch.equal(rollout._velocity_at_state_dtype(Model(), values, time), values * 0.125)
