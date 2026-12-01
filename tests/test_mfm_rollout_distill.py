"""MFM rollout-selection and paired-trajectory contracts; run only on request."""

from types import SimpleNamespace

import pytest
import torch

from flow2pc.distill import rollout_validation as selection
from flow2pc.evaluation import metric_flow


def data(profile="gom"):
    frames = [torch.zeros(3, 1), torch.ones(2, 1), torch.full((4, 1), 2.)]
    return SimpleNamespace(source_info={"profile": profile}, dim=1, times=torch.tensor([0., .5, 1.]),
                           marginals=frames, train_marginals=frames, validation_marginals=frames,
                           observed_indices=[0, 2], heldout_indices=[1], normalization={})


def test_teacher_rollout_uses_observed_validation_and_full_unequal_populations(monkeypatch):
    samples = data()
    protocol = selection.validation_protocol(samples, SimpleNamespace(metadata={"format": "mfm_snapshots_v1"}))
    counts = []
    monkeypatch.setattr(selection, "emd", lambda actual, predicted, order:
                        counts.append((len(actual), len(predicted), order)) or 3.)
    model = SimpleNamespace(velocity=lambda x, t: torch.zeros_like(x))
    score, by_time = selection.validate_rollout(model, samples, protocol, "cpu", 2)
    assert score == 3.
    assert by_time == {2: 3.}
    assert counts == [(4, 3, 2)]


def test_unsupported_selection_protocol_fails_clearly():
    with pytest.raises(ValueError, match="No verified scalar"):
        selection.validation_protocol(data("lidar"), SimpleNamespace(metadata={"format": "mfm_snapshots_v1"}))


def test_paired_trajectory_and_endpoint_errors(monkeypatch):
    samples = data("knot")
    samples.heldout_indices = []
    samples.observed_indices = [0, 1, 2]
    monkeypatch.setattr(metric_flow, "emd", lambda *args, **kwargs: 0.)

    class Student(torch.nn.Module):
        def velocity(self, values, time):
            return torch.ones_like(values)

        def sample(self, count, time):
            return torch.zeros(count, 1)

    teacher = SimpleNamespace(velocity=lambda values, time: torch.zeros_like(values))
    report = metric_flow.evaluate(Student(), teacher, samples,
                                  {"samples": 0, "solver": "euler_fixed", "ode_substeps": 1}, "cpu")
    assert report["by_time"]["1"]["paired_ode_mse"] == pytest.approx(.25)
    assert report["by_time"]["1"]["paired_ode_rmse"] == pytest.approx(.5)
    assert report["paired_ode_trajectory_mse"] == pytest.approx(.625)
    assert report["paired_ode_trajectory_rmse"] == pytest.approx(.625 ** .5)
    assert report["paired_ode_endpoint_mse"] == pytest.approx(1.)
    assert report["paired_ode_endpoint_rmse"] == pytest.approx(1.)
