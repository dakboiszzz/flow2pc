"""Evaluation-bank and checkpoint-plan regressions; not executed automatically."""

from pathlib import Path

import numpy as np
import torch

from flow2pc.data.synthetic.knot import Knot
from flow2pc.evaluation.knot_resample import populations
from flow2pc.evaluation import metric_flow


def dataset(tmp_path):
    return Knot(name="knot", root=tmp_path, seed=42,
                params={"size": 120, "samples_per_time": 10, "noise_std": .01,
                        "normalise": False, "whiten": False,
                        "validation_fraction": .1, "test_fraction": .1})


def test_fresh_banks_expand_evaluation_without_mutating_teacher_data(tmp_path):
    original = dataset(tmp_path)
    before = original.contract()
    view, source, contract = populations(original, 1024, 20261127)
    second, second_source, second_contract = populations(original, 1024, 20261127)
    assert original.contract() == before
    assert before["cells_per_time"] == [10] * 120
    assert source.shape == (1024, 2)
    assert all(x.shape == (1024, 2) for x in view.marginals)
    assert view.metadata.model_times == original.metadata.model_times
    assert view.preprocessing == original.preprocessing
    assert contract == second_contract
    torch.testing.assert_close(source, second_source)
    torch.testing.assert_close(view.marginals[60], second.marginals[60])
    assert not torch.equal(source, view.marginals[0])
    assert contract["source_sha256"] != contract["reference_sha256"][0]
    assert view.marginals[60][:, 1].mean() > 1.9
    # A fresh evaluation seed changes reference draws and source draws.
    other, other_source, _ = populations(original, 1024, 20261128)
    assert not torch.equal(source, other_source)
    assert not torch.equal(view.marginals[60], other.marginals[60])


def test_override_expands_both_ode_and_direct_samples_past_saved_ten(monkeypatch, tmp_path):
    original = dataset(tmp_path)
    view, initial, _ = populations(original, 1024, 20261127)
    seen = []

    class Field(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.offset = torch.nn.Parameter(torch.zeros(2))

        def velocity(self, x, t):
            return torch.zeros_like(x)

        def sample(self, count, time):
            seen.append(("direct", count))
            return self.offset.detach().expand(count, 2).clone()

    def fake_rollout(velocity, source, times, settings):
        seen.append(("ode", len(source)))
        return source.cpu()[None].expand(len(times), -1, -1).clone()

    def fake_distances(real, predicted, transport):
        assert len(real) == len(predicted) == 1024
        return {"emd": float(np.linalg.norm(real.mean(0).numpy() - predicted.mean(0).numpy()))}

    monkeypatch.setattr(metric_flow, "_rollout", fake_rollout)
    monkeypatch.setattr(metric_flow, "_distances", fake_distances)
    settings = {"samples": 1024, "batch_size": 64, "metric_space": "dataset",
                "source_split": "all", "reference_split": "all", "time_indices": [0, 60, 119]}
    result = metric_flow.evaluate(Field(), Field(), view, settings, "cpu", initial_population=initial)
    assert [n for role, n in seen if role == "ode"] == [1024, 1024]
    assert sum(n for role, n in seen if role == "direct") == 3 * 1024
    assert all(row["reference_count"] == 1024 for row in result["by_time"].values())
    assert result["protocol"]["initial_population_override"]["available_count"] == 1024


def test_reevaluation_cli_defaults_exclude_gpu3_and_cover_three_mc_seeds(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import reevaluate_knot_students as script

    args = script.parser().parse_args([])
    assert args.samples == 1024 and len(args.seeds) == 3
    assert "3" not in args.gpus.split(",")
    assert args.methods == ["alicfm", "otpfm"]
    assert args.weights == [0., .003, .01, .03, .1]
