"""Native single-cell teacher/student contracts; run only on explicit request."""

from types import SimpleNamespace

import pytest
import torch

from flow2pc.distill import rollout_validation as validation
from flow2pc.distill import runner
from flow2pc.distill.runner import _identity, verify_loaded_native_single_cell
from flow2pc.evaluation import metric_flow
from flow2pc.pretrain.models.mfm import snapshots
from flow2pc.utils.mfm_source import fingerprint


def test_native_holdout_w1_uses_full_preceding_population(monkeypatch):
    frames = [torch.zeros(3, 2), torch.ones(4, 2), torch.full((5, 2), 2.), torch.full((6, 2), 3.)]
    data = SimpleNamespace(source_info={"dataset": "cite"}, dim=5, marginals=frames,
                           observed_indices=[0, 1, 3], heldout_indices=[2],
                           times=torch.tensor([0., 1 / 3, 2 / 3, 1.]))
    teacher = SimpleNamespace(metadata={"native_single_cell_provenance": {"format": "native"},
                                       "args": {"data_type": "scrna", "data_name": "cite"}})
    protocol = validation.validation_protocol(data, teacher)
    captured = {}

    def rollout(velocity, source, times, settings):
        captured.update(source=source.clone(), times=times.clone(), settings=settings)
        return torch.stack((source, source + 1))

    def emd(reference, predicted, order):
        captured.update(reference=reference.clone(), predicted=predicted.clone(), order=order)
        return .25

    monkeypatch.setattr(validation, "_rollout", rollout)
    monkeypatch.setattr(validation, "emd", emd)
    score, points = validation.validate_rollout(SimpleNamespace(velocity=lambda x, t: x),
                                                data, protocol, "cpu", 128)
    assert score == .25 and points == {2: .25}
    assert torch.equal(captured["source"], frames[1])
    assert torch.equal(captured["reference"], frames[2].double())
    assert captured["times"].tolist() == pytest.approx([1 / 3, 2 / 3])
    assert captured["settings"]["ode_substeps"] == 100 and captured["order"] == 1
    assert "not an independent test" in protocol["note"]


def test_loaded_native_teacher_rejects_wrong_fold_or_data_hash():
    provenance = {"family": "eb", "dim": 5, "seed": 42, "heldout_index": 2,
                  "teacher_settings": {"whiten": True, "sigma": .03, "gamma_current": .125},
                  "data_sha256": "expected"}
    teacher = SimpleNamespace(metadata={"args": {"data_type": "scrna", "data_name": "eb",
        "dim": 5, "seed_current": 42, "t_exclude_current": 2,
        "whiten": True, "sigma": .03, "gamma_current": .125}})
    data = SimpleNamespace(heldout_indices=[2], times=torch.linspace(0, 1, 5),
        source_info={"files": [{"sha256": "expected"}],
                     "labels": ["Day 00-03", "Day 06-09", "Day 12-15", "Day 18-21", "Day 24-27"]})
    verify_loaded_native_single_cell(teacher, data, provenance)
    assert teacher.metadata["native_single_cell_provenance"] == provenance
    teacher.metadata["args"]["t_exclude_current"] = 1
    with pytest.raises(ValueError, match="t_exclude_current"):
        verify_loaded_native_single_cell(teacher, data, provenance)
    teacher.metadata["args"]["t_exclude_current"] = 2
    data.source_info["files"][0]["sha256"] = "changed"
    with pytest.raises(ValueError, match="data changed"):
        verify_loaded_native_single_cell(teacher, data, provenance)


def test_resume_identity_tracks_native_provenance_and_time_grid():
    teacher = SimpleNamespace(metadata={"flow_sha256": "a", "geopath_sha256": "b",
                                       "native_single_cell_provenance": {"data_sha256": "one"}})
    data = SimpleNamespace(source_info={"snapshots_sha256": "data"}, split_indices={},
                           normalization={}, heldout_indices=[1], times=torch.tensor([0., .5, 1.]))
    first = _identity(teacher, data)
    teacher.metadata["native_single_cell_provenance"] = {"data_sha256": "two"}
    assert first != _identity(teacher, data)


def test_trajectory_error_uses_one_initial_source_when_holdout_is_local(monkeypatch):
    frames = [torch.zeros(3, 1), torch.ones(4, 1), torch.full((5, 1), 2.), torch.full((6, 1), 3.)]
    data = SimpleNamespace(source_info={"dataset": "cite"}, dim=1, marginals=frames,
                           validation_marginals=frames, train_marginals=frames,
                           observed_indices=[0, 1, 3], heldout_indices=[2], normalization={},
                           times=torch.tensor([0., 1 / 3, 2 / 3, 1.]))

    class Student(torch.nn.Module):
        def velocity(self, values, time):
            return torch.ones_like(values)

        def sample(self, count, time):
            return torch.zeros(count, 1)

    monkeypatch.setattr(metric_flow, "emd", lambda *args, **kwargs: 0.)
    teacher = SimpleNamespace(velocity=lambda values, time: torch.zeros_like(values))
    report = metric_flow.evaluate(Student(), teacher, data, {
        "samples": 0, "solver": "euler_fixed", "ode_substeps": 1,
        "metric_space": "teacher", "paired_trajectory_from_initial": True,
    }, "cpu")
    assert report["by_time"]["2"]["source_index"] == 1
    assert report["by_time"]["2"]["paired_ode_mse"] == pytest.approx(1 / 9)
    assert report["paired_ode_initial_by_time"]["2"]["mse"] == pytest.approx(4 / 9)
    assert report["paired_ode_trajectory_mse"] == pytest.approx(14 / 27)
    assert report["paired_ode_endpoint_rmse"] == pytest.approx(1.)


def test_native_input_verification_rejects_changed_data_and_pair(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(runner, "audit_reference_source", lambda *args: {"review": "ok"})
    original_source = {"files": {"mfm/file.py": "hash"}, "adapter_files": {}, "revision": "current"}
    monkeypatch.setattr(snapshots, "source_identity", lambda source: original_source)
    runtime = {}
    for name in runner.NATIVE_SINGLE_CELL_RUNTIME_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
        runtime[name] = fingerprint(path)
    data = tmp_path / "input.h5ad"
    data.write_bytes(b"data")
    run = tmp_path / "teacher"
    flow, geo = run / "flow_model/flow.ckpt", run / "geopath_model/geo.ckpt"
    flow.parent.mkdir(parents=True)
    geo.parent.mkdir(parents=True)
    flow.write_bytes(b"flow")
    geo.write_bytes(b"geopath")
    provenance = {"format": runner.NATIVE_SINGLE_CELL_FORMAT, "family": "cite", "dim": 5,
                  "seed": 42, "heldout_index": 1, "teacher_settings": {},
                  "historical_data_identity": "unverified; original data hash not present in inspected run metadata",
                  "historical_source_identity": "unverified; native checkpoint has no saved source-file hashes",
                  "teacher_source_revision": "reviewed", "reference_source_audit": {"review": "ok"},
                  "data_path": str(data), "data_sha256": fingerprint(data),
                  "flow_sha256": fingerprint(flow), "geopath_sha256": fingerprint(geo),
                  "current_source": {**original_source, "runtime_files": runtime}}
    config = {"repo_path": str(tmp_path), "checkpoint_path": str(flow), "geopath_checkpoint": str(geo)}
    runner.verify_native_single_cell_inputs(config, data, 42, provenance)
    geo.write_bytes(b"foreign checkpoint")
    with pytest.raises(ValueError, match="geopath checkpoint checksum"):
        runner.verify_native_single_cell_inputs(config, data, 42, provenance)
    geo.write_bytes(b"geopath")
    data.write_bytes(b"changed data")
    with pytest.raises(ValueError, match="data file differs"):
        runner.verify_native_single_cell_inputs(config, data, 42, provenance)
