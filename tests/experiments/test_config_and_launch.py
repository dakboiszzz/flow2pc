"""Config/queue guards; no model work is allowed during previews."""

from pathlib import Path

import pytest

from flow2pc.experiments import parallel
from flow2pc.utils.config import load_config

ROOT = Path(__file__).resolve().parents[2]


def test_all_e3_1_configs_are_evaluation_only_and_have_one_teacher():
    presets = list((ROOT / "configs/experiments/e3_1").rglob("*.yaml"))
    assert presets
    for path in presets:
        config = load_config(path)
        assert config["stage"] == "evaluate"
        assert config["experiment"] == "e3_1"
        assert config["logging"]["project"] == "flow2pc"
        assert config["evaluation"]["levels"] == [.5, .7, .9, .95]
        assert "distillation" not in config and "training" not in config
    with pytest.raises(ValueError, match="stage: evaluate"):
        load_config(presets[0], ["stage=pretrain"])


def test_dry_run_does_not_query_gpu_start_workers_or_write_files(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Metadata preview must not perform runtime work")

    monkeypatch.setattr(parallel, "gpu_inventory", forbidden)
    monkeypatch.setattr(parallel.ExperimentQueue, "run", forbidden)
    monkeypatch.setattr(parallel, "select_student", lambda config: {
        "checkpoint": str(tmp_path / "best.pt"), "run_dir": str(tmp_path / "student"),
        "teacher_sha256": "fixture", "score": 1.,
    })
    output = tmp_path / "preview"
    assert parallel.main(["--dry-run", "--methods", "alicfm", "--datasets", "beijing",
                          "--output-root", str(output)]) == 0
    assert not output.exists()


def test_st_uses_velocity_validation_winner_and_full_heldout_population():
    for method in ("alicfm", "otpfm"):
        config = load_config(ROOT / f"configs/experiments/e3_1/{method}/{method}_st_hclt.yaml")
        assert config["selection"]["metric"] == "validation_selection_score"
        assert config["selection"]["student_roots"] == [
            f"/data/lthung/flow2pc/distill/student-sweep-100/{method}/st"]
        assert config["evaluation"]["time_indices"] == [1]
        assert config["evaluation"]["reference_split"] == "test"
        assert config["evaluation"]["source_split"] == "all"
        assert config["evaluation"]["hdr_representation"] == "full"
        assert config["output"]["dir"].endswith(f"/st-mse-v1/{method}/st")


def test_both_e3_phases_share_one_metadata_only_budgeted_queue(tmp_path, monkeypatch, capsys):
    import json
    from flow2pc.experiments import selection

    def forbidden(*args, **kwargs):
        raise AssertionError("Preview must not query GPUs or start experiment workers")

    monkeypatch.setattr(parallel, "gpu_inventory", forbidden)
    monkeypatch.setattr(parallel.ExperimentQueue, "run", forbidden)
    monkeypatch.setattr(selection, "teacher_contract", lambda source: ({"dataset": {"dim": 2}}, None))
    monkeypatch.setattr(parallel, "select_student", lambda config: {
        "checkpoint": config["selection"]["pinned_checkpoint"], "teacher_sha256": "fixture",
        "score": -.55 if config["teacher"]["name"] == "otpfm" else .01,
        "metric": config["selection"]["metric"],
    })
    output = tmp_path / "preview"
    assert parallel.main(["--experiment", "e3_all", "--preset-subdir", "observed_nll_st",
                          "--datasets", "st", "--output-root", str(output), "--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["gpus"] == "7"
    assert preview["max_parallel"] == 4
    assert preview["gpu_memory_budget_gb"] == 16
    assert preview["worker_allocator_limit_bytes"] == 2_500_000_000
    assert len(preview["runs"]) == 4
    assert len({row["output"] for row in preview["runs"]}) == 4
    assert not output.exists()


def test_observed_nll_st_configs_pin_the_declared_candidates():
    for phase in ("e3_1", "e3_2"):
        for method in ("alicfm", "otpfm"):
            config = load_config(ROOT / f"configs/experiments/{phase}/{method}/observed_nll_st/{method}_st_hclt.yaml")
            selector = config["selection"]
            assert len(selector["student_roots"]) == 1
            assert selector["pinned_checkpoint"] == selector["student_roots"][0] + "/checkpoints/best.pt"
            assert selector["metric"] == ("validation_selection_score" if method == "alicfm" else "validation_objective")
            assert config["evaluation"]["student_inference"] == "direct_pc"
            assert config["evaluation"]["time_indices"] == [1]
            assert config["evaluation"]["reference_split"] == "test"


def test_worker_memory_cap_precedes_runner_import(monkeypatch):
    from types import SimpleNamespace
    from flow2pc import experiments
    from flow2pc.utils import gpu_budget

    calls = []
    monkeypatch.setattr(gpu_budget, "apply_worker_memory_limit", lambda device: calls.append(("cap", device)))

    def module(name):
        calls.append(("import", name))
        return SimpleNamespace(run=lambda config: calls.append(("run", config["experiment"])))

    monkeypatch.setattr(experiments, "import_module", module)
    experiments.run({"device": "cuda:0", "experiment": "e3_2"})
    assert calls == [("cap", "cuda:0"), ("import", "flow2pc.experiments.e3_2.runner"), ("run", "e3_2")]
