"""Source-density objective regressions; execute only with test authorization."""

from pathlib import Path

import numpy as np
import pytest
import torch

from flow2pc.distill.objectives import (
    anchored_velocity_loss, combined_validation_loss, density_validation_cells, observed_density_batch, source_nll_per_dimension,
    source_validation_cells, validate_observed_density, validate_source_density,
)
from flow2pc.distill.sampling import DistillationBatch
from flow2pc.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


class GaussianStudent(torch.nn.Module):
    dim = 2

    def __init__(self):
        super().__init__()
        self.mean = torch.nn.Parameter(torch.tensor(.3))

    def velocity(self, values, time):
        return self.mean.expand_as(values)

    def log_prob(self, values, time):
        assert time.ndim == 0
        return -.5 * ((values - self.mean).square() + np.log(2 * np.pi)).sum(-1)


class FrozenTeacher(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.), requires_grad=False)
        self.eval()

    def velocity(self, values, time, *, context=None):
        return self.weight.expand_as(values)


def query():
    return DistillationBatch(torch.zeros(3, 2), torch.full((3,), .5))


def test_weighted_objective_and_gradient_match_known_gaussian():
    student, teacher = GaussianStudent(), FrozenTeacher()
    source = torch.full((5, 2), 2.)
    loss, mse, nll = anchored_velocity_loss(student, teacher, query(), weight=.2, source=source)
    assert float(mse) == pytest.approx(.3**2)
    assert float(nll) == pytest.approx(.5 * ((2 - .3)**2 + np.log(2 * np.pi)))
    assert float(loss) == pytest.approx(float(mse + .2 * nll))
    loss.backward()
    assert float(student.mean.grad) == pytest.approx(.6 + .2 * (.3 - 2))
    assert teacher.weight.grad is None and not teacher.training


def test_zero_weight_never_queries_density_or_consumes_rng(monkeypatch):
    student = GaussianStudent()
    def forbidden(*args, **kwargs):
        raise AssertionError("Velocity-only baseline must not evaluate source density")
    monkeypatch.setattr(student, "log_prob", forbidden)
    before = torch.get_rng_state().clone()
    loss, mse, nll = anchored_velocity_loss(student, FrozenTeacher(), query())
    assert loss is mse and nll is None
    assert torch.equal(before, torch.get_rng_state())


def test_validation_weights_partial_batches_and_does_not_change_parameters():
    student = GaussianStudent()
    source = torch.arange(14).reshape(7, 2).float()
    expected = float(source_nll_per_dimension(student, source))
    before = student.mean.detach().clone()
    assert validate_source_density(student, source, 0., 3) == pytest.approx(expected)
    torch.testing.assert_close(student.mean, before)
    assert student.mean.grad is None
    with pytest.raises(ValueError, match="reserved"):
        validate_source_density(student, source[:0], 0., 3)


def test_missing_source_validation_never_falls_back_to_train_or_test_cells():
    training = torch.ones(111, 2)
    empty = torch.empty(0, 2)
    with pytest.raises(ValueError, match="no test fallback"):
        source_validation_cells(training, empty, {}, 0)
    assert source_validation_cells(training, empty, {"source_nll_validation": False}, 0) is None
    with pytest.raises(ValueError, match="initial train"):
        source_validation_cells(empty, empty, {"source_nll_validation": False}, 0)


def test_source_validation_subset_is_reserved_deterministic_and_rng_independent():
    training = torch.full((11, 2), -100.)
    validation = torch.arange(22).reshape(11, 2)
    settings = {"validation_batches": 2, "validation_batch_size": 3}
    before = torch.get_rng_state().clone()
    first = source_validation_cells(training, validation, settings, 4)
    second = source_validation_cells(training, validation, settings, 4)
    assert len(first) == 6
    assert len(torch.unique(first, dim=0)) == 6
    assert torch.all(first[:, None] == validation[None], dim=2).any(dim=1).all()
    torch.testing.assert_close(first, second)
    assert torch.equal(before, torch.get_rng_state())


def test_transport_grid_preserves_frozen_teachers_models_and_native_evaluation(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import run_source_nll_pilot as pilot

    args = pilot.parser().parse_args([
        "--datasets", "gom", "beijing", "--weights", "0", "0.003", "0.01", "0.03", "0.1",
        "--lr-factors", "0.5", "1", "--output-root", str(tmp_path / "transport"),
    ])
    runs = pilot.build_runs(args)
    assert len(runs) == len({r.output for r in runs}) == 40
    for method in ("alicfm", "otpfm"):
        for dataset in ("gom", "beijing"):
            suffix = "_w2" if method == "otpfm" else ""
            base = load_config(ROOT / f"configs/distill/{method}/{method}_{dataset}{suffix}_hclt.yaml")
            group = [r for r in runs if r.dataset == dataset and r.config["teacher"]["name"] == method]
            assert len(group) == 10
            for run in group:
                config = run.config
                assert config["teacher"] == base["teacher"]
                assert config["student"] == base["student"]
                assert config["evaluation"] == base["evaluation"]
                assert config["distillation"]["sampler"] == base["distillation"]["sampler"]
                assert config["distillation"]["validation_scope"] == "heldout_times"
                assert config["distillation"]["source_nll_validation"] is False
                assert config["distillation"]["validation_population_metrics"] is False
                assert config["distillation"]["steps"] == base["distillation"]["steps"]
                assert config["distillation"]["lr"] in {base["distillation"]["lr"] * f for f in (.5, 1.)}
                assert config["logging"]["project"] == "flow2pc"
                assert not run.output.exists()


@pytest.mark.parametrize("flag", ["false", 0, None])
def test_source_validation_opt_out_requires_a_boolean(flag):
    path = ROOT / "configs/distill/alicfm/source_anchor/alicfm_gom_hclt.yaml"
    import json

    with pytest.raises(ValueError, match="source_nll_validation"):
        load_config(path, [f"distillation.source_nll_validation={json.dumps(flag)}"])


@pytest.mark.parametrize("weight", [-1., float("nan"), float("inf"), True])
def test_invalid_weights_fail_in_runtime_and_config(weight):
    with pytest.raises(ValueError, match="source_nll_weight"):
        anchored_velocity_loss(GaussianStudent(), FrozenTeacher(), query(), weight=weight)
    path = ROOT / "configs/distill/alicfm/alicfm_st_hclt.yaml"
    encoded = {float("inf"): ".inf"}.get(weight, str(weight)) if not np.isnan(weight) else ".nan"
    if weight is True:
        encoded = "true"
    with pytest.raises(ValueError, match="source_nll_weight"):
        load_config(path, [f"distillation.source_nll_weight={encoded}"])


def test_positive_weight_requires_training_source_and_checks_finite_density(monkeypatch):
    student = GaussianStudent()
    with pytest.raises(ValueError, match="requires source"):
        anchored_velocity_loss(student, FrozenTeacher(), query(), weight=1.)
    monkeypatch.setattr(student, "log_prob", lambda values, time: torch.full((len(values),), float("nan")))
    with pytest.raises(FloatingPointError, match="log probabilities"):
        source_nll_per_dimension(student, torch.ones(4, 2))


def test_pilot_has_eight_fresh_runs_and_preserves_each_selected_recipe(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import run_source_nll_pilot as pilot

    args = pilot.parser().parse_args(["--output-root", str(tmp_path / "pilot")])
    runs = pilot.build_runs(args)
    assert len(runs) == len({run.output for run in runs}) == 8
    for method in ("alicfm", "otpfm"):
        selected = load_config(ROOT / f"configs/distill/{method}/{method}_st_hclt.yaml")
        group = [run for run in runs if run.config["teacher"]["name"] == method]
        assert {run.config["distillation"]["source_nll_weight"] for run in group} == {0., .01, .1, 1.}
        for run in group:
            assert run.config["teacher"] == selected["teacher"]
            assert run.config["student"] == selected["student"]
            assert run.config["distillation"]["sampler"] == selected["distillation"]["sampler"]
            assert run.config["logging"]["project"] == "flow2pc"
            assert run.output != Path(selected["output"]["dir"])
            assert not run.output.exists()


def test_refinement_grid_changes_only_nll_and_learning_rate(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import run_source_nll_pilot as pilot

    args = pilot.parser().parse_args([
        "--weights", "0", "0.003", "0.01", "0.03", "0.1", "0.3", "1",
        "--lr-factors", "1", "0.3333333333333333", "0.1",
        "--output-root", str(tmp_path / "refinement"),
    ])
    runs = pilot.build_runs(args)
    assert len(runs) == len({r.output for r in runs}) == 42
    for method in ("alicfm", "otpfm"):
        baseline = load_config(ROOT / f"configs/distill/{method}/source_anchor/{method}_st_hclt.yaml")
        group = [r for r in runs if r.config["teacher"]["name"] == method]
        assert len(group) == 21
        assert {r.config["distillation"]["lr"] for r in group} == {
            baseline["distillation"]["lr"] * f for f in args.lr_factors}
        for run in group:
            assert run.config["teacher"] == baseline["teacher"]
            assert run.config["student"] == baseline["student"]
            assert run.config["evaluation"] == baseline["evaluation"]
            expected = dict(baseline["distillation"])
            actual = dict(run.config["distillation"])
            for key in ("source_nll_weight", "lr"):
                expected.pop(key)
                actual.pop(key)
            assert actual == expected
            assert run.config["logging"]["project"] == "flow2pc"
            assert "pc_velocity_weight" not in run.config["distillation"]
            assert f"lr{run.config['distillation']['lr']:g}" in run.name
            assert not run.output.exists()


@pytest.mark.parametrize("factors", [[0.], [-1.], [float("nan")], [float("inf")], [1., 1.]])
def test_refinement_rejects_invalid_lr_factors(monkeypatch, tmp_path, factors):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import run_source_nll_pilot as pilot

    args = pilot.parser().parse_args(["--output-root", str(tmp_path)])
    args.lr_factors = factors
    with pytest.raises(ValueError, match="LR factors"):
        pilot.build_runs(args)


def test_observed_density_samples_real_rows_at_all_observed_times_without_rng_crosstalk():
    pools = [torch.full((3, 2), 10.), torch.empty(0, 2),
             torch.full((7, 2), 20.), torch.full((11, 2), 30.)]
    times = [0., 1 / 3, 2 / 3, 1.]
    rng = torch.Generator().manual_seed(7)
    initial_rng = rng.get_state().clone()
    global_rng = torch.get_rng_state().clone()
    counts = {0: 0, 2: 0, 3: 0}
    first = None
    for _ in range(600):
        values, time, index = observed_density_batch(pools, times, [0, 2, 3], [1], 5, rng)
        if first is None:
            first = (values.clone(), time, index)
        assert time == times[index] and values.shape == (5, 2)
        assert (values == pools[index][0]).all()
        counts[index] += 1
    # Time weighting is uniform, despite unequal population sizes.
    assert all(140 < count < 260 for count in counts.values())
    assert torch.equal(global_rng, torch.get_rng_state())
    rng.set_state(initial_rng)
    replay = observed_density_batch(pools, times, [0, 2, 3], [1], 5, rng)
    torch.testing.assert_close(first[0], replay[0])
    assert first[1:] == replay[1:]
    with pytest.raises(ValueError, match="non-heldout"):
        observed_density_batch(pools, times, [0, 1, 2], [1], 5, rng)


def test_observed_density_validation_averages_times_not_row_counts():
    student = GaussianStudent()
    populations = {0: torch.zeros(3, 2), 2: torch.full((11, 2), 4.)}
    mean, scores = validate_observed_density(student, populations, [0., .5, 1.], 4)
    expected = sum(float(source_nll_per_dimension(student, x, i / 2))
                   for i, x in populations.items()) / 2
    assert mean == pytest.approx(expected)
    assert set(scores) == {"0", "2"} and student.mean.grad is None


def test_observed_st_recipes_preserve_models_and_use_fresh_outputs(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import run_source_nll_pilot as pilot

    args = pilot.parser().parse_args(["--nll-scope", "observed", "--output-root", str(tmp_path)])
    runs = pilot.build_runs(args)
    assert len(runs) == 2 and args.gpus == "7" and args.gpu_memory_budget_gb == 16
    for run in runs:
        method = run.config["teacher"]["name"]
        old = load_config(ROOT / f"configs/distill/{method}/source_anchor/{method}_st_hclt.yaml")
        assert run.config["teacher"] == old["teacher"]
        assert run.config["student"] == old["student"]
        assert run.config["evaluation"] == old["evaluation"]
        assert run.config["distillation"]["sampler"] == old["distillation"]["sampler"]
        assert "source_nll_weight" not in run.config["distillation"]
        assert run.config["distillation"]["observed_nll_weight"] == (.003 if method == "alicfm" else .1)
        assert run.config["distillation"]["checkpoint_selection"] == "validation_objective"
        assert run.config["logging"]["project"] == "flow2pc"
        assert not run.output.exists()


def test_observed_multidata_sweep_preserves_full_models_samplers_and_benchmarks(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import run_source_nll_pilot as pilot

    args = pilot.parser().parse_args([
        "--nll-scope", "observed", "--datasets", "knot", "cite5", "cite50", "cite100",
        "--weights", "1.5", "0.1", "0.5", "5", "--steps", "10000", "--output-root", str(tmp_path),
    ])
    runs = pilot.build_runs(args)
    assert len(runs) == len({r.output for r in runs}) == 32
    # Before moving to the next lambda, both methods cover all four datasets.
    assert {(r.dataset, r.config["teacher"]["name"]) for r in runs[:8]} == {
        (d, m) for d in args.datasets for m in ("alicfm", "otpfm")}
    for run in runs:
        method = run.config["teacher"]["name"]
        old = load_config(ROOT / f"configs/distill/{method}/source_anchor/{method}_{run.dataset}_hclt.yaml")
        cfg = run.config["distillation"]
        assert run.config["teacher"] == old["teacher"]
        assert run.config["student"] == old["student"]
        assert run.config["evaluation"] == old["evaluation"]
        assert cfg["sampler"] == old["distillation"]["sampler"]
        assert cfg["lr"] == old["distillation"]["lr"]
        assert cfg.get("validation_scope") == old["distillation"].get("validation_scope")
        assert cfg.get("student_data") == old["distillation"].get("student_data")
        assert cfg["steps"] == 10000
        assert cfg["observed_nll_weight"] in (1.5, .1, .5, 5.)
        assert cfg["checkpoint_selection"] == "validation_objective"
        assert cfg["validation_population_metrics"] is False
        assert "source_nll_weight" not in cfg and "source_nll_validation" not in cfg
        assert not run.output.exists()


def test_observed_knot_transport_tuning_grid_and_explicit_validation_scope(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import run_source_nll_pilot as pilot

    args = pilot.parser().parse_args([
        "--nll-scope", "observed", "--datasets", "knot", "gom", "beijing",
        "--weights", "1.5", ".1", ".5", "5", "--lr-factors", ".25", ".1", ".5", "1",
        "--knot-time-features", "32", "128", "--steps", "20000", "--output-root", str(tmp_path),
    ])
    runs = pilot.build_runs(args)
    assert len(runs) == len({r.output for r in runs}) == 128
    assert {d: sum(r.dataset == d for r in runs) for d in args.datasets} == {"knot": 64, "gom": 32, "beijing": 32}
    for run in runs:
        c = run.config
        method, dataset = c["teacher"]["name"], run.dataset
        base = load_config(ROOT / f"configs/distill/{method}/source_anchor/{method}_{dataset}_hclt.yaml")
        assert c["teacher"] == base["teacher"]
        assert c["evaluation"] == base["evaluation"]
        assert c["distillation"]["sampler"] == base["distillation"]["sampler"]
        assert c["student"]["params"]["num_latents"] == base["student"]["params"]["num_latents"]
        assert c["distillation"]["checkpoint_selection"] == "validation_objective"
        if dataset == "knot":
            assert c["student"]["params"]["time_embedding_dim"] in (32, 128)
            assert c["distillation"]["student_data"]["samples_per_time"] == 1024
        else:
            assert c["student"] == base["student"]
            assert c["distillation"]["observed_nll_validation_scope"] == "heldout_times"
            assert c["distillation"]["validation_scope"] == "heldout_times"


def test_density_validation_subset_uses_only_explicit_population():
    values = torch.arange(14).reshape(7, 2).float()
    settings = {"validation_batches": 2, "validation_batch_size": 2}
    state = torch.get_rng_state().clone()
    first = density_validation_cells(values, settings, 3)
    assert len(first) == 4
    torch.testing.assert_close(first, density_validation_cells(values, settings, 3))
    assert torch.equal(torch.get_rng_state(), state)
    assert torch.all(first[:, None] == values[None], dim=2).any(dim=1).all()
    with pytest.raises(ValueError, match="no fallback"):
        density_validation_cells(values[:0], settings, 3)


def test_heldout_nll_validation_requires_explicit_matching_velocity_scope():
    config = ROOT / "configs/distill/alicfm/observed_density/alicfm_st_hclt.yaml"
    with pytest.raises(ValueError, match="existing heldout_times"):
        load_config(config, ["distillation.observed_nll_validation_scope=heldout_times"])


@pytest.mark.parametrize("sizes", [[31], [0], [32, 32]])
def test_knot_time_feature_axis_rejects_invalid_sizes(monkeypatch, tmp_path, sizes):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import run_source_nll_pilot as pilot

    args = pilot.parser().parse_args(["--datasets", "knot", "--output-root", str(tmp_path)])
    args.knot_time_features = sizes
    with pytest.raises(ValueError, match="knot-time-features"):
        pilot.build_runs(args)


def test_nll_scopes_cannot_be_silently_combined():
    with pytest.raises(ValueError, match="not both"):
        load_config(ROOT / "configs/distill/alicfm/observed_density/alicfm_st_hclt.yaml",
                    ["distillation.source_nll_weight=0.1"])


def test_combined_selection_keeps_later_density_improvement_despite_worse_velocity():
    early = combined_validation_loss(.03723228815943003, -.0317128865669171, 1.5)
    final = combined_validation_loss(.0574712660163641, -.37200215458869934, 1.5)
    assert early == pytest.approx(-.010337041690945625)
    assert final == pytest.approx(-.5005319658666849)
    assert final < early
    assert combined_validation_loss(.04, None, 0) == .04
    with pytest.raises(ValueError, match="reserved-row"):
        combined_validation_loss(.04, None, 1.5)


def test_combined_selection_schema_and_summary_keep_components_distinct(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import run_source_nll_pilot as pilot

    args = pilot.parser().parse_args(["--nll-scope", "observed", "--output-root", str(tmp_path)])
    run = pilot.build_runs(args)[0]
    run.state = {"best_step": 20000, "best_selection_score": -.5,
                 "best_velocity_selection_score": .057, "best_observed_nll_per_dimension": -.372}
    row = pilot.sweep.result_row(run)
    assert row["validation_velocity_mse"] == .057
    assert row["validation_selection_score"] == -.5
    assert row["checkpoint_selection"] == "validation_objective"
    old = ROOT / "configs/distill/alicfm/source_anchor/alicfm_st_hclt.yaml"
    assert "checkpoint_selection" not in load_config(old)["distillation"]
    with pytest.raises(ValueError, match="requires observed_nll_weight"):
        load_config(old, ["distillation.checkpoint_selection=validation_objective"])
