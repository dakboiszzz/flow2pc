"""Frozen-checkpoint knot evaluation with fresh, independent analytic banks."""

import copy
import math
from pathlib import Path

import numpy as np
import torch

from flow2pc.data.preprocessing import transform
from flow2pc.evaluation.metric_flow import evaluate, from_ali_dataset
from flow2pc.experiments.analytic_knot import array_sha256, parameters


def populations(dataset, count, seed):
    """Preserve the saved curve, grid, noise and affine map; never fit a transform."""
    if type(count) is not int or count < 2 or type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("Use >=2 knot points and a nonnegative seed below 2**31")
    means, noise = parameters(dataset)
    # Namespace 0 is for references, namespace 1 for the ODE initial population.
    references = [mean + np.random.default_rng(np.random.SeedSequence([seed, 0, index])).standard_normal((count, 2)) * noise
                  for index, mean in enumerate(means)]
    source_raw = means[0] + np.random.default_rng(np.random.SeedSequence([seed, 1, 0])).standard_normal((count, 2)) * noise
    view = from_ali_dataset(dataset)
    view.marginals = [transform(values, dataset.preprocessing) for values in references]
    source = transform(source_raw, dataset.preprocessing)
    contract = {
        "protocol": "independent_analytic_knot_benchmark_v1",
        "samples_per_population": count, "seed": seed, "curve_size": len(means),
        "noise_std_raw": noise, "mean_curve_raw": means.tolist(),
        "vertical_shift": "saved knot_means middle branch sin(...)+1",
        "time_coordinates": "saved physical labels and model-normalized times unchanged",
        "metric": "uniform-mass W1, Euclidean costs, both raw coordinates",
        "aggregation": "unweighted mean over all noninitial configured times; no temporal holdout invented",
        "source_law": "fresh analytic earliest marginal, shared by teacher and student ODE",
        "reference_law": "independent fresh analytic marginal at each saved time",
        "initial_law_change": "explicit evaluation-only replacement of finite saved empirical source",
        "row_independence": "no saved train/val/test cells reused; no paired real trajectories",
        "preprocessing": "saved teacher transform reused without fitting",
        "source_sha256": array_sha256(source_raw),
        "reference_sha256": [array_sha256(values) for values in references],
    }
    return view, source, contract


def metrics(report):
    """Keep source time separate and require every noninitial time for a mean."""
    rows = [v for i, v in report["by_time"].items() if int(i) != 0]
    result = {}
    for key in ("teacher_ode_emd", "student_ode_emd", "direct_pc_emd", "direct_pc_teacher_emd"):
        values = [v[key] for v in rows if key in v and math.isfinite(v[key])]
        result[key + "_mean"] = float(np.mean(values)) if len(values) == len(rows) and rows else None
    return result


@torch.no_grad()
def run(request, output, *, device="cuda:0", mode="online"):
    from flow2pc.data.restore import restore_dataset
    from flow2pc.evaluation.entrypoint import _load_student
    from flow2pc.pretrain.runner import load_teacher
    from flow2pc.utils.checkpoint import atomic_json, sha256
    from flow2pc.utils.config import load_config
    from flow2pc.utils.tracking import LocalLogger, log_population_metrics

    output = Path(output)
    if output.exists():
        raise ValueError("Reevaluation output exists; preserve it and choose a new --output-root")
    if sha256(request["checkpoint"]) != request["checkpoint_sha256"]:
        raise ValueError("Selected student checkpoint changed after planning")
    config = load_config(request["config_path"])
    if config != request["config"]:
        raise ValueError("Saved distillation config changed after planning")
    source_config = config["teacher"]
    teacher = load_teacher(source_config["checkpoint"], device,
                           legacy_metadata=source_config.get("legacy_metadata"),
                           generator_checkpoint=source_config.get("generator_checkpoint"))
    if teacher.manifest["checkpoint_sha256"] != request["teacher_sha256"]:
        raise ValueError("Frozen teacher changed after planning")
    dataset = restore_dataset(teacher.manifest["dataset"], teacher.preprocessing,
                              data_root=source_config.get("data_root"))
    # Restore against the original bound dataset BEFORE making any evaluation view.
    student, step = _load_student(request["checkpoint"], teacher, dataset, device)
    view, initial, sampling = populations(dataset, request["samples"], request["seed"])
    settings = request["settings"]
    output.mkdir(parents=True)
    atomic_json(output / "request.json", request)
    atomic_json(output / "sampling.json", sampling)
    atomic_json(output / "status.json", {"status": "running", "training": False})
    tracking = copy.deepcopy(config)
    tracking["output"]["dir"] = str(output)
    tracking["logging"].update(project="flow2pc", mode=mode, name=request["name"])
    logger = LocalLogger(output, tracking)
    try:
        report = evaluate(student, teacher, view, settings, device, output / "eval",
                          initial_population=initial)
        report.update(checkpoint_step=step, analytic_sampling=sampling)
        report.update(metrics(report))
        atomic_json(output / "eval/evaluation.json", report)
        log_population_metrics(logger, report, output=output / "eval")
        errors = {key: value for key, value in report.items() if key.endswith("_error")}
        errors.update({f"time_{i}/{key}": value for i, row in report["by_time"].items()
                       for key, value in row.items() if key.endswith("_error")})
        complete = (len(report["by_time"]) == len(dataset.metadata.model_times) and not errors
                    and all(v is not None for v in metrics(report).values()))
        result = {"status": "complete" if complete else "failed", "request": request,
                  "checkpoint_step": step, "metrics": metrics(report), "errors": errors,
                  "evaluation_report": str(output / "eval/evaluation.json"),
                  "media_manifest": str(output / "eval/media.json"),
                  "sample_bank": str(output / "eval/trajectories.npz"),
                  "original_training_validation_velocity_mse": request["validation_velocity_mse"]}
        atomic_json(output / "results.json", result)
        atomic_json(output / "status.json", {"status": result["status"], "errors": errors})
    except BaseException as error:
        atomic_json(output / "status.json", {"status": "failed", "error": str(error)})
        logger.close(failed=True)
        raise
    logger.close(failed=not complete)
    return 0 if complete else 1
