"""Direct GoM selection, preserving each teacher's saved holdout protocol."""

import fcntl
import math
from pathlib import Path
from statistics import fmean, pstdev

import torch

from flow2pc.distill.direct_sampling import _sample, tensor_identity
from flow2pc.evaluation.metric_flow import _metric_transform, _rollout, evaluation_seed
from flow2pc.evaluation.ode import emd
from flow2pc.utils.checkpoint import atomic_json, atomic_path, identity, sha256
from flow2pc.utils.experiment_protocols import dataset_tag
from flow2pc.utils.paths import REPO_ROOT

HOLDOUTS = [1, 3, 5, 7]


def validation_protocol(data, teacher, training, evaluation):
    if (dataset_tag(data) != "gom" or data.dim != 2 or len(data.times) != 9
            or list(data.heldout_indices) != HOLDOUTS
            or list(data.observed_indices) != [0, 2, 4, 6, 8]
            or training.get("seed", 42) != 42
            or any(not math.isclose(float(t), i / 8, abs_tol=1e-7) for i, t in enumerate(data.times))
            or evaluation.get("metric_space") != "dataset"
            or evaluation.get("raw_coordinates_float64") is not True
            or evaluation.get("solver") != "euler_fixed"
            or evaluation.get("ode_substeps") != 100):
        raise ValueError("GoM direct tuning requires the saved seed-42 four-holdout raw-coordinate protocol")
    if teacher.metadata.get("method") == "mmfm":
        method, metric, source_indices, policy = "mmfm", "w2", {i: 0 for i in HOLDOUTS}, "full"
    elif (teacher.metadata.get("format") == "mfm_snapshots_v1"
          and teacher.metadata.get("snapshot_identity") == data.source_info.get("identity")):
        method, metric, source_indices, policy = "mfm", "w2", {i: i - 1 for i in HOLDOUTS}, "full"
    else:
        raise ValueError("GoM direct tuning needs a checkpoint-bound MFM or MMFM teacher")
    if ((metric == "w2") != (training.get("selection_metric") == "direct_w2")
            or evaluation.get("transport_w2_population_policy") != policy
            or any(len(data.marginals[i]) != 111 for i in range(9))
            or training.get("direct_validation_samples") != 111
            or any(not len(data.train_marginals[i]) for i in data.observed_indices)
            or any(len(data.train_marginals[i]) for i in HOLDOUTS)):
        raise ValueError("GoM direct protocol differs from the teacher's metric, source or full populations")
    _, space = _metric_transform(data, evaluation)
    if space != "raw_feature_coordinates":
        raise ValueError("GoM metric must use raw feature coordinates")
    return {"version": 1, "selection": f"direct_{metric}", "method": method,
            "time_indices": HOLDOUTS, "source_indices": {str(k): v for k, v in source_indices.items()},
            "model_times": [float(t) for t in data.times],
            "physical_times": data.source_info.get("physical_times"),
            "time_transform": data.source_info.get("time_transform"),
            "metric_space": "dataset", "raw_coordinates_float64": True,
            "space": space, "population_policy": policy,
            "aggregation": "mean_over_four_holdouts", "samples": 111,
            "seeds": training.get("direct_validation_seeds", [1234, 1235, 1236]),
            "report_seeds": training.get("direct_report_seeds", [2026, 2027, 2028]),
            "batch_size": evaluation.get("batch_size", 128),
            "marginal_sha256": {str(i): tensor_identity(data.marginals[i].flatten(1)) for i in range(9)},
            "teacher_solver": {"solver": "euler_fixed", "ode_substeps": 100,
                               "max_nfe": evaluation.get("max_nfe", 50000)},
            "note": "Four temporal holdouts select checkpoints and trials; tuning, not independent test"}


def _inputs(data, protocol):
    values = [x.flatten(1) for x in data.marginals]
    if any(tensor_identity(x) != protocol["marginal_sha256"][str(i)] for i, x in enumerate(values)):
        raise ValueError("GoM marginal identity changed")
    return values


@torch.no_grad()
def validate_direct(student, data, protocol, device):
    values = _inputs(data, protocol)
    transform, space = _metric_transform(data, protocol)
    metric, order = "w2", 2
    previous = student.training
    student.eval()
    try:
        rows = []
        for seed in protocol["seeds"]:
            per_time = {}
            for i in HOLDOUTS:
                predicted = _sample(student, 111, data.times[i], protocol["batch_size"], seed + i, device)
                per_time[str(i)] = emd(transform(values[i]), transform(predicted), order=order)
            rows.append({"seed": seed, metric: fmean(per_time.values()), f"per_time_{metric}": per_time})
        scores = [row[metric] for row in rows]
        if any(not math.isfinite(x) or x < 0 for x in scores):
            raise FloatingPointError("Invalid GoM direct selection score")
        return fmean(scores), {"mean": fmean(scores), "std": pstdev(scores),
                               "replicates": rows, "space": space}
    finally:
        student.train(previous)


def _teacher_baseline(teacher, data, protocol, teacher_data_identity, evaluation, directory, device):
    values = _inputs(data, protocol)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "teacher.pt"
    binding = {"teacher_data_identity": teacher_data_identity, "protocol": protocol}
    if path.exists():
        cached = torch.load(path, map_location="cpu", weights_only=True)
        if (cached.get("binding") != binding
                or cached.get("payload_identity") != identity({k: v for k, v in cached.items() if k != "payload_identity"})):
            raise ValueError("GoM teacher baseline cache differs; use a fresh batch")
    else:
        settings = {**evaluation, **protocol["teacher_solver"], "batch_size": protocol["batch_size"]}
        transform, _ = _metric_transform(data, protocol)
        metric, order = "w2", 2
        scores, point_hashes = {}, {}
        with evaluation_seed(2026, device):
            if protocol["method"] == "mmfm":
                source = values[0]
                times = data.times.to(device=device, dtype=source.dtype)
                paths = _rollout(teacher.velocity, source.to(device), times, settings)
                predicted = {i: paths[i] for i in HOLDOUTS}
            else:
                predicted = {}
                for i in HOLDOUTS:
                    source = values[i - 1]
                    times = data.times[[i - 1, i]].to(device=device, dtype=source.dtype)
                    predicted[i] = _rollout(teacher.velocity, source.to(device), times, settings)[-1]
        for i in HOLDOUTS:
            scores[str(i)] = emd(transform(values[i]), transform(predicted[i]), order=order)
            point_hashes[str(i)] = tensor_identity(predicted[i])
        cached = {"binding": binding, f"per_time_{metric}": scores,
                  metric: fmean(scores.values()), "points_sha256": point_hashes}
        cached["payload_identity"] = identity(cached)
        with atomic_path(path) as temporary:
            torch.save(cached, temporary)
    atomic_json(directory / "teacher.json", {**cached, "cache_sha256": sha256(path)})
    return cached


@torch.no_grad()
def compare_full(student, teacher, data, protocol, teacher_data_identity, evaluation, device, output):
    lock_path = REPO_ROOT / "outputs/.evaluation_locks/direct-full.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    previous = student.training
    student.eval()
    try:
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            baseline = _teacher_baseline(teacher, data, protocol, teacher_data_identity,
                                         evaluation, evaluation["teacher_baseline_dir"], device)
            values = _inputs(data, protocol)
            transform, space = _metric_transform(data, protocol)
            metric, order = "w2", 2
            rows = []
            for seed in protocol["report_seeds"]:
                per_time = {}
                for i in HOLDOUTS:
                    predicted = _sample(student, 111, data.times[i], protocol["batch_size"], seed + i, device)
                    per_time[str(i)] = emd(transform(values[i]), transform(predicted), order=order)
                    with atomic_path(Path(output) / f"direct_samples_time-{i}_seed-{seed}.pt") as temporary:
                        torch.save(predicted, temporary)
                rows.append({"seed": seed, metric: fmean(per_time.values()), f"per_time_{metric}": per_time})
            scores = [r[metric] for r in rows]
            return {"schema_version": 1, "student_selection": f"direct_{metric}",
                    "selection_protocol": protocol, "method": protocol["method"],
                    "space": space, "time_indices": HOLDOUTS,
                    "teacher_data_identity": teacher_data_identity,
                    "teacher": {metric: baseline[metric], f"per_time_{metric}": baseline[f"per_time_{metric}"],
                                "solver": protocol["teacher_solver"]},
                    "student_direct": {f"mean_{metric}": fmean(scores), f"std_{metric}": pstdev(scores),
                                       "replicates": rows},
                    "student_minus_teacher": fmean(scores) - baseline[metric],
                    "comparison": "four full GoM populations under each teacher's saved metric and source",
                    "note": protocol["note"], "preprocessing": data.normalization}
    finally:
        student.train(previous)
