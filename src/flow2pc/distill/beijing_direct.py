"""Direct PC W2 selection on Beijing's four temporal holdouts."""

import fcntl
import math
from pathlib import Path
from statistics import fmean, pstdev

import torch

from flow2pc.distill.direct_sampling import _sample, tensor_identity
from flow2pc.evaluation.metric_flow import _metric_transform, _rollout, evaluation_seed
from flow2pc.evaluation.ode import emd, fixed_subset
from flow2pc.utils.checkpoint import atomic_json, atomic_path, identity, sha256
from flow2pc.utils.experiment_protocols import dataset_tag
from flow2pc.utils.paths import REPO_ROOT

HOLDOUTS = [2, 5, 8, 11]


def validation_protocol(data, teacher, training, evaluation):
    if (dataset_tag(data) != "beijing" or data.dim != 1 or len(data.times) != 13
            or list(data.heldout_indices) != HOLDOUTS or list(data.observed_indices)
            != [i for i in range(13) if i not in HOLDOUTS]
            or training.get("seed", 42) != 42
            or not torch.allclose(data.times.double(), torch.linspace(0, 1, 13).double(), atol=1e-7)
            or evaluation.get("metric_space") != "dataset"
            or evaluation.get("raw_coordinates_float64") is not True
            or evaluation.get("transport_w2_population_policy") != "truncate"
            or evaluation.get("solver") != "dopri5"
            or evaluation.get("tolerance") != 1e-5):
        raise ValueError("Beijing direct W2 requires the saved 1D seed-42/four-holdout raw-coordinate protocol")
    if teacher.metadata.get("method") == "mmfm":
        method = "mmfm"
    elif (teacher.metadata.get("format") == "mfm_snapshots_v1"
          and teacher.metadata.get("snapshot_identity") == data.source_info.get("identity")):
        method = "mfm"
    else:
        raise ValueError("Beijing direct W2 needs a checkpoint-bound MFM or MMFM teacher")
    if any(not len(data.train_marginals[i]) for i in data.observed_indices):
        raise ValueError("Beijing observed training marginal is empty")
    if any(len(data.train_marginals[i]) for i in HOLDOUTS):
        raise ValueError("Beijing holdout entered student training")
    source = data.marginals[0].flatten(1)
    count = training.get("direct_validation_samples", 512)
    if not len(source) or any(len(data.marginals[i]) < count for i in HOLDOUTS):
        raise ValueError("Beijing direct W2 needs enough source and holdout points")
    _, space = _metric_transform(data, evaluation)
    if space != "raw_feature_coordinates":
        raise ValueError("Beijing direct W2 needs raw feature coordinates")
    return {"version": 1, "selection": "direct_w2", "method": method,
            "time_indices": HOLDOUTS, "source_index": 0,
            "model_times": [float(x) for x in data.times],
            "physical_times": data.source_info.get("physical_times"),
            "time_transform": data.source_info.get("time_transform"),
            "metric_space": "dataset", "raw_coordinates_float64": True,
            "space": space, "population_policy": "first min(reference_count, prediction_count) rows",
            "aggregation": "mean_over_four_holdouts", "samples": count,
            "seeds": training.get("direct_validation_seeds", [1234, 1235, 1236]),
            "report_seeds": training.get("direct_report_seeds", [2026, 2027, 2028]),
            "batch_size": evaluation.get("batch_size", 128),
            "source_sha256": tensor_identity(source),
            "reference_sha256": {str(i): tensor_identity(data.marginals[i].flatten(1)) for i in HOLDOUTS},
            "source_count": len(source),
            "reference_count": {str(i): len(data.marginals[i]) for i in HOLDOUTS},
            "teacher_solver": {"solver": "dopri5", "tolerance": 1e-5,
                               "max_nfe": evaluation.get("max_nfe", 50000)},
            "note": "Four holdouts select checkpoints and trials; tuning, not an independent test"}


def _inputs(data, protocol):
    source = data.marginals[0].flatten(1)
    references = {i: data.marginals[i].flatten(1) for i in HOLDOUTS}
    if (tensor_identity(source) != protocol["source_sha256"]
            or any(tensor_identity(references[i]) != protocol["reference_sha256"][str(i)] for i in HOLDOUTS)):
        raise ValueError("Beijing source or holdout identity changed")
    return source, references


@torch.no_grad()
def validate_direct(student, data, protocol, device):
    source, references = _inputs(data, protocol)
    transform, space = _metric_transform(data, protocol)
    previous = student.training
    student.eval()
    try:
        rows = []
        for seed in protocol["seeds"]:
            by_time = {}
            for i in HOLDOUTS:
                target = fixed_subset(references[i], protocol["samples"], seed + 10001 + i)
                predicted = _sample(student, min(len(source), len(target)), data.times[i],
                                    protocol["batch_size"], seed + i, device)
                n = min(len(target), len(predicted))
                by_time[str(i)] = emd(transform(target[:n]), transform(predicted[:n]), order=2)
            rows.append({"seed": seed, "w2": fmean(by_time.values()), "per_time_w2": by_time})
        scores = [r["w2"] for r in rows]
        if any(not math.isfinite(x) or x < 0 for x in scores):
            raise FloatingPointError("Invalid Beijing direct W2")
        return fmean(scores), {"mean": fmean(scores), "std": pstdev(scores),
                               "replicates": rows, "space": space}
    finally:
        student.train(previous)


def _teacher_baseline(teacher, data, protocol, teacher_data_identity, evaluation, directory, device):
    source, references = _inputs(data, protocol)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "teacher.pt"
    binding = {"teacher_data_identity": teacher_data_identity, "protocol": protocol}
    if path.exists():
        cached = torch.load(path, map_location="cpu", weights_only=True)
        if (cached.get("binding") != binding
                or cached.get("payload_identity") != identity({k: v for k, v in cached.items() if k != "payload_identity"})):
            raise ValueError("Beijing teacher baseline cache differs; use a fresh batch")
    else:
        with evaluation_seed(2026, device):
            points = _rollout(teacher.velocity, source.to(device), data.times.to(device=device, dtype=source.dtype),
                              {**evaluation, **protocol["teacher_solver"], "batch_size": protocol["batch_size"]})
        transform, _ = _metric_transform(data, protocol)
        scores = {}
        for i in HOLDOUTS:
            n = min(len(references[i]), len(points[i]))
            scores[str(i)] = emd(transform(references[i][:n]), transform(points[i][:n]), order=2)
        cached = {"binding": binding, "per_time_w2": scores, "w2": fmean(scores.values()),
                  "points_sha256": {str(i): tensor_identity(points[i]) for i in HOLDOUTS}}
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
            source, references = _inputs(data, protocol)
            transform, space = _metric_transform(data, protocol)
            rows = []
            for seed in protocol["report_seeds"]:
                by_time = {}
                for i in HOLDOUTS:
                    predicted = _sample(student, len(source), data.times[i], protocol["batch_size"], seed + i, device)
                    n = min(len(references[i]), len(predicted))
                    by_time[str(i)] = emd(transform(references[i][:n]), transform(predicted[:n]), order=2)
                    with atomic_path(Path(output) / f"direct_samples_time-{i}_seed-{seed}.pt") as temporary:
                        torch.save(predicted, temporary)
                rows.append({"seed": seed, "w2": fmean(by_time.values()), "per_time_w2": by_time})
            scores = [r["w2"] for r in rows]
            return {"schema_version": 1, "student_selection": "direct_w2", "selection_protocol": protocol,
                    "method": protocol["method"], "space": space, "time_indices": HOLDOUTS,
                    "teacher_data_identity": teacher_data_identity,
                    "teacher": {"w2": baseline["w2"], "per_time_w2": baseline["per_time_w2"],
                                "solver": protocol["teacher_solver"]},
                    "student_direct": {"mean_w2": fmean(scores), "std_w2": pstdev(scores), "replicates": rows},
                    "student_minus_teacher": fmean(scores) - baseline["w2"],
                    "comparison": "four full Beijing holdouts, benchmark first-min-row W2 policy",
                    "note": protocol["note"], "preprocessing": data.normalization}
    finally:
        student.train(previous)
