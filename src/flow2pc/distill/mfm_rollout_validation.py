"""Teacher-specific MFM snapshot rollout selection protocols."""

import math

import numpy as np
import torch

from flow2pc.evaluation.metric_flow import _raw, _rollout
from flow2pc.evaluation.ode import emd, fixed_subset, metric_coordinates
from flow2pc.utils.experiment_protocols import dataset_tag


def _validation_raw(values, data):
    """Match the snapshot teacher evaluators' float64 inverse scaling."""
    norm = data.normalization
    if norm.get("kind") == "all_marginals_sequential_float32":
        return metric_coordinates(values.detach().cpu().flatten(1), norm, "historical")
    if "mean" in norm and "scale" in norm and not hasattr(data, "preprocessing"):
        values = values.detach().cpu().double().flatten(1)
        return (values * torch.as_tensor(norm["scale"], dtype=torch.float64)
                + torch.as_tensor(norm["mean"], dtype=torch.float64))
    return _raw(values, data)


class _TensorTimeStudent:
    """Adapt the teacher's scalar-time rollout call to the PC velocity API."""

    def __init__(self, student):
        self.student = student

    def velocity(self, state, time):
        model_time = torch.as_tensor(time, device=state.device, dtype=state.dtype)
        return self.student.velocity(state, model_time)


def validation_protocol(data, teacher, *, cell_tracking_full_mask=False):
    """Return only protocols supported by saved teacher validation reports."""
    profile = dataset_tag(data)
    if cell_tracking_full_mask and profile != "cell_tracking":
        raise ValueError("Full-mask rollout selection requires the Cell Tracking dataset")
    if teacher.metadata.get("native_single_cell_provenance"):
        args = teacher.metadata["args"]
        if args.get("data_type") != "scrna" or args.get("data_name") not in ("cite", "multi", "eb"):
            raise ValueError("Native single-cell validation needs a matching MFM single-cell teacher")
        if len(data.heldout_indices) != 1:
            raise ValueError("Native single-cell validation requires one temporal holdout")
        heldout = data.heldout_indices[0]
        if heldout < 1 or heldout - 1 not in data.observed_indices:
            raise ValueError("Native single-cell holdout requires its preceding observed marginal")
        return {"version": 1, "selection": "teacher_rollout_metric", "profile": profile,
                "metric": "w1", "source": "full_preceding_observed_marginal",
                "source_index": heldout - 1, "reference": "full_heldout_marginal",
                "time_indices": [heldout], "solver": "euler_fixed", "steps_per_interval": 100,
                "coordinate_space": "teacher_input", "aggregation": "heldout_time",
                "note": "Temporal holdout selects the student; this score is tuning, not an independent test"}
    if teacher.metadata.get("format") != "mfm_snapshots_v1":
        raise ValueError("Teacher rollout selection requires a bound MFM snapshot")
    if profile not in ("gom", "beijing", "knot", "cell_tracking", "st"):
        raise ValueError(f"No verified scalar MFM validation protocol for {profile}; provide a reviewed protocol")
    if profile == "cell_tracking" and cell_tracking_full_mask:
        from flow2pc.evaluation.mfm_cell_tracking import FRAMES

        model_times = teacher.metadata.get("model_times")
        if data.heldout_indices or len(data.marginals) != 115 or not isinstance(model_times, list) or len(model_times) != 115:
            raise ValueError("Cell tracking teacher protocol needs all 115 observed frames and bound model times")
        if any(not math.isclose(float(data.times[i]), float(model_times[i]), abs_tol=1e-6)
               for i in range(115)):
            raise ValueError("Cell tracking data times differ from teacher checkpoint")
        return {"version": 1, "selection": "teacher_rollout_metric", "profile": profile,
                "metric": "w1", "source": "full_initial_mask", "reference": "full_masks",
                "time_indices": list(FRAMES[1:]), "frame_indices": list(FRAMES),
                "model_times": model_times, "solver": "euler_fixed", "steps_per_interval": 100,
                "batch_size": 512, "coordinate_space": "original_pixels",
                "aggregation": "mean_over_five_noninitial_frames",
                "note": "Observed full-mask diagnostic selects the student; not an independent test"}
    if profile == "st":
        if len(data.heldout_indices) != 1:
            raise ValueError("ST requires exactly one temporal holdout")
        return {"version": 1, "selection": "teacher_rollout_metric", "profile": profile,
                "metric": "w1", "source": "full_initial_marginal", "reference": "heldout_marginal",
                "time_indices": list(data.heldout_indices), "solver": "rk4_dense_global_grid",
                "steps": 100, "batch_size": 64, "metric_samples": 512, "seed": 2026,
                "coordinate_space": "raw", "aggregation": "heldout_time",
                "note": "Temporal holdout used for tuning; not an independent test"}
    return {
        "version": 1, "selection": "teacher_rollout_metric",
        "profile": profile, "metric": "w2" if profile in ("gom", "beijing") else "w1",
        "source": "initial_validation_marginal", "reference": "observed_validation_marginals",
        "time_indices": [i for i in data.observed_indices if i != 0],
        "solver": "euler_fixed", "steps_per_interval": 100,
        "coordinate_space": "raw", "aggregation": "mean_over_observed_noninitial_times",
    }


@torch.no_grad()
def validate_rollout(student, data, protocol, device, batch_size):
    """Match the saved validation-row rollout, with full unequal populations."""
    indices = protocol["time_indices"]
    if protocol.get("source") == "full_initial_mask":
        from flow2pc.evaluation.mfm_cell_tracking import FRAMES, evaluate_populations

        if (protocol["frame_indices"] != list(FRAMES) or indices != list(FRAMES[1:])
                or protocol["steps_per_interval"] != 100 or protocol["batch_size"] != 512):
            raise ValueError("Cell tracking selection does not match the saved teacher protocol")
        rows, _, _ = evaluate_populations(_TensorTimeStudent(student), data, protocol["model_times"], device=device,
                                           batch_size=protocol["batch_size"],
                                           steps=protocol["steps_per_interval"])
        scores = {row["index"]: float(row["w1"]) for row in rows if row["index"] in indices}
        if set(scores) != set(indices) or not all(math.isfinite(score) for score in scores.values()):
            raise ValueError("Invalid cell tracking teacher-protocol W1 scores")
        return sum(scores.values()) / len(indices), scores
    if protocol.get("source") == "full_preceding_observed_marginal":
        index, left = indices[0], protocol["source_index"]
        if index not in data.heldout_indices or left not in data.observed_indices:
            raise ValueError("Native single-cell validation split differs from its protocol")
        source = data.marginals[left].flatten(1).to(device)
        reference = data.marginals[index].flatten(1)
        if not len(source) or not len(reference):
            raise ValueError("Native single-cell validation populations must be nonempty")
        times = data.times[[left, index]].to(device=device, dtype=source.dtype)
        predicted = _rollout(student.velocity, source, times, {
            "solver": "euler_fixed", "ode_substeps": protocol["steps_per_interval"],
            "batch_size": batch_size, "max_nfe": 20000,
        })[-1]
        score = emd(reference.double(), predicted.double(), order=1)
        if not math.isfinite(score):
            raise FloatingPointError("Nonfinite native single-cell heldout W1")
        return score, {index: score}
    if protocol["profile"] == "st":
        source = data.marginals[0].flatten(1).to(device)
        times = data.times.to(device=device, dtype=source.dtype)
        dense = torch.unique(torch.cat((torch.linspace(float(times[0]), float(times[-1]),
                                                       protocol["steps"] + 1, device=device), times)), sorted=True)
        paths = _rollout(student.velocity, source, dense, {
            "solver": "rk4", "ode_substeps": 1, "batch_size": protocol["batch_size"],
            "max_nfe": 50000,
        })
        scores = []
        for i in indices:
            reference = fixed_subset(data.marginals[i], protocol["metric_samples"], protocol["seed"] + i + 1)
            predicted = fixed_subset(paths[int(torch.searchsorted(dense, times[i]))],
                                     protocol["metric_samples"], protocol["seed"] + 1000)
            scores.append(emd(_validation_raw(reference, data), _validation_raw(predicted, data)))
        score = float(np.mean(scores))
        if not math.isfinite(score):
            raise FloatingPointError("Nonfinite ST validation score")
        return score, dict(zip(indices, scores, strict=True))
    if not indices or not len(data.validation_marginals[0]):
        raise ValueError("Teacher rollout validation requires observed validation populations")
    if any(i in data.heldout_indices or not len(data.validation_marginals[i]) for i in indices):
        raise ValueError("Teacher rollout validation references a missing or held-out population")
    source = data.validation_marginals[0].flatten(1).to(device)
    times = data.times.to(device=device, dtype=source.dtype)
    paths = _rollout(student.velocity, source, times, {
        "solver": protocol["solver"], "ode_substeps": protocol["steps_per_interval"],
        "batch_size": batch_size, "max_nfe": max(20000, 100 * len(times) + 1),
    })
    order = 2 if protocol["metric"] == "w2" else 1
    scores = [emd(_validation_raw(data.validation_marginals[i], data), _validation_raw(paths[i], data), order=order)
              for i in indices]
    score = float(np.mean(scores))
    if not math.isfinite(score):
        raise FloatingPointError("Nonfinite teacher-protocol student validation score")
    return score, dict(zip(indices, scores, strict=True))
