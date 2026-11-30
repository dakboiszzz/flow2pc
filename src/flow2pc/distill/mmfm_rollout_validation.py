"""Teacher-protocol rollout selection for audited MMFM snapshot teachers."""

import math

import torch

from flow2pc.evaluation.metric_flow import _raw, _rollout, evaluate
from flow2pc.evaluation.ode import emd
from flow2pc.utils.experiment_protocols import dataset_tag


def _velocity_at_state_dtype(model, values, time):
    """Pass model time in the state dtype while keeping the rollout grid intact."""
    time = torch.as_tensor(time, device=values.device, dtype=values.dtype)
    return model.velocity(values, time)


def validation_protocol(data, teacher, evaluation):
    profile = dataset_tag(data)
    if teacher.metadata.get("method") != "mmfm":
        raise ValueError("MMFM rollout selection requires an MMFM teacher")
    base = {"version": 1, "selection": "teacher_rollout_metric", "profile": profile,
            "note": "Selection uses observed or held-out populations; it is not an independent test"}
    if profile == "beijing":
        if data.heldout_indices != [2, 5, 8, 11]:
            raise ValueError("Beijing teacher protocol requires its four recorded holdouts")
        return {**base, "kind": "beijing_w2", "time_indices": list(data.heldout_indices),
                "metric": "w2", "reference": "MMFM Beijing teacher evaluation"}
    if profile == "cell_tracking":
        if len(data.times) != 115 or data.heldout_indices:
            raise ValueError("MMFM cell tracking requires its 115 observed frames")
        return {**base, "kind": "cell_tracking_w1", "time_indices": list(range(1, 115)),
                "metric": "w1", "reference": "MMFM cell-tracking teacher validation rows",
                "source_split": "validation", "reference_split": "validation",
                "solver": "euler_fixed", "steps_per_interval": 100}
    if profile in ("knot", "lidar"):
        expected = 120 if profile == "knot" else 2
        if len(data.times) != expected or data.heldout_indices:
            raise ValueError(f"MMFM {profile} requires its recorded observed-time grid")
        indices = list(range(1, expected)) if profile == "knot" else [1]
        return {**base, "kind": f"{profile}_validation_w1", "time_indices": indices,
                "metric": "w1", "source_split": "validation", "reference_split": "validation",
                "solver": "euler_fixed", "steps_per_interval": 100,
                "reference": f"MMFM {profile} saved observed-row validation W1"}
    if (profile in ("arch", "sphere", "gom")
            or profile.startswith(("cite", "multi", "eb"))):
        if not data.heldout_indices:
            raise ValueError(f"{profile} teacher protocol requires a temporal holdout")
        settings = {**evaluation, "time_indices": list(data.heldout_indices)}
        return {**base, "kind": "shared_population", "time_indices": list(data.heldout_indices),
                "metric": "w2" if profile == "gom" else "w1", "settings": settings,
                "reference": "MMFM checkpoint-bound teacher population evaluator"}
    raise ValueError(f"No reviewed scalar MMFM teacher selection protocol for {profile}")


@torch.no_grad()
def validate_rollout(model, data, protocol, device, batch_size):
    kind = protocol["kind"]
    if kind == "beijing_w2":
        from flow2pc.evaluation.beijing import evaluate_population

        class ODEModel(torch.nn.Module):
            def __init__(self, wrapped):
                super().__init__()
                self.module = wrapped if isinstance(wrapped, torch.nn.Module) else wrapped.model
                self.wrapped = wrapped

            def ode_velocity(self, time, values):
                return self.wrapped.velocity(values, time)

        _, _, rows = evaluate_population(ODEModel(model), data, data.times)
        points = {row["index"]: float(row["w2"]) for row in rows if row["held_out"]}
    elif kind == "cell_tracking_w1":
        source = data.validation_marginals[0].flatten(1).to(device)
        times = data.times.to(device=device)
        paths = _rollout(lambda values, time: _velocity_at_state_dtype(model, values, time), source, times,
                         {"solver": "euler_fixed", "ode_substeps": 100,
                          "batch_size": len(source)})
        points = {i: float(emd(_raw(data.validation_marginals[i], data), _raw(paths[i], data)))
                  for i in protocol["time_indices"]}
    elif kind == "knot_validation_w1":
        if any(len(values) != 1 for values in data.validation_marginals):
            raise ValueError("MMFM Knot teacher protocol requires one validation row per time")
        state = data.validation_marginals[0].flatten(1).to(device)
        points = {}
        for index in protocol["time_indices"]:
            left, right = float(data.times[index - 1]), float(data.times[index])
            dt = (right - left) / 100
            for step in range(100):
                state = state + dt * _velocity_at_state_dtype(model, state, left + step * dt)
            if not torch.isfinite(state).all():
                raise FloatingPointError(f"Nonfinite Knot validation rollout at {index}")
            points[index] = float(emd(_raw(data.validation_marginals[index], data), _raw(state, data)))
    elif kind == "lidar_validation_w1":
        source, target = data.validation_marginals[0], data.validation_marginals[1]
        if not len(source) or not len(target):
            raise ValueError("MMFM LiDAR endpoint validation rows are missing")
        times = data.times[[0, 1]].to(device=device, dtype=source.dtype)
        predicted = _rollout(model.velocity, source.to(device), times,
                             {"solver": "euler_fixed", "ode_substeps": 100, "batch_size": 128})[-1]
        mean = torch.as_tensor(data.normalization["mean"], dtype=torch.float64)
        scale = torch.as_tensor(data.normalization["scale"], dtype=torch.float64)
        points = {1: float(emd(target.double() * scale + mean, predicted.double() * scale + mean))}
    elif kind == "shared_population":
        report = evaluate(None, model, data, protocol["settings"], device)
        metric = "teacher_ode_w2" if protocol["metric"] == "w2" else "teacher_ode_emd"
        points = {i: float(report["by_time"][str(i)][metric]) for i in protocol["time_indices"]}
    else:
        raise ValueError(f"Unknown MMFM rollout validation kind: {kind}")
    if set(points) != set(protocol["time_indices"]) or not all(math.isfinite(x) for x in points.values()):
        raise ValueError("Incomplete or nonfinite MMFM rollout selection values")
    return sum(points.values()) / len(points), points
