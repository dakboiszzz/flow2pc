"""Shared Beijing teacher rollout and empirical Wasserstein metrics."""

import torch

from flow2pc.evaluation.ode import emd, rollout


def evaluate_population(teacher, data, times):
    settings = {"batch_size": 128, "max_nfe": 50000, "solver": "dopri5",
                "tolerance": 1e-5, "ode_steps": 100}
    source = data.marginals[0]
    if len(source) != 744 or data.heldout_indices != [2, 5, 8, 11]:
        raise ValueError("Expected the Beijing source population and temporal holdouts")
    times = torch.as_tensor(times, dtype=torch.float32).cpu()
    paths, nfe = rollout(teacher, source, times, settings)
    mean = torch.as_tensor(data.normalization["mean"], dtype=torch.float64)
    scale = torch.as_tensor(data.normalization["scale"], dtype=torch.float64)
    raw_source = source.double() * scale + mean
    rows = []
    for index, predicted in enumerate(paths):
        target = data.marginals[index].double() * scale + mean
        prediction = predicted.double() * scale + mean
        count = min(len(target), len(prediction))
        rows.append({"index": index, "label": data.source_info["labels"][index],
                     "model_time": float(times[index]), "held_out": index in data.heldout_indices,
                     "num_reference": len(target), "num_predicted": len(prediction),
                     "w1": emd(target, prediction, order=1),
                     "w2": emd(target[:count], prediction[:count], order=2),
                     "w2_num_samples": count,
                     "baseline_w2": emd(target[:count], raw_source[:count], order=2)})
    return paths, nfe, rows
