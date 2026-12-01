"""Opt-in density supervision using observed training marginals only."""

import torch


def observed_nll_per_dimension(student, values, time):
    """Mean negative log density per coordinate in teacher-input space."""
    if values.ndim != 2 or not len(values) or values.shape[1] < 1:
        raise ValueError("Observed NLL requires a nonempty [batch, dimension] tensor")
    if not torch.isfinite(values).all():
        raise ValueError("Observed NLL received nonfinite observations")
    model_time = torch.as_tensor(time, dtype=values.dtype, device=values.device)
    if model_time.numel() != 1 or not torch.isfinite(model_time).all():
        raise ValueError("Observed NLL requires one finite model time")
    log_prob = student.log_prob(values, model_time.reshape(()))
    if log_prob.shape != (len(values),) or not torch.isfinite(log_prob).all():
        raise FloatingPointError("Invalid observed log probability")
    return -log_prob.mean() / values.shape[1]


def training_observed_nll(student, data, batch_size, device, generator):
    """Uniform over observed times, then uniform over rows; preserve global RNG."""
    observed = list(data.observed_indices)
    if (not observed or len(set(observed)) != len(observed)
            or set(observed) & set(data.heldout_indices)):
        raise ValueError("Observed NLL requires distinct, non-heldout time indices")
    if batch_size < 1 or any(not len(data.train_marginals[i]) for i in observed):
        raise ValueError("Observed NLL requires nonempty observed training marginals")
    position = int(torch.randint(len(observed), (), generator=generator))
    index = observed[position]
    source = data.train_marginals[index]
    rows = torch.randint(len(source), (batch_size,), generator=generator)
    values = source[rows.to(source.device)].flatten(1).to(device)
    return observed_nll_per_dimension(student, values, data.times[index]), index
