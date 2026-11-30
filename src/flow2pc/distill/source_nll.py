"""Explicit source-density term for the opt-in MFM Multi experiment."""

import torch


def source_nll_per_dimension(student, values, time):
    """Mean negative log density per coordinate in teacher-input space."""
    if values.ndim != 2 or not len(values) or values.shape[1] < 1:
        raise ValueError("Source NLL requires a nonempty [batch, dimension] tensor")
    if not torch.isfinite(values).all():
        raise ValueError("Source NLL received nonfinite observations")
    model_time = torch.as_tensor(time, dtype=values.dtype, device=values.device)
    if model_time.numel() != 1 or not torch.isfinite(model_time).all():
        raise ValueError("Source NLL requires one finite initial model time")
    log_prob = student.log_prob(values, model_time.reshape(()))
    if log_prob.shape != (len(values),) or not torch.isfinite(log_prob).all():
        raise FloatingPointError("Invalid source log probability")
    return -log_prob.mean() / values.shape[1]


def training_source_nll(student, data, batch_size, device):
    if 0 not in data.observed_indices or not len(data.train_marginals[0]):
        raise ValueError("Source NLL needs an observed initial training marginal")
    source = data.train_marginals[0]
    indices = torch.randint(len(source), (batch_size,), device=source.device)
    values = source[indices].flatten(1).to(device)
    return source_nll_per_dimension(student, values, data.times[0])


@torch.no_grad()
def validation_source_nll(student, data, batch_size, device):
    if 0 not in data.observed_indices or not len(data.validation_marginals[0]):
        raise ValueError("Source NLL needs an observed initial validation marginal")
    source = data.validation_marginals[0]
    total = 0.0
    for batch in source.split(batch_size):
        values = batch.flatten(1).to(device)
        total += float(source_nll_per_dimension(student, values, data.times[0])) * len(batch)
    return total / len(source)
