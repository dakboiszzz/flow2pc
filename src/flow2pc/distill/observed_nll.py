"""Opt-in density supervision using observed training marginals only."""

import torch

from flow2pc.distill.source_nll import source_nll_per_dimension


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
    return source_nll_per_dimension(student, values, data.times[index]), index
