"""Empirical Wasserstein distances and regularized transport costs on CPU."""

import math

import numpy as np
import torch
from scipy.spatial.distance import cdist

from flow2pc.utils.experiment_protocols import benchmark


def dataset_order(dataset):
    """Use the repository's dataset-level benchmark convention."""
    return 2 if benchmark(dataset)["primary_distance"] == "w2" else 1


def distance(real, generated, *, order, solver="exact", regularization=0.1,
             tolerance=1e-9, max_iterations=10000, max_memory_bytes=536870912):
    """Return a value and its interpretation; Sinkhorn returns transport cost only.

    The Sinkhorn value is the p-th root of the ground cost under the
    entropy-regularized optimal plan, excluding its entropy penalty. It is not
    the exact Wasserstein distance or the Sinkhorn divergence.
    """
    import ot

    arrays = [torch.as_tensor(x).detach().cpu().double().numpy() for x in (real, generated)]
    a, b = arrays
    if (order not in (1, 2) or a.ndim != 2 or b.ndim != 2 or not len(a)
            or not len(b) or a.shape[1] != b.shape[1] or not a.shape[1]
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Expected nonempty finite 2D samples with equal dimensions and order 1 or 2")
    if solver not in ("exact", "sinkhorn"):
        raise ValueError("solver must be exact or sinkhorn")
    if (not math.isfinite(regularization) or regularization <= 0 or
            not math.isfinite(tolerance) or tolerance <= 0 or max_iterations < 1):
        raise ValueError("Invalid solver parameters")
    # Account conservatively for cost, plan and solver temporaries.
    if len(a) * len(b) * 8 * 8 > max_memory_bytes:
        raise MemoryError("OT memory limit exceeded; reduce sample count or increase max_memory_bytes")
    cost = cdist(a, b, "euclidean" if order == 1 else "sqeuclidean")
    if not np.isfinite(cost).all():
        raise ValueError("Nonfinite pairwise costs")
    weights_a = np.full(len(a), 1.0 / len(a))
    weights_b = np.full(len(b), 1.0 / len(b))
    if solver == "exact":
        value, info = ot.emd2(weights_a, weights_b, cost, numItermax=max_iterations, log=True)
        if info.get("warning"):
            raise RuntimeError(f"Exact OT failed: {info['warning']}")
        label = "exact_empirical_wasserstein"
    else:
        plan, info = ot.sinkhorn(weights_a, weights_b, cost, regularization,
                                 method="sinkhorn_log", numItermax=max_iterations,
                                 stopThr=tolerance, log=True, warn=False)
        error = info.get("err", [])
        # Check marginals directly, including when POT did not record a final error.
        residual = max(np.max(np.abs(plan.sum(axis=1) - weights_a)),
                       np.max(np.abs(plan.sum(axis=0) - weights_b)))
        if not np.isfinite(plan).all() or residual > tolerance:
            raise RuntimeError(f"Sinkhorn failed to converge (marginal residual {residual}; history {error[-1:]})")
        value = np.sum(plan * cost)
        label = "regularized_plan_transport_cost_root"
    if not np.isfinite(value) or value < -1e-12:
        raise RuntimeError("OT returned an invalid cost")
    return {"value": float(max(value, 0.0) ** (1.0 / order)), "order": order,
            "solver": solver, "interpretation": label}
