"""Evaluate a Beijing MFM checkpoint with the ALI transport rollout protocol."""

import json
import ast
import hashlib
import subprocess
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml

from flow2pc.data.mfm_snapshots import load
from flow2pc.evaluation.beijing import evaluate_population
from flow2pc.pretrain.models.mfm.snapshots import load_teacher
from flow2pc.utils.checkpoint import atomic_json


def load_historical_teacher(config, pair, device):
    """Allow the documented three-seed source drift after checking all model files."""
    import flow2pc.pretrain.models.mfm.snapshots as snapshots

    expected = pair["binding"]["source"]
    actual = snapshots.source_identity(config["repo_path"])
    expected_adapters = expected["adapter_files"]
    actual_adapters = actual["adapter_files"]
    historical_hash = expected_adapters["snapshots.py"]
    if (expected["revision"] != "0bcb02154926819bb4f87dff10a6f7deba806cfa"
            or historical_hash not in ("175ad685683ce2a62f05a7b1f2460d4eeda7236c85fc7d0ff090b0ed92880b23",
                                       "e9504e6a7c1bbc6448273b505e4946cf6e5db663bd4e6e032d6b733fce7244f0")
            or expected_adapters["adapter.py"] != "252712005f82fc58c05341031066b0bc7b36eba5cdf407788f291f5d2f39a9c6"
            or actual_adapters["snapshots.py"] != "339f8a363bfc58871c10dc6200f87af6bc35d7d02d771e99af760210140b1acb"
            or actual_adapters["adapter.py"] != "a3a5c7fea63cc4158c123eb6902ff074901172e39df199eac405e2b5d0c81170"
            or expected["files"] != actual["files"]
            or any(expected_adapters[name] != actual_adapters[name]
                   for name in ("model.py", "snapshot_native.py"))):
        raise ValueError("MFM source drift differs from the inspected Beijing three-seed checkpoints")
    historical = subprocess.check_output([
        "git", "-C", str(Path(snapshots.__file__).parent), "show",
        expected["revision"] + ":src/flow2pc/pretrain/models/mfm/snapshots.py",
    ])
    limitation = ("Original snapshots.py was unavailable; historical loader equivalence cannot be verified. "
                  "The adapter change adds input device/dtype validation.")
    if hashlib.sha256(historical).hexdigest() == historical_hash:
        def functions(source):
            return {node.name: ast.dump(node, include_attributes=False)
                    for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
        old = functions(historical)
        current = functions(Path(snapshots.__file__).read_bytes())
        if any(old[name] != current[name] for name in ("load_teacher", "source_identity")):
            raise ValueError("Historical checkpoint loader differs from the current loader")
        limitation = ("Historical snapshot loader and source identity functions match; "
                      "the adapter change adds input device/dtype validation. "
                      "Git revision and adapter file hashes differ from the checkpoint.")
    drift = {"expected": expected, "actual": actual, "limitation": limitation}
    warnings.warn(drift["limitation"], RuntimeWarning)
    original = snapshots.source_identity
    try:
        snapshots.source_identity = lambda source: expected if original(source) == actual else original(source)
        teacher = snapshots.load_teacher(config, device)
    finally:
        snapshots.source_identity = original
    return teacher, drift


def evaluate_run(run_dir, *, device="cpu", force=False, allow_historical_source_drift=False):
    run_dir = Path(run_dir).expanduser().resolve()
    if json.loads((run_dir / "status.json").read_text()).get("status") != "complete":
        raise ValueError(f"MFM training is not complete: {run_dir}")
    pair = json.loads((run_dir / "teacher_pair.json").read_text())
    binding = pair["binding"]
    if binding["profile"] != "beijing":
        raise ValueError("Expected a Beijing snapshot teacher")
    config = yaml.safe_load((run_dir / "resolved_config.yaml").read_text())
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    teacher_config = {
        "checkpoint_path": str(run_dir / "checkpoints/flow.pt"),
        "geopath_checkpoint": str(run_dir / "checkpoints/geopath.pt"),
        "repo_path": config["model"]["params"]["source_root"],
    }
    drift = None
    if allow_historical_source_drift:
        teacher, drift = load_historical_teacher(teacher_config, pair, device)
    else:
        teacher = load_teacher(teacher_config, device)
    data = load({"data_dir": binding["prepared_path"]},
                {"teacher_metadata": {"snapshot_identity": binding["snapshot_identity"]}})
    destination = run_dir / "eval" / "beijing_initial_rollout.json"
    if destination.exists() and not force:
        cached = json.loads(destination.read_text())
        if (cached.get("snapshot_identity") == binding["snapshot_identity"]
                and cached.get("flow_sha256") == pair["files"]["flow"]["sha256"]
                and cached.get("format") == "mfm_beijing_initial_rollout_v1"
                and cached.get("source_drift") == drift):
            return cached
        raise ValueError(f"Existing evaluation has different provenance: {destination}")

    class Teacher(torch.nn.Module):
        def __init__(self, loaded):
            super().__init__()
            self.model = loaded.model

        def ode_velocity(self, time, values):
            return self.model(time, values)

    source = data.marginals[0]
    _, nfe, rows = evaluate_population(Teacher(teacher), data, binding["model_times"])
    scale = torch.as_tensor(data.normalization["scale"], dtype=torch.float64)
    holdouts = {str(row["index"]): {
        "source_index": 0, "source_count": len(source), "target_count": row["num_reference"],
        "test_EMD": row["w2"] / float(scale[0]), "test_EMD_raw": row["w2"],
        "test_W1_raw": row["w1"], "baseline_EMD_raw": row["baseline_w2"],
    } for row in rows if row["held_out"]}
    report = {
        "format": "mfm_beijing_initial_rollout_v1", "profile": "beijing",
        "snapshot_identity": binding["snapshot_identity"],
        "flow_sha256": pair["files"]["flow"]["sha256"], "seed": config["seed"],
        "source_drift": drift,
        "metric": "uniform_mass_euclidean_w2", "solver": "dopri5", "tolerance": 1e-5,
        "source_index": 0, "source_count": len(source), "rollout_batch_size": 128,
        "coordinate_space": "raw PM2.5 micrograms per cubic meter",
        "w2_population_policy": "first min(reference_count, prediction_count) rows",
        "nfe": nfe, "scores": rows, "holdouts": holdouts, "images": [],
        "mean_distance_from_sphere": None,
        "test_EMD": float(np.mean([v["test_EMD"] for v in holdouts.values()])),
        "test_EMD_raw": float(np.mean([v["test_EMD_raw"] for v in holdouts.values()])),
        "heldout_w1_raw": float(np.mean([v["test_W1_raw"] for v in holdouts.values()])),
    }
    atomic_json(destination, report)
    return report
