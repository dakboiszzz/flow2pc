"""Explicit compatibility for the archived Sphere seed-42 MFM teacher.

This historical Lightning pair predates checkpoint-bound snapshot manifests.
The compatibility record pins its files, data and current loader source while
reporting that the training-time source fingerprint and saved ODE report are
unavailable. It does not alter the normal snapshot checkpoint loader.
"""

import json
import math
from pathlib import Path

MODE = "sphere_seed42_legacy_v1"
FORMAT = "mfm_legacy_sphere_checkpoint_v1"
REPO_ROOT = Path(__file__).resolve().parents[5]
SOURCE_ROOT = (Path(__file__).resolve().parent / "_source").resolve()
DATA_ROOT = (REPO_ROOT / "data/sphere/seed42").resolve()
SEED_ROOT = (REPO_ROOT / "outputs/pretrain/mfm/main results/sphere/seed-42").resolve()
RUN_ID = "io086fiy"
FLOW_CHECKPOINT = (SEED_ROOT / "checkpoints/sphere" / RUN_ID / "flow_model"
                   / "epoch=89-step=3150.ckpt").resolve()
GEOPATH_CHECKPOINT = (SEED_ROOT / "checkpoints/sphere" / RUN_ID / "geopath_model"
                      / "epoch=29-step=1050.ckpt").resolve()
CHECKPOINT_SHA256 = {
    "flow": "0b7729611c7b96bf3320bf6bbab5daffe8a916b6a209b40597e22f5bee402135",
    "geopath": "c724b6575678bb9ede5b004ca1bdc846e7c4dc21ff12bbc7bb9a1cd07566bde9",
}
SNAPSHOT_IDENTITY = "289ea0b2a66c2b7163029672ae76cf10cdf7b90881bcc4d785ee010a9c68c79f"
MODEL_TIMES = [0.0, 0.5, 1.0]
OBSERVED_INDICES = [0, 2]
HELDOUT_INDICES = [1]
EXPECTED_ARGS = {
    "data_type": "sphere", "dim": 3, "mfm": True, "whiten": False,
    "seed_current": 42, "t_exclude_current": 1, "velocity_metric": "land",
    "gamma_current": 0.08, "rho": 0.0001, "sigma": 0.01,
    "optimal_transport_method": "exact", "time_geopath": False,
    "hidden_dims_flow": [64, 64, 64], "hidden_dims_geopath": [64, 64, 64],
    "activation_flow": "selu", "activation_geopath": "selu",
}

RUNTIME_FILES = (
    "src/flow2pc/pretrain/models/mfm/sphere_legacy_compat.py",
    "src/flow2pc/pretrain/models/mfm/model.py",
    "src/flow2pc/pretrain/models/mfm/adapter.py",
    "src/flow2pc/pretrain/models/mfm/base.py",
    "src/flow2pc/pretrain/models/mfm/checkpoint_adapter.py",
    "src/flow2pc/pretrain/models/mfm/snapshots.py",
    "src/flow2pc/pretrain/models/mfm/snapshot_native.py",
    "src/flow2pc/utils/mfm_source.py",
    "src/flow2pc/utils/mfm_mmfm_config.py",
    "src/flow2pc/utils/checkpoint.py",
    "src/flow2pc/data/mfm_snapshots.py",
    "src/flow2pc/data/mfm_catalog.py",
    "src/flow2pc/data/metric_common.py",
    "src/flow2pc/distill/runner.py",
    "src/flow2pc/distill/mfm_mmfm_direct_sampling.py",
    "src/flow2pc/evaluation/metric_flow.py",
    "src/flow2pc/evaluation/ode.py",
)


def _fingerprint(path):
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _runtime_identity(source_root):
    from flow2pc.pretrain.models.mfm.snapshots import source_identity

    source_root = Path(source_root).resolve()
    return {
        "source_root": str(source_root),
        "source_identity": source_identity(source_root),
        "runtime_files": {name: _fingerprint(REPO_ROOT / name) for name in RUNTIME_FILES},
    }


def _checkpoint_args(checkpoint):
    for section in ("datamodule_hyper_parameters", "hyper_parameters"):
        args = checkpoint.get(section, {}).get("args")
        if args is not None:
            return dict(args) if isinstance(args, dict) else dict(vars(args))
    raise ValueError("Legacy Sphere checkpoint is missing native MFM args")


def _load_pair(flow_path, geopath_path):
    import torch

    for path in (flow_path, geopath_path):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Legacy MFM checkpoint is missing: {path}")
    if Path(flow_path).resolve().parent.parent != Path(geopath_path).resolve().parent.parent:
        raise ValueError("Legacy MFM flow and geopath checkpoints are from different runs")
    flow = torch.load(flow_path, map_location="cpu", weights_only=False)
    geopath = torch.load(geopath_path, map_location="cpu", weights_only=False)
    flow_args, geopath_args = _checkpoint_args(flow), _checkpoint_args(geopath)
    for key, expected in EXPECTED_ARGS.items():
        actual = flow_args.get(key)
        if isinstance(expected, float):
            if type(actual) not in (int, float) or not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Legacy MFM flow checkpoint has unexpected {key}: {actual!r}")
        elif actual != expected:
            raise ValueError(f"Legacy MFM flow checkpoint has unexpected {key}: {actual!r}")
        other = geopath_args.get(key)
        if isinstance(expected, float):
            if type(other) not in (int, float) or not math.isclose(other, expected, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Legacy MFM geopath checkpoint has unexpected {key}: {other!r}")
        elif other != expected:
            raise ValueError(f"Legacy MFM geopath checkpoint has unexpected {key}: {other!r}")
    for key in EXPECTED_ARGS:
        if flow_args.get(key) != geopath_args.get(key):
            raise ValueError(f"Legacy MFM flow/geopath metadata differs for {key}")
    if flow.get("epoch") != 89 or flow.get("global_step") != 3150:
        raise ValueError("Legacy MFM flow checkpoint is not the pinned selected checkpoint")
    if geopath.get("epoch") != 29 or geopath.get("global_step") != 1050:
        raise ValueError("Legacy MFM geopath checkpoint is not the pinned selected checkpoint")
    return flow, geopath, flow_args


def _verify_data(data_root, source_root):
    import numpy as np

    from flow2pc.data.metric_common import seeded
    from flow2pc.data.mfm_snapshots import read_manifest
    from flow2pc.utils.mfm_source import source_module

    data_root = Path(data_root).resolve()
    if data_root != DATA_ROOT:
        raise ValueError(f"Legacy Sphere checkpoint is approved only for {DATA_ROOT}")
    manifest = read_manifest(data_root)
    expected = {
        "identity": SNAPSHOT_IDENTITY, "profile": "sphere", "split_seed": 42,
        "heldout_indices": [1], "model_times": MODEL_TIMES,
        "has_trajectory_ids": False, "marginal_sizes": [5000, 5000, 5000],
        "time_transform": "ordinal_snapshot_index_to_unit_interval",
        "initial_law": "empirical_earliest_training_marginal",
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"Legacy MFM Sphere snapshot has unexpected {key}: {manifest.get(key)!r}")
    if (manifest.get("format") != "mfm_snapshots_v1"
            or manifest.get("spec", {}).get("dim") != 3
            or manifest.get("normalization", {}).get("fit_scope") != "identity"):
        raise ValueError("Legacy MFM Sphere snapshot format or coordinate system differs")
    names = {f"{i}_{kind}.npy" for i in range(3) for kind in ("values", "train", "validation")}
    arrays = manifest.get("arrays", {})
    if set(arrays) != names:
        raise ValueError("Legacy Sphere manifest does not contain the complete expected arrays")
    for name, expected_hash in arrays.items():
        if _fingerprint(data_root / name) != expected_hash:
            raise ValueError(f"Legacy Sphere dataset array checksum mismatch: {name}")

    module = source_module("dataloaders.trajectory_data", source_root)
    with seeded(42):
        values, labels, order = module.generate_sphere_data()
    if np.asarray(order).tolist() != [0, 1, 2]:
        raise ValueError("Legacy MFM Sphere generator returned an unexpected time order")
    for i, label in enumerate(order):
        generated = np.asarray(values[labels == label], dtype=np.float32)
        saved = np.load(data_root / f"{i}_values.npy", allow_pickle=False)
        if generated.shape != (5000, 3) or not np.array_equal(generated, saved):
            raise ValueError(f"Legacy MFM Sphere generator differs from saved marginal {i}")
    return {
        "snapshot_identity": manifest["identity"], "prepared_path": str(data_root),
        "generator": "bundled MFM generate_sphere_data with seed 42",
        "generator_matches_saved_marginals_bitwise": True,
        "training_code_observation": "saved W&B log identifies the bundled flow2pc MFM module path",
    }


def _verify_run_artifacts():
    logs = sorted((SEED_ROOT / "wandb").glob(f"run-*-{RUN_ID}/logs/debug.log"))
    if len(logs) != 1 or "got exitcode: 0" not in logs[0].read_text(errors="replace"):
        raise ValueError("Legacy Sphere run lacks its successful saved W&B exit record")
    config = logs[0].parent.parent / "files/config.yaml"
    if not config.is_file():
        raise ValueError("Legacy Sphere run lacks saved W&B configuration")
    return {"run_id": RUN_ID, "wandb_config": str(config),
            "completion_evidence": str(logs[0]), "completion_evidence_text": "got exitcode: 0"}


def inspect(flow_path, geopath_path, data_root, source_root):
    """Audit the one explicitly approved legacy MFM Sphere checkpoint pair."""
    from flow2pc.utils.mfm_source import fingerprint

    flow_path, geopath_path = Path(flow_path).resolve(), Path(geopath_path).resolve()
    source_root = Path(source_root).resolve()
    if flow_path != FLOW_CHECKPOINT or geopath_path != GEOPATH_CHECKPOINT:
        raise ValueError("Legacy compatibility accepts only the pinned Sphere seed-42 flow/geopath files")
    if source_root != SOURCE_ROOT:
        raise ValueError(f"Legacy compatibility requires bundled MFM source at {SOURCE_ROOT}")
    if fingerprint(flow_path) != CHECKPOINT_SHA256["flow"]:
        raise ValueError("Legacy MFM flow checkpoint checksum mismatch")
    if fingerprint(geopath_path) != CHECKPOINT_SHA256["geopath"]:
        raise ValueError("Legacy MFM geopath checkpoint checksum mismatch")
    flow, geopath, args = _load_pair(flow_path, geopath_path)
    data_record = _verify_data(data_root, source_root)
    run_record = _verify_run_artifacts()
    from flow2pc.pretrain.models.mfm.snapshots import source_identity

    source_record = {
        "root": str(source_root),
        "runtime_identity": source_identity(source_root),
        "historical_training_fingerprint": None,
        "historical_limit": "The historical run did not save source hashes; current bundled source is pinned here.",
    }
    runtime_record = _runtime_identity(source_root)
    selected_args = {key: args.get(key) for key in EXPECTED_ARGS}
    return {
        "format": FORMAT, "mode": MODE,
        "flow_checkpoint": str(flow_path), "geopath_checkpoint": str(geopath_path),
        "checkpoint_sha256": dict(CHECKPOINT_SHA256),
        "snapshot": data_record, "selected_args": selected_args,
        "run_artifacts": run_record, "source": source_record,
        "runtime_identity": runtime_record,
        "saved_euler_100_teacher_evaluation": "unavailable; final full-population report computes the teacher baseline",
        "note": "Legacy checkpoint compatibility explicitly approved by the user; training-time source identity is unavailable.",
    }


def _inspect_expected(flow_path, geopath_path, data_root, source_root, expected):
    record = inspect(flow_path, geopath_path, data_root, source_root)
    if expected != record:
        raise ValueError("Legacy MFM compatibility record changed; prepare a fresh Sphere tuning batch")
    return record


def load_teacher(config, data_root, compatibility_record, device):
    """Load the pinned legacy pair after checking data, checkpoints and runtime source."""
    import torch

    from flow2pc.pretrain.models.mfm.adapter import MetricPathSampler, MetricVelocity
    from flow2pc.pretrain.models.mfm.base import LoadedTeacher
    from flow2pc.pretrain.models.mfm.model import network_from_checkpoint

    flow_path, geopath_path = Path(config["checkpoint_path"]).resolve(), Path(config["geopath_checkpoint"]).resolve()
    source_root = Path(config["repo_path"]).resolve()
    record = _inspect_expected(flow_path, geopath_path, data_root, source_root, compatibility_record)
    flow_checkpoint, geopath_checkpoint, args = _load_pair(flow_path, geopath_path)
    flow = network_from_checkpoint(flow_checkpoint, args, repo_path=str(source_root)).to(device)
    geopath = network_from_checkpoint(geopath_checkpoint, args, geopath=True,
                                      repo_path=str(source_root)).to(device)
    model = MetricVelocity(flow, (3,)).eval().requires_grad_(False)
    geopath.eval().requires_grad_(False)
    metadata = {
        "format": FORMAT, "profile": "sphere", "args": args,
        "snapshot_identity": record["snapshot"]["snapshot_identity"],
        "prepared_path": record["snapshot"]["prepared_path"],
        "model_times": list(MODEL_TIMES), "observed_indices": list(OBSERVED_INDICES),
        "heldout_indices": list(HELDOUT_INDICES), "repo_path": str(source_root),
        "sample_shape": [3], "flow_sha256": CHECKPOINT_SHA256["flow"],
        "geopath_sha256": CHECKPOINT_SHA256["geopath"],
        "source_compatibility": record,
    }
    return LoadedTeacher(model, metadata, path_sampler=MetricPathSampler(
        geopath, sigma=args["sigma"], ot_method=args["optimal_transport_method"]))
