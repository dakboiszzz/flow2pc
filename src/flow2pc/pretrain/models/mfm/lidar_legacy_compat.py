"""Audited seed-42 native LiDAR MFM pair for snapshot distillation.

The historical checkpoints lack a dataset/source fingerprint. This opt-in
record pins the surviving pair, prepared snapshot and current runtime; it does
not claim to recover the historical training worktree or missing data symlink.
"""

import hashlib
import json
from pathlib import Path

MODE = "lidar_seed42_legacy_v1"
FORMAT = "mfm_legacy_lidar_checkpoint_v1"
ROOT = Path(__file__).resolve().parents[5]
SOURCE = (Path(__file__).resolve().parent / "_source").resolve()
DATA = (ROOT / "data/lidar/seed42").resolve()
RUN = (ROOT / "outputs/pretrain/mfm/main results/lidar/seed-42").resolve()
RUN_ID = "ovufsbma"
FLOW = (RUN / f"checkpoints/lidar/{RUN_ID}/flow_model/epoch=109-step=3850.ckpt").resolve()
GEOPATH = (RUN / f"checkpoints/lidar/{RUN_ID}/geopath_model/epoch=22-step=805.ckpt").resolve()
RUNTIME_FILES = (
    "src/flow2pc/pretrain/models/mfm/lidar_legacy_compat.py",
    "src/flow2pc/pretrain/models/mfm/checkpoint_adapter.py",
    "src/flow2pc/utils/mfm_mmfm_config.py",
    "src/flow2pc/data/mfm_snapshots.py",
    "src/flow2pc/distill/runner.py",
    "src/flow2pc/distill/mfm_mmfm_direct_sampling.py",
    "src/flow2pc/evaluation/metric_flow.py",
)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def inspect(flow_path, geopath_path, data_root, source_root):
    """Check the archived pair and prepared LiDAR snapshot without training."""
    from flow2pc.data.mfm_snapshots import read_manifest
    from flow2pc.pretrain.models.mfm.checkpoint_adapter import _read, checkpoint_args
    from flow2pc.pretrain.models.mfm.snapshots import source_identity

    flow_path, geopath_path = Path(flow_path).resolve(), Path(geopath_path).resolve()
    data_root, source_root = Path(data_root).resolve(), Path(source_root).resolve()
    if (flow_path, geopath_path, data_root, source_root) != (FLOW, GEOPATH, DATA, SOURCE):
        raise ValueError("LiDAR compatibility accepts only the archived seed-42 main-results pair and snapshot")
    manifest = read_manifest(data_root)
    if (manifest.get("format") != "mfm_snapshots_v1" or manifest.get("profile") != "lidar"
            or manifest.get("spec", {}).get("dim") != 3 or manifest.get("split_seed") != 42
            or manifest.get("heldout_indices") != [] or manifest.get("model_times") != [0.0, 1.0]
            or manifest.get("marginal_sizes") != [5000, 5000]
            or manifest.get("has_trajectory_ids") is not False
            or manifest.get("normalization", {}).get("fit_scope") != "full_ground_scene_as_in_upstream"):
        raise ValueError("Prepared LiDAR snapshot differs from the archived seed-42 protocol")
    for name, expected in manifest["arrays"].items():
        if Path(name).name != name or digest(data_root / name) != expected:
            raise ValueError(f"LiDAR snapshot array differs: {name}")
    for item in manifest["source_files"]:
        if digest(item["path"]) != item["sha256"]:
            raise ValueError(f"LiDAR source file differs: {item['path']}")
    flow, geopath = _read(flow_path, str(source_root)), _read(geopath_path, str(source_root))
    a, b = checkpoint_args(flow), checkpoint_args(geopath)
    required = {"seed_current": 42, "data_type": "lidar", "data_name": "lidar",
                "dim": 3, "whiten": True, "mfm": True, "t_exclude_current": None,
                "gamma_current": 0.125, "sigma": 0.1,
                "optimal_transport_method": "exact", "time_geopath": False}
    if any(a.get(key) != value or b.get(key) != value for key, value in required.items()):
        raise ValueError("Native LiDAR checkpoint args differ from the archived seed-42 recipe")
    if (flow.get("epoch"), flow.get("global_step"), geopath.get("epoch"), geopath.get("global_step")) != (109, 3850, 22, 805):
        raise ValueError("Native LiDAR checkpoint epochs or steps differ")
    logs = sorted((RUN / "wandb").glob(f"run-*-{RUN_ID}/logs/debug.log"))
    if len(logs) != 1 or "got exitcode: 0" not in logs[0].read_text(errors="replace"):
        raise ValueError("LiDAR teacher run lacks a successful saved completion record")
    return {
        "format": FORMAT, "mode": MODE,
        "flow_checkpoint": str(flow_path), "geopath_checkpoint": str(geopath_path),
        "checkpoint_sha256": {"flow": digest(flow_path), "geopath": digest(geopath_path)},
        "snapshot": {"prepared_path": str(data_root), "snapshot_identity": manifest["identity"]},
        "source": {"root": str(source_root), "runtime_identity": source_identity(source_root),
                   "historical_training_fingerprint": None},
        "runtime_files": {name: digest(ROOT / name) for name in RUNTIME_FILES},
        "completion_evidence": str(logs[0]),
        "historical_limit": "Training-time source and former data symlink were not fingerprinted in the checkpoint",
    }


def load_teacher(config, data_root, expected, device):
    from flow2pc.pretrain.models.mfm.checkpoint_adapter import load

    current = inspect(config["checkpoint_path"], config["geopath_checkpoint"],
                      data_root, config["repo_path"])
    if current != expected:
        raise ValueError("LiDAR teacher provenance changed since sweep preparation")
    teacher = load({**config, "dataset": None}, device)
    teacher.metadata.update(format=FORMAT, profile="lidar",
                            snapshot_identity=current["snapshot"]["snapshot_identity"],
                            prepared_path=current["snapshot"]["prepared_path"],
                            model_times=[0.0, 1.0], observed_indices=[0, 1],
                            heldout_indices=[], source_compatibility=current)
    teacher.model.eval().requires_grad_(False)
    return teacher
