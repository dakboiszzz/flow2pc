"""Bind native MFM single-cell distillation to explicit local inputs."""

import hashlib
import math
import subprocess
from pathlib import Path

from flow2pc.utils.mfm_source import fingerprint
from flow2pc.utils.paths import MFM_LOCAL_ROOT, REPO_ROOT

FORMAT = "mfm_native_single_cell_v1"
RUNTIME_FILES = (
    "src/flow2pc/pretrain/models/mfm/checkpoint_adapter.py",
    "src/flow2pc/pretrain/models/mfm/base.py",
    "src/flow2pc/utils/mfm_source.py",
    "src/flow2pc/data/metric_common.py",
    "src/flow2pc/data/metric_base.py",
    "src/flow2pc/data/metric_registry.py",
    "src/flow2pc/distill/native_single_cell.py",
    "src/flow2pc/distill/runner.py",
    "src/flow2pc/distill/source_nll.py",
    "src/flow2pc/distill/observed_nll.py",
    "src/flow2pc/distill/direct_sampling.py",
    "src/flow2pc/distill/mfm_rollout_validation.py",
    "src/flow2pc/distill/sampling.py",
    "src/flow2pc/distill/student.py",
    "src/flow2pc/evaluation/metric_flow.py",
    "src/flow2pc/evaluation/ode.py",
    "src/flow2pc/utils/mfm_config.py",
    "src/flow2pc/utils/experiment_protocols.py",
    "src/flow2pc/pc/hclt_pc.py",
    "src/flow2pc/pc/gaussian_pc.py",
    "src/flow2pc/pc/metric_topology.py",
)
TRAINING_REVISION = "0bcb02154926819bb4f87dff10a6f7deba806cfa"
REFERENCE_FILES = (
    "src/flow2pc/pretrain/models/mfm/checkpoint_adapter.py",
    "src/flow2pc/pretrain/models/mfm/model.py",
    "src/flow2pc/utils/mfm_source.py",
    "src/flow2pc/pretrain/models/mfm/_source/mfm/networks/flow_networks/mlp.py",
    "src/flow2pc/pretrain/models/mfm/_source/mfm/networks/geopath_networks/mlp.py",
    "src/flow2pc/pretrain/models/mfm/_source/mfm/networks/mlp_base.py",
    "src/flow2pc/pretrain/models/mfm/_source/mfm/flow_matchers/ema.py",
)
REVIEWED_DRIFT = {
    "src/flow2pc/pretrain/models/mfm/adapter.py": (
        "252712005f82fc58c05341031066b0bc7b36eba5cdf407788f291f5d2f39a9c6",
        "a3a5c7fea63cc4158c123eb6902ff074901172e39df199eac405e2b5d0c81170"),
    "src/flow2pc/pretrain/models/mfm/base.py": (
        "5ab61b4ec0d2583577cdbc516a26b0ea303ae0d98c62c3c23e1d7ab180dc7908",
        "fa68f2820778b995061ea0e79c6fbf986c5ca94ee5e7593a26e68cf673325ea2"),
}


def audit_reference_source(revision, source):
    """Compare inference code with the recorded Git revision, not a dirty tree."""
    if revision != TRAINING_REVISION:
        raise ValueError("Native single-cell teacher has an unreviewed source revision")
    if Path(source).resolve() != MFM_LOCAL_ROOT.resolve():
        raise ValueError("Native single-cell checkpoints require the bundled MFM source")
    compared = {}
    for name in (*REFERENCE_FILES, *REVIEWED_DRIFT):
        result = subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{revision}:{name}"],
                                capture_output=True, check=False)
        if result.returncode:
            raise ValueError(f"Cannot inspect historical MFM source: {name}")
        historical = hashlib.sha256(result.stdout).hexdigest()
        current = fingerprint(REPO_ROOT / name)
        if name in REVIEWED_DRIFT:
            if (historical, current) != REVIEWED_DRIFT[name]:
                raise ValueError(f"Unreviewed native single-cell adapter drift: {name}")
        elif historical != current:
            raise ValueError(f"Native single-cell inference source differs from Git revision: {name}")
        compared[name] = {"historical_git_sha256": historical, "current_sha256": current}
    return {"recorded_git_revision": revision, "files": compared,
            "limitation": "native checkpoints do not record source-file hashes; historical worktree state is unknown",
            "review": "adapter adds device/dtype validation; unconditional teacher wrapper uses current context API"}


def verify_inputs(config, data_path, seed, provenance):
    """Check the recorded teacher pair and current source before model loading."""
    from flow2pc.pretrain.models.mfm.snapshots import source_identity

    required = {"format", "family", "dim", "seed", "heldout_index", "teacher_settings",
                "flow_sha256", "geopath_sha256", "data_path", "data_sha256",
                "historical_data_identity", "historical_source_identity",
                "teacher_source_revision", "reference_source_audit", "current_source"}
    if (not isinstance(provenance, dict) or required - provenance.keys()
            or provenance.get("format") != FORMAT or provenance.get("family") not in ("cite", "multi", "eb")):
        raise ValueError("Invalid native single-cell provenance")
    if (provenance["historical_data_identity"] != "unverified; original data hash not present in inspected run metadata"
            or provenance["historical_source_identity"] != "unverified; native checkpoint has no saved source-file hashes"):
        raise ValueError("Native single-cell provenance must disclose historical identity limits")
    if type(seed) is not int or seed != provenance.get("seed"):
        raise ValueError("Native single-cell teacher/student seed mismatch")
    if not config.get("repo_path") or not data_path:
        raise ValueError("Native single-cell configuration requires explicit source and data paths")
    source, data_path = Path(config["repo_path"]).resolve(), Path(data_path).resolve()
    if audit_reference_source(provenance.get("teacher_source_revision"), source) != provenance.get("reference_source_audit"):
        raise ValueError("Native single-cell reference-source audit differs from configuration")
    if str(data_path) != provenance.get("data_path") or fingerprint(data_path) != provenance.get("data_sha256"):
        raise ValueError("Native single-cell data file differs from the prepared configuration")
    flow, geo = Path(config["checkpoint_path"]).resolve(), Path(config["geopath_checkpoint"]).resolve()
    if flow.parent.name != "flow_model" or geo.parent.name != "geopath_model" or flow.parent.parent != geo.parent.parent:
        raise ValueError("Native flow and geopath must belong to the same teacher run")
    for name, path in (("flow", flow), ("geopath", geo)):
        if fingerprint(path) != provenance.get(f"{name}_sha256"):
            raise ValueError(f"Native single-cell {name} checkpoint checksum mismatch")
    expected_source = provenance["current_source"]
    if not isinstance(expected_source, dict) or {"files", "adapter_files", "revision", "runtime_files"} - expected_source.keys():
        raise ValueError("Incomplete native single-cell source provenance")
    runtime = expected_source.get("runtime_files", {})
    if source_identity(source) != {key: expected_source[key] for key in ("files", "adapter_files", "revision")}:
        raise ValueError("Native single-cell source changed since configuration preparation")
    if set(runtime) != set(RUNTIME_FILES):
        raise ValueError("Incomplete native single-cell runtime provenance")
    for relative, expected in runtime.items():
        if fingerprint(REPO_ROOT / relative) != expected:
            raise ValueError(f"Native single-cell runtime changed: {relative}")


def verify_loaded(teacher, data, provenance):
    """Check checkpoint hyperparameters and loaded populations against the run."""
    args = teacher.metadata["args"]
    for key, expected in (("data_type", "scrna"), ("data_name", provenance["family"]),
                          ("dim", provenance["dim"]), ("seed_current", provenance["seed"]),
                          ("t_exclude_current", provenance["heldout_index"])):
        if args.get(key) != expected:
            raise ValueError(f"Native single-cell checkpoint metadata mismatch: {key}")
    for key, expected in provenance["teacher_settings"].items():
        if args.get(key) != expected:
            raise ValueError(f"Native single-cell checkpoint setting mismatch: {key}")
    if data.heldout_indices != [provenance["heldout_index"]]:
        raise ValueError("Native single-cell loaded fold differs from teacher")
    labels = data.source_info.get("labels")
    expected_labels = ([2, 3, 4, 7] if provenance["family"] in ("cite", "multi") else
                       ["Day 00-03", "Day 06-09", "Day 12-15", "Day 18-21", "Day 24-27"])
    if labels != expected_labels:
        raise ValueError("Native single-cell time labels differ from the expected dataset")
    times = data.times.tolist()
    if len(times) != len(expected_labels) or any(
        not math.isclose(value, i / (len(times) - 1), rel_tol=0, abs_tol=1e-7)
        for i, value in enumerate(times)
    ):
        raise ValueError("Native single-cell model-time grid differs from teacher's ordinal grid")
    files = data.source_info.get("files", [])
    if len(files) != 1 or files[0]["sha256"] != provenance["data_sha256"]:
        raise ValueError("Native single-cell data changed while loading")
    teacher.metadata["native_single_cell_provenance"] = provenance
    data.source_info["native_single_cell_provenance"] = provenance
