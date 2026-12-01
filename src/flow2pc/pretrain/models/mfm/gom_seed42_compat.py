"""Explicit, audited compatibility for the selected historical GoM teacher.

The regular snapshot loader remains strict. This path accepts exactly one
checkpoint pair and one reviewed adapter drift, without altering source_identity.
"""

import hashlib
import json
import subprocess
from pathlib import Path

from flow2pc.data.mfm_catalog import FORMAT, digest
from flow2pc.utils.mfm_source import fingerprint
from flow2pc.utils.paths import REPO_ROOT

MODE = "gom_seed42_reviewed_v1"
REVISION = "0bcb02154926819bb4f87dff10a6f7deba806cfa"
BINDING = "4d0f5cdd2bc5faec129eab6a2c5666a91f148ea01dd95bf469f918e1e3319564"
SNAPSHOT = "e7230f3b8676998d7b69e6d125370e91f9fda29627af09bb396b64276915f8de"
CHECKPOINTS = {
    "flow": "5c9b90e1bfa54da00387b6aad0c5cb1142498bd98630f5857d958fe10c969607",
    "geopath": "d783c489192e493a89beab3721ba767667a69a1852dcd4fb0031b4f36225e328",
}
HISTORICAL_ADAPTERS = {
    "snapshots.py": "e9504e6a7c1bbc6448273b505e4946cf6e5db663bd4e6e032d6b733fce7244f0",
    "snapshot_native.py": "fc7b76a6a8ab05898ed565399d33436b6a29a0b43cd668b4c6236a3ac412bfcf",
    "model.py": "b6a9812b7453a436f97690d7c1c306c204fb42cc45d0393ef8b6eea937b664c9",
    "adapter.py": "252712005f82fc58c05341031066b0bc7b36eba5cdf407788f291f5d2f39a9c6",
}
REVIEWED_ADAPTERS = {
    **HISTORICAL_ADAPTERS,
    "snapshots.py": "339f8a363bfc58871c10dc6200f87af6bc35d7d02d771e99af760210140b1acb",
    "adapter.py": "a3a5c7fea63cc4158c123eb6902ff074901172e39df199eac405e2b5d0c81170",
}
REVIEWED_HELPERS = {
    "src/flow2pc/pretrain/models/mfm/base.py": "fa68f2820778b995061ea0e79c6fbf986c5ca94ee5e7593a26e68cf673325ea2",
    "src/flow2pc/utils/mfm_source.py": "bb1b663548019c80eae13e5660cceedaa0a09b9160fabb8c9ba0bbfcb7be12bd",
    "src/flow2pc/data/mfm_catalog.py": "905c4da667ccb6adf4d120e450dd3f132fbef17370ed33b82fbaec12d12cf259",
}


def audit(pair_path, flow_path, geopath_path, source, data_root):
    """Check the pinned pair, all source files, historical adapters and dataset."""
    from flow2pc.pretrain.models.mfm.snapshots import source_identity

    pair_path, source, data_root = Path(pair_path), Path(source).resolve(), Path(data_root).resolve()
    pair = json.loads(pair_path.read_text())
    binding = pair["binding"]
    if (pair.get("binding_identity") != BINDING or digest(binding) != BINDING
            or binding.get("format") != FORMAT or binding.get("profile") != "gom"
            or binding.get("args", {}).get("seed_current") != 42
            or binding.get("snapshot_identity") != SNAPSHOT):
        raise ValueError("Not the approved GoM seed-42 checkpoint binding")
    for role, path in (("flow", Path(flow_path)), ("geopath", Path(geopath_path))):
        if pair["files"][role]["sha256"] != CHECKPOINTS[role] or fingerprint(path) != CHECKPOINTS[role]:
            raise ValueError(f"GoM {role} checkpoint checksum mismatch")
    expected = binding["source"]
    actual = source_identity(source)
    if expected.get("revision") != REVISION or expected.get("adapter_files") != HISTORICAL_ADAPTERS:
        raise ValueError("Unexpected GoM historical source identity")
    if (actual.get("files") != expected.get("files") or actual.get("adapter_files") != REVIEWED_ADAPTERS
            or not actual.get("revision")):
        raise ValueError("GoM source or adapter differs from the reviewed compatibility version")
    for name, expected_hash in REVIEWED_HELPERS.items():
        if fingerprint(REPO_ROOT / name) != expected_hash:
            raise ValueError(f"GoM helper differs from the reviewed compatibility version: {name}")
    for name, expected_hash in HISTORICAL_ADAPTERS.items():
        relative = f"src/flow2pc/pretrain/models/mfm/{name}"
        result = subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{REVISION}:{relative}"],
                                capture_output=True, check=False)
        if result.returncode or hashlib.sha256(result.stdout).hexdigest() != expected_hash:
            raise ValueError(f"Historical GoM adapter unavailable or changed: {name}")
    manifest = json.loads((data_root / "manifest.json").read_text())
    if (manifest.get("format") != FORMAT or manifest.get("identity") != SNAPSHOT
            or digest({k: v for k, v in manifest.items() if k != "identity"}) != SNAPSHOT
            or manifest.get("profile") != "gom"):
        raise ValueError("GoM dataset manifest identity mismatch")
    sizes = manifest["marginal_sizes"]
    arrays = manifest["arrays"]
    expected_arrays = {f"{i}_{kind}.npy" for i in range(len(sizes)) for kind in ("values", "train", "validation")}
    if set(arrays) != expected_arrays or manifest.get("metric_reference_count") != 0:
        raise ValueError("GoM dataset manifest has unexpected arrays")
    for name, expected_hash in arrays.items():
        if Path(name).name != name or fingerprint(data_root / name) != expected_hash:
            raise ValueError(f"GoM dataset array checksum mismatch: {name}")
    return {"mode": MODE, "binding_identity": BINDING, "snapshot_identity": SNAPSHOT,
            "checkpoint_sha256": dict(CHECKPOINTS), "source_original": expected,
            "source_current": actual, "reviewed_helpers": dict(REVIEWED_HELPERS),
            "compatibility_loader_sha256": fingerprint(Path(__file__)),
            "review": "snapshot loader unchanged; adapter adds device/dtype validation; unconditional teacher uses current context API; exact reviewed hashes required"}


def load_teacher(config, data_root, device):
    """Restore the approved pair after explicit compatibility checks."""
    import torch
    from flow2pc.pretrain.models.mfm.adapter import MetricPathSampler, MetricVelocity
    from flow2pc.pretrain.models.mfm.base import LoadedTeacher
    from flow2pc.pretrain.models.mfm.model import network_from_checkpoint

    flow_path, geo_path = Path(config["checkpoint_path"]), Path(config["geopath_checkpoint"])
    pair_path = flow_path.resolve().parent.parent / "teacher_pair.json"
    provenance = audit(pair_path, flow_path, geo_path, config["repo_path"], data_root)
    pair = json.loads(pair_path.read_text())
    binding, payloads = pair["binding"], {}
    if pair.get("binding_identity") != BINDING or digest(binding) != BINDING:
        raise ValueError("GoM checkpoint binding changed during loading")
    for role, path in (("flow", flow_path), ("geopath", geo_path)):
        if fingerprint(path) != CHECKPOINTS[role]:
            raise ValueError(f"GoM {role} checkpoint changed during loading")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("binding") != binding or payload.get("role") != role:
            raise ValueError(f"GoM {role} checkpoint payload binding mismatch")
        payloads[role] = payload
    args, source = binding["args"], str(Path(config["repo_path"]).resolve())
    flow = network_from_checkpoint(payloads["flow"], args, repo_path=source).to(device)
    geo = network_from_checkpoint(payloads["geopath"], args, geopath=True, repo_path=source).to(device)
    model = MetricVelocity(flow, (args["dim"],)).eval().requires_grad_(False)
    geo.eval().requires_grad_(False)
    metadata = {**binding, "repo_path": source, "sample_shape": [args["dim"]],
                "flow_sha256": CHECKPOINTS["flow"], "geopath_sha256": CHECKPOINTS["geopath"],
                "source_compatibility": provenance}
    return LoadedTeacher(model, metadata, path_sampler=MetricPathSampler(
        geo, sigma=args["sigma"], ot_method=args["optimal_transport_method"]))
