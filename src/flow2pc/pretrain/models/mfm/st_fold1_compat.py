"""Audited compatibility for the historical ST fold-1 seed-42 MFM teacher."""

import hashlib
import json
import subprocess
from pathlib import Path

from flow2pc.data.mfm_catalog import FORMAT, digest
from flow2pc.utils.mfm_source import fingerprint
from flow2pc.utils.paths import MFM_LOCAL_ROOT, REPO_ROOT

MODE = "st_fold1_seed42_reviewed_v1"
REVISION = "0bcb02154926819bb4f87dff10a6f7deba806cfa"
PAIRS = {42: {
    "binding": "703964140a9fec950b10f22d38929cff42b476fe25b8a1b0f06fd31583d12de2",
    "snapshot": "3768a0aae65ce618f500968952b518bd408ef30cfc8d4116aa8f7aad2e819b4a",
    "flow": "9c436b2f84e160ddebef09f348a1d2da60a610e348f1da76c4823d7c92df2a18",
    "geopath": "70d81b9ae1ce8cadaf74e60297f5e7a83db0d84b052d33bfb80aa0df0a56d0d0",
}}
HISTORICAL_ADAPTERS = {
    "snapshots.py": "175ad685683ce2a62f05a7b1f2460d4eeda7236c85fc7d0ff090b0ed92880b23",
    "snapshot_native.py": "fc7b76a6a8ab05898ed565399d33436b6a29a0b43cd668b4c6236a3ac412bfcf",
    "model.py": "b6a9812b7453a436f97690d7c1c306c204fb42cc45d0393ef8b6eea937b664c9",
    "adapter.py": "252712005f82fc58c05341031066b0bc7b36eba5cdf407788f291f5d2f39a9c6",
}
REVIEWED_ADAPTERS = {**HISTORICAL_ADAPTERS,
                    "snapshots.py": "339f8a363bfc58871c10dc6200f87af6bc35d7d02d771e99af760210140b1acb",
                    "adapter.py": "a3a5c7fea63cc4158c123eb6902ff074901172e39df199eac405e2b5d0c81170"}
REVIEWED_HELPERS = {
    "src/flow2pc/pretrain/models/mfm/base.py": "fa68f2820778b995061ea0e79c6fbf986c5ca94ee5e7593a26e68cf673325ea2",
    "src/flow2pc/utils/mfm_source.py": "bb1b663548019c80eae13e5660cceedaa0a09b9160fabb8c9ba0bbfcb7be12bd",
    "src/flow2pc/data/mfm_catalog.py": "905c4da667ccb6adf4d120e450dd3f132fbef17370ed33b82fbaec12d12cf259",
}


def historical_snapshot_content(content):
    """Reverse only the reviewed training-preparation additions, in memory."""
    content = content.replace(
        '    if ("profile" not in data.get("params", {}) or set(data["params"]) - {"profile", "st_native_root", "st_heldout_index"}\n'
        '            or (set(data["params"]) & {"st_native_root", "st_heldout_index"} and data["params"]["profile"] != "st")\n'
        '            or ("st_heldout_index" in data["params"] and (type(data["params"]["st_heldout_index"]) is not int or data["params"]["st_heldout_index"] not in (1, 2) or not data["params"].get("st_native_root")))):\n',
        '    if ("profile" not in data.get("params", {}) or set(data["params"]) - {"profile", "st_native_root"}\n'
        '            or ("st_native_root" in data["params"] and data["params"]["profile"] != "st")):\n',
    )
    content = content.replace(
        '                        st_native_root=path(native_root),\n'
        '                        st_heldout_index=config["data"]["params"].get("st_heldout_index", 1))\n',
        '                        st_native_root=path(native_root))\n',
    )
    return content


def audit(pair_path, flow_path, geopath_path, source, data_root):
    """Verify exact fold-1 pair, source, adapter history and saved arrays."""
    from flow2pc.pretrain.models.mfm.snapshots import source_identity

    pair_path, source, data_root = Path(pair_path), Path(source).resolve(), Path(data_root).resolve()
    if source != MFM_LOCAL_ROOT.resolve():
        raise ValueError("ST compatibility requires the bundled MFM source")
    pair = json.loads(pair_path.read_text())
    binding = pair["binding"]
    seed = binding.get("args", {}).get("seed_current")
    approved = PAIRS.get(seed)
    if (approved is None or pair.get("binding_identity") != approved["binding"]
            or digest(binding) != approved["binding"] or binding.get("format") != FORMAT
            or binding.get("profile") != "st" or binding.get("snapshot_identity") != approved["snapshot"]):
        raise ValueError("Not an approved ST fold-1 checkpoint binding")
    for role, path in (("flow", Path(flow_path)), ("geopath", Path(geopath_path))):
        if pair["files"][role]["sha256"] != approved[role] or fingerprint(path) != approved[role]:
            raise ValueError(f"ST {role} checkpoint checksum mismatch")
    expected, actual = binding["source"], source_identity(source)
    if expected.get("revision") != REVISION or expected.get("adapter_files") != HISTORICAL_ADAPTERS:
        raise ValueError("Unexpected ST historical source identity")
    if (expected.get("files") != actual.get("files") or actual.get("adapter_files") != REVIEWED_ADAPTERS
            or not actual.get("revision")):
        raise ValueError("ST source or adapter differs from the reviewed compatibility version")
    for name, expected_hash in REVIEWED_HELPERS.items():
        if fingerprint(REPO_ROOT / name) != expected_hash:
            raise ValueError(f"ST helper differs from the reviewed version: {name}")
    for name, expected_hash in HISTORICAL_ADAPTERS.items():
        relative = f"src/flow2pc/pretrain/models/mfm/{name}"
        if name == "snapshots.py":
            # The checkpoint bound an uncommitted historical worktree. Reverse
            # only the reviewed later holdout-preparation additions, then prove
            # exact historical content by its checkpoint-bound hash. Inference
            # construction and loading code is identical between these files.
            content = (REPO_ROOT / relative).read_text()
            content = historical_snapshot_content(content)
            if hashlib.sha256(content.encode()).hexdigest() != expected_hash:
                raise ValueError("Cannot reconstruct checkpoint-bound ST fold-1 snapshot adapter")
        else:
            result = subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{REVISION}:{relative}"],
                                    capture_output=True, check=False)
            if result.returncode or hashlib.sha256(result.stdout).hexdigest() != expected_hash:
                raise ValueError(f"Historical ST adapter unavailable or changed: {name}")
    manifest = json.loads((data_root / "manifest.json").read_text())
    if (manifest.get("format") != FORMAT or manifest.get("identity") != approved["snapshot"]
            or digest({k: v for k, v in manifest.items() if k != "identity"}) != approved["snapshot"]
            or manifest.get("profile") != "st" or manifest.get("heldout_indices") != [1]
            or manifest.get("split_seed") != seed):
        raise ValueError("ST fold-1 dataset manifest identity mismatch")
    arrays, sizes = manifest["arrays"], manifest["marginal_sizes"]
    expected_arrays = {f"{i}_{kind}.npy" for i in range(len(sizes)) for kind in ("values", "train", "validation")}
    if set(arrays) != expected_arrays or manifest.get("metric_reference_count") != 0:
        raise ValueError("ST dataset manifest has unexpected arrays")
    for name, expected_hash in arrays.items():
        if Path(name).name != name or fingerprint(data_root / name) != expected_hash:
            raise ValueError(f"ST dataset array checksum mismatch: {name}")
    return {"mode": MODE, "seed": seed, "heldout_index": 1,
            "binding_identity": approved["binding"], "snapshot_identity": approved["snapshot"],
            "checkpoint_sha256": {role: approved[role] for role in ("flow", "geopath")},
            "source_original": expected, "source_current": actual, "reviewed_helpers": dict(REVIEWED_HELPERS),
            "compatibility_loader_sha256": fingerprint(Path(__file__)),
            "review": "snapshot changes only training-time holdout preparation; velocity adapter adds device/dtype validation; unconditional teacher uses current context API"}


def load_teacher(config, data_root, device):
    """Restore the approved fold-1 pair after explicit compatibility checks."""
    import torch
    from flow2pc.pretrain.models.mfm.adapter import MetricPathSampler, MetricVelocity
    from flow2pc.pretrain.models.mfm.base import LoadedTeacher
    from flow2pc.pretrain.models.mfm.model import network_from_checkpoint

    flow_path, geo_path = Path(config["checkpoint_path"]), Path(config["geopath_checkpoint"])
    pair_path = flow_path.resolve().parent.parent / "teacher_pair.json"
    provenance = audit(pair_path, flow_path, geo_path, config["repo_path"], data_root)
    pair = json.loads(pair_path.read_text())
    binding = pair["binding"]
    approved = PAIRS[provenance["seed"]]
    if pair.get("binding_identity") != approved["binding"] or digest(binding) != approved["binding"]:
        raise ValueError("ST checkpoint binding changed during loading")
    payloads = {}
    for role, path in (("flow", flow_path), ("geopath", geo_path)):
        if fingerprint(path) != approved[role]:
            raise ValueError(f"ST {role} checkpoint changed during loading")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("binding") != binding or payload.get("role") != role:
            raise ValueError(f"ST {role} checkpoint payload binding mismatch")
        payloads[role] = payload
    args, source = binding["args"], str(Path(config["repo_path"]).resolve())
    flow = network_from_checkpoint(payloads["flow"], args, repo_path=source).to(device)
    geo = network_from_checkpoint(payloads["geopath"], args, geopath=True, repo_path=source).to(device)
    model = MetricVelocity(flow, (args["dim"],)).eval().requires_grad_(False)
    geo.eval().requires_grad_(False)
    metadata = {**binding, "repo_path": source, "sample_shape": [args["dim"]],
                "flow_sha256": approved["flow"], "geopath_sha256": approved["geopath"],
                "source_compatibility": provenance}
    return LoadedTeacher(model, metadata, path_sampler=MetricPathSampler(
        geo, sigma=args["sigma"], ot_method=args["optimal_transport_method"]))
