#!/usr/bin/env python3
"""Prepare MMFM main-result HCLT distillation; launch only with --launch."""

import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
from datetime import datetime, timezone
from uuid import uuid4

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/mfm"))
from distill_inventory import inspect_checkpoint

_launcher_spec = importlib.util.spec_from_file_location(
    "flow2pc_mfm_gpu_launcher", ROOT / "scripts/mfm/distill_main_results.py")
_launcher = importlib.util.module_from_spec(_launcher_spec)
_launcher_spec.loader.exec_module(_launcher)
launch = _launcher.launch

INPUT = ROOT / "outputs/pretrain/mmfm/main results"
OUTPUT = ROOT / "outputs/distill/mmfm"
SUPPORTED = {"arch", "beijing", "cell_tracking", "cite5", "cite50", "cite100",
             "eb_pca5", "gom", "knot", "lidar", "multi5", "multi50", "multi100", "sphere"}
PROFILES = SUPPORTED | {"st"}


def records(root, *, verify_arrays=False, profiles=None):
    items = []
    for path in sorted(root.rglob("checkpoints/best.pt")):
        item = inspect_checkpoint(path)
        if profiles and item.get("profile") not in profiles:
            continue
        items.append(inspect_checkpoint(path, verify_arrays=True) if verify_arrays else item)
    for item in items:
        item["status"] = "ready" if item["teacher_status"] in ("metadata_verified", "files_verified") else "blocked"
        profile = item.get("profile")
        if profile not in SUPPORTED:
            item["status"] = "blocked"
            item["reasons"].append("no reviewed scalar teacher-matched student selection protocol")
        if not Path(item["run"], "resolved_config.json").is_file():
            item["status"] = "blocked"
            item["reasons"].append("saved teacher evaluation configuration missing")
        if profile in ("knot", "lidar"):
            name = "validation_score.json" if profile == "knot" else "validation_endpoint_w1.json"
            try:
                report = json.loads((Path(item["run"]) / "eval" / name).read_text())
                steps = report.get("steps_per_interval", report.get("steps"))
                score = report.get("mean_w1", report.get("validation_w1"))
                if (report.get("checkpoint_sha256") != item.get("checkpoint_sha256")
                        or report.get("snapshot_identity") != item.get("snapshot_identity")
                        or report.get("solver") != "euler_fixed" or steps != 100
                        or type(score) not in (float, int) or not math.isfinite(score)):
                    raise ValueError("saved validation score is incompatible with the checkpoint")
                item["teacher_validation_w1"] = score
            except (OSError, ValueError, TypeError) as error:
                item["status"] = "blocked"
                item["reasons"].append(f"invalid {profile} teacher validation report: {error}")
    found = {item.get("profile") for item in items}
    for profile in sorted((set(profiles) if profiles else PROFILES) - found):
        items.append({"profile": profile, "status": "blocked", "teacher_status": "missing",
                      "reasons": ["no best.pt for this dataset under the selected checkpoint root"]})
    return items


def make_config(record, destination, *, wandb_mode):
    profile = record["profile"]
    saved = json.loads((Path(record["run"]) / "resolved_config.json").read_text())
    evaluation = dict(saved.get("evaluation", {}))
    evaluation.update(enabled=True, metric_space="dataset", batch_size=128,
                      paired_trajectory_from_initial=True)
    evaluation.pop("time_indices", None)
    if profile == "beijing":
        evaluation.update(samples=0, solver="dopri5", tolerance=1e-5, max_nfe=50000,
                          source_split="all", reference_split="all", rollout_origin="earliest")
    elif profile in ("cell_tracking", "knot", "lidar"):
        evaluation.update(samples=0, solver="euler_fixed", ode_substeps=100,
                          source_split="validation", reference_split="validation", rollout_origin="earliest")
    elif profile in ("arch", "sphere"):
        evaluation.update(samples=0, solver="euler_fixed", ode_substeps=100,
                          source_split="all", reference_split="all", rollout_origin="earliest")
    else:
        evaluation.update(source_split="all", reference_split="all")
    return {"stage": "distill", "seed": record["seed"],
            "teacher": {"name": "mmfm", "checkpoint": record["checkpoint"],
                        "params": {"checkpoint_sha256": record["checkpoint_sha256"]}},
            "data": {"name": record["dataset"], "root": record["data_root"]},
            "student": {"name": "hclt", "params": {}},
            "distillation": {"steps": 20000, "batch_size": 128, "lr": 0.001,
                             "device": "auto", "validation_scope": "dataset",
                             "validation_population_metrics": True,
                             "selection_metric": "teacher_rollout"},
            "output": {"dir": str(destination)}, "evaluation": evaluation,
            "wandb": {"project": "flow2pc", "mode": wandb_mode,
                      "group": f"{profile}-mmfm-hclt"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--profiles", nargs="+", choices=sorted(PROFILES))
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="offline")
    parser.add_argument("--gpus", default="auto")
    parser.add_argument("--min-free-gb", type=float, default=8.0)
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument("--poll-seconds", type=int, default=20)
    _launcher.add_velocity_ode_options(parser)
    args = parser.parse_args()
    _launcher.validate_velocity_ode_options(parser, args)
    if not math.isfinite(args.min_free_gb) or args.min_free_gb <= 0 or args.workers_per_gpu < 0 or args.poll_seconds < 1:
        parser.error("Invalid GPU scheduling options")
    root = args.input.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Input checkpoint directory does not exist: {root}")
    items = records(root, verify_arrays=args.prepare or args.launch, profiles=args.profiles)
    if args.seeds:
        items = [item for item in items if item.get("seed") in args.seeds]
    if args.folds:
        items = [item for item in items if (item.get("heldout_indices") or [None])[0] in args.folds]
    if not (args.prepare or args.launch):
        print(json.dumps(items, indent=2, allow_nan=False))
        return
    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    batches, grouped, jobs = {}, {}, []
    for item in items:
        profile = item["profile"]
        if profile not in batches:
            batch = args.output_root.expanduser().resolve() / profile / batch_id
            batch.mkdir(parents=True, exist_ok=False)
            batches[profile], grouped[profile] = batch, []
        batch = batches[profile]
        grouped[profile].append(item)
        if item["status"] != "ready":
            continue
        holdouts = item.get("heldout_indices") or []
        fold = f"fold-{holdouts[0]}" if len(holdouts) == 1 else "all-times"
        name = Path(fold) / f"seed-{item['seed']}" / "hclt"
        destination = batch / "runs" / name
        config_path = (batch / "configs" / name).with_suffix(".yaml")
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config = make_config(item, destination, wandb_mode=args.wandb_mode)
        config_path.write_text(yaml.safe_dump(_launcher.velocity_ode_recipe(config, args, profile), sort_keys=False))
        item["config"] = str(config_path)
        jobs.append(str(config_path))
    for profile, batch in batches.items():
        (batch / "inventory.json").write_text(json.dumps(grouped[profile], indent=2, allow_nan=False) + "\n")
        print(f"{profile} inventory: {batch / 'inventory.json'}", flush=True)
    print(f"Prepared {len(jobs)} jobs; {len(items) - len(jobs)} blocked.", flush=True)
    if args.launch:
        if not jobs:
            raise SystemExit("No verified MMFM jobs to launch; inspect the inventory")
        launch(jobs, args)


if __name__ == "__main__":
    main()
