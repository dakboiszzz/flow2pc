#!/usr/bin/env python3
"""Initial/observed-time NLL runs using existing recipes and the student queue.

Metadata-only --dry-run does not import Torch or launch GPU/model work.
No automatic lambda winner is selected from population/test metrics.
"""

import argparse
import copy
import csv
import hashlib
import io
import json
import math
from pathlib import Path

import run_otpfm_distill_sweep as sweep

batch, ROOT = sweep.batch, sweep.ROOT
DATASETS = ("st", "cite5", "cite50", "cite100", "knot", "gom", "beijing")
OBSERVED_DATASETS = ("st", "knot", "cite5", "cite50", "cite100", "gom", "beijing")


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--method", choices=("both", "alicfm", "otpfm"), default="both")
    cli.add_argument("--datasets", nargs="+", choices=DATASETS, default=["st"])
    cli.add_argument("--nll-scope", choices=("initial", "observed"), default="initial")
    cli.add_argument("--weights", nargs="+", type=float,
                     help="Override NLL weights; observed defaults to each recipe's weight")
    cli.add_argument("--lr-factors", nargs="+", type=float, default=[1.],
                     help="Multiply each method's selected learning rate; default preserves the original pilot")
    cli.add_argument("--steps", type=int)
    cli.add_argument("--knot-time-features", nargs="+", type=int,
                     help="Optional knot-only time-feature axis; other datasets keep their preset")
    cli.add_argument("--output-root", type=Path, default=Path("/data/lthung/flow2pc/distill/source-nll-pilot-v1"))
    cli.add_argument("--gpus", default="7", help="Physical GPU 7 only")
    cli.add_argument("--gpu-memory-budget-gb", type=float, default=16., help="Combined decimal GB, maximum 16")
    cli.add_argument("--workers-per-gpu", type=int, default=2)
    cli.add_argument("--max-parallel", type=int, default=2)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--min-free-gb", type=float, default=8.)
    cli.add_argument("--min-disk-free-gb", type=float, default=20.)
    cli.add_argument("--worker-retries", type=int, default=0)
    cli.add_argument("--mode", choices=("online", "offline", "disabled"), default="online")
    cli.add_argument("--retry-incomplete", action="store_true")
    cli.add_argument("--summarize-only", action="store_true")
    cli.add_argument("--dry-run", action="store_true")
    return cli


def build_runs(args):
    datasets = getattr(args, "datasets", ["st"])
    scope = getattr(args, "nll_scope", "initial")
    if scope == "observed" and set(datasets) - set(OBSERVED_DATASETS):
        raise ValueError("Observed-time NLL recipes support: " + ", ".join(OBSERVED_DATASETS))
    weights = args.weights if args.weights is not None else ([None] if scope == "observed" else [0., .01, .1, 1.])
    if not datasets or len(set(datasets)) != len(datasets) or set(datasets) - set(DATASETS):
        raise ValueError("Use distinct supported datasets: " + ", ".join(DATASETS))
    if (not weights or len(set(weights)) != len(weights)
            or any(w is not None and (not math.isfinite(w) or w < 0) for w in weights)
            or not args.lr_factors or len(set(args.lr_factors)) != len(args.lr_factors)
            or any(not math.isfinite(f) or f <= 0 for f in args.lr_factors)
            or (args.steps is not None and args.steps < 1)):
        raise ValueError("Use distinct finite nonnegative NLL weights, positive LR factors and positive steps")
    knot_features = getattr(args, "knot_time_features", None)
    if knot_features is not None and (
            "knot" not in datasets or not knot_features or len(set(knot_features)) != len(knot_features)
            or any(v < 2 or v % 2 for v in knot_features)):
        raise ValueError("--knot-time-features requires knot and distinct positive even sizes >=2")
    methods = ("alicfm", "otpfm") if args.method == "both" else (args.method,)
    runs = []
    for configured_weight in weights:
        for factor in args.lr_factors:
            for dataset, method in ((dataset, method) for dataset in datasets for method in methods):
                folder = "observed_density" if scope == "observed" else "source_anchor"
                preset = sweep.load_config(ROOT / f"configs/distill/{method}/{folder}/{method}_{dataset}_hclt.yaml")
                for features in knot_features if dataset == "knot" and knot_features else [None]:
                    config = copy.deepcopy(preset)
                    if features is not None:
                        config["student"]["params"]["time_embedding_dim"] = features
                    cfg = config["distillation"]
                    weight_key = "observed_nll_weight" if scope == "observed" else "source_nll_weight"
                    weight = cfg[weight_key] if configured_weight is None else configured_weight
                    lr = cfg["lr"] * factor
                    if not math.isfinite(lr) or lr <= 0:
                        raise ValueError("Scaled learning rate must be finite and positive")
                    cfg.update({weight_key: weight, "lr": lr, "resume": True, "device": "cuda:0"})
                    if args.steps is not None:
                        cfg["steps"] = args.steps
                    signature = hashlib.sha256(json.dumps(batch.scientific_config(config), sort_keys=True,
                                                         allow_nan=False).encode()).hexdigest()[:12]
                    # Preserve the original pilot identities with default arguments.
                    lr_tag = "" if args.lr_factors == [1.] else f"-lr{lr:g}"
                    feature_tag = "" if features is None else f"-f{features}"
                    objective_tag = "observed" if scope == "observed" else "source"
                    name = f"{dataset}-{method}-hclt-{objective_tag}-nll{weight:g}{lr_tag}{feature_tag}-s{config['seed']}-{signature}"
                    output = args.output_root / method / dataset / name
                    config["output"]["dir"] = str(output)
                    config["logging"].update(project="flow2pc", mode=args.mode, name=name)
                    runs.append(batch.Run(dataset, name, config, output))
    if len({run.output for run in runs}) != len(runs):
        raise ValueError("Sweep settings produced duplicate output paths")
    return runs


def summary(args, runs, active, state):
    rows = []
    for run in runs:
        row = sweep.result_row(run)
        row.update(method=run.config["teacher"]["name"],
                   source_nll_weight=run.config["distillation"].get("source_nll_weight"),
                   source_nll_validation_enabled=(run.config["distillation"].get("source_nll_validation", True)
                                                  if "source_nll_weight" in run.config["distillation"] else None),
                   source_validation_nll_at_velocity_best=run.state.get("best_source_nll_per_dimension"),
                   initial_source_validation_nll=batch.read_json(run.output / "source_density_initial.json").get("source_nll_per_dimension"))
        row.update(nll_scope=getattr(args, "nll_scope", "initial"),
                   density_validation_scope=run.config["distillation"].get("observed_nll_validation_scope", "observed_rows")
                       if "observed_nll_weight" in run.config["distillation"] else None,
                   observed_nll_weight=run.config["distillation"].get("observed_nll_weight"),
                   observed_validation_nll_at_selected_checkpoint=run.state.get("best_observed_nll_per_dimension"),
                   initial_observed_validation_nll=batch.read_json(run.output / "observed_density_initial.json").get("observed_nll_per_dimension"))
        protocol = run.metrics.get("protocol", {})
        row.update(benchmark_metric=protocol.get("primary_distance"),
                   benchmark_coordinate_space=run.metrics.get("space"),
                   benchmark_rollout_origin=protocol.get("rollout_origin"),
                   benchmark_report=str(run.output / "eval/population/evaluation.json"))
        for key in ("direct_pc_emd_mean", "direct_pc_emd_heldout"):
            row[key] = run.metrics.get(key)
        teacher_distance = run.metrics.get("teacher_ode_emd_heldout")
        direct_distance = run.metrics.get("direct_pc_emd_heldout")
        row["direct_pc_emd_heldout_improvement_vs_teacher_pct"] = (
            100 * (teacher_distance - direct_distance) / teacher_distance
            if (isinstance(teacher_distance, (int, float)) and teacher_distance > 0
                and isinstance(direct_distance, (int, float))) else None)
        for key in ("teacher_ode_w2_mean", "teacher_ode_w2_heldout", "student_ode_w2_mean",
                    "student_ode_w2_heldout", "direct_pc_w2_mean", "direct_pc_w2_heldout"):
            row[key] = run.metrics.get(key)
        heldout = [v for v in run.metrics.get("by_time", {}).values() if v.get("heldout")]
        teacher_distances = [v["direct_pc_teacher_emd"] for v in heldout
                             if v.get("direct_pc_teacher_emd") is not None]
        row["direct_pc_teacher_emd_heldout"] = (sum(teacher_distances) / len(teacher_distances)
                                               if teacher_distances else None)
        rows.append(row)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    path = args.output_root / "summary.csv"
    temporary = path.with_suffix(".csv.tmp")
    try:
        temporary.write_text(stream.getvalue())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    batch.atomic_json(args.output_root / "_launcher/status.json", {
        "status": state, "total": len(runs),
        "counts": {name: sum(run.status == name for run in runs)
                   for name in ("pending", "running", "complete", "failed", "blocked", "interrupted")},
        "active": [{"run": worker["task"].name, "gpu": worker["device"],
                    "pid": worker["process"].pid} for worker in active],
        "selection_note": ("best.pt uses validation MSE + lambda * observed validation NLL within each run; "
                           "weighted losses are not comparable across lambda; no automatic lambda winner"
                           if all(r.config["distillation"].get("checkpoint_selection") == "validation_objective" for r in runs)
                           else "best.pt uses the declared per-recipe criterion; lambda is not selected automatically"),
    })


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    args.output_root = args.output_root.expanduser().resolve()
    try:
        runs = build_runs(args)
        # Existing execute() owns inspection, locking, resources and workers.
        args.latents = sorted({r.config["student"]["params"]["num_latents"] for r in runs})
        args.time_features = sorted({r.config["student"]["params"]["time_embedding_dim"] for r in runs})
        args.learning_rates = sorted({r.config["distillation"]["lr"] for r in runs})
        weight_key = "observed_nll_weight" if args.nll_scope == "observed" else "source_nll_weight"
        return sweep.execute(args, runs, report=summary, details={
            "grid": {weight_key: sorted({r.config["distillation"][weight_key] for r in runs}),
                     "lr_factors": args.lr_factors,
                     "learning_rates": args.learning_rates,
                     "knot_time_features": sorted({r.config["student"]["params"]["time_embedding_dim"]
                                                   for r in runs if r.dataset == "knot"})},
            "teachers": {r.config["teacher"]["name"] + "/" + r.dataset:
                         r.config["teacher"]["checkpoint"] for r in runs},
            "objective": f"mean velocity MSE + lambda * {args.nll_scope}-time NLL per coordinate",
            "training_pc_sampling": False,
            "density_training_split": ("uniform observed training time, then real train cells; held-out times excluded"
                                       if args.nll_scope == "observed" else "initial-time train cells only"),
            "density_validation_split": ("per recipe: reserved observed val rows or explicitly declared held-out-time test populations; no fallback"
                                         if args.nll_scope == "observed" else
                                         "reserved val cells only when enabled; never train/test fallback"),
            "density_validation_by_pair": {r.config["teacher"]["name"] + "/" + r.dataset:
                r.config["distillation"].get("observed_nll_validation_scope", "observed_rows")
                for r in runs if args.nll_scope == "observed"},
            "heldout_density_selection_note": "heldout_times means retrospective test-population reuse for selection, never density training",
            "lambda_selection": "manual validation velocity/density trade-off; no test-coverage selection",
        })
    except (ValueError, OSError, RuntimeError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
