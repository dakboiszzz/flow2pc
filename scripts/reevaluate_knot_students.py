#!/usr/bin/env python3
"""Reevaluate completed knot students; metadata-only preview never imports Torch."""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import run_otpfm_distill_parallel as batch
from flow2pc.utils.config import load_config
from flow2pc.utils.parallel_sweep import ParallelSweep

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


@dataclass
class Task:
    name: str
    request: dict
    output: Path
    dataset: str = "knot"
    action: str = "evaluate"
    status: str = "pending"
    error: str = ""
    retries: int = 0
    not_before: float = 0.
    result: dict = field(default_factory=dict)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pilot-root", type=Path, default=Path("/data/lthung/flow2pc/distill/source-nll-multidata-v1"))
    cli.add_argument("--output-root", type=Path, default=Path("/data/lthung/flow2pc/evaluation/knot-resampled-v1"))
    cli.add_argument("--methods", nargs="+", choices=("alicfm", "otpfm"), default=["alicfm", "otpfm"])
    cli.add_argument("--weights", nargs="+", type=float, default=[0., .003, .01, .03, .1])
    cli.add_argument("--samples", type=int, default=1024)
    cli.add_argument("--seeds", nargs="+", type=int, default=[20261127, 20261128, 20261129])
    cli.add_argument("--batch-size", type=int, default=64)
    cli.add_argument("--gpus", default="0,1,2,4,5,6,7")
    cli.add_argument("--max-parallel", type=int, default=7)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--min-free-gb", type=float, default=4.)
    cli.add_argument("--min-disk-free-gb", type=float, default=20.)
    cli.add_argument("--mode", choices=("online", "offline", "disabled"), default="online")
    cli.add_argument("--dry-run", action="store_true")
    cli.add_argument("--summarize-only", action="store_true")
    cli.add_argument("--worker-request", type=Path, help=argparse.SUPPRESS)
    return cli


def build_tasks(args):
    plan = batch.read_json(args.pilot_root / "distillation_plan.json")
    code = {name: digest(ROOT / name) for name in (
        "scripts/reevaluate_knot_students.py", "src/flow2pc/evaluation/knot_resample.py",
        "src/flow2pc/evaluation/metric_flow.py", "src/flow2pc/evaluation/entrypoint.py",
        "src/flow2pc/evaluation/ode.py", "src/flow2pc/data/synthetic/knot.py",
        "src/flow2pc/data/preprocessing.py", "src/flow2pc/experiments/analytic_knot.py",
        "src/flow2pc/pc/hclt_pc.py", "src/flow2pc/pc/gaussian_pc.py",
        "src/flow2pc/distill/student.py",
    )}
    tasks = []
    for method in args.methods:
        for weight in args.weights:
            matches = [r for r in plan.get("runs", []) if r.get("dataset") == "knot"
                       and r["config"]["teacher"]["name"] == method
                       and r["config"]["distillation"].get("source_nll_weight") == weight]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one declared {method}/knot lambda={weight:g} student")
            entry = matches[0]
            run = Path(entry["config"]["output"]["dir"])
            status = batch.read_json(run / "status.json")
            if status.get("status") != "complete":
                raise ValueError(f"Knot student is not complete: {run}")
            config_path = run / "resolved_config.yaml"
            config = load_config(config_path)
            if batch.scientific_config(config) != batch.scientific_config(entry["config"]):
                raise ValueError(f"Saved student recipe differs from its plan: {run}")
            checkpoint = run / "checkpoints/best.pt"
            _, teacher_sha, _, _ = batch.teacher_identity(config)
            manifest = batch.read_json(run / "manifest.json")
            if (manifest.get("teacher_sha256") != teacher_sha or manifest["dataset"]["name"] != "knot"):
                raise ValueError(f"Student/teacher knot binding differs: {run}")
            teacher_seed = manifest["dataset"].get("split_seed")
            student_seed = config["distillation"].get("student_data", {}).get("seed")
            evaluation = config["evaluation"]
            count = len(manifest["dataset"]["model_times"])
            for seed in args.seeds:
                if seed in (teacher_seed, student_seed):
                    raise ValueError("Evaluation seeds must differ from teacher and student data seeds")
                settings = {
                    "samples": args.samples, "batch_size": args.batch_size, "seed": seed,
                    "metric_space": "dataset", "source_split": "all", "reference_split": "all",
                    "solver": evaluation.get("solver", "dopri5"),
                    "tolerance": evaluation.get("tolerance", 1e-5),
                    "max_nfe": evaluation.get("max_nfe", 50000),
                    "ode_substeps": max(1, math.ceil(evaluation.get("ode_steps", 100) / (count - 1))),
                    "time_indices": list(range(count)),
                }
                request = {
                    "protocol": "independent_analytic_knot_benchmark_v1", "method": method,
                    "source_nll_weight": weight, "seed": seed, "samples": args.samples,
                    "checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint),
                    "teacher_sha256": teacher_sha, "config_path": str(config_path), "config": config,
                    "validation_velocity_mse": status["best_selection_score"],
                    "settings": settings, "implementation_sha256": code,
                }
                signature = hashlib.sha256(json.dumps(request, sort_keys=True, allow_nan=False).encode()).hexdigest()[:12]
                name = f"knot-{method}-hclt-reeval-nll{weight:g}-n{args.samples}-mc{seed}-{signature}"
                request["name"] = name
                tasks.append(Task(name, request, args.output_root / method / name))
    return tasks


def inspect(task, retry=False):
    task.result = batch.read_json(task.output / "results.json")
    state = batch.read_json(task.output / "status.json")
    if task.result:
        if task.result.get("request") != task.request:
            task.status, task.error = "blocked", "Saved evaluation protocol differs"
            return
        required = ("evaluation_report", "media_manifest", "sample_bank")
        valid = all(task.result.get(key) and Path(task.result[key]).is_file() for key in required)
        if valid:
            report = batch.read_json(Path(task.result["evaluation_report"]))
            media = batch.read_json(Path(task.result["media_manifest"]))
            valid = (bool(media) and all(Path(p).is_file() for p in media.values())
                     and len(report.get("by_time", {})) == len(task.request["settings"]["time_indices"])
                     and all(v.get("reference_count") == task.request["samples"] for v in report["by_time"].values())
                     and report["protocol"].get("initial_population_override", {}).get("available_count") == task.request["samples"])
        task.status = "complete" if valid and task.result.get("status") == "complete" else "failed"
        task.error = "" if task.status == "complete" else str(task.result.get("errors") or "Missing/incomplete evaluation artifacts")
    elif task.output.exists():
        task.status, task.error = "blocked", state.get("error", "Partial reevaluation output; choose a new --output-root")
    else:
        task.status, task.error = "pending", ""


def write_csv(path, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    temporary = path.with_suffix(".csv.tmp")
    try:
        temporary.write_text(stream.getvalue())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def report(args, tasks, active, state):
    rows = []
    keys = ("teacher_ode_emd_mean", "student_ode_emd_mean", "direct_pc_emd_mean", "direct_pc_teacher_emd_mean")
    for task in tasks:
        request = task.request
        rows.append({"method": request["method"], "dataset": "knot", "source_nll_weight": request["source_nll_weight"],
                     "mc_seed": request["seed"], "samples_per_population": request["samples"],
                     "status": task.status, "metric": "W1, raw xy, noninitial-time mean",
                     **{key: task.result.get("metrics", {}).get(key) for key in keys},
                     "validation_velocity_mse": request["validation_velocity_mse"],
                     "checkpoint": request["checkpoint"], "output": str(task.output), "error": task.error})
    write_csv(args.output_root / "summary.csv", rows)
    aggregates = []
    for method in args.methods:
        for weight in args.weights:
            group = [r for r in rows if r["method"] == method and r["source_nll_weight"] == weight]
            complete = [r for r in group if r["status"] == "complete"]
            record = {"method": method, "dataset": "knot", "source_nll_weight": weight,
                      "complete_mc_seeds": len(complete), "requested_mc_seeds": len(group),
                      "metric": "W1, raw xy, noninitial-time mean; MC variation for one frozen student"}
            for key in keys:
                values = [r[key] for r in complete if r[key] is not None and math.isfinite(r[key])]
                valid = len(values) == len(group)
                record[key] = statistics.mean(values) if valid else None
                record[key + "_mc_std"] = statistics.stdev(values) if valid and len(values) > 1 else None
            aggregates.append(record)
    write_csv(args.output_root / "aggregate.csv", aggregates)
    batch.atomic_json(args.output_root / "_launcher/status.json", {
        "status": state, "training": False, "total": len(tasks),
        "counts": {name: sum(t.status == name for t in tasks) for name in
                   ("pending", "running", "complete", "failed", "blocked", "interrupted")},
        "active": [{"run": w["task"].name, "gpu": w["device"], "pid": w["process"].pid} for w in active],
    })


class Queue(ParallelSweep):
    def launch(self, task, device, inventory, lock):
        request_path = self.args.output_root / "_configs" / f"{task.name}.json"
        batch.atomic_json(request_path, {"request": task.request, "output": str(task.output)})
        command = [sys.executable, str(Path(__file__).resolve()), "--worker-request", str(request_path), "--mode", self.args.mode]
        path = self.args.output_root / "_launcher/logs" / f"{task.name}.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = path.open("a")
        try:
            process = subprocess.Popen(command, cwd=ROOT, env=self.environment(inventory[device]),
                                       stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                                       pass_fds=(lock.fileno(),))
        except BaseException:
            stream.close()
            raise
        task.status, task.error = "running", ""
        self.active.append(dict(task=task, process=process, log=stream, device=device, started=time.monotonic()))
        print(f"Started knot reevaluation: {task.name}, GPU {device}, pid {process.pid}", flush=True)


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if args.worker_request is not None:
        saved = batch.read_json(args.worker_request)
        for name, expected in saved["request"]["implementation_sha256"].items():
            if digest(ROOT / name) != expected:
                cli.error("Evaluation code changed after planning; use a new --output-root")
        from flow2pc.evaluation.knot_resample import run
        return run(saved["request"], saved["output"], mode=args.mode)
    args.output_root = args.output_root.expanduser().resolve()
    args.pilot_root = args.pilot_root.expanduser().resolve()
    args.workers_per_gpu, args.worker_retries = 1, 0
    try:
        devices = args.gpus.split(",")
        if (any(not d.isdecimal() or int(d) == 3 for d in devices) or len(set(devices)) != len(devices)
                or not args.seeds or len(set(args.seeds)) != len(args.seeds)
                or any(not 0 <= s < 2**31 for s in args.seeds)
                or len(set(args.methods)) != len(args.methods)
                or not args.weights or len(set(args.weights)) != len(args.weights)
                or any(not math.isfinite(w) or w < 0 for w in args.weights)
                or args.samples < 2 or min(args.batch_size, args.max_parallel, args.threads) < 1
                or any(not math.isfinite(v) or v <= 0 for v in (args.min_free_gb, args.min_disk_free_gb))):
            raise ValueError("Use valid distinct seeds/weights/devices, positive budgets, and exclude GPU 3")
        tasks = build_tasks(args)
        for task in tasks:
            inspect(task)
        print(json.dumps({"dry_run": args.dry_run, "training": False, "total": len(tasks),
                          "gpus": args.gpus, "max_parallel": args.max_parallel, "samples": args.samples,
                          "seeds": args.seeds, "wandb_project": "flow2pc", "controller_loaded_torch": "torch" in sys.modules,
                          "output_root": str(args.output_root),
                          "counts": {s: sum(t.status == s for t in tasks) for s in ("pending", "complete", "failed", "blocked")}}, indent=2), flush=True)
        if args.dry_run:
            return 0
        args.output_root.mkdir(parents=True, exist_ok=True)
        with (args.output_root / ".reevaluation.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError("Another knot reevaluation controller or worker owns this output root") from error
            for task in tasks:
                inspect(task)
            if args.summarize_only or not any(t.status == "pending" for t in tasks):
                report(args, tasks, [], "summary_only")
                return int(any(t.status in ("failed", "blocked") for t in tasks))
            devices = batch.selected_devices(args.gpus, batch.gpu_inventory())
            return Queue(args, tasks, repo=ROOT, inventory=batch.gpu_inventory, inspect=inspect,
                         report=report, archive=lambda t: None).run(devices, lock)
    except (ValueError, OSError, RuntimeError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
