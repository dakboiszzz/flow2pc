#!/usr/bin/env python3
"""Evaluate the nine retained combined-loss minima; never train or rewrite weights.

--dry-run reads and hashes saved files only: no Torch, GPU query or output writes.
The worker uses the existing population evaluator with the original ST settings.
"""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import run_otpfm_distill_parallel as batch
from flow2pc.utils.config import load_config
from flow2pc.utils.gpu_budget import worker_allocation_bytes

ROOT = Path(__file__).resolve().parents[1]
CODE_FILES = (
    "scripts/reevaluate_st_observed_nll.py", "src/flow2pc/evaluation/entrypoint.py",
    "src/flow2pc/evaluation/metric_flow.py", "src/flow2pc/evaluation/ode.py",
    "src/flow2pc/distill/student.py", "src/flow2pc/pc/hclt_pc.py",
    "src/flow2pc/pc/gaussian_pc.py",
)


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source-root", type=Path, default=Path("/data/lthung/flow2pc/distill/st-observed-nll-sweep-v1"))
    cli.add_argument("--output-root", type=Path, default=Path("/data/lthung/flow2pc/evaluation/st-observed-nll-recovered-v1"))
    cli.add_argument("--gpus", default="7")
    cli.add_argument("--gpu-memory-budget-gb", type=float, default=16.)
    cli.add_argument("--workers-per-gpu", type=int, default=4)
    cli.add_argument("--max-parallel", type=int, default=4)
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--min-free-gb", type=float, default=4.)
    cli.add_argument("--min-disk-free-gb", type=float, default=20.)
    cli.add_argument("--mode", choices=("online", "offline", "disabled"), default="online")
    cli.add_argument("--dry-run", action="store_true")
    cli.add_argument("--summarize-only", action="store_true")
    cli.add_argument("--worker-request", type=Path, help=argparse.SUPPRESS)
    return cli


def build_tasks(args):
    if args.output_root.is_relative_to(args.source_root):
        raise ValueError("Reevaluation output must be outside the original sweep root")
    code = {name: digest(ROOT / name) for name in CODE_FILES}
    tasks, missing = [], []
    for log in sorted(args.source_root.glob("*/*/*/metrics.jsonl")):
        source = log.parent
        status = batch.read_json(source / "status.json")
        manifest = batch.read_json(source / "manifest.json")
        if status.get("status") != "complete" or manifest.get("dataset", {}).get("name") != "st":
            raise ValueError(f"Expected a completed ST run: {source}")
        config_path = source / "resolved_config.yaml"
        config = load_config(config_path)
        weight = config["distillation"].get("observed_nll_weight")
        if weight is None or weight != manifest["settings"].get("observed_nll_weight"):
            raise ValueError(f"Observed-NLL weight is missing or mismatched: {source}")
        records = [json.loads(line) for line in log.read_text().splitlines()]
        validations = [r for r in records if "validation/selection_score" in r
                       and "validation/observed_nll_per_dimension" in r]

        def velocity(row):
            return row.get("validation/velocity_selection_score", row["validation/selection_score"])

        def objective(row):
            return velocity(row) + weight * row["validation/observed_nll_per_dimension"]

        if not validations or any(not math.isfinite(objective(r)) for r in validations):
            raise ValueError(f"Missing/nonfinite combined-validation history: {source}")
        selected = min(validations, key=objective)
        step = int(selected["train/step"])
        filename = ("best.pt" if step == status["best_step"] else
                    "last.pt" if step == status["steps"] else None)
        if filename is None:
            missing.append({"run": source.name, "combined_minimum_step": step,
                            "reason": "Intermediate weights were overwritten"})
            continue
        checkpoint = source / "checkpoints" / filename
        method, teacher_sha, _, _ = batch.teacher_identity(config)
        if manifest.get("teacher_sha256") != teacher_sha:
            raise ValueError(f"Teacher identity changed: {source}")
        # Preserve exactly the final population-evaluation settings used in v1.
        e = config["evaluation"]
        count = len(manifest["dataset"]["model_times"])
        settings = {
            "samples": e.get("metric_samples", 512), "batch_size": e.get("batch_size", 64),
            "metric_space": "dataset", "solver": e.get("solver", "dopri5"),
            "tolerance": e.get("tolerance", 1e-5), "max_nfe": e.get("max_nfe", 50000),
            "ode_substeps": max(1, math.ceil(e.get("ode_steps", 100) / (count - 1))),
            "source_split": {"val": "validation"}.get(e.get("source_split"), e.get("source_split", "all")),
            "reference_split": {"val": "validation"}.get(e.get("reference_split"), e.get("reference_split", "all")),
            "time_indices": e.get("time_indices", list(range(count))), "seed": e.get("seed", 2026),
        }
        request = {
            "method": method, "weight": weight, "source_run": str(source),
            "config_path": str(config_path), "config_sha256": digest(config_path), "config": config,
            "checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint),
            "teacher_sha256": teacher_sha, "expected_step": step,
            "source_log_sha256": digest(log), "source_manifest_sha256": digest(source / "manifest.json"),
            "combined_validation_loss": objective(selected), "validation_velocity_mse": velocity(selected),
            "validation_observed_nll": selected["validation/observed_nll_per_dimension"],
            "legacy_velocity_selected_step": status["best_step"],
            "selection": "minimum logged validation MSE + lambda * observed NLL within this run",
            "settings": settings, "implementation_sha256": code,
        }
        name = f"st-{method}-hclt-recovered-nll{weight:g}-step{step}-{signature(request)[:12]}"
        tasks.append(batch.Run("st", name, request, args.output_root / method / name, action="evaluate"))
    if len(tasks) != 9:
        raise ValueError(f"Expected nine retained combined-loss minima from the v1 sweep; found {len(tasks)}")
    return tasks, missing


def inspect(task, retry=False):
    task.state = batch.read_json(task.output / "status.json")
    result = batch.read_json(task.output / "results.json")
    if not task.output.exists():
        task.status, task.error = "pending", ""
        return
    if result.get("request") != task.config:
        task.status, task.error = "blocked", "Partial output or changed request; choose a fresh --output-root"
        return
    task.metrics = batch.read_json(task.output / "eval/evaluation.json")
    media = batch.read_json(task.output / "eval/media.json")
    complete = (result.get("status") == "complete" and task.state.get("status") == "complete"
                and task.metrics.get("checkpoint_step") == task.config["expected_step"]
                and task.metrics.get("direct_pc_emd_heldout") is not None
                and bool(media) and all(Path(p).is_file() for p in media.values()))
    task.status = "complete" if complete else "failed"
    task.error = "" if complete else str(result.get("errors") or task.state.get("error") or "Missing evaluation artifacts")


def report(args, tasks, active, state):
    rows = []
    for task in tasks:
        r, m = task.config, task.metrics
        teacher, direct = m.get("teacher_ode_emd_heldout"), m.get("direct_pc_emd_heldout")
        rows.append({
            "method": r["method"], "dataset": "st", "observed_nll_weight": r["weight"],
            "status": task.status, "checkpoint_step": r["expected_step"],
            "combined_validation_loss": r["combined_validation_loss"],
            "validation_velocity_mse": r["validation_velocity_mse"],
            "validation_observed_nll": r["validation_observed_nll"],
            "metric": "W1, raw coordinates, held-out U3; 512 samples, seed 2026",
            "teacher_w1": teacher, "student_ode_w1": m.get("student_ode_emd_heldout"),
            "direct_pc_w1": direct,
            "direct_pc_improvement_vs_teacher_pct": 100 * (teacher - direct) / teacher
                if teacher is not None and direct is not None and teacher > 0 else None,
            "checkpoint": r["checkpoint"], "comparison_image": str(task.output / "eval/comparison.png"),
            "output": str(task.output), "error": task.error,
        })
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    path = args.output_root / "summary.csv"
    temporary = path.with_suffix(".csv.tmp"); temporary.write_text(stream.getvalue()); temporary.replace(path)
    batch.atomic_json(args.output_root / "_launcher/status.json", {
        "status": state, "training": False, "total": len(tasks),
        "counts": {s: sum(t.status == s for t in tasks) for s in
                   ("pending", "running", "complete", "failed", "blocked", "interrupted")},
        "active": [{"run": w["task"].name, "gpu": w["device"], "pid": w["process"].pid} for w in active],
    })


class Queue(batch.DistillationQueue):
    """Reuse the GPU-7 budget guard, overriding dispatch with evaluation only."""

    def launch(self, task, device, inventory, lock):
        path = self.args.output_root / "_configs" / f"{task.name}.json"
        batch.atomic_json(path, {"request": task.config, "output": str(task.output), "name": task.name})
        log = self.args.output_root / "_launcher/logs" / f"{task.name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        stream = log.open("a")
        try:
            process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--worker-request", str(path), "--mode", self.args.mode],
                cwd=ROOT, env=self.environment(inventory[device]), stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True, pass_fds=(lock.fileno(), *getattr(self.args, "worker_lock_fds", ())))
        except BaseException:
            stream.close(); raise
        task.status, task.error = "running", ""
        self.active.append(dict(task=task, process=process, log=stream, device=device, started=time.monotonic()))
        print(f"Started evaluation: {task.name}, GPU {device}, pid {process.pid}", flush=True)


def worker(saved, mode):
    r, output = saved["request"], Path(saved["output"])
    for name, expected in r["implementation_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError("Evaluation implementation changed after planning")
    source = Path(r["source_run"])
    for path, expected in [(Path(r["checkpoint"]), r["checkpoint_sha256"]),
                           (Path(r["config_path"]), r["config_sha256"]),
                           (source / "metrics.jsonl", r["source_log_sha256"]),
                           (source / "manifest.json", r["source_manifest_sha256"])]:
        if digest(path) != expected:
            raise ValueError(f"Frozen evaluation input changed: {path}")
    from flow2pc.utils.gpu_budget import apply_worker_memory_limit
    memory = apply_worker_memory_limit("cuda:0")
    from flow2pc.pretrain.runner import load_teacher
    from flow2pc.data.restore import restore_dataset
    from flow2pc.evaluation.entrypoint import _load_student
    from flow2pc.evaluation.metric_flow import evaluate, from_ali_dataset
    from flow2pc.utils.tracking import LocalLogger, log_population_metrics

    config = r["config"]
    teacher = load_teacher(config["teacher"]["checkpoint"], "cuda:0")
    if teacher.manifest["checkpoint_sha256"] != r["teacher_sha256"]:
        raise ValueError("Teacher identity changed after planning")
    dataset = restore_dataset(teacher.manifest["dataset"], teacher.preprocessing,
                              data_root=config["teacher"].get("data_root"))
    student, step = _load_student(r["checkpoint"], teacher, dataset, "cuda:0", expected_step=r["expected_step"])
    output.mkdir(parents=True, exist_ok=True)
    batch.atomic_json(output / "status.json", {"status": "running", "training": False})
    batch.atomic_json(output / "worker_memory_budget.json", memory)
    tracking = {**config, "output": {"dir": str(output)}, "logging": {
        **config["logging"], "project": "flow2pc", "mode": mode, "name": saved["name"]}}
    logger = LocalLogger(output, tracking)
    try:
        metrics = evaluate(student, teacher, from_ali_dataset(dataset), r["settings"], "cuda:0", output / "eval")
        metrics.update(checkpoint_step=step, checkpoint=r["checkpoint"],
                       checkpoint_sha256=r["checkpoint_sha256"], recovered_selection=r["selection"])
        metrics["protocol"]["student_selection"] = "minimum_logged_combined_validation_loss_within_fixed_lambda"
        batch.atomic_json(output / "eval/evaluation.json", metrics)
        log_population_metrics(logger, metrics, output=output / "eval")
        errors = {k: v for k, v in metrics.items() if k.endswith("_error")}
        errors.update({f"time_{i}/{k}": v for i, row in metrics.get("by_time", {}).items()
                       for k, v in row.items() if k.endswith("_error")})
        complete = not errors and all(metrics.get(k) is not None and math.isfinite(metrics[k])
                                      for k in ("teacher_ode_emd_heldout", "student_ode_emd_heldout", "direct_pc_emd_heldout"))
        result = {"status": "complete" if complete else "failed", "request": r, "errors": errors}
        batch.atomic_json(output / "results.json", result)
        batch.atomic_json(output / "status.json", {"status": result["status"], "training": False, "checkpoint_step": step})
        logger.close(failed=not complete)
        return int(not complete)
    except BaseException as error:
        batch.atomic_json(output / "status.json", {"status": "failed", "error": str(error), "training": False})
        logger.close(failed=True); raise


def main(argv=None):
    cli = parser(); args = cli.parse_args(argv)
    try:
        if args.worker_request is not None:
            return worker(batch.read_json(args.worker_request), args.mode)
        args.source_root = args.source_root.expanduser().resolve()
        args.output_root = args.output_root.expanduser().resolve()
        args.worker_retries = 0
        if args.gpus != "7" or not 1 <= args.max_parallel <= args.workers_per_gpu or args.threads < 1:
            raise ValueError("Use GPU 7 only and positive concurrency/threads within the worker limit")
        limit = worker_allocation_bytes(args.gpu_memory_budget_gb, args.workers_per_gpu)
        if any(not math.isfinite(v) or v <= 0 for v in (args.min_free_gb, args.min_disk_free_gb)):
            raise ValueError("Free-memory and disk thresholds must be finite and positive")
        tasks, missing = build_tasks(args)
        for task in tasks: inspect(task)
        print(json.dumps({"dry_run": args.dry_run, "training": False, "total": len(tasks),
                          "missing_intermediate_weights_skipped": len(missing), "gpus": args.gpus,
                          "max_parallel": args.max_parallel, "gpu_memory_budget_gb": args.gpu_memory_budget_gb,
                          "worker_allocator_limit_bytes": limit, "controller_loaded_torch": "torch" in sys.modules,
                          "output_root": str(args.output_root), "wandb_project": "flow2pc",
                          "counts": {s: sum(t.status == s for t in tasks) for s in ("pending", "complete", "failed", "blocked")},
                          "checkpoints": [{"method": t.config["method"], "weight": t.config["weight"],
                                           "step": t.config["expected_step"], "file": Path(t.config["checkpoint"]).name} for t in tasks]}, indent=2), flush=True)
        if args.dry_run: return 0
        args.output_root.mkdir(parents=True, exist_ok=True)
        with (args.output_root / ".reevaluation.lock").open("a") as lock:
            try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error: raise ValueError("Another recovery evaluator owns this output root") from error
            for task in tasks: inspect(task)
            batch.atomic_json(args.output_root / "evaluation_plan.json", {
                "training": False, "requests": [t.config for t in tasks], "unavailable_checkpoints": missing})
            if args.summarize_only or not any(t.status == "pending" for t in tasks):
                report(args, tasks, [], "summary_only")
                return int(any(t.status in ("failed", "blocked") for t in tasks))
            devices = batch.selected_devices(args.gpus, batch.gpu_inventory(), minimum=1)
            return Queue(args, tasks, repo=ROOT, inventory=batch.gpu_inventory, inspect=inspect,
                         report=report, archive=lambda task: None).run(devices, lock)
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
