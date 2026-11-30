"""Frozen-teacher distillation runners for ALI-CFM and MFM."""

import csv
import json
import math
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

from flow2pc.data.metric_registry import load_dataset
from flow2pc.data.restore import restore_dataset
from flow2pc.pretrain.models.alicfm.query_policy import resolve_sampler
from flow2pc.distill.sampling import sample_ali_batch, sample_mfm_batch, sample_mmfm_batch, velocity_mse
from flow2pc.distill.student import (
    build_optimizer,
    build_student,
    build_student_from_config,
    initialize_source,
    learn_topology,
    student_config,
)
from flow2pc.distill.validation import (
    prepare_validation,
    temporal_validation_contract,
    validate,
    validate_metric,
)
from flow2pc.utils.tracking import LocalLogger, log_population_metrics, metric_logger_config
from flow2pc.pretrain.models.mfm.checkpoint_adapter import load_teacher as load_mfm_teacher
from flow2pc.pretrain.runner import load_teacher
from flow2pc.utils.checkpoint import atomic_json, atomic_path, identity, restore_best_checkpoint, sha256
from flow2pc.utils.experiment import ExperimentConfig
from flow2pc.utils.experiment_protocols import dataset_tag, validation_scope
from flow2pc.utils.seed import seed_everything
from flow2pc.utils.mfm_config import validate_config, validate_resume_training


def prepare(config):
    source = config["teacher"]
    settings = config["distillation"]
    if config["student"]["name"] != "hclt":
        raise ValueError("This runner retains the real-data HCLT student")
    teacher = load_teacher(
        source["checkpoint"],
        settings.get("device", "cpu"),
        legacy_metadata=source.get("legacy_metadata"),
        generator_checkpoint=source.get("generator_checkpoint"),
    )
    dataset = restore_dataset(teacher.manifest["dataset"], teacher.preprocessing)
    saved_sampler = resolve_sampler(teacher.manifest, settings["sampler"])
    return teacher, dataset, saved_sampler


def save(path, payload):
    with atomic_path(path) as temporary:
        torch.save(payload, temporary)


def _run_ali(config):
    teacher, dataset, sampler = prepare(config)
    from flow2pc.evaluation.figures import validate_resources

    validate_resources(dataset, config.get("evaluation", {"enabled": False}))
    cfg = config["distillation"]
    device = next(teacher.parameters()).device
    output = Path(config["output"]["dir"])
    if output.exists() and not cfg.get("resume", False):
        raise FileExistsError(
            "Output directory exists; use a fresh output.dir or distillation.resume: true"
        )
    if output.exists() and not (output / "checkpoints/last.pt").is_file():
        raise ValueError(
            "Partial output has no resume checkpoint; choose a fresh output directory"
        )
    seed_everything(config["seed"])
    pools = [
        dataset.get_marginal(i, "train").materialize()
        for i in range(len(dataset.metadata.model_times))
    ]
    validation_pools = [
        dataset.get_marginal(i, "val").materialize() for i in range(len(pools))
    ]
    clamp_derivative = dataset.metadata.name == "cell_tracking"
    binding = {
        "teacher_checkpoint": str(Path(config["teacher"]["checkpoint"]).resolve()),
        "teacher_sha256": sha256(config["teacher"]["checkpoint"]),
        "legacy_metadata_sha256": sha256(config["teacher"]["legacy_metadata"])
        if config["teacher"].get("legacy_metadata")
        else None,
        "generator_sha256": sha256(config["teacher"]["generator_checkpoint"])
        if config["teacher"].get("generator_checkpoint")
        else None,
        "legacy_provenance": teacher.manifest.get("legacy_provenance"),
        "dataset": dataset.contract(),
        "student": config["student"],
        "seed": config["seed"],
        "settings": {k: v for k, v in cfg.items() if k not in ("resume", "device")},
        "sampler": sampler,
        "objective": "teacher_velocity_MSE_only",
        "clamp_scale_derivative": clamp_derivative,
    }
    temporal_validation = temporal_validation_contract(dataset, cfg)
    if temporal_validation is not None:
        # Do not compare a resumed row-validation best score with the new
        # temporal criterion. Runs without holdouts retain their old binding.
        binding["validation_protocol"] = temporal_validation
    last_path = output / "checkpoints/last.pt"
    previous = (
        torch.load(last_path, map_location="cpu", weights_only=True)
        if last_path.exists()
        else None
    )
    if previous is not None:
        if previous["binding"].get("validation_protocol") != temporal_validation:
            raise ValueError(
                "Resume validation protocol changed; use a fresh output.dir "
                "rather than comparing scores from different validation protocols"
            )
        if previous["binding"] != binding:
            raise ValueError("Resume teacher/data/model/training binding changed")
        if previous.get("best_step") is not None:
            selected_path = output / "checkpoints/best.pt"
            if not selected_path.is_file():
                raise ValueError("Resume selected weights are missing: restore checkpoints/best.pt")
            selected = torch.load(selected_path, map_location="cpu", weights_only=True)
            if (selected.get("binding") != binding
                    or selected.get("step") != previous["best_step"]
                    or selected.get("best_selection_score") != previous["best_selection_score"]):
                raise ValueError("Resume best.pt does not match the saved selection history")
    parents = (
        previous["model_config"]["parents"]
        if previous
        else (
            [-1]
            if dataset.dim == 1
            else [-1, 0]
            if dataset.dim == 2
            else learn_topology([pools[i] for i in dataset.observed])
        )
    )
    student = build_student(
        parents, config["student"]["params"], clamp_derivative=clamp_derivative
    ).to(device)
    optimizer, scheduler = build_optimizer(student, cfg["lr"], cfg["steps"])
    rng = torch.Generator().manual_seed(config["seed"] + 1000)
    best, best_step, start = float("inf"), None, 1
    if previous:
        student.load_state_dict(previous["state_dict"], strict=True)
        optimizer.load_state_dict(previous["optimizer"])
        scheduler.load_state_dict(previous["scheduler"])
        rng.set_state(previous["rng"])
        torch.set_rng_state(previous["torch_rng"])
        if device.type == "cuda" and previous.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(previous["cuda_rng"], device)
        best, best_step, start = (
            previous["best_selection_score"],
            previous["best_step"],
            previous["step"] + 1,
        )
    else:
        initialize_source(
            student, pools[0], torch.Generator().manual_seed(config["seed"] + 20000)
        )
    groups, energy = prepare_validation(
        teacher, dataset, validation_pools, cfg, config["seed"] + 100000, sampler
    )
    output.mkdir(parents=True, exist_ok=True)
    with atomic_path(output / "resolved_config.yaml") as temporary:
        temporary.write_text(yaml.safe_dump(config, sort_keys=False))
    model_config = {
        "name": "hclt",
        "parents": parents,
        **config["student"]["params"],
        "fourier_zero_center": False,
        "time_conditioning": "fourier",
        "clamp_scale_derivative": clamp_derivative,
    }
    atomic_json(
        output / "manifest.json",
        {
            "schema_version": 1,
            "artifact_type": "student",
            **binding,
            "model_config": model_config,
            "binding_sha256": identity(binding),
        },
    )
    atomic_json(output / "status.json", {"status": "running"})
    logger = None
    try:
        logger = LocalLogger(output, config, append=previous is not None)

        def checkpoint(step):
            return {
                "state_dict": {
                    k: v.detach().cpu() for k, v in student.state_dict().items()
                },
                "binding": binding,
                "model_config": model_config,
                "step": step,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng": rng.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device)
                if device.type == "cuda"
                else None,
                "best_selection_score": best,
                "best_step": best_step,
            }

        # Allow an OOM on the first update to resume without abandoning this run.
        if previous is None:
            save(last_path, checkpoint(0))
        for step in range(start, cfg["steps"] + 1):
            student.train()
            batch = sample_ali_batch(
                teacher, dataset, pools, cfg["batch_size"], rng, sampler
            )
            optimizer.zero_grad(set_to_none=True)
            loss = velocity_mse(student, teacher, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite distillation velocity MSE")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                student.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            scheduler.step()
            row = {
                "train/step": step,
                "train/velocity_mse": float(loss.detach()),
                "train/gradient_norm_before_clip": float(grad),
                "train/learning_rate": optimizer.param_groups[0]["lr"],
            }
            if (
                step == 1
                or step % cfg.get("validate_every", 1000) == 0
                or step == cfg["steps"]
            ):
                scores = validate(
                    student, groups, energy, cfg.get("validation_batch_size", 128)
                )
                if not all(torch.isfinite(torch.tensor(v)) for v in scores.values()):
                    raise FloatingPointError("Non-finite validation velocity error")
                row.update({"validation/" + k: v for k, v in scores.items()})
                if scores["selection_score"] < best:
                    best, best_step = scores["selection_score"], step
                    save(output / "checkpoints/best.pt", checkpoint(step))
                if cfg.get("validation_population_metrics", True):
                    from flow2pc.evaluation.metric_flow import evaluate as population_evaluate, from_ali_dataset
                    view = from_ali_dataset(dataset)
                    scope = validation_scope(dataset, cfg)
                    diagnostics = population_evaluate(student, teacher, view, {
                        "samples": cfg.get("validation_batch_size", 128),
                        "source_split": "all" if scope == "heldout_times" else "validation",
                        "reference_split": "validation",
                        "time_indices": view.heldout_indices if scope == "heldout_times" else view.observed_indices,
                        "metric_space": "dataset", "solver": "dopri5", "seed": 2026,
                    }, device)
                    diagnostics["checkpoint_step"] = step
                    log_population_metrics(logger, diagnostics, namespace="validation")
                print(
                    f"step={step} velocity_mse={float(loss.detach()):.6g} validation_score={scores['selection_score']:.6g}",
                    flush=True,
                )
            if (
                step == 1
                or step % cfg.get("checkpoint_every", 1000) == 0
                or step == cfg["steps"]
                or "validation/selection_score" in row
            ):
                save(last_path, checkpoint(step))
            if (
                step == 1
                or step % cfg.get("log_every", 100) == 0
                or "validation/selection_score" in row
            ):
                logger.log(row)
        if config.get("evaluation", {}).get("enabled", False):
            from flow2pc.evaluation.runner import evaluate
            from flow2pc.evaluation.metric_flow import _numerical_failure

            selected = torch.load(
                output / "checkpoints/best.pt", map_location="cpu", weights_only=True
            )
            student.load_state_dict(selected["state_dict"], strict=True)
            reference = (
                Path(config["teacher"]["checkpoint"]).resolve().parent.parent / "eval"
            )
            try:
                evaluate(
                    teacher,
                    dataset,
                    config["evaluation"],
                    output / "eval",
                    student=student,
                    logger=logger,
                    checkpoint_step=selected["step"],
                    reference_dir=reference,
                )
            except (FloatingPointError, RuntimeError, AssertionError) as error:
                if not _numerical_failure(error):
                    raise
                atomic_json(output / "eval/ode_error.json", {"error": str(error)})
                logger.log({"eval/historical_ode_error": str(error)})
        if config.get("evaluation", {}).get("enabled", False):
            from flow2pc.evaluation.metric_flow import evaluate as population_evaluate, from_ali_dataset
            population_report = population_evaluate(student, teacher, from_ali_dataset(dataset), {
                "samples": config["evaluation"].get("metric_samples", 512) or max(len(pool) for pool in pools),
                "batch_size": config["evaluation"].get("batch_size", 64),
                "metric_space": "dataset", "solver": config["evaluation"].get("solver", "dopri5"),
                "tolerance": config["evaluation"].get("tolerance", 1e-5),
                "max_nfe": config["evaluation"].get("max_nfe", 50000),
                "ode_substeps": max(1, math.ceil(config["evaluation"].get("ode_steps", 100) / (len(dataset.metadata.model_times) - 1))),
                "source_split": {"val": "validation"}.get(config["evaluation"].get("source_split"), config["evaluation"].get("source_split", "all")),
                "reference_split": {"val": "validation"}.get(config["evaluation"].get("reference_split"), config["evaluation"].get("reference_split", "all")),
                "time_indices": config["evaluation"].get("time_indices", list(range(len(dataset.metadata.model_times)))),
                "seed": config["evaluation"].get("seed", 2026),
            }, device, output / "eval/population")
            population_report["checkpoint_step"] = selected["step"]
            atomic_json(output / "eval/population/evaluation.json", population_report)
            # Historical rollout scores/overlays remain available; name the
            # shared benchmark explicitly instead of silently replacing them.
            metrics_path = output / "eval/metrics.json"
            if metrics_path.is_file():
                metrics = json.loads(metrics_path.read_text())
                metrics["population_diagnostics"] = "population/evaluation.json"
                atomic_json(metrics_path, metrics)
            log_population_metrics(logger, population_report, output=output / "eval/population")
            existing_media = output / "eval/media.json"
            media = json.loads(existing_media.read_text()) if existing_media.is_file() else {}
            media.update({"pc_ode_" + key: value for key, value in
                          json.loads((output / "eval/population/media.json").read_text()).items()})
            atomic_json(existing_media, media)
        if teacher.training or any(p.requires_grad for p in teacher.parameters()):
            raise RuntimeError("Frozen teacher contract was changed")
        if logger.run is not None:
            import wandb

            artifact = wandb.Artifact(
                f"{dataset.metadata.name}-hclt-student", type="model"
            )
            for name in (
                "checkpoints/best.pt",
                "checkpoints/last.pt",
                "manifest.json",
                "resolved_config.yaml",
            ):
                artifact.add_file(str(output / name))
            logger.run.log_artifact(artifact)
        logger.close()
        logger = None
        atomic_json(
            output / "status.json",
            {
                "status": "complete",
                "steps": cfg["steps"],
                "best_selection_score": best,
                "best_step": best_step,
            },
        )
    except BaseException as error:
        atomic_json(output / "status.json", {"status": "failed", "error": str(error)})
        if logger is not None:
            logger.close(failed=True)
        raise
    return output / "checkpoints/best.pt"


METRIC_FIELDS = ["step", "loss", "velocity_mse", "gradient_norm", "validation_loss"]
SOURCE_NLL_FIELDS = [
    "step", "loss", "velocity_mse", "source_nll_per_dimension", "gradient_norm",
    "validation_loss", "validation_training_objective", "validation_velocity_mse",
    "validation_source_nll_per_dimension",
]
DIRECT_FIELDS = [
    "step", "loss", "velocity_mse", "observed_nll_per_dimension", "observed_nll_time_index",
    "gradient_norm", "validation_loss", "validation_velocity_mse", "selection_score",
]


def metrics_path(output, fields=None):
    """Preserve legacy CSVs and append only to the requested matching schema."""
    fields = METRIC_FIELDS if fields is None else fields
    path = output / "metrics.csv"
    if path.exists() and path.stat().st_size:
        with path.open(newline="") as stream:
            header = next(csv.reader(stream))
        if "source_nll_per_dimension" in header and header != fields:
            path = output / "metrics_velocity.csv"
    if path.exists() and path.stat().st_size:
        with path.open(newline="") as stream:
            if next(csv.reader(stream)) != fields:
                raise ValueError(f"Incompatible metrics header: {path}")
    return path


def _json(value):
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    if isinstance(value, (Path, torch.device)):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "__dict__"):
        return _json(vars(value))
    return value


def _checkout_runtime_identity():
    """Bind new jobs to shared execution code; never rewrite old identities."""
    from flow2pc.utils.paths import REPO_ROOT

    names = (
        "main.py", "src/flow2pc/distill/runner.py",
        "src/flow2pc/distill/sampling.py", "src/flow2pc/distill/student.py",
        "src/flow2pc/distill/mfm_rollout_validation.py",
        "src/flow2pc/distill/mmfm_rollout_validation.py",
        "src/flow2pc/distill/observed_nll.py", "src/flow2pc/distill/direct_sampling.py",
        "src/flow2pc/evaluation/metric_flow.py", "src/flow2pc/evaluation/mfm_cell_tracking.py",
        "src/flow2pc/utils/mfm_config.py", "src/flow2pc/pc/hclt_pc.py",
        "src/flow2pc/pc/gaussian_pc.py", "scripts/mmfm/distill_main_results.py",
        "scripts/mfm/distill_main_results.py",
    )
    return {name: sha256(REPO_ROOT / name) for name in names}


def _identity(teacher, data):
    if teacher.metadata.get("method") == "mmfm":
        return {
            "method": "mmfm", "flow": teacher.metadata["flow_sha256"],
            "data": data.source_info["snapshots_sha256"], "split": data.split_indices,
            "normalization": data.normalization, "heldout": data.heldout_indices,
            "times": data.times.tolist(), "matcher": teacher.metadata["matcher"],
            "query_protocol": teacher.metadata["query_protocol"],
            "checkout_runtime_sha256": _checkout_runtime_identity(),
        }
    result = {
        "flow": teacher.metadata["flow_sha256"],
        "geopath": teacher.metadata["geopath_sha256"],
        "data": data.source_info["snapshots_sha256"],
        "split": data.split_indices,
        "normalization": data.normalization,
        "heldout": data.heldout_indices,
    }
    if "source_compatibility" in teacher.metadata:
        result["source_compatibility"] = teacher.metadata["source_compatibility"]
    if (data.source_info.get("profile") == "cell_tracking"
            or teacher.metadata.get("source_compatibility", {}).get("mode") in (
                "st_fold1_seed42_reviewed_v1", "st_fold2_reviewed_v1", "arch_seed42_legacy_v1",
                "sphere_seed42_legacy_v1", "lidar_seed42_legacy_v1")):
        result["checkout_runtime_sha256"] = _checkout_runtime_identity()
    if "native_single_cell_provenance" in teacher.metadata:
        result["native_single_cell_provenance"] = teacher.metadata["native_single_cell_provenance"]
        result["model_times"] = data.times.tolist()
    return result


def _rng():
    return {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng(state):
    torch.set_rng_state(state["torch"].cpu())
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])


def load_resources(config, device):
    """Load explicitly supplied teacher files, then its matching data coordinates."""
    if config.teacher["name"] == "mmfm":
        from flow2pc.pretrain.models.mmfm.adapter import load_teacher, load_teacher_data

        expected = config.teacher.get("options", {}).get("checkpoint_sha256")
        if expected and sha256(config.teacher["checkpoint_path"]) != expected:
            raise ValueError("MMFM teacher checkpoint changed since configuration preparation")
        teacher = load_teacher({**config.teacher.get("options", {}),
                                "checkpoint_path": config.teacher["checkpoint_path"],
                                "dataset": config.dataset["name"]}, device)
        return teacher, load_teacher_data(teacher, config.dataset)
    training = config.training
    seed = int(training.get("seed", 42))
    teacher_options = {
        **config.teacher.get("options", {}),
        "name": config.teacher["name"],
        "checkpoint_path": config.teacher["checkpoint_path"],
        "dataset": config.dataset["name"],
    }
    compatibility = teacher_options.pop("source_compatibility", None)
    legacy_arch_compatibility = teacher_options.pop("legacy_arch_compatibility", None)
    legacy_sphere_compatibility = teacher_options.pop("legacy_sphere_compatibility", None)
    legacy_lidar_compatibility = teacher_options.pop("legacy_lidar_compatibility", None)
    native_provenance = teacher_options.pop("native_single_cell_provenance", None)
    if compatibility and native_provenance:
        raise ValueError("Cannot combine snapshot and native teacher provenance modes")
    if legacy_arch_compatibility is not None and compatibility != "arch_seed42_legacy_v1":
        raise ValueError("Legacy Arch checkpoint metadata requires arch_seed42_legacy_v1 compatibility")
    if legacy_sphere_compatibility is not None and compatibility != "sphere_seed42_legacy_v1":
        raise ValueError("Legacy Sphere checkpoint metadata requires sphere_seed42_legacy_v1 compatibility")
    if legacy_lidar_compatibility is not None and compatibility != "lidar_seed42_legacy_v1":
        raise ValueError("Legacy LiDAR checkpoint metadata requires lidar_seed42_legacy_v1 compatibility")
    if native_provenance is not None:
        from flow2pc.distill.native_single_cell import verify_inputs

        if config.dataset["name"] != native_provenance.get("family"):
            raise ValueError("Native single-cell data family differs from teacher provenance")
        verify_inputs(teacher_options, config.dataset.get("data_dir"), seed, native_provenance)
    if compatibility:
        if config.dataset["name"] != "mfm_snapshots":
            raise ValueError("Unsupported MFM source compatibility mode or dataset")
        if compatibility == "arch_seed42_legacy_v1":
            if legacy_arch_compatibility is None:
                raise ValueError("Legacy Arch compatibility record is missing")
            from flow2pc.pretrain.models.mfm.arch_legacy_compat import load_teacher as load_compatible

            teacher = load_compatible(teacher_options, config.dataset.get("data_dir"),
                                      legacy_arch_compatibility, device)
        elif compatibility == "sphere_seed42_legacy_v1":
            if legacy_sphere_compatibility is None:
                raise ValueError("Legacy Sphere compatibility record is missing")
            from flow2pc.pretrain.models.mfm.sphere_legacy_compat import load_teacher as load_compatible

            teacher = load_compatible(teacher_options, config.dataset.get("data_dir"),
                                      legacy_sphere_compatibility, device)
        elif compatibility == "lidar_seed42_legacy_v1":
            if legacy_lidar_compatibility is None:
                raise ValueError("Legacy LiDAR compatibility record is missing")
            from flow2pc.pretrain.models.mfm.lidar_legacy_compat import load_teacher as load_compatible

            teacher = load_compatible(teacher_options, config.dataset.get("data_dir"),
                                      legacy_lidar_compatibility, device)
        elif compatibility == "gom_seed42_reviewed_v1":
            from flow2pc.pretrain.models.mfm.gom_seed42_compat import load_teacher as load_compatible
        elif compatibility == "st_fold2_reviewed_v1":
            from flow2pc.pretrain.models.mfm.st_fold2_compat import load_teacher as load_compatible
        elif compatibility == "st_fold1_seed42_reviewed_v1":
            from flow2pc.pretrain.models.mfm.st_fold1_compat import load_teacher as load_compatible
        else:
            raise ValueError("Unsupported MFM source compatibility mode")
        if compatibility not in ("arch_seed42_legacy_v1", "sphere_seed42_legacy_v1", "lidar_seed42_legacy_v1"):
            teacher = load_compatible(teacher_options, config.dataset.get("data_dir"), device)
    else:
        teacher = load_mfm_teacher(teacher_options, device)
    data_options = {
        **config.dataset.get("options", {}),
        "name": config.dataset["name"],
        "batch_size": int(training.get("batch_size", 128)),
        "seed": seed,
    }
    if config.dataset.get("data_dir") is not None:
        data_options["data_dir"] = config.dataset["data_dir"]
    data = load_dataset(data_options, {"teacher_metadata": teacher.metadata})
    if native_provenance is not None:
        from flow2pc.distill.native_single_cell import verify_loaded

        verify_loaded(teacher, data, native_provenance)
    return teacher, data


def _run_metric(config):
    from flow2pc.evaluation.metric_flow import evaluate

    validate_config(config)
    is_mmfm = config.teacher["name"] == "mmfm"
    sample_batch = sample_mmfm_batch if is_mmfm else sample_mfm_batch
    training = config.training
    observed_objective = training.get("objective") == "velocity_observed_nll"
    if training.get("query_sampler", "method_path") == "teacher_ode":
        from functools import partial
        from flow2pc.distill.sampling import sample_teacher_ode_batch

        sample_batch = partial(sample_teacher_ode_batch,
                               ode_substeps=training.get("query_ode_substeps", 16))
    seed = int(training.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    name = training.get("device", "auto")
    device = torch.device(
        "cuda"
        if name == "auto" and torch.cuda.is_available()
        else "cpu"
        if name == "auto"
        else name
    )
    output = Path(
        training.get(
            "output_dir",
            f"outputs/runs/metric/{config.dataset['name']}_{config.student.get('pc_structure', 'hclt')}",
        )
    )
    resume_path = training.get("resume_checkpoint")
    if output.exists() and any(output.iterdir()) and not resume_path:
        raise FileExistsError(f"Refusing to overwrite nonempty run: {output}")
    teacher, data = load_resources(config, device)
    if not is_mmfm and (observed_objective or training.get("selection_metric", "velocity_mse") in ("teacher_rollout", "velocity_source_nll")):
        # The geopath is part of the frozen teacher used to draw query points.
        teacher.path_sampler.network.eval().requires_grad_(False)
    identity = _identity(teacher, data)
    validation_protocol = {"version": 2, "scope": validation_scope(data, training),
                           "heldout_indices": list(data.heldout_indices),
                           "selection": "velocity_MSE_only"}
    if training.get("query_sampler") == "teacher_ode":
        validation_protocol.update(query_sampler="teacher_ode", query_solver="rk4",
                                   query_ode_substeps=training.get("query_ode_substeps", 16),
                                   query_origin="earliest_observed_empirical_rows",
                                   query_time="uniform_model_time_shared_per_batch_clipped_1e-5")
    if training.get("selection_metric") == "velocity_source_nll":
        validation_protocol = {"version": 1, "selection": "velocity_source_nll",
            "velocity": "observed-row teacher-query validation MSE",
            "source_nll": "full observed initial validation marginal, mean per dimension",
            "weight": training.get("selection_nll_weight", training["source_nll_weight"]),
            "training_weight": training["source_nll_weight"], "model_time": float(data.times[0]),
            "note": "Student validation loss; not an independent test"}
    if training.get("selection_metric", "velocity_mse") == "teacher_rollout":
        if is_mmfm:
            from flow2pc.distill.mmfm_rollout_validation import validation_protocol as rollout_protocol
            validation_protocol = rollout_protocol(data, teacher, config.evaluation)
        else:
            from flow2pc.distill.mfm_rollout_validation import validation_protocol as rollout_protocol
            if training.get("rollout_protocol") == "cell_tracking_full_mask":
                validation_protocol = rollout_protocol(data, teacher, cell_tracking_full_mask=True)
            else:
                validation_protocol = rollout_protocol(data, teacher)
    if training.get("selection_metric") in ("direct_w1", "direct_w2"):
        if dataset_tag(data) == "gom":
            from flow2pc.distill.gom_direct import validation_protocol as direct_protocol
        elif training["selection_metric"] == "direct_w2":
            from flow2pc.distill.beijing_direct import validation_protocol as direct_protocol
        else:
            from flow2pc.distill.direct_sampling import validation_protocol as direct_protocol

        validation_protocol = direct_protocol(data, teacher, training, config.evaluation)
    checkpoint = (
        torch.load(resume_path, map_location="cpu", weights_only=False)
        if resume_path
        else None
    )
    if checkpoint and checkpoint.get("identity") != identity:
        raise ValueError(
            "Resume teacher, data, normalization, or split differs from checkpoint"
        )
    if checkpoint and checkpoint.get("validation_protocol", {**validation_protocol, "scope": "observed_rows"}) != validation_protocol:
        raise ValueError("Resume validation protocol changed; use a fresh output directory")
    if checkpoint and checkpoint.get("student_settings") != config.student:
        raise ValueError("Resume student configuration differs from checkpoint")
    if checkpoint:
        validate_resume_training(checkpoint, training)
    model_config = (
        checkpoint["model_config"]
        if checkpoint
        else student_config(config.student, data, seed)
    )
    student = build_student_from_config(model_config).to(device)
    if not checkpoint and (data.source_info.get("format") == "mfm_snapshots_v1"
                           or training.get("source_initialization", "legacy") == "empirical"):
        from flow2pc.distill.student import initialize_snapshot_source

        initialize_snapshot_source(
            student, data.train_marginals[0], torch.Generator().manual_seed(seed + 20000)
        )
    optimizer = torch.optim.AdamW(
        student.parameters(), lr=float(training.get("lr", 0.001))
    )
    observed_rng = torch.Generator().manual_seed(seed + 30000) if observed_objective else None
    start, best = 0, math.inf
    best_step = None
    if checkpoint:
        student.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start, best = checkpoint["step"], checkpoint["best_validation_loss"]
        best_step = checkpoint.get("best_step")
        if training.get("selection_metric") in ("direct_w1", "direct_w2") and math.isfinite(best):
            if type(best_step) is not int or not 1 <= best_step <= start:
                raise ValueError("Direct-W1 resume has invalid selected-checkpoint step")
        _restore_rng(checkpoint["rng"])
        if observed_rng is not None:
            if "observed_nll_rng" not in checkpoint:
                raise ValueError("Observed-NLL resume checkpoint has no dedicated RNG state")
            observed_rng.set_state(checkpoint["observed_nll_rng"].cpu())
    total = int(training.get("steps", 20000))
    if start >= total:
        raise ValueError("steps must exceed the resumed checkpoint step")
    output.mkdir(parents=True, exist_ok=True)
    (output / "checkpoints").mkdir(exist_ok=True)
    if checkpoint:
        restore_best_checkpoint(checkpoint, resume_path, output)
    manifest = {
        "source_info": data.source_info,
        "normalization": data.normalization,
        "split_indices": data.split_indices,
        "times": data.times.tolist(),
    }
    (output / "data_manifest.json").write_text(
        json.dumps(_json(manifest), indent=2) + "\n"
    )
    (output / "config.json").write_text(
        json.dumps(
            _json(
                {
                    "experiment": asdict(config),
                    "teacher_metadata": teacher.metadata,
                    "model_config": model_config,
                }
            ),
            indent=2,
        )
        + "\n"
    )
    if model_config["name"] == "hclt":
        torch.save(
            {
                "parents": model_config["parents"],
                "identity": identity,
                "estimator": model_config["topology_estimator"],
            },
            output / "topology.pt",
        )
    logger = LocalLogger(output, metric_logger_config(asdict(config),
                         method="mmfm" if is_mmfm else "mfm", stage="distill",
                         dataset=dataset_tag(data)),
                         append=checkpoint is not None)

    def save(filename, step):
        with atomic_path(output / "checkpoints" / filename) as temporary:
            torch.save({
                "model_type": "mmfm_pc_distill" if is_mmfm else "metric_pc_distill",
                "model_config": model_config,
                "student_settings": config.student,
                "state_dict": student.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "step": step,
                "best_validation_loss": best,
                "validation_protocol": validation_protocol,
                "identity": identity,
                "rng": _rng(),
                "training_config": asdict(config),
                "teacher_metadata": teacher.metadata,
                "data_manifest": manifest,
                **({"observed_nll_rng": observed_rng.get_state()} if observed_rng is not None else {}),
                **({"best_step": best_step} if validation_protocol["selection"] in ("direct_w1", "direct_w2") else {}),
            }, temporary)

    metric_fields = SOURCE_NLL_FIELDS if validation_protocol["selection"] == "velocity_source_nll" else METRIC_FIELDS
    if validation_protocol["selection"] in ("direct_w1", "direct_w2"):
        metric_fields = DIRECT_FIELDS
    log_path = metrics_path(output, metric_fields)
    needs_header = not log_path.exists() or log_path.stat().st_size == 0
    batch = int(training.get("batch_size", 128))
    try:
        atomic_json(output / "status.json", {"status": "running"})
        if checkpoint is None:
            save("last.pt", 0)
        with log_path.open("a", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=metric_fields,
            )
            if needs_header:
                writer.writeheader()
            for step in range(start + 1, total + 1):
                student.train()
                optimizer.zero_grad(set_to_none=True)
                query = sample_batch(teacher, data, batch, device)
                velocity_loss = velocity_mse(student, teacher, query)
                components = {"velocity_mse": velocity_loss.detach().item()}
                loss = velocity_loss
                if observed_objective:
                    components.update(observed_nll_per_dimension=None, observed_nll_time_index=None)
                    if training["observed_nll_weight"] > 0:
                        from flow2pc.distill.observed_nll import training_observed_nll

                        density_loss, density_index = training_observed_nll(
                            student, data, batch, device, observed_rng)
                        loss = loss + training["observed_nll_weight"] * density_loss
                        components.update(observed_nll_per_dimension=float(density_loss.detach()),
                                          observed_nll_time_index=density_index)
                if validation_protocol["selection"] == "velocity_source_nll":
                    from flow2pc.distill.source_nll import training_source_nll
                    source_nll = training_source_nll(student, data, batch, device)
                    loss = loss + training["source_nll_weight"] * source_nll
                    components["source_nll_per_dimension"] = source_nll.detach().item()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite combined distillation loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    student.parameters(),
                    float(training.get("gradient_clip", 1.0)),
                    error_if_nonfinite=True,
                )
                optimizer.step()
                validation = None
                validation_velocity = None
                validation_source_nll = None
                validation_training_objective = None
                selection_score = None
                if (
                    step == 1
                    or step % int(training.get("validate_every", 1000)) == 0
                    or step == total
                ):
                    student.eval()
                    validation = validate_metric(student, teacher, data, training,
                                                 device, sample_batch)
                    validation_velocity = validation
                    if validation_protocol["selection"] == "velocity_source_nll":
                        from flow2pc.distill.source_nll import validation_source_nll as source_score
                        validation_source_nll = source_score(student, data, batch, device)
                        validation_training_objective = validation_velocity + training["source_nll_weight"] * validation_source_nll
                        validation = validation_velocity + validation_protocol["weight"] * validation_source_nll
                        if not math.isfinite(validation) or not math.isfinite(validation_training_objective):
                            raise FloatingPointError("Nonfinite combined validation loss")
                        logger.log({"selection_score": validation, "step": step})
                    selection_score = validation
                    if validation_protocol["selection"] in ("direct_w1", "direct_w2"):
                        if dataset_tag(data) == "gom":
                            from flow2pc.distill.gom_direct import validate_direct
                        elif validation_protocol["selection"] == "direct_w2":
                            from flow2pc.distill.beijing_direct import validate_direct
                        else:
                            from flow2pc.distill.direct_sampling import validate_direct

                        selection_score, direct_report = validate_direct(student, data, validation_protocol, device)
                        atomic_json(output / "validation_direct.json", {
                            "checkpoint_step": step, "selection_score": selection_score,
                            "protocol": validation_protocol, **direct_report,
                        })
                        logger.log({"selection_score": selection_score, "step": step})
                    if validation_protocol["selection"] == "teacher_rollout_metric":
                        if is_mmfm:
                            from flow2pc.distill.mmfm_rollout_validation import validate_rollout
                        else:
                            from flow2pc.distill.mfm_rollout_validation import validate_rollout

                        selection_score, per_time = validate_rollout(
                            student, data, validation_protocol, device, batch)
                        atomic_json(output / "validation_rollout.json", {
                            "checkpoint_step": step, "selection_score": selection_score,
                            "velocity_mse": validation, "per_time": per_time,
                            "protocol": validation_protocol,
                        })
                        logger.log({"selection_score": selection_score, "step": step})
                    if selection_score < best:
                        best = selection_score
                        best_step = step
                        save("best.pt", step)
                    if training.get("validation_population_metrics", True):
                        scope = validation_scope(data, training)
                        settings = {**config.evaluation,
                                    "samples": int(training.get("validation_batch_size", batch)),
                                    "source_split": "all" if scope == "heldout_times" else "validation",
                                    "reference_split": "validation",
                                    "time_indices": data.heldout_indices if scope == "heldout_times" else data.observed_indices}
                        diagnostics = evaluate(student, teacher, data, settings, device)
                        diagnostics["checkpoint_step"] = step
                        log_population_metrics(logger, diagnostics, namespace="validation")
                if (
                    step % int(training.get("log_every", 100)) == 0
                    or validation is not None
                    or step == total
                ):
                    row = {
                        "step": step,
                        "loss": loss.item(),
                        **components,
                        "gradient_norm": float(norm),
                        "validation_loss": validation,
                        "validation_training_objective": validation_training_objective,
                        "validation_velocity_mse": validation_velocity,
                        "validation_source_nll_per_dimension": validation_source_nll,
                        "selection_score": selection_score,
                    }
                    writer.writerow({key: row.get(key) for key in metric_fields})
                    stream.flush()
                    logger.log({k: v for k, v in row.items() if v is not None})
                    print(
                        f"step {step}/{total}: loss={loss.item():.6g}, validation={validation}",
                        flush=True,
                    )
                if (
                    step % int(training.get("checkpoint_every", 5000)) == 0
                    or step == total
                    or validation is not None
                ):
                    save(f"step_{step}.pt", step)
                    save("last.pt", step)
        if config.evaluation.get("enabled", True):
            selected_path = output / "checkpoints/best.pt"
            selected = torch.load(selected_path, map_location="cpu", weights_only=False)
            if selected["identity"] != identity:
                raise ValueError("Selected student has a different teacher/data identity")
            student.load_state_dict(selected["state_dict"], strict=True)
            if validation_protocol["selection"] in ("direct_w1", "direct_w2"):
                if dataset_tag(data) == "gom":
                    from flow2pc.distill.gom_direct import compare_full
                elif validation_protocol["selection"] == "direct_w2":
                    from flow2pc.distill.beijing_direct import compare_full
                else:
                    from flow2pc.distill.direct_sampling import compare_full

                report = compare_full(student, teacher, data, validation_protocol, identity,
                                      config.evaluation, device, output)
                report["checkpoint_sha256"] = sha256(selected_path)
                report["best_selection_score"] = selected["best_validation_loss"]
                metric = "w2" if validation_protocol["selection"] == "direct_w2" else "w1"
                logger.log({f"eval/direct_pc_{metric}": report["student_direct"][f"mean_{metric}"],
                            f"eval/direct_pc_{metric}_std": report["student_direct"][f"std_{metric}"],
                            f"eval/teacher_ode_{metric}": report["teacher"][metric],
                            "eval/student_minus_teacher": report["student_minus_teacher"]})
            else:
                report = evaluate(student, teacher, data, config.evaluation, device, output)
                report["protocol"]["student_selection"] = validation_protocol["selection"]
            report["selection_protocol"] = validation_protocol
            if validation_protocol["selection"] == "teacher_rollout_metric":
                if is_mmfm:
                    from flow2pc.distill.mmfm_rollout_validation import validate_rollout
                else:
                    from flow2pc.distill.mfm_rollout_validation import validate_rollout

                student_score, student_points = validate_rollout(student, data, validation_protocol, device, batch)
                teacher_score, teacher_points = validate_rollout(teacher, data, validation_protocol, device, batch)
                report["teacher_protocol_validation"] = {
                    "student": {"mean": student_score, "per_time": student_points},
                    "teacher": {"mean": teacher_score, "per_time": teacher_points},
                    "protocol": validation_protocol,
                }
            report.update(checkpoint_step=selected["step"], checkpoint=str(selected_path.resolve()))
            log_population_metrics(logger, report, output=output)
            (output / "evaluation.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
        atomic_json(output / "status.json", {"status": "complete", "best_validation_loss": best,
                                            "best_selection_score": best,
                                            "selection_protocol": validation_protocol})
    except BaseException as error:
        atomic_json(output / "status.json", {"status": "failed", "error": str(error)})
        logger.close(failed=True)
        raise
    else:
        logger.close()
    return output


def run(config):
    """Dispatch distillation using the existing method-specific config contract."""
    if isinstance(config, ExperimentConfig):
        return _run_metric(config)
    if isinstance(config, dict):
        return _run_ali(config)
    raise TypeError(f"Unsupported distillation config type: {type(config).__name__}")
