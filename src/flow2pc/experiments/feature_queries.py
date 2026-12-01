"""E3 feature queries from full frozen models; no joint high-D KDE/HDR claim.

E3.1 scores scalar marginal HDRs and fixed training-quantile events, alongside
full-state Energy Score. E3.2 conditions the full PC, integrates other hidden
variables out for scalar queries, and retains full-hidden-vector Energy Score.
"""

import fcntl
from pathlib import Path

import numpy as np
import torch
import yaml

from flow2pc.experiments.adapters import (
    evaluation_times, load_pair, paired_banks, query_banks, real_population, training_coordinates,
)
from flow2pc.experiments.analytic_knot import array_sha256
from flow2pc.experiments.e3_1.metrics import EstimatedHDR, energy_score
from flow2pc.experiments.e3_2.conditional import ConditionalKDE, masks_for_dimension
from flow2pc.experiments.e3_2.metrics import aggregate, conditional_scores
from flow2pc.experiments.io import write_csv
from flow2pc.experiments.pc_queries import DirectPC, PCDensityHDR, ScalarGaussianMixture
from flow2pc.experiments.selection import digest, identity, implementation_identity, read_json, select_student
from flow2pc.utils.checkpoint import atomic_json, atomic_path
from flow2pc.utils.tracking import LocalLogger

EVENT_QUANTILES = [.1, .25, .5, .75, .9]


def rng(seed, index, feature, role, case=0, stream=0):
    return np.random.default_rng(np.random.SeedSequence([seed, index, feature, int(role == "student"), case, stream, 3301]))


@torch.no_grad()
def audit_feature(law, feature, scalar, samples, threshold):
    """Independent algebraic check plus native/full conditional sampling check."""
    values = np.asarray(samples[:8, None], dtype=np.float64)
    points = law.adapter.tensor(values)
    coordinates = law.observed + [feature]
    if law.observed:
        points = torch.cat((law.evidence[None].expand(len(points), -1), points), 1)
    expected = law._marginal(points, coordinates) - (law.log_normalizer if law.observed else 0.)
    error = float(np.abs(scalar.log_prob(values) - expected.cpu().numpy()).max())
    lower, upper = np.full(len(law.hidden), -np.inf), np.full(len(law.hidden), np.inf)
    upper[law.hidden.index(feature)] = threshold
    exact = scalar.rectangle_probability([-np.inf], [threshold])
    original = law.rectangle_probability(lower, upper)
    fraction = float(np.mean(samples <= threshold))
    tolerance = 6 * np.sqrt(exact * (1 - exact) / len(samples)) + 1 / len(samples)
    result = {"coordinate": feature, "full_state_dimension": law.adapter.dim,
              "observed": law.observed, "density_max_abs_error": error,
              "CDF_abs_error": abs(exact - original), "circuit_event_probability": exact,
              "sample_event_fraction": fraction, "sample_count": len(samples),
              "sampling_tolerance": float(tolerance),
              "passed": bool(error < 1e-6 and abs(exact - original) < 1e-8
                             and abs(fraction - exact) <= tolerance)}
    if not result["passed"]:
        raise ValueError(f"Feature query consistency failed: {result}")
    return result


def event_rows(law, outcomes, cutoffs, base):
    rows = []
    for quantile, cutoff in zip(EVENT_QUANTILES, cutoffs, strict=True):
        try:
            probability = law.rectangle_probability([-np.inf], [cutoff])
        except FloatingPointError as error:
            raise FloatingPointError(
                f"Feature-event probability failed: context={base!r}, "
                f"training_quantile={quantile!r}, cutoff={float(cutoff)!r}; {error}"
            ) from error
        if not np.isfinite(probability) or not 0 <= probability <= 1:
            raise FloatingPointError(
                f"Invalid feature-event probability: {probability!r}; context={base!r}, "
                f"training_quantile={quantile!r}, cutoff={float(cutoff)!r}"
            )
        for number, target in enumerate(outcomes):
            rows.append({**base, "case": base.get("case", number), "training_quantile": quantile,
                         "cutoff_standardized": float(cutoff), "probability": probability,
                         "outcome": float(target <= cutoff)})
    return rows


def event_metrics(rows):
    """Macro-average features/events; bin predictions before taking absolute error."""
    groups = {}
    for row in rows:
        key = (row["seed"], row["time_index"], row["mask_id"], row["feature"], row["training_quantile"])
        groups.setdefault(key, []).append(row)
    eces, briers = [], []
    for group in groups.values():
        probabilities = np.array([r["probability"] for r in group])
        outcomes = np.array([r["outcome"] for r in group])
        bins = np.minimum((probabilities * 10).astype(int), 9)
        eces.append(sum(float(np.mean(bins == index)) * abs(float(outcomes[bins == index].mean()
                          - probabilities[bins == index].mean())) for index in set(bins)))
        briers.append(float(np.mean((probabilities - outcomes)**2)))
    return {"feature_event_ece": float(np.mean(eces)), "feature_event_brier": float(np.mean(briers))}


def summarize(rows, events, settings):
    result = []
    for role in ("teacher", "student"):
        selected = [r for r in rows if r["role"] == role and r["bank_size"] == max(settings["bank_sizes"])
                    and ("primary_bandwidth" not in settings or r["bandwidth"] == settings["primary_bandwidth"])
                    and ("conditional_draw_sizes" not in settings or r["conditional_draws"] == max(settings["conditional_draw_sizes"]))]
        summary = {"role": role, "query_mode": "feature_queries", "hdr_dimension": 1,
                   "state_dimension": selected[0]["state_dim"], "inference_method": "direct_pc" if role == "student" else "ode_reference",
                   "features": ",".join(map(str, settings["query_features"])), "mc_seeds": len(settings["seeds"])}
        for key, source, alpha in (("feature_coverage90", "coverage", .9),
                                   ("feature_hdr_ece", "feature_hdr_ece", settings["levels"][0]),
                                   ("energy_score", "energy_score", settings["levels"][0]),
                                   ("feature_crps", "feature_crps", settings["levels"][0])):
            per_seed = [float(np.mean([r[source] for r in selected if r["seed"] == seed and r["nominal_alpha"] == alpha]))
                        for seed in settings["seeds"]]
            summary[key] = float(np.mean(per_seed))
            summary[key + "_mc_std"] = float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None
        primary_events = [r for r in events if r["role"] == role and r["primary"]]
        summary.update(event_metrics(primary_events))
        summary["interpretation"] = "coordinate-wise HDR/ECE; Energy Score retains full state or full hidden vector; retrospective fixed-checkpoint pilot"
        result.append(summary)
    return result


def marginal(config, teacher, student, dataset, training, references, center, scale, times, logger):
    settings = config["evaluation"]
    paths, plans, sampling = query_banks(teacher, student, dataset, times, settings)
    paths = {role: (bank - center) / scale for role, bank in paths.items()}
    pc = DirectPC(student, dataset.preprocessing, center, scale, settings["kde_chunk_size"])
    rows, events, audits, diagnostics = [], [], [], []
    for position, index in enumerate(times):
        real = references[index]
        law = pc.at(dataset.metadata.model_times[index])
        for seed, plan in plans.items():
            for role, bank in paths.items():
                predicted = bank[position]
                full_energy = energy_score(real, predicted[plan["energy_a"]], predicted[plan["energy_b"]])
                for feature in settings["query_features"]:
                    cutoffs = np.quantile(training[:, feature], EVENT_QUANTILES)
                    for budget in settings["bank_sizes"]:
                        fit = predicted[plan["fit"][:budget], feature:feature + 1]
                        if role == "student":
                            scalar = law.feature(feature)
                            estimator = PCDensityHDR(scalar, np.ones(1))
                            audits.append({"seed": seed, "time_index": index, **audit_feature(law, feature, scalar, fit[:, 0], cutoffs[2])})
                        else:
                            estimator = EstimatedHDR(fit, predicted[plan["tune"], feature:feature + 1],
                                                     settings["bandwidth_multipliers"], settings["kde_chunk_size"],
                                                     bandwidth_scale=settings["bandwidth_scale"])
                            # Event probabilities use the SAME fitted scalar KDE;
                            # the teacher HDR threshold still ranks independent ODE draws.
                            scalar = ScalarGaussianMixture(fit[:, 0], np.full(len(fit), estimator.bandwidth), np.full(len(fit), 1 / len(fit)))
                            diagnostics.append({"seed": seed, "time_index": index, "feature": feature,
                                                "bank_size": budget, "search": estimator.search,
                                                "selected_bandwidth": estimator.bandwidth,
                                                "at_search_boundary": estimator.at_search_boundary})
                        coverage, ece = estimator.coverage(predicted[plan["threshold"][:budget], feature:feature + 1],
                                                           real[:, feature:feature + 1], settings["levels"])
                        crps = energy_score(real[:, feature:feature + 1], predicted[plan["energy_a"], feature:feature + 1],
                                            predicted[plan["energy_b"], feature:feature + 1])
                        base = {"role": role, "seed": seed, "time_index": index, "feature": feature,
                                "mask_id": "", "bank_size": budget, "primary": budget == max(settings["bank_sizes"]),
                                "density_exact_under_model": role == "student", "fit_bank_used": role == "teacher"}
                        events.extend(event_rows(scalar, real[:, feature], cutoffs, base))
                        for score in coverage:
                            record = {**base, "state_dim": dataset.dim, "n_test": len(real), "hdr_dim": 1,
                                      **score, "feature_hdr_ece": ece, "energy_score": full_energy,
                                      "feature_crps": crps, "energy_dimension": dataset.dim}
                            rows.append(record)
                            logger.log({"e3_1/" + k: v for k, v in record.items()})
        write_csv(Path(config["output"]["dir"]) / "by_time.csv", rows)
        write_csv(Path(config["output"]["dir"]) / "feature_events.csv", events)
        print(f"E3.1 feature queries: time {index}, {len(real)} real cells, full dimension {dataset.dim}", flush=True)
    return rows, events, audits, diagnostics, sampling, []


def conditional(config, teacher, student, dataset, training, references, center, scale, times, logger):
    settings = config["evaluation"]
    paths, plans, sampling = paired_banks(teacher, student, dataset, times, settings, include_student=False)
    teacher_paths = (paths["teacher"] - center) / scale
    pc = DirectPC(student, dataset.preprocessing, center, scale, settings["kde_chunk_size"])
    masks = masks_for_dimension(settings["observed_masks"], dataset.dim)
    if any(feature not in hidden for _, hidden in masks for feature in settings["query_features"]):
        raise ValueError("Every query feature must remain hidden in every declared mask")
    rows, events, audits, diagnostics = [], [], [], []
    observations = []
    maximum_draws = max(settings["conditional_draw_sizes"])
    for position, index in enumerate(times):
        pc_law = pc.at(dataset.metadata.model_times[index])
        real = references[index]
        for seed, plan in plans.items():
            for observed, hidden in masks:
                mask_id = ",".join(map(str, observed))
                boundaries = np.quantile(training[:, observed[0]], [.25, .5, .75])
                for budget in settings["bank_sizes"]:
                    for bandwidth in settings["condition_bandwidths"]:
                        for role in ("teacher", "student"):
                            primary = budget == max(settings["bank_sizes"]) and bandwidth == settings["primary_bandwidth"]
                            if role == "student" and not primary:
                                continue
                            estimator = (pc_law if role == "student" else
                                         ConditionalKDE(teacher_paths[position][plan["fit"][:budget]], observed, bandwidth))
                            grouped = {(feature, draws): [] for feature in settings["query_features"] for draws in settings["conditional_draw_sizes"]}
                            ess = []
                            for case, target in enumerate(real):
                                mixture = estimator.condition(observed, target[observed]) if role == "student" else estimator.condition(target[observed])
                                ess.append(mixture.effective_components)
                                streams = [rng(seed, index, observed[0], role, case, n) for n in (0, 1, 2)]
                                threshold, a, b = [mixture.sample(maximum_draws, stream) for stream in streams]
                                for feature in settings["query_features"]:
                                    offset = hidden.index(feature)
                                    scalar = (mixture.feature(feature) if role == "student" else
                                              ScalarGaussianMixture(mixture.centers[:, offset], np.full(len(mixture.centers), bandwidth), mixture.weights))
                                    cutoffs = np.quantile(training[:, feature], EVENT_QUANTILES)
                                    if role == "student" and case == 0:
                                        audits.append({"seed": seed, "time_index": index, "mask_id": mask_id,
                                                       **audit_feature(mixture, feature, scalar, a[:, offset], cutoffs[2])})
                                    base = {"role": role, "seed": seed, "time_index": index, "feature": feature,
                                            "mask_id": mask_id, "case": case, "bank_size": budget,
                                            "bandwidth": bandwidth, "primary": primary,
                                            "observed_training_quartile": int(np.searchsorted(boundaries, target[observed[0]], side="right"))}
                                    events.extend(event_rows(scalar, [target[feature]], cutoffs, base))
                                    threshold_scores = scalar.log_prob(threshold[:, offset:offset + 1])
                                    check_scores = scalar.log_prob(a[:, offset:offset + 1])
                                    real_score = scalar.log_prob(target[feature:feature + 1][None])[0]
                                    for draws in settings["conditional_draw_sizes"]:
                                        scores = conditional_scores(target[feature:feature + 1], a[:draws, offset:offset + 1], b[:draws, offset:offset + 1],
                                                                    threshold_scores[:draws], real_score, settings["levels"],
                                                                    validation_log_density=check_scores[:draws])
                                        full_energy = float((.5 * (np.linalg.norm(a[:draws] - target[hidden], axis=1)
                                                                  + np.linalg.norm(b[:draws] - target[hidden], axis=1))
                                                             - .5 * np.linalg.norm(a[:draws] - b[:draws], axis=1)).mean())
                                        for score in scores:
                                            score["feature_crps"] = score["conditional_crps"]
                                            score["energy_score"] = full_energy
                                            if primary and draws == maximum_draws:
                                                observations.append({**base, "conditional_draws": draws, **score})
                                        grouped[feature, draws].extend(scores)
                                if (case + 1) % 16 == 0:
                                    print(f"E3.2 {role}, time {index}, mask {mask_id}, h={bandwidth}, cells {case + 1}/{len(real)}", flush=True)
                            diagnostics.append({"role": role, "seed": seed, "time_index": index, "mask_id": mask_id,
                                                "bank_size": budget, "bandwidth": bandwidth if role == "teacher" else None,
                                                "effective_components_mean": float(np.mean(ess)) if role == "teacher" else None,
                                                "low_ess_fraction": float(np.mean(np.asarray(ess) < settings["min_effective_components"])) if role == "teacher" else None})
                            for (feature, draws), scores in grouped.items():
                                feature_crps = float(np.mean([r["feature_crps"] for r in scores]))
                                for score in aggregate(scores):
                                    ece = score.pop("hdr_ece")
                                    feature_nll = score.pop("estimated_conditional_nll_per_dim")
                                    record = {"role": role, "seed": seed, "time_index": index, "feature": feature,
                                              "mask_id": mask_id, "bank_size": budget, "bandwidth": bandwidth,
                                              "primary": primary, "fit_bank_used": role == "teacher",
                                              "density_exact_under_model": role == "student",
                                              "conditional_draws": draws, "state_dim": dataset.dim,
                                              "energy_dimension": len(hidden), "hdr_dim": 1, "feature_nll": feature_nll,
                                              **score, "feature_hdr_ece": ece, "feature_crps": feature_crps}
                                    rows.append(record)
                                    logger.log({"e3_2/" + k: v for k, v in record.items()})
        write_csv(Path(config["output"]["dir"]) / "by_time.csv", rows)
        write_csv(Path(config["output"]["dir"]) / "feature_events.csv", events)
        write_csv(Path(config["output"]["dir"]) / "conditional_observations.csv", observations)
    return rows, events, audits, diagnostics, sampling, observations


def figures(rows, events, headline, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    colors = {"teacher": "#2563eb", "student": "#e87924"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for role, color in colors.items():
        chosen = [r for r in rows if r["role"] == role and r["primary"]
                  and r.get("conditional_draws", 0) == max(x.get("conditional_draws", 0) for x in rows)]
        levels = sorted({r["nominal_alpha"] for r in chosen})
        axes[0].plot(levels, [np.mean([r["coverage"] for r in chosen if r["nominal_alpha"] == a]) for a in levels], "o-", color=color, label=role)
        chosen_events = [r for r in events if r["role"] == role and r["primary"]]
        points = []
        for index in range(10):
            group = [r for r in chosen_events if min(int(r["probability"] * 10), 9) == index]
            if group:
                points.append((np.mean([r["probability"] for r in group]), np.mean([r["outcome"] for r in group])))
        axes[1].plot([p[0] for p in points], [p[1] for p in points], "o-", color=color, label=role)
    for ax in axes:
        ax.plot([0, 1], [0, 1], "k--")
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.legend()
    axes[0].set(xlabel="Nominal scalar HDR mass", ylabel="Observed feature coverage", title="Feature HDR calibration; not joint HDR")
    axes[1].set(xlabel="Predicted event probability", ylabel="Observed event frequency", title="Fixed training-quantile events")
    fig.tight_layout()
    calibration = str((output / "feature_calibration.png").resolve())
    fig.savefig(calibration, dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, key, title in zip(axes, ("feature_hdr_ece", "feature_event_brier", "energy_score"),
                              ("Feature HDR-ECE", "Feature-event Brier score", "Full-vector Energy Score"), strict=True):
        ax.bar([r["role"] for r in headline], [r[key] for r in headline], color=list(colors.values()))
        ax.set(title=title, ylabel="Lower is better")
    fig.tight_layout()
    scores = str((output / "query_scores.png").resolve())
    fig.savefig(scores, dpi=160)
    plt.close(fig)
    return {"feature_calibration": calibration, "query_scores": scores}


def run(config):
    selection = select_student(config)
    selection["student_sha256"] = digest(selection["checkpoint"])
    output = Path(config["output"]["dir"])
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".experiment.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another experiment worker owns {output}") from error
        return _run(config, selection, output)


def _run(config, selection, output):
    scientific = {k: v for k, v in config.items() if k not in ("device", "logging", "output")}
    binding = {"config": scientific, "teacher_sha256": selection["teacher_sha256"],
               "student_sha256": selection["student_sha256"], "implementation": implementation_identity()}
    fingerprint = identity(binding)
    previous, old = read_json(output / "status.json"), read_json(output / "binding.json")
    if old and old != binding:
        raise ValueError("Experiment settings/code changed; use a new output.dir")
    if previous.get("status") == "complete":
        media, result = read_json(output / "media.json"), read_json(output / "results.json")
        if (previous.get("binding_sha256") != fingerprint or not result or not media
                or any(not Path(p).is_file() for p in media.values())):
            raise ValueError("Completed feature-query artifacts are inconsistent")
        return result
    atomic_json(output / "binding.json", binding)
    atomic_json(output / "selection.json", selection)
    atomic_json(output / "status.json", {"status": "running", "binding_sha256": fingerprint})
    with atomic_path(output / "resolved_config.yaml") as temporary:
        temporary.write_text(yaml.safe_dump(config, sort_keys=False))
    logger = None
    try:
        teacher, student, dataset = load_pair(config, selection)
        settings = config["evaluation"]
        if any(i >= dataset.dim for i in settings["query_features"]):
            raise ValueError("Feature query coordinate exceeds full model dimension")
        if settings["source_split"] == "analytic_knot":
            raise ValueError("Feature-query pilot currently requires saved dataset populations")
        training = training_coordinates(dataset, settings["representation_samples"])
        center, scale = training.mean(0), training.std(0)
        if not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("Feature-query standardization needs nonconstant observed-training coordinates")
        standardized_training = (training - center) / scale
        times = evaluation_times(dataset, settings)
        if dataset.metadata.name in ("cite", "multi", "st") and any(
                max(i for i in dataset.observed if i < index) != 0 for index in times):
            raise ValueError("This feature-query pilot requires a target whose preceding observed population is time 0")
        references, audit = {}, []
        for index in times:
            real, split, total = real_population(dataset, index, settings)
            if len(real) < settings["min_test_samples"]:
                raise ValueError("Too few reserved real observations for feature-query calibration")
            references[index] = (real - center) / scale
            audit.append({"dataset": config["dataset"], "time_index": index,
                          "physical_time": dataset.metadata.physical_times[index],
                          "model_time": dataset.metadata.model_times[index], "state_dimension": dataset.dim,
                          "reference_split": split, "n_available": total, "n_evaluated": len(real),
                          "reference_sha256": array_sha256(real), "training_rows_used_for_scoring_fit": len(training),
                          "data_reuse": "retrospective; saved teacher preprocessing and earlier exploratory comparisons used these populations"})
        representation = {"state_dim": dataset.dim, "query_features": settings["query_features"],
                          "projection": None, "PCA_refit": False, "fit_scope": "observed training rows only",
                          "center": center.tolist(), "scale": scale.tolist(), "HDR_dimension": 1,
                          "metric_scope": "feature HDR-ECE; full-state/hidden-vector Energy Score; native dataset W1 unchanged",
                          "event_quantiles": EVENT_QUANTILES, "event_probability_bins": list(np.linspace(0, 1, 11)),
                          "student_law": "exact feature marginal/conditional under the full PC; unqueried hidden variables integrated out",
                          "teacher_law": "full teacher ODE; marginal KDE for E3.1 ranking/events, conditional KDE for E3.2"}
        atomic_json(output / "representation.json", representation)
        atomic_json(output / "dataset_contract.json", dataset.contract())
        write_csv(output / "dataset_audit.csv", audit)
        logger = LocalLogger(output, config, append=(output / "metrics.jsonl").exists())
        evaluator = marginal if config["experiment"] == "e3_1" else conditional
        rows, events, checks, diagnostics, sampling, observations = evaluator(config, teacher, student, dataset, standardized_training,
                                                                             references, center, scale, times, logger)
        headline = summarize(rows, events, settings)
        comparison = {"experiment": config["experiment"], "method": config["teacher"]["name"],
                      "dataset": config["dataset"], "query_mode": "feature_queries"}
        for key in ("feature_coverage90", "feature_hdr_ece", "feature_event_ece", "feature_event_brier", "energy_score", "feature_crps"):
            before, after = headline[0][key], headline[1][key]
            comparison.update({"teacher_" + key: before, "student_" + key: after, "student_minus_teacher_" + key: after - before})
        write_csv(output / "by_time.csv", rows)
        write_csv(output / "feature_events.csv", events)
        write_csv(output / "conditional_observations.csv", observations)
        if observations:
            grouped = {}
            for record in observations:
                key = tuple(record[k] for k in ("role", "seed", "time_index", "mask_id", "feature", "observed_training_quartile"))
                grouped.setdefault(key, []).append(record)
            strata = []
            for key, group in grouped.items():
                base = dict(zip(("role", "seed", "time_index", "mask_id", "feature", "observed_training_quartile"), key, strict=True))
                strata.extend({**base, **r} for r in aggregate(group))
            write_csv(output / "by_observed_quartile.csv", strata)
        write_csv(output / "summary.csv", headline)
        write_csv(output / "comparison.csv", [comparison])
        atomic_json(output / "query_consistency.json", checks)
        atomic_json(output / "estimator_diagnostics.json", diagnostics)
        atomic_json(output / "sampling.json", {**sampling, "student_inference": "direct_pc", "student_nfe": 0,
                    "full_model_dimension": dataset.dim, "query_mode": "feature_queries",
                    "teacher_rollout_origin": "earliest (also preceding observed for the configured CITE fold-1 target)"})
        media = figures(rows, events, headline, output / "figures")
        atomic_json(output / "media.json", media)
        result = {"schema_version": 3, "experiment": config["experiment"], "method": config["teacher"]["name"],
                  "dataset": config["dataset"], "selection": selection, "summary": headline, "comparison": comparison,
                  "representation_sha256": identity(representation), "media": media,
                  "query_mode": "feature_queries", "student_inference": "direct_pc", "student_nfe": 0,
                  "interpretation": "retrospective full-model feature queries; feature HDR-ECE is not joint high-dimensional HDR-ECE; no post-hoc calibration"}
        atomic_json(output / "results.json", result)
        for row in headline:
            logger.log({f"{config['experiment']}/summary/{row['role']}/{k}": v for k, v in row.items() if type(v) in (int, float)})
        if logger.run is not None:
            import wandb
            with logger.remote("feature-query comparison figures"):
                logger.run.log({f"{config['experiment']}/{k}": wandb.Image(p) for k, p in media.items()})
        logger.close()
        logger = None
        atomic_json(output / "status.json", {"status": "complete", "binding_sha256": fingerprint})
        return result
    except BaseException as error:
        atomic_json(output / "status.json", {"status": "failed", "binding_sha256": fingerprint, "error": str(error)})
        if logger is not None:
            logger.close(failed=True)
        raise
