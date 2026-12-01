# CITE full-model E3.1 and E3.2 feature-query pilot

This prepares **12 evaluation-only runs**: CITE-5D/50D/100D, ALI-CFM/OTP-FM,
E3.1/E3.2. All models retain their original full dimensions, saved PCA features,
teacher preprocessing and time maps. No PCA is refitted. No teacher/student
model implementation, checkpoint, optimizer, training sampler or objective is
changed. The native CITE full-dimensional W1 benchmark remains unchanged.

The initial preparation used configuration/checkpoint metadata previews and
syntax checks only. The user subsequently ran the pilot: all six E3.1 tasks
completed; two E3.2 tasks completed and four failed at the scalar event-CDF
validity check. Results and the scoped correction are recorded below. No
retraining or test execution was performed while preparing the correction.

## Frozen candidates and experiment populations

Each YAML pins the completed `best.pt` at **source-NLL weight 0.1**, from
`/data/lthung/flow2pc/distill/source-nll-multidata-v1/`. Using the same weight
across the six pairs is a fixed ablation, not a new winner selected by held-out
W1, calibration or these experiments. Inside each run, `best.pt` retains its
saved validation-velocity-MSE selection. No ordinary selected-student YAML is
replaced. OTP CITE-50D/100D preserve the exact older teacher checkpoints bound
to those students, rather than silently switching to different exports.

Configs live in
`configs/experiments/{e3_1,e3_2}/{alicfm,otpfm}/source_nll_cite/`.
The existing `main.py --config` and shared `scripts/run_experiments.py` runner
handle them. `--preset-subdir source_nll_cite` selects this cohort without
changing the older ordinary/ST presets.

The task is the saved **fold-1 temporal interpolation**: predict day 3, index 1,
model time 1/3, from preceding observed day 2, index 0. Source banks use the
empirical day-2 population. Student queries use the PC's own law at time 1/3,
with no empirical-source substitution and **no student ODE**. Other target
times whose preceding population is not index 0 are rejected by this pilot
rather than silently using an incorrect origin.

Use the same deterministic subset of **128 held-out-day real cells** for both
roles. Scoring standardization and event cutoffs use only observed-time training
rows. Teacher input preprocessing remains the saved native all-time transform;
the holdout also appeared in earlier exploratory W1 comparisons. These results
are **retrospective**, not a claim about an untouched independent test set.

## E3.1: scalar marginal queries from the full model

Query the first three saved PCA features, indices `[0,1,2]`. Every other model
coordinate is integrated out. This is a declared set of feature queries,
not a model trained on only three dimensions and not a joint 50D/100D HDR.

- Feature HDR coverage at 50%, 70%, 90% and 95%, using each exact PC marginal
  density. Independent native PC sample banks set density-ranking thresholds.
- **Feature HDR-ECE**: compute coverage error across levels separately for each
  coordinate/time/MC seed, then macro-average. It is explicitly distinct from
  joint HDR-ECE.
- Feature-event probabilities for `X_j <= c`, where c is the observed-training
  10th/25th/50th/75th/90th percentile. PC probabilities use analytic Gaussian
  CDFs weighted by exact latent marginals. Unqueried leaves integrate to one.
  Report fixed-bin event ECE and Brier score. Bins are predeclared deciles of
  predicted probability; real outcomes never tune thresholds or bins.
- **Full-state Energy Score**, retaining all 5/50/100 standardized coordinates,
  plus scalar feature CRPS.

The teacher first produces full-dimensional ODE banks. Its univariate density
reference uses Gaussian KDE, tuned only on independent teacher draws over the
declared bandwidth grid. Teacher HDR ranking thresholds use separate ODE draws;
teacher event probabilities use the fitted normalized scalar KDE. Energy Score
uses actual ODE draws. These are numerical density/probability references,
not exact teacher likelihoods. Boundary bandwidth selections are saved and
require review.

## E3.2: same-time conditional feature queries

Observe PC1 (index `[0]`) and query PC2/PC3/PC4 (indices `[1,2,3]`) at the same
held-out time. These are saved PCA coordinates, not individual genes. The full
PC is conditioned using only the observed coordinate; all other hidden
coordinates remain in its distribution and are marginalized for each feature
query. No hidden truth is used in conditioning, tuning or sample generation.

The teacher reference is the existing conditional Gaussian KDE of its **full
ODE bank**. Conditioning depends on the single observed coordinate, avoiding
high-dimensional observed-space kernel collapse. Bandwidths 0.05/0.1/0.2 in
observed-training-standardized units are all reported; 0.1 is primary and is
never chosen using test coverage. The density used for HDR scoring is only a
**scalar marginal of that normalized conditional mixture**. No joint 49D/99D
KDE-HDR reliability claim is made.

Report conditional feature HDR-ECE/90% coverage, fixed training-quantile event
ECE/Brier score, scalar CRPS, and **full-hidden-vector Energy Score** across
4/49/99 hidden coordinates. Energy Score uses independent complete hidden
draws, preserving their joint dependence. Exact PC conditional samples do not
use smoothing or the teacher bandwidth. SD-ECE remains omitted.

All real conditions remain included. Save teacher effective-component support
and fractions below 20 for every bandwidth, plus feature HDR results stratified
by observed-training quartiles. Aggregate calibration does not establish
pointwise conditional calibration. Repeated feature/mask views of the same cell
are not independent observations.

## Budgets, diagnostics and limitations

Initial pilot: one MC seed (0), 2,048 fit/threshold samples, 512 KDE-tuning draws,
256 Energy Score draws and 256 draws per conditional bank. Density thresholds,
score-A and score-B use independent RNG streams. Model roles use separate draws;
no cross-time pairing of real cells is invented. A single MC seed gives no
sampling-variability estimate, and a single frozen student is not a training
replication. Increase budgets/seeds only in a separately versioned config/output
after inspecting this pilot.

The PC feature law is obtained by upward evidence messages followed by
downward latent posterior marginalization in the existing experiment adapter.
Its Gaussian-mixture parameters are read from the frozen full circuit; nothing
is fitted or recalibrated. Runtime audits compare feature log density and event
probability with the existing circuit-message/rectangle implementations and
compare sampled events with the exact probability at a conservative six-SE
tolerance. These checks fail the experiment on disagreement. They are numerical
implementation checks, not proof of calibration or correctness of every query.

This does not establish a speedup. Teacher ODE bank construction, approximate
teacher conditional inference, circuit inference and scoring have different
costs. No controlled latency benchmark is included in these calibration runs.

## Run

```bash
# Metadata only: no Torch, models, GPU queries, W&B jobs or output writes.
bash scripts/run_e3_cite_source_nll_7gpu.sh --dry-run

# Both experiments concurrently, with disjoint GPU pools.
bash scripts/run_e3_cite_source_nll_7gpu.sh

# Optional: run just one experiment across the available pool.
bash scripts/run_e3_cite_source_nll_7gpu.sh --phase e3_1
bash scripts/run_e3_cite_source_nll_7gpu.sh --phase e3_2
```

By default E3.1 uses GPUs **0,1,2**, and E3.2 uses **4,5,6,7**, one worker per
GPU. GPU 3 is rejected. Use `GPUS` or `--gpus` for a different list; both phases
split it into disjoint pools. W&B project is `flow2pc`, with existing offline/local
fallback (`WANDB_MODE=offline` is supported). No other running jobs are stopped.

Output root: `/data/lthung/flow2pc/experiments/cite-source-nll-v1/`.
Override with `CITE_E3_OUTPUT_ROOT` or `--output-root`. Controller logs are
`_launcher/e3_1.log` and `_launcher/e3_2.log`. Each phase owns a separate queue
and writes its combined `summary.csv`, `comparisons.csv`, `dataset_audit.csv`
and `_launcher/status.json`. Per-model outputs follow
`<e3_1|e3_2>/<alicfm|otpfm>/<cite5|cite50|cite100>/` and include:

- `summary.csv`, `comparison.csv`, per-feature/time `by_time.csv`.
- Individual probability events in `feature_events.csv`.
- E3.2 condition records and observed-quartile results.
- Exact-query audits and teacher estimator diagnostics.
- Saved checkpoint bindings, sampling/data/representation contracts.
- Calibration and proper-score comparison images in `figures/`.

Identical compatible completed runs are skipped. Changed code/checkpoints or
protocols require a fresh output root; earlier ST/E3/native W1 outputs remain
untouched. These outputs describe feature tasks and must not be merged into
the old joint-HDR tables without labeling the changed query protocol.

## Saved E3.1 pilot results (2026-11-27)

Source: `/data/lthung/flow2pc/experiments/cite-source-nll-v1/e3_1/summary.csv`.
All six tasks completed. Each pair below is **teacher / direct-PC student**.
Coverage is a percentage with a 90% target; HDR-ECE and Energy Score are lower
is better. HDR results average the three declared scalar feature queries;
Energy Score uses the full 5D/50D/100D standardized state.

| Method | Dataset | Coverage90 (%) | Feature HDR-ECE | Full-state Energy Score |
|---|---|---:|---:|---:|
| ALI-CFM | CITE-5D | 84.11 / 86.72 | 0.0451 / 0.0293 | 1.4517 / 1.3884 |
| ALI-CFM | CITE-50D | 81.77 / 81.25 | 0.0945 / 0.0783 | 5.0863 / 5.3417 |
| ALI-CFM | CITE-100D | 75.78 / 78.39 | 0.1316 / 0.1095 | 6.9573 / 6.9004 |
| OTP-FM | CITE-5D | 81.25 / 84.11 | 0.0763 / 0.0533 | 1.4569 / 1.4428 |
| OTP-FM | CITE-50D | 81.77 / 91.67 | 0.0867 / 0.0391 | 5.1243 / 5.1999 |
| OTP-FM | CITE-100D | 74.48 / 84.90 | 0.1342 / 0.0391 | 6.9926 / 7.0177 |

Students have lower feature HDR-ECE in all six pairs. Full-state Energy Score
improves in three pairs and worsens in three. Fixed-event ECE also improves in
three and worsens in three; lower HDR-ECE alone does not establish universally
better probability queries or teacher-density fidelity. ALI-CFM CITE-50D/100D
and OTP-FM CITE-100D still under-cover at the 90% level.

All 18 saved PC feature-query consistency checks passed. Maximum absolute
log-density disagreement with the circuit messages was about 3.6e-15, and CDF
disagreement about 4.5e-16. These audits support implementation consistency for
the tested queries, not statistical calibration by themselves. Six of the 18
teacher scalar KDE bandwidth selections hit a search boundary, so teacher HDR
comparisons remain estimator-sensitive. These are retrospective results on
128 real cells and one MC seed; no significance or joint high-dimensional HDR
claim is supported.

## E3.2 scalar event-CDF correction and rerun

The initial E3.2 run completed OTP-FM CITE-5D/50D and failed all ALI-CFM tasks
plus OTP-FM CITE-100D with `Invalid feature-event probability`. The old error
did not save the offending probability or condition. The failing operation is
a positive normalized weighted sum of Gaussian CDFs. Its exact value is in
`[0,1]`, but a saturated floating-point reduction may exceed one by a few ulps;
the original caller rejected any overshoot, however small.

The experiment's scalar Gaussian-mixture adapter now bounds only float64
roundoff (64 machine epsilons, approximately 1.42e-14). Larger violations and
nonfinite values still fail. Failure diagnostics include the value, interval,
component count, weight sum and feature-event context. This does not change the
teacher/student models, training, conditioning, sample budgets or metrics.
The old logs do not establish the exact overshoot magnitude; the corrected
rerun must complete before these four results can be called repaired.

Regression tests cover boundary roundoff, saturated many-component CDFs,
nonfinite/material violations and error context. They were added but not run,
following the scripts-only instruction. Syntax checks are not numerical
verification.

Use a **fresh root** because experiment bindings hash the implementation. This
reruns all six E3.2 pairs under one corrected version and preserves both the
old successes and E3.1 outputs; it does not rerun E3.1:

```bash
bash scripts/run_e3_cite_source_nll_7gpu.sh \
  --phase e3_2 \
  --output-root /data/lthung/flow2pc/experiments/cite-source-nll-v2
```

GPU 3 remains excluded; W&B project remains `flow2pc`. Results will be under
`/data/lthung/flow2pc/experiments/cite-source-nll-v2/e3_2/`.
