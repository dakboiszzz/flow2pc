# Initial-density anchoring pilot

## ST observed-time retraining (2026-11-30)

This opt-in follow-up matches pdtung's `training_observed_nll` implementation:

\[
 L = L_{\rm velocity} - \frac{\lambda}{D}
 \mathbb E_{k\sim\mathrm{Uniform}(\mathcal O),\ x\sim\widehat p_{\rm train,k}}
 [\log q_\phi(x\mid t_k)].
\]

Each update selects one observed training time uniformly and then real training
cells uniformly with replacement. Initial and later observed times participate;
held-out times and validation/test rows do not participate in NLL training.
For these frozen ST teachers, observed indices `[0,2,3]` are slides U2/U4/U5
(model times `0, 2/3, 1`); index 1 / slide U3 remains held out.
This is supervision at observed data times, not teacher-generated density
supervision at arbitrary continuous times. Velocity samplers and PC model files
are unchanged. A separate density RNG is checkpointed for exact resumption.
Reserved validation-row NLL is reported with equal time weights. The corrected
recipes explicitly set `checkpoint_selection: validation_objective`: `best.pt`
minimizes **validation velocity MSE + lambda * observed validation NLL / D**,
using the same lambda as training. The stored NLL values are already divided
by D, so they are multiplied by lambda once, without a second division.
Velocity and density components remain separately logged. Legacy recipes without
this option preserve their original velocity-only selection behavior.

The launcher prepares **24 fresh 20,000-step ST runs**: two frozen teachers times
12 NLL weights `[.003,.01,.03,.1,.3,.5,1,1.5,2,3,5,10]`. It starts the .1--10
weights first, interleaving ALI-CFM and OTP-FM, then the three smallest weights.
This includes the .5--2 range used in pdtung's observed-NLL scripts and extends
above it; larger weights are hypotheses to test, not guaranteed improvements.
The selected architectures and learning rates are preserved: ALI-CFM LR .003;
OTP-FM LR .002; both 256 latents, 32 time features, batch 64 and seed 0. Only
the NLL weight varies. The recipe files retain .003 / .1 as reference values;
the sweep overrides them explicitly and binds each weight to a separate run.
Configs live under `configs/distill/<teacher>/observed_density/`. Historical
source-only recipes and checkpoints are retained. New objective bindings prevent
silently resuming a source-only checkpoint as an observed-time run.

```bash
bash scripts/run_st_observed_nll_gpu7.sh --dry-run
bash scripts/run_st_observed_nll_gpu7.sh
```

The existing queue runs up to **four trials concurrently** on physical GPU **7 only**.
New source/observed-NLL controller defaults also restrict launches to GPU 7.
The combined budget is **16 decimal GB**, with four 2.5 GB Torch allocator ceilings
and 6 GB reserved for CUDA/context overhead. Each worker gets two CPU threads;
admission requires at least 4 GiB of physical free VRAM with the existing startup
reservation. The controller polls worker-process
VRAM and stops its own workers if their combined usage reaches the budget.
This is a software allocation limit and sampled guard, not a hardware partition;
non-Torch/context allocations and sub-poll transients are not strictly isolated.
An overlapping budgeted controller is rejected by a shared lock. Physical free
memory is checked before admission; no other GPU is selected as a fallback.
Use `--workers-per-gpu 1 --max-parallel 1` only if a run needs the larger single
worker allocation. `--workers-per-gpu 2 --max-parallel 2` restores two 6 GB
allocator ceilings if four-worker trials hit their per-process cap. No automatic
batch-size or objective changes occur on OOM. More workers do not multiply the
GPU's compute capacity; speedup must be measured after launch. These new runs
have no guaranteed completion time. The completed v1 sweep took approximately
63 minutes and its peak observed worker VRAM was 4.43 decimal GB; those
measurements do not guarantee identical resource use for future runs.

Corrected-run outputs: `/data/lthung/flow2pc/distill/st-observed-nll-sweep-v2-combined/`.
The completed v1 sweep incorrectly retained velocity-only checkpoint selection;
its results are preserved under `st-observed-nll-sweep-v1/`, not relabeled as
combined-loss-selected results. Earlier two-run outputs under
`st-observed-nll-v1/` are also preserved separately. Changing the selection
setting changes the run identity and rejects silently resuming the v1 best-score
history. W&B project is
`flow2pc` with existing offline/local fallback. Training logs only cheap velocity
and density diagnostics; population evaluation and teacher/student/direct-PC
comparison figures run once at the end, using the preserved ST evaluation recipe
(W1). `summary.csv`, `_launcher/status.json`, `_launcher/logs/`,
`_launcher/memory_budget.json` and per-run `worker_memory_budget.json` record
progress, results and resource limits. `ST_OBSERVED_NLL_OUTPUT_ROOT` changes the
root; `FLOW2PC_PYTHON` changes the interpreter. Matching interrupted runs resume;
old output roots are never substituted for this new objective.

`summary.csv` records each weight's validation velocity score, reserved-row
density NLL, teacher/direct-PC/ODE W1, and direct-PC held-out W1 improvement
relative to the teacher (positive means lower W1). `validation_selection_score`
records the combined criterion and `validation_velocity_mse` records its velocity
component, not the combined number. No automatic lambda winner is selected:
weighted losses at different lambda are different objectives and cannot be
ranked directly against one another, especially with negative continuous NLL.
Held-out population scores used to compare lambdas
are tuning results, not an independent final test. Increasing lambda scales the
same NLL graph; the number of queued weights does not increase simultaneous
VRAM use. The 16 GB budget covers all four concurrent workers combined.

Only static syntax and metadata checks were performed while preparing this
follow-up. No training, evaluation or tests were run.

### Focused OTP-FM ST weight and learning-rate sweep

```bash
bash scripts/run_st_observed_nll_gpu7.sh --otpfm-tune --dry-run
bash scripts/run_st_observed_nll_gpu7.sh --otpfm-tune
```

This profile reuses the same controller, frozen teacher and observed-time NLL
recipe for **24 trials**: lambda `[.03,.1,.3,.5,1,1.5]` times learning rate
`[.0002,.0005,.001,.002]`. The base LR is .002 and the launcher applies factors
`[.1,.25,.5,1]`; .002 is retained as a reference. No teacher training, architecture,
batch-size, seed, time split, sampler or training-budget changes are introduced.
Each student trains for 20,000 steps with 256 latents, 32 time features and batch
64. Checkpoint selection uses combined validation velocity MSE + lambda*NLL;
the final evaluation preserves the ST W1 protocol and comparison images.

Outputs: `/data/lthung/flow2pc/distill/st-otpfm-observed-nll-lr-sweep-v1/`.
Four workers share physical GPU 7 under the existing combined 16 GB guard;
W&B project is `flow2pc` with local/offline fallback. This profile varies NLL
weight and learning rate only and does not automatically select a lambda by
comparing differently weighted objectives. Held-out U3 W1 remains a tuning
diagnostic rather than an untouched final-test claim. The profile flag must be
the first wrapper argument; normal controller overrides can follow it.

### Reevaluate the nine recoverable combined-loss minima

```bash
/data/nvidia/conda_envs/uffm/bin/python scripts/reevaluate_st_observed_nll.py --dry-run
/data/nvidia/conda_envs/uffm/bin/python scripts/reevaluate_st_observed_nll.py
```

This evaluation-only controller recomputes the minimum logged combined validation
loss for each completed v1 run, selects the nine minima whose actual weights
remain as `best.pt` or `last.pt`, and skips the 15 overwritten intermediate steps.
It does not train, copy/relabel checkpoints, or overwrite the old sweep results.
The exact checkpoint step, hashes, source logs and teacher/data binding are
verified; default evaluation callers retain the existing best-checkpoint guard.
Five retained files are `best.pt`; four are `last.pt`. The recovered students are
ALI-CFM lambda .003/.3 and OTP-FM lambda .003/.01/.03/.1/.5/1.5/3.

Evaluation uses the same saved ST population protocol: raw-coordinate W1,
512 samples, seed 2026, saved splits/preprocessing, original teacher/student ODE
solver, and direct-PC draws. It generates comparison overlays and logs them to
W&B `flow2pc` with the usual local/offline fallback. Outputs live under
`/data/lthung/flow2pc/evaluation/st-observed-nll-recovered-v1/`: combined
`summary.csv`, per-student `eval/comparison.png`, `eval/evaluation.json` and
`eval/trajectories.npz`, plus request/provenance, status and worker logs.
Four workers share physical GPU 7 under the same 16 GB budget guard. Completed
matching evaluations are skipped; partial outputs require a new output root.
The metadata preview imports no Torch, queries no GPU and writes no files.

## Historical initial-only pilot

Implemented software; the completed ST pilot shows improvement but does not
establish reliable direct-PC queries. See the [saved-result audit and optional
tail-recording commands](SOURCE_DENSITY_AUDIT.md). No runs were launched
while preparing the software. The teacher checkpoints and all PC/student-model files are
unchanged. This phase covers the ALI-CFM/OTP-FM distillation runner only;
MFM/MMFM retain their existing velocity-only objective.

## Objective

`mean((v_PC(x,t) - v_teacher(x,t))**2)
 + source_nll_weight * mean(-PC.log_prob(x0, t0)) / D`

Here `x0` comes exclusively from the earliest observed **training** population,
`t0` is its saved model-normalized time, and `D` is the state dimension. Both
terms use the teacher's saved input coordinates. The NLL does not refit
preprocessing, pair cells across times, sample the PC, or query the teacher.
NLL may be negative for continuous densities; it is not a probability or MSE.
Its absolute value depends on coordinate units, so compare lambdas within the
same teacher/data representation. Do not pool NLL values across representations.

`distillation.source_nll_weight` is optional and defaults mathematically to zero.
Omitting it preserves the old velocity-only binding and update path. Explicit
zero enables source-density validation for the ablation without computing a
training NLL. Positive values explicitly change the objective to
`teacher_velocity_MSE_plus_initial_NLL`; all objective settings enter the resume
binding. Changing lambda requires a fresh run directory.

Source batches have the existing training batch size and use their own seeded,
checkpointed RNG. They cannot consume the teacher-query RNG stream. The source
initializer, topology, optimizer, velocity queries and PC implementation remain
unchanged. There is no additional NLL at later observation times.

## Validation and selection

By default, source NLL is evaluated on a fixed subset of earliest-time **val** cells, with
at most `validation_batches * validation_batch_size` rows. There is no fallback
to train/test rows if that split is empty. The subset uses a separate fixed seed.
The initial score is saved before optimization in `source_density_initial.json`.
Subsequent scores are logged to the existing metrics/W&B stream.

The GOM/Beijing transport recipes explicitly set `source_nll_validation: false`
because their native protocol has no initial val rows. This omits only the
unavailable source-validation diagnostic; its values remain null. Training NLL,
the dataset split and velocity-based checkpoint selection are retained, with
no train/test fallback. See [the transport sweep](SOURCE_NLL_TRANSPORT.md).

`best.pt` still uses the existing dataset-specific validation **velocity MSE**.
Its source-validation NLL is also saved in the checkpoint and final status.
The pilot does not automatically choose lambda. Compare validation velocity
error and source-validation NLL first; final population metrics/coverage are
diagnostics, not a lambda-selection criterion. Initial NLL alone does not
guarantee correct later marginals or conditionals. A large weight can damage
velocity fit, and unconstrained Gaussian mixture likelihoods can exhibit
degenerate scales; inspect density and numerical diagnostics rather than
assuming that a decreasing training objective proves success.

## Eight-run ST comparison

Separate configs retain the selected teacher/student recipes:

- `configs/distill/alicfm/source_anchor/alicfm_st_hclt.yaml`
- `configs/distill/otpfm/source_anchor/otpfm_st_hclt.yaml`

The shared GPU queue runs lambda `{0, 0.01, 0.1, 1}` for each teacher: eight jobs,
one per GPU by default. The existing 20,000-step budgets, per-method learning
rates, architecture and samplers are retained. Intermediate population ODE
diagnostics are disabled in these pilot configs; source/velocity validation
remains active. End-of-run population evaluation and comparison images remain
enabled, including direct PC sampling and student/teacher ODE diagnostics.
Each run saves `best.pt`/`last.pt`; these are new training runs, not fine-tuning
the failed retained students. Teacher pretraining is never launched.

```bash
bash scripts/run_source_nll_pilot_8gpu.sh --dry-run
bash scripts/run_source_nll_pilot_8gpu.sh
```

Default output: `/data/lthung/flow2pc/distill/source-nll-pilot-v1/`.
The controller uses W&B project `flow2pc`, dataset/method/lambda-specific names,
the existing logging fallback and resource-aware queue. Use `--mode offline`
when needed. `--summarize-only` refreshes `summary.csv` without model inference.
The summary contains validation MSE, source-validation NLL at its selected step,
initial NLL, direct-PC population W1, ODE W1 and image/checkpoint paths. No
existing selected YAML, checkpoint or experiment export is overwritten.

## ST NLL and learning-rate refinement

The refinement keeps exactly the same objective and teacher query distributions:
teacher-query velocity MSE plus initial training-population NLL/D. PC-generated
states are not used for training. The proposed additional PC-state velocity-MSE
ablation has been removed from the runner, objective helpers, configuration
schema and launch recipes. Density/velocity consistency and tail-recording
tools remain evaluation-only diagnostics.

The existing pilot controller now accepts `--lr-factors`. Its default `[1]`
preserves the original eight pilot run identities, checkpoint bindings and
resume paths. The refinement wrapper uses a separate external output root:

```bash
bash scripts/run_source_nll_refinement_8gpu.sh --dry-run
bash scripts/run_source_nll_refinement_8gpu.sh
```

The second command launches training and final evaluation; it is provided for
the user to run. No training or evaluation was executed while preparing it.

| Axis | Values |
|---|---|
| Teachers | Existing frozen ALI-CFM ST and OTP-FM ST |
| Initial NLL weight | 0, 0.003, 0.01, 0.03, 0.1, 0.3, 1 |
| LR factor | 1, 1/3, 1/10 of each method's pilot learning rate |
| ALI-CFM learning rates | 0.003, 0.001, 0.0003 |
| OTP-FM learning rates | 0.002, approximately 0.000666667, 0.0002 |
| Budget | 20,000 steps, batch size 64, seed 0 |
| Student | Existing dense Gaussian HCLT, 256 latents, 32 Fourier features |
| Parallelism | GPUs 0,1,2,4,5,6,7, up to 7 workers, one worker per GPU; GPU 3 excluded |

This gives 21 runs per teacher and 42 total, including velocity-only controls
at all three learning rates. All models start from the same per-method
initialization/query seeds rather than fine-tuning a previous pilot student.
Only NLL weight and learning rate vary. No data representation, topology,
student implementation, teacher, sampler, clipping rule or selection criterion
is changed. The existing cosine schedule scales with the configured initial LR.

Outputs go to `/data/lthung/flow2pc/distill/source-nll-refinement-v1/`.
Generated run configs, `best.pt`/`last.pt`, final population reports, direct-PC
comparison images, and logs stay there. W&B project is `flow2pc`; names include
ST, teacher method, NLL weight, learning rate, seed and recipe signature.
The existing local/offline fallback and resource-aware GPU queue are reused.
The refinement wrapper explicitly defaults to the seven listed GPUs even if
the general pilot wrapper's `GPUS` environment setting includes GPU 3. Its
historical `_8gpu.sh` filename is retained for command compatibility. The
scheduler uses physical GPU indices and gives each worker its selected GPU
UUID as `CUDA_VISIBLE_DEVICES`, avoiding logical device-index ambiguity.
Run the same refinement command after interruption: completed runs are skipped
and incomplete runs with `last.pt` resume in place. Do not change the output
root, weights or learning-rate factors when continuing this grid.
`--summarize-only` refreshes CSV/status from saved artifacts without inference.
Do not use the original pilot wrapper for summarizing this larger grid:

```bash
bash scripts/run_source_nll_refinement_8gpu.sh --summarize-only
```

`best.pt` remains selected by the existing validation velocity MSE. `summary.csv`
includes that score, source validation NLL at the selected step, direct-PC W1
against data, direct-PC W1 against the teacher at held-out times, teacher W1
references, and checkpoint/media paths. Direct-PC distances are reporting
diagnostics; no script automatically chooses a lambda or changes experiment
presets from held-out W1. Inspect the per-teacher validation velocity/density
tradeoff first. Source NLL alone does not establish accurate later marginals,
conditionals or controlled tails. Later repeated-seed/large-sample checks for
finalists are separate work, not claimed by this single-seed sweep.

A focused follow-up now prepares eight new students and larger direct-PC
checks while reusing four completed seed-0 runs. See
[the repeated-seed confirmation protocol](SOURCE_NLL_CONFIRMATION.md).

## Density–velocity consistency gate

Run this separately on an existing checkpoint **before interpreting the NLL
pilot as a fix**:

```bash
PYTHONPATH=src /data/nvidia/conda_envs/uffm/bin/python \
  scripts/check_pc_density_consistency.py \
  --config configs/distill/alicfm/alicfm_st_hclt.yaml --dry-run

PYTHONPATH=src /data/nvidia/conda_envs/uffm/bin/python \
  scripts/check_pc_density_consistency.py \
  --config configs/distill/alicfm/alicfm_st_hclt.yaml --device cuda:0
```

Use the OTP-FM ST config for the other teacher or `--checkpoint /path/best.pt`
to inspect a pilot checkpoint with its matching teacher config. Dry-run reads
configuration/checkpoint identity only; it does not load models/data or query
GPUs. Running without dry-run **does evaluate the model**.

The diagnostic compares direct `q_t` samples with the student ODE started from
its own `q_0` samples. A separate independent direct/direct W1 records finite
Monte Carlo discrepancy. An additional empirical-source student ODE comparison
isolates the effect of changing the initial law. None are paired real-cell
trajectories. Source-validation NLL uses the saved input coordinates; W1 uses
raw feature coordinates. Outputs include CSV/JSON and a comparison figure under
`/data/lthung/flow2pc/diagnostics/pc-density-consistency-v1/`, with W&B publication
through the existing logger.

The direct/direct discrepancy is not a statistical acceptance threshold.
Increase sample size and tighten ODE tolerances if the consistency residual is
material. Agreement supports the density–velocity construction numerically;
it does not show that either distribution matches the teacher or observations.

The earlier E3 direct-query edits remain a separate, unvalidated work-in-progress.
This pilot uses the established population evaluator and does not depend on
those new E3 runners or the new direct-query adapter.

## Parallel consistency and velocity-support checks

After the source-NLL pilot completes, prepare four explicit diagnostic cases:
lambda zero and 0.1, each for ALI-CFM/OTP-FM. This is a diagnostic comparison,
not automatic selection using held-out performance.

```bash
bash scripts/run_pc_consistency_pilot_8gpu.sh --dry-run
bash scripts/run_pc_consistency_pilot_8gpu.sh
```

The existing resource-aware queue uses the available GPU pool 0–7, with at most
four concurrent workers and one worker per GPU. It launches **evaluation only**.
Checkpoint identity, sample/solver budgets and implementation hashes determine
each output path. Default root:
`/data/lthung/flow2pc/diagnostics/source-nll-pilot-v1/`.
W&B remains `flow2pc`, with checkpoint-specific dataset/method names.
The default per-batch NFE cap is 10,000 in this batch (the standalone checker
retains its configurable 50,000 default). Budget exhaustion is an explicit
numerical failure, not evidence that the density formula is wrong.

Each worker now evaluates teacher–student velocity errors separately on:

- direct PC samples at the selected time;
- student ODE states transported from its own PC initial distribution;
- student ODE states transported from empirical source training cells;
- teacher ODE states transported from the same empirical source cells;
- reserved observed-time `val` cells, where available.

All rollouts in this diagnostic start at the earliest time, without the ST
benchmark's preceding-observed-time resets. The teacher-trajectory populations
are therefore explicitly distinct from those benchmark metrics. Teacher
interpolant/OTP conditional samplers are not instantiated by this checker.
At held-out times, empty `val` populations are marked unavailable; the checker
does not substitute temporal test data. These diagnostics neither modify
teacher-query sampling nor update the student.

`velocity_support.csv` reports mean MSE, relative RMSE against teacher RMS
speed, and median/p90/p99/max per-state coordinate-RMS errors. No tails are
clipped, removed or reweighted. Velocity units are the saved input coordinates
per unit model-normalized time; W1 remains in raw state coordinates.
A zero teacher-speed denominator gives N/A relative error.

Failed numerical rollout phases are recorded in `numerical_errors.json` and
`results.json`; other available populations are still scored. A report with
such errors is **not** marked successful. Contract/programming errors propagate
as failed jobs. No failed bank is replaced with empirical-source particles.
The controller writes `summary.csv`, `_launcher/status.json` and per-worker logs.
It does not automatically retry or archive partial diagnostics.

Inspect both the density-consistency discrepancy and velocity support before
deciding on another training change. Poor velocity matching on PC-generated
states is consistent with a coverage/approximation problem; it is not proof of
its cause or authorization to change
the teacher-query distribution or train on PC samples.
