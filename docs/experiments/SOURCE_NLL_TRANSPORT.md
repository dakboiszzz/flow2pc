# Small GOM/Beijing source-NLL student sweep

## Observed-time NLL expansion with knot (2026-12-01)

`bash scripts/run_observed_nll_knot_transport_gpu7.sh` uses one shared queue for
**128 fresh runs**, four times the preceding 32-run overnight batch. Add
`--dry-run` for metadata inspection only. It never retrains teachers.

| Dataset | Teachers | Density weights | LR factors | Time features | Runs |
|---|---|---|---|---|---:|
| Knot | ALI-CFM, OTP-FM | .1, .5, 1.5, 5 | .1, .25, .5, 1 | 32, 128 | 64 |
| GOM | ALI-CFM, OTP-FM | .1, .5, 1.5, 5 | .1, .25, .5, 1 | Existing recipe | 32 |
| Beijing | ALI-CFM, OTP-FM | .1, .5, 1.5, 5 | .1, .25, .5, 1 | Existing recipe | 32 |

All runs use 20,000 steps, twice the preceding first-pass budget, seed 0 and
batch size 64. LR factors multiply the existing recipe (ALI knot/GOM .003,
ALI Beijing .002, OTP knot .003, OTP GOM/Beijing .001). The first block starts
with lambda 1.5 and LR factor .25, covering both methods and all three datasets.
The time-feature axis changes only knot's existing HCLT config parameter; no PC
model code, time-basis mathematics, sampler or teacher is changed. Knot retains
1,024 independent points at each original time and the `+1` middle-branch lift.
This is a tuning hypothesis for its unstable direct-sample tails, not a proven
fix. No clipping or post-hoc sample rejection is introduced.

The training objective is velocity MSE plus weighted **observed-time** real-data
NLL per coordinate. Temporal holdouts never contribute to the NLL gradient.
Knot selects `best.pt` by the combined loss on its existing reserved row
validation. GOM/Beijing have no reserved observed-time validation rows: at the
user's explicit choice, the new `observed_nll_validation_scope: heldout_times`
scores NLL on their same held-out-time `test` populations already used for
velocity selection. Its combined validation objective selects checkpoints.
No split is invented and no held-out population enters density training. This
is **retrospective test-population reuse for selection**, not an untouched-test
result. The binding records training and validation times/splits separately.
Omitting the scope option preserves the previous reserved-row behavior.
The new transport YAMLs are in `configs/distill/<method>/observed_density/`.

One queue uses physical **GPU 7 only**, eight workers and a combined **16 decimal
GB** budget. Each worker has a 1 GB Torch allocator ceiling; 8 GB is reserved for
non-Torch overhead. Existing 1–4-worker ceilings are unchanged. The controller
continues to monitor its own process VRAM and stop its workers at the budget;
this is software enforcement, not hardware isolation. The per-user admission
lock prevents another budgeted queue from sharing that allowance. Actual
throughput and peak memory for eight workers have not been measured.

The intended runtime is about six hours, **not a guaranteed deadline**. The grid
is four times larger and each run twice as long, with different low-dimensional
datasets and more workers, so the old runtime cannot be scaled exactly. No
six-hour kill is installed. Rerunning the same command resumes partial runs
and skips completed matching runs. To give larger per-worker allocator limits
without changing any training recipe, append
`--workers-per-gpu 4 --max-parallel 4` (2.5 GB each).

Final native benchmark settings and teacher/student comparison plots remain
enabled: GOM/Beijing report W2 separately from W1; knot reports W1. Inherited
shared-ODE transport diagnostics are not relabeled as native paper inference.
Knot's final historical comparison still has ten reference points per time,
not the separate 1,024-point analytic evaluation. E3 is not automatically run or
used to select lambda. Differently weighted combined losses are not ranked
against one another.

W&B project is `flow2pc`, offline by default while authentication is unavailable;
set `WANDB_MODE=online` to retry online logging. All runs, images and aggregate
`summary.csv` are under
`/data/lthung/flow2pc/distill/observed-nll-knot-transport-tune-v1/`. Override
`KNOT_TRANSPORT_NLL_OUTPUT_ROOT` for a distinct batch. No training, evaluation or
tests were executed when preparing this expansion.

## Historical initial-time-only sweep

This prepares 40 new students from the current frozen ALI-CFM and OTP-FM
transport recipes. No teachers are trained, and no student/PC model files,
teacher-query samplers, data representations or dataset splits are changed.
Training/evaluation/tests were not launched while preparing these scripts.

## Grid

Two datasets times two teacher methods times five initial NLL weights
`[0, 0.003, 0.01, 0.03, 0.1]` times two LR factors `[0.5, 1]` gives ten runs
per teacher/dataset pair, 40 total. The objective is the existing
`teacher-query velocity MSE + lambda * initial-time train NLL / dimension`.
No training on PC-generated states, later-time NLL or additional loss is added.

| Teacher | Dataset | Latents / Fourier features | Learning rates | Steps |
|---|---|---:|---|---:|
| ALI-CFM | GOM | 96 / 128 | .0015, .003 | 20,000 |
| ALI-CFM | Beijing | 192 / 128 | .001, .002 | 20,000 |
| OTP-FM | GOM | 128 / 32 | .0005, .001 | 20,000 |
| OTP-FM | Beijing | 128 / 32 | .0005, .001 | 20,000 |

Batch size remains 64 and training seed remains 0. The zero-weight controls
use the same per-pair initialization and teacher-query seeds. New source-anchor
YAMLs are under `configs/distill/{alicfm,otpfm}/source_anchor/`, named
`<method>_{gom,beijing}_hclt.yaml`. They retain the exact teacher paths,
architectures, samplers, training budget and final evaluation mapping from
the ordinary transport presets (OTP-FM uses the `_w2` presets).

## Preserve native data splits and source-NLL semantics

The prepared transport populations have all cells at observed times for
training, all cells at designated temporal holdouts for testing, and **no
separate initial-time validation cells**. The NLL trainer previously required
initial train and val rows even though source NLL does not select checkpoints;
these recipes would have failed immediately.

An explicit `distillation.source_nll_validation: false` disables only that
unavailable diagnostic. Initial training rows still provide the positive-weight
NLL term. No rows are removed from training, no held-out time is used for NLL,
and training NLL is never labeled validation NLL. Initial source-validation NLL
and source-validation NLL at the selected checkpoint are null, with the reason
recorded in `source_density_initial.json` and the checkpoint protocol. Training
NLL remains logged for positive weights. Omitting the new option preserves
the existing reserved-source validation behavior and failure on an empty split.

Checkpoint selection retains the current recipes' **held-out-time velocity
validation score**. The shared runner records its exact normalization and
populations. This uses teacher-velocity comparisons at the temporal holdouts;
consequently later E3 evaluation on those same populations is retrospective,
not an untouched-test claim. The source-NLL setting does not change this
existing student selection protocol.

The summary does not automatically select lambda from population W2 or E3
calibration. Keep velocity quality and direct-PC density/sample quality visible
when inspecting the completed candidates. These are single-seed tuning runs,
not replicated statistical results.

## Evaluation, logging and outputs

Intermediate population ODE diagnostics are disabled to avoid running them at
every velocity-validation step. Final teacher/student ODE and direct-PC
evaluation and comparison images remain enabled, using each current preset's
sample budgets, coordinate transformations and solver settings.

The shared transport benchmark reports **raw-coordinate W2** separately from
W1. The sweep summary includes teacher ODE, student ODE and direct-PC held-out
and mean W2 columns, plus their benchmark protocol/report paths. These final
shared ODE diagnostics score the configured target times; they do not become
the paper's native OTP finite-interval sampler or GOM nearby-time-minimum
evaluation. No native parity claim follows from a shared-ODE W2 number.
See [the transport protocols](../DATASET_TRAINING_EVALUATION.md#73-w2-reporting-native-inference-and-time-matching).

GOM has 111 cells per population; the inherited evaluation cannot manufacture
more independent real reference observations. Beijing models a single PM2.5
variable. Future E3.1 can use both datasets, while same-time missing-coordinate
E3.2 requires GOM's two coordinates.

W&B project is `flow2pc`, with existing offline/local fallback. Run names include
dataset, teacher, NLL weight, LR, seed and configuration signature. Outputs are
external, under `/data/lthung/flow2pc/distill/source-nll-transport-v1/`:

- `summary.csv` and `_launcher/status.json` report the whole grid.
- `_launcher/logs/<run>.log` contains per-worker logs.
- `<method>/<dataset>/<run>/` contains resolved YAML, manifests, best/last
  checkpoints, local/W&B logs, final `eval/population/evaluation.json` and images.

## Commands

```bash
# Metadata only: no Torch/model loading, GPU queries, output writes or workers.
bash scripts/run_source_nll_transport_7gpu.sh --dry-run

# Launch training and final evaluation; supplied for the user to run.
bash scripts/run_source_nll_transport_7gpu.sh

# Live run progress (after launch).
tail -f /data/lthung/flow2pc/distill/source-nll-transport-v1/_launcher/logs/<run>.log
```

The wrapper reuses the existing source-NLL controller and shared GPU queue.
GPUs **0,1,2,4,5,6,7** run up to seven jobs, one per GPU. GPU 3 is rejected,
including through `--gpus`. Memory/disk admission and resume are retained.
Rerun the identical command after interruption to skip completed jobs and
resume compatible checkpoints. Override `SOURCE_NLL_OUTPUT_ROOT`, `GPUS`,
`MAX_PARALLEL`, `WANDB_MODE`, or the controller's CLI arguments when needed.

## Frozen-student E3.1/E3.2 follow-up

Six evaluation-only presets are under
`configs/experiments/<e3_1|e3_2>/<alicfm|otpfm>/source_nll_transport/`.
E3.1 covers Beijing and GOM; E3.2 covers GOM in both coordinate directions.
Beijing has one PM2.5 coordinate and cannot support this same-time
missing-coordinate E3.2 task. No empty or artificial Beijing conditional task
is substituted.

The four candidates below were explicitly chosen as the lowest saved held-out
direct-PC W2 in each completed ten-run cohort. Each YAML pins its exact
`best.pt` and the same frozen teacher used for distillation:

| Teacher | Dataset | NLL weight | LR | Saved best step | Direct-PC held-out W2 |
|---|---|---:|---:|---:|---:|
| ALI-CFM | Beijing | .1 | .002 | 15,000 | 16.93799 |
| OTP-FM | Beijing | .1 | .001 | 14,000 | 58.87557 |
| ALI-CFM | GOM | .03 | .0015 | 7,000 | .44980 |
| OTP-FM | GOM | .03 | .001 | 2,000 | .76675 |

This is an exploratory, retrospective choice using the held-out W2 diagnostics,
not a validation-only winner or an independent test. Within every student run,
`best.pt` was selected by the existing velocity-validation criterion. The E3
selection metric is used only to validate the single launch-pinned candidate;
the controller does not search the full sweep again. Existing poor GOM/OTP
Beijing direct-PC fidelity is retained as evidence, not filtered or repaired.

Both experiments score all four held-out times: Beijing `[2,5,8,11]`, GOM
`[1,3,5,7]`. Teacher ODE banks start at the empirical initial population and
use the saved time map. E3 queries are evaluated at those exact times; no
nearby-time minimization is applied to calibration. Native W2 reports remain
unchanged and are separate from these query metrics.

E3.1 uses full-state HDRs (1D Beijing, joint 2D GOM), exact circuit densities
and direct PC draws. Teacher densities use KDEs of ODE banks, with model-scale
bandwidth search `[.25,.5,1,2,4]`. E3.2 observes x and predicts y, then observes
y and predicts x. Student conditioning/density/sampling use the circuit
directly. The teacher uses its normalized conditional KDE with predeclared
bandwidths `.05,.1,.2`; `.1` is primary. Scores include HDR-ECE, 90% coverage,
Energy Score, and the conditional runner's CRPS/interval diagnostics. All
coordinates are standardized using observed-time training rows for E3 scoring;
no new teacher preprocessing is fitted.

Pilot budgets: one MC seed, 2,048 fit/threshold particles, 512 tuning particles,
256 Energy Score particles, and 256 draws per conditional bank. Each held-out
population supplies at most 128 real cells: all 111 for GOM and a fixed subset
of 128 for Beijing. GOM teacher banks remain resamples of only 111 source rows;
2,048 particles do not provide 2,048 distinct observed initial cells. Inspect
teacher bandwidth/support diagnostics before interpreting calibration. Source
IDs are reused across bank roles, while model draws use separate role streams.
No trajectories are assigned to unpaired observations, and repeated times or
conditioning directions do not create independent test replicates.

```bash
# Check metadata and checkpoint eligibility only.
bash scripts/run_e3_transport_source_nll_7gpu.sh --dry-run

# Six frozen-checkpoint evaluations, concurrent experiment queues.
bash scripts/run_e3_transport_source_nll_7gpu.sh

# Optional: only one experiment.
bash scripts/run_e3_transport_source_nll_7gpu.sh --phase e3_1
bash scripts/run_e3_transport_source_nll_7gpu.sh --phase e3_2
```

Default GPU pools are E3.1 `0,1,2,4` and E3.2 `5,6,7`, one worker per GPU;
six jobs can run simultaneously. GPU 3 is excluded. The shared queue requires
two GPUs per controller, so the combined mode requires at least four selected
GPUs. W&B project is `flow2pc` with existing offline/local fallback. Outputs,
combined CSVs, audits and comparison images go to
`/data/lthung/flow2pc/experiments/transport-source-nll-v1/<experiment>/<method>/<dataset>/`;
each experiment's aggregate CSVs are one level above the method folders.
Controller logs are `<output-root>/_launcher/e3_1.log` and `e3_2.log`.

Use `TRANSPORT_E3_OUTPUT_ROOT` or `--output-root` to change the root. Compatible
completed runs are skipped; changed implementation/settings require a fresh
root. These commands are supplied for the user to execute. No training,
evaluation or numerical tests were launched while preparing this follow-up.
