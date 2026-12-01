# MFM pretraining

The Arch, Sphere, LiDAR, CITE-5/50/100, EB-PCA5 and MULTI-5/50/100 entry configs in
this folder use the original MFM training pipeline. Other configs directly in
this folder retain the shared snapshot pipeline. Their comments
identify the parameter YAMLs in the external MFM checkout that informed each
adaptation; these presets do not claim to reproduce the original experiments.

For native MFM pretraining on the existing raw files under `data/single_cell/`, use:

```bash
python scripts/mfm/run_mfm_data.py pretrain cite100
python scripts/mfm/run_mfm_data.py pretrain multi100
```

The entry configs are `mfm_{arch,sphere,lidar,cite5,cite50,cite100,eb_pca5,multi5,multi50,multi100}.yaml`;
each contains its native parameters directly under `model.params.native` and
follows the corresponding upstream OT-MFM settings, except for the tuned Arch
LAND gamma described below.
Training imports the bundled
MFM implementation under `flow2pc.pretrain.models.mfm._source`, not the
external checkout. The launcher leaves the input file untouched and reserves
a fresh run directory each time;
the native code trains separately for each configured `t_exclude` setting. This is not
the prepared-snapshot protocol, and the snapshot distillation configs
do not automatically select either native checkpoint.
MULTI-50, EB-PCA5 and Sphere use their matching upstream YAML values. Arch uses
LAND gamma 0.05, selected on its temporal holdout (the upstream value is 0.125),
so that holdout is not an independent test of this default. To train Arch with
seeds 42, 123 and 456 using available GPUs and offline W&B tracking:

```bash
WANDB_MODE=offline python scripts/mfm/train_mfm_three_seeds.py --profiles arch --seeds 42 123 456 --gpu auto
```

For one seed of each Multi dimension, scheduled concurrently on free GPUs:

```bash
python scripts/mfm/train_mfm_three_seeds.py --profiles multi5 multi50 multi100 --seeds 42 --gpu auto --min-free-gb 12
```

The scheduler can share a GPU when its free memory meets the threshold. It
serializes starts with the shared GPU launch lock and waits until the new job's
CUDA context is visible and has warmed up before another start on that GPU.
`--workers-per-gpu 0` removes the per-launcher job limit; `--require-idle`
instead requires no visible compute processes. The threshold is checked at
launch and cannot guarantee against later memory growth.

For Knot tuning on the saved seed-42 snapshot (120 times, 10 points per time):

```bash
python scripts/mfm/tune_mfm_knot.py --gpus auto
```

The six trials share that snapshot and use the existing 9/1 train/validation
split. The effective batch size and validation rollout population are both one.
The reported validation W1 selects the configuration; it is not an independent
test. Results go to a new timestamped directory under `outputs/pretrain/mfm/knot_tuning`.
The scheduler shares GPUs when free memory permits, with no fixed worker limit
unless `--workers-per-gpu` is set. The older 240-point runs remain separate.
Knot tuning requires at least 2 GiB free per GPU by default; use
`--min-free-gb` to choose another threshold.

The launcher creates a new timestamped output directory and saves each seed's
entry and native config. Add `--dry-run` to inspect the job plan.
EB reads the existing `data/single_cell/ebdata_v3.h5ad` without modifying it.
Arch and Sphere use the original seeded generators in the upstream loader; the
cached arrays under `data/arch` and `data/sphere` remain untouched. LiDAR uses
the source trainer and its original `rainier2-thin.las` input, copied from the
upstream repo into `data/lidar/` (SHA-256 recorded by its source manifest).

Native CITE and Multi 5/50/100 entry configs use the original MFM preprocessing:
5D uses StandardScaler fitted on all four marginals; 50D/100D use the original
PCA coordinates. Native Euler evaluation uses the complete preceding and
held-out populations. Historical CITE and Multi runs using `ali_all_minmax`
retain their saved preprocessing metadata; their checkpoints require that
transform. Snapshot checkpoints are unaffected.

For example:

```bash
python main.py --config configs/pretrain/mfm/mfm_cite5.yaml --validate-only
```

Profiles without a matching upstream source recipe use the snapshot backend in
their top-level `mfm_*.yaml` config; the trainer does not silently switch
backends. Native parameters are embedded in the native entry configs. At launch,
the native trainer saves them to `native_config.yaml` inside the run directory.

The former ST `t2` recipe is the `st` snapshot recipe with a different temporal
holdout. Reproduce its settings with `mfm_st.yaml` and these overrides:
`data.root=data/ali_protocol_st_holdout_t4/st/seed42`,
`data.params.st_heldout_index=2`, `model.params.native.sigma=0.1`,
`training.patience_geopath=20`, `training.patience_flow=20`, and
`output.dir=outputs/pretrain/mfm/st_t2/default`. Use a fresh output directory
for each run. The default ST recipe keeps holdout index 1 and sigma 0.01.
After training, temporal holdouts are evaluated from the selected teacher pair
and written to `eval/test_emd.json`; `eval/status.json` records whether
evaluation completed. An evaluation error leaves the trained teacher pair
available. This uses a 100-step Euler rollout from
the full preceding observed marginal and exact uniform-mass Euclidean W1
against the full held-out marginal. The rollout is batched, but OT uses every
point in both populations. The report records the counts
and provenance, plus initial-marginal baselines and distances in original
coordinates (`test_EMD_raw`). Its normalized values are not directly comparable
to runs with different dimensions or preprocessing.
For `arch`, evaluation also writes `arch_trajs.png`. For `sphere`, it writes
`sphere_trajs.png` and three additional views and records
`mean_distance_from_sphere`. For `lidar`, it writes `lidar_interpolant.png` in
the original scene coordinates; LiDAR has no temporal holdout or `test_EMD`.
When W&B tracking is enabled, the post-train step resumes the teacher's run
and logs these metrics and images. `eval/wandb_status.json` records upload
success or failure separately from teacher and local evaluation status.
To backfill already completed snapshot runs without retraining:

```bash
python scripts/evaluate_mfm_test_emd.py --all --device cpu
```

Add `--wandb` to append backfilled diagnostics to the existing tracked runs.

Supported native pretraining writes to a new
`outputs/pretrain/mfm/<dataset>/run-<timestamp>-<id>/`
directory on each invocation. Set
`--run-name <name>` in the launcher (or override `output.dir` with a non-default
path in `main.py`) to choose a specific run directory; an existing directory
is never reused. Automatic `both` is unavailable because native checkpoints
do not use the snapshot checkpoint-pair format.
Their corresponding students are `configs/distill/mfm/mfm_<dataset>_<student>.yaml`.

The matching source recipes are `arch/ot-mfm.yaml`, `lidar/mfm.yaml`,
`sphere/mfm.yaml`, and `single_cell/{5dims,50dims,100dims}/ot-mfm_{cite,multi}.yaml`
in `../pretrain/metric-flow-matching/configs`. `mfm_eb_pca5.yaml` uses
`single_cell/5dims/ot-mfm_eb.yaml` as its parameter source.

The archived snapshot backend supports one LAND `gamma_current` per run. Thus the CITE-5
and MULTI-5 presets use the first source gamma (0.125), rather than the source's
per-holdout gamma list. The CITE/MULTI 50/100-dimensional presets use the
source RBF metric with its `n_centers: 150`, `kappa: 1.5`, `rho: -2.75`,
`metric_epochs: 200`, and `alpha_metric: 1.0`. Their snapshot data protocol
still differs from the original experiment protocol.

Cell tracking uses `mfm_cell_tracking.yaml` and the prepared ALI10 snapshot at
`data/cell_tracking_ali10/cell_tracking/seed42`. It binds the exact ten saved
ALI teacher indices per frame and samples with replacement to form batches of
128. The snapshot's mean/std is fitted on those 1,150 training points; it is
not ALI's all-frame min/max transform. If the snapshot is absent, prepare it
with `scripts/mfm/prepare_cell_tracking_ali_subset.py --ali-manifest <manifest>`;
the original snapshot, mask stack and recorded ALI manifest are required.

```bash
python main.py --config configs/pretrain/mfm/mfm_cell_tracking.yaml
```

Post-training MFM evaluation writes `eval/cell_tracking_full_mask.json`, a
six-frame microscopy overlay and a centroid plot. It rolls out the full initial
mask with Euler, scores full masks at indices `[0,24,49,74,99,114]`, and
averages W1 over the five noninitial frames. These are observed-time diagnostics,
not temporal-test scores. Existing tuning reports on validation rows remain
separate. Old checkpoint source-provenance checks still apply.
The three-seed launcher rejects cell tracking until corresponding recorded
ten-point snapshots and their seed protocol are explicitly configured.

For the existing six-trial cell-tracking sweep, use:

```bash
python scripts/mfm/tune_mfm_cell_tracking.py --gpus auto --min-free-gb 12
```

The launcher schedules at most one trial per GPU, waits for GPUs without visible
compute processes and uses the shared MFM GPU locks. Use `--gpus 0,1` to restrict
the physical GPUs; `--allow-busy-gpus` opts into sharing a GPU when it has enough
free memory. This is a snapshot-based availability check, not a reservation
against unrelated processes. `--dry-run` prints the planned trials without
training. Each sweep gets a fresh directory, and W&B uses group
`cell_tracking-mfm`. The six configurations are one training seed, not six
independent seeds. Trials remain ranked by mean W1 on observed validation rows;
the summary also reports the distinct six-frame full-mask W1, and a failed or
missing full-mask report marks the trial failed.
