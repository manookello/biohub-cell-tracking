# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this directory is

A Kaggle **code-competition** workspace for *Biohub Cell Tracking During Development*.

> **Archived 2026-10-08 — the competition is over.** Bulk data (feature dumps, checkpoints,
> `archive.zip`) is on the GitHub Release `competition-archive`, not in git; see `ARCHIVE.md`.

> **Baseline changed again 2026-09-13 — `baselines/baseline-0947-harmonic-fusion.ipynb`
> (public LB 0.947) is the notebook to fork; see `baselines/README.md`.** Two facts govern every
> number since then: the pilkwang U-Net weights were trained on all 199 train films *including
> the 4 public-LB twins*, and the private test is a *third embryo*. Learned changes are judged by
> embryo-holdout folds (train `6bba` → eval `44b6`, and the reverse), never by train-film proxies
> or the public LB alone. The own-model work (division ranker, DeepCenter v2, U-Net recipe pair)
> lives in `build_divdump_notebook.py` / `division_features.py` / `eval_division_holdout.py` /
> `train_division_ranker.py`, `build_dctrain_notebook.py`, and `build_unetft_notebook.py`, each
> with a `test_*.py`. Those builders stage into `kaggle_push/<name>/` and are pushed with
> `kaggle kernels push -p kaggle_push/<name>` — not `push_to_kaggle.py`, which deletes
> `kaggle_push/` wholesale before staging.
>
> **Baseline changed 2026-08-30 — read `baselines/README.md` first.**
> `biohub-0-902-motion-division-calibration.ipynb` is no longer the reference. Two months of
> tuning that lineage topped out at **0.912**; a different public lineage scores **0.932–0.933**
> unmodified, and `baselines/baseline-0933-bidir30.ipynb` is now the notebook to fork.
> The gap is the **code**, not the config or the mounted datasets — a run of the old lineage
> with the winners' DeepCenter weights and preset still scored 0.912/0.910. Everything below
> about the 0.902 notebook and its builders still describes that older lineage accurately; it
> is now history rather than the working baseline.

It is a git repo (`manookello/biohub-cell-tracking`, private) and contains no installable
package — just the deliverables and their support artifact:

- `biohub-0-902-motion-division-calibration.ipynb` — the internet-off inference notebook that
  produced a 0.902 public LB score. This is the primary artifact; all orchestration and all
  graph post-processing live in its 13 cells.
- `archive.zip` — the "Biohub Tracking Support Pack V1" Kaggle dataset: `repo/` (inference +
  training source), `weights/unet_transformer/split_0/`, `source_scripts/` (training/packaging
  scripts run on a GPU box), `wheels/` (~330 MB of offline wheels), `ARTIFACT_MANIFEST.json`.
- `archive1.zip` — unrelated screenshots from other projects. Ignore it.

To inspect or edit the pipeline source you must extract `archive.zip` first; nothing in it is
checked out on disk. Extract without `wheels/` and `*.pth` unless you actually need them.

Every `biohub-*.ipynb` other than the baseline is **generated** by a `build_*.py` script and must
never be hand-edited — the change is lost on the next build. The builders all work the same way:
read the baseline notebook, patch or reassemble specific cells, refuse to emit anything whose
guards do not hold.

## Submitting

**Submit with `build_submission_notebook.py` (GPU). The cached-graph replay does NOT score.**

Two replay submissions came back `COMPLETE` with a **blank public score** — 55508523
(2026-08-14) and 55812973 (2026-08-27) — while every notebook that ran real inference scored
normally, including a control resubmitted 40 minutes after the first blank one (55509334 →
0.905). The replay produces a byte-valid `submission.csv` (correct header, all four stems,
node and edge rows); it is the *submission* that scores nothing, not the file. Root cause is
still unconfirmed; the leading suspect is that the replay mounts another kernel's output as
its input. Until that is understood, a submission must run inference.

This is cheap: inference over the four test videos is **~10–15 min** of GPU (the 0.902 run
took 9.62 min). The replay was an optimisation, not a necessity.

```
python build_submission_notebook.py --variant ilp_a0_d15 --assoc-mode fill
python push_to_kaggle.py --user <user> --notebook biohub-submit-ilp-a0-d15-fill.ipynb
```

Submitting is a **code competition**, so a raw CSV upload is rejected with a 400 after a
successful-looking 100% upload. The working form references the kernel and its version:
`kaggle competitions submit <comp> -k <owner/slug> -f submission.csv -v <version> -m "..."`.

The GPU cache still earns its keep for **measurement**. `build_cache_notebook.py` spends the
GPU once and writes `cache/pred/<variant>__thr_<t>/<stem>.geff` for all 28 videos, and from it:

- `build_sweep_notebook.py` → a free CPU kernel that replays `filter_output_graph` and scores
  it (`--sweep` picks the post-processing ladder, `--variant` a comma-separated list of cached
  inference variants; the first is the reference every delta is measured against, and it must
  have an entry in `REFERENCE_LB` or the offset gate grades it against the wrong numbers).
- `build_replay_notebook.py` → the same replay, now **measurement-only**. Verified 2026-08-14
  to produce byte-identical row counts to the GPU run that scored 0.907 — which is why it is
  still trustworthy for offline comparison, and why its blank score is a submission-path
  problem rather than a pipeline one.

Kaggle CPU sessions do not draw on the GPU quota. Cap: **2 concurrent batch sessions of any
kind**, CPU included — and separately a **2 concurrent batch GPU session** limit.

Tests: `test_notebooks.py` (compiles every generated notebook and checks that a cell only uses
names bound by an earlier cell) and `test_replay_notebook.py` (execs the staging cell out of the
generated notebook against a fake cache — 12 checks, including the provenance gate that refuses a
cache whose manifest overrides disagree with `build_cache_notebook.VARIANTS`).

## Two-part architecture

The split matters: **the notebook is not just a driver.** The model is frozen; the score came from
graph calibration in the notebook.

**Support pack `repo/` — learned model, produces `.geff` graphs.**

- `scripts/train_unet_transformer.py` (~1100 lines) is the center of gravity. It defines
  `UNetNodeTransformer`, the window dataset, the detection loss, and the greedy `detect_and_match`
  used at train time. `predict_unet_transformer.py` *imports the model class from it* — the two
  files are one unit, so a change to the model in the training script silently changes inference.
- `src/biohub_tracking/models/`: `TemporalUNet3D` (3D+T U-Net, `(B,T,C,Z,Y,X)`) produces per-frame
  feature maps; features are sampled at integer node coords, concatenated with sinusoidal
  positional embeddings, and fed to `SimpleNodeTransformer`, which cross-attends nodes at `t`
  against nodes at `t+1` to score edges. Gradients flow back through the integer indexing.
- `src/biohub_tracking/io.py`: `open_dataset` reads OME-NGFF zarr + `.geff` tracks and parses the
  voxel scale from `multiscales`; also isotropic resampling and `rescale_graph_to_original`.
- `src/biohub_tracking/metrics.py` / `division_metrics.py`: the competition metric.
  `score = adj_edge_jaccard + 0.1 * division_jaccard`, where `adj_edge_jaccard` penalises node
  over-production: `max(0, J * (1 - 0.1 * total_node_ratio))`. Adding nodes is not free.
- `scripts/dataspec.py`: resolves `DATASET_PATH` from `$BIOHUB_DATA_DIR` → Kaggle train mount →
  `./data/dense_channel`, and fixes the `predictions/`, `weights/`, `results/` layout.

**Notebook — graph calibration, produces `submission.csv`.**

Cells run in order and each depends on the previous:

1. Cell 5: sets ~25 `BIOHUB_*` environment variables — the preset.
2. Cell 6: reads every one of them into module-level constants. **Setting a `BIOHUB_*` var after
   this cell has no effect.** All tuning happens by editing Cell 5.
3. Cell 8: resolves the support-pack root, installs dependencies, copies `repo/` into
   `/kaggle/working/tracking_repo` and symlinks weights in.
4. Cell 10: text-patches `predict_unet_transformer.py` on disk to widen detection TTA, then shells
   out to it (`cwd=REPO_DIR`, `PYTHONPATH=src`) to write one `.geff` per test video.
5. Cell 12: loads each `.geff` and runs `filter_output_graph`, then streams rows to CSV.

`filter_output_graph` is the 0.902 result. Ordered stages, each gated by its own env vars and each
recording counters into a `stats` dict (~50 keys, written to `run_stats.csv`):
drop non-consecutive/long edges → `motion_relink_edges` (Hungarian assignment with a velocity term
and a learned-edge-probability bonus) → `close_single_frame_gaps` (may insert synthetic nodes,
refined to a local intensity centroid via `refine_synthetic_midpoint`) → `recover_strict_gap2` →
`add_safe_divisions_postlink` → prune isolated → `filter_short_track_components` →
`linefit_smooth_output_graph`. Every additive stage has a per-frame and global fraction cap.

## Coordinate contract

Shared by manifest, notebook, and repo — violating it is the most likely source of silent scoring
loss. Order is `(z, y, x)` in **original voxel** units; physical distances use
`VOXEL_SCALE_UM = (1.625, 0.40625, 0.40625)` µm/voxel. Every `*_UM` threshold is in microns and must
be converted through that scale, never applied to raw voxel deltas. Submission rows round to
non-negative ints only at write time.

`submission.csv` schema (asserted at the end of Cell 12):
`id,dataset,row_type,node_id,t,z,y,x,source_id,target_id`, with `row_type` ∈ {`node`,`edge`} and
unused fields set to `-1`.

## Commands

Extract the support pack for inspection (PowerShell, skipping wheels and checkpoints):

```powershell
Add-Type -AssemblyName System.IO.Compression.FileSystem
$z = [System.IO.Compression.ZipFile]::OpenRead("archive.zip")
foreach ($e in $z.Entries) {
  if ($e.FullName -like "wheels/*" -or $e.FullName -like "*.pth" -or -not $e.Name) { continue }
  $t = Join-Path $dest $e.FullName
  New-Item -ItemType Directory -Force (Split-Path $t -Parent) | Out-Null
  [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, $t, $true)
}
$z.Dispose()
```

From an extracted `repo/` (all commands need `PYTHONPATH=src`):

```bash
# Inference — writes predictions/{USER}/{method}/split_0/*.geff
python scripts/predict_unet_transformer.py --split 0 --use-ilp \
  --data-dir <test-dir> --splits <splits.json> \
  --weights weights/unet_transformer/split_0/edge_predictor_best.pth \
  --det-threshold 0.97 --unet-batch-size 4

# Training — writes weights/{method}/split_0/{edge_predictor_best.pth,config.json}
python scripts/train_unet_transformer.py --split 0 --epochs 50 \
  --unet-layers 32,64,128 --downsample 1,4,4 --window-size 2 --pool-kernel-um 5.0

# Evaluation — needs GT .geff next to the data; prints the competition score
python scripts/evaluate.py --split 0
```

Smoke-test the notebook locally without a full run: set `BIOHUB_SLICE=:1` (one video),
`BIOHUB_TEST_DIR` to a local zarr directory, and `BIOHUB_MODEL_ARTIFACTS` to the extracted pack.

There is no test suite, linter, or build step. Correctness checks are the assertions at the end of
Cell 12 (schema, dataset coverage, no dangling edges, no empty graph) and `run_stats.csv`.

## Non-obvious constraints

- **The Cell 10 TTA patch matches source text literally.** It searches for an exact `if cfg.det_tta:`
  block in `predict_unet_transformer.py`. Reformatting that block in the support pack makes the
  patch miss — the notebook only prints a warning and silently falls back to 4-way TTA.
- **`BIOHUB_GAP_CLOSE_MAX_GAP` is clamped to 1** inside `close_single_frame_gaps`
  (`effective_gap_max = min(GAP_CLOSE_MAX_GAP, 1)`), regardless of what Cell 5 sets. Two-frame
  repair belongs to the stricter `recover_strict_gap2` pass. This is deliberate: it stops a loose
  override from introducing non-consecutive edges. Do not "fix" it.
- **Never quote `zarr>=3.0.10,<4`** in Kaggle's dependency input; the helper treats quotes as
  literal text.
- Offline installs use `--no-index --no-deps` on purpose, so pip cannot replace Kaggle's
  numpy/scipy in a live kernel. `ensure_dependencies` loops up to 5 times, force-reinstalling
  `polars`/`zarr` when a runtime probe fails.
- The artifact resolver only accepts the slug in `BIOHUB_TARGET_ARTIFACT_SLUG`
  (default `biohub-tracking-support-pack-50ep-v1`, while `ARTIFACT_MANIFEST.json` in `archive.zip`
  names the 400ep snapshot). Set `BIOHUB_ALLOW_ARTIFACT_FALLBACK=1` for local debugging only.
- The DeepCenter / `full_frame_center` branch is dead in this preset: `weights/full_frame_center/`
  is absent from the pack, `BIOHUB_USE_DEEPCENTER_VETO=0`, and run diagnostics showed it gated zero
  nodes even when enabled. Its ~250 lines of loader and scoring code remain for compatibility.
  Treat it as inert unless deliberately re-enabling it.
- `source_scripts/*.sh` are GPU-box scripts and reference paths outside this pack (a sidecar
  `scripts/bootstrap_project_payload.sh`, `configs/cloud_50epoch.env`). They will not run here.
