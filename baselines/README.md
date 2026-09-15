# Baselines

## Current: `baseline-0947-harmonic-fusion.ipynb` (from 2026-09-13)

A byte-identical pull of `amosokello451/biohub-harmonic-fusion-5d90b1` v1, which
scored **0.947** on the public LB (submission 56182589, 2026-09-12). It is a fork of
`flexonafft/biohub-harmonic-fusion` and mounts the same three pilkwang datasets as
every public 0.933-0.948 kernel. 12 code cells, sha256
`c08dda4a20b2164a5ce64c36c71f3ad740e572edc4bbaf083ce9b9ef0b4e18be`. The own-dataset
builders (`build_dctrain_notebook.py`, `build_divdump_notebook.py`,
`build_unetft_notebook.py`) pin that hash and refuse to build if it changes.

Two facts to read before trusting any number measured with it:

- The U-Net weights it runs were trained on all 199 train films, including the 4
  public-LB twins. Any score on a train film, and the public LB itself, measures a
  model that has seen the data.
- The private test is a third embryo. Judge learned changes by embryo-holdout
  folds (train on `6bba`, evaluate on `44b6`, and the reverse).

## Previous: the 0.933 lineage (from 2026-08-30)

**These replace `biohub-0-902-motion-division-calibration.ipynb` as the reference.**
Do not start new work from the 0.902 notebook.

## Why the switch

Measured on the public leaderboard, same day, same account:

| Submission | Pipeline | Public LB |
|---|---|---|
| 55899113 `.933_biohub_bidir30` | this lineage | **0.933** |
| 55884632 `Biohub - Track Your Cells Development` | this lineage | **0.932** |
| 55885915 `biohub-submit-dual-seed-dc` | 0.902 lineage + DeepCenter | 0.912 |
| 55885917 `biohub-submit-dual-seed-dc-harmonic` | 0.902 lineage + DeepCenter + preset | 0.910 |
| 55525940 `dual_seed` (2026-08-15) | 0.902 lineage | 0.912 |

Two months of tuning the 0.902 lineage produced 0.912. Running this lineage
unmodified produces 0.932-0.933. **The gap is the code, not the configuration
and not the mounted datasets** -- our `dual-seed-dc` run mounted the same
DeepCenter weights the winners use and still scored 0.912.

## The two files

Both are the *same* pipeline (69 top-level defs each, 21 of which the 0.902
notebook does not have). They differ only in configuration.

- `baseline-0933-bidir30.ipynb` -- **the primary baseline.** 10 cells.
  Mounts three datasets: `biohub-deepcenter-unet3d-center-prior-v1`,
  `biohub-temporal-unet3d-seed314159-v1`, `biohub-tracking-support-pack-50ep-v1`.
- `baseline-0932-harmonic.ipynb` -- 22 cells, preset
  `harmonic_0935_breakthrough_gap2_rescue_v1`. Mounts six datasets, but two of
  them (`muhanqiu/biohub-ft-weights-v1`, `xiaoleilian/biohub-unet3d-weights`)
  are referenced **zero times** in its own source, and the sixth is banner
  images. Its real input set is the same three as the 0.933.

## The 12 settings that separate them

The 0.933 config, against the 0.932:

| knob | 0.932 | 0.933 |
|---|---|---|
| `DET_THRESHOLD` | 0.96875 | **0.965** |
| `ILP_DISAPPEARANCE_WEIGHT` | 1.5 | **2** |
| `ILP_DIVISION_WEIGHT` | 1.0 | **1.2** |
| `SAFE_DIV_MAX_UM` | 8.0 | **7.0** |
| `SAFE_DIV_SISTER_MAX_UM` | 11.0 | **12.0** |
| `DEEPCENTER_CHECKPOINT` | `best.pt` | **`checkpoint_last.pt`** |
| `DEEPCENTER_EXPECTED_EPOCH` | 2 | **500** |
| `DEEPCENTER_SAFE_DIV_VETO` | 1 | **0** |
| `MOTION_RELINK_MOMENTUM_WEIGHT` | 0.35 | unset |
| `SAFE_DIV_DIVERGE_UM` | 2.25 | unset |
| `SAFE_DIV_MIN_DAUGHTER_LEN` | 2 | unset |
| `SHORT_TRACK_RESCUE_TRIGGER_REMOVED_FRAC` | 0.10 | unset |

Worth noting the winner turns the DeepCenter *division* veto **off** and uses
the last checkpoint rather than the best one. That is the opposite of what the
0.932 does, and it is the better score.

## Mechanisms the 0.902 lineage cannot execute

These are set by both winners and read by neither of our cells, which is why
copying their preset onto our notebook gained nothing:

- `BIDIRECTIONAL_EDGE_WEIGHT=0.30` + `BIDIRECTIONAL_FUSION_MODE=harmonic_probability`
  (our bidir patch reads a *different* name, `BIOHUB_BIDIRECTIONAL_WEIGHT`, and
  only ever tested 0.20, which scored 0.905)
- `GAP_DENSITY_ADAPTIVE` + `GAP_DENSITY_{GAIN,NEIGHBORS,REFERENCE_UM,MAX_STEP_DELTA_UM}`
  -- density-adaptive gap closing, the per-volume adaptation the dataset
  analysis called for (per-volume `disp_p99` spans 8.4x)
- `SECONDARY_DETECTION_WEIGHT=0.80` -- our `dual_seed` uses 0.475
- `DUAL_SEED_MIN_CANDIDATE_RETENTION=0.90`

## How to work from here

Fork `baseline-0933-bidir30.ipynb`, change **one** thing, push as a new kernel
version, submit. The 12-row table above is a ready-made ablation ladder: each
row is a single-knob experiment against a 0.933 reference.

The 0.902 builders (`build_submission_notebook.py`, `build_cache_notebook.py`,
the sweep and replay harness) target the old lineage and do **not** apply here.
Reusing them means re-pointing them at this baseline first.
