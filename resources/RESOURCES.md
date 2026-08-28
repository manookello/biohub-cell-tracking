# Resources index

Gathered 2026-08-27. Everything here is code, statistics or documentation — **no competition
imagery**. Total ~11 MB. Nothing in this directory is on the pipeline's import path; it is
reference material, not a dependency.

Re-pull with the commands in each section. Kaggle CLI auth comes from `KAGGLE_API_TOKEN`.

---

## Competitive position (read this first)

From `packs/biohub-local-cv-pack/public_leaderboard_2026-08-20.csv` — a full 2,580-team
snapshot. This is the context every other decision should be made against:

| | score | rank of 2580 |
|---|---|---|
| Leader (Soheil Ayati) | 0.957 | 1 |
| Bronze line (2026-08-20) | 0.917 displayed | 258 |
| **Our best submitted** (`dual_seed`, 2026-08-15) | **0.912** | **~740** |
| **Our `fill` result, projected** (offline 0.9208 + 0.0108 offset) | **~0.9316** | **~35** |

Two things the pack's README makes explicit and we had not accounted for:

- **~243 teams share a displayed 0.915 from a single fork lineage** (ranks 332–574), all
  *below* the bronze line. "A rank inside that block is a queue position, not a result."
- **Kaggle displays 3 decimals but ranks on full precision**, so tied displays are not ties.

`leaderboard_timeline.csv` shows a frozen entry sliding **rank 360 → 531 in one day** on an
unchanged score. Standing still is losing ground.

---

## packs/ — community validation packs

### `packs/biohub-local-cv-pack` (dariushafshar, CC0)
`kaggle datasets download dariushafshar/biohub-local-cv-pack -p resources\packs\biohub-local-cv-pack --unzip`

**The most consequential thing gathered, because it disputes our validation design.**

- `folds_prefix_holdout.csv` — 195 volumes (= our 199 census rows minus the 4 public twins,
  which are excluded outright). **Prefix holdout**: fold A tunes on `6bba` (126) and
  evaluates on `44b6` (69); fold B reverses.
- `gt_per_volume_stats.csv` — per-volume GT stats *including frame-to-frame displacement
  percentiles* (`disp_med/p95/p99/max`, anisotropy-scaled). The README recommends
  **`disp_p99` for gating radii** — directly relevant to our `MOTION_RELINK_*_UM` gates,
  which are currently hand-set constants (6.0 / 10.0 µm) rather than derived per volume.
- `fork162_per_volume_run_stats.csv` — 77-column telemetry from a 0.915-class fork across the
  same 195 volumes. A calibration reference for what a competitive pipeline emits per volume.
- `public_leaderboard_2026-08-20.csv`, `leaderboard_timeline.csv` — see above.
- `score.py`, `eval_setup.py`, `control.py`, `build_pack.py` — their local harness.
  `control.py` re-scores an unchanged reference beside each candidate and **requires control
  drift of exactly 0.000000 before believing a delta** — a discipline our sweep does not have.

**How it conflicts with `validation_sets.py`** (checked, not assumed):

- Their 195-volume file contains **none** of our four tier-A stems — the twins are excluded
  from evaluation entirely, on the grounds that the public LB "rewards memorization".
  Our tier A *is* those four volumes.
- All 24 of our tier-B volumes appear in their file, but as **tune** volumes: 16 under fold A,
  8 under fold B. Our tier B mixes both prefixes, so it is a held-out set under neither fold.
- We use tier B for *selection* (the ship rule is "improve both tiers"), which makes it
  tuning data. **We therefore have no genuinely held-out estimate at all.** Every number in
  this project is selection data measured on volumes chosen for their weight.

Their reference points, measured on this harness: an honest from-scratch lane at CV 0.548526
scored 0.595 public; confirmed-on-both-folds deltas included budget-plus-pruning (+0.048
fold A, +0.087 fold B) and **sub-voxel refinement (+0.0075 CV)**. That last one is worth
flagging: we dismissed sub-voxel refinement twice on tier-A evidence.

### `packs/biohub-local-scoring-support-pack` (busyaprime)
`kaggle datasets download busyaprime/biohub-local-scoring-support-pack -p resources\packs\biohub-local-scoring-support-pack --unzip`

`local_score.py`, `make_stats.py`, `dataset_stats.csv`, `metric_cheatsheet.md`, and a vendored
`tracking_cellmot/`. **Do not score against its metric copy**: its `metrics.py` is 16,294
bytes against upstream's 19,602 — a different, older revision. Use it for the cheatsheet and
the harness shape only.

---

## upstream/ — the organisers' repository

`kaggle-cell-tracking-competition-main/`, fetched as a zip from
`https://codeload.github.com/royerlab/kaggle-cell-tracking-competition/zip/refs/heads/main`
(no `git` on this machine).

**Verified 2026-08-27:** `src/tracking_cellmot/metrics.py` and `division_metrics.py` are
**byte-identical (SHA256) to our vendored `official_metrics.py` / `official_division_metrics.py`**.
Our offline numbers are graded against the current official metric. This is the check
`test_notebooks.py::test_official_metric` enforces; it now has a local source of truth
instead of a raw GitHub URL in an error string.

Note the package is `tracking_cellmot` upstream but `biohub_tracking` inside the support
pack — same code, renamed. The repo also carries `tests/` and `visualize/`, neither of which
the support pack ships.

Background: the division-Jaccard exploit was found, **patched, and all submissions re-scored**,
with the patch published here. That history is why the byte-identity gate exists and must stay.

---

## notebooks/ — public Kaggle kernels

`kaggle kernels pull <ref> -p resources\notebooks\<name> -m`

| Directory | Ref | Why it was pulled |
|---|---|---|
| `clean-approach-lightweight-local-cv-no-hack` | `yusuketogashi/…` | "No hack" + local CV — the closest public analogue to a trustworthy validation setup |
| `no-hack-biohub-cell-another-approch-3rd` | `yusuketogashi/…` | Most recent of that series (2026-08-05); a genuinely different approach |
| `lb897-baseline` | `yusuketogashi/…` | Clean stated-0.897 baseline to diff against ours |
| `biohub-cell-tracking-two-seeds-logit-blend` | `pilkwang/…` | The source we vendored as `dual_seed_patches.json` (kernel_id 127108804) |
| `biohub-cell-tracking-learned-graph-w-gap-recovery` | `pilkwang/…` | The lineage `filter_output_graph` descends from |
| `biohub-cell-tracking-blend-preprocessings` | `pilkwang/…` | Preprocessing blend — an axis we have never touched |
| `biohub-harmonic-bidirectional-association-v1` | `raykkretzschmar/…` | Source of our `bidirectional` patch |
| `metric-hack-last-call-update` | `kirneo/…` | The metric exploit; we scored 0.885 on a variant |
| `cell-tracking-getting-started-w-nearest-neighbor` | `inversion/…` | Host baseline, 502 votes — the reference NN implementation |
| `kimi-notebook-v17` | `yunusgmsoy/…` | Most recently active high-vote notebook (2026-08-22) |

Not pulled: `tom99763/biohub-tracking-support-pack-50ep-v1` ("TTA xyz" variant of our own
support pack, 349 MB) — noted only.

---

## Literature

No papers were referenced anywhere in this workspace before today.

| Work | Bearing on our open problems |
|---|---|
| [Trackastra, ECCV 2024](https://arxiv.org/abs/2405.15700) · [code](https://github.com/weigertlab/trackastra) | Temporal-window ablation (`s=2` "substantially deteriorates"); parental softmax. We already have a parental softmax — the live item is its `λ_div = 10` division weighting against our no-op `weight[div_rows] = 1.0` |
| [LINAJEA, Nat. Biotech 2022](https://www.nature.com/articles/s41587-022-01427-7) · [code](https://github.com/funkelab/linajea) | Same problem shape: 3D+T embryo, **sparse point annotations**. Per-voxel movement vector toward the parent + ILP over candidates — the principled form of our hand-tuned motion term |
| [Ultrack, Nat. Methods 2025](https://www.nature.com/articles/s41592-025-02778-0) · [flow API](https://royerlab.github.io/ultrack/api.html) | The organisers' own tracker. `imgproc.flow.timelapse_flow()` + `add_flow()` compensate bulk tissue motion before linking — untried, and drift is plausible in the dense regions where we lose |
| [metrics.md](https://github.com/royerlab/kaggle-cell-tracking-competition/blob/main/metrics.md) | The scoring contract: 7 µm match radius; unmatched predicted nodes are never edge FPs; unmatched forks are never division FPs |

---

## Compute (measured 2026-08-27, `kaggle quota`)

| Resource | Used | Remaining | Resets |
|---|---|---|---|
| GPU | 23.82 h | **6.18 h** | 2026-08-29 |
| TPU | 0.00 h | 20.00 h | 2026-08-29 |

Deadline **2026-09-29** (~33 days ≈ 4 more 30 h GPU weeks). Max **2 concurrent batch GPU
sessions**; CPU sessions are free and do not draw GPU quota. TPU is unusable — PyTorch 3D
convolutions.

A **submission** inference run over the 4 test videos is ~10–15 min GPU; a **28-video cache**
is ~70 min.

---

## Known gaps (deliberate)

- **No imagery, no ground truth, no `.geff` cache locally.** Deferred by decision 2026-08-27.
  The cache exists only as the `biohub-cache-div` kernel output — if it expires, every CPU
  sweep and replay path dies with it.
- **Second-seed checkpoint** `pilkwang/biohub-temporal-unet3d-seed314159-v1` is referenced by
  SHA256 in `dual_seed_patches.json` but never held locally.
- **Support-pack version mismatch**, unreconciled: the local `archive.zip` manifest names
  `…-400ep-snapshot-v1` while kernels mount slug `…-50ep-v1`.
