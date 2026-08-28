"""Build the GPU prediction-cache notebook from the 0.902 baseline.

Why this exists
---------------

Every calibration question so far has cost a full GPU run and, usually, a
leaderboard submission: change a knob in cell 5, push, wait ~15 minutes for
inference, read one number. Three of those attempts moved the score down.

But inference does not depend on any of the knobs being tuned. The model is
frozen, and everything that produced the 0.902 result lives in
``filter_output_graph`` -- a pure graph transform over the predicted ``.geff``
plus some local intensity lookups. So the expensive half only has to run once.

This notebook runs it once and **persists the raw ``.geff`` predictions next to
the ground truth**, so `biohub-sweep.ipynb` can replay post-processing on a CPU
session hundreds of times. Kaggle CPU sessions do not draw on the GPU quota,
which is what turns a one-experiment-per-day loop into an unbounded one.

Output layout under ``/kaggle/working/cache``::

    manifest.json              stems, tiers, thresholds, the exact predict argv
    gt/<stem>.geff/            ground truth, copied from the competition train split
    pred/thr_0.97/<stem>.geff/ predictions, one directory per detection threshold

    python build_cache_notebook.py [--datasets all] [--thresholds 0.97]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import validation_sets
from build_predict_patches import PATCHES, patches_for, render_patch_cell

HERE = Path(__file__).resolve().parent
BASELINE = HERE / "biohub-0-902-motion-division-calibration.ipynb"

# Knobs that have no cell-5 constant because a patched predict script reads them
# straight out of the environment. Derived from the patch definitions so the two
# cannot drift: a new patch declares its own gate and this set follows.
ENV_ONLY_KNOBS = {
    name.removeprefix("BIOHUB_")
    for patch in PATCHES.values()
    for name in (patch["env"], *patch.get("extra_env", ()))
}

PRESET_CELL = 4    # sets BIOHUB_* env vars
CONFIG_CELL = 5    # reads BIOHUB_* into module constants
SETUP_CELL = 7     # offline dependency install + repo materialisation
PREDICT_CELL = 9   # TTA patch + shell out to predict_unet_transformer.py


HEADER_MD = """# Biohub Prediction Cache (GPU)

Runs the frozen model over the offline validation set **once** and stores the raw
`.geff` graphs beside their ground truth, so that `biohub-sweep.ipynb` can tune
`filter_output_graph` on a CPU session without ever touching the GPU again.

This notebook writes **no `submission.csv`** and **no metrics**. Its only output
is `/kaggle/working/cache`.

Accelerator: **GPU T4 x2**. Internet: **off** (wheels come from the support pack).
"""

CACHE_MD = """## Predict and Cache

The detection TTA patch below is copied verbatim from cell 9 of the 0.902
baseline. It has to stay literal: it rewrites `predict_unet_transformer.py` by
exact string match, and a reformatted source block makes the patch silently miss
and fall back to 4-way TTA -- which would make every cached prediction subtly
different from the one that scored 0.901.
"""


# --------------------------------------------------------------------------
# Cell 4 addition.
# --------------------------------------------------------------------------

PRESET_PATCH = '''
# --- prediction cache ----------------------------------------------------
# The graph parameters set above are inert here: this notebook stops after
# inference and never calls filter_output_graph. They are left in place so the
# preset cell stays byte-comparable with the baseline's.
os.environ["BIOHUB_CACHE_MODE"] = "1"

# The videos to predict, resolved at build time by validation_sets.py.
#   tier A = the 4 competition test stems (== the public leaderboard)
#   tier B = 24 disjoint 6bba-weighted train videos, the transfer check
os.environ["BIOHUB_CACHE_DATASETS"] = "__DATASETS__"
os.environ["BIOHUB_CACHE_TIER_A"] = "__TIER_A__"

# Detection thresholds to cache, one full inference pass each.
#
# This is the one axis the sweep cannot explore from cache: changing the
# threshold changes which nodes exist, and the node set is what the edge
# transformer cross-attends over, so it cannot be simulated by dropping nodes
# from a lower-threshold graph after the fact. Pay for it here or not at all.
os.environ["BIOHUB_CACHE_THRESHOLDS"] = "__THRESHOLDS__"

os.environ["BIOHUB_RUN_VISUAL_EDA"] = "0"
os.environ["BIOHUB_RUN_OUTPUT_DIAGNOSTICS"] = "0"
'''


# --------------------------------------------------------------------------
# Cell 5 addition: repoint TEST_DIR at train/ (the only split with GT).
# --------------------------------------------------------------------------

CONFIG_PATCH = '''
# ==========================================================================
# Cache mode.
#
# TEST_DIR is repointed at the competition train/ split, which is the only one
# carrying GT .geff files. Detection and linking are identical either way --
# predict_unet_transformer.py never reads the tracks -- so what gets cached is
# the same graph the submission run would have produced.
#
# dataspec.py hardcodes the "competitions/"-prefixed mount; a notebook with the
# competition attached usually gets the plain one. Try both, as the census and
# validation harness do.
# ==========================================================================
TRAIN_DIR_CANDIDATES = [path / "train" for path in COMP_DIR_CANDIDATES]
_explicit_train = os.environ.get("BIOHUB_CACHE_DIR", "").strip()
if _explicit_train:
    TRAIN_DIR = Path(_explicit_train)
else:
    TRAIN_DIR = next((p for p in TRAIN_DIR_CANDIDATES if p.exists()), TRAIN_DIR_CANDIDATES[0])

if not _test_dir_override:
    TEST_DIR = TRAIN_DIR

CACHE_DIR = WORKING_DIR / "cache"
CACHE_DATASETS = [s.strip() for s in os.environ.get("BIOHUB_CACHE_DATASETS", "").split(",") if s.strip()]
CACHE_TIER_A = [s.strip() for s in os.environ.get("BIOHUB_CACHE_TIER_A", "").split(",") if s.strip()]
CACHE_THRESHOLDS = [float(v) for v in os.environ.get("BIOHUB_CACHE_THRESHOLDS", "0.97").split(",") if v.strip()]

if not CACHE_DATASETS:
    raise SystemExit("BIOHUB_CACHE_DATASETS is empty -- rebuild with build_cache_notebook.py")

CONFIG_DISPLAY.update({
    "cache_mode": True,
    "train_dir": str(TRAIN_DIR),
    "cache_dir": str(CACHE_DIR),
    "cache_datasets": len(CACHE_DATASETS),
    "cache_tier_a": len(CACHE_TIER_A),
    "cache_thresholds": CACHE_THRESHOLDS,
})

print("TRAIN_DIR:", TRAIN_DIR, "exists:", TRAIN_DIR.exists())
print(f"caching {len(CACHE_DATASETS)} videos x {len(CACHE_THRESHOLDS)} thresholds")
'''


# --------------------------------------------------------------------------
# The predict + cache cell. Replaces cell 9 entirely, but keeps its TTA patch
# verbatim (spliced in at build time straight from the baseline source).
# --------------------------------------------------------------------------

CACHE_CELL = '''__TTA_PATCH__
__PREDICT_PATCHES__

import shutil

import torch as _torch

# ==========================================================================
# Accelerator guard.
#
# "enable_gpu": true alone lets Kaggle hand out a P100 (sm_60), which the
# preinstalled torch no longer builds kernels for. Unchecked, that surfaces as
# a CUDA "no kernel image is available" from deep inside predict, minutes in and
# nowhere near the real cause.
# ==========================================================================
if not _torch.cuda.is_available():
    raise RuntimeError("No CUDA device visible -- enable the GPU accelerator.")
_major, _minor = _torch.cuda.get_device_capability(0)
_arch = f"sm_{_major}{_minor}"
if _arch not in _torch.cuda.get_arch_list():
    raise RuntimeError(
        f"{_torch.cuda.get_device_name(0)} is {_arch}, but this torch only has "
        f"kernels for {_torch.cuda.get_arch_list()}. Set "
        '"machine_shape": "NvidiaTeslaT4" in kernel-metadata.json and re-run.'
    )
print(f"GPU: {_torch.cuda.get_device_name(0)} ({_arch})")


available = sorted(p.name[:-5] for p in TEST_DIR.iterdir() if p.name.endswith(".zarr"))
missing = [s for s in CACHE_DATASETS if s not in available]
if missing:
    raise SystemExit(f"videos not present in {TEST_DIR}: {missing}")

# Ground truth is what makes the cache worth anything -- refuse to spend an hour
# of GPU time producing predictions nothing can be scored against.
no_gt = [s for s in CACHE_DATASETS if not (TRAIN_DIR / f"{s}.geff").exists()]
if no_gt:
    raise SystemExit(f"no GT .geff for: {no_gt}")

CACHE_DIR.mkdir(parents=True, exist_ok=True)
splits_path = REPO_DIR / "kaggle_cache_splits.json"
splits_path.write_text(json.dumps([{"split": 0, "train": [], "test": CACHE_DATASETS}], indent=2))

manifest = {
    "datasets": CACHE_DATASETS,
    "tier_a": CACHE_TIER_A,
    "tier_b": [s for s in CACHE_DATASETS if s not in CACHE_TIER_A],
    "thresholds": CACHE_THRESHOLDS,
    "train_dir": str(TRAIN_DIR),
    "weights": WEIGHTS_RELATIVE,
    "experiment_tag": EXPERIMENT_TAG,
    "runs": [],
}


CACHE_VARIANTS = json.loads(r"""__VARIANTS_JSON__""")

# Two kinds of knob, and conflating them is silent.
#
#   constant knobs -- bound by cell 5 and handed to predict as CLI flags;
#   env-only knobs -- read directly out of os.environ by a patch applied to
#                     predict_unet_transformer.py, so they have no cell-5 name.
#
# The env-only list is derived from build_predict_patches.PATCHES at build time,
# so adding a patch cannot leave this check out of date.
ENV_ONLY_KNOBS = set(json.loads(r"""__ENV_ONLY_KNOBS_JSON__"""))

_variant_keys = {k for v in CACHE_VARIANTS for k in v["overrides"]}
_unbound = sorted(
    k for k in _variant_keys if k not in globals() and k not in ENV_ONLY_KNOBS
)
if _unbound:
    raise SystemExit(
        f"variant overrides name constants cell 5 never bound: {_unbound}. "
        f"Env-only knobs must be declared by a patch in build_predict_patches."
    )


def predict_argv(threshold: float, overrides: dict) -> list[str]:
    """The baseline predict command with the threshold and variant applied.

    Every flag not named by the variant is copied from the 0.902 run, so the
    `baseline` variant at threshold 0.97 stays bit-comparable with the
    submission that scored 0.901 -- that equality is the sweep's correctness
    gate, and a variant must not be able to move it by accident.

    Overrides are read here rather than rebound in globals() because these are
    *inference* knobs: they change the .geff the sweep later replays, so unlike
    a post-processing constant they cannot be swept from cache at all. Each one
    costs a GPU pass, which is exactly why they are enumerated up front.
    """
    def knob(name: str):
        # Env-only knobs never reach argv -- they go to the subprocess env.
        return overrides.get(name, globals()[name])

    argv = [
        sys.executable, "scripts/predict_unet_transformer.py",
        "--data-dir", str(TEST_DIR),
        "--splits", str(splits_path.name),
        "--split", "0",
        "--weights", WEIGHTS_RELATIVE,
        "--unet-batch-size", str(UNET_BATCH_SIZE),
        "--det-threshold", str(threshold),
        "--ilp-edge-weight", str(knob("ILP_EDGE_WEIGHT")),
        "--ilp-appearance-weight", str(knob("ILP_APPEARANCE_WEIGHT")),
        "--ilp-disappearance-weight", str(knob("ILP_DISAPPEARANCE_WEIGHT")),
        "--ilp-division-weight", str(knob("ILP_DIVISION_WEIGHT")),
    ]
    if knob("USE_ILP"):
        argv.append("--use-ilp")
    return argv


# ---------------------------------------------------------------- GT copy
gt_dir = CACHE_DIR / "gt"
gt_dir.mkdir(exist_ok=True)
for stem in CACHE_DATASETS:
    target = gt_dir / f"{stem}.geff"
    if not target.exists():
        shutil.copytree(TRAIN_DIR / f"{stem}.geff", target)
print(f"copied {len(CACHE_DATASETS)} GT graphs into {gt_dir}")


# ---------------------------------------------------------------- predict
total_start = time.time()
for variant in CACHE_VARIANTS:
    for threshold in CACHE_THRESHOLDS:
        label = f"{variant['name']}__thr_{threshold:g}"
        out_dir = CACHE_DIR / "pred" / label
        if out_dir.exists():
            print(f"{label}: already cached, skipping")
            continue

        argv = predict_argv(threshold, variant["overrides"])
        print(f"\\n=== {label} ===")
        if variant["overrides"]:
            print(f"    overrides: {variant['overrides']}")
        print(" ".join(argv))

        # Env-only knobs are read by the patched predict script itself, so they
        # travel in the subprocess environment rather than on the command line.
        # Every patch gate is written explicitly, including the ones this variant
        # does not enable -- otherwise a gate left set by an earlier variant in
        # the same session would silently leak into this run.
        run_env = {**os.environ, "PYTHONPATH": "src"}
        for gate in sorted(ENV_ONLY_KNOBS):
            run_env[f"BIOHUB_{gate}"] = str(variant["overrides"].get(gate, 0))
        gates_on = {k: v for k, v in variant["overrides"].items() if k in ENV_ONLY_KNOBS}
        if gates_on:
            print(f"    patch gates: {gates_on}")

        start = time.time()
        subprocess.run(argv, cwd=REPO_DIR, env=run_env, check=True)
        elapsed = time.time() - start

        produced = sorted((REPO_DIR / "predictions").glob(f"*/{METHOD}/split_0/*.geff"))
        if len(produced) != len(CACHE_DATASETS):
            raise RuntimeError(
                f"{label}: predict wrote {len(produced)} graphs, "
                f"expected {len(CACHE_DATASETS)}"
            )

        # The assoc_topk patch writes <stem>.assoc.parquet next to each .geff.
        # Collected before the move so the glob still sees them in place.
        sidecars = sorted(
            (REPO_DIR / "predictions").glob(f"*/{METHOD}/split_0/*.assoc.parquet")
        )
        if variant["overrides"].get("ASSOC_TOPK") and not sidecars:
            raise RuntimeError(
                f"{label}: ASSOC_TOPK={variant['overrides']['ASSOC_TOPK']} but the "
                "predict run wrote no .assoc.parquet. The capture is gated inside "
                "the patched script, so this means the gate never reached it -- "
                "caching these graphs would strand a GPU run with no sidecar."
            )

        out_dir.mkdir(parents=True)
        for path in produced:
            shutil.move(str(path), str(out_dir / path.name))
        for path in sidecars:
            shutil.move(str(path), str(out_dir / path.name))
        if sidecars:
            print(f"{label}: {len(sidecars)} assoc sidecars alongside the graphs")
        manifest["runs"].append({
            "variant": variant["name"],
            "overrides": variant["overrides"],
            "threshold": threshold,
            "argv": argv[1:],
            "minutes": elapsed / 60.0,
            "graphs": len(produced),
            "sidecars": len(sidecars),
        })
        print(f"{label}: {len(produced)} graphs in {elapsed / 60:.1f} min -> {out_dir}")

manifest["total_minutes"] = (time.time() - total_start) / 60.0
(CACHE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))

print("\\n" + "=" * 70)
print("CACHE COMPLETE")
print("=" * 70)
print(f"  videos      : {len(CACHE_DATASETS)}  (tier A {len(CACHE_TIER_A)}, "
      f"tier B {len(manifest['tier_b'])})")
print(f"  thresholds  : {CACHE_THRESHOLDS}")
print(f"  total time  : {manifest['total_minutes']:.1f} min")
print(f"  written to  : {CACHE_DIR}")
print("\\nAttach this kernel's output to biohub-sweep.ipynb as a dataset input.")
'''


# --------------------------------------------------------------------------
# Inference variants.
#
# These are the knobs the sweep *cannot* explore, because they change the
# predicted .geff rather than the post-processing applied to it. Each one costs
# a full GPU pass over the video set, so they are enumerated rather than swept.
#
# "baseline" must stay first and empty: at threshold 0.97 it has to reproduce
# the run that scored 0.901, which is what makes every other row comparable.
# --------------------------------------------------------------------------

VARIANTS: dict[str, dict[str, object]] = {
    "baseline": {},

    # The 0.913 and 0.915 public notebooks independently agree on these two
    # numbers, and our cell 4 preset never sets them -- they fall through to the
    # repo defaults of 0.1/0.1. The ILP objective is
    #
    #     minimise  -1.0 * sum(edge_prob) + a*appearances + d*disappearances + ...
    #
    # so breaking a track currently costs a + d = 0.2, and the solver drops any
    # edge whose probability is below that. At a=0.0, d=1.5 a break costs more
    # than the maximum possible edge probability, so the linker will not
    # terminate a track while any candidate edge exists.
    #
    # That is aimed squarely at the 95 false-negative edges on 6bba_05db0fb1
    # (58% of the public score). The extra links it creates are mostly free:
    # edge FPs are only charged when an endpoint matches an annotated GT node,
    # and GT covers ~1.7% of our nodes on that video.
    "ilp_a0_d15": {
        "ILP_APPEARANCE_WEIGHT": 0.0,
        "ILP_DISAPPEARANCE_WEIGHT": 1.5,
    },

    # Step 2: `ilp_a0_d15` plus the top-K association sidecar.
    #
    # Same graphs as `ilp_a0_d15` -- ASSOC_TOPK is a pure side-channel, it does
    # not touch detection, scoring or the ILP -- so this row is a drop-in
    # replacement for it, and the two must produce byte-identical .geff. What it
    # adds is `<stem>.assoc.parquet`: the K best candidate *parents* per target,
    # including the ones `cfg.threshold = 0.5` discards.
    #
    # Why that matters: the activation is softmax over parents, so at most one
    # parent per target clears 0.5. The candidate graph handed to the ILP is
    # therefore already in-degree <= 1 and the ILP can only delete edges, never
    # re-assign one. Step 1 measured +0.0246 tier A simply by not discarding the
    # chosen edges; this supplies the rejected alternatives so the assignment can
    # overrule a bad first choice on evidence rather than geometry -- which is
    # exactly the failure on 6bba_05db0fb1 (131 edge FP, 7.45um spacing against a
    # 10um gate).
    #
    # K = 5: the sidecar is ~5 rows per node-pair-target, a few hundred thousand
    # rows for the largest video. Negligible next to the graphs.
    "ilp_a0_d15_topk": {
        "ILP_APPEARANCE_WEIGHT": 0.0,
        "ILP_DISAPPEARANCE_WEIGHT": 1.5,
        "ASSOC_TOPK": 5,
    },

    # Halfway, to tell a threshold effect from a monotone one. If ilp_a0_d15
    # wins and this one wins by roughly half as much, the mechanism is the
    # continuity pressure; if this one is flat, something else is going on.
    "ilp_a0_d05": {
        "ILP_APPEARANCE_WEIGHT": 0.0,
        "ILP_DISAPPEARANCE_WEIGHT": 0.5,
    },

    # Separates the two changes: is the gain from the disappearance cost, or
    # from making track starts free?
    "ilp_a0_only": {
        "ILP_APPEARANCE_WEIGHT": 0.0,
    },

    # --- built on top of ilp_a0_d15, which is now the shipped configuration ---
    #
    # Bidirectional harmonic edge fusion. The edge transformer is asymmetric:
    # running it with source and target swapped gives a second, independent
    # opinion on the same pair, and a weighted harmonic mean in probability
    # space is dominated by the smaller of the two -- so a link stays confident
    # only if both directions agree. The fused logits are rescaled back onto the
    # forward mean and scale, so cfg.threshold and the ILP weights above keep
    # meaning what they meant. Mechanism and gate live in build_predict_patches.
    #
    # This is the 0.913 public rung's headline change, and unlike the dual-seed
    # blend it needs no extra weights dataset.
    "bidir20": {
        "ILP_APPEARANCE_WEIGHT": 0.0,
        "ILP_DISAPPEARANCE_WEIGHT": 1.5,
        "BIDIRECTIONAL_WEIGHT": 0.20,
    },

    # --- the division term, which is 0.1 of the score and measured at 0.000 ---
    #
    # Across 28 videos the shipped pipeline emits ~2400 forks and lands 3 of 41
    # GT divisions (tp=3 fp=97 fn=38). Every one of those forks comes from
    # `add_safe_divisions_postlink`, a purely geometric pass that runs *after*
    # linking -- `division_like_sources` equals `safe_divisions_added` on every
    # single video, so the ILP itself produces no divisions at all.
    #
    # It cannot: ILP_DIVISION_WEIGHT is the cost of a split, and at 1.0 it
    # outweighs the edge evidence for a second child. Lowering it lets the
    # solver open a fork where the *edge transformer* already believes in two
    # children -- learned evidence instead of a distance guess. This pairs with
    # the expensive disappearance above: a track that would otherwise have to
    # end can now legitimately branch.
    "ilp_div05": {
        "ILP_APPEARANCE_WEIGHT": 0.0,
        "ILP_DISAPPEARANCE_WEIGHT": 1.5,
        "ILP_DIVISION_WEIGHT": 0.5,
    },
    "ilp_div02": {
        "ILP_APPEARANCE_WEIGHT": 0.0,
        "ILP_DISAPPEARANCE_WEIGHT": 1.5,
        "ILP_DIVISION_WEIGHT": 0.2,
    },
    "ilp_div00": {
        "ILP_APPEARANCE_WEIGHT": 0.0,
        "ILP_DISAPPEARANCE_WEIGHT": 1.5,
        "ILP_DIVISION_WEIGHT": 0.0,
    },

    # --- appearance cost as a division lever (our own hypothesis, not copied) ---
    #
    # Two measurements point the same way. First, `ilp_a0_only` scored -0.0001:
    # making track starts free contributes essentially nothing on its own, so
    # the whole ILP win came from the disappearance cost. Second, `ilp_a0_d15`
    # *reduced* tier B division TP from 3 to 1.
    #
    # Those fit together. At a real mitosis the solver picks between linking the
    # second daughter as a sibling -- which costs ILP_DIVISION_WEIGHT -- and
    # letting it start a fresh track, which costs ILP_APPEARANCE_WEIGHT. Setting
    # appearance to zero makes the wrong choice free, so divisions can never
    # compete no matter how cheap the split is.
    #
    # So put appearance back (it was never earning anything) and drop the split
    # cost below it. That makes a fork strictly cheaper than an orphan daughter
    # while keeping the disappearance pressure that produced the +0.006 on the
    # leaderboard. Division recall, not precision, is what the metric is short of
    # (tp=3 fn=38 across 28 videos), and this is a recall mechanism.
    "ilp_a05_div02": {
        "ILP_APPEARANCE_WEIGHT": 0.5,
        "ILP_DISAPPEARANCE_WEIGHT": 1.5,
        "ILP_DIVISION_WEIGHT": 0.2,
    },
    "ilp_a10_div02": {
        "ILP_APPEARANCE_WEIGHT": 1.0,
        "ILP_DISAPPEARANCE_WEIGHT": 1.5,
        "ILP_DIVISION_WEIGHT": 0.2,
    },

    # --- the dual-seed blend, which is where the public ladder actually goes ---
    #
    # We are at 0.907 and the public notebooks pile up at 0.915; the documented
    # difference is a second, independently-seeded checkpoint blended at the
    # logit level -- not post-processing, which our own sweeps have now measured
    # flat across three separate ladders.
    #
    # The blend parameters are the ones the public notebook ran on the
    # leaderboard. They are stated explicitly rather than left to the vendored
    # defaults so that a variant is fully described by this dict, which is what
    # lets the offline cache and the submission be the same thing.
    "dual_seed": {
        "ILP_APPEARANCE_WEIGHT": 0.0,
        "ILP_DISAPPEARANCE_WEIGHT": 1.5,
        "SECONDARY_ENABLE": 1,
        "SECONDARY_DETECTION_WEIGHT": 0.475,
        "SECONDARY_EDGE_WEIGHT": 0.15,
        "SECONDARY_LINK_MODE": "low_margin_consensus",
        "SECONDARY_MIX_TEMPERATURE": 1,
        "SECONDARY_LOW_MARGIN_MAX": 0.35,
        "DUAL_SEED_EDGE_THRESHOLD": 0.48,
    },

    # Same, plus the one post-processing knob that survived the linking ladder
    # (+0.0013 tier A / +0.0007 tier B against ilp_a0_d15). Kept separate so the
    # blend and the relink widening stay attributable on the leaderboard.
    "dual_seed_relink9": {
        "ILP_APPEARANCE_WEIGHT": 0.0,
        "ILP_DISAPPEARANCE_WEIGHT": 1.5,
        "MOTION_RELINK_RELAXED_UM": 9.0,
        "SECONDARY_ENABLE": 1,
        "SECONDARY_DETECTION_WEIGHT": 0.475,
        "SECONDARY_EDGE_WEIGHT": 0.15,
        "SECONDARY_LINK_MODE": "low_margin_consensus",
        "SECONDARY_MIX_TEMPERATURE": 1,
        "SECONDARY_LOW_MARGIN_MAX": 0.35,
        "DUAL_SEED_EDGE_THRESHOLD": 0.48,
    },
}


def extract_tta_patch(predict_src: str) -> str:
    """Lift cell 9's TTA patch verbatim, up to the stem-listing helper.

    Copied rather than re-typed on purpose. The patch rewrites
    predict_unet_transformer.py by exact string match; if this file carried its
    own transcription and the two drifted, the patch would miss, print a warning
    nobody reads, and silently fall back to 4-way TTA.
    """
    marker = "def list_test_stems()"
    if marker not in predict_src:
        raise SystemExit("predict cell: list_test_stems anchor not found")
    patch = predict_src.split(marker, 1)[0].rstrip()
    if "TTA patch applied" not in patch:
        raise SystemExit("predict cell: TTA patch block not found")
    return patch


def render(template: str, **tokens: str) -> str:
    out = template
    for key, value in tokens.items():
        out = out.replace(f"__{key}__", value)
    leftover = [
        t for t in (
            "__DATASETS__", "__TIER_A__", "__THRESHOLDS__", "__TTA_PATCH__",
            "__VARIANTS_JSON__", "__PREDICT_PATCHES__", "__PATCHES_JSON__",
            "__ENV_ONLY_KNOBS_JSON__",
        )
        if t in out
    ]
    if leftover:
        raise SystemExit(f"unsubstituted placeholders {leftover}")
    return out


def build(
    baseline: Path, out: Path, stems: list[str], thresholds: list[float],
    variants: list[str],
) -> None:
    nb = json.loads(baseline.read_text(encoding="utf-8"))
    cells = nb["cells"]

    variant_specs = [{"name": name, "overrides": VARIANTS[name]} for name in variants]
    variants_json = json.dumps(variant_specs, indent=2)
    if '"""' in variants_json:
        raise SystemExit('variant JSON would break the r"""...""" literal it sits in')

    preset = "".join(cells[PRESET_CELL]["source"]).rstrip("\n") + "\n" + render(
        PRESET_PATCH,
        DATASETS=",".join(stems),
        TIER_A=",".join(validation_sets.TIER_A),
        THRESHOLDS=",".join(f"{t:g}" for t in thresholds),
    )
    config = "".join(cells[CONFIG_CELL]["source"]).rstrip("\n") + "\n" + CONFIG_PATCH
    setup = "".join(cells[SETUP_CELL]["source"])

    # Only the patches the selected variants actually need. Rendering *all* of
    # them was unconditional until now, which stopped working the moment a
    # second mutually-exclusive patch existed: `bidirectional` and `dual_seed`
    # rewrite the same block, so `render_patch_cell()` with no argument has
    # raised since dual_seed was added (2026-08-15) -- after the last cache
    # notebook was built (2026-08-08/09), which is why it went unnoticed.
    # Deriving the set from the variants also keeps a run from carrying patch
    # code no variant in it can switch on.
    needed = sorted({
        patch
        for name in variants
        for patch in patches_for(VARIANTS[name])
    })
    if needed:
        print(f"predict patches: {needed}")

    cache = render(
        CACHE_CELL,
        TTA_PATCH=extract_tta_patch("".join(cells[PREDICT_CELL]["source"])),
        PREDICT_PATCHES=render_patch_cell(needed),
        VARIANTS_JSON=variants_json,
        ENV_ONLY_KNOBS_JSON=json.dumps(sorted(ENV_ONLY_KNOBS)),
    )

    def code(source: str) -> dict:
        return {
            "cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": source.splitlines(keepends=True),
        }

    def markdown(source: str) -> dict:
        return {"cell_type": "markdown", "metadata": {},
                "source": source.splitlines(keepends=True)}

    for name, source in (("preset", preset), ("config", config), ("cache", cache)):
        try:
            compile(source, f"<{name}>", "exec")
        except SyntaxError as exc:
            raise SystemExit(f"generated {name} cell does not compile: {exc}") from exc

    nb["cells"] = [
        markdown(HEADER_MD),
        code(preset),
        code(config),
        code(setup),
        markdown(CACHE_MD),
        code(cache),
    ]
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size:,} bytes)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--out", type=Path, default=HERE / "biohub-predict-cache.ipynb")
    parser.add_argument(
        "--datasets", default="all",
        help="all (tier A + tier B, default) | tier_a | tier_b | comma-separated stems",
    )
    parser.add_argument(
        "--thresholds", default="0.97",
        help="detection thresholds to cache, comma-separated. Defaults to the "
             "0.97 the 0.901 submission used -- that run is the sweep's "
             "correctness gate, so cache it before widening the axis.",
    )
    parser.add_argument(
        "--variants", default="baseline",
        help="comma-separated inference variants to cache, from VARIANTS. "
             "Each costs a full GPU pass over the video set. "
             f"Available: {','.join(VARIANTS)}",
    )
    args = parser.parse_args(argv)

    stems = validation_sets.resolve(args.datasets)
    thresholds = [float(v) for v in args.thresholds.split(",") if v.strip()]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    census = validation_sets.summarise(stems)
    if census["missing"]:
        raise SystemExit(f"stems absent from the census: {census['missing']}")

    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        raise SystemExit(f"unknown variants {unknown}; available: {sorted(VARIANTS)}")

    # An env-only knob with no patch behind it would set an environment variable
    # nothing reads, and the run would quietly produce baseline predictions.
    for name in variants:
        for knob in VARIANTS[name]:
            looks_env_only = knob not in ("USE_ILP",) and knob.endswith("_WEIGHT") \
                and not knob.startswith("ILP_")
            if looks_env_only and knob not in ENV_ONLY_KNOBS:
                raise SystemExit(
                    f"variant '{name}' sets {knob!r}, which is neither an ILP flag "
                    f"nor a declared patch gate ({sorted(ENV_ONLY_KNOBS)}). "
                    "Add a patch in build_predict_patches.py or fix the name."
                )
    # The first variant is the reference the sweep measures deltas against. It is
    # usually 'baseline', but once a variant has shipped it becomes the thing new
    # work must beat, and caching the original alongside is wasted GPU time.
    if variants[0] != "baseline":
        print(f"NOTE: '{variants[0]}' is the reference variant for this cache; "
              "the sweep will measure deltas against it, not baseline inference.")

    minutes = len(stems) * len(thresholds) * len(variants) * 2.5
    print(f"validation set '{args.datasets}': {census}")
    print(f"thresholds: {thresholds}")
    print(f"variants:")
    for name in variants:
        print(f"    {name:<16} {VARIANTS[name] or '(baseline)'}")
    print(f"estimated GPU time: ~{minutes:.0f} min "
          f"({len(stems)} videos x {len(thresholds)} thresholds "
          f"x {len(variants)} variants x ~2.5 min)")
    if minutes > 11 * 60:
        raise SystemExit("that exceeds Kaggle's 12h session limit -- split the run")

    build(args.baseline, args.out, stems, thresholds, variants)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
