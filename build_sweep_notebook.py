"""Build the CPU sweep notebook from the 0.902 baseline.

What it is for
--------------

`filter_output_graph` is where the 0.902 result actually came from, and it is a
pure function of the cached `.geff` plus ~25 module constants. This notebook
replays it under many configurations against real ground truth and reports the
competition metric for each, on a **CPU** session -- which does not consume the
GPU quota. Tuning stops costing submissions.

Inputs: the output of `biohub-predict-cache.ipynb` (attach it as a dataset), and
the competition data (the gap-repair stages read intensity windows out of the
zarr volumes, so the images still have to be mounted).

Outputs: `sweep_results.csv` (one row per configuration) and
`sweep_per_video.csv` (one row per configuration x video).

How a configuration is applied
------------------------------

The baseline notebook reads every knob out of the environment in cell 5 and
binds it to a module-level constant; `filter_output_graph` then closes over
those constants. So a configuration here is just a dict of constant overrides
rebound in ``globals()`` before each replay, and restored after.

Every override key is checked against the names cell 5 actually bound. That
check is the point: a misspelled knob would otherwise be accepted silently and
the run would report the baseline number under a different label -- which is
exactly the shape of the bug that produced the 0.898 submission.

    python build_sweep_notebook.py [--sweep divisions] [--datasets all]
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

import notebook_src
import validation_sets

HERE = Path(__file__).resolve().parent
BASELINE = HERE / "biohub-0-902-motion-division-calibration.ipynb"

# The host's post-patch metric, vendored from
# royerlab/kaggle-cell-tracking-competition (src/tracking_cellmot/). The sweep
# kernel is internet-off, so these travel inside the notebook as base64.
#
# BOTH files changed in the mid-competition patch, which cost us a whole sweep to
# learn. The division rewrite is obvious -- whole functions appear and disappear.
# metrics.py is the trap: same public API, same constants, same 13 function
# names, and 12 of 13 bodies byte-identical after stripping docstrings. Only
# `_evaluate_matched_graph` differs, and that is the function that counts edge
# TP/FP/FN. Never conclude these files match without diffing bodies.
OFFICIAL_METRIC_SOURCES = {
    "metrics.py": HERE / "official_metrics.py",
    "division_metrics.py": HERE / "official_division_metrics.py",
}

# Text that must appear in each vendored file. These are the post-patch
# behaviours themselves, not version strings, so they survive reformatting and
# cannot be satisfied by the pack's copy.
OFFICIAL_METRIC_MARKERS = {
    "metrics.py": (
        "_is_merge_dup",   # collapse pred edges mapping onto one GT edge
        "_out_rank",       # cap out-degree at 2
        "_target_t",       # drop non-consecutive-frame edges
        "ADJUSTMENT_ALPHA",
    ),
    "division_metrics.py": (
        "_branch_component_evidence",
        "def evaluate_divisions",
        "def score_divisions",
    ),
}

# Internals the patch removed. Their presence means the pre-patch copy.
PRE_PATCH_MARKERS = ("_weakly_connected_components", "_has_stage_coverage")

PRESET_CELL = 4
CONFIG_CELL = 5
SETUP_CELL = 7
FILTER_CELL = 11


# --------------------------------------------------------------------------
# Configuration ladders.
#
# Each entry is (name, {CONSTANT: value}). "baseline" must be first and must
# stay empty: it is the correctness gate, and it has to reproduce the counters
# in run_stats_lb0901.csv exactly before any other row means anything.
# --------------------------------------------------------------------------

SWEEPS: dict[str, list[tuple[str, dict]]] = {
    # Nothing but the gate. Run this first, on its own, to prove the cache and
    # the replay agree with the run that actually scored 0.901.
    "baseline": [
        ("baseline", {}),
    ],

    # The headline question. The 0.901 submission emitted 649 division-like
    # forks (37/95/19/266 from add_safe_divisions_postlink plus 232 from
    # divboost) against **3** GT divisions on the whole public test set, so
    # division_jaccard = tp/(tp+fp+fn) is almost certainly ~0 and the
    # 0.1-weighted term is unclaimed. Two competing readings:
    #
    #   - the forks are pure cost (they can only add edge FPs and division FPs),
    #     so switching them off recovers the -0.003 the 1114-fork run lost;
    #   - or a *small, precise* fork set lands on real divisions and the term
    #     turns positive.
    #
    # This ladder separates them by measuring division_tp/fp/fn directly, which
    # has never actually been observed.
    # Measured 2026-08-08 across 28 videos with the official post-patch metric:
    # tp=3, fp=97, fn=38, divJ=0.0217 against ~2400 emitted forks. Every one of
    # those forks comes from `add_safe_divisions_postlink` -- on every video
    # `division_like_sources` equals `safe_divisions_added`, so the ILP
    # contributes no divisions whatever.
    #
    # That reframes the question. This is not "tune the fork gates", it is "does
    # a purely geometric fork pass earn its keep at all?" It buys 3 TP and costs
    # 97 FP, and under the patched metric FPs are charged far more broadly than
    # the pre-patch rule everything here was originally tuned against. Switching
    # it off is now a serious candidate rather than a control.
    #
    # Free to run: post-processing only, replayed from an existing cache.
    "divisions": [
        ("baseline", {}),
        ("safe_div_off", {"OUTPUT_SAFE_DIVISIONS": False}),
        ("safe_div_cap_tight", {"SAFE_DIV_GLOBAL_FRAC_CAP": 0.001}),
        ("safe_div_cap_loose", {"SAFE_DIV_GLOBAL_FRAC_CAP": 0.010}),
        ("safe_div_parent_tight", {"SAFE_DIV_MAX_UM": 3.5}),
        ("safe_div_parent_loose", {"SAFE_DIV_MAX_UM": 6.0}),
        ("safe_div_sister_tight", {"SAFE_DIV_SISTER_MAX_UM": 5.0}),
        ("div_geometry_filter", {"OUTPUT_DIVISION_GEOMETRY_FILTER": True}),
        ("div_drop_single_if_bad", {"DIV_DROP_TO_SINGLE_IF_BAD": True}),
    ],

    # Detection threshold. Needs the cache to hold more than one threshold --
    # build_cache_notebook.py --thresholds 0.97,0.94,0.90 -- because the node
    # set cannot be re-derived from a single cached graph.
    "thresholds": [
        ("baseline", {}),
    ],

    # Step 1: does the learned edge set beat nearest-neighbour, and do ILP
    # divisions survive once the relink stops deleting them?
    #
    # Measured 2026-08-26 on ilp_a0_d15 (kaggle_out/diag-graph):
    #   - node recall is 98-100% everywhere, so detection is NOT the bottleneck;
    #   - tier A is carried by 6bba_05db0fb1 (55.6% of the weight) at edge
    #     J=0.831 with 131 FP vs 91 FN -- we link to the *wrong partner* more
    #     often than we fail to link at all;
    #   - that video's nearest-neighbour spacing is 7.45um while
    #     MOTION_RELINK_RELAXED_UM is 10.0, so several candidates sit inside the
    #     gate and a geometric tie-break chooses among them blind. Its sibling
    #     6bba_05b6850b sits at 11.9um spacing and scores 0.981;
    #   - tier A division_jaccard is exactly 0.000 (tp=0) from 190 emitted forks.
    #
    # So the whole public-LB deficit is dense-region association, which is
    # precisely what the discarded learned score is for. Run this ladder against
    # `--variant ilp_a0_d15,ilp_div02,ilp_div00`: the `fill` rows are the first
    # time the div variants' forks can reach the metric at all.
    "assoc": [
        ("baseline", {}),
        ("fill", {"ASSOC_MODE": "fill"}),
        ("fill_div", {"ASSOC_MODE": "fill", "ASSOC_MAX_OUT_DEGREE": 2}),
        ("fill_div_nosafe", {"ASSOC_MODE": "fill", "ASSOC_MAX_OUT_DEGREE": 2,
                             "OUTPUT_SAFE_DIVISIONS": False}),
        # Control: is the relink helping in dense regions, or is its 10um
        # relaxed gate the thing manufacturing the 131 FPs? 6bba_05db0fb1 has
        # 7.45um spacing, so the gate reaches past the true partner.
        ("relink_relaxed_8", {"MOTION_RELINK_RELAXED_UM": 8.0}),
    ],
    # Kept deliberately short: 5 configs x 2 variants x 28 videos is ~140 min of
    # CPU. Only `ilp_a0_d15`, `ilp_div02`, `ilp_a05_div02` and `ilp_a10_div02`
    # were ever cached by biohub-cache-div -- `ilp_div00`/`ilp_div05` are in
    # VARIANTS but have no cached graphs, and asking for one aborts the run.

    # Linking and gap repair, one knob at a time. Coordinate descent, not a
    # grid: the interactions are weaker than the main effects and a grid over
    # this many axes does not fit in a session.
    "linking": [
        ("baseline", {}),
        ("edge_max_um_12", {"OUTPUT_EDGE_MAX_UM": 12.0}),
        ("edge_max_um_16", {"OUTPUT_EDGE_MAX_UM": 16.0}),
        ("relink_velocity_lo", {"MOTION_RELINK_VELOCITY_WEIGHT": 0.5}),
        ("relink_velocity_hi", {"MOTION_RELINK_VELOCITY_WEIGHT": 1.5}),
        ("relink_relaxed_wide", {"MOTION_RELINK_RELAXED_UM": 9.0}),
        ("gap_close_off", {"OUTPUT_GAP_CLOSE": False}),
        ("gap_close_wide", {"GAP_CLOSE_UM": 9.0}),
        ("gap2_off", {"OUTPUT_GAP2_RECOVERY": False}),
        ("short_track_keep_all", {"OUTPUT_FILTER_SHORT_TRACKS": False}),
        ("short_track_min_len_2", {"OUTPUT_MIN_TRACK_LEN": 2}),
        ("linefit_off", {"OUTPUT_LINEFIT_SMOOTH": False}),
    ],
}


HEADER_MD = """# Biohub Sweep (CPU)

Replays `filter_output_graph` over **cached** `.geff` predictions under many
configurations and scores each against ground truth with the competition metric.

No GPU, no submission. Attach:

1. the output of `biohub-predict-cache.ipynb` (the predictions + GT), and
2. the competition data (the gap-repair stages read intensity windows).

Two numbers matter per configuration:

- **tier A** -- the four `test/` stems, i.e. the public leaderboard measured offline;
- **tier B** -- 24 disjoint 6bba-weighted train videos, the transfer check.

A configuration is only worth submitting if it improves **both**. Tier A is
2127 GT edges and 3 divisions; on its own it is trivial to overfit.
"""

SWEEP_MD = """## Sweep

Everything above this point is the unmodified baseline: the same helpers, the
same `filter_output_graph`. Only the driver below is new.
"""


PRESET_PATCH = '''
# --- sweep ---------------------------------------------------------------
# The values written above are the *baseline* configuration. The driver
# rebinds individual constants per row and restores them afterwards, so this
# preset is what every row is measured relative to.
os.environ["BIOHUB_SWEEP_MODE"] = "1"
os.environ["BIOHUB_SWEEP_NAME"] = "__SWEEP_NAME__"
os.environ["BIOHUB_SWEEP_DATASETS"] = "__DATASETS__"
os.environ["BIOHUB_SWEEP_TIER_A"] = "__TIER_A__"
os.environ["BIOHUB_SWEEP_THRESHOLD"] = "__THRESHOLD__"
os.environ["BIOHUB_SWEEP_VARIANT"] = "__VARIANT__"

os.environ["BIOHUB_RUN_VISUAL_EDA"] = "0"
os.environ["BIOHUB_RUN_OUTPUT_DIAGNOSTICS"] = "0"
'''


CONFIG_PATCH = '''
# ==========================================================================
# Sweep mode.
#
# TEST_DIR points at the competition train/ split: read_test_frame() resolves
# zarr volumes relative to it, and the gap-repair stages need those intensity
# windows to refine synthetic midpoints. The tracks beside them are the GT.
# ==========================================================================
TRAIN_DIR_CANDIDATES = [path / "train" for path in COMP_DIR_CANDIDATES]
_explicit_train = os.environ.get("BIOHUB_SWEEP_DIR", "").strip()
if _explicit_train:
    TRAIN_DIR = Path(_explicit_train)
else:
    TRAIN_DIR = next((p for p in TRAIN_DIR_CANDIDATES if p.exists()), TRAIN_DIR_CANDIDATES[0])

if not _test_dir_override:
    TEST_DIR = TRAIN_DIR

SWEEP_NAME = os.environ.get("BIOHUB_SWEEP_NAME", "baseline")
SWEEP_DATASETS = [s.strip() for s in os.environ.get("BIOHUB_SWEEP_DATASETS", "").split(",") if s.strip()]
SWEEP_TIER_A = [s.strip() for s in os.environ.get("BIOHUB_SWEEP_TIER_A", "").split(",") if s.strip()]
SWEEP_THRESHOLD = os.environ.get("BIOHUB_SWEEP_THRESHOLD", "0.97").strip()
SWEEP_VARIANTS = [
    v.strip() for v in os.environ.get("BIOHUB_SWEEP_VARIANT", "baseline").split(",") if v.strip()
]
SWEEP_MAX_DISTANCE = float(os.environ.get("BIOHUB_SWEEP_MAX_DISTANCE", "7.0"))
SWEEP_RESULTS_PATH = WORKING_DIR / "sweep_results.csv"
SWEEP_PER_VIDEO_PATH = WORKING_DIR / "sweep_per_video.csv"

# The prediction cache, produced by biohub-predict-cache.ipynb and attached as
# a dataset input. Kaggle mounts kernel output under /kaggle/input/<slug>.
def _find_cache_root() -> Path:
    explicit = os.environ.get("BIOHUB_CACHE_ROOT", "").strip()
    if explicit:
        return Path(explicit)
    for base in (Path("/kaggle/input"), WORKING_DIR):
        if not base.exists():
            continue
        for candidate in sorted(base.rglob("cache/manifest.json")):
            return candidate.parent
    return Path("/kaggle/input/biohub-predict-cache/cache")


CACHE_ROOT = _find_cache_root()

CONFIG_DISPLAY.update({
    "sweep_mode": True,
    "sweep_name": SWEEP_NAME,
    "sweep_datasets": len(SWEEP_DATASETS),
    "sweep_threshold": SWEEP_THRESHOLD,
    "cache_root": str(CACHE_ROOT),
    "train_dir": str(TRAIN_DIR),
})

print("SWEEP:", SWEEP_NAME, "| videos:", len(SWEEP_DATASETS), "| threshold:", SWEEP_THRESHOLD)
print("CACHE_ROOT:", CACHE_ROOT, "exists:", CACHE_ROOT.exists())
'''


METRIC_PATCH = '''
# ==========================================================================
# Install the official post-patch metric, both files.
#
# archive.zip ships the PRE-patch metric. Mid-competition the host found a
# scoring exploit, patched it, and re-scored the whole leaderboard. Two files
# changed, and only one of them looks changed:
#
#   division_metrics.py -- obviously rewritten. The weakly-connected-component
#     rule is gone, replaced by a local grandparent->parent->children->
#     grandchildren window with a parent anchor and directed topology.
#
#   metrics.py -- same public API, same constants, same 13 function names, and
#     12 of the 13 bodies byte-identical once docstrings are stripped. The one
#     that differs is `_evaluate_matched_graph`, i.e. the function that counts
#     edge TP/FP/FN. It gained three filters: drop edges that are not exactly
#     one frame apart, collapse several predicted edges that map onto the same
#     ground-truth edge (tracksdata marks them all matched, inflating the
#     intersection), and cap out-degree at two.
#
# Scoring only the division file left tier A unchanged at 0.8800 against a
# public LB of 0.9010 -- which is how we learned the edge side had moved too.
#
# metrics.py imports the division code lazily (`from .division_metrics import
# evaluate_divisions`, inside the function body), so overwriting both files
# before the first evaluate() call is sufficient. The kernel is internet-off,
# so the sources travel as base64 rather than being cloned.
# ==========================================================================
import base64 as _b64
import hashlib as _hashlib
import shutil as _shutil

_metric_payloads = json.loads(r"""__METRIC_PAYLOADS_JSON__""")
_metric_dir = REPO_DIR / "src" / "biohub_tracking"

print("installing the official metric (royerlab/kaggle-cell-tracking-competition)")
for _payload in _metric_payloads:
    _raw = _b64.b64decode(_payload["b64"])
    _sha = _hashlib.sha256(_raw).hexdigest()
    if _sha != _payload["sha"]:
        raise SystemExit(f"vendored {_payload['name']} is corrupt: {_sha}")

    _target = _metric_dir / _payload["name"]
    if not _target.exists():
        raise SystemExit(f"no {_payload['name']} at {_target}; is the support pack extracted?")

    _stale = _hashlib.sha256(_target.read_bytes()).hexdigest()
    _target.write_bytes(_raw)
    print(f"  {_payload['name']:<22} {_stale[:12]} (pack)  ->  {_sha[:12]} (official)")

_shutil.rmtree(_metric_dir / "__pycache__", ignore_errors=True)

# Nothing should have imported these yet, but a stale module object would
# silently defeat the whole exercise.
for _mod in [m for m in list(_sys.modules) if m.startswith("biohub_tracking")]:
    del _sys.modules[_mod]
'''


METRIC_VERIFY = '''
# The overwrite is worthless if a stale module got loaded anyway, and that
# failure would be invisible in the numbers -- it would just quietly reproduce
# the old score. Check both files' actual content, post-import.
import biohub_tracking.division_metrics as _dm
import biohub_tracking.metrics as _mx

_dm_missing = sorted(
    name for name in (
        "DivisionScores", "_branch_component_evidence", "_gt_weak_component_ids",
        "_is_strongly_connected_division", "_matched_division_nodes",
        "_pred_division_fork_sets",
    )
    if not hasattr(_dm, name)
)
if _dm_missing:
    raise SystemExit(f"post-patch division metric not loaded, missing: {_dm_missing}")
for _gone in ("_weakly_connected_components", "_has_stage_coverage"):
    if hasattr(_dm, _gone):
        raise SystemExit(f"pre-patch division metric is loaded ({_gone} present)")

# The edge-side changes live inside one private function body, so there is no
# symbol to probe -- read the loaded file instead.
_mx_src = Path(_mx.__file__).read_text(encoding="utf-8")
_mx_missing = sorted(
    marker for marker in ("_is_merge_dup", "_out_rank", "_target_t")
    if marker not in _mx_src
)
if _mx_missing:
    raise SystemExit(
        f"pre-patch EDGE metric is loaded, missing {_mx_missing}. "
        "This is the failure that produced tier A 0.8800 against a 0.9010 LB."
    )

print(f"metric verified: {_mx.__file__}")
print(f"                 {_dm.__file__}")
'''


# --------------------------------------------------------------------------
# The sweep driver. Appended after the baseline's filter-cell helpers.
# --------------------------------------------------------------------------

SWEEP_DRIVER = '''
DEEPCENTER_VETO_DETECTOR = load_deepcenter_veto_detector()

# ==========================================================================
# Sweep driver.
#
# Loop order is dataset-outer / configuration-inner on purpose: parsing a
# 72k-node .geff and pulling its zarr frames costs far more than one replay of
# filter_output_graph, so each video is loaded once and every configuration is
# run against it.
# ==========================================================================
import copy
import sys as _sys

for _p in (str(REPO_DIR / "src"), str(REPO_DIR / "scripts")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

__METRIC_PATCH__

import polars as pl
import tracksdata as td
from geff import GeffMetadata

from biohub_tracking.io import open_dataset
from biohub_tracking.metrics import (
    evaluate as compute_metric,
    node_recall as compute_node_recall,
    per_sample_metrics,
    summarise,
)

__METRIC_VERIFY__

__SCORING_HELPERS__

__ASSOC_WRAPPER__


SWEEP_CONFIGS = json.loads(r"""__CONFIGS_JSON__""")


def check_override_keys(configs: list[dict]) -> None:
    """Refuse to run a configuration that names a constant nothing reads.

    A typo here is silent and expensive: the row would run the baseline
    configuration, report a baseline-shaped number, and be recorded under a
    label claiming otherwise. Better to fail before an hour of CPU time.
    """
    unknown: dict[str, list[str]] = {}
    for config in configs:
        missing = [k for k in config["overrides"] if k not in globals()]
        if missing:
            unknown[config["name"]] = missing
    if unknown:
        raise SystemExit(f"sweep overrides name unbound constants: {unknown}")


check_override_keys(SWEEP_CONFIGS)

# The baseline values every row is restored to between replays.
BASELINE_VALUES = {
    key: globals()[key]
    for config in SWEEP_CONFIGS for key in config["overrides"]
}


def apply_overrides(overrides: dict) -> None:
    for key, value in BASELINE_VALUES.items():
        globals()[key] = value
    for key, value in overrides.items():
        globals()[key] = value


def load_raw_graph(geff_path: Path):
    """Parse a cached .geff into the dict-graph filter_output_graph expects."""
    graph = graph_from_geff(geff_path)

    nodes_by_id: dict[int, dict[str, object]] = {}
    for row in graph.node_attrs().iter_rows(named=True):
        node_id = int(row["node_id"])
        nodes_by_id[node_id] = {
            "node_id": node_id,
            "t": int(row["t"]),
            "z": float(row["z"]),
            "y": float(row["y"]),
            "x": float(row["x"]),
        }

    edges: list[dict[str, object]] = []
    for row in graph.edge_attrs().iter_rows(named=True):
        edge_prob = row.get("edge_prob") if hasattr(row, "get") else None
        edges.append({
            "source_id": int(row["source_id"]),
            "target_id": int(row["target_id"]),
            "edge_prob": None if edge_prob is None else float(edge_prob),
        })
    return nodes_by_id, edges


def graph_diagnostics(nodes_by_id, edges, scale, prefix):
    """Count the structures the metric charges for but a score delta never explains.

    Three of the biggest measured levers are invisible in an aggregate score:

    * a **duplicate detection** on one cell halves that cell's Jaccard, because
      only one twin wins the one-to-one match and the loser's edges still touch
      annotation, so they grade as FPs;
    * a fork whose child has a second parent is a `malformed_fork`, charged as a
      division FP **anywhere in the volume** -- the only FP rule with no
      GT-proximity gate;
    * a `dt != 1` edge is dropped by the edge metric (neither TP nor FP) but
      still raises out-degree in the division metric, so it can manufacture a
      fork out of nothing.

    None of these move the score in a way that says what happened, so they are
    counted directly. Distances are physical: node coords are original voxels,
    `scale` is um/voxel.
    """
    from scipy.spatial import cKDTree

    scale_arr = np.asarray(scale, dtype=np.float64)
    radii = (2.0, 3.0, 5.0)
    dup_counts = {r: 0 for r in radii}
    nn_med: list[float] = []

    by_frame: dict[int, list[int]] = {}
    for nid, node in nodes_by_id.items():
        by_frame.setdefault(int(node["t"]), []).append(nid)

    for ids in by_frame.values():
        if len(ids) < 2:
            continue
        pts = np.array(
            [[nodes_by_id[i]["z"], nodes_by_id[i]["y"], nodes_by_id[i]["x"]] for i in ids],
            dtype=np.float64,
        ) * scale_arr
        tree = cKDTree(pts)
        for r in radii:
            dup_counts[r] += len(tree.query_pairs(r))
        nn_med.append(float(np.median(tree.query(pts, k=2)[0][:, 1])))

    out_deg: dict[int, int] = {}
    in_deg: dict[int, int] = {}
    seen: set[tuple[int, int]] = set()
    parallel = non_consecutive = 0
    for edge in edges:
        src = int(edge["source_id"])
        tgt = int(edge["target_id"])
        out_deg[src] = out_deg.get(src, 0) + 1
        in_deg[tgt] = in_deg.get(tgt, 0) + 1
        if (src, tgt) in seen:
            parallel += 1
        seen.add((src, tgt))
        if src in nodes_by_id and tgt in nodes_by_id:
            if int(nodes_by_id[tgt]["t"]) - int(nodes_by_id[src]["t"]) != 1:
                non_consecutive += 1

    touched = set(out_deg) | set(in_deg)
    return {
        f"{prefix}_nn_p10_um": (
            float(np.percentile(nn_med, 10)) if nn_med else float("nan")
        ),
        f"{prefix}_dup_pairs_2um": dup_counts[2.0],
        f"{prefix}_dup_pairs_3um": dup_counts[3.0],
        f"{prefix}_dup_pairs_5um": dup_counts[5.0],
        f"{prefix}_nn_median_um": float(np.median(nn_med)) if nn_med else float("nan"),
        f"{prefix}_in_degree_gt1": sum(1 for v in in_deg.values() if v > 1),
        f"{prefix}_out_degree_gt2": sum(1 for v in out_deg.values() if v > 2),
        f"{prefix}_parallel_edges": parallel,
        f"{prefix}_non_consecutive_edges": non_consecutive,
        f"{prefix}_isolated_nodes": sum(1 for nid in nodes_by_id if nid not in touched),
        f"{prefix}_nodes": len(nodes_by_id),
    }


def centroid_error(nodes_by_id, gt_graph, scale, max_distance=7.0):
    """Distance from each annotated cell to our nearest detection, in microns.

    This is the quantity behind the measured accuracy cliff: matching is
    one-to-one against neighbours only ~9-10 um apart, so centroid error makes
    adjacent cells steal each other's match -- costing an FP and an FN at once
    rather than merely failing to match. The published curve is free below
    ~1.5 um, -16% at 2.5, -41% at 3, -74% at 4.

    Reported two ways on purpose:

    * over **all** GT nodes, which mixes in detection misses;
    * over GT nodes with a detection inside `max_distance` (`loc_*`), which
      isolates localisation from recall. That second number is the one to
      compare against the cliff.

    Our detection lattice is isotropic 1.625 um (downsample (1,4,4) against a
    (1.625, 0.40625, 0.40625) um voxel) with no sub-voxel refinement, so pure
    grid quantisation contributes ~0.81 um RMS before any model error.
    """
    from scipy.spatial import cKDTree

    scale_arr = np.asarray(scale, dtype=np.float64)

    pred_by_frame: dict[int, list[list[float]]] = {}
    for node in nodes_by_id.values():
        pred_by_frame.setdefault(int(node["t"]), []).append(
            [float(node["z"]), float(node["y"]), float(node["x"])]
        )
    trees = {
        t: cKDTree(np.asarray(pts, dtype=np.float64) * scale_arr)
        for t, pts in pred_by_frame.items()
    }

    dists: list[float] = []
    for row in gt_graph.node_attrs().iter_rows(named=True):
        tree = trees.get(int(row["t"]))
        if tree is None:
            dists.append(float("inf"))
            continue
        point = np.array(
            [float(row["z"]), float(row["y"]), float(row["x"])], dtype=np.float64
        ) * scale_arr
        dists.append(float(tree.query(point, k=1)[0]))

    if not dists:
        return {}
    arr = np.asarray(dists, dtype=np.float64)
    matched = arr[arr <= max_distance]
    out = {
        "gt_nodes_probed": int(arr.size),
        "gt_unmatched_frac": float(np.mean(arr > max_distance)),
        "loc_n": int(matched.size),
    }
    for label, values in (("all", arr[np.isfinite(arr)]), ("loc", matched)):
        if values.size == 0:
            continue
        out[f"{label}_dist_median_um"] = float(np.median(values))
        out[f"{label}_dist_p90_um"] = float(np.percentile(values, 90))
        out[f"{label}_dist_over_2um"] = float(np.mean(values > 2.0))
        out[f"{label}_dist_over_3um"] = float(np.mean(values > 3.0))
    return out


def fn_attribution(pred_graph, gt_graph):
    """Split every missed GT edge into a linking failure or a detection failure.

    This is the number that decides where effort belongs, and no aggregate
    score reports it. A GT edge we fail to produce is one of two very
    different bugs:

    * **linking** -- both endpoints were detected and matched, and we simply
      did not connect them. Recoverable by the association step alone, with no
      new detections and so no node-count cost.
    * **detection** -- at least one endpoint was never detected inside the
      match radius, so no amount of linking work can recover that edge.

    `pred_graph` must already carry the official matching, i.e. `evaluate` has
    been called on it. The GT->pred map is inverted from MATCHED_NODE_ID
    rather than recomputed, so the attribution uses exactly the assignment the
    score used; a second nearest-neighbour pass would disagree at the margin
    and the margin is the whole question.

    `edge_tp_recomputed` is a cross-check, not a replacement for the metric's
    own `edge_tp`: the official count additionally de-duplicates merged edges,
    so a large divergence means this attribution is reading the graph wrong.

    The edge pairs are read back out of `pred_graph`, **not** from the pipeline's
    `edges` list, because `build_pred_graph` remaps node ids via
    `bulk_add_nodes` -- `MATCHED_NODE_ID` is in the graph's id space and the
    dict-graph is in the pipeline's. Testing one against the other silently
    scores almost every GT edge as a linking failure, which is exactly what the
    2026-08-26 run reported before this was fixed (tier A `fn_linking` = 2090
    against 2127 GT edges, with `edge_tp` = 2024). The `edge_tp_recomputed`
    cross-check is what caught it; keep it.
    """
    node_attrs = pred_graph.node_attrs(
        attr_keys=[td.DEFAULT_ATTR_KEYS.NODE_ID, td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID]
    )
    matched = node_attrs.filter(
        pl.col(td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID).is_not_null()
        & (pl.col(td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID) != -1)
    )
    gt_to_pred: dict[int, int] = {
        int(row[td.DEFAULT_ATTR_KEYS.MATCHED_NODE_ID]): int(row[td.DEFAULT_ATTR_KEYS.NODE_ID])
        for row in matched.iter_rows(named=True)
    }

    pred_pairs = {
        (int(row["source_id"]), int(row["target_id"]))
        for row in pred_graph.edge_attrs().iter_rows(named=True)
    }

    fn_linking = fn_detection = edge_tp = 0
    for row in gt_graph.edge_attrs().iter_rows(named=True):
        source = gt_to_pred.get(int(row["source_id"]))
        target = gt_to_pred.get(int(row["target_id"]))
        if source is None or target is None:
            fn_detection += 1
        elif (source, target) in pred_pairs:
            edge_tp += 1
        else:
            fn_linking += 1

    total_fn = fn_linking + fn_detection
    return {
        "fn_linking": fn_linking,
        "fn_detection": fn_detection,
        "fn_linking_frac": fn_linking / total_fn if total_fn else float("nan"),
        "gt_edges_probed": edge_tp + total_fn,
        "edge_tp_recomputed": edge_tp,
    }


# The cache lays predictions out as pred/<variant>__thr_<t>/. Caches built
# before variants existed used a bare pred/thr_<t>/, so fall back to that for
# the baseline rather than stranding an hour of GPU time already spent.
def resolve_pred_root(variant: str) -> Path:
    candidates = [CACHE_ROOT / "pred" / f"{variant}__thr_{SWEEP_THRESHOLD}"]
    if variant == "baseline":
        candidates.append(CACHE_ROOT / "pred" / f"thr_{SWEEP_THRESHOLD}")
    for candidate in candidates:
        if candidate.exists():
            return candidate
    available = (
        sorted(p.name for p in (CACHE_ROOT / "pred").iterdir())
        if (CACHE_ROOT / "pred").exists() else []
    )
    raise SystemExit(
        f"no cached predictions for variant '{variant}' at threshold "
        f"{SWEEP_THRESHOLD}. Looked in: {[str(c) for c in candidates]}. "
        f"The cache holds: {available}. Rebuild it with "
        f"build_cache_notebook.py --variants baseline,{variant}."
    )


PRED_ROOTS = {variant: resolve_pred_root(variant) for variant in SWEEP_VARIANTS}
for _variant, _root in PRED_ROOTS.items():
    print(f"variant {_variant:<16} <- {_root}")
pred_root = PRED_ROOTS[SWEEP_VARIANTS[0]]

manifest = json.loads((CACHE_ROOT / "manifest.json").read_text())
print(f"cache manifest: {len(manifest['datasets'])} videos, thresholds {manifest['thresholds']}")

datasets = [
    s for s in SWEEP_DATASETS
    if all((root / f"{s}.geff").exists() for root in PRED_ROOTS.values())
]
absent = [s for s in SWEEP_DATASETS if s not in datasets]
if absent:
    print(f"WARNING: not cached for every variant, skipping: {absent}")
if not datasets:
    raise SystemExit("no cached predictions for any requested video")

tier_a = set(SWEEP_TIER_A)
per_video: list[dict[str, object]] = []

# Loop order is dataset -> variant -> config. The GT graph and the zarr handle
# are the expensive part and depend only on the dataset, so they are opened
# once per video and shared across every variant and configuration replayed
# against it.
for index, dataset in enumerate(datasets, 1):
    print(f"\\n[{index}/{len(datasets)}] {dataset}")
    gt_path = CACHE_ROOT / "gt" / f"{dataset}.geff"
    ds = open_dataset(TRAIN_DIR / dataset, require_tracks=True, load_image=False)
    n_total = read_estimated_n_total(gt_path)

    for variant, root in PRED_ROOTS.items():
        raw_nodes, raw_edges = load_raw_graph(root / f"{dataset}.geff")
        # Diagnose the detector's own output once per (dataset, variant): these
        # numbers are a property of inference, not of the post-processing being
        # swept, so they do not belong inside the config loop.
        raw_diag = graph_diagnostics(raw_nodes, raw_edges, ds.scale, "raw")

        for config in SWEEP_CONFIGS:
            apply_overrides(config["overrides"])
            nodes_by_id, edges, filter_stats = filter_output_graph(
                copy.deepcopy(raw_nodes), copy.deepcopy(raw_edges),
                dataset=dataset, deepcenter_bundle=DEEPCENTER_VETO_DETECTOR,
            )
            if not nodes_by_id:
                raise AssertionError(
                    f"{dataset}/{variant}/{config['name']}: post-processing removed every node"
                )

            pred_graph = build_pred_graph(nodes_by_id, edges)
            er = compute_metric(
                pred_graph, ds.tracks, scale=ds.scale, max_distance=SWEEP_MAX_DISTANCE,
            )
            recall = (
                compute_node_recall(pred_graph, ds.tracks)
                if pred_graph.num_edges() > 0 and pred_graph.num_nodes() > 0 else 0.0
            )

            children: dict[int, int] = {}
            for edge in edges:
                src = int(edge["source_id"])
                children[src] = children.get(src, 0) + 1

            per_video.append({
                "variant": variant,
                "config": config["name"],
                "dataset": dataset,
                "tier": "A" if dataset in tier_a else "B",
                **per_sample_metrics(er, n_total, recall),
                "nodes": len(nodes_by_id),
                "edges": len(edges),
                "division_like_sources": sum(1 for c in children.values() if c >= 2),
                "safe_divisions_added": filter_stats.get("safe_divisions_added", 0),
                "edge_to_node_ratio": len(edges) / max(len(nodes_by_id), 1),
                **raw_diag,
                **graph_diagnostics(nodes_by_id, edges, ds.scale, "out"),
                **centroid_error(nodes_by_id, ds.tracks, ds.scale, SWEEP_MAX_DISTANCE),
                # Must run after compute_metric: it reads the matching that call
                # attached to pred_graph.
                **fn_attribution(pred_graph, ds.tracks),
                # The association wrapper's counters live in filter_stats and
                # were invisible in the first assoc run -- only a hand-picked
                # few filter_stats keys were being surfaced.
                **{
                    key: filter_stats.get(key, 0)
                    for key in (
                        "assoc_mode_fill", "assoc_ilp_edges_kept",
                        "assoc_relink_edges_added", "assoc_ilp_edges_dropped_degree",
                        "assoc_divisions_kept",
                    )
                },
            })
            row = per_video[-1]
            print(
                f"    {variant:<14} {config['name']:<18} J={row['edge_jaccard']:.4f} "
                f"adj={row['adj_edge_jaccard']:.4f} "
                f"div={row['division_tp']}/{row['division_fp']}/{row['division_fn']} "
                f"nodes={row['nodes']}"
            )
            print(
                f"        dup(2/3/5um) raw {row['raw_dup_pairs_2um']}/"
                f"{row['raw_dup_pairs_3um']}/{row['raw_dup_pairs_5um']}"
                f" -> out {row['out_dup_pairs_2um']}/{row['out_dup_pairs_3um']}/"
                f"{row['out_dup_pairs_5um']} | nn_med {row['out_nn_median_um']:.2f}um"
                f" | in>1 {row['out_in_degree_gt1']} out>2 {row['out_out_degree_gt2']}"
                f" par {row['out_parallel_edges']} dt!=1 {row['out_non_consecutive_edges']}"
                f" iso {row['out_isolated_nodes']}"
            )
            print(
                f"        centroid: loc_med {row.get('loc_dist_median_um', float('nan')):.2f}um"
                f" p90 {row.get('loc_dist_p90_um', float('nan')):.2f}um"
                f" >2um {row.get('loc_dist_over_2um', float('nan')):.1%}"
                f" >3um {row.get('loc_dist_over_3um', float('nan')):.1%}"
                f" | unmatched {row.get('gt_unmatched_frac', float('nan')):.1%}"
                f" of {row.get('gt_nodes_probed', 0)} GT nodes"
            )
            print(
                f"        missed GT edges: {row['fn_linking']} linking + "
                f"{row['fn_detection']} detection"
                f" ({row['fn_linking_frac']:.1%} recoverable by linking alone)"
                f" | tp {row['edge_tp_recomputed']} vs metric {row['edge_tp']}"
                f" of {row['gt_edges_probed']} GT edges"
            )

# ---------------------------------------------------------------- aggregate
results: list[dict[str, object]] = []
for variant, config in [(v, c) for v in SWEEP_VARIANTS for c in SWEEP_CONFIGS]:
    rows = [
        r for r in per_video
        if r["config"] == config["name"] and r["variant"] == variant
    ]
    if not rows:
        continue
    # With one variant the label stays bare, so a single-variant run keeps
    # producing exactly the row names earlier sweeps did.
    label = config["name"] if len(SWEEP_VARIANTS) == 1 else f"{variant}/{config['name']}"
    entry: dict[str, object] = {
        "variant": variant,
        "config": label,
        "overrides": json.dumps(config["overrides"]),
    }
    for tier in ("A", "B"):
        subset = [r for r in rows if r["tier"] == tier]
        if not subset:
            continue
        summary = summarise(subset)
        entry[f"tier{tier}_n"] = summary["n"]
        entry[f"tier{tier}_score"] = summary["score"]
        entry[f"tier{tier}_adj_edge_jaccard"] = summary["adj_edge_jaccard"]
        entry[f"tier{tier}_edge_jaccard"] = summary["edge_jaccard"]
        entry[f"tier{tier}_division_jaccard"] = summary["division_jaccard"]
        entry[f"tier{tier}_division_tp"] = summary["division_tp"]
        entry[f"tier{tier}_division_fp"] = summary["division_fp"]
        entry[f"tier{tier}_division_fn"] = summary["division_fn"]
        entry[f"tier{tier}_node_recall"] = summary["node_recall"]
        # Summed, not averaged: these are counts, and the tier total is what
        # says whether linking or detection is the binding constraint.
        fn_linking = sum(int(r["fn_linking"]) for r in subset)
        fn_detection = sum(int(r["fn_detection"]) for r in subset)
        entry[f"tier{tier}_fn_linking"] = fn_linking
        entry[f"tier{tier}_fn_detection"] = fn_detection
        entry[f"tier{tier}_fn_linking_frac"] = (
            fn_linking / (fn_linking + fn_detection)
            if (fn_linking + fn_detection) else float("nan")
        )
    results.append(entry)

results_df = pd.DataFrame(results)
results_df.to_csv(SWEEP_RESULTS_PATH, index=False)
pd.DataFrame(per_video).to_csv(SWEEP_PER_VIDEO_PATH, index=False)

# Everything is measured against untouched post-processing on the *first*
# variant in the run. When the baseline inference variant is present that is the
# original pipeline; when a ladder is run on top of a shipped variant instead
# (e.g. tuning divisions on ilp_a0_d15), the reference is that variant's own
# unmodified post-processing, which is the comparison that actually matters.
base = next(
    (r for r in results if r["variant"] == SWEEP_VARIANTS[0] and r["overrides"] == "{}"),
    None,
)
if base is not None and SWEEP_VARIANTS[0] != "baseline":
    print(f"NOTE: deltas are measured against '{SWEEP_VARIANTS[0]}', not baseline inference.")

print("\\n" + "=" * 78)
print(f"SWEEP '{SWEEP_NAME}'  (tier A = the public leaderboard, tier B = transfer)")
print("=" * 78)
header = f"  {'config':<24} {'tierA':>8} {'d(A)':>8} {'tierB':>8} {'d(B)':>8}  {'divJ_B':>7}"
print(header)
for entry in results:
    da = db = float("nan")
    if base is not None:
        da = entry.get("tierA_score", float("nan")) - base.get("tierA_score", float("nan"))
        db = entry.get("tierB_score", float("nan")) - base.get("tierB_score", float("nan"))
    print(
        f"  {entry['config']:<24} {entry.get('tierA_score', float('nan')):>8.4f} "
        f"{da:>+8.4f} {entry.get('tierB_score', float('nan')):>8.4f} {db:>+8.4f}  "
        f"{entry.get('tierB_division_jaccard', float('nan')):>7.4f}"
    )

print("\\n  A configuration is only worth submitting if BOTH deltas are positive.")

# ------------------------------------------------ offline-to-leaderboard offset
# Tier A is the four public test stems scored against *train* annotations. It
# reads ~0.021 below the leaderboard, and that offset is not a bug we can fix:
#
#   - the metric is provably the official post-patch code (both files installed
#     and verified above), and swapping it in changed nothing -- every per-video
#     TP/FP/FN is byte-identical to the pack's copy, because our graphs trigger
#     none of the patched behaviours (no non-consecutive edges, no duplicate
#     predicted edges onto one GT edge, no out-degree above two);
#   - two independent code paths -- full GPU inference and .geff cache replay --
#     agree to every printed digit.
#
# What is left is the ground truth itself. The four test movies are byte-identical
# to four train movies, but the *annotations* the host scores against were never
# published, and nothing says they match the train tracks we use here.
#
# So treat tier A as a calibrated relative instrument, not an LB predictor:
# select on the deltas, confirm on the leaderboard.
#
# Both numbers describe the *reference* variant -- the first entry of --variant,
# which is what every delta is measured against. Hardcoding the baseline's pair
# made this gate fire a false alarm the moment a ladder was run on top of a
# shipped variant: the 2026-08-09 'divisions' sweep referenced ilp_a0_d15
# (LB 0.9070, offset -0.0108) and was compared against the baseline's 0.9010 /
# -0.0210, so it printed "the offset MOVED" about a harness that was fine.
PUBLIC_LB = __PUBLIC_LB__
KNOWN_OFFSET = __KNOWN_OFFSET__
OFFSET_TOLERANCE = 0.004

if base is not None:
    tier_a = base.get("tierA_score", float("nan"))
    gap = tier_a - PUBLIC_LB
    print("\\n" + "-" * 78)
    print(f"  tier A (offline)   : {tier_a:.4f}")
    print(f"  public LB (actual) : {PUBLIC_LB:.4f}")
    print(f"  offset             : {gap:+.4f}   (expected {KNOWN_OFFSET:+.4f})")
    print(f"  division term      : {base.get('tierA_division_jaccard', float('nan')):.4f} "
          f"(tp={base.get('tierA_division_tp')} "
          f"fp={base.get('tierA_division_fp')} "
          f"fn={base.get('tierA_division_fn')})")
    if abs(gap - KNOWN_OFFSET) <= OFFSET_TOLERANCE:
        print("\\n  Offset is where it has always been -- the harness is behaving.")
        print("  Read the d(A) / d(B) columns, not the absolute scores.")
    else:
        print("\\n  WARNING: the offline-to-LB offset MOVED.")
        print(f"  '{SWEEP_VARIANTS[0]}' scored {PUBLIC_LB:.4f} on the leaderboard, so this")
        print(f"  harness should read {KNOWN_OFFSET:+.4f} against it. A change means the")
        print("  harness itself shifted -- check the cache, the stem list, or the")
        print("  metric install -- before reading anything else in this table.")
    print("-" * 78)
print(f"\\nWrote {SWEEP_RESULTS_PATH} and {SWEEP_PER_VIDEO_PATH}")
'''


def patch_filter_cell(src: str) -> str:
    """Keep every helper from the baseline, drop its submission writer."""
    anchor = "DEEPCENTER_VETO_DETECTOR = load_deepcenter_veto_detector()"
    if anchor not in src:
        raise SystemExit("filter cell: DEEPCENTER_VETO_DETECTOR anchor not found")
    head = src.split(anchor, 1)[0]
    if "def filter_output_graph(" not in head:
        raise SystemExit("filter cell: filter_output_graph not above the anchor")
    return head.rstrip("\n") + "\n"


def load_official_metrics() -> list[dict[str, str]]:
    """Base64 + sha256 for each vendored official metric file.

    Validated here rather than trusting the files on disk. The whole point of
    this patch is that the *other* copy is the wrong one, so a truncated or
    accidentally-reverted vendor file is the worst possible failure: it would
    reproduce the old score silently, under a label claiming otherwise.
    """
    payloads: list[dict[str, str]] = []
    for name, path in OFFICIAL_METRIC_SOURCES.items():
        if not path.exists():
            raise SystemExit(
                f"missing {path}. Fetch it with:\n"
                f"  curl -o {path.name} https://raw.githubusercontent.com/royerlab/"
                f"kaggle-cell-tracking-competition/main/src/tracking_cellmot/{name}"
            )
        raw = path.read_bytes()
        text = raw.decode("utf-8")
        for marker in OFFICIAL_METRIC_MARKERS[name]:
            if marker not in text:
                raise SystemExit(
                    f"{path} does not look like the official {name}: no {marker!r}. "
                    "Is it the support pack's pre-patch copy?"
                )
        for stale in PRE_PATCH_MARKERS:
            if stale in text:
                raise SystemExit(f"{path} is the PRE-patch metric ({stale!r} present)")
        payloads.append({
            "name": name,
            "b64": base64.b64encode(raw).decode("ascii"),
            "sha": hashlib.sha256(raw).hexdigest(),
        })
    return payloads


def render(template: str, **tokens: str) -> str:
    out = template
    for key, value in tokens.items():
        out = out.replace(f"__{key}__", value)
    leftover = [
        token for token in (
            "__SWEEP_NAME__", "__DATASETS__", "__TIER_A__", "__THRESHOLD__",
            "__VARIANT__", "__CONFIGS_JSON__", "__SCORING_HELPERS__", "__ASSOC_WRAPPER__",
            "__METRIC_PATCH__", "__METRIC_VERIFY__", "__METRIC_PAYLOADS_JSON__",
            "__PUBLIC_LB__", "__KNOWN_OFFSET__",
        )
        if token in out
    ]
    if leftover:
        raise SystemExit(f"unsubstituted placeholders {leftover}")
    return out


def build(
    baseline: Path, out: Path, sweep: str, stems: list[str], threshold: str,
    variant: str, public_lb: float, known_offset: float,
) -> None:
    nb = json.loads(baseline.read_text(encoding="utf-8"))
    cells = nb["cells"]

    configs = [{"name": name, "overrides": overrides} for name, overrides in SWEEPS[sweep]]
    if configs[0]["name"] != "baseline" or configs[0]["overrides"]:
        raise SystemExit(f"sweep '{sweep}': the first row must be an empty 'baseline'")

    configs_json = json.dumps(configs, indent=2)
    if '"""' in configs_json:
        raise SystemExit("config JSON would break the r\"\"\"...\"\"\" literal it is embedded in")

    preset = "".join(cells[PRESET_CELL]["source"]).rstrip("\n") + "\n" + render(
        PRESET_PATCH,
        SWEEP_NAME=sweep,
        DATASETS=",".join(stems),
        TIER_A=",".join(validation_sets.TIER_A),
        THRESHOLD=threshold,
        VARIANT=variant,
    )
    config = "".join(cells[CONFIG_CELL]["source"]).rstrip("\n") + "\n" + CONFIG_PATCH
    setup = "".join(cells[SETUP_CELL]["source"])
    helpers = patch_filter_cell("".join(cells[FILTER_CELL]["source"]))
    payloads = load_official_metrics()
    for payload in payloads:
        print(f"official {payload['name']:<22} {payload['sha'][:16]}... "
              f"({len(payload['b64']):,} b64 chars)")
    payloads_json = json.dumps(payloads, indent=1)
    if '"""' in payloads_json:
        raise SystemExit('metric payloads would break the r"""...""" literal they sit in')

    driver = render(
        SWEEP_DRIVER,
        SCORING_HELPERS=notebook_src.SCORING_HELPERS.strip("\n"),
        ASSOC_WRAPPER=notebook_src.ASSOC_WRAPPER.strip("\n"),
        CONFIGS_JSON=configs_json,
        METRIC_PATCH=render(
            METRIC_PATCH, METRIC_PAYLOADS_JSON=payloads_json,
        ).strip("\n"),
        METRIC_VERIFY=METRIC_VERIFY.strip("\n"),
        PUBLIC_LB=f"{public_lb:.4f}",
        KNOWN_OFFSET=f"{known_offset:+.4f}",
    )

    def code(source: str) -> dict:
        return {"cell_type": "code", "execution_count": None, "metadata": {},
                "outputs": [], "source": source.splitlines(keepends=True)}

    def markdown(source: str) -> dict:
        return {"cell_type": "markdown", "metadata": {},
                "source": source.splitlines(keepends=True)}

    combined = helpers + "\n" + driver.lstrip("\n")
    for name, source in (("preset", preset), ("config", config), ("filter+driver", combined)):
        try:
            compile(source, f"<{name}>", "exec")
        except SyntaxError as exc:
            raise SystemExit(f"generated {name} cell does not compile: {exc}") from exc

    nb["cells"] = [
        markdown(HEADER_MD),
        code(preset),
        code(config),
        code(setup),
        markdown(SWEEP_MD),
        code(combined),
    ]
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size:,} bytes)")


# The leaderboard score of each variant we have actually submitted, and the
# offline-to-LB offset measured for it. The offset gate compares the reference
# variant's tier A against *its own* pair -- keeping them in a table rather than
# in a --flag means a ladder run on top of a shipped variant cannot silently be
# graded against the wrong reference.
REFERENCE_LB: dict[str, tuple[float, float]] = {
    "baseline": (0.9010, -0.0210),
    "ilp_a0_d15": (0.9070, -0.0108),
    # Actual best submitted, 2026-08-15 (submission 55525940). It was missing
    # from this table for 12 days, so every later run was compared against
    # 0.9070 and the project believed it was 0.005 better placed than it was.
    # No offline offset: no sweep was ever run with dual_seed as the reference
    # variant, so there is no tier-A number to pair with it. Measure one before
    # using it as a reference.
    "dual_seed": (0.9120, float("nan")),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--out", type=Path, default=HERE / "biohub-sweep.ipynb")
    parser.add_argument("--sweep", default="divisions", choices=sorted(SWEEPS),
                        help="which configuration ladder to run")
    parser.add_argument("--datasets", default="all",
                        help="all (default) | tier_a | tier_b | comma-separated stems")
    parser.add_argument("--threshold", default="0.97",
                        help="which cached detection threshold to replay")
    parser.add_argument("--variant", default="baseline",
                        help="comma-separated cached inference variants to "
                             "replay in one run; each must have been produced "
                             "by build_cache_notebook.py --variants. The first "
                             "must be 'baseline' -- it is what the others are "
                             "measured against.")
    parser.add_argument("--public-lb", type=float, default=None,
                        help="leaderboard score of the reference variant; "
                             "defaults to its entry in REFERENCE_LB")
    parser.add_argument("--known-offset", type=float, default=None,
                        help="expected tier A minus leaderboard for the "
                             "reference variant; defaults to REFERENCE_LB")
    args = parser.parse_args(argv)

    variants = [v.strip() for v in args.variant.split(",") if v.strip()]
    if not variants:
        raise SystemExit("--variant is empty")
    # The first variant is the reference every delta is measured against. It is
    # usually 'baseline', but a ladder run on top of a shipped variant should be
    # measured against *that* variant's own unmodified post-processing.
    if variants[0] != "baseline":
        print(f"NOTE: '{variants[0]}' is the reference; deltas are relative to it, "
              "not to baseline inference.")

    reference = REFERENCE_LB.get(variants[0])
    public_lb = args.public_lb if args.public_lb is not None else (
        reference[0] if reference else None)
    known_offset = args.known_offset if args.known_offset is not None else (
        reference[1] if reference else None)
    if public_lb is None or known_offset is None:
        raise SystemExit(
            f"no leaderboard reference for '{variants[0]}'. Either add it to "
            "REFERENCE_LB or pass --public-lb and --known-offset -- otherwise "
            "the offset gate grades this run against another variant's numbers "
            "and cries wolf."
        )

    stems = validation_sets.resolve(args.datasets)
    configs = SWEEPS[args.sweep]
    census = validation_sets.summarise(stems)
    if census["missing"]:
        raise SystemExit(f"stems absent from the census: {census['missing']}")

    print(f"sweep '{args.sweep}': {len(configs)} configurations")
    for name, overrides in configs:
        print(f"    {name:<24} {overrides or '(baseline)'}")
    print(f"videos: {census}")
    print(f"variants: {variants}")
    print(f"reference: {variants[0]} -- LB {public_lb:.4f}, expected offset "
          f"{known_offset:+.4f}")
    print(f"estimated CPU time: "
          f"~{len(stems) * len(configs) * len(variants) * 0.5:.0f} min")

    build(args.baseline, args.out, args.sweep, stems, args.threshold,
          ",".join(variants), public_lb, known_offset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
