"""Build the offline validation harness notebook from the 0.902 baseline.

The baseline notebook is the source of truth. This script re-emits it with the
submission writer replaced by a *ground-truth evaluation* driver, so a run
reports the real competition metric on the labelled ``train`` split instead of
producing a `submission.csv`.

Three things change relative to the baseline:

1. ``TEST_DIR`` is repointed at the competition ``train`` directory, which has
   GT ``.geff`` files alongside each ``.zarr``. Everything downstream --
   detection, linking, ``filter_output_graph`` -- runs byte-identically; it just
   sees labelled videos.
2. A new cell right after dependency setup probes the three metric asymmetries
   directly against the pack's own ``metrics.py`` / ``division_metrics.py``.
   It needs no GPU and no data, so it reports within a minute or two of the
   run starting rather than after hours of inference.
3. The submission writer becomes an evaluation loop printing
   ``edge_jaccard`` / ``adj_edge_jaccard`` / ``division_jaccard`` (TP/FP/FN) /
   ``total_node_ratio`` / ``node_recall``, per dataset and aggregated.

    python build_validation_notebook.py [--out biohub-validation-harness.ipynb]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import validation_sets

HERE = Path(__file__).resolve().parent
BASELINE = HERE / "biohub-0-902-motion-division-calibration.ipynb"

HEADER_CELL = 1    # markdown title, replaced
PRESET_CELL = 4    # sets BIOHUB_* env vars
CONFIG_CELL = 5    # reads BIOHUB_* into module constants
SETUP_CELL = 7     # deps + repo materialisation (unchanged)
PREDICT_CELL = 9   # shells out to predict_unet_transformer.py (unchanged)
WRITER_MD_CELL = 10  # markdown "Build submission.csv", replaced
FILTER_CELL = 11   # post-processing + submission writer


# --------------------------------------------------------------------------
# Replacement markdown.
# --------------------------------------------------------------------------

HEADER_MD = """# Biohub Validation Harness

Runs the **exact 0.902 pipeline** against the labelled `train` split and reports the
real competition metric, so calibration can be swept offline instead of one
guess per leaderboard submission.

This notebook produces **no `submission.csv`**. Its outputs are
`validation_metrics.csv` (per-dataset metric breakdown) and `run_stats.csv`
(the usual post-processing counters).

Set the accelerator to **GPU T4 x2** and leave internet **off** (dependencies
come from the support pack's offline wheels).
"""

EVAL_MD = """## Evaluate Against Ground Truth

`filter_output_graph` is unchanged from the baseline. Instead of writing
submission rows, each filtered graph is rebuilt as a `tracksdata` graph and
scored with the pack's own `biohub_tracking.metrics.evaluate`.

The breakdown below is the whole point: it says which of the three terms
(`edge_jaccard`, the signed node ratio, `division_jaccard`) actually has
headroom.
"""

PROBE_MD = """## Metric Hypothesis Probes

Runs before inference because it needs neither GPU nor data — so if a
hypothesis is wrong we find out in minutes, not after a multi-hour run.

Each probe builds a tiny graph with a known answer and scores it with the
**real** metric code from the support pack:

- **H1** — is the node term a signed *bonus*? (`total_node_ratio < 0` ⇒ multiplier > 1)
- **H2** — are edges between two GT-unmatched nodes free (neither TP nor FP)?
- **H3a** — is a fork on a GT-unmatched node exempt from division FP?
- **H3b** — can a fork *far from the actual division* still be credited the TP?

Every probe is wrapped: a failure prints and moves on, so it can never take
down the measurement run that follows.
"""


# --------------------------------------------------------------------------
# Cell 4 addition: validation-mode switches.
# --------------------------------------------------------------------------

PRESET_PATCH = '''
# --- validation harness -------------------------------------------------
# Every graph parameter above is left exactly as the 0.902 preset set it.
# These only redirect the run at labelled data and bound its cost.
os.environ["BIOHUB_VAL_MODE"] = "1"

# Which train videos to score, named explicitly by build_validation_notebook.py
# (--datasets tier_a | tier_b | all | <stems>). See validation_sets.py.
#
# Naming them matters. The old default was BIOHUB_SLICE=":4", a prefix of the
# alphabetically sorted 197-video listing -- and the first four entries are all
# "44b6", a prefix whose GT is ~2 traced lineages per video (~50 edges) with
# zero divisions. The metric weights samples by TP+FP+FN, so that set carried
# ~6% of the leaderboard's weight and could not observe the division term at
# all. Every number it produced was measuring the wrong videos.
os.environ["BIOHUB_VAL_DATASETS"] = "__VAL_DATASETS__"
_default_slice = "" if os.environ["BIOHUB_VAL_DATASETS"].strip() else ":4"
os.environ["BIOHUB_SLICE"] = os.environ.get("BIOHUB_VAL_SLICE", _default_slice)

# Matching radius for the metric. 7.0 um is the competition value; do not
# change it except to study sensitivity.
os.environ["BIOHUB_VAL_MAX_DISTANCE"] = os.environ.get("BIOHUB_VAL_MAX_DISTANCE", "7.0")

# The probe cell is cheap and answers the strategy question. Keep it on.
os.environ["BIOHUB_RUN_METRIC_PROBES"] = os.environ.get("BIOHUB_RUN_METRIC_PROBES", "1")
'''


# --------------------------------------------------------------------------
# Cell 5 addition: repoint TEST_DIR at train/ and add harness paths.
# --------------------------------------------------------------------------

CONFIG_PATCH = '''
# ==========================================================================
# Validation mode.
#
# open_dataset() expects "<stem>.zarr" and "<stem>.geff" side by side, which is
# exactly the layout of the competition train/ directory. Repointing TEST_DIR
# is therefore enough to make the entire baseline pipeline -- detection,
# linking, filter_output_graph -- run against labelled videos unchanged.
#
# dataspec.py hardcodes the "competitions/" prefixed mount; the plain one is
# what a notebook with the competition attached usually gets. Try both.
# ==========================================================================
VAL_MODE = os.environ.get("BIOHUB_VAL_MODE", "1") != "0"
VAL_MAX_DISTANCE = float(os.environ.get("BIOHUB_VAL_MAX_DISTANCE", "7.0"))
RUN_METRIC_PROBES = os.environ.get("BIOHUB_RUN_METRIC_PROBES", "1") != "0"
VAL_METRICS_PATH = WORKING_DIR / "validation_metrics.csv"

TRAIN_DIR_CANDIDATES = [path / "train" for path in COMP_DIR_CANDIDATES]
_explicit_train = os.environ.get("BIOHUB_VAL_DIR", "").strip()
if _explicit_train:
    TRAIN_DIR = Path(_explicit_train)
else:
    TRAIN_DIR = next((p for p in TRAIN_DIR_CANDIDATES if p.exists()), TRAIN_DIR_CANDIDATES[0])

if VAL_MODE:
    # Only override when the caller has not pinned BIOHUB_TEST_DIR by hand.
    if not _test_dir_override:
        TEST_DIR = TRAIN_DIR

CONFIG_DISPLAY.update({
    "val_mode": VAL_MODE,
    "val_max_distance": VAL_MAX_DISTANCE,
    "run_metric_probes": RUN_METRIC_PROBES,
    "train_dir": str(TRAIN_DIR),
    "val_metrics_path": str(VAL_METRICS_PATH),
})

print("VAL_MODE:", VAL_MODE)
print("TRAIN_DIR:", TRAIN_DIR, "exists:", TRAIN_DIR.exists())
if TRAIN_DIR.exists():
    _n_zarr = sum(1 for p in TRAIN_DIR.iterdir() if p.name.endswith(".zarr"))
    _n_geff = sum(1 for p in TRAIN_DIR.iterdir() if p.name.endswith(".geff"))
    print(f"  train videos: {_n_zarr} zarr / {_n_geff} geff (GT)")
    if _n_geff == 0:
        print("  WARNING: no GT .geff in train dir -- evaluation will skip everything.")
else:
    print("  WARNING: train dir missing. Attach the competition dataset to this notebook.")
'''


# --------------------------------------------------------------------------
# New cell: metric hypothesis probes. Runs after setup, before inference.
# --------------------------------------------------------------------------

PROBE_SRC = '''
# ==========================================================================
# Metric hypothesis probes.
#
# Scores hand-built graphs with the pack's real metric code. Read off
# metrics.py / division_metrics.py; this is where the reading gets checked
# against what tracksdata's DistanceMatching actually does.
#
# Voxel scale is (1.625, 0.40625, 0.40625) um and the match radius is 7.0 um,
# so ~4.3 voxels in z or ~17.2 in y/x. "Far" below means y offset 500 voxels
# (~203 um) -- unambiguously unmatchable.
# ==========================================================================
import sys as _sys

for _p in (str(REPO_DIR / "src"), str(REPO_DIR / "scripts")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

PROBE_RESULTS: dict[str, object] = {}


def _probe(label: str):
    """Decorator: run a probe, never let it break the notebook."""
    def wrap(fn):
        if not RUN_METRIC_PROBES:
            return fn
        print(f"\\n--- {label} ---")
        try:
            outcome = fn()
            PROBE_RESULTS[label] = outcome
        except Exception as exc:
            import traceback
            PROBE_RESULTS[label] = f"ERROR: {type(exc).__name__}: {exc}"
            print(f"  ERROR: {type(exc).__name__}: {exc}")
            print("  " + traceback.format_exc().replace("\\n", "\\n  ")[-1500:])
        return fn
    return wrap


if RUN_METRIC_PROBES:
    import polars as _pl
    import tracksdata as _td

    from biohub_tracking.metrics import (
        EvaluationResult,
        evaluate as _probe_evaluate,
        per_sample_metrics as _probe_per_sample,
    )

    # VOXEL_SCALE_UM is defined in the filter cell, which runs *after* this
    # one, so take the scale from the pack instead -- same numbers, and one
    # source of truth if the competition ever restates them.
    try:
        from biohub_tracking.io import DEFAULT_SCALE as PROBE_SCALE
    except Exception:
        PROBE_SCALE = (1.625, 0.40625, 0.40625)
    print("probe scale (um/voxel):", PROBE_SCALE)

    def _mk_graph(nodes, edges):
        """Build an InMemoryGraph from (t, z, y, x) tuples and index pairs.

        Mirrors build_graph() in predict_unet_transformer.py, including the
        add_node_attr_key workaround for the tracksdata/Polars default-value
        bug. Returns (graph, ids) where ids[i] is the assigned node id for
        nodes[i], since bulk_add_nodes assigns its own.
        """
        graph = _td.graph.InMemoryGraph()
        for key in ("z", "y", "x"):
            graph.add_node_attr_key(key, _pl.Float64, -999999.0)
        ids = graph.bulk_add_nodes([
            {"t": int(t), "z": float(z), "y": float(y), "x": float(x)}
            for t, z, y, x in nodes
        ])
        if edges:
            graph.add_edge_attr_key("edge_prob", _pl.Float64, 0.0)
            graph.bulk_add_edges([
                {"source_id": ids[a], "target_id": ids[b], "edge_prob": 0.9}
                for a, b in edges
            ])
        return graph, ids

    def _score(pred_nodes, pred_edges, gt_nodes, gt_edges):
        pred, _ = _mk_graph(pred_nodes, pred_edges)
        gt, _ = _mk_graph(gt_nodes, gt_edges)
        return _probe_evaluate(
            pred, gt, scale=PROBE_SCALE, max_distance=VAL_MAX_DISTANCE,
        )

    # ---------------------------------------------------------------- H1
    @_probe("H1: node term is a signed bonus")
    def _h1():
        er_base = dict(
            edge_tp=90, edge_fp=10, edge_fn=10,
            division_tp=0, division_fp=0, division_fn=0,
        )
        n_total = 1000.0
        table = []
        for n_pred in (200, 500, 700, 1000, 1300, 2000):
            row = _probe_per_sample(
                EvaluationResult(num_pred_nodes=n_pred, **er_base),
                n_total, node_recall=1.0,
            )
            table.append((n_pred, row["total_node_ratio"], row["edge_jaccard"], row["adj_edge_jaccard"]))
            print(f"  N_pred={n_pred:5d}  ratio={row['total_node_ratio']:+.3f}  "
                  f"J={row['edge_jaccard']:.4f}  adj={row['adj_edge_jaccard']:.4f}")
        adj = {n: a for n, _, _, a in table}
        signed_bonus = adj[700] > adj[1000] > adj[1300]
        print(f"  => under-prediction rewarded: {signed_bonus}")
        print(f"  => pruning to 0.7x n_total is worth x{adj[700] / adj[1000]:.4f} on edge jaccard")
        return {"signed_bonus": signed_bonus, "table": table}

    # ---------------------------------------------------------------- H2
    @_probe("H2: edges between unmatched nodes are free")
    def _h2():
        # GT: one 3-frame track.
        gt_nodes = [(0, 10, 100, 100), (1, 10, 102, 100), (2, 10, 104, 100)]
        gt_edges = [(0, 1), (1, 2)]

        base = _score(gt_nodes, gt_edges, gt_nodes, gt_edges)
        print(f"  exact copy      : tp={base.edge_tp} fp={base.edge_fp} fn={base.edge_fn} "
              f"nodes={base.num_pred_nodes}")

        # Same, plus a 2-node track 500 voxels away in y (~203 um: unmatchable).
        far_nodes = gt_nodes + [(0, 10, 600, 100), (1, 10, 602, 100)]
        far_edges = gt_edges + [(3, 4)]
        far = _score(far_nodes, far_edges, gt_nodes, gt_edges)
        print(f"  + far-away edge : tp={far.edge_tp} fp={far.edge_fp} fn={far.edge_fn} "
              f"nodes={far.num_pred_nodes}")

        free = (far.edge_fp == base.edge_fp) and (far.edge_tp == base.edge_tp)
        print(f"  => extra edge among unmatched nodes cost 0 FP: {free}")
        print("     (note it DID raise num_pred_nodes -- that is the H1 term, priced separately)")
        return {"free": free, "base_fp": base.edge_fp, "far_fp": far.edge_fp}

    # ------------------------------------------------------- H3 shared GT
    # A → B → {C, D}, each daughter with one grandchild. B is the divider.
    # one-node stage = t0, t1; daughter lineages = {C,E} and {D,F}.
    GT_DIV_NODES = [
        (0, 10, 100, 100),   # 0 A
        (1, 10, 100, 100),   # 1 B  <- divider
        (2, 10,  80, 100),   # 2 C
        (2, 10, 120, 100),   # 3 D
        (3, 10,  75, 100),   # 4 E
        (3, 10, 125, 100),   # 5 F
    ]
    GT_DIV_EDGES = [(0, 1), (1, 2), (1, 3), (2, 4), (3, 5)]

    @_probe("H3a: fork on an unmatched node is not a division FP")
    def _h3a():
        exact = _score(GT_DIV_NODES, GT_DIV_EDGES, GT_DIV_NODES, GT_DIV_EDGES)
        print(f"  exact copy       : div tp={exact.division_tp} fp={exact.division_fp} "
              f"fn={exact.division_fn}")

        # Add a spurious fork 500 voxels away in y: G→H, G→I. G forks but
        # matches no GT node, so count_matched_pred_divisions should skip it.
        nodes = GT_DIV_NODES + [(0, 10, 600, 100), (1, 10, 600, 100), (1, 10, 640, 100)]
        edges = GT_DIV_EDGES + [(6, 7), (6, 8)]
        spurious = _score(nodes, edges, GT_DIV_NODES, GT_DIV_EDGES)
        print(f"  + far-away fork  : div tp={spurious.division_tp} fp={spurious.division_fp} "
              f"fn={spurious.division_fn}")

        exempt = spurious.division_fp == exact.division_fp
        print(f"  => unmatched fork added 0 division FP: {exempt}")
        return {"exempt": exempt, "exact_fp": exact.division_fp, "spurious_fp": spurious.division_fp}

    @_probe("H3b: a fork far from the division can still be credited")
    def _h3b():
        # Prediction deliberately has NO fork at the division site: b→c only,
        # so the B→D edge is a FN. The daughter-D lineage is reached from
        # elsewhere, and the only fork in the graph sits at t=4, ~203 um away.
        #
        #   a→b→c→e ─┐
        #        d→f ─┴→ p →{q, r}      p is the only out_degree-2 node
        nodes = GT_DIV_NODES + [
            (4, 10, 600, 100),   # 6 p  <- the only fork, far away
            (5, 10, 600, 100),   # 7 q
            (5, 10, 640, 100),   # 8 r
        ]
        edges = [
            (0, 1),   # a→b   (matches A→B)
            (1, 2),   # b→c   (matches B→C)   -- no second child at b
            (2, 4),   # c→e   (matches C→E)
            (3, 5),   # d→f   (matches D→F)
            (4, 6),   # e→p   joins lineage 1 to the fork
            (5, 6),   # f→p   joins lineage 2 to the fork
            (6, 7),   # p→q
            (6, 8),   # p→r
        ]
        res = _score(nodes, edges, GT_DIV_NODES, GT_DIV_EDGES)
        print(f"  displaced fork   : div tp={res.division_tp} fp={res.division_fp} "
              f"fn={res.division_fn}")
        print(f"                     edge tp={res.edge_tp} fp={res.edge_fp} fn={res.edge_fn}")
        credited = res.division_tp >= 1
        print(f"  => division credited with no fork at the division site: {credited}")
        if credited:
            print("     Traded 1 edge FN (the missing B→D) for a full division TP.")
        return {"credited": credited, "tp": res.division_tp, "fp": res.division_fp}

    print("\\n" + "=" * 70)
    print("PROBE SUMMARY")
    for _k, _v in PROBE_RESULTS.items():
        print(f"  {_k}: {_v if isinstance(_v, str) else json.dumps(_v, default=str)[:200]}")
    print("=" * 70)
else:
    print("Metric probes disabled (BIOHUB_RUN_METRIC_PROBES=0).")
'''


# --------------------------------------------------------------------------
# Predict cell prefix: refuse to start on a GPU torch has no kernels for.
# --------------------------------------------------------------------------

ACCEL_GUARD = '''
# ==========================================================================
# Accelerator guard.
#
# "enable_gpu": true alone lets Kaggle hand out a P100 (sm_60), which the
# preinstalled torch no longer ships kernels for. Left unchecked that surfaces
# as a CUDA "no kernel image is available for execution on the device" from
# inside predict, minutes into the run and nowhere near the real cause.
# Pin "machine_shape": "NvidiaTeslaT4" in kernel-metadata.json, or pick
# GPU T4 x2 in the editor.
# ==========================================================================
import torch as _torch

if not _torch.cuda.is_available():
    raise RuntimeError("No CUDA device visible -- enable the GPU accelerator.")

_name = _torch.cuda.get_device_name(0)
_major, _minor = _torch.cuda.get_device_capability(0)
_arch = f"sm_{_major}{_minor}"
_built = _torch.cuda.get_arch_list()
print(f"GPU: {_name} ({_arch}); this torch builds {_built}")
if _arch not in _built:
    raise RuntimeError(
        f"{_name} is {_arch}, but the installed torch only has kernels for "
        f"{_built}. Set \\"machine_shape\\": \\"NvidiaTeslaT4\\" in "
        "kernel-metadata.json (or choose GPU T4 x2 in the editor) and re-run."
    )
'''


# --------------------------------------------------------------------------
# Cell 9 replacement for the stem listing: name the validation videos.
#
# BIOHUB_SLICE takes a prefix of an alphabetically sorted 197-video listing,
# which is fine for a smoke test and useless for choosing a validation set --
# the first four entries are all "44b6", and the leaderboard loss sits in the
# "6bba" videos. Naming datasets explicitly makes the set reproducible and
# lets a later run reuse the exact same videos.
# --------------------------------------------------------------------------

DATASET_SELECT = '''
test_stems = list_test_stems()

_selected = [s.strip() for s in os.environ.get("BIOHUB_VAL_DATASETS", "").split(",") if s.strip()]
if _selected:
    _missing = [s for s in _selected if s not in test_stems]
    if _missing:
        raise SystemExit(f"BIOHUB_VAL_DATASETS names videos not in {TEST_DIR}: {_missing}")
    # Keep the caller's order: predict walks the split list, and a run that dies
    # on the GPU clock should have finished the videos that were asked for first.
    test_stems = _selected
    if SLICE:
        raise SystemExit("set BIOHUB_VAL_SLICE='' when naming BIOHUB_VAL_DATASETS")
    print(f"validation set pinned to {len(test_stems)} named videos")
'''


# --------------------------------------------------------------------------
# Cell 11 replacement driver: evaluate instead of writing submission rows.
# --------------------------------------------------------------------------

EVAL_DRIVER = '''
DEEPCENTER_VETO_DETECTOR = load_deepcenter_veto_detector()

# ==========================================================================
# Ground-truth evaluation driver.
#
# Replaces the baseline's submission writer. Everything above this line --
# including filter_output_graph -- is untouched, so what gets scored here is
# the same graph the 0.902 run would have submitted.
# ==========================================================================
import sys as _sys

for _p in (str(REPO_DIR / "src"), str(REPO_DIR / "scripts")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import polars as pl
from geff import GeffMetadata

from biohub_tracking.io import open_dataset
from biohub_tracking.metrics import (
    evaluate as compute_metric,
    node_recall as compute_node_recall,
    per_sample_metrics,
    summarise,
)


def build_pred_graph(nodes_by_id, edges):
    """Rebuild the filtered dict-graph as a tracksdata graph for scoring.

    Mirrors build_graph() in predict_unet_transformer.py, including its
    add_node_attr_key workaround for the tracksdata/Polars default-value bug.
    bulk_add_nodes assigns its own ids, so the pipeline's node ids are remapped.
    """
    graph = td.graph.InMemoryGraph()
    for key in ("z", "y", "x"):
        graph.add_node_attr_key(key, pl.Float64, -999999.0)

    ordered = sorted(nodes_by_id)
    assigned = graph.bulk_add_nodes([
        {
            "t": int(nodes_by_id[nid]["t"]),
            "z": float(nodes_by_id[nid]["z"]),
            "y": float(nodes_by_id[nid]["y"]),
            "x": float(nodes_by_id[nid]["x"]),
        }
        for nid in ordered
    ])
    remap = dict(zip(ordered, assigned))

    if edges:
        graph.add_edge_attr_key("edge_prob", pl.Float64, 0.0)
        graph.bulk_add_edges([
            {
                "source_id": remap[int(edge["source_id"])],
                "target_id": remap[int(edge["target_id"])],
                "edge_prob": float(edge.get("edge_prob") or 0.0),
            }
            for edge in edges
        ])
    return graph


def read_estimated_n_total(geff_path: Path) -> float:
    """``estimated_number_of_nodes`` from GT GEFF extras -- the node-ratio
    denominator. NaN when absent, which makes adj_edge_jaccard NaN too."""
    try:
        meta = GeffMetadata.read(geff_path)
    except Exception:
        return float("nan")
    value = (meta.extra or {}).get("estimated_number_of_nodes")
    return float(value) if value is not None else float("nan")


geffs = sorted((REPO_DIR / "predictions").glob(f"*/{METHOD}/split_0/*.geff"))
print(f"Found {len(geffs)} prediction graphs to score")
if not geffs:
    raise RuntimeError("No prediction graphs found -- did the predict cell run?")

metric_rows: list[dict[str, object]] = []
stats_rows: list[dict[str, object]] = []

for geff_path in geffs:
    dataset = geff_path.stem
    gt_path = TRAIN_DIR / f"{dataset}.geff"
    if not gt_path.exists():
        print(f"  SKIP {dataset}: no GT at {gt_path}")
        continue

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

    raw_edges: list[dict[str, object]] = []
    for row in graph.edge_attrs().iter_rows(named=True):
        edge_prob = row.get("edge_prob") if hasattr(row, "get") else None
        raw_edges.append({
            "source_id": int(row["source_id"]),
            "target_id": int(row["target_id"]),
            "edge_prob": None if edge_prob is None else float(edge_prob),
        })

    raw_node_count = len(nodes_by_id)
    nodes_by_id, edges, filter_stats = filter_output_graph(
        nodes_by_id, raw_edges, dataset=dataset,
        deepcenter_bundle=DEEPCENTER_VETO_DETECTOR,
    )
    if not nodes_by_id:
        raise AssertionError(f"{dataset}: post-processing removed every node")

    # load_image=False keeps this to metadata + tracks: no volume decode.
    ds = open_dataset(TRAIN_DIR / dataset, require_tracks=True, load_image=False)
    pred_graph = build_pred_graph(nodes_by_id, edges)

    er = compute_metric(
        pred_graph, ds.tracks, scale=ds.scale, max_distance=VAL_MAX_DISTANCE,
    )
    # node_recall needs the matching compute_metric just wrote onto pred_graph.
    recall = (
        compute_node_recall(pred_graph, ds.tracks)
        if pred_graph.num_edges() > 0 and pred_graph.num_nodes() > 0
        else 0.0
    )
    n_total = read_estimated_n_total(gt_path)

    row = {"dataset": dataset, **per_sample_metrics(er, n_total, recall)}
    metric_rows.append(row)

    division_sources: dict[int, int] = {}
    for edge in edges:
        source_id = int(edge["source_id"])
        division_sources[source_id] = division_sources.get(source_id, 0) + 1

    stats_rows.append({
        "dataset": dataset,
        "raw_nodes": raw_node_count,
        "nodes": len(nodes_by_id),
        "raw_edges": filter_stats["raw_edges"],
        "edges": len(edges),
        "division_like_sources": sum(1 for c in division_sources.values() if c >= 2),
        "edge_to_node_ratio": len(edges) / max(len(nodes_by_id), 1),
        "gt_nodes": ds.tracks.num_nodes(),
        "gt_edges": ds.tracks.num_edges(),
        "estimated_n_total": n_total,
        **filter_stats,
    })

    print(
        f"  {dataset}: J={row['edge_jaccard']:.4f} adj={row['adj_edge_jaccard']:.4f} "
        f"ratio={row['total_node_ratio']:+.3f} recall={row['node_recall']:.4f} "
        f"div tp/fp/fn={row['division_tp']}/{row['division_fp']}/{row['division_fn']}"
    )

if not metric_rows:
    raise RuntimeError(
        "Nothing was scored. Every prediction lacked a GT .geff in "
        f"{TRAIN_DIR} -- check that the competition train split is attached."
    )

summary = summarise(metric_rows)

print("\\n" + "=" * 70)
print("VALIDATION SUMMARY   (this is the number to optimise)")
print("=" * 70)
print(f"  datasets scored     : {summary['n']}")
print(f"  edge_jaccard        : {summary['edge_jaccard']:.4f}")
print(f"  adj_edge_jaccard    : {summary['adj_edge_jaccard']:.4f}   <- 0.9 of the score")
print(f"  division_jaccard    : {summary['division_jaccard']:.4f}   "
      f"(TP={summary['division_tp']} FP={summary['division_fp']} FN={summary['division_fn']})")
print(f"  node_recall         : {summary['node_recall']:.4f}")
print(f"  SCORE               : {summary['score']:.4f}")
print("=" * 70)

_div_headroom = 0.1 * (1.0 - (summary["division_jaccard"] if summary["division_jaccard"] == summary["division_jaccard"] else 0.0))
print(f"\\n  division headroom remaining : {_div_headroom:+.4f}")
print(f"  mean total_node_ratio       : "
      f"{sum(r['total_node_ratio'] for r in metric_rows) / len(metric_rows):+.4f}"
      "   (negative already earns a bonus)")

metrics_df = pd.DataFrame(metric_rows).sort_values("dataset").reset_index(drop=True)
metrics_df.to_csv(VAL_METRICS_PATH, index=False)
print(f"\\nWrote {VAL_METRICS_PATH}")

stats = pd.DataFrame(stats_rows).sort_values("dataset").reset_index(drop=True)
stats["predict_minutes_total"] = predict_seconds / 60.0
stats["experiment_tag"] = EXPERIMENT_TAG
stats.to_csv(RUN_STATS_PATH, index=False)
print(f"Wrote {RUN_STATS_PATH}")

with pd.option_context("display.max_columns", None, "display.width", 200):
    print("\\nPer-dataset metrics:")
    print(metrics_df.to_string(index=False))
'''


# --------------------------------------------------------------------------
# Patch functions.
# --------------------------------------------------------------------------

def render_preset_patch(stems: list[str]) -> str:
    """Bake the resolved video list into the preset cell.

    Same hard-fail-on-leftover-token rule as build_v2_notebook.py: an
    unsubstituted placeholder would reach Kaggle as a literal string and the
    run would fail hours later on a video named "__VAL_DATASETS__".
    """
    rendered = PRESET_PATCH.replace("__VAL_DATASETS__", ",".join(stems))
    if "__VAL_DATASETS__" in rendered:
        raise SystemExit("preset patch: unsubstituted __VAL_DATASETS__")
    return rendered


def patch_preset_cell(src: str, patch: str) -> str:
    if "BIOHUB_VAL_MODE" in src:
        raise SystemExit("preset cell already patched")
    anchor = 'print("BIOHUB_PRESET:", BIOHUB_PRESET)'
    if anchor not in src:
        raise SystemExit("preset cell: print anchor not found")
    return src.replace(anchor, patch.strip("\n") + "\n\n" + anchor, 1)


def patch_config_cell(src: str) -> str:
    if "VAL_MODE" in src:
        raise SystemExit("config cell already patched")
    anchor = 'print("Biohub learned UNet + node-transformer + ILP submission")'
    if anchor not in src:
        raise SystemExit("config cell: print anchor not found")
    return src.replace(anchor, CONFIG_PATCH.strip("\n") + "\n\n" + anchor, 1)


def patch_predict_cell(src: str) -> str:
    if "Accelerator guard" in src:
        raise SystemExit("predict cell already patched")
    anchor = "# PATCH: 400ep spatial D4-style detection TTA"
    if anchor not in src:
        raise SystemExit("predict cell: TTA patch anchor not found")
    select_anchor = "test_stems = list_test_stems()"
    if select_anchor not in src:
        raise SystemExit("predict cell: test_stems anchor not found")
    src = src.replace(select_anchor, DATASET_SELECT.strip("\n"), 1)
    return ACCEL_GUARD.strip("\n") + "\n\n" + src


def patch_filter_cell(src: str) -> str:
    """Keep every helper, replace the submission writer with the eval driver."""
    if "build_pred_graph" in src:
        raise SystemExit("filter cell already patched")
    anchor = "DEEPCENTER_VETO_DETECTOR = load_deepcenter_veto_detector()"
    if anchor not in src:
        raise SystemExit("filter cell: DEEPCENTER_VETO_DETECTOR anchor not found")
    head = src.split(anchor, 1)[0]
    if "def filter_output_graph(" not in head:
        raise SystemExit("filter cell: filter_output_graph not above the anchor")
    return head.rstrip("\n") + "\n\n" + EVAL_DRIVER.lstrip("\n")


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.lstrip("\n").splitlines(keepends=True),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="biohub-validation-harness.ipynb")
    parser.add_argument(
        "--datasets", default="tier_a",
        help="tier_a (the 4 public-LB stems, default) | tier_b | all | "
             "comma-separated stems. See validation_sets.py",
    )
    args = parser.parse_args()

    stems = validation_sets.resolve(args.datasets)
    census = validation_sets.summarise(stems)
    if census["missing"]:
        raise SystemExit(
            f"--datasets {args.datasets}: stems absent from train_gt_census.csv "
            f"(so they have no GT to score against): {census['missing']}"
        )
    if census["gt_divisions"] == 0:
        # summarise() drops the division term when no sample has any division,
        # silently turning SCORE into plain adj_edge_jaccard.
        print("WARNING: this set has zero GT divisions -- the 0.1-weighted "
              "division term will be dropped from SCORE entirely.")
    print(f"validation set '{args.datasets}': {census}")

    nb = json.loads(BASELINE.read_text(encoding="utf-8"))
    cells = nb["cells"]

    for index, patch in (
        (PRESET_CELL, lambda src: patch_preset_cell(src, render_preset_patch(stems))),
        (CONFIG_CELL, patch_config_cell),
        (PREDICT_CELL, patch_predict_cell),
        (FILTER_CELL, patch_filter_cell),
    ):
        cell = cells[index]
        if cell["cell_type"] != "code":
            raise SystemExit(f"cell {index} is {cell['cell_type']}, expected code")
        cell["source"] = patch("".join(cell["source"])).splitlines(keepends=True)

    # Swap the two markdown cells whose titles no longer describe the notebook.
    for index, text in ((HEADER_CELL, HEADER_MD), (WRITER_MD_CELL, EVAL_MD)):
        if cells[index]["cell_type"] != "markdown":
            raise SystemExit(f"cell {index} is not markdown")
        cells[index] = md(text)

    # Probe cells go after setup so they report before the long inference run.
    cells[SETUP_CELL + 1:SETUP_CELL + 1] = [md(PROBE_MD), code(PROBE_SRC)]

    for cell in cells:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    out_path = HERE / args.out
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_path} ({out_path.stat().st_size:,} bytes)")
    print(f"cells: {len(cells)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
