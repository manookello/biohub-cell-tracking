"""Score a cell-tracking submission against the train ground truth with the exact competition metric.

This wraps the organisers' own scoring package (github.com/royerlab/kaggle-cell-tracking-competition,
BSD 3-Clause, vendored under tracking_cellmot/ with its LICENSE), so the number you get here is the number
the leaderboard computes, not a reimplementation that might drift. It runs on the small ground-truth graphs
only, so no images are needed and it finishes in seconds on CPU.

Setup on Kaggle (internet on, since this is a local-dev helper, not a submission):
    import numpy as np, subprocess, sys
    NPV = np.__version__                     # pin numpy so the install cannot break the image ABI
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tracksdata==0.1.0rc6", "polars", "geff",
                    f"numpy=={NPV}"])
Then:
    from local_score import local_score
    summary, rows = local_score("my_train_submission.csv", TRAIN_DIR)
    print(summary["score"])                  # the exact metric on the train split

submission : a pandas DataFrame or a path to a submission.csv with columns
             dataset,row_type,node_id,t,z,y,x,source_id,target_id (a leading id index column is ignored).
gt_dir     : the directory holding one {dataset}.geff per dataset (the train mount).
Returns (summary_dict, per_dataset_dataframe); summary_dict["score"] is adjusted_edge_jaccard + 0.1 * division_jaccard.
Scores can exceed 1.0 because the labels are sparse; treat 1.0 as a soft reference, not a ceiling.
"""
from __future__ import annotations
import glob
import os

import numpy as np
import pandas as pd
import polars as pl
import tracksdata as td
from geff import GeffMetadata

from tracking_cellmot.metrics import evaluate, per_sample_metrics, summarise, node_recall

DEFAULT_SCALE = (1.625, 0.40625, 0.40625)   # z, y, x microns per voxel
MAX_DISTANCE = 7.0                          # microns, the matching radius the scorer uses
NID = td.DEFAULT_ATTR_KEYS.NODE_ID


def _load_gt(geff_path):
    res = td.graph.IndexedRXGraph.from_geff(geff_path)
    return res[0] if isinstance(res, tuple) else res


def _geff_roots(gt_dir):
    # geffs sit one level under the train mount, next to the matching .zarr; a shallow glob avoids
    # descending into the large image chunk trees, which the official scorer also skips.
    roots = {}
    for p in glob.glob(os.path.join(gt_dir, "*.geff")):
        dd = p.replace("\\", "/").rstrip("/")
        if os.path.isdir(os.path.join(dd, "nodes")):
            roots[os.path.basename(dd)[:-5]] = dd
    return roots


def _scale_from_geff(geff_path):
    # the official scorer reads each dataset's voxel scale from its metadata; fall back to the fixed default
    try:
        d = {a.name: a.scale for a in GeffMetadata.read(geff_path).axes}
        return (d["z"], d["y"], d["x"])
    except Exception:
        return DEFAULT_SCALE


def _n_true(geff_path):
    try:
        v = (GeffMetadata.read(geff_path).extra or {}).get("estimated_number_of_nodes")
        return float(v) if v is not None else float("nan")
    except Exception:
        return float("nan")


def _pred_from_rows(node_rows, edge_rows):
    g = td.graph.InMemoryGraph()
    for k in ("z", "y", "x"):
        g.add_node_attr_key(k, pl.Float64, -999999.0)
    nr = pl.DataFrame({"t": node_rows["t"].astype("int64"), "z": node_rows["z"].astype("float64"),
                       "y": node_rows["y"].astype("float64"), "x": node_rows["x"].astype("float64")})
    assigned = g.bulk_add_nodes(nr.to_dicts())
    idmap = dict(zip(node_rows["node_id"].tolist(), assigned))
    keep = edge_rows["source_id"].isin(set(idmap)) & edge_rows["target_id"].isin(set(idmap))
    er = edge_rows[keep]
    n_dropped = int((~keep).sum())
    if len(er):
        g.bulk_add_edges([{"source_id": idmap[s], "target_id": idmap[t]}
                          for s, t in zip(er["source_id"], er["target_id"])])
    return g, n_dropped


def local_score(submission, gt_dir, max_distance=MAX_DISTANCE, scale=None):
    df = pd.read_csv(submission) if isinstance(submission, str) else submission
    roots = _geff_roots(gt_dir)
    rows, named = [], []
    for dataset, grp in df.groupby("dataset"):
        if dataset not in roots:
            continue
        nodes = grp[grp["row_type"] == "node"]
        edges = grp[grp["row_type"] == "edge"]
        pred, n_dropped = _pred_from_rows(nodes, edges)
        if n_dropped:
            print(f"  {dataset}: dropped {n_dropped} edge(s) whose endpoint was not declared as a node")
        gt = _load_gt(roots[dataset])
        ds_scale = scale if scale is not None else _scale_from_geff(roots[dataset])
        er = evaluate(pred, gt, scale=ds_scale, max_distance=max_distance)
        rec = node_recall(pred, gt) if pred.num_edges() and pred.num_nodes() else 0.0
        row = per_sample_metrics(er, _n_true(roots[dataset]), rec)
        rows.append(row); named.append({"dataset": dataset, **row})
    return summarise(rows), pd.DataFrame(named)
