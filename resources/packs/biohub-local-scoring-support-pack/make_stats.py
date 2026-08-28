"""Compute the derived per-dataset ground-truth statistics table (aggregate summaries only, no raw data).

Run it against the train mount to regenerate dataset_stats.csv over all datasets:
    python make_stats.py /kaggle/input/competitions/biohub-cell-tracking-during-development/train dataset_stats.csv
Every number is a count or a median read from the small ground-truth graphs; no node coordinates or images
are written, so the output is a transformative summary, not the competition data.
"""
from __future__ import annotations
import glob
import os
import sys

import pandas as pd
import tracksdata as td
from geff import GeffMetadata

NID = td.DEFAULT_ATTR_KEYS.NODE_ID


def _load(geff_path):
    res = td.graph.IndexedRXGraph.from_geff(geff_path)
    return res[0] if isinstance(res, tuple) else res


def _scale(geff_path):
    try:
        d = {a.name: a.scale for a in GeffMetadata.read(geff_path).axes}
        return d.get("z"), d.get("y"), d.get("x")
    except Exception:
        return None, None, None


def _n_true(geff_path):
    try:
        v = (GeffMetadata.read(geff_path).extra or {}).get("estimated_number_of_nodes")
        return float(v) if v is not None else float("nan")
    except Exception:
        return float("nan")


def build_stats(gt_dir):
    rows = []
    for p in sorted(glob.glob(os.path.join(gt_dir, "*.geff"))):
        p = p.replace("\\", "/").rstrip("/")
        if not os.path.isdir(os.path.join(p, "nodes")):
            continue
        name = os.path.basename(p)[:-5]
        g = _load(p)
        tt = g.node_attrs(attr_keys=[NID, "t"])["t"].to_list()
        n_frames = (max(tt) - min(tt) + 1) if tt else 0
        sz, sy, sx = _scale(p)
        n_true = _n_true(p)
        n_nodes = g.num_nodes()
        rows.append(dict(dataset=name, n_nodes=n_nodes, n_edges=g.num_edges(),
                         n_divisions=len(list(g.dividing_nodes())), n_timepoints=n_frames,
                         scale_z=sz, scale_y=sy, scale_x=sx, estimated_number_of_nodes=n_true,
                         nodes_per_timepoint=round(n_nodes / n_frames, 3) if n_frames else None))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    gt_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    out = sys.argv[2] if len(sys.argv) > 2 else "dataset_stats.csv"
    df = build_stats(gt_dir)
    df.to_csv(out, index=False)
    print(f"wrote {out}: {len(df)} datasets, {int(df.n_divisions.sum())} divisions total, "
          f"median {int(df.n_nodes.median())} nodes/dataset")
