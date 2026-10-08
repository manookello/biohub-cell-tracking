"""detcap: the detection-admission table, built offline from a biohub-cap2 run.

The 0.953 admits extra nodes from the detector's sub-threshold peaks in two places --
readmit (peaks scoring >= 0.965 next to an open track end) and gap-fill (peaks >= 0.5 along
a bridge) -- and both rank peaks by the raw detector score read from the per-film cache.
detcap is the table for learning a better ranking: one row per >= 0.3 peak that is free
(not within FREE_UM of a node of the raw graph, i.e. what the pool can actually offer).

    features  224-d frozen U-Net features at the peak, its raw score, distance to the nearest
              raw-graph node at t, t-1, t+1 (um), peak count within 4 um at t-1 / t+1
    label     1  the peak is within MATCH_UM of a GT node no raw-graph node covers
                 (a real cell the pipeline missed)
              0  dense-GT films: within MATCH_UM of no GT node, or of a GT node already
                 covered (a duplicate); sparse films: duplicates only
             -1  unjudgeable on sparse GT

At inference the head's probabilities replace the cache's `low_score` rank for rank
(the k-th most probable peak gets the k-th highest stock score), so every threshold admits
exactly as many peaks as before -- only better-chosen ones.

    python detcap.py kaggle_out/cap2_a/cap2 kaggle_out/cap2_b/cap2 --out kaggle_out/detcap
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

VOXEL_UM = np.array([1.625, 0.40625, 0.40625])
DOWNSAMPLE = np.array([1.0, 4.0, 4.0])
FREE_UM = 2.0          # the 0.953's GAPFILL_EXCLUDE_UM
MATCH_UM = 4.0
COVER_UM = 7.0         # the scorer's node-match radius
FEAT_NAMES = ["score", "d_node_t", "d_node_tm1", "d_node_tp1", "n_peaks_tm1", "n_peaks_tp1"]


def _load_pickle(path: Path):
    with gzip.open(path, "rb") as handle:
        return pickle.load(handle)


def dense_film(stem: str) -> bool:
    return stem.split("_")[0].startswith("zs")


def _hungarian_within(a: np.ndarray, b: np.ndarray, radius: float) -> dict[int, int]:
    if not len(a) or not len(b):
        return {}
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    big = radius * 1000 + 1
    rows, cols = linear_sum_assignment(np.where(cost <= radius, cost, big))
    return {int(r): int(c) for r, c in zip(rows, cols) if cost[r, c] <= radius}


def build_film(stem: str, sidecar: dict, raw_nodes: dict, gt: tuple | None) -> dict:
    low_grid = sidecar["low_coords"].astype(np.float64).reshape(-1, 4)
    t_low = low_grid[:, 0].astype(np.int64)
    low_um = low_grid[:, 1:] * DOWNSAMPLE * VOXEL_UM
    score = sidecar["low_score"].astype(np.float32).reshape(-1)
    feats = sidecar["low_features"].astype(np.float16).reshape(-1, 224)
    node_t = np.array([int(n["t"]) for n in raw_nodes.values()], dtype=np.int64)
    node_um = np.array([[float(n["z"]), float(n["y"]), float(n["x"])] for n in raw_nodes.values()]).reshape(-1, 3) * VOXEL_UM
    trees = {t: cKDTree(node_um[node_t == t]) for t in np.unique(node_t)}
    peak_trees = {t: cKDTree(low_um[t_low == t]) for t in np.unique(t_low)}

    def nearest(t, pts):
        tree = trees.get(int(t))
        return tree.query(pts, k=1)[0] if tree is not None and tree.n else np.full(len(pts), 99.0)

    def count(t, pts):
        tree = peak_trees.get(int(t))
        return np.array([len(v) for v in tree.query_ball_point(pts, r=4.0)]) if tree is not None else np.zeros(len(pts))

    geo = np.zeros((len(score), len(FEAT_NAMES)), dtype=np.float32)
    geo[:, 0] = score
    for t in np.unique(t_low):
        m = t_low == t
        geo[m, 1] = np.minimum(nearest(t, low_um[m]), 99.0)
        geo[m, 2] = np.minimum(nearest(t - 1, low_um[m]), 99.0)
        geo[m, 3] = np.minimum(nearest(t + 1, low_um[m]), 99.0)
        geo[m, 4] = count(t - 1, low_um[m])
        geo[m, 5] = count(t + 1, low_um[m])
    free = geo[:, 1] > FREE_UM

    label = np.full(len(score), -1, dtype=np.int8)
    if gt is not None:
        gt_nodes = gt[0]
        g_ids = np.array(list(gt_nodes), dtype=np.int64)
        g_t = np.array([gt_nodes[i][0] for i in g_ids], dtype=np.int64)
        g_um = np.array([gt_nodes[i][1:] for i in g_ids], dtype=np.float64).reshape(-1, 3) * VOXEL_UM
        dense = dense_film(stem)
        for t in np.unique(t_low):
            m = np.nonzero((t_low == t) & free)[0]
            gm = np.nonzero(g_t == t)[0]
            if not len(m):
                continue
            covered = np.zeros(len(gm), dtype=bool)
            if len(gm) and int(t) in trees and trees[int(t)].n:
                covered = trees[int(t)].query(g_um[gm], k=1)[0] <= COVER_UM
            match = _hungarian_within(low_um[m], g_um[gm], MATCH_UM)
            for a, row in enumerate(m):
                g = match.get(a)
                if g is not None:
                    label[row] = 0 if covered[g] else 1
                elif dense:
                    label[row] = 0
                elif len(gm):
                    # sparse GT: a free peak near a covered GT node but unmatched is a duplicate
                    d = np.linalg.norm(g_um[gm] - low_um[row], axis=1)
                    if (covered & (d <= MATCH_UM)).any():
                        label[row] = 0
    keep = free
    return {"t": t_low[keep], "um": low_um[keep].astype(np.float32), "grid": low_grid[keep].astype(np.int16),
            "features": feats[keep], "geo": geo[keep], "label": label[keep]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cap2_dirs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = []
    for root in args.cap2_dirs:
        gt = _load_pickle(root / "gt.pkl.gz")
        for graph_path in sorted((root / "graphs").glob("*.pkl.gz")):
            stem = graph_path.name[:-len(".pkl.gz")]
            raw_nodes = _load_pickle(graph_path)["raw"]["nodes_by_id"]
            with np.load(root / "sidecar" / f"{stem}.npz") as data:
                sidecar = {k: data[k] for k in data.files}
            film = build_film(stem, sidecar, raw_nodes, gt.get(stem))
            np.savez_compressed(args.out / f"{stem}.npz", **film, feat_names=np.array(FEAT_NAMES))
            lab = film["label"]
            summary.append({"stem": stem, "free_peaks": int(len(lab)), "pos": int((lab == 1).sum()),
                            "neg": int((lab == 0).sum()), "unjudged": int((lab == -1).sum())})
            print(json.dumps(summary[-1]), flush=True)
    (args.out / "DETCAP_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
