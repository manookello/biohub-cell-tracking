"""assoccap: the candidate-association table, built offline from a biohub-cap2 run.

For every film, from `cap2/graphs/<stem>.pkl.gz` (the last relink call: the node set and
probabilities the 0.953's Hungarian relink actually faced), `cap2/sidecar/<stem>.npz`
(224-d frozen U-Net features for every detection and >=0.3 peak, transformer
probabilities for every candidate pair > 0.01) and `cap2/gt.pkl.gz`:

    nodes   id, t, position (um), feature row (224, f16), feature source (det / low / none)
    rows    one per (source i at t, candidate j at t+1) with raw <= CAND_UM or
            flow-motion <= CAND_UM (a superset of every pair the relink's gates admit),
            capped at the MAX_CAND nearest by motion; geometry, transformer probability,
            ILP-kept probability, whether the stock relink chose it
    label   1  the matched GT pair is a GT edge
            0  scored by the official rule (source's GT node has a GT child, or target's
               GT node has a GT parent) and not a GT edge -- includes the ~7 um neighbour swaps
           -1  unjudgeable (sparse GT): never used for training

Written to `<out>/<stem>.npz`. Features are stored once per node; rows index them.

    python assoccap.py kaggle_out/cap2_a/cap2 kaggle_out/cap2_b/cap2 --out kaggle_out/assoccap
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import relink_replay

CAND_UM = 11.0          # >= the relaxed gate (10 um) and the flow-tight gate (7 um)
MAX_CAND = 8
FLOW_K, FLOW_RADIUS_UM, FLOW_EXCLUDE_UM = 12, 40.0, 1.5   # the 0.953's flow field settings
GEO_NAMES = ["raw_um", "motion_um", "dz_um", "dy_um", "dx_um", "flow_z", "flow_y", "flow_x", "flow_ok",
             "rank_by_motion", "rank_as_target", "n_candidates", "cand_prob", "ilp_prob", "ilp_kept",
             "feat_ok_i", "feat_ok_j"]


def _load_pickle(path: Path):
    with gzip.open(path, "rb") as handle:
        return pickle.load(handle)


def node_features(sidecar: dict, downsample: np.ndarray, nodes: dict[int, tuple]) -> tuple[np.ndarray, np.ndarray]:
    """Feature row per node: exact match to a detection (the float32 coords build_graph got),
    else to a low-detection peak (readmitted nodes carry int16 voxel coords), else none."""
    coords = sidecar["coords"].astype(np.float32)
    det_index = {(int(c[0]), float(c[1]), float(c[2]), float(c[3])): k for k, c in enumerate(coords)}
    low_vox = (sidecar["low_coords"][:, 1:].astype(np.float64) * downsample).astype(np.int64) if len(sidecar["low_coords"]) else np.zeros((0, 3), np.int64)
    low_index = {(int(sidecar["low_coords"][k, 0]), *map(int, low_vox[k])): k for k in range(len(low_vox))}
    feats = np.zeros((len(nodes), 224), dtype=np.float16)
    source = np.zeros(len(nodes), dtype=np.int8)  # 1 det, 2 low, 0 none
    for row, (t, z, y, x) in enumerate(nodes.values()):
        k = det_index.get((int(t), float(np.float32(z)), float(np.float32(y)), float(np.float32(x))))
        if k is not None and k < len(sidecar["det_features"]):
            feats[row], source[row] = sidecar["det_features"][k], 1
            continue
        k = low_index.get((int(t), int(round(z)), int(round(y)), int(round(x))))
        if k is not None:
            feats[row], source[row] = sidecar["low_features"][k], 2
    return feats, source


def build_film(ns: dict, graphs: dict, sidecar: dict, gt: tuple | None, downsample: np.ndarray) -> dict:
    return build_rows(ns, graphs["relink_calls"][-1], sidecar, gt, downsample)


def build_rows(ns: dict, call: dict, sidecar: dict, gt: tuple | None, downsample: np.ndarray) -> dict:
    """call: {"nodes": {id: (t, z, y, x)}, "learned_edge_probs": {...}, "out": stock relink edges}.
    gt=None (inference): every row is labelled -1."""
    ids = np.array(sorted(call["nodes"]), dtype=np.int64)
    nodes = {int(i): call["nodes"][int(i)] for i in ids}
    voxel = np.array(ns["VOXEL_SCALE_UM"], dtype=np.float64)
    tzyx = np.array([nodes[int(i)] for i in ids], dtype=np.float64)
    t = tzyx[:, 0].astype(np.int64)
    pos = tzyx[:, 1:] * voxel
    row_of = {int(i): r for r, i in enumerate(ids)}
    feats, feat_src = node_features(sidecar, downsample, nodes)

    # transformer probabilities: sidecar indices are rows of `coords`, i.e. detections
    coords = sidecar["coords"].astype(np.float32)
    det_row = {(int(c[0]), float(c[1]), float(c[2]), float(c[3])): k for k, c in enumerate(coords)}
    node_det = np.full(len(ids), -1, dtype=np.int64)
    for r, i in enumerate(ids):
        tt, z, y, x = nodes[int(i)]
        node_det[r] = det_row.get((int(tt), float(np.float32(z)), float(np.float32(y)), float(np.float32(x))), -1)
    cand = {(int(s), int(g)): float(p) for s, g, p in zip(sidecar["cand_src"], sidecar["cand_tgt"], sidecar["cand_prob"])}
    ilp = {(int(s), int(g)): float(p) for (s, g), p in call["learned_edge_probs"].items()}
    chosen = {(int(e["source_id"]), int(e["target_id"])) for e in call["out"]}

    # flow field from the stock relink's own choices (the 0.953 builds it the same way)
    disp_src = np.array([pos[row_of[s]] for s, g in chosen if s in row_of and g in row_of]).reshape(-1, 3)
    disp = np.array([pos[row_of[g]] - pos[row_of[s]] for s, g in chosen if s in row_of and g in row_of]).reshape(-1, 3)
    src_t = np.array([t[row_of[s]] for s, g in chosen if s in row_of and g in row_of], dtype=np.int64)

    # GT labels by the official rule
    if gt is not None:
        pred_plain = {int(i): tuple(nodes[int(i)]) for i in ids}
        gt_nodes, gt_edges, _t_true = gt
        p2g, _ = ns["match_nodes_bipartite"](pred_plain, gt_nodes, max_dist=7.0)
        gt_set, out_valid, in_valid = relink_replay.gt_index(gt_nodes, gt_edges)
    else:
        p2g, gt_set, out_valid, in_valid = {}, set(), set(), set()

    rows_src, rows_tgt, geo, label = [], [], [], []
    frames = sorted(set(t.tolist()))
    for tt in frames:
        src_rows = np.nonzero(t == tt)[0]
        tgt_rows = np.nonzero(t == tt + 1)[0]
        if not len(src_rows) or not len(tgt_rows):
            continue
        same_t = src_t == tt
        field = cKDTree(disp_src[same_t]) if same_t.sum() >= 4 else None
        field_disp = disp[same_t]
        tgt_tree = cKDTree(pos[tgt_rows])
        predicted = pos[src_rows].copy()
        flow_ok = np.zeros(len(src_rows), dtype=bool)
        if field is not None:
            k = min(FLOW_K + 1, int(same_t.sum()))
            dist, idx = field.query(pos[src_rows], k=k, distance_upper_bound=FLOW_RADIUS_UM)
            dist, idx = np.atleast_2d(dist), np.atleast_2d(idx)
            for a in range(len(src_rows)):
                keep = np.isfinite(dist[a]) & (dist[a] >= FLOW_EXCLUDE_UM)
                use = idx[a][keep][:FLOW_K]
                if use.size:
                    predicted[a] += np.median(field_disp[use], axis=0)
                    flow_ok[a] = True
        near_raw = tgt_tree.query_ball_point(pos[src_rows], r=CAND_UM)
        near_pred = tgt_tree.query_ball_point(predicted, r=CAND_UM)
        frame_rows = []
        for a, sr in enumerate(src_rows):
            options = sorted(set(near_raw[a]) | set(near_pred[a]))
            if not options:
                continue
            tr = tgt_rows[options]
            motion = np.linalg.norm(pos[tr] - predicted[a], axis=1)
            order = np.argsort(motion, kind="stable")[:MAX_CAND]
            for rank, o in enumerate(order):
                frame_rows.append((sr, tr[o], motion[o], rank, len(options), predicted[a] - pos[sr], flow_ok[a]))
        # rank of each source among the sources competing for the same target
        by_target: dict[int, list] = {}
        for fr in frame_rows:
            by_target.setdefault(int(fr[1]), []).append(fr[2])
        for sr, tr, motion, rank, n_opt, flow, fok in frame_rows:
            s_id, g_id = int(ids[sr]), int(ids[tr])
            delta = pos[tr] - pos[sr]
            ds, dg = int(node_det[sr]), int(node_det[tr])
            gs, gg = p2g.get(s_id), p2g.get(g_id)
            if gs is not None and gg is not None and (gs, gg) in gt_set:
                lab = 1
            elif (gs is not None and gs in out_valid) or (gg is not None and gg in in_valid):
                lab = 0
            else:
                lab = -1
            rows_src.append(sr)
            rows_tgt.append(tr)
            label.append(lab)
            geo.append([np.linalg.norm(delta), motion, *delta, *flow, float(fok), rank,
                        int(np.sum(np.array(by_target[int(tr)]) < motion)), n_opt,
                        cand.get((ds, dg), 0.0) if ds >= 0 and dg >= 0 else 0.0,
                        ilp.get((s_id, g_id), 0.0), float((s_id, g_id) in ilp),
                        float(feat_src[sr] > 0), float(feat_src[tr] > 0)])
    return {
        "node_ids": ids, "node_t": t, "node_pos_um": pos.astype(np.float32), "node_features": feats,
        "node_feature_source": feat_src,
        "row_src": np.array(rows_src, dtype=np.int32), "row_tgt": np.array(rows_tgt, dtype=np.int32),
        "row_geo": np.array(geo, dtype=np.float32).reshape(-1, len(GEO_NAMES)),
        "row_label": np.array(label, dtype=np.int8),
        "row_stock_chosen": np.array([(int(ids[s]), int(ids[g])) in chosen for s, g in zip(rows_src, rows_tgt)], dtype=bool),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cap2_dirs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = []
    for root in args.cap2_dirs:
        index = json.loads((root / "CAP2_INDEX.json").read_text())
        ns = relink_replay.load(index.get("constants"))
        gt = _load_pickle(root / "gt.pkl.gz")
        downsample = np.array([1.0, 4.0, 4.0])
        for graph_path in sorted((root / "graphs").glob("*.pkl.gz")):
            stem = graph_path.name[:-len(".pkl.gz")]
            graphs = _load_pickle(graph_path)
            problems = relink_replay.gate(ns, graphs["relink_calls"])
            with np.load(root / "sidecar" / f"{stem}.npz") as data:
                sidecar = {k: data[k] for k in data.files}
            film = build_film(ns, graphs, sidecar, gt[stem], downsample)
            np.savez_compressed(args.out / f"{stem}.npz", **film, geo_names=np.array(GEO_NAMES))
            lab = film["row_label"]
            summary.append({"stem": stem, "gate_ok": not problems, "gate": problems, "nodes": len(film["node_ids"]),
                            "feat_missing": int((film["node_feature_source"] == 0).sum()), "rows": len(lab),
                            "pos": int((lab == 1).sum()), "neg": int((lab == 0).sum()),
                            "stock_errors": int(((lab == 0) & film["row_stock_chosen"]).sum())})
            print(json.dumps(summary[-1]), flush=True)
    (args.out / "ASSOCCAP_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    bad = [s["stem"] for s in summary if not s["gate_ok"]]
    print(f"{len(summary)} films; exact-replay gate failed on {len(bad)}: {bad[:5]}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
