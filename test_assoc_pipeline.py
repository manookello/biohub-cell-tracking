"""End-to-end test of relink_replay.py, assoccap.py and train_assoc_head.py on synthetic cap2 output.

Synthetic films: cells in tight clusters swirl so that motion-nearest linking swaps
neighbours, while each cell's 224-d feature carries a per-track identity (plus noise) --
the situation the association head is meant to fix. Competition-like films ("6bba_*",
"44b6_*") get sparse GT (a third of the tracks), crops ("zs03_*", "zs05_*") dense GT.
The fake cap2 output is produced by the REAL 0.953 motion_relink_edges (lifted by
relink_replay), exactly as the kernel's wrapper would record it.

Checks: the 0.953 relink lifts and replays exactly; labels follow the official rule
(sparse films have unjudged rows, dense films none); features map to nodes; the head
trains and, replayed through the stock relink on held-out films, beats the stock relink.

    python test_assoc_pipeline.py
"""

from __future__ import annotations

import gzip
import json
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np

import assoccap
import relink_replay
import train_assoc_head

failures: list[str] = []
VOXEL = np.array([1.625, 0.40625, 0.40625])


def check(label: str, condition: bool, detail: str = "") -> bool:
    print(f"  {'PASS' if condition else 'FAIL'}  {label} {'' if condition else detail}")
    if not condition:
        failures.append(label)
    return bool(condition)


def dump(path: Path, payload) -> None:
    with gzip.open(path, "wb") as handle:
        pickle.dump(payload, handle, protocol=4)


def synth_film(ns, rng, n_clusters=14, per=4, frames=6, gt_frac=1.0):
    ident = rng.normal(0, 1, (n_clusters * per, 224)).astype(np.float32)
    centres = rng.uniform(15, 85, (n_clusters, 3))
    phase = rng.uniform(0, 2 * np.pi, (n_clusters, per))
    nodes, coords, feats, truth, gt_nodes = {}, [], [], [], {}
    tracked = set(rng.choice(n_clusters * per, max(1, int(n_clusters * per * gt_frac)), replace=False).tolist())
    prev = {}
    nid = 0
    for t in range(frames):
        for c in range(n_clusters):
            for k in range(per):
                cell = c * per + k
                ang = phase[c, k] + 0.9 * t          # swirl: neighbours cross paths
                p_um = centres[c] + np.array([0.0, 3.2 * np.cos(ang), 3.2 * np.sin(ang)]) + np.array([0, 1.0, 0.5]) * t
                vox = (p_um / VOXEL).astype(np.float32)
                nodes[nid] = (t, float(vox[0]), float(vox[1]), float(vox[2]))
                coords.append([t, *vox])
                feats.append(ident[cell] + rng.normal(0, 0.3, 224))
                if cell in tracked:
                    gt_nodes[nid] = nodes[nid]
                    if cell in prev:
                        truth.append((prev[cell], nid))
                prev[cell] = nid
                nid += 1
    call = {"nodes": nodes, "learned_edge_probs": {}, "out": []}
    call["out"] = relink_replay.replay(ns, call)
    coords = np.array(coords, dtype=np.float32)
    grid = coords.copy()
    grid[:, 1:] /= np.array([1.0, 4.0, 4.0], dtype=np.float32)
    sidecar = {"coords": coords, "det_coords": grid, "det_refined": grid, "det_features": np.array(feats, np.float16),
               "low_coords": np.zeros((0, 4), np.int16), "low_score": np.zeros(0, np.float32),
               "low_features": np.zeros((0, 224), np.float16), "cand_src": np.zeros(0, np.int32),
               "cand_tgt": np.zeros(0, np.int32), "cand_prob": np.zeros(0, np.float32), "admitted": np.zeros((0, 4))}
    graphs = {"raw": {}, "relink_calls": [call], "final": {}}
    return graphs, sidecar, (gt_nodes, truth, float(len(nodes)))


def main() -> int:
    ns = relink_replay.load()
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        cap = tmp / "cap2"
        for sub in ("graphs", "sidecar"):
            (cap / sub).mkdir(parents=True)
        gt = {}
        stems = ([f"6bba_f{i}" for i in range(4)] + [f"44b6_f{i}" for i in range(3)]
                 + [f"zs03_c{i}" for i in range(3)] + [f"zs05_c{i}" for i in range(2)])
        for stem in stems:
            graphs, sidecar, g = synth_film(ns, rng, gt_frac=0.35 if not stem.startswith("zs") else 1.0)
            dump(cap / "graphs" / f"{stem}.pkl.gz", graphs)
            np.savez_compressed(cap / "sidecar" / f"{stem}.npz", **sidecar)
            gt[stem] = g
        dump(cap / "gt.pkl.gz", gt)
        (cap / "CAP2_INDEX.json").write_text(json.dumps({"constants": relink_replay.notebook_constants()}, default=str))

        print("\nassoccap")
        rc = assoccap.main([str(cap), "--out", str(tmp / "tables")])
        summary = json.loads((tmp / "tables" / "ASSOCCAP_SUMMARY.json").read_text())
        check("exact-replay gate passes on every film", rc == 0 and all(s["gate_ok"] for s in summary))
        check("every node gets its detection features", all(s["feat_missing"] == 0 for s in summary))
        with np.load(tmp / "tables" / "6bba_f0.npz") as f:
            lab = f["row_label"]
        with np.load(tmp / "tables" / "zs03_c0.npz") as f:
            lab_dense = f["row_label"]
        check("sparse film: positives, scored negatives and unjudged rows",
              (lab == 1).any() and (lab == 0).any() and (lab == -1).any())
        check("dense crop: every row judged", (lab_dense >= 0).all())
        stock_err = sum(s["stock_errors"] for s in summary)
        check("the synthetic swirl makes the stock relink swap neighbours", stock_err > 0, f"{stock_err}")

        print("\ntrain + relink replay on held-out films")
        films = train_assoc_head.load_tables(tmp / "tables")
        cap2 = train_assoc_head.load_cap2([cap])
        res = train_assoc_head.evaluate_fold("comp+crops->zs05", films, cap2,
                                             [s for s in stems if not s.startswith("zs05")],
                                             [s for s in stems if s.startswith("zs05")], epochs=25)
        check("the head beats the stock relink on held-out films (relink-stage Jaccard)",
              res["delta"] > 0.02 and res["films_worse"] == 0, f"{res}")
        final = tmp / "assochead.pt"
        assert train_assoc_head.main(["--tables", str(tmp / "tables"), "--cap2", str(cap), "--epochs", "5",
                                      "--final", str(final)]) == 0
        import torch
        saved = torch.load(final, map_location="cpu", weights_only=False)
        check("final head saved with its feature layout and bonus",
              saved["n_in"] == 224 * 2 + len(assoccap.GEO_NAMES) and "bonus" in saved)
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all association-pipeline checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
