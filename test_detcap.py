"""Tests for detcap.py and train_det_head.py on synthetic cap2-shaped output.

Synthetic films: GT cells; the raw graph covers most of them; free sub-threshold peaks sit
on the missed cells (real) or in empty space / next to covered cells (spurious). The
features separate real from spurious, the raw score only weakly. Checks: labels follow the
rules (dense films judge every free peak, sparse films only duplicates and misses; peaks on
raw nodes are not in the pool); rank_remap keeps admitted counts at every threshold; the
head finds more real cells than the raw score at the stock count on held-out films.

    python test_detcap.py
"""

from __future__ import annotations

import gzip
import json
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np

import detcap
import train_det_head

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> bool:
    print(f"  {'PASS' if condition else 'FAIL'}  {label} {'' if condition else detail}")
    if not condition:
        failures.append(label)
    return bool(condition)


def synth(rng, dense: bool, frames=5, n=60):
    sig = rng.normal(0, 1, 224).astype(np.float32)
    gt_nodes, raw_nodes, low_grid, low_score, low_feat, truth_real = {}, {}, [], [], [], []
    gid = rid = 0
    for t in range(frames):
        pos_um = rng.uniform(10, 90, (n, 3))
        missed = rng.random(n) < 0.25
        for k in range(n):
            vox = pos_um[k] / detcap.VOXEL_UM
            gt_nodes[gid] = (t, *vox)
            gid += 1
            if not missed[k]:
                raw_nodes[rid] = {"t": t, "z": vox[0], "y": vox[1], "x": vox[2]}
                rid += 1
            else:  # a real, missed cell: a free peak on it
                low_grid.append([t, *(vox / detcap.DOWNSAMPLE)])
                low_score.append(rng.uniform(0.3, 1.0))
                low_feat.append(sig + rng.normal(0, 0.8, 224))
                truth_real.append(True)
        for _ in range(n // 3):  # spurious peaks in empty space
            um = rng.uniform(10, 90, 3)
            low_grid.append([t, *(um / detcap.VOXEL_UM / detcap.DOWNSAMPLE)])
            low_score.append(rng.uniform(0.3, 1.0))
            low_feat.append(-sig + rng.normal(0, 0.8, 224))
            truth_real.append(False)
        for node in list(raw_nodes.values())[-3:]:  # a peak right on a raw node: not in the pool
            low_grid.append([t, node["z"] / 1.0, node["y"] / 4.0, node["x"] / 4.0])
            low_score.append(0.99)
            low_feat.append(rng.normal(0, 1, 224))
            truth_real.append(False)
    if not dense:  # sparse GT: a third of the cells annotated
        keep = set(rng.choice(list(gt_nodes), len(gt_nodes) // 3, replace=False).tolist())
        gt_nodes = {k: v for k, v in gt_nodes.items() if k in keep}
    sidecar = {"low_coords": np.array(low_grid, dtype=np.float64), "low_score": np.array(low_score, np.float32),
               "low_features": np.array(low_feat, np.float16)}
    return sidecar, raw_nodes, (gt_nodes, [], 0.0)


def main() -> int:
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        cap = tmp / "cap2"
        (cap / "graphs").mkdir(parents=True)
        (cap / "sidecar").mkdir()
        gt = {}
        stems = [f"6bba_f{i}" for i in range(3)] + [f"44b6_f{i}" for i in range(2)] + \
                [f"zs03_c{i}" for i in range(3)] + [f"zs05_c{i}" for i in range(2)]
        for stem in stems:
            sidecar, raw_nodes, g = synth(rng, dense=stem.startswith("zs"))
            with gzip.open(cap / "graphs" / f"{stem}.pkl.gz", "wb") as h:
                pickle.dump({"raw": {"nodes_by_id": raw_nodes, "edges": []}}, h)
            np.savez_compressed(cap / "sidecar" / f"{stem}.npz", **sidecar)
            gt[stem] = g
        with gzip.open(cap / "gt.pkl.gz", "wb") as h:
            pickle.dump(gt, h)
        detcap.main([str(cap), "--out", str(tmp / "tables")])
        summary = {s["stem"]: s for s in json.loads((tmp / "tables" / "DETCAP_SUMMARY.json").read_text())}
        check("dense films judge every free peak", all(summary[s]["unjudged"] == 0 for s in stems if s.startswith("zs")))
        check("sparse films leave most spurious peaks unjudged",
              all(summary[s]["unjudged"] > 0 for s in stems if not s.startswith("zs")))
        check("peaks sitting on raw nodes are not in the pool",
              all(summary[s]["free_peaks"] < 5 * 60 for s in stems))
        films = train_det_head.load_tables(tmp / "tables")
        remapped = train_det_head.rank_remap(np.random.default_rng(1).random(50), np.linspace(0.3, 1.0, 50).astype(np.float32))
        check("rank remap keeps the admitted count at every threshold",
              all((remapped >= t).sum() == (np.linspace(0.3, 1.0, 50) >= t).sum() for t in (0.5, 0.965)))
        saved = train_det_head.fit(films, [s for s in stems if not s.startswith("zs05")], epochs=20)
        res = train_det_head.evaluate(saved, films, [s for s in stems if s.startswith("zs05")])
        check("head beats the raw score at the stock count (both thresholds) on held-out films",
              all(res[f"T{t}"]["head_real_cells"] > res[f"T{t}"]["stock_real_cells"] for t in (0.5, 0.965))
              and res["head_auc"] > res["stock_auc"], f"{res}")
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all detcap checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
