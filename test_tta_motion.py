"""Prove the motion TTA patch is inert when off, and actually adapts when on.

`build_tta_notebook.py` rewrites the gate that every relinked edge passes
through, so a mistake here changes the submitted graph silently. This extracts
`motion_relink_edges` from both the public 0.942 and our fork and runs them side
by side:

  * MOTION_TTA_ENABLE = 0  -> identical edges and identical stats, on graphs
    built with deliberately different motion scales.
  * MOTION_TTA_ENABLE = 1  -> gates actually move, and a slow crowded volume
    gets a tighter gate than a fast sparse one (the whole point).

Run: python test_tta_motion.py
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
BASE_NB = ROOT / "public" / "analyticaobscura__biohub-lb-942" / "biohub-lb-942.ipynb"
TTA_NB = ROOT / "biohub-tta-motion.ipynb"

VOXEL_SCALE_UM = (1.625, 0.40625, 0.40625)


def code_cells(path: Path) -> list[str]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def extract_function(source: str, name: str) -> str:
    start = source.index(f"def {name}(")
    rest = source[start:]
    match = re.search(r"\n(?=def |class |@)", rest[1:])
    return rest[: len(rest) if match is None else match.start() + 2]


def make_namespace(**over) -> dict:
    def _position_um(node):
        return np.array(
            [
                float(node["z"]) * VOXEL_SCALE_UM[0],
                float(node["y"]) * VOXEL_SCALE_UM[1],
                float(node["x"]) * VOXEL_SCALE_UM[2],
            ],
            dtype=np.float64,
        )

    ns = {
        "np": np, "math": math, "cKDTree": cKDTree,
        "linear_sum_assignment": linear_sum_assignment,
        "_position_um": _position_um,
        "OUTPUT_MOTION_RELINK": True,
        "MOTION_RELINK_MAX_FRAME_NODES": 2600,
        "MOTION_RELINK_TIGHT_UM": 6.0,
        "MOTION_RELINK_RELAXED_UM": 10.0,
        "MOTION_RELINK_VELOCITY_WEIGHT": 0.5,
        "MOTION_RELINK_LEARNED_BONUS": 1.0,
        "MOTION_TTA_ENABLE": 0,
        "MOTION_TTA_Q": 0.90,
        "MOTION_TTA_REF_UM": 3.0,
        "MOTION_TTA_MIN_RATIO": 0.60,
        "MOTION_TTA_MAX_RATIO": 1.60,
        "MOTION_TTA_MIN_SAMPLES": 200,
    }
    ns.update(over)
    return ns


STAT_KEYS = [
    "motion_relink_edges", "motion_relink_tight_edges", "motion_relink_relaxed_edges",
    "motion_relink_frames", "motion_relink_replaced_raw_edges",
    "motion_relink_fallback_raw", "motion_relink_skipped_large_frame",
    "motion_tta_applied", "motion_tta_samples", "motion_tta_ratio_milli",
    "motion_tta_tight_milli_um", "motion_tta_relaxed_milli_um",
    "motion_tta_nn_p50_milli_um", "motion_tta_nn_p90_milli_um",
    "motion_tta_nn_p99_milli_um",
]


def graph(seed: int, drift_voxels: float, n_cells: int = 90, n_frames: int = 8):
    """Chains whose per-frame drift sets the volume's motion scale.

    Drift, not spacing, is what the nearest-neighbour step distribution
    measures -- the nearest node in the next frame is normally the same cell one
    step later. A small drift is a slow volume, a large one is fast. (An earlier
    version of this test varied spacing instead and every volume came out at the
    same ~1um scale, which is how the raw-quantile design got caught.)
    """
    rng = random.Random(seed)
    nodes: dict[int, dict] = {}
    nid = 0
    for _ in range(n_cells):
        z = rng.uniform(2, 18)
        y = rng.uniform(0, 1400)
        x = rng.uniform(0, 1400)
        dz = rng.uniform(-0.1, 0.1)
        dy = rng.uniform(-drift_voxels, drift_voxels)
        dx = rng.uniform(-drift_voxels, drift_voxels)
        for t in range(n_frames):
            nodes[nid] = {"node_id": nid, "t": t,
                          "z": z + dz * t, "y": y + dy * t, "x": x + dx * t}
            nid += 1
    return nodes


def run(fn_src: str, ns: dict, nodes, stats):
    scope = dict(ns)
    exec(compile(fn_src, "<relink>", "exec"), scope)
    return scope["motion_relink_edges"](nodes, stats)


def main() -> int:
    for p in (BASE_NB, TTA_NB):
        if not p.is_file():
            print(f"FAIL: missing {p}")
            return 1

    base_src = extract_function("\n".join(code_cells(BASE_NB)), "motion_relink_edges")
    tta_src = extract_function("\n".join(code_cells(TTA_NB)), "motion_relink_edges")
    if base_src == tta_src:
        print("FAIL: patch did not apply -- functions identical")
        return 1

    checks = failures = 0

    print("=== TTA OFF: must be byte-identical to the public 0.942 ===")
    for seed, spread in ((0, 2.0), (1, 6.0), (2, 14.0)):
        nodes = graph(seed, spread)
        bs = {k: 0 for k in STAT_KEYS}
        ts = {k: 0 for k in STAT_KEYS}
        b = run(base_src, make_namespace(), nodes, bs)
        t = run(tta_src, make_namespace(MOTION_TTA_ENABLE=0), nodes, ts)
        norm = lambda e: sorted((int(x["source_id"]), int(x["target_id"])) for x in e)
        checks += 1
        shared = {k: bs[k] for k in bs if k in ts and not k.startswith("motion_tta")}
        if norm(b) != norm(t):
            failures += 1
            print(f"  spread {spread:>6}: FAIL edges {len(b)} vs {len(t)}")
        elif any(ts[k] != v for k, v in shared.items()):
            failures += 1
            diff = {k: (v, ts[k]) for k, v in shared.items() if ts[k] != v}
            print(f"  spread {spread:>6}: FAIL stats {diff}")
        elif ts["motion_tta_applied"] != 0:
            failures += 1
            print(f"  spread {spread:>6}: FAIL adaptation ran with the flag off")
        else:
            print(f"  spread {spread:>6}: OK  edges={len(b)}  tta_applied=0")

    print("\n=== TTA ON: gates must adapt to the volume's own motion scale ===")
    gates = {}
    for seed, spread in ((0, 2.0), (1, 6.0), (2, 14.0)):
        nodes = graph(seed, spread)
        ts = {k: 0 for k in STAT_KEYS}
        edges = run(tta_src, make_namespace(MOTION_TTA_ENABLE=1), nodes, ts)
        tight = ts["motion_tta_tight_milli_um"] / 1000.0
        relaxed = ts["motion_tta_relaxed_milli_um"] / 1000.0
        gates[spread] = tight
        checks += 1
        if not ts["motion_tta_applied"]:
            failures += 1
            print(f"  spread {spread:>6}: FAIL adaptation did not run "
                  f"(samples={ts['motion_tta_samples']})")
            continue
        if not (0.60 * 6.0 - 1e-9 <= tight <= 1.60 * 6.0 + 1e-9 and relaxed > tight):
            failures += 1
            print(f"  spread {spread:>6}: FAIL gates out of clamp "
                  f"tight={tight} relaxed={relaxed}")
            continue
        print(f"  spread {spread:>6}: OK  edges={len(edges)} tight={tight:.2f}um "
              f"relaxed={relaxed:.2f}um  nn_p50={ts['motion_tta_nn_p50_milli_um']/1000:.2f}um")

    checks += 1
    if len(gates) == 3 and gates[2.0] < gates[6.0] < gates[14.0]:
        print(f"\n  monotonicity: OK  {gates[2.0]:.2f} < {gates[6.0]:.2f} "
              f"< {gates[14.0]:.2f} um  (faster volume -> wider gate)")
    else:
        failures += 1
        print(f"\n  monotonicity: FAIL  {gates}")

    # Below the sample floor the adaptation must decline to fire.
    checks += 1
    small = graph(9, 6.0, n_cells=5, n_frames=3)
    ts = {k: 0 for k in STAT_KEYS}
    run(tta_src, make_namespace(MOTION_TTA_ENABLE=1), small, ts)
    if ts["motion_tta_applied"]:
        failures += 1
        print(f"  sample floor: FAIL fired on {ts['motion_tta_samples']} samples")
    else:
        print("  sample floor: OK  declined on a tiny graph")

    print(f"\n{checks - failures}/{checks} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

