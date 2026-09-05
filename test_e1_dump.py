"""Prove the E1 instrumentation does not change what the pipeline does.

`build_e1_dump_notebook.py` restructures two gates inside
`add_safe_divisions_postlink` -- it evaluates the DeepCenter veto and the
sister-symmetry ratio into booleans so a row can record what each decided, then
applies the original `continue`s. That is the kind of edit that looks harmless
and silently changes a banked scoring path, so it gets tested rather than
trusted: this extracts the function from both notebooks, runs them side by side
on the same synthetic graphs, and asserts the returned edges AND the `stats`
counters match exactly.

Run: python test_e1_dump.py
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
BASE_NB = ROOT / "public" / "analyticaobscura__biohub-lb-941" / "biohub-lb-941.ipynb"
# Every instrumented notebook must stay behaviour-identical to the baseline.
E1_NOTEBOOKS = [
    ROOT / "biohub-e1-dump.ipynb",
    ROOT / "biohub-e1b-audit.ipynb",
]

VOXEL_SCALE_UM = (1.625, 0.40625, 0.40625)


def code_cells(path: Path) -> list[str]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    return [
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
    ]


def extract_function(source: str, name: str) -> str:
    """The text of one top-level def, up to the next top-level def/class/decorator.

    Anchoring the end on `\\ndef ` rather than "next line starting in column 0"
    matters: these signatures span several lines and close with a `)` in column
    0, which a naive scan mistakes for the end of the body.
    """
    start = source.index(f"def {name}(")
    rest = source[start:]
    match = re.search(r"\n(?=def |class |@)", rest[1:])
    end = len(rest) if match is None else match.start() + 2
    return rest[:end]


# --------------------------------------------------------------------------
# A namespace with everything the function reads, and nothing it does not.
# --------------------------------------------------------------------------
def make_namespace(log_enabled: bool, dc_scores: dict) -> dict:
    def _position_um(node):
        return np.array(
            [
                float(node["z"]) * VOXEL_SCALE_UM[0],
                float(node["y"]) * VOXEL_SCALE_UM[1],
                float(node["x"]) * VOXEL_SCALE_UM[2],
            ]
        )

    def edge_distance_um(a, b):
        return float(np.linalg.norm(_position_um(a) - _position_um(b)))

    def node_point(node):
        return (float(node["z"]), float(node["y"]), float(node["x"]))

    def deepcenter_score_point(dataset, t, point, bundle, frame_cache, heatmap_cache):
        return dc_scores.get((int(t), round(point[1], 3)), 0.5)

    def deepcenter_accept_repair_point(
        dataset, t, point, bundle, frame_cache, heatmap_cache, stats, prefix, threshold
    ):
        stats[f"deepcenter_{prefix}_checked"] += 1
        score = deepcenter_score_point(dataset, t, point, bundle, frame_cache, heatmap_cache)
        if score < float(threshold):
            stats[f"deepcenter_{prefix}_rejected"] += 1
            return False
        stats[f"deepcenter_{prefix}_accepted"] += 1
        return True

    ns = {
        "np": np,
        "cKDTree": cKDTree,
        "_position_um": _position_um,
        "edge_distance_um": edge_distance_um,
        "node_point": node_point,
        "deepcenter_score_point": deepcenter_score_point,
        "deepcenter_accept_repair_point": deepcenter_accept_repair_point,
        # The 0.941 configuration, verbatim.
        "OUTPUT_SAFE_DIVISIONS": True,
        "SAFE_DIV_MAX_UM": 9.0,
        "SAFE_DIV_SISTER_MAX_UM": 14.0,
        "SAFE_DIV_EXISTING_CHILD_MAX_UM": 10.0,
        "SAFE_DIV_SISTER_SYMMETRY_TAU": 0.6,
        "SAFE_DIV_DIVERGE_UM": 2.25,
        "SAFE_DIV_REQUIRE_DIVERGENCE": True,
        "SAFE_DIV_REQUIRE_MUTUAL_NN": True,
        "SAFE_DIV_FRAME_FRAC_CAP": 0.0076,
        "SAFE_DIV_GLOBAL_FRAC_CAP": 0.00375,
        "DEEPCENTER_SAFE_DIV_VETO": True,
        "DEEPCENTER_SAFE_DIV_THRESHOLD": 0.25,
        # E1 collectors (unused by the baseline copy).
        "E1_LOG_CANDIDATES": log_enabled,
        "E1_CANDIDATE_ROWS": [],
    }
    return ns


def fresh_stats() -> dict:
    keys = [
        "safe_division_candidates",
        "safe_division_geometric_candidates",
        "safe_divisions_added",
        "safe_division_skipped_cap",
        "safe_division_mutual_nn_rejected",
        "safe_division_divergence_rejected",
        "safe_division_symmetry_rejected",
        "deepcenter_safe_div_checked",
        "deepcenter_safe_div_accepted",
        "deepcenter_safe_div_rejected",
        "deepcenter_safe_div_missing",
    ]
    return {k: 0 for k in keys}


def synthetic_graph(seed: int, n_cells: int = 60, n_frames: int = 6):
    """Track chains, a third of which carry a genuine division-shaped orphan.

    The gates only ever fire on a specific geometry, so a uniformly random cloud
    produces zero candidates and tests nothing. Each "cell" is a 1-to-1 chain;
    every third one gains, at t=2, an unclaimed node ~4um from the chain's child
    plus its own single successor at t=3 that moves further away -- which is what
    the mutual-NN and forward-divergence gates are looking for. Positions are in
    voxels; VOXEL_SCALE_UM turns them into the microns the thresholds use.
    """
    rng = random.Random(seed)
    nodes_by_id: dict[int, dict] = {}
    edges: list[dict] = []
    node_id = 0

    def add(t, z, y, x):
        nonlocal node_id
        nodes_by_id[node_id] = {
            "node_id": node_id, "t": int(t),
            "z": float(z), "y": float(y), "x": float(x),
        }
        node_id += 1
        return node_id - 1

    for cell in range(n_cells):
        z0 = rng.uniform(2, 18)
        y0 = rng.uniform(20, 900)
        x0 = rng.uniform(20, 900)
        dz, dy, dx = rng.uniform(-0.3, 0.3), rng.uniform(-4, 4), rng.uniform(-4, 4)

        chain = []
        for t in range(n_frames):
            chain.append(add(t, z0 + dz * t, y0 + dy * t, x0 + dx * t))
        for t in range(n_frames - 1):
            edges.append({"source_id": chain[t], "target_id": chain[t + 1], "edge_prob": 0.9})

        if cell % 3 != 0:
            continue

        # A sister for the t=2 -> t=3 step: unclaimed at t=3, ~4um off the child,
        # with a single successor at t=4 that has diverged further.
        t_div = 2
        child = nodes_by_id[chain[t_div + 1]]
        off_y = rng.uniform(8, 14)          # ~3.3-5.7 um at 0.40625 um/voxel
        sister = add(t_div + 1, child["z"], child["y"] + off_y, child["x"])
        grand = add(
            t_div + 2,
            child["z"],
            child["y"] + off_y + rng.uniform(10, 20),
            child["x"] + rng.uniform(-4, 4),
        )
        edges.append({"source_id": sister, "target_id": grand, "edge_prob": 0.8})

    return nodes_by_id, edges


def run_one(fn_src: str, ns: dict, nodes_by_id, edges, stats, dataset="synthetic"):
    scope = dict(ns)
    exec(compile(fn_src, "<safe_div>", "exec"), scope)
    fn = scope["add_safe_divisions_postlink"]
    out = fn(
        nodes_by_id,
        edges,
        stats,
        dataset=dataset,
        deepcenter_bundle=None,
        frame_cache={},
        deepcenter_cache={},
    )
    return out, scope.get("E1_CANDIDATE_ROWS", [])


def check_notebook(e1_nb: Path) -> tuple[int, int]:
    """Returns (checks, failures) for one instrumented notebook."""
    print(f"\n=== {e1_nb.name} vs {BASE_NB.name} ===")
    if not e1_nb.is_file():
        print(f"  FAIL: missing {e1_nb}")
        return 1, 1

    base_src = extract_function(
        "\n".join(code_cells(BASE_NB)), "add_safe_divisions_postlink"
    )
    e1_src = extract_function(
        "\n".join(code_cells(e1_nb)), "add_safe_divisions_postlink"
    )

    if base_src == e1_src:
        print("  FAIL: the instrumented function is identical to the baseline -- "
              "the patch did not apply")
        return 1, 1

    checks = 0
    failures = 0
    # Upstream rejects are rare per-seed, so gather them across the whole sweep.
    seen_stages: set[str] = set()
    for seed in range(8):
        nodes_by_id, edges = synthetic_graph(seed)
        # Vary the DeepCenter scores so the veto actually fires on some seeds.
        rng = random.Random(1000 + seed)
        dc_scores = {}
        for node in nodes_by_id.values():
            dc_scores[(int(node["t"]), round(float(node["y"]), 3))] = rng.uniform(0.0, 1.0)

        base_stats = fresh_stats()
        e1_stats = fresh_stats()

        base_out, _ = run_one(
            base_src, make_namespace(False, dc_scores), nodes_by_id, list(edges), base_stats
        )
        e1_out, e1_rows = run_one(
            e1_src, make_namespace(True, dc_scores), nodes_by_id, list(edges), e1_stats
        )

        def norm(edge_list):
            return sorted(
                (int(e["source_id"]), int(e["target_id"])) for e in edge_list
            )

        checks += 1
        if norm(base_out) != norm(e1_out):
            failures += 1
            print(f"  seed {seed}: FAIL -- edge sets differ "
                  f"({len(base_out)} vs {len(e1_out)})")
            continue
        if base_stats != e1_stats:
            failures += 1
            diff = {k: (base_stats[k], e1_stats[k])
                    for k in base_stats if base_stats[k] != e1_stats[k]}
            print(f"  seed {seed}: FAIL -- stats differ: {diff}")
            continue

        added = base_stats["safe_divisions_added"]
        geo = base_stats["safe_division_geometric_candidates"]
        # e1-dump logs only the geometry survivors; e1b logs every candidate and
        # tags it with the gate that rejected it, so it must log at least as many.
        if len(e1_rows) < geo:
            failures += 1
            print(f"  seed {seed}: FAIL -- logged {len(e1_rows)} rows but "
                  f"safe_division_geometric_candidates={geo}")
            continue
        seen_stages.update(
            r["reject_stage"] for r in e1_rows if "reject_stage" in r
        )
        print(f"  seed {seed}: OK  edges={len(base_out)} added={added} "
              f"geometric={geo} logged={len(e1_rows)}")

    # The log must carry the fields the ranker will train on.
    core_fields = {
        "dataset", "t", "source_id", "candidate_id", "existing_child_id",
        "parent_dist_um", "sister_dist_um", "child_dist_um", "symmetry_ratio",
        "diverge_margin_um", "greedy_score", "deepcenter_score", "n_source_ids",
        "n_candidate_ids", "frame_cap", "is_mutual_nn",
    }
    nodes_by_id, edges = synthetic_graph(0)
    _, rows = run_one(
        e1_src, make_namespace(True, {}), nodes_by_id, list(edges), fresh_stats()
    )
    checks += 1
    if rows:
        got = set(rows[0])
        missing = core_fields - got
        # Either the gate-outcome pair (e1-dump) or the reject reason (e1b).
        has_outcome = "reject_stage" in got or {"deepcenter_ok", "symmetry_ok"} <= got
        if missing or not has_outcome:
            failures += 1
            print(f"  fields: FAIL -- missing {sorted(missing)}"
                  f"{' and a gate-outcome column' if not has_outcome else ''}")
        else:
            print(f"  fields: OK  {len(rows[0])} columns per row")
    else:
        failures += 1
        print("  fields: FAIL -- no rows logged on the field-check graph")

    # e1b must record the upstream rejects the first dump threw away.
    if rows and "reject_stage" in rows[0]:
        checks += 1
        if not any(
            s.startswith("divergence") or s == "mutual_nn" for s in seen_stages
        ):
            failures += 1
            print(f"  reject stages: FAIL -- only saw {sorted(seen_stages)}, "
                  "no upstream rejects captured across the sweep")
        else:
            print(f"  reject stages: OK  {sorted(seen_stages)}")

    # With logging off, nothing may be collected.
    _, off_rows = run_one(
        e1_src, make_namespace(False, {}), nodes_by_id, list(edges), fresh_stats()
    )
    checks += 1
    if off_rows:
        failures += 1
        print(f"  off-switch: FAIL -- {len(off_rows)} rows logged with the flag off")
    else:
        print("  off-switch: OK  nothing logged")

    print(f"  -> {checks - failures}/{checks} checks passed")
    return checks, failures


def main() -> int:
    if not BASE_NB.is_file():
        print(f"FAIL: missing baseline {BASE_NB}")
        return 1

    total_checks = 0
    total_failures = 0
    for nb in E1_NOTEBOOKS:
        c, f = check_notebook(nb)
        total_checks += c
        total_failures += f

    checks, failures = total_checks, total_failures

    print(f"\n{checks - failures}/{checks} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
