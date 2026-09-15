"""Tests for eval_division_holdout.py against a synthetic dump in the kernel's format.

The real gate runs on the biohub-divdump output. This makes sure the harness
itself is sound before that: the baseline's stages and scorer slice and execute,
a faithful dump passes the exact-replay check, a perturbed one fails it, the
candidate table labels the true second daughter, and reachability reports it.

One film, 10 frames. A bystander track, and a parent track that divides at t=4
into two daughter tracks. The dumped graph links the parent to one daughter; the
second daughter's track is an orphan -- exactly the case the stock stage adds.

    python test_eval_division_holdout.py
"""

from __future__ import annotations

import gzip
import json
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import division_node_features as dnf
import eval_division_holdout as ev

failures: list[str] = []
STEM = "44b6_synthetic"

CONSTANTS = {
    "SAFE_DIV_MAX_UM": 9.0, "SAFE_DIV_SISTER_MAX_UM": 14.0, "SAFE_DIV_SISTER_SYMMETRY_TAU": 0.6,
    "SAFE_DIV_EXISTING_CHILD_MAX_UM": 10.0, "SAFE_DIV_FRAME_FRAC_CAP": 0.0076,
    "SAFE_DIV_GLOBAL_FRAC_CAP": 0.00375, "SAFE_DIV_DIVERGE_UM": 2.25,
    "SAFE_DIV_REQUIRE_DIVERGENCE": True, "SAFE_DIV_REQUIRE_MUTUAL_NN": True,
    "OUTPUT_DIVISION_GEOMETRY_FILTER": False, "OUTPUT_PRUNE_ISOLATED": True,
    "OUTPUT_FILTER_SHORT_TRACKS": True, "OUTPUT_MIN_TRACK_LEN": 6, "OUTPUT_KEEP_DIVISION_COMPONENTS": True,
    "ADAPTIVE_SHORT_TRACK_RESCUE": True, "SHORT_TRACK_RESCUE_TRIGGER_REMOVED_FRAC": 0.10,
    "SHORT_TRACK_RESCUE_MIN_LEN": 4, "SHORT_TRACK_RESCUE_MIN_MEAN_EDGE_PROB": 0.88,
    "SHORT_TRACK_RESCUE_MAX_MEAN_EDGE_DIST_UM": 3.0, "SHORT_TRACK_RESCUE_MAX_NODES_FRAC": 0.012,
    "SHORT_TRACK_RESCUE_MAX_NODES_ABS": 120, "OUTPUT_LINEFIT_SMOOTH": True,
    "OUTPUT_LINEFIT_WEIGHT": 0.8, "OUTPUT_LINEFIT_WINDOW": 2,
    "VALIDATOR_MATCH_RADIUS_UM": 7.0, "VALIDATOR_NODE_COUNT_PENALTY_A": 0.1, "VALIDATOR_DIVISION_WEIGHT": 0.1,
}


def check(label: str, condition: bool, detail: str = "") -> bool:
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label} {detail}")
        failures.append(label)
    return bool(condition)


def synthetic_film():
    nodes: dict[int, dict] = {}
    gt_edges: list[tuple[int, int]] = []
    ids = iter(range(1, 1000))

    def add(t: int, y: float, x: float) -> int:
        node_id = next(ids)
        nodes[node_id] = {"node_id": node_id, "t": t, "z": 10.0, "y": y, "x": x}
        return node_id

    bystander = [add(t, 100.0, 100.0 + 2.0 * t) for t in range(10)]
    parent = [add(t, 200.0, 100.0) for t in range(5)]
    daughter1 = [add(t, 192.0, 100.0 + 0.5 * (t - 5)) for t in range(5, 10)]
    daughter2 = [add(t, 208.0, 100.0 - 0.5 * (t - 5)) for t in range(5, 10)]
    for track in (bystander, parent, daughter1, daughter2):
        gt_edges.extend(zip(track, track[1:]))
    gt_edges += [(parent[-1], daughter1[0]), (parent[-1], daughter2[0])]

    def link(a: int, b: int, prob: float = 0.95) -> dict:
        return {"source_id": a, "target_id": b, "edge_prob": prob,
                "distance_um": float(ev.df._norm(
                    (np.array([nodes[b][k] for k in ("z", "y", "x")])
                     - np.array([nodes[a][k] for k in ("z", "y", "x")])) * np.array(ev.VOXEL_SCALE_UM)))}

    pre_edges = [link(a, b) for a, b in gt_edges if (a, b) != (parent[-1], daughter2[0])]
    added = [dict(link(parent[-1], daughter2[0]), edge_prob=None, safe_division=1)]
    gt_nodes_plain = {i: (n["t"], n["z"], n["y"], n["x"]) for i, n in nodes.items()}
    return nodes, pre_edges, added, (gt_nodes_plain, gt_edges, float(len(nodes))), \
        {"parent": parent[-1], "d1": daughter1[0], "d2": daughter2[0]}


def write_dump(root: Path, ns: dict, perturb: str | None = None) -> dict:
    nodes, pre_edges, added, gt, names = synthetic_film()
    final_nodes, final_edges, stats = ev.replay(ns, nodes, [*pre_edges, *added], STEM)
    row = ev.score(ns, final_nodes, final_edges, gt)
    if perturb == "position":
        first = next(iter(final_nodes))
        final_nodes[first]["x"] += 1e-6
    elif perturb == "blas_noise":
        for node in final_nodes.values():
            node["x"] += 1.7e-13  # the largest cross-build polyfit difference seen on the real dump
    elif perturb == "edge":
        final_edges = final_edges[:-1]
    for sub in ("pre", "final", "node_features"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    def dump(path: Path, payload) -> None:
        with gzip.open(path, "wb") as handle:
            pickle.dump(payload, handle, protocol=4)

    dump(root / "pre" / f"{STEM}.pkl.gz", {"nodes_by_id": nodes, "edges": pre_edges})
    dump(root / "pre" / f"{STEM}.added.pkl.gz", added)
    dump(root / "final" / f"{STEM}.pkl.gz", {"nodes_by_id": final_nodes, "edges": final_edges,
                                             "stats": dict(stats), "row": row})
    dump(root / "gt.pkl.gz", {STEM: gt})
    ids = np.array(sorted(nodes), dtype=np.int64)
    np.savez_compressed(root / "node_features" / f"{STEM}.npz", node_ids=ids,
                        features=np.zeros((len(ids), len(dnf.NODE_IMAGE_FEATURES)), dtype=np.float32),
                        names=np.array(dnf.NODE_IMAGE_FEATURES))
    (root / "DIVDUMP_INDEX.json").write_text(json.dumps({
        "val_stems": [STEM], "films": {STEM: {}}, "constants": CONSTANTS, "stopped_early_at": None,
    }))
    return {"row": row, "names": names, "nodes": nodes, "pre_edges": pre_edges, "gt": gt}


def main() -> int:
    print("\nbaseline slicing")
    ns = ev.pipeline_namespace(CONSTANTS)
    check("post-division stages and scorer are executable", callable(ns["post_division_stages"])
          and callable(ns["score_sample"]))

    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        good = tmp / "good"
        info = write_dump(good, ns)
        dump = ev.Dump.open(good)

        print("\nexact-replay gate")
        check("faithful dump reproduces exactly", ev.check_film(ns, dump, STEM) == [],
              f"{ev.check_film(ns, dump, STEM)}")
        check("the stock fork scores as a true division", info["row"]["div_tp"] == 1, f"row {info['row']}")
        no_fork_nodes, no_fork_edges, _ = ev.replay(ns, info["nodes"], info["pre_edges"], STEM)
        check("without the fork the division is missed",
              ev.score(ns, no_fork_nodes, no_fork_edges, info["gt"])["div_tp"] == 0)

        for kind, needle in (("position", "node positions differ"), ("edge", "edge lists differ")):
            bad = tmp / kind
            write_dump(bad, ns, perturb=kind)
            problems = ev.check_film(ns, ev.Dump.open(bad), STEM)
            check(f"gate catches a perturbed {kind}", any(needle in p for p in problems), f"{problems}")
        noisy = tmp / "blas_noise"
        write_dump(noisy, ns, perturb="blas_noise")
        problems = ev.check_film(ns, ev.Dump.open(noisy), STEM)
        check("cross-build float noise (1.7e-13 voxel) passes the gate", problems == [], f"{problems}")

        print("\ncandidate table and reachability")
        film = ev.film_table(ns, dump, STEM, ev.df.CandidateConfig())
        g = film.graph
        names = info["names"]
        rows = {(int(g.ids[p]), int(g.ids[q])): k for k, (p, q) in enumerate(zip(film.table["p"], film.table["q"]))}
        key = (names["parent"], names["d2"])
        check("second daughter is a candidate", key in rows)
        check("and is labelled positive", key in rows and film.labels[rows[key]] == 1)
        reach = ev.reachability(ns, dump, STEM, film)
        check("one GT division reported", len(reach) == 1)
        if reach:
            r = reach[0]
            check("reachability: parent matched, child is a daughter, other daughter reachable",
                  r["parent_matched"] and r["child_is_daughter"] and r["candidate_for_other_daughter"]
                  and r["candidate_label"] == 1, f"{r}")
            check("reachability: stock stage forked here", r["stock_forked_here"])

        path = tmp / "table.npz"
        ev.save_table(path, film)
        table, labels, n_edges = ev.load_table(path)
        check("table round-trips",
              set(table) == set(film.table) and np.array_equal(labels, film.labels)
              and all(np.array_equal(np.asarray(film.table[k]), table[k], equal_nan=True)
                      for k in film.table if np.asarray(film.table[k]).dtype.kind == "f")
              and n_edges == film.n_edges)

        print("\nCLI")
        result = subprocess.run([sys.executable, str(Path(ev.__file__)), "--dump", str(good), "--check",
                                 "--tables", "--cache", str(tmp / "cache")], capture_output=True, text=True)
        check("--check --tables exits 0", result.returncode == 0, result.stdout[-800:] + result.stderr[-800:])
        check("--tables writes the cache", (tmp / "cache" / f"{STEM}.npz").exists()
              and (tmp / "cache" / "reachability.json").exists())

    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all eval_division_holdout checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
