"""Tests for division_features.py on a hand-built graph with known answers.

Positions are written in microns and converted to voxels, so every expected
distance below is exact arithmetic rather than a re-computation of the code
under test.

    t=0   p(1) @ (y 0, x 0)      o(2) @ (0, 8)          f(7) @ (0, 100)
    t=1   c1(3) @ (0,-3)  <- p   q(4) @ (0, 3)  <- o    r(5) @ (4, 0) orphan
          s(6) @ (0, 20) orphan  g(8) @ (0, 100) <- f
    t=2   n9 @ (0,-6) <- c1      n10 @ (0, 6) <- q

    python test_division_features.py
"""

from __future__ import annotations

import math
import sys

import numpy as np

import division_features as df

failures: list[str] = []
SY, SX = df.VOXEL_SCALE_UM[1], df.VOXEL_SCALE_UM[2]


def check(label: str, condition: bool, detail: str = "") -> bool:
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label} {detail}")
        failures.append(label)
    return bool(condition)


def node(node_id: int, t: int, y_um: float, x_um: float) -> tuple[int, dict]:
    return node_id, {"node_id": node_id, "t": t, "z": 0.0, "y": y_um / SY, "x": x_um / SX}


def graph(extra_edges: list | None = None):
    nodes = dict([
        node(1, 0, 0, 0), node(2, 0, 0, 8), node(7, 0, 0, 100),
        node(3, 1, 0, -3), node(4, 1, 0, 3), node(5, 1, 4, 0), node(6, 1, 0, 20), node(8, 1, 0, 100),
        node(9, 2, 0, -6), node(10, 2, 0, 6), node(11, 1, 0, 10),
    ])
    edges = [
        {"source_id": 1, "target_id": 3, "edge_prob": 0.9, "distance_um": 3.0},
        {"source_id": 2, "target_id": 4, "edge_prob": 0.4, "distance_um": 5.0},
        {"source_id": 7, "target_id": 8, "edge_prob": None, "distance_um": 0.0},
        {"source_id": 3, "target_id": 9, "edge_prob": 0.8, "distance_um": 3.0},
        {"source_id": 4, "target_id": 10, "edge_prob": 0.7, "distance_um": 3.0},
        *(extra_edges or []),
    ]
    return nodes, edges


def pairs(table, g) -> dict[tuple[int, int], int]:
    return {(int(g.ids[p]), int(g.ids[q])): k for k, (p, q) in enumerate(zip(table["p"], table["q"]))}


def test_enumeration() -> None:
    print("\nenumeration and features")
    nodes, edges = graph()
    g = df.graph_arrays(nodes, edges)
    check("positions converted to microns", np.allclose(g.pos[g.index_of[2]], [0.0, 0.0, 8.0]))
    table = df.enumerate_candidates(g)
    found = pairs(table, g)
    # Node 11 sits at x=10 um, t=1, no parent: it is within reach of p (10 um) and o (2 um).
    expected = {(1, 4), (1, 5), (1, 11), (2, 3), (2, 5), (2, 6), (2, 11), (3, 10), (4, 9)}
    check("candidate set is exactly the parent-driven set", set(found) == expected,
          f"\n          got {sorted(found)}\n          want {sorted(expected)}")
    check("every feature column present", all(name in table for name in df.ALL_FEATURES))

    k = found[(1, 4)]
    check("(1,4) d_pq 3", math.isclose(table["d_pq"][k], 3.0, abs_tol=1e-9))
    check("(1,4) d_pc1 3", math.isclose(table["d_pc1"][k], 3.0, abs_tol=1e-9))
    check("(1,4) sister 6", math.isclose(table["d_sister"][k], 6.0, abs_tol=1e-9))
    check("(1,4) symmetric", math.isclose(table["symmetry"][k], 0.0, abs_tol=1e-9))
    check("(1,4) daughters opposite: cos -1", math.isclose(table["cos_split"][k], -1.0, abs_tol=1e-9))
    check("(1,4) q is claimed by o", table["q_has_parent"][k] == 1.0 and int(table["old"][k]) == g.index_of[2])
    check("(1,4) distance to current parent 5", math.isclose(table["d_q_oldparent"][k], 5.0, abs_tol=1e-9))
    check("(1,4) old_minus_new 2", math.isclose(table["old_minus_new"][k], 2.0, abs_tol=1e-9))
    check("(1,4) learned probs carried", math.isclose(table["p_c1_prob"][k], 0.9)
          and math.isclose(table["q_oldparent_prob"][k], 0.4))
    check("(1,4) divergence = |n9-n10| - sister = 12 - 6", math.isclose(table["diverge"][k], 6.0, abs_tol=1e-9))
    check("(1,4) nearest candidate for p", table["q_rank_from_p"][k] == 0.0)
    check("(1,4) no t=0 node closer to q than p", table["p_rank_for_q"][k] == 0.0)
    check("(1,4) density at t+1 within 10um of p is 4 (c1,q,r,n11)", table["density_t1"][k] == 4.0)

    k = found[(1, 5)]
    check("(1,5) orphan", table["q_has_parent"][k] == 0.0 and np.isnan(table["d_q_oldparent"][k])
          and int(table["old"][k]) == -1)
    check("(1,5) no divergence without successors", np.isnan(table["diverge"][k]))
    check("(1,5) second nearest for p", table["q_rank_from_p"][k] == 1.0)
    k = found[(2, 5)]
    check("(2,5) p is closer to r than o: rank 1", table["p_rank_for_q"][k] == 1.0)

    empty = df.enumerate_candidates(df.graph_arrays({}, []))
    check("empty graph gives an empty table with every column",
          all(name in empty for name in df.ALL_FEATURES) and len(empty["p"]) == 0)
    check("feature matrix shape", df.feature_matrix(table).shape == (len(expected), len(df.ALL_FEATURES)))


def test_image_features() -> None:
    print("\nimage-derived candidate features")
    nodes, edges = graph()
    g = df.graph_arrays(nodes, edges)
    names = ("img_core", "img_mean", "img_max", "img_ring", "img_contrast", "img_blob_frac", "img_z_asym")
    dumped_ids = np.array([10, 9, 1, 3, 4, 5, 2, 6, 7, 8], dtype=np.int64)  # shuffled, 11 missing
    feats = np.zeros((len(dumped_ids), len(names)), dtype=np.float32)
    feats[:, 0] = dumped_ids  # core = node id, so expectations are readable
    aligned = df.align_node_features(g, dumped_ids, feats)
    check("alignment reorders to graph ids", aligned[g.index_of[4], 0] == 4.0)
    check("nodes absent from the dump get NaN", np.isnan(aligned[g.index_of[11], 0]))
    table = df.enumerate_candidates(g, node_image=aligned, image_names=names)
    k = pairs(table, g)[(1, 4)]
    check("p_core is p's feature", table["p_core"][k] == 1.0)
    check("daughter gap |c1-q| = |3-4|", table["daughter_core_gap"][k] == 1.0)
    check("p minus daughter mean = 1 - 3.5", table["p_minus_daughter_core"][k] == -2.5)
    check("p without a parent has NaN core change", np.isnan(table["p_core_change"][k]))


def test_labels() -> None:
    print("\nlabels")
    nodes, edges = graph()
    g = df.graph_arrays(nodes, edges)
    table = df.enumerate_candidates(g)
    found = pairs(table, g)
    pred_to_gt = {1: 100, 3: 101, 4: 102, 5: 103, 2: 104}
    gt_edges = [(100, 101), (100, 102), (104, 105)]
    labels = df.label_candidates(table, g, pred_to_gt, gt_edges)
    got = {pair: int(labels[k]) for pair, k in found.items()}
    check("true second daughter is positive", got[(1, 4)] == 1)
    check("matched wrong daughter of a dividing parent is negative", got[(1, 5)] == 0)
    check("unmatched q under a dividing parent is unlabelled", got[(1, 11)] == -1)
    check("parent annotated as not dividing is negative", got[(2, 3)] == 0 and got[(2, 6)] == 0)
    check("unannotated parent is unlabelled", got[(4, 9)] == -1)
    check("parent with no GT children is unlabelled", got[(3, 10)] == -1)


def scores_for(table, g, wanted: dict[tuple[int, int], float]) -> np.ndarray:
    found = pairs(table, g)
    scores = np.zeros(len(table["p"]))
    for pair, value in wanted.items():
        scores[found[pair]] = value
    return scores


def test_selection() -> None:
    print("\nselection")
    open_caps = df.SelectionConfig(threshold=0.5, frame_frac_cap=1.0, global_frac_cap=1.0)
    nodes, edges = graph()
    g = df.graph_arrays(nodes, edges)
    table = df.enumerate_candidates(g)
    wanted = {(1, 4): 0.9, (2, 3): 0.8, (1, 5): 0.7, (3, 10): 0.6, (4, 9): 0.55, (2, 5): 0.3}
    scores = scores_for(table, g, wanted)
    chosen = df.select_forks(table, scores, g, len(edges), open_caps)
    named = [(int(g.ids[p]), int(g.ids[q]), int(g.ids[o]) if o >= 0 else -1) for p, q, o in chosen]
    check("greedy with steals and conflict rules", named == [(1, 4, 2), (3, 10, 4)], f"got {named}")

    new_edges = df.apply_forks(edges, g, chosen)
    got = {(e["source_id"], e["target_id"]) for e in new_edges}
    check("stolen edges removed, forks added",
          got == {(1, 3), (7, 8), (3, 9), (1, 4), (3, 10)}, f"got {sorted(got)}")
    check("result keeps in-degree <= 1",
          max(np.unique([e["target_id"] for e in new_edges], return_counts=True)[1]) == 1)
    check("fork edges carry the stock stage's shape",
          all(e.get("safe_division") == 1 and e["edge_prob"] is None for e in new_edges[-2:]))

    no_steal = df.SelectionConfig(threshold=0.5, frame_frac_cap=1.0, global_frac_cap=1.0, allow_steal=False)
    named = [(int(g.ids[p]), int(g.ids[q])) for p, q, _ in df.select_forks(table, scores, g, len(edges), no_steal)]
    check("without steals only orphans are taken", named == [(1, 5)], f"got {named}")

    check("threshold above every score selects nothing",
          df.select_forks(table, scores, g, len(edges), df.SelectionConfig(threshold=0.95)) == [])

    capped = df.SelectionConfig(threshold=0.5, frame_frac_cap=1e-9, global_frac_cap=1e-9)
    check("global cap of one", len(df.select_forks(table, scores, g, len(edges), capped)) == 1)

    frame_capped = df.SelectionConfig(threshold=0.5, frame_frac_cap=1e-9, global_frac_cap=1.0)
    per_t = [int(g.t[p]) for p, _q, _o in df.select_forks(table, scores, g, len(edges), frame_capped)]
    check("frame cap of one per frame", sorted(per_t) == sorted(set(per_t)), f"frames {per_t}")

    # o now forks (children 4 and 11): its daughters must not be stolen.
    nodes, edges = graph(extra_edges=[{"source_id": 2, "target_id": 11, "edge_prob": 0.5, "distance_um": 2.0}])
    g = df.graph_arrays(nodes, edges)
    table = df.enumerate_candidates(g)
    scores = scores_for(table, g, {(1, 4): 0.9})
    check("a forking donor is never robbed", df.select_forks(table, scores, g, len(edges), open_caps) == [])


def main() -> int:
    test_enumeration()
    test_image_features()
    test_labels()
    test_selection()
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all division_features checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
