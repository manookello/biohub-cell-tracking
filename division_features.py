"""Parent-driven division candidates: enumeration, features, labels, selection.

The single source of truth for Track A. `train_division_ranker.py` and
`eval_division_holdout.py` import it locally; the integrated notebook embeds it
sha256-pinned. Training rows, the offline replay and inference therefore compute
identical features and apply the same selection rule.

Candidates
----------

For every node p at frame t with exactly one child c1, every node q at t+1
within `parent_max_um` of p (q != c1) whose distance to c1 is at most
`sister_max_um`. q may already have a parent: the division trace found 16 of 29
missed divisions had the second daughter detected and linked to the wrong node,
which the stock stage cannot reach because it only considers orphans.

Selection
---------

Candidates are taken in descending score while the score clears the threshold,
under the stock stage's per-frame and global caps (same definitions: frame cap
from the number of single-child parents at t, global cap from the edge count).
A claimed daughter is taken from its current parent ("steal") unless that parent
is itself forking. Each parent forks once and each daughter is used once.

Pure numpy + scipy.spatial.cKDTree; no notebook globals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

VOXEL_SCALE_UM = (1.625, 0.40625, 0.40625)
FEATURE_VERSION = 1

GEOMETRY_FEATURES = (
    "d_pq", "d_pc1", "d_sister", "symmetry", "cos_split", "mid_offset",
    "d_pq_rel", "d_sister_rel", "q_rank_from_p", "p_rank_for_q", "density_t1",
    "diverge", "c1_nsucc", "q_nsucc", "p_speed", "pred_offset", "p_track_back",
)
CLAIM_FEATURES = (
    "q_has_parent", "d_q_oldparent", "old_minus_new", "q_oldparent_nchildren",
)
LEARNED_FEATURES = (
    "p_c1_prob", "q_oldparent_prob",
)
IMAGE_FEATURES = (
    "p_core", "p_contrast", "p_blob", "p_max", "p_core_change",
    "c1_core", "q_core", "daughter_core_gap", "q_contrast", "c1_contrast",
    "daughter_blob_mean", "p_minus_daughter_core",
)
FEATURE_GROUPS = {
    "geometry": GEOMETRY_FEATURES,
    "claim": CLAIM_FEATURES,
    "learned": LEARNED_FEATURES,
    "image": IMAGE_FEATURES,
}
ALL_FEATURES = GEOMETRY_FEATURES + CLAIM_FEATURES + LEARNED_FEATURES + IMAGE_FEATURES


@dataclass(frozen=True)
class CandidateConfig:
    # 15 um: on real training divisions a 12 um parent gate reaches 86% of events and
    # 15 um reaches all of them (thread 732103, measured on detections at the 7 um radius).
    parent_max_um: float = 15.0
    sister_max_um: float = 18.0
    density_radius_um: float = 10.0
    track_back_max: int = 5


@dataclass(frozen=True)
class SelectionConfig:
    threshold: float = 0.5
    frame_frac_cap: float = 0.0076
    global_frac_cap: float = 0.00375
    allow_steal: bool = True
    max_donor_children: int = 1  # never rob a donor that has more children than this


@dataclass
class GraphArrays:
    ids: np.ndarray          # (N,) node ids, ascending
    t: np.ndarray            # (N,) frame
    pos: np.ndarray          # (N, 3) position in microns
    parent: np.ndarray       # (N,) index of the parent, -1 if none
    parent_prob: np.ndarray  # (N,) learned probability of the incoming edge, NaN if none
    n_children: np.ndarray   # (N,)
    first_child: np.ndarray  # (N,) index of the first child, -1 if none
    index_of: dict           # node id -> index
    multi_parent_edges: int  # edges ignored because the target already had a parent


def graph_arrays(nodes_by_id: dict, edges: list) -> GraphArrays:
    ids = np.array(sorted(int(i) for i in nodes_by_id), dtype=np.int64)
    index_of = {int(node_id): k for k, node_id in enumerate(ids)}
    n = len(ids)
    t = np.empty(n, dtype=np.int64)
    pos = np.empty((n, 3), dtype=np.float64)
    scale = np.asarray(VOXEL_SCALE_UM, dtype=np.float64)
    for k, node_id in enumerate(ids):
        node = nodes_by_id[int(node_id)]
        t[k] = int(node["t"])
        pos[k] = (float(node["z"]), float(node["y"]), float(node["x"]))
    pos *= scale

    parent = np.full(n, -1, dtype=np.int64)
    parent_prob = np.full(n, np.nan, dtype=np.float64)
    n_children = np.zeros(n, dtype=np.int64)
    first_child = np.full(n, -1, dtype=np.int64)
    multi_parent = 0
    for edge in edges:
        s = index_of.get(int(edge["source_id"]))
        q = index_of.get(int(edge["target_id"]))
        if s is None or q is None:
            continue
        if parent[q] != -1:
            multi_parent += 1
            continue
        parent[q] = s
        prob = edge.get("edge_prob")
        try:
            prob = float(prob) if prob is not None else np.nan
        except (TypeError, ValueError):
            prob = np.nan
        parent_prob[q] = prob if np.isfinite(prob) else np.nan
        n_children[s] += 1
        if first_child[s] == -1:
            first_child[s] = q
    return GraphArrays(ids, t, pos, parent, parent_prob, n_children, first_child, index_of, multi_parent)


def _norm(v: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum(v * v, axis=-1))


def align_node_features(g: GraphArrays, node_ids: np.ndarray, features: np.ndarray) -> np.ndarray:
    """Reorder a dumped (node_ids, features) block to g.ids; missing nodes get NaN."""
    out = np.full((len(g.ids), features.shape[1]), np.nan, dtype=np.float32)
    lookup = {int(node_id): row for row, node_id in enumerate(node_ids)}
    for k, node_id in enumerate(g.ids):
        row = lookup.get(int(node_id))
        if row is not None:
            out[k] = features[row]
    return out


def enumerate_candidates(
    g: GraphArrays,
    cfg: CandidateConfig = CandidateConfig(),
    node_image: np.ndarray | None = None,
    image_names: tuple[str, ...] | None = None,
) -> dict[str, np.ndarray]:
    """Columnar candidate table: index columns p, q, c1, old, t plus ALL_FEATURES."""
    n = len(g.ids)
    has_parent = g.parent >= 0
    step = np.where(has_parent, _norm(g.pos - g.pos[np.where(has_parent, g.parent, 0)]), np.nan)
    disp_p50 = float(np.nanmedian(step)) if np.isfinite(step).any() else 1.0
    disp_p50 = max(disp_p50, 1e-3)

    frames: dict[int, np.ndarray] = {}
    order = np.argsort(g.t, kind="stable")
    for frame in np.unique(g.t):
        frames[int(frame)] = order[g.t[order] == frame]

    p_parts, q_parts = [], []
    for frame, at_t in frames.items():
        at_t1 = frames.get(frame + 1)
        if at_t1 is None or len(at_t1) == 0:
            continue
        parents = at_t[g.n_children[at_t] == 1]
        if len(parents) == 0:
            continue
        tree = cKDTree(g.pos[at_t1])
        hits = tree.query_ball_point(g.pos[parents], r=cfg.parent_max_um)
        lengths = np.fromiter((len(h) for h in hits), dtype=np.int64, count=len(hits))
        if lengths.sum() == 0:
            continue
        p_parts.append(np.repeat(parents, lengths))
        q_parts.append(at_t1[np.concatenate([np.asarray(h, dtype=np.int64) for h in hits if len(h)])])
    empty = {name: np.zeros(0) for name in ("p", "q", "c1", "old", "t", *ALL_FEATURES)}
    if not p_parts:
        return empty

    p = np.concatenate(p_parts)
    q = np.concatenate(q_parts)
    c1 = g.first_child[p]
    keep = q != c1
    p, q, c1 = p[keep], q[keep], c1[keep]
    d_sister = _norm(g.pos[q] - g.pos[c1])
    keep = d_sister <= cfg.sister_max_um
    p, q, c1, d_sister = p[keep], q[keep], c1[keep], d_sister[keep]
    if len(p) == 0:
        return empty

    vec_pq = g.pos[q] - g.pos[p]
    vec_pc1 = g.pos[c1] - g.pos[p]
    d_pq = _norm(vec_pq)
    d_pc1 = _norm(vec_pc1)
    symmetry = np.abs(d_pc1 - d_pq) / np.maximum((d_pc1 + d_pq) / 2.0, 1e-6)
    cos_split = np.sum(vec_pq * vec_pc1, axis=1) / np.maximum(d_pq * d_pc1, 1e-6)
    midpoint = (g.pos[q] + g.pos[c1]) / 2.0
    mid_offset = _norm(midpoint - g.pos[p])

    # Rank of q among p's t+1 neighbours (0 = nearest), within the enumerated ball.
    order_pd = np.lexsort((d_pq, p))
    ranks = np.empty(len(p), dtype=np.int64)
    sorted_p = p[order_pd]
    group_start = np.r_[0, np.flatnonzero(np.diff(sorted_p)) + 1]
    starts = np.repeat(group_start, np.diff(np.r_[group_start, len(sorted_p)]))
    ranks[order_pd] = np.arange(len(sorted_p)) - starts

    p_rank_for_q = np.zeros(len(p), dtype=np.float64)
    density_t1 = np.zeros(len(p), dtype=np.float64)
    t_col = g.t[p]
    for frame in np.unique(t_col):
        rows = np.flatnonzero(t_col == frame)
        tree_t = cKDTree(g.pos[frames[int(frame)]])
        counts = tree_t.query_ball_point(g.pos[q[rows]], r=d_pq[rows] - 1e-9, return_length=True)
        p_rank_for_q[rows] = np.asarray(counts, dtype=np.float64)
        tree_t1 = cKDTree(g.pos[frames[int(frame) + 1]])
        density_t1[rows] = np.asarray(
            tree_t1.query_ball_point(g.pos[p[rows]], r=cfg.density_radius_um, return_length=True),
            dtype=np.float64,
        )

    c1_single = g.n_children[c1] == 1
    q_single = g.n_children[q] == 1
    both = c1_single & q_single
    gc1 = np.where(both, g.first_child[c1], 0)
    gq = np.where(both, g.first_child[q], 0)
    diverge = np.where(both, _norm(g.pos[gc1] - g.pos[gq]) - d_sister, np.nan)

    pp = g.parent[p]
    p_has_parent = pp >= 0
    pp_safe = np.where(p_has_parent, pp, 0)
    p_speed = np.where(p_has_parent, _norm(g.pos[p] - g.pos[pp_safe]), np.nan)
    predicted = 2.0 * g.pos[p] - g.pos[pp_safe]
    pred_offset = np.where(p_has_parent, _norm(midpoint - predicted), np.nan)
    track_back = np.zeros(len(p), dtype=np.float64)
    cursor = p.copy()
    for _ in range(cfg.track_back_max):
        nxt = np.where(cursor >= 0, g.parent[np.maximum(cursor, 0)], -1)
        alive = nxt >= 0
        track_back += alive
        cursor = np.where(alive, nxt, -1)

    old = g.parent[q]
    q_has_parent = old >= 0
    old_safe = np.where(q_has_parent, old, 0)
    d_q_old = np.where(q_has_parent, _norm(g.pos[q] - g.pos[old_safe]), np.nan)

    table: dict[str, np.ndarray] = {
        "p": p, "q": q, "c1": c1, "old": old, "t": t_col,
        "d_pq": d_pq, "d_pc1": d_pc1, "d_sister": d_sister, "symmetry": symmetry,
        "cos_split": cos_split, "mid_offset": mid_offset,
        "d_pq_rel": d_pq / disp_p50, "d_sister_rel": d_sister / disp_p50,
        "q_rank_from_p": ranks.astype(np.float64), "p_rank_for_q": p_rank_for_q,
        "density_t1": density_t1, "diverge": diverge,
        "c1_nsucc": g.n_children[c1].astype(np.float64), "q_nsucc": g.n_children[q].astype(np.float64),
        "p_speed": p_speed, "pred_offset": pred_offset, "p_track_back": track_back,
        "q_has_parent": q_has_parent.astype(np.float64),
        "d_q_oldparent": d_q_old,
        "old_minus_new": d_q_old - d_pq,
        "q_oldparent_nchildren": np.where(q_has_parent, g.n_children[old_safe], 0).astype(np.float64),
        "p_c1_prob": g.parent_prob[c1],
        "q_oldparent_prob": np.where(q_has_parent, g.parent_prob[q], np.nan),
    }

    if node_image is not None and image_names is not None:
        col = {name: i for i, name in enumerate(image_names)}
        img = np.asarray(node_image, dtype=np.float64)

        def f(name: str, idx: np.ndarray) -> np.ndarray:
            return img[idx, col[name]]

        p_core = f("img_core", p)
        prev_core = np.where(p_has_parent, img[pp_safe, col["img_core"]], np.nan)
        c1_core, q_core = f("img_core", c1), f("img_core", q)
        table.update({
            "p_core": p_core,
            "p_contrast": f("img_contrast", p),
            "p_blob": f("img_blob_frac", p),
            "p_max": f("img_max", p),
            "p_core_change": p_core - prev_core,
            "c1_core": c1_core,
            "q_core": q_core,
            "daughter_core_gap": np.abs(c1_core - q_core),
            "q_contrast": f("img_contrast", q),
            "c1_contrast": f("img_contrast", c1),
            "daughter_blob_mean": (f("img_blob_frac", c1) + f("img_blob_frac", q)) / 2.0,
            "p_minus_daughter_core": p_core - (c1_core + q_core) / 2.0,
        })
    else:
        for name in IMAGE_FEATURES:
            table[name] = np.full(len(p), np.nan)
    return table


def feature_matrix(table: dict[str, np.ndarray], names: tuple[str, ...] = ALL_FEATURES) -> np.ndarray:
    """(rows, len(names)) float64. Sized from the feature columns themselves, so it works on
    full candidate tables and on the feature-only row sets the trainer gathers."""
    if not names:
        raise ValueError("feature_matrix needs at least one feature name")
    columns = [np.asarray(table[name], dtype=np.float64) for name in names]
    if len(columns[0]) == 0:
        return np.zeros((0, len(names)))
    return np.column_stack(columns)


def label_candidates(
    table: dict[str, np.ndarray],
    g: GraphArrays,
    pred_to_gt: dict[int, int],
    gt_edges: list[tuple[int, int]],
) -> np.ndarray:
    """1 = q is a GT daughter of p's dividing GT parent; 0 = a wrong daughter or a
    parent annotated as not dividing; -1 = unannotated or ambiguous."""
    gt_out: dict[int, set[int]] = {}
    for s, t in gt_edges:
        gt_out.setdefault(int(s), set()).add(int(t))
    labels = np.full(len(table["p"]), -1, dtype=np.int8)
    for k in range(len(labels)):
        gp = pred_to_gt.get(int(g.ids[table["p"][k]]))
        if gp is None:
            continue
        children = gt_out.get(gp, set())
        gq = pred_to_gt.get(int(g.ids[table["q"][k]]))
        if len(children) >= 2:
            if gq is not None:
                labels[k] = 1 if gq in children else 0
        elif len(children) == 1:
            labels[k] = 0
    return labels


def select_forks(
    table: dict[str, np.ndarray],
    scores: np.ndarray,
    g: GraphArrays,
    n_edges: int,
    cfg: SelectionConfig = SelectionConfig(),
) -> list[tuple[int, int, int]]:
    """Greedy fork selection; returns (p, q, old_parent_or_-1) as node indices."""
    if len(scores) == 0:
        return []
    single_child_by_t: dict[int, int] = {}
    for frame, count in zip(*np.unique(g.t[g.n_children == 1], return_counts=True)):
        single_child_by_t[int(frame)] = int(count)
    global_cap = max(1, int(round(max(1, n_edges) * cfg.global_frac_cap)))
    children = g.n_children.copy()
    used_parents: set[int] = set()
    used_daughters: set[int] = set()
    added_by_t: dict[int, int] = {}
    chosen: list[tuple[int, int, int]] = []

    for k in np.argsort(-scores, kind="stable"):
        if scores[k] < cfg.threshold or len(chosen) >= global_cap:
            break
        p, q, c1, old, frame = (int(table[c][k]) for c in ("p", "q", "c1", "old", "t"))
        if p in used_parents or q in used_daughters or c1 in used_daughters:
            continue
        if old >= 0:
            if not cfg.allow_steal or old == p or old in used_parents:
                continue
            if children[old] > cfg.max_donor_children:
                continue
        frame_cap = max(1, int(round(single_child_by_t.get(frame, 0) * cfg.frame_frac_cap)))
        if added_by_t.get(frame, 0) >= frame_cap:
            continue
        chosen.append((p, q, old))
        used_parents.add(p)
        used_daughters.add(q)
        children[p] += 1
        if old >= 0:
            children[old] -= 1
        added_by_t[frame] = added_by_t.get(frame, 0) + 1
    return chosen


def apply_forks(edges: list, g: GraphArrays, chosen: list[tuple[int, int, int]]) -> list:
    """New edge list: stolen edges removed, fork edges appended (stock stage's edge shape)."""
    if not chosen:
        return list(edges)
    drop = {(int(g.ids[old]), int(g.ids[q])) for _p, q, old in chosen if old >= 0}
    kept = [e for e in edges if (int(e["source_id"]), int(e["target_id"])) not in drop]
    for p, q, _old in chosen:
        kept.append({
            "source_id": int(g.ids[p]),
            "target_id": int(g.ids[q]),
            "edge_prob": None,
            "distance_um": float(_norm(g.pos[q] - g.pos[p])),
            "safe_division": 1,
        })
    return kept
