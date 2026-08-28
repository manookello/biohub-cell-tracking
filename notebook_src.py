"""Notebook source blocks shared by more than one builder.

The validation harness and the sweep both have to turn the pipeline's internal
dict-graph into something `biohub_tracking.metrics.evaluate` will accept, and
both need the node-ratio denominator out of the GT GEFF metadata. Keeping one
copy here means a fix to either lands in both notebooks; two hand-maintained
copies of `build_pred_graph` would drift, and a drift there shows up as a
mysterious few-thousandths disagreement between two numbers that are supposed
to be the same measurement.
"""

from __future__ import annotations

# Requires in the enclosing cell: td, pl, Path, GeffMetadata.
SCORING_HELPERS = '''
def build_pred_graph(nodes_by_id, edges):
    """Rebuild the filtered dict-graph as a tracksdata graph for scoring.

    Mirrors build_graph() in predict_unet_transformer.py, including its
    add_node_attr_key workaround for the tracksdata/Polars default-value bug.
    bulk_add_nodes assigns its own ids, so the pipeline's node ids are remapped.
    """
    graph = td.graph.InMemoryGraph()
    for key in ("z", "y", "x"):
        graph.add_node_attr_key(key, pl.Float64, -999999.0)

    ordered = sorted(nodes_by_id)
    assigned = graph.bulk_add_nodes([
        {
            "t": int(nodes_by_id[nid]["t"]),
            "z": float(nodes_by_id[nid]["z"]),
            "y": float(nodes_by_id[nid]["y"]),
            "x": float(nodes_by_id[nid]["x"]),
        }
        for nid in ordered
    ])
    remap = dict(zip(ordered, assigned))

    if edges:
        graph.add_edge_attr_key("edge_prob", pl.Float64, 0.0)
        graph.bulk_add_edges([
            {
                "source_id": remap[int(edge["source_id"])],
                "target_id": remap[int(edge["target_id"])],
                "edge_prob": float(edge.get("edge_prob") or 0.0),
            }
            for edge in edges
        ])
    return graph


def read_estimated_n_total(geff_path: Path) -> float:
    """``estimated_number_of_nodes`` from GT GEFF extras -- the node-ratio
    denominator. NaN when absent, which makes adj_edge_jaccard NaN too."""
    try:
        meta = GeffMetadata.read(geff_path)
    except Exception:
        return float("nan")
    value = (meta.extra or {}).get("estimated_number_of_nodes")
    return float(value) if value is not None else float("nan")
'''


# Requires in the enclosing cell: os, np, math, cKDTree, VOXEL_SCALE_UM,
# `_position_um`, and the vendored ranker blocks (loader + context) already
# executed, so `LOCAL_ASSOCIATION_RANKER`, `_ranker_context` and
# `_ranker_aliases` exist.
#
# Scores every geometric candidate association with the public ranker and
# returns blended evidence per (source, target).
#
# Candidates are enumerated the way the ranker was trained: every node at t+1
# within the relink's relaxed gate of a node at t. Scoring only the ILP's own
# edges would be cheaper, but `candidate_rank_dist` and `candidate_count` are
# defined over the *geometric* candidate set -- feeding a different set would
# shift two of the 22 features and quietly degrade the ranking while every
# shape check still passed.
RANKER_ASSOC = '''
# ------------------------------------------------------------- ranker scoring
ASSOC_RANKER = os.environ.get("BIOHUB_ASSOC_RANKER", "0") != "0"
ASSOC_RANKER_WEIGHT = float(os.environ.get("BIOHUB_ASSOC_RANKER_WEIGHT", "0.85"))
ASSOC_RANKER_PRIMARY_WEIGHT = float(
    os.environ.get("BIOHUB_ASSOC_RANKER_PRIMARY_WEIGHT", "0.15")
)


def ranker_edge_evidence(nodes_by_id, raw_edges, stats):
    """Blended evidence per (source, target): 0.85*ranker + 0.15*edge_prob.

    Returns {} when the ranker is off, so the caller falls back to edge_prob and
    the pipeline reproduces its previous behaviour exactly.

    The artifact's stated runtime_intent is "a constrained local association
    tie-breaker, not a global edge veto", so this only ever *reorders* which
    candidate wins a contested node. Nothing is dropped on a low score.
    """
    if not ASSOC_RANKER or not nodes_by_id:
        return {}

    # Imported here rather than assumed: the baseline filter cell only pulls
    # cKDTree in inside the gap-repair helpers, so it is not reliably in scope
    # at module level.
    from scipy.spatial import cKDTree

    global nodes_by_id_global_for_ranker
    nodes_by_id_global_for_ranker = nodes_by_id

    context = _ranker_context(nodes_by_id, raw_edges)
    position_um = context["position_um"]
    ids_by_t = context["ids_by_t"]

    learned = {}
    for edge in raw_edges:
        key = (int(edge["source_id"]), int(edge["target_id"]))
        value = edge.get("edge_prob")
        try:
            prob = float(value)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(prob):
            continue
        if prob < 0.0 or prob > 1.0:
            prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, prob))))
        learned[key] = max(learned.get(key, 0.0), float(np.clip(prob, 0.0, 1.0)))

    # Predecessor of each node, taken from the graph we were handed, so the
    # predicted position uses the same constant-velocity model the baseline
    # relink uses (MOTION_RELINK_VELOCITY_WEIGHT).
    predecessor = {}
    for edge in raw_edges:
        target_id = int(edge["target_id"])
        if target_id not in predecessor:
            predecessor[target_id] = int(edge["source_id"])

    records = []
    for t in sorted(ids_by_t):
        source_ids = ids_by_t.get(t, [])
        target_ids = ids_by_t.get(t + 1, [])
        if not source_ids or not target_ids:
            continue
        target_points = np.stack([position_um[i] for i in target_ids], axis=0)
        tree = cKDTree(target_points)
        for source_id in source_ids:
            source_pos = position_um[source_id]
            neighbours = tree.query_ball_point(source_pos, r=MOTION_RELINK_RELAXED_UM)
            if not neighbours:
                continue
            prev_id = predecessor.get(source_id)
            if prev_id is not None and prev_id in position_um:
                predicted = source_pos + MOTION_RELINK_VELOCITY_WEIGHT * (
                    source_pos - position_um[prev_id]
                )
            else:
                predicted = source_pos
            ranked = sorted(
                neighbours,
                key=lambda j: float(np.linalg.norm(target_points[j] - source_pos)),
            )
            count = len(ranked)
            for rank, j in enumerate(ranked, start=1):
                target_id = target_ids[j]
                raw_um = float(np.linalg.norm(position_um[target_id] - source_pos))
                motion_um = float(np.linalg.norm(position_um[target_id] - predicted))
                key = (source_id, target_id)
                records.append({
                    "source_id": source_id,
                    "target_id": target_id,
                    "raw_distance_um": raw_um,
                    "motion_distance_um": motion_um,
                    "primary_prob": learned.get(key, 0.0),
                    "has_learned_edge": key in learned,
                    "candidate_rank_dist": rank,
                    "candidate_count": count,
                    "predicted_position_um": predicted,
                    "context": context,
                })

    stats["ranker_candidates"] = len(records)
    if not records:
        return {}

    matrix = _ranker_matrix(records)
    probs = LOCAL_ASSOCIATION_RANKER.predict_proba(matrix)

    evidence = {}
    for record, prob in zip(records, probs):
        key = (record["source_id"], record["target_id"])
        evidence[key] = (
            ASSOC_RANKER_WEIGHT * float(prob)
            + ASSOC_RANKER_PRIMARY_WEIGHT * float(record["primary_prob"])
        )
    stats["ranker_scored_pairs"] = len(evidence)
    stats["ranker_mean_milli"] = int(round(1000.0 * float(np.mean(probs))))
    return evidence
'''


# Requires in the enclosing cell: os, np, VOXEL_SCALE_UM, and a prior
# definition of motion_relink_edges (the baseline one, which this shadows).
ASSOC_WRAPPER = '''
# ---------------------------------------------------------------- association
# Step 1: stop `motion_relink_edges` from discarding the learned edge set.
#
# Baseline behaviour, unchanged and still the default: the relink runs a 1-to-1
# Hungarian over every node pair within `raw <= gate_um`, and cell 12 does
# `edges = motion_edges` -- the ILP/transformer edges are thrown away wholesale.
# Two things follow, both measured:
#
#   * every alternative pairing the Hungarian scores has `prob = 0.0`, because
#     `learned_edge_probs` only contains pairs the ILP already selected. The
#     "learned bonus" is a ~1um tie-break, not an association model.
#   * `linear_sum_assignment` is strictly 1-to-1, so every division the ILP
#     emitted is deleted before scoring. That is why the cached `ilp_div*`
#     variants -- which lower the ILP's division cost so a fork can pay for
#     itself -- could never have shown a gain.
#
# `fill` keeps the ILP edges and uses the relink only for nodes the ILP left
# unlinked. `ASSOC_MAX_OUT_DEGREE = 2` lets an ILP division survive.
#
# Implemented as a wrapper rather than a rewrite: cell 12's caller is untouched,
# because the list returned here already *contains* the ILP edges. The ILP edge
# set is recoverable from `learned_edge_probs` alone -- the caller builds it from
# the post-stage-0 edges, keyed by (source, target).
ASSOC_MODE = os.environ.get("BIOHUB_ASSOC_MODE", "replace")            # replace | fill
ASSOC_MAX_OUT_DEGREE = int(os.environ.get("BIOHUB_ASSOC_MAX_OUT_DEGREE", "1"))  # 2 = allow divisions
ASSOC_ILP_PROB_MIN = float(os.environ.get("BIOHUB_ASSOC_ILP_PROB_MIN", "0.0"))  # ILP edge floor
# Declared here, not in the ranker block, so this wrapper stands alone: a
# notebook without the ranker artifact attached (every sweep built before
# today) still binds the name and runs the previous behaviour.
ASSOC_RANKER = os.environ.get("BIOHUB_ASSOC_RANKER", "0") != "0"

_baseline_motion_relink_edges = motion_relink_edges


def motion_relink_edges(nodes_by_id, stats, learned_edge_probs=None):
    matched = _baseline_motion_relink_edges(nodes_by_id, stats, learned_edge_probs)
    stats["assoc_mode_fill"] = 1 if ASSOC_MODE == "fill" else 0
    if ASSOC_MODE != "fill":
        return matched

    # The ranker only changes the ORDER in which candidates claim their targets,
    # which is what decides a contested node. Nothing is dropped for scoring
    # low -- that would be the "global edge veto" the artifact's runtime_intent
    # explicitly warns against. With the ranker off this is edge_prob, i.e.
    # exactly the previous behaviour.
    #
    # Evidence is built here rather than passed in, because cell 12's call site
    # is unmodified: `learned_edge_probs` already *is* the post-stage-0 edge set
    # keyed by (source, target), which is all `_ranker_context` needs.
    ranker_evidence = {}
    if ASSOC_RANKER:
        scorer = globals().get("ranker_edge_evidence")
        if scorer is None:
            # Asked for the ranker and it is not there. Fail loudly: running on
            # silently means shipping the previous pipeline under a label that
            # claims otherwise, which is the exact shape of the 0.898 bug.
            raise RuntimeError(
                "BIOHUB_ASSOC_RANKER is on but ranker_edge_evidence is not defined. "
                "The notebook was built without the ranker block, or the artifact "
                "pilkwang/biohub-local-association-ranker-unet300-v1 is not attached."
            )
        reconstructed = [
            {"source_id": s, "target_id": t, "edge_prob": p}
            for (s, t), p in (learned_edge_probs or {}).items()
        ]
        ranker_evidence = scorer(nodes_by_id, reconstructed, stats)
    stats["assoc_ranker_pairs_used"] = len(ranker_evidence)

    def order_key(source_id, target_id, prob):
        return float(ranker_evidence.get((source_id, target_id), float(prob)))

    scale = np.asarray(VOXEL_SCALE_UM, dtype=np.float64)

    def position_um(node_id):
        node = nodes_by_id[node_id]
        return np.array(
            [float(node["z"]), float(node["y"]), float(node["x"])], dtype=np.float64
        ) * scale

    in_parent: dict[int, int] = {}
    out_count: dict[int, int] = {}
    selected: list[dict[str, object]] = []

    # Best parent first, so when in-degree 1 forces a choice the strongest link
    # is the one that survives -- ranked by the ranker where it has an opinion,
    # by the ILP's own probability otherwise.
    ranked = sorted(
        ((s, t, p) for (s, t), p in (learned_edge_probs or {}).items()),
        key=lambda item: -order_key(item[0], item[1], item[2]),
    )
    dropped = 0
    for source_id, target_id, prob in ranked:
        if source_id not in nodes_by_id or target_id not in nodes_by_id:
            continue
        if float(prob) < ASSOC_ILP_PROB_MIN:
            continue
        if target_id in in_parent or out_count.get(source_id, 0) >= ASSOC_MAX_OUT_DEGREE:
            dropped += 1
            continue
        in_parent[target_id] = source_id
        out_count[source_id] = out_count.get(source_id, 0) + 1
        selected.append({
            "source_id": source_id,
            "target_id": target_id,
            "edge_prob": float(prob),
            "distance_um": float(
                np.linalg.norm(position_um(target_id) - position_um(source_id))
            ),
            "motion_distance_um": float("nan"),
            "motion_relinked": 0,
            "motion_pass": "ilp",
        })

    # Same ordering rule for the relink fills. These are the nodes the ILP left
    # unlinked -- exactly the contested, dense-region cases the ranker exists
    # for, so taking the Hungarian's arbitrary emission order here would waste
    # most of its value.
    added = 0
    fills = sorted(
        matched,
        key=lambda e: -order_key(
            int(e["source_id"]), int(e["target_id"]), e.get("edge_prob") or 0.0
        ),
    )
    for edge in fills:
        source_id = int(edge["source_id"])
        target_id = int(edge["target_id"])
        if target_id in in_parent or out_count.get(source_id, 0) >= ASSOC_MAX_OUT_DEGREE:
            continue
        in_parent[target_id] = source_id
        out_count[source_id] = out_count.get(source_id, 0) + 1
        selected.append(edge)
        added += 1

    stats["assoc_ilp_edges_kept"] = len(selected) - added
    stats["assoc_ilp_edges_dropped_degree"] = dropped
    stats["assoc_relink_edges_added"] = added
    stats["assoc_divisions_kept"] = sum(1 for c in out_count.values() if c >= 2)
    stats["motion_relink_edges"] = len(selected)
    return selected
'''
