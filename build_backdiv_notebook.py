"""Backward-association division pass (MPM, CVPR 2020), swept on the 0.942 harness.

Source: public/analyticaobscura__biohub-lb-942/biohub-lb-942.ipynb (public LB 0.942).

The idea
--------

From arXiv 2002.10749, "MPM: Joint Representation of Motion and Position Map for
Cell Tracking" (Hayashida & Nishimura, CVPR 2020), posted without comment in
Kaggle discussion 739731. Its load-bearing choice:

    "We treat the cell motion from t to t-1 in order to naturally define a cell
     division event when a mother cell divides into two daughter cells by one
     motion from a cell."

and how a division is then read off:

    "If two estimated cell positions m^k_{t-1}, m^l_{t-1} were updated to one
     tracked cell position T^j_{t-1}, these detected cells are registered as new
     born cells ... daughter cells of T^j."

Backwards, a division is not a 1-to-2 assignment. It is two independent 1-to-1
assignments that happen to converge on the same parent.

Why this is the right fix for our measured failure
--------------------------------------------------

`motion_relink_edges` runs a forward Hungarian, sources@t -> targets@t+1, which
is strictly 1-to-1 and structurally cannot emit a fork. `add_safe_divisions_postlink`
then tries to patch that up by scanning only targets with NO incoming edge:

    candidate_ids = [n for n in child_frame_ids if n not in incoming and n not in used_targets]

But the forward assignment has already given every well-detected node a parent,
so a real second daughter is almost never an orphan and never becomes a
candidate. That is the mechanism behind the audit result: of 29 annotated GT
divisions, 19 never get a candidate generated at all, 15 of them with the nearest
candidate a median 28um away. And it is why no post-process knob moved divisions
-- across 11 swept configs div_tp never left 5 and div_fn never left 13.

This pass drops the orphan requirement. Each node at t+1 scores its own best
parent at t; where two nodes prefer the same parent, the parent forks and the
second daughter is RE-PARENTED rather than required to be unclaimed.

Edge-count neutral
------------------

Stealing a daughter removes its old incoming edge and adds a new one, so node and
edge counts are unchanged. adjusted_edge_jaccard = J * (1 - 0.1*(T_pred-T_true)/T_true)
is therefore untouched by the node term -- unlike `add_safe_divisions_postlink`,
which only ever ADDS edges. That is what made A1-A3 cost 0.004: extra forks landed
on unannotated cells, invisible to division_jaccard but fully visible to the edge
and node terms. This pass cannot do that.

Precision gates
---------------

The whole risk is swapping a correct edge for a wrong one, so the steal is gated:

  * the new parent must beat the daughter's current parent by BACKWARD_DIV_MARGIN_UM
    -- a daughter only moves when the evidence is clearly better, not merely better;
  * the two daughters must be within BACKWARD_DIV_SISTER_MAX_UM of each other;
  * the parent must currently have exactly one child (so the result is a clean fork,
    never out-degree 3, which the notebook's final audit asserts against);
  * the donor parent must keep at least one child unless
    BACKWARD_DIV_ALLOW_ORPHAN_PARENT is set -- otherwise a steal silently truncates
    another track;
  * per-frame and global quotas mirroring the safe-div caps.

Off by default: with BACKWARD_DIV_ENABLE = 0 the pass returns `edges` unchanged
and the pipeline is byte-identical to the public 0.942.

Never hand-edit the generated notebook; re-run this instead.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "public" / "analyticaobscura__biohub-lb-942" / "biohub-lb-942.ipynb"
TARGET = ROOT / "biohub-backdiv.ipynb"
SLUG = "biohub-backdiv"
TITLE = "Biohub backdiv"

DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
)

DATASET_SOURCES = [
    "pilkwang/biohub-deepcenter-unet3d-center-prior-v1",
    "pilkwang/biohub-temporal-unet3d-seed314159-v1",
    "pilkwang/biohub-tracking-support-pack-50ep-v1",
]

C0_LABEL_OLD = (
    "BIOHUB_SCORE_AXIS = 'public 0.939 base + holdout-selected post-process configuration'"
)
C0_LABEL_NEW = (
    "BIOHUB_SCORE_AXIS = 'public 0.942 harness + MPM-style backward-association "
    "division pass (arXiv 2002.10749, discussion 739731)'"
)

C0_VAL_OLD = 'os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "4"'
C0_VAL_NEW = (
    'os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "10"  # 20 volumes, 29 annotated GT\n'
    "#   divisions -- the same set the e1b audit measured, so div_tp/div_fn here are\n"
    "#   directly comparable with the tp=7 fp=11 fn=22 reference."
)

# ---- cell 2: constants ----------------------------------------------------
C2_OLD = 'MOTION_RELINK_MAX_FRAME_NODES = int(os.environ.get("BIOHUB_MOTION_RELINK_MAX_FRAME_NODES", "2600"))'
C2_NEW = C2_OLD + '''
# ---- MPM-style backward-association division pass (arXiv 2002.10749) -----
# Forward 1-to-1 linking cannot emit a fork, and the safe-div repair only looks
# at unclaimed nodes -- so a second daughter that the forward pass already gave
# to another parent is invisible. Backwards, a division is just two nodes
# choosing the same parent. Off by default.
BACKWARD_DIV_ENABLE = int(os.environ.get("BIOHUB_BACKWARD_DIV_ENABLE", "0"))
BACKWARD_DIV_MAX_UM = float(os.environ.get("BIOHUB_BACKWARD_DIV_MAX_UM", "9.0"))
BACKWARD_DIV_SISTER_MAX_UM = float(os.environ.get("BIOHUB_BACKWARD_DIV_SISTER_MAX_UM", "14.0"))
# The precision knob: how much better the new parent must be, in microns, before
# a daughter is taken from its current parent.
BACKWARD_DIV_MARGIN_UM = float(os.environ.get("BIOHUB_BACKWARD_DIV_MARGIN_UM", "1.0"))
BACKWARD_DIV_LEARNED_BONUS = float(os.environ.get("BIOHUB_BACKWARD_DIV_LEARNED_BONUS", "0.0"))
BACKWARD_DIV_ALLOW_ORPHAN_PARENT = int(os.environ.get("BIOHUB_BACKWARD_DIV_ALLOW_ORPHAN_PARENT", "0"))
BACKWARD_DIV_FRAME_FRAC_CAP = float(os.environ.get("BIOHUB_BACKWARD_DIV_FRAME_FRAC_CAP", "0.0076"))
BACKWARD_DIV_GLOBAL_FRAC_CAP = float(os.environ.get("BIOHUB_BACKWARD_DIV_GLOBAL_FRAC_CAP", "0.00375"))'''

# ---- cell 5: the pass itself, inserted before add_safe_divisions_postlink --
C5_FUNC_ANCHOR = "def add_safe_divisions_postlink("
C5_FUNC = '''def add_backward_divisions(
    nodes_by_id: dict[int, dict[str, object]],
    edges: list[dict[str, object]],
    stats: dict[str, int],
    dataset: str | None = None,
    learned_edge_probs: dict[tuple[int, int], float] | None = None,
) -> list[dict[str, object]]:
    """MPM-style backward association (arXiv 2002.10749).

    Each node at t+1 scores its own best parent at t. Where two nodes prefer the
    same parent, that parent forks -- the second daughter is re-parented instead
    of being required to be unclaimed, which is the constraint that hides real
    daughters from `add_safe_divisions_postlink`.

    Edge-count neutral: every steal removes one incoming edge and adds one.
    """
    if not BACKWARD_DIV_ENABLE or not edges or not nodes_by_id:
        return edges

    learned_edge_probs = learned_edge_probs or {}

    def _bd_prob(source_id: int, target_id: int) -> float:
        value = learned_edge_probs.get((source_id, target_id), 0.0)
        try:
            value = float(value)
        except (TypeError, ValueError):
            return 0.0
        if not np.isfinite(value) or value < 0.0 or value > 1.0:
            return 0.0
        return value

    parent_of: dict[int, int] = {}
    children_of: dict[int, list[int]] = {}
    for edge in edges:
        s = int(edge["source_id"])
        q = int(edge["target_id"])
        parent_of[q] = s
        children_of.setdefault(s, []).append(q)

    ids_by_t: dict[int, list[int]] = {}
    for node_id, node in nodes_by_id.items():
        ids_by_t.setdefault(int(node["t"]), []).append(node_id)

    global_cap = max(1, int(round(max(1, len(edges)) * BACKWARD_DIV_GLOBAL_FRAC_CAP)))
    steals: list[tuple[int, int, int]] = []  # (new_parent, daughter, old_parent)
    used_targets: set[int] = set()
    used_parents: set[int] = set()

    def _bd_cost(parent_id: int, target_id: int, dist_um: float) -> float:
        return dist_um - BACKWARD_DIV_LEARNED_BONUS * _bd_prob(parent_id, target_id)

    for t in sorted(ids_by_t):
        source_ids = ids_by_t.get(t, [])
        target_ids = ids_by_t.get(t + 1, [])
        if not source_ids or not target_ids:
            continue
        source_pos = np.stack([_position_um(nodes_by_id[i]) for i in source_ids])
        source_tree = cKDTree(source_pos)

        # Backward preference: every node at t+1 ranks the parents it can reach.
        preference: dict[int, list[tuple[float, int]]] = {}
        for q in target_ids:
            q_pos = _position_um(nodes_by_id[q])
            near = source_tree.query_ball_point(q_pos, BACKWARD_DIV_MAX_UM)
            if not near:
                continue
            ranked = []
            for i in near:
                p = source_ids[int(i)]
                d = float(np.linalg.norm(source_pos[int(i)] - q_pos))
                ranked.append((_bd_cost(p, q, d), p))
            ranked.sort()
            preference[q] = ranked

        by_parent: dict[int, list[int]] = {}
        for q, ranked in preference.items():
            by_parent.setdefault(ranked[0][1], []).append(q)

        frame_cap = max(1, int(round(len(source_ids) * BACKWARD_DIV_FRAME_FRAC_CAP)))
        added_this_frame = 0
        for p, wanters in sorted(by_parent.items()):
            if len(wanters) < 2:
                continue
            stats["backward_div_parents_considered"] += 1
            if p in used_parents:
                continue
            kids = children_of.get(p, [])
            # Exactly one existing child: the result is a clean fork. Zero would
            # mean inventing both daughters, two is already a division.
            if len(kids) != 1:
                stats["backward_div_wrong_out_degree"] += 1
                continue
            existing = kids[0]
            existing_pos = _position_um(nodes_by_id[existing])

            best_q = None
            best_gain = 0.0
            for q in wanters:
                if q == existing or q in used_targets:
                    continue
                cost_new = preference[q][0][0]
                old_parent = parent_of.get(q)
                if old_parent is None:
                    # Unclaimed: safe-div's own territory, leave it there.
                    continue
                old_dist = float(np.linalg.norm(
                    _position_um(nodes_by_id[old_parent]) - _position_um(nodes_by_id[q])
                ))
                cost_old = _bd_cost(old_parent, q, old_dist)
                gain = cost_old - cost_new
                if gain < BACKWARD_DIV_MARGIN_UM:
                    stats["backward_div_margin_rejected"] += 1
                    continue
                sister = float(np.linalg.norm(_position_um(nodes_by_id[q]) - existing_pos))
                if sister > BACKWARD_DIV_SISTER_MAX_UM:
                    stats["backward_div_sister_rejected"] += 1
                    continue
                if not BACKWARD_DIV_ALLOW_ORPHAN_PARENT and len(children_of.get(old_parent, [])) <= 1:
                    stats["backward_div_donor_childless_rejected"] += 1
                    continue
                if gain > best_gain:
                    best_gain = gain
                    best_q = q

            if best_q is None:
                continue
            if len(steals) >= global_cap:
                stats["backward_div_skipped_cap"] += 1
                break
            if added_this_frame >= frame_cap:
                stats["backward_div_skipped_frame_cap"] += 1
                break
            old_parent = parent_of[best_q]
            steals.append((p, best_q, old_parent))
            used_targets.add(best_q)
            used_parents.add(p)
            children_of.setdefault(p, []).append(best_q)
            children_of[old_parent] = [c for c in children_of[old_parent] if c != best_q]
            parent_of[best_q] = p
            added_this_frame += 1
        if len(steals) >= global_cap:
            break

    if not steals:
        return edges

    drop = {(old_parent, q) for _p, q, old_parent in steals}
    kept = [
        e for e in edges
        if (int(e["source_id"]), int(e["target_id"])) not in drop
    ]
    for p, q, _old in steals:
        kept.append({"source_id": p, "target_id": q, "edge_prob": None})
    stats["backward_div_added"] = len(steals)
    return kept


def add_safe_divisions_postlink('''

# ---- cell 5: call it, right after the safe-div repair ---------------------
C5_CALL_OLD = '''    edges = add_safe_divisions_postlink(
        nodes_by_id,
        edges,
        stats,
        dataset=dataset,
        deepcenter_bundle=deepcenter_bundle,
        frame_cache=repair_frame_cache,
        deepcenter_cache=deepcenter_heatmap_cache,
    )
'''
C5_CALL_NEW = '''    edges = add_safe_divisions_postlink(
        nodes_by_id,
        edges,
        stats,
        dataset=dataset,
        deepcenter_bundle=deepcenter_bundle,
        frame_cache=repair_frame_cache,
        deepcenter_cache=deepcenter_heatmap_cache,
    )
    edges = add_backward_divisions(
        nodes_by_id,
        edges,
        stats,
        dataset=dataset,
        learned_edge_probs=locals().get("learned_edge_probs"),
    )
    if stats["backward_div_added"]:
        print(f"  [{dataset}] backward-association divisions: "
              f"added={stats['backward_div_added']} "
              f"considered={stats['backward_div_parents_considered']} "
              f"margin_rejected={stats['backward_div_margin_rejected']} "
              f"sister_rejected={stats['backward_div_sister_rejected']} "
              f"donor_childless_rejected={stats['backward_div_donor_childless_rejected']}")
'''

C5_STATS_OLD = '        "safe_division_skipped_cap": 0,'
C5_STATS_NEW = '''        "safe_division_skipped_cap": 0,
        "backward_div_parents_considered": 0,
        "backward_div_wrong_out_degree": 0,
        "backward_div_margin_rejected": 0,
        "backward_div_sister_rejected": 0,
        "backward_div_donor_childless_rejected": 0,
        "backward_div_skipped_cap": 0,
        "backward_div_skipped_frame_cap": 0,
        "backward_div_added": 0,'''

# ---- cell 9: sweepable ----------------------------------------------------
C9_OLD = '    "GAP_CLOSE_REUSE_UM", "OUTPUT_EDGE_MAX_UM",\n]'
C9_NEW = (
    '    "GAP_CLOSE_REUSE_UM", "OUTPUT_EDGE_MAX_UM",\n'
    '    "BACKWARD_DIV_ENABLE", "BACKWARD_DIV_MARGIN_UM", "BACKWARD_DIV_MAX_UM",\n'
    '    "BACKWARD_DIV_SISTER_MAX_UM", "BACKWARD_DIV_ALLOW_ORPHAN_PARENT",\n'
    "]"
)

# ---- cell 10: candidates --------------------------------------------------
C10_OLD = '''PP_CANDIDATES: dict[str, dict] = {
    "gap45": {"GAP_CLOSE_UM": 4.5},
    "tight55": {"MOTION_RELINK_TIGHT_UM": 5.5},
    "relaxed9": {"MOTION_RELINK_RELAXED_UM": 9.0},
    "bonus125": {"MOTION_RELINK_LEARNED_BONUS": 1.25},
    "gap2step40": {"GAP2_MAX_STEP_UM": 4.0},
    "reuse28": {"GAP_CLOSE_REUSE_UM": 2.8},
    "dcgap035": {"DEEPCENTER_GAP_THRESHOLD": 0.35},
}'''

C10_NEW = '''PP_CANDIDATES: dict[str, dict] = {
    # The confirmed linking winner, carried forward as the control.
    "tight55": {"MOTION_RELINK_TIGHT_UM": 5.5},
    # --- MPM backward association (arXiv 2002.10749) ------------------------
    # BACKWARD_DIV_MARGIN_UM is the precision knob: how much better, in microns,
    # the new parent must be before a daughter is taken from its current one.
    # Swept from strict to permissive because we have no prior for it -- this
    # pass has never been run on this data.
    "back_m20": {"BACKWARD_DIV_ENABLE": 1, "BACKWARD_DIV_MARGIN_UM": 2.0},
    "back_m10": {"BACKWARD_DIV_ENABLE": 1, "BACKWARD_DIV_MARGIN_UM": 1.0},
    "back_m05": {"BACKWARD_DIV_ENABLE": 1, "BACKWARD_DIV_MARGIN_UM": 0.5},
    # Sister radius at the GT maximum (13.7um) rather than the safe-div 14.0,
    # paired with the middle margin.
    "back_m10_s10": {"BACKWARD_DIV_ENABLE": 1, "BACKWARD_DIV_MARGIN_UM": 1.0,
                     "BACKWARD_DIV_SISTER_MAX_UM": 10.0},
    # Allow the donor parent to be left childless: strictly more divisions, at
    # the cost of truncating whatever track lost its only child.
    "back_m10_orphan": {"BACKWARD_DIV_ENABLE": 1, "BACKWARD_DIV_MARGIN_UM": 1.0,
                        "BACKWARD_DIV_ALLOW_ORPHAN_PARENT": 1},
    # Best backward setting stacked on the confirmed linking winner.
    "back_m10_tight55": {"BACKWARD_DIV_ENABLE": 1, "BACKWARD_DIV_MARGIN_UM": 1.0,
                         "MOTION_RELINK_TIGHT_UM": 5.5},
}'''


PATCHES: list[tuple[int, str, str]] = [
    (0, C0_LABEL_OLD, C0_LABEL_NEW),
    (0, C0_VAL_OLD, C0_VAL_NEW),
    (2, C2_OLD, C2_NEW),
    (5, C5_STATS_OLD, C5_STATS_NEW),
    (5, C5_FUNC_ANCHOR, C5_FUNC),
    (5, C5_CALL_OLD, C5_CALL_NEW),
    (9, C9_OLD, C9_NEW),
    (10, C10_OLD, C10_NEW),
]


def main() -> None:
    if not SOURCE.is_file():
        raise SystemExit(f"Missing source notebook: {SOURCE}")

    notebook = json.loads(SOURCE.read_text(encoding="utf-8"))
    code_indices = [
        i for i, cell in enumerate(notebook["cells"]) if cell["cell_type"] == "code"
    ]

    for cell_no, old, new in PATCHES:
        cell = notebook["cells"][code_indices[cell_no]]
        source = "".join(cell["source"])
        hits = source.count(old)
        if hits != 1:
            raise SystemExit(
                f"Patch guard failed in code cell {cell_no}: expected exactly 1 match, "
                f"found {hits}.\n  looking for: {old[:130]!r}"
            )
        cell["source"] = source.replace(old, new).splitlines(keepends=True)

    whole = "\n".join(
        "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"
    )

    sweepable = whole.split("PP_SWEEP_KEYS = [", 1)[1].split("]", 1)[0]
    for key in ("BACKWARD_DIV_ENABLE", "BACKWARD_DIV_MARGIN_UM",
                "BACKWARD_DIV_SISTER_MAX_UM", "BACKWARD_DIV_ALLOW_ORPHAN_PARENT",
                "MOTION_RELINK_TIGHT_UM"):
        if f'"{key}"' not in sweepable:
            raise SystemExit(f"Guard failed -- {key} is not in PP_SWEEP_KEYS")

    required = {
        "off by default": 'BACKWARD_DIV_ENABLE = int(os.environ.get("BIOHUB_BACKWARD_DIV_ENABLE", "0"))',
        "early return when off": "if not BACKWARD_DIV_ENABLE or not edges or not nodes_by_id:",
        "pass is called": "edges = add_backward_divisions(",
        "clean fork only": "if len(kids) != 1:",
        "margin gate": "if gain < BACKWARD_DIV_MARGIN_UM:",
        "sister gate": "if sister > BACKWARD_DIV_SISTER_MAX_UM:",
        "donor guard": "BACKWARD_DIV_ALLOW_ORPHAN_PARENT and len(children_of.get(old_parent, []))",
        "old edge removed": "drop = {(old_parent, q) for _p, q, old_parent in steals}",
        "stats initialised": '"backward_div_added": 0,',
        "0.941 base intact": 'os.environ["BIOHUB_GAP_CLOSE_UM"] = "5.0"',
        "DeepCenter epoch 2": 'os.environ["BIOHUB_DEEPCENTER_EXPECTED_EPOCH"] = "2"',
        "holdout 20": 'os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "10"',
        "resubmit path": "write_test_submission(selected_label)",
    }
    for label, needle in required.items():
        if needle not in whole:
            raise SystemExit(f"Guard failed -- {label}: missing {needle!r}")

    for stale in ('"BIOHUB_SAFE_DIV_DIVERGE_UM"] = "1.5"',
                  '"BIOHUB_SAFE_DIV_DIVERGE_UM"] = "2.12"'):
        if stale in whole:
            raise SystemExit(f"A regressed value leaked into the base config: {stale!r}")

    TARGET.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")

    metadata = {
        "id": f"amosokello451/{SLUG}",
        "title": TITLE,
        "code_file": TARGET.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu"],
        "dataset_sources": DATASET_SOURCES,
        "kernel_sources": [],
        "competition_sources": ["biohub-cell-tracking-during-development"],
        "model_sources": [],
        "docker_image": DOCKER_IMAGE,
        "machine_shape": "NvidiaTeslaT4",
    }
    meta_path = TARGET.parent / f"{SLUG}.kernel-metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {TARGET.name} ({TARGET.stat().st_size} bytes)")
    print(f"Wrote {meta_path.name}")
    print(f"All {len(PATCHES)} patches applied exactly once; "
          f"{len(required) + 5} guards pass.")


if __name__ == "__main__":
    main()
