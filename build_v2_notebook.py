"""Build the v2 submission notebook from the 0.902 baseline.

The baseline notebook is the source of truth; this script re-emits it with a
division-recall stage bolted onto the Cell 11 post-processing chain and the
matching BIOHUB_* knobs appended to the Cell 5 preset.

`BIOHUB_PRESET=baseline` disables every v2 addition, which restores the exact
0.902 behaviour, so the new notebook is a strict superset of the old one.

    python build_v2_notebook.py [--out biohub-v2-division-recall.ipynb]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = HERE / "biohub-0-902-motion-division-calibration.ipynb"

PRESET_CELL = 4   # sets BIOHUB_* env vars -- the only place tuning happens
CONFIG_CELL = 5   # reads BIOHUB_* into module constants
FILTER_CELL = 11  # post-processing + submission writer


# --------------------------------------------------------------------------
# Cell 5 addition: v2 knobs.
# --------------------------------------------------------------------------

CONFIG_PATCH = '''

# ==========================================================================
# v2: division-recall calibration.
#
# The baseline pipeline cannot emit divisions before this stage. Its linking
# step (motion_relink_edges) is a one-to-one Hungarian assignment, and
# OUTPUT_SINGLE_PARENT_REPAIR then trims any node to a single parent, so the
# only source of two-child nodes is add_safe_divisions_postlink -- capped at
# SAFE_DIV_GLOBAL_FRAC_CAP = 0.4% of edges with a hard 4.7 um parent radius.
#
# Division jaccard carries 0.1 of the competition score, and a division edge
# adds no nodes, so it is invisible to the (1 - 0.1 * total_node_ratio) node
# penalty. Its only cost is one potential edge false positive out of ~1e5.
# That asymmetry is what boost_divisions exploits.
#
# BIOHUB_V2_PRESET=baseline turns all of this off and reproduces 0.902 exactly.
# (Named BIOHUB_V2_PRESET, not BIOHUB_PRESET: the latter is already a plain
# label variable in the preset cell above and is not an env var at all.)
# ==========================================================================
V2_PRESET = os.environ.get("BIOHUB_V2_PRESET", "v2").strip().lower()
_V2 = V2_PRESET != "baseline"


def _v2_flag(name: str, default_on: bool = True) -> bool:
    """The preset is authoritative; env vars only tune *within* the v2 preset.

    This precedence is not cosmetic. The preset cell above writes the live
    values unconditionally, so when env won, BIOHUB_V2_PRESET=baseline still
    left BIOHUB_DIVBOOST_ENABLE=1 switched on -- while flags with no env line,
    REQUIRE_MOTHER_HISTORY in particular, correctly followed the preset and
    turned *off*. The baseline rung therefore ran divboost with its evidence
    gate disabled: looser than any rung on the ladder, and worth -0.003 on the
    public LB (0.901 -> 0.898). Baseline must mean baseline.
    """
    if not _V2:
        return False
    raw = os.environ.get(name)
    if raw is not None:
        return raw.strip() != "0"
    return default_on


DIVBOOST_ENABLE = _v2_flag("BIOHUB_DIVBOOST_ENABLE")

# Geometry. All thresholds are microns and are compared against distances
# built through VOXEL_SCALE_UM, never against raw voxel deltas.
DIVBOOST_MAX_UM = float(os.environ.get("BIOHUB_DIVBOOST_MAX_UM", "8.5"))
DIVBOOST_SISTER_MAX_UM = float(os.environ.get("BIOHUB_DIVBOOST_SISTER_MAX_UM", "11.0"))
# Sister floor is the duplicate-detection guard: two detections of one nucleus
# look like a perfectly symmetric division with near-zero sister separation.
# Real daughters are pushed apart by roughly a nuclear diameter.
DIVBOOST_SISTER_MIN_UM = float(os.environ.get("BIOHUB_DIVBOOST_SISTER_MIN_UM", "2.6"))
DIVBOOST_EXISTING_CHILD_MAX_UM = float(os.environ.get("BIOHUB_DIVBOOST_EXISTING_CHILD_MAX_UM", "9.0"))

# Scoring weights (lower total = better). Symmetry is the discriminative term:
# a mitotic mother sits near the midpoint of its two daughters, so |d1 - d2|
# is small, whereas a mother wrongly paired with an unrelated free node is
# lopsided. Distance alone -- the baseline's rule -- cannot see that.
DIVBOOST_SYMMETRY_W = float(os.environ.get("BIOHUB_DIVBOOST_SYMMETRY_W", "1.4"))
DIVBOOST_SISTER_W = float(os.environ.get("BIOHUB_DIVBOOST_SISTER_W", "0.15"))
DIVBOOST_MAX_SCORE = float(os.environ.get("BIOHUB_DIVBOOST_MAX_SCORE", "16.0"))

# Evidence gates on the mother.
DIVBOOST_REQUIRE_MOTHER_HISTORY = _v2_flag("BIOHUB_DIVBOOST_REQUIRE_MOTHER_HISTORY")
DIVBOOST_MOTHER_MIN_TRACK_LEN = int(os.environ.get("BIOHUB_DIVBOOST_MOTHER_MIN_TRACK_LEN", "3"))

# Terminal case: a mother whose track ends, with two free daughters in range.
# It repairs two edges at once when it fires, but it is the permissive branch:
# on structureless synthetic frames at 8 um nucleus spacing -- where every
# acceptance is by construction a false positive -- it produced 63% of all
# accepted divisions, and disabling it cut total added edges from 0.10% to
# 0.02% of the graph. The one-child branch is far better constrained because
# the mother already has a confirmed child to be symmetric about. Off by
# default; promote it only once the one-child rung has proven itself on the LB.
DIVBOOST_ALLOW_TERMINAL = _v2_flag("BIOHUB_DIVBOOST_ALLOW_TERMINAL", default_on=False)
DIVBOOST_TERMINAL_MAX_UM = float(os.environ.get("BIOHUB_DIVBOOST_TERMINAL_MAX_UM", "7.0"))

# Budgets. Every additive stage in this notebook is capped per frame and
# globally; this one is no exception. The baseline's equivalent caps are
# SAFE_DIV_FRAME_FRAC_CAP=0.0076 / SAFE_DIV_GLOBAL_FRAC_CAP=0.00375.
#
# These are guard rails, not the tuning axis. Measured on dense synthetic
# frames, the geometry gates bind long before the budget does: caps of 0.006,
# 0.012 and 0.030 all produced byte-identical output. Tune DIVBOOST_MAX_SCORE
# and DIVBOOST_ALLOW_TERMINAL for volume; leave these as the backstop that
# keeps a bad threshold from flooding the graph.
DIVBOOST_FRAME_FRAC_CAP = float(os.environ.get("BIOHUB_DIVBOOST_FRAME_FRAC_CAP", "0.030"))
DIVBOOST_GLOBAL_FRAC_CAP = float(os.environ.get("BIOHUB_DIVBOOST_GLOBAL_FRAC_CAP", "0.012"))
DIVBOOST_FRAME_ABS_CAP = int(os.environ.get("BIOHUB_DIVBOOST_FRAME_ABS_CAP", "120"))

CONFIG_DISPLAY.update({
    "v2_preset": V2_PRESET,
    "divboost_enable": DIVBOOST_ENABLE,
    "divboost_max_um": DIVBOOST_MAX_UM,
    "divboost_sister_max_um": DIVBOOST_SISTER_MAX_UM,
    "divboost_sister_min_um": DIVBOOST_SISTER_MIN_UM,
    "divboost_existing_child_max_um": DIVBOOST_EXISTING_CHILD_MAX_UM,
    "divboost_symmetry_w": DIVBOOST_SYMMETRY_W,
    "divboost_sister_w": DIVBOOST_SISTER_W,
    "divboost_max_score": DIVBOOST_MAX_SCORE,
    "divboost_require_mother_history": DIVBOOST_REQUIRE_MOTHER_HISTORY,
    "divboost_mother_min_track_len": DIVBOOST_MOTHER_MIN_TRACK_LEN,
    "divboost_allow_terminal": DIVBOOST_ALLOW_TERMINAL,
    "divboost_terminal_max_um": DIVBOOST_TERMINAL_MAX_UM,
    "divboost_frame_frac_cap": DIVBOOST_FRAME_FRAC_CAP,
    "divboost_global_frac_cap": DIVBOOST_GLOBAL_FRAC_CAP,
    "divboost_frame_abs_cap": DIVBOOST_FRAME_ABS_CAP,
})

print("v2 preset:", V2_PRESET, "| divboost:", DIVBOOST_ENABLE)
'''


# --------------------------------------------------------------------------
# Cell 4 addition: the live v2 settings, alongside the existing 0.902 probe.
# Cell 5 only supplies defaults -- anything set here is what actually runs.
# --------------------------------------------------------------------------

PRESET_PATCH = '''
# --- v2: division-recall axis -------------------------------------------
# Set BIOHUB_V2_PRESET to "baseline" to fall back to the exact 0.902 run.
os.environ["BIOHUB_V2_PRESET"] = "__V2_PRESET__"
os.environ["BIOHUB_DIVBOOST_ENABLE"] = "1"
os.environ["BIOHUB_DIVBOOST_MAX_UM"] = "8.5"
os.environ["BIOHUB_DIVBOOST_SISTER_MIN_UM"] = "2.6"
os.environ["BIOHUB_DIVBOOST_SISTER_MAX_UM"] = "11.0"
os.environ["BIOHUB_DIVBOOST_EXISTING_CHILD_MAX_UM"] = "9.0"
os.environ["BIOHUB_DIVBOOST_SYMMETRY_W"] = "1.4"
# The evidence gate. Written explicitly because leaving it implicit is exactly
# how it silently ended up off on the 0.898 run: it had no line here, so it
# followed the preset while ENABLE followed the env and stayed on.
os.environ["BIOHUB_DIVBOOST_REQUIRE_MOTHER_HISTORY"] = "__REQUIRE_HISTORY__"
os.environ["BIOHUB_DIVBOOST_MOTHER_MIN_TRACK_LEN"] = "3"
os.environ["BIOHUB_DIVBOOST_MAX_SCORE"] = "__MAX_SCORE__"
os.environ["BIOHUB_DIVBOOST_ALLOW_TERMINAL"] = "__ALLOW_TERMINAL__"
# Guard rails, not knobs -- the geometry gates bind first.
os.environ["BIOHUB_DIVBOOST_GLOBAL_FRAC_CAP"] = "0.012"
os.environ["BIOHUB_DIVBOOST_FRAME_FRAC_CAP"] = "0.030"

# Sweep ladder, one submission per rung, in this order. Rung 0 first: it
# proves the plumbing is inert before anything is allowed to change.
#
#   0. BIOHUB_V2_PRESET=baseline            -> must reproduce 0.902 exactly
#   1. MAX_SCORE=8.0                        -> smallest real change
#   2. MAX_SCORE=12.0
#   3. MAX_SCORE=16.0
#   4. MAX_SCORE=12.0, ALLOW_TERMINAL=1     -> the permissive branch, last
#
# LB history, so nobody re-runs a known-bad rung:
#   baseline (divboost off)                              0.901
#   ungated one-child, MAX_SCORE=12, 1114 divisions      0.898
# That second row is NOT rung 2 -- it is the precedence bug described in
# _v2_flag, which ran the one-child branch with REQUIRE_MOTHER_HISTORY off.
# It is the loosest configuration the code can express and sits off the
# ladder entirely. Its lesson is about volume, not about the hypothesis:
# 1114 added forks moved the 0.1-weighted division term by less than the
# edge false positives cost, so the geometry alone is not selective enough.
# Rung 1 is the first honest test -- the gate on, the volume dial at its
# lowest setting.
#
# MAX_SCORE is the sharp dial: on dense synthetic frames it moved accepted
# volume 52 -> 139 -> 148 across 8/12/16 and saturated past 16. MAX_UM
# saturates past 10.0, so widening it further only adds lopsided pairs that
# the score term rejects anyway.
#
# Read run_stats.csv between rungs:
#   divboost_added_divisions  volume actually admitted
#   division_like_sources     total two-child nodes, baseline pass included
#   edge_to_node_ratio        MUST stay flat -- divisions add no nodes, so
#                             any drift here means something else changed
# Stop at the first rung where the public LB drops and keep the rung before.
'''


# --------------------------------------------------------------------------
# Cell 11 addition: the boost_divisions stage.
# --------------------------------------------------------------------------

DIVBOOST_SRC = '''

def _divboost_backward_depth(
    nodes_by_id: dict[int, dict[str, object]],
    edges: list[dict[str, object]],
) -> dict[int, int]:
    """Length of the unambiguous single-predecessor chain ending at each node.

    Used as the mother-history gate: a node reached through k consecutive
    one-parent links is an established track, not a fresh detection. Computed
    in one sweep over ascending t, which is valid because every surviving edge
    is frame-consecutive by this point in the chain.
    """
    parents: dict[int, list[int]] = {}
    for edge in edges:
        parents.setdefault(int(edge["target_id"]), []).append(int(edge["source_id"]))

    depth: dict[int, int] = {}
    for node_id in sorted(nodes_by_id, key=lambda nid: int(nodes_by_id[nid]["t"])):
        preds = parents.get(node_id)
        if preds and len(preds) == 1:
            depth[node_id] = depth.get(preds[0], 0) + 1
        else:
            depth[node_id] = 0
    return depth


def boost_divisions(
    nodes_by_id: dict[int, dict[str, object]],
    edges: list[dict[str, object]],
    stats: dict[str, int],
) -> list[dict[str, object]]:
    """Second, symmetry-aware division pass.

    Runs after add_safe_divisions_postlink and only ever *adds* edges between
    nodes that already exist, so it cannot move the node ratio that
    adj_edge_jaccard penalises. Two mother shapes are considered:

      one-child  mother already has exactly one child; a free node at t+1 is
                 proposed as the sister.
      terminal   mother has no child at all; a pair of free nodes at t+1 is
                 proposed as both daughters.

    A node is only ever claimed as a daughter once, and a mother never leaves
    with more than two children.
    """
    if not DIVBOOST_ENABLE or not edges or not nodes_by_id:
        return edges

    out_by_source: dict[int, list[dict[str, object]]] = {}
    in_targets: set[int] = set()
    for edge in edges:
        out_by_source.setdefault(int(edge["source_id"]), []).append(edge)
        in_targets.add(int(edge["target_id"]))

    ids_by_t: dict[int, list[int]] = {}
    for node_id, node in nodes_by_id.items():
        ids_by_t.setdefault(int(node["t"]), []).append(node_id)

    depth = (
        _divboost_backward_depth(nodes_by_id, edges)
        if DIVBOOST_REQUIRE_MOTHER_HISTORY
        else {}
    )

    global_cap = max(1, int(round(max(1, len(edges)) * DIVBOOST_GLOBAL_FRAC_CAP)))
    search_um = max(DIVBOOST_MAX_UM, DIVBOOST_TERMINAL_MAX_UM)
    added: list[dict[str, object]] = []
    used_targets: set[int] = set()

    for t in sorted(ids_by_t):
        if len(added) >= global_cap:
            stats["divboost_skipped_cap"] += 1
            break

        child_ids = ids_by_t.get(t + 1)
        if not child_ids:
            continue

        free_ids = [cid for cid in child_ids if cid not in in_targets and cid not in used_targets]
        if not free_ids:
            continue
        stats["divboost_free_children"] += len(free_ids)

        free_um = np.asarray([_position_um(nodes_by_id[cid]) for cid in free_ids], dtype=float)
        free_tree = cKDTree(free_um)

        mother_ids = ids_by_t[t]
        proposals: list[tuple[float, int, tuple[int, ...], tuple[float, ...]]] = []

        for mother_id in mother_ids:
            if DIVBOOST_REQUIRE_MOTHER_HISTORY and depth.get(mother_id, 0) < DIVBOOST_MOTHER_MIN_TRACK_LEN:
                continue

            children = out_by_source.get(mother_id, [])
            if len(children) > 1:
                continue

            mother = nodes_by_id[mother_id]
            mother_um = _position_um(mother)
            near = free_tree.query_ball_point(mother_um, search_um)
            if not near:
                continue

            if len(children) == 1:
                kept_id = int(children[0]["target_id"])
                kept = nodes_by_id.get(kept_id)
                if kept is None or int(kept["t"]) != t + 1:
                    continue
                kept_dist = edge_distance_um(mother, kept)
                if kept_dist > DIVBOOST_EXISTING_CHILD_MAX_UM:
                    continue

                for idx in near:
                    cand_id = free_ids[idx]
                    cand = nodes_by_id[cand_id]
                    cand_dist = float(np.linalg.norm(free_um[idx] - mother_um))
                    if cand_dist > DIVBOOST_MAX_UM:
                        continue
                    sister = edge_distance_um(kept, cand)
                    if not (DIVBOOST_SISTER_MIN_UM <= sister <= DIVBOOST_SISTER_MAX_UM):
                        continue
                    score = (
                        cand_dist
                        + DIVBOOST_SYMMETRY_W * abs(cand_dist - kept_dist)
                        + DIVBOOST_SISTER_W * sister
                    )
                    if score > DIVBOOST_MAX_SCORE:
                        continue
                    proposals.append((score, mother_id, (cand_id,), (cand_dist,)))
                continue

            if not DIVBOOST_ALLOW_TERMINAL:
                continue

            in_range = [
                (idx, float(np.linalg.norm(free_um[idx] - mother_um)))
                for idx in near
            ]
            in_range = [item for item in in_range if item[1] <= DIVBOOST_TERMINAL_MAX_UM]
            if len(in_range) < 2:
                continue
            in_range.sort(key=lambda item: item[1])
            # Only the nearest few are plausible daughters; this keeps the
            # pair enumeration linear in practice on dense frames.
            in_range = in_range[:6]

            for i in range(len(in_range)):
                for j in range(i + 1, len(in_range)):
                    idx_a, dist_a = in_range[i]
                    idx_b, dist_b = in_range[j]
                    id_a, id_b = free_ids[idx_a], free_ids[idx_b]
                    sister = edge_distance_um(nodes_by_id[id_a], nodes_by_id[id_b])
                    if not (DIVBOOST_SISTER_MIN_UM <= sister <= DIVBOOST_SISTER_MAX_UM):
                        continue
                    score = (
                        0.5 * (dist_a + dist_b)
                        + DIVBOOST_SYMMETRY_W * abs(dist_a - dist_b)
                        + DIVBOOST_SISTER_W * sister
                    )
                    if score > DIVBOOST_MAX_SCORE:
                        continue
                    proposals.append((score, mother_id, (id_a, id_b), (dist_a, dist_b)))

        stats["divboost_candidates"] += len(proposals)
        if not proposals:
            continue

        frame_cap = min(
            DIVBOOST_FRAME_ABS_CAP,
            max(1, int(round(len(mother_ids) * DIVBOOST_FRAME_FRAC_CAP))),
        )
        proposals.sort(key=lambda item: item[0])
        used_mothers: set[int] = set()
        added_this_frame = 0

        for score, mother_id, target_ids, dists in proposals:
            if added_this_frame >= frame_cap:
                break
            if len(added) + len(target_ids) > global_cap:
                stats["divboost_skipped_cap"] += 1
                break
            if mother_id in used_mothers:
                continue
            if any(tid in used_targets or tid in in_targets for tid in target_ids):
                continue

            for tid, dist in zip(target_ids, dists):
                added.append({
                    "source_id": mother_id,
                    "target_id": tid,
                    "edge_prob": None,
                    "distance_um": float(dist),
                    "divboost": 1,
                })
                used_targets.add(tid)
            used_mothers.add(mother_id)
            added_this_frame += 1
            if len(target_ids) == 1:
                stats["divboost_one_child_divisions"] += 1
            else:
                stats["divboost_terminal_divisions"] += 1

    if not added:
        return edges

    stats["divboost_added_edges"] = len(added)
    stats["divboost_added_divisions"] = (
        stats["divboost_one_child_divisions"] + stats["divboost_terminal_divisions"]
    )
    return [*edges, *added]

'''

DIVBOOST_STATS = '''        "divboost_free_children": 0,
        "divboost_candidates": 0,
        "divboost_one_child_divisions": 0,
        "divboost_terminal_divisions": 0,
        "divboost_added_divisions": 0,
        "divboost_added_edges": 0,
        "divboost_skipped_cap": 0,
'''


PRESET_TOKENS = (
    "__V2_PRESET__",
    "__MAX_SCORE__",
    "__ALLOW_TERMINAL__",
    "__REQUIRE_HISTORY__",
)


def render_preset_patch(
    preset: str,
    max_score: float,
    allow_terminal: bool,
    require_history: bool,
) -> str:
    """Fill the ladder dials into PRESET_PATCH.

    Only these vary across the sweep rungs; everything else in the block is a
    geometry gate that binds before them.
    """
    rendered = (
        PRESET_PATCH
        .replace("__V2_PRESET__", preset)
        .replace("__MAX_SCORE__", f"{max_score:.1f}")
        .replace("__ALLOW_TERMINAL__", "1" if allow_terminal else "0")
        .replace("__REQUIRE_HISTORY__", "1" if require_history else "0")
    )
    left = [tok for tok in PRESET_TOKENS if tok in rendered]
    if left:
        raise SystemExit(f"preset patch: unsubstituted placeholders {left}")
    return rendered


def patch_preset_cell(src: str, patch: str) -> str:
    if "BIOHUB_V2_PRESET" in src:
        raise SystemExit("preset cell already patched")
    anchor = 'print("BIOHUB_PRESET:", BIOHUB_PRESET)'
    if anchor not in src:
        raise SystemExit("preset cell: print anchor not found")
    return src.replace(anchor, patch.strip("\n") + "\n\n" + anchor, 1)


def patch_config_cell(src: str) -> str:
    if "DIVBOOST_ENABLE" in src:
        raise SystemExit("config cell already patched")
    anchor = 'print("Biohub learned UNet + node-transformer + ILP submission")'
    if anchor not in src:
        raise SystemExit("config cell: print anchor not found")
    return src.replace(anchor, CONFIG_PATCH.strip("\n") + "\n\n" + anchor, 1)


def patch_filter_cell(src: str) -> str:
    if "boost_divisions" in src:
        raise SystemExit("filter cell already patched")

    # 1. cKDTree import, next to the existing scipy import.
    old_import = "from scipy.optimize import linear_sum_assignment"
    if old_import not in src:
        raise SystemExit("filter cell: scipy import anchor not found")
    src = src.replace(
        old_import,
        old_import + "\nfrom scipy.spatial import cKDTree",
        1,
    )

    # 2. The new stage, inserted just before filter_output_graph.
    anchor = "def filter_output_graph("
    if anchor not in src:
        raise SystemExit("filter cell: filter_output_graph not found")
    src = src.replace(anchor, DIVBOOST_SRC.lstrip("\n") + "\n" + anchor, 1)

    # 3. Stats keys.
    stats_anchor = '        "linefit_smoothed_nodes": 0,\n'
    if stats_anchor not in src:
        raise SystemExit("filter cell: stats anchor not found")
    src = src.replace(stats_anchor, DIVBOOST_STATS + stats_anchor, 1)

    # 4. Wire the call in after add_safe_divisions_postlink.
    call_anchor = """    edges = add_safe_divisions_postlink(
        nodes_by_id,
        edges,
        stats,
        dataset=dataset,
        deepcenter_bundle=deepcenter_bundle,
        frame_cache=repair_frame_cache,
        deepcenter_cache=deepcenter_heatmap_cache,
    )
"""
    if call_anchor not in src:
        raise SystemExit("filter cell: add_safe_divisions_postlink call not found")
    src = src.replace(
        call_anchor,
        call_anchor + "    edges = boost_divisions(nodes_by_id, edges, stats)\n",
        1,
    )
    return src


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="biohub-v2-division-recall.ipynb")
    parser.add_argument(
        "--preset", default="v2", choices=("v2", "baseline"),
        help="rung 0 of the sweep is --preset baseline: divboost off, exact 0.902",
    )
    parser.add_argument("--max-score", type=float, default=12.0,
                        help="BIOHUB_DIVBOOST_MAX_SCORE; the sharp dial (rungs 1-3)")
    parser.add_argument("--allow-terminal", action="store_true",
                        help="BIOHUB_DIVBOOST_ALLOW_TERMINAL=1; the permissive branch (rung 4)")
    parser.add_argument(
        "--no-mother-history", action="store_true",
        help="drop the mother-history evidence gate; this is what the -0.003 "
             "run did by accident, so it now needs saying out loud",
    )
    args = parser.parse_args()

    preset_patch = render_preset_patch(
        args.preset,
        args.max_score,
        args.allow_terminal,
        require_history=not args.no_mother_history,
    )

    nb = json.loads(BASELINE.read_text(encoding="utf-8"))
    cells = nb["cells"]

    patches = (
        (PRESET_CELL, lambda src: patch_preset_cell(src, preset_patch)),
        (CONFIG_CELL, patch_config_cell),
        (FILTER_CELL, patch_filter_cell),
    )
    for index, patch in patches:
        cell = cells[index]
        if cell["cell_type"] != "code":
            raise SystemExit(f"cell {index} is {cell['cell_type']}, expected code")
        cell["source"] = patch("".join(cell["source"])).splitlines(keepends=True)

    # Kaggle re-runs the notebook from scratch; stale outputs only bloat the file.
    for cell in cells:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    out_path = HERE / args.out
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_path} ({out_path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
