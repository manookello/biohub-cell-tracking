"""Parent-driven division repair over CLAIMED candidates.

Source: public/analyticaobscura__biohub-lb-942/biohub-lb-942.ipynb (public LB 0.942).

What the trace found
--------------------

`biohub-divtrace`, 29 annotated GT divisions on 20 held-out volumes:

    parent detected           29/29
    BOTH daughters detected   22/29
    parent out-degree 1       22/29
    -> daughters present, parent eligible, still missed:  16/29

So in 16 of 29 the division is entirely present in the graph. The parent is
detected, both daughters are detected, the parent has exactly one child, one
daughter is already correctly attached -- and the second daughter is detected and
attached to the wrong node. Only 7/29 are a detection failure. This is not a
detector problem.

`add_safe_divisions_postlink` cannot reach any of those 16, because its candidate
set excludes anything already linked:

    candidate_ids = [n for n in child_frame_ids if n not in incoming and n not in used_targets]

Why the previous attempt missed it
----------------------------------

`biohub-backdiv` was written for exactly this case and made zero steals. It was
DAUGHTER-driven: it grouped by each node's top-ranked parent, so it only ever
proposed a parent that the daughter ranked FIRST. The trace shows why that fails
-- median predicted sister separation is 10.55um, so the true parent sits roughly
5um from each daughter and some other cell is frequently closer. The correct
parent was routinely the daughter's second choice and was never considered.

This pass is PARENT-driven: for every parent with exactly one child, look at
every node in the sister neighbourhood -- claimed or not -- and take the best.

Cost model
----------

Edge-count neutral when the daughter is claimed (one edge removed, one added) and
+1 edge when it is an orphan. So T_pred is unchanged or barely moved, and the
node term of adj = J*(1 - 0.1*(T_pred-T_true)/T_true) stays put. The real risk is
stealing a CORRECT edge, which costs twice: a lost true edge plus a false fork.

That risk is what CLAIMED_DIV_MARGIN_UM controls, and it is swept including
NEGATIVE values. Negative means "take the daughter even if the new parent is
geometrically worse", which the trace says is sometimes right -- the wrongly
assigned parent is often the closer one. There is no prior for this knob, so the
holdout picks it.

Off by default; with CLAIMED_DIV_ENABLE = 0 the pass returns edges unchanged.

Never hand-edit the generated notebook; re-run this instead.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Base changed 2026-09-22 to baselines/baseline-0947-harmonic-fusion.ipynb, our
# best-scoring notebook (public LB 0.947, submissions 56182589 / 56371162). It
# is the direct descendant of the previous base, redoctopusk/biohub-942tta --
# 86/86 top-level defs, same names, only three env knobs and four function
# bodies apart -- so every patch below still applies. That was verified: all
# ten anchors hit exactly once, in cells 0, 2, 5, 9 and 10 as expected.
#
# What the 942tta base contributed and this one inherits: the pipeline's
# detection TTA already runs 8 augmented views through model.encode(), which
# returns (unet_features, det_logits), and the stock notebook averages only
# det_logits while discarding all 8 augmented FEATURE maps. unet_out is what
# feeds the edge transformer, so the edge model had been scoring on a single
# un-augmented pass. The cell-4 patch accumulates and un-augments the features
# too: TTA-ensembled edge features for no extra GPU. It matters here because
# divtrace says 16/29 divisions have the second daughter linked to the WRONG
# node -- better edge features attack that at source, where add_claimed_divisions
# only repairs it afterwards.
SOURCE = ROOT / "baselines" / "baseline-0947-harmonic-fusion.ipynb"
TARGET = ROOT / "biohub-claimdiv.ipynb"
SLUG = "biohub-claimdiv"
TITLE = "Biohub claimdiv"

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
    "BIOHUB_SCORE_AXIS = 'public 0.942 harness + parent-driven division repair over "
    "CLAIMED candidates (divtrace: 16/29 GT divisions present but unlinked)'"
)

C0_VAL_OLD = 'os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "4"'
C0_VAL_NEW = (
    'os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "10"  # the 20 volumes / 29 GT divisions\n'
    "#   the trace was measured on, so div_tp and div_fn stay comparable with tp=7 fn=22."
)

# The sweep must not be allowed to ship its own pick. Cell 10 calls
# write_test_submission(selected_label) whenever a candidate clears the margin,
# which REWRITES submission.csv. On 2026-09-07 it selected tight55 on a +0.00225
# proxy delta and the LB went 0.946 (56080632) -> 0.944 (56083842): a proxy
# measured on train films the U-Net memorised does not transfer at this size.
# Pinning the margin to 99 keeps the whole sweep table -- which is the entire
# point of this run, since the margin ladder is the experiment -- while making
# what we ship deterministic. Read div_tp/div_fn from the table, then set the
# winning margin as a hard env value in a follow-up run.
C0_PIN_OLD = 'os.environ["BIOHUB_PPSWEEP_SELECT_MARGIN"] = "0.001"'
C0_PIN_NEW = 'os.environ["BIOHUB_PPSWEEP_SELECT_MARGIN"] = "99"'

C1_GUARD_OLD = "_EXPECTED_NUMERIC = {"
C1_GUARD_NEW = '_EXPECTED_NUMERIC = {\n    "BIOHUB_PPSWEEP_SELECT_MARGIN": 99,'

C2_OLD = 'MOTION_RELINK_MAX_FRAME_NODES = int(os.environ.get("BIOHUB_MOTION_RELINK_MAX_FRAME_NODES", "2600"))'
C2_NEW = C2_OLD + '''
# ---- parent-driven division repair over claimed candidates ---------------
# divtrace: 16 of 29 GT divisions have the parent detected, both daughters
# detected and the parent holding exactly one child -- the second daughter is
# simply linked to the wrong node. safe-div cannot see it (orphans only) and the
# daughter-driven backdiv never proposed the right parent (it was the daughter's
# second choice, because sisters sit ~10.5um apart).
CLAIMED_DIV_ENABLE = int(os.environ.get("BIOHUB_CLAIMED_DIV_ENABLE", "0"))
CLAIMED_DIV_MAX_UM = float(os.environ.get("BIOHUB_CLAIMED_DIV_MAX_UM", "9.0"))
CLAIMED_DIV_SISTER_MAX_UM = float(os.environ.get("BIOHUB_CLAIMED_DIV_SISTER_MAX_UM", "14.0"))
# How much better, in microns, the fork parent must be than the daughter's
# current parent. MAY BE NEGATIVE: the trace says the wrong parent is often the
# geometrically closer one, so demanding an improvement can reject every real case.
CLAIMED_DIV_MARGIN_UM = float(os.environ.get("BIOHUB_CLAIMED_DIV_MARGIN_UM", "0.0"))
# Donor policy, corrected after run 1. The v1 guard required the donor to KEEP a
# child, which is backwards: the target case is a daughter whose only link is the
# wrong one, so leaving that donor childless is the correct outcome -- and the
# guard blocked every case the pass exists for (zero steals at margin >= -1.0).
# Meanwhile it permitted stealing from a donor with TWO children, which destroys
# an already-correct fork; that is what took div_tp from 7 to 4 at margin -3.0.
# So: a donor may be orphaned, but a forking donor is never robbed.
CLAIMED_DIV_ALLOW_ORPHAN_DONOR = int(os.environ.get("BIOHUB_CLAIMED_DIV_ALLOW_ORPHAN_DONOR", "1"))
CLAIMED_DIV_MAX_DONOR_CHILDREN = int(os.environ.get("BIOHUB_CLAIMED_DIV_MAX_DONOR_CHILDREN", "1"))
CLAIMED_DIV_FRAME_FRAC_CAP = float(os.environ.get("BIOHUB_CLAIMED_DIV_FRAME_FRAC_CAP", "0.0076"))
CLAIMED_DIV_GLOBAL_FRAC_CAP = float(os.environ.get("BIOHUB_CLAIMED_DIV_GLOBAL_FRAC_CAP", "0.00375"))'''

C5_FUNC_ANCHOR = "def add_safe_divisions_postlink("
C5_FUNC = '''def add_claimed_divisions(
    nodes_by_id: dict[int, dict[str, object]],
    edges: list[dict[str, object]],
    stats: dict[str, int],
    dataset: str | None = None,
) -> list[dict[str, object]]:
    """Parent-driven fork repair that may take an already-linked daughter.

    For every parent holding exactly one child, consider every node in the sister
    neighbourhood regardless of whether something already claims it, and attach
    the best one as a second daughter -- detaching it from its current parent.
    """
    if not CLAIMED_DIV_ENABLE or not edges or not nodes_by_id:
        return edges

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

    global_cap = max(1, int(round(max(1, len(edges)) * CLAIMED_DIV_GLOBAL_FRAC_CAP)))
    steals: list[tuple[int, int, int | None]] = []
    used_targets: set[int] = set()
    used_parents: set[int] = set()

    for t in sorted(ids_by_t):
        source_ids = ids_by_t.get(t, [])
        target_ids = ids_by_t.get(t + 1, [])
        if not source_ids or not target_ids:
            continue
        target_pos = np.stack([_position_um(nodes_by_id[i]) for i in target_ids])
        target_tree = cKDTree(target_pos)

        frame_cap = max(1, int(round(len(source_ids) * CLAIMED_DIV_FRAME_FRAC_CAP)))
        added_this_frame = 0

        for p in source_ids:
            kids = children_of.get(p, [])
            if len(kids) != 1 or p in used_parents:
                continue
            existing = kids[0]
            if existing not in nodes_by_id:
                continue
            stats["claimed_div_parents_considered"] += 1
            p_pos = _position_um(nodes_by_id[p])
            existing_pos = _position_um(nodes_by_id[existing])

            best = None
            for i in target_tree.query_ball_point(p_pos, CLAIMED_DIV_MAX_UM):
                q = target_ids[int(i)]
                if q == existing or q in used_targets:
                    continue
                q_pos = target_pos[int(i)]
                sister = float(np.linalg.norm(q_pos - existing_pos))
                if sister > CLAIMED_DIV_SISTER_MAX_UM:
                    stats["claimed_div_sister_rejected"] += 1
                    continue
                parent_dist = float(np.linalg.norm(q_pos - p_pos))
                old_parent = parent_of.get(q)
                if old_parent is None:
                    # Orphan: safe-div already owns this case, and taking it here
                    # would double-count. Skip so the two passes stay disjoint.
                    stats["claimed_div_orphan_skipped"] += 1
                    continue
                if old_parent == p:
                    continue
                old_dist = float(np.linalg.norm(
                    _position_um(nodes_by_id[old_parent]) - q_pos))
                if (old_dist - parent_dist) < CLAIMED_DIV_MARGIN_UM:
                    stats["claimed_div_margin_rejected"] += 1
                    continue
                _donor_kids = len(children_of.get(old_parent, []))
                # Never rob a donor that is already forking -- that trades a real
                # division for a speculative one and cost 3 true positives in v1.
                if _donor_kids > CLAIMED_DIV_MAX_DONOR_CHILDREN:
                    stats["claimed_div_donor_forking_rejected"] += 1
                    continue
                if not CLAIMED_DIV_ALLOW_ORPHAN_DONOR and _donor_kids <= 1:
                    stats["claimed_div_donor_childless_rejected"] += 1
                    continue
                score = parent_dist + 0.15 * sister
                if best is None or score < best[0]:
                    best = (score, q, old_parent)

            if best is None:
                continue
            if len(steals) >= global_cap:
                stats["claimed_div_skipped_cap"] += 1
                break
            if added_this_frame >= frame_cap:
                stats["claimed_div_skipped_frame_cap"] += 1
                break
            _score, q, old_parent = best
            steals.append((p, q, old_parent))
            used_targets.add(q)
            used_parents.add(p)
            children_of.setdefault(p, []).append(q)
            children_of[old_parent] = [c for c in children_of[old_parent] if c != q]
            parent_of[q] = p
            added_this_frame += 1
        if len(steals) >= global_cap:
            break

    if not steals:
        return edges

    drop = {(old_parent, q) for _p, q, old_parent in steals if old_parent is not None}
    kept = [e for e in edges
            if (int(e["source_id"]), int(e["target_id"])) not in drop]
    for p, q, _old in steals:
        kept.append({"source_id": p, "target_id": q, "edge_prob": None})
    stats["claimed_div_added"] = len(steals)
    return kept


def add_safe_divisions_postlink('''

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
    edges = add_claimed_divisions(nodes_by_id, edges, stats, dataset=dataset)
    if stats["claimed_div_added"]:
        print(f"  [{dataset}] claimed-candidate divisions: "
              f"added={stats['claimed_div_added']} "
              f"considered={stats['claimed_div_parents_considered']} "
              f"margin_rej={stats['claimed_div_margin_rejected']} "
              f"sister_rej={stats['claimed_div_sister_rejected']} "
              f"donor_orphan_rej={stats['claimed_div_donor_childless_rejected']} "
              f"donor_forking_rej={stats['claimed_div_donor_forking_rejected']}")
'''

C5_STATS_OLD = '        "safe_division_skipped_cap": 0,'
C5_STATS_NEW = '''        "safe_division_skipped_cap": 0,
        "claimed_div_parents_considered": 0,
        "claimed_div_sister_rejected": 0,
        "claimed_div_orphan_skipped": 0,
        "claimed_div_margin_rejected": 0,
        "claimed_div_donor_childless_rejected": 0,
        "claimed_div_donor_forking_rejected": 0,
        "claimed_div_skipped_cap": 0,
        "claimed_div_skipped_frame_cap": 0,
        "claimed_div_added": 0,'''

C9_OLD = '    "GAP_CLOSE_REUSE_UM", "OUTPUT_EDGE_MAX_UM",\n]'
C9_NEW = (
    '    "GAP_CLOSE_REUSE_UM", "OUTPUT_EDGE_MAX_UM",\n'
    '    "CLAIMED_DIV_ENABLE", "CLAIMED_DIV_MARGIN_UM", "CLAIMED_DIV_MAX_UM",\n'
    '    "CLAIMED_DIV_SISTER_MAX_UM", "CLAIMED_DIV_ALLOW_ORPHAN_DONOR",\n'
    '    "CLAIMED_DIV_MAX_DONOR_CHILDREN",\n'
    '    "CLAIMED_DIV_GLOBAL_FRAC_CAP", "CLAIMED_DIV_FRAME_FRAC_CAP",\n'
    "]"
)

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
    # The margin sweep is the experiment. Negative values take the daughter even
    # when the fork parent is geometrically worse, which the trace says is often
    # the real situation -- the wrong parent tends to be the closer one. Demanding
    # a strict improvement is what made backdiv reject every case.
    # v1 located the band: margin >= -1.0 gave zero steals, -3.0 gave steals that
    # cost 3 true positives -- but that damage was the donor guard letting forking
    # donors be robbed, now forbidden. Re-sweep the same band with the corrected
    # policy, finely, since this is where the transition lives.
    "cd_mneg1": {"CLAIMED_DIV_ENABLE": 1, "CLAIMED_DIV_MARGIN_UM": -1.0},
    "cd_mneg2": {"CLAIMED_DIV_ENABLE": 1, "CLAIMED_DIV_MARGIN_UM": -2.0},
    "cd_mneg3": {"CLAIMED_DIV_ENABLE": 1, "CLAIMED_DIV_MARGIN_UM": -3.0},
    "cd_mneg5": {"CLAIMED_DIV_ENABLE": 1, "CLAIMED_DIV_MARGIN_UM": -5.0},
    # Two of the 22 traced divisions have predicted sisters beyond the 14um gate
    # (max 16.23um), so this recovers those as well.
    "cd_mneg3_s17": {"CLAIMED_DIV_ENABLE": 1, "CLAIMED_DIV_MARGIN_UM": -3.0,
                     "CLAIMED_DIV_SISTER_MAX_UM": 17.0},
    # Control on the corrected policy: keep v1's rule (donor must retain a child)
    # so the sweep can show directly what the donor fix was worth.
    "cd_mneg3_v1donor": {"CLAIMED_DIV_ENABLE": 1, "CLAIMED_DIV_MARGIN_UM": -3.0,
                         "CLAIMED_DIV_ALLOW_ORPHAN_DONOR": 0},
    # Control: the confirmed linking winner, so the sweep can still pick it.
    "tight55": {"MOTION_RELINK_TIGHT_UM": 5.5},
}'''


PATCHES: list[tuple[int, str, str]] = [
    (0, C0_LABEL_OLD, C0_LABEL_NEW),
    (0, C0_VAL_OLD, C0_VAL_NEW),
    (0, C0_PIN_OLD, C0_PIN_NEW),
    (1, C1_GUARD_OLD, C1_GUARD_NEW),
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
    for key in ("CLAIMED_DIV_ENABLE", "CLAIMED_DIV_MARGIN_UM",
                "CLAIMED_DIV_SISTER_MAX_UM", "CLAIMED_DIV_GLOBAL_FRAC_CAP",
                "CLAIMED_DIV_FRAME_FRAC_CAP", "MOTION_RELINK_TIGHT_UM"):
        if f'"{key}"' not in sweepable:
            raise SystemExit(f"Guard failed -- {key} is not in PP_SWEEP_KEYS")

    required = {
        "off by default": 'CLAIMED_DIV_ENABLE = int(os.environ.get("BIOHUB_CLAIMED_DIV_ENABLE", "0"))',
        "early return": "if not CLAIMED_DIV_ENABLE or not edges or not nodes_by_id:",
        "parent-driven": "for p in source_ids:",
        "one child only": "if len(kids) != 1 or p in used_parents:",
        "claimed candidates allowed": "old_parent = parent_of.get(q)",
        "orphans left to safe-div": '"claimed_div_orphan_skipped"',
        "old edge removed": "drop = {(old_parent, q) for _p, q, old_parent in steals",
        "pass is called": "edges = add_claimed_divisions(",
        "stats initialised": '"claimed_div_added": 0,',
        "DeepCenter epoch 2": 'os.environ["BIOHUB_DEEPCENTER_EXPECTED_EPOCH"] = "2"',
        "holdout 20": 'os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "10"',
        "resubmit path": "write_test_submission(selected_label)",
        # The sweep must be measurement-only. Both halves matter: the environ
        # line is what cell 10 reads, and the guard entry is what makes cell 1
        # abort if a later edit reverts it.
        "sweep pinned": 'os.environ["BIOHUB_PPSWEEP_SELECT_MARGIN"] = "99"',
        "sweep pin guarded": '"BIOHUB_PPSWEEP_SELECT_MARGIN": 99,',
        # The base's own contribution: augmented encoder features are reused for
        # the edge model instead of being discarded. Its no-op abort must survive,
        # or a silent failure would read as a clean null result.
        "edge-TTA installed": "EDGE_TTA patch installed and enabled in",
        "edge-TTA enabled": "os.environ['BIOHUB_EDGE_FEATURE_TTA'] = '1'",
        "edge-TTA no-op abort": "EDGE-TTA NO-OP",
    }
    for label, needle in required.items():
        if needle not in whole:
            raise SystemExit(f"Guard failed -- {label}: missing {needle!r}")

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
          f"{len(required) + 6} guards pass.")


if __name__ == "__main__":
    main()

