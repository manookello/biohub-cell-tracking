"""E1b: audit every GT division against the candidates we generate.

Source: public/analyticaobscura__biohub-lb-941/biohub-lb-941.ipynb (public LB 0.941).

The question this answers
------------------------

On 20 held-out volumes the 0.941 pipeline scores division tp=7, fp=11, fn=22
(J_div = 0.175). We miss 22 of 29 annotated divisions -- recall 24%, precision
39%. The loss is dominated by FN, not FP.

That reframes E1. A learned ranker can only help if the candidates for those 22
missed divisions are *generated and then rejected*. If they are never generated,
no reranking of the survivors can recover them and the fix is upstream in
detection/linking instead. Nothing we have measured so far distinguishes those
two worlds, and they imply completely different work for the remaining weeks.

So this build emits two tables:

1. e1_safe_div_candidates.csv -- every candidate, now including the ones killed
   by mutual-NN and divergence (the previous dump logged only survivors, which
   made `is_mutual_nn` constant and `diverge_margin_um` a truncated
   distribution), each tagged with the stage that rejected it and with node
   positions so it can be matched to GT geometrically.

2. e1_gt_division_audit.csv -- ONE ROW PER ANNOTATED GT DIVISION, with the
   distance to the nearest candidate we generated at that frame and the stage
   that killed it. "NONE" in nearest_cand_stage means no candidate was proposed
   anywhere near a real division: that is the upstream-failure verdict.

Labelling by geometry, not by the bipartite matcher
---------------------------------------------------

The first dump labelled only 20 of 3039 rows. Its rule required BOTH the source
and the candidate to win a strict 1-to-1 match to GT nodes within 7um, and the
dataset is only ~2.8% annotated -- while safe-div candidates are by construction
unclaimed orphans, the nodes least likely to be annotated at all. Here we record
continuous distances to GT division geometry instead, so any radius can be
applied offline and no match is lost to 1-to-1 exclusivity.

Behaviour neutrality
--------------------

The candidate loop is restructured so each gate sets a reject reason instead of
`continue`-ing, the row is logged, and then the ORIGINAL stats increments and
`continue`s run in the original order. Each candidate still touches at most one
counter, candidates are still processed in the same order, and nothing reads
`stats` mid-loop -- so the totals are identical. `deepcenter_accept_repair_point`
is still called only when the geometry gates passed, via short-circuit, so the
deepcenter_* counters are untouched too. test_e1_dump.py proves this.

Never hand-edit the generated notebook; re-run this instead.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "public" / "analyticaobscura__biohub-lb-941" / "biohub-lb-941.ipynb"
TARGET = ROOT / "biohub-e1b-audit.ipynb"
SLUG = "biohub-e1b-audit"
TITLE = "Biohub e1b audit"

DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
)

DATASET_SOURCES = [
    "pilkwang/biohub-deepcenter-unet3d-center-prior-v1",
    "pilkwang/biohub-temporal-unet3d-seed314159-v1",
    "pilkwang/biohub-tracking-support-pack-50ep-v1",
]

C0_ANCHOR = 'os.environ["BIOHUB_DEEPCENTER_SAFE_DIV_THRESHOLD"] = "0.25"'
C0_ADD = (
    C0_ANCHOR + "\n"
    "\n"
    "# E1b audit. Measurement only -- the scoring path is untouched.\n"
    'os.environ["BIOHUB_E1_LOG_CANDIDATES"] = "1"\n'
    'os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "10"'
)

C5_GLOBALS_ANCHOR = "def add_safe_divisions_postlink("
C5_GLOBALS = '''# ---- E1b candidate dump + GT division audit (measurement only) ----------
E1_LOG_CANDIDATES = os.environ.get("BIOHUB_E1_LOG_CANDIDATES", "0") != "0"
E1_CANDIDATE_ROWS: list[dict[str, object]] = []
E1_GT_DIVISION_AUDIT: list[dict[str, object]] = []
E1_CANDIDATES_PATH = WORKING_DIR / "e1_safe_div_candidates.csv"
E1_AUDIT_PATH = WORKING_DIR / "e1_gt_division_audit.csv"


def add_safe_divisions_postlink('''

# ---- gate 1: mutual-NN -> reason instead of continue ----------------------
C5_MNN_OLD = (
    "                if SAFE_DIV_REQUIRE_MUTUAL_NN and candidate_id != mutual_nn_id:\n"
    '                    stats["safe_division_mutual_nn_rejected"] += 1\n'
    "                    continue"
)
C5_MNN_NEW = (
    '                _e1_reject = ""\n'
    "                if SAFE_DIV_REQUIRE_MUTUAL_NN and candidate_id != mutual_nn_id:\n"
    '                    _e1_reject = "mutual_nn"'
)

# ---- gate 2: forward divergence -> reasons instead of continues -----------
C5_DIV_OLD = (
    "                if SAFE_DIV_REQUIRE_DIVERGENCE:\n"
    "                    c1_succ = out_by_source.get(existing_child_id, [])\n"
    "                    q_succ = out_by_source.get(candidate_id, [])\n"
    "                    if len(c1_succ) != 1 or len(q_succ) != 1:\n"
    '                        stats["safe_division_divergence_rejected"] += 1\n'
    "                        continue\n"
    '                    c1_grandchild = nodes_by_id.get(int(c1_succ[0]["target_id"]))\n'
    '                    q_grandchild = nodes_by_id.get(int(q_succ[0]["target_id"]))\n'
    "                    if (\n"
    "                        c1_grandchild is None or q_grandchild is None\n"
    '                        or int(c1_grandchild["t"]) != t + 2\n'
    '                        or int(q_grandchild["t"]) != t + 2\n'
    "                    ):\n"
    '                        stats["safe_division_divergence_rejected"] += 1\n'
    "                        continue\n"
    "                    grandchild_dist = edge_distance_um(c1_grandchild, q_grandchild)\n"
    "                    if grandchild_dist - sister_dist < SAFE_DIV_DIVERGE_UM:\n"
    '                        stats["safe_division_divergence_rejected"] += 1\n'
    "                        continue"
)
C5_DIV_NEW = (
    '                _e1_diverge_margin = float("nan")\n'
    "                if not _e1_reject and SAFE_DIV_REQUIRE_DIVERGENCE:\n"
    "                    c1_succ = out_by_source.get(existing_child_id, [])\n"
    "                    q_succ = out_by_source.get(candidate_id, [])\n"
    "                    if len(c1_succ) != 1 or len(q_succ) != 1:\n"
    '                        _e1_reject = "divergence_no_unique_successor"\n'
    "                    else:\n"
    '                        c1_grandchild = nodes_by_id.get(int(c1_succ[0]["target_id"]))\n'
    '                        q_grandchild = nodes_by_id.get(int(q_succ[0]["target_id"]))\n'
    "                        if (\n"
    "                            c1_grandchild is None or q_grandchild is None\n"
    '                            or int(c1_grandchild["t"]) != t + 2\n'
    '                            or int(q_grandchild["t"]) != t + 2\n'
    "                        ):\n"
    '                            _e1_reject = "divergence_no_grandchild"\n'
    "                        else:\n"
    "                            grandchild_dist = edge_distance_um(c1_grandchild, q_grandchild)\n"
    "                            _e1_diverge_margin = grandchild_dist - sister_dist\n"
    "                            if grandchild_dist - sister_dist < SAFE_DIV_DIVERGE_UM:\n"
    '                                _e1_reject = "divergence_margin"'
)

# ---- gate 3: DeepCenter veto ---------------------------------------------
C5_DC_OPEN_OLD = (
    '                stats["safe_division_geometric_candidates"] += 1\n'
    "                if DEEPCENTER_SAFE_DIV_VETO and not deepcenter_accept_repair_point("
)
C5_DC_OPEN_NEW = (
    "                if not _e1_reject:\n"
    '                    stats["safe_division_geometric_candidates"] += 1\n'
    "                if not _e1_reject and DEEPCENTER_SAFE_DIV_VETO and not deepcenter_accept_repair_point("
)

C5_DC_CLOSE_OLD = (
    "                    DEEPCENTER_SAFE_DIV_THRESHOLD,\n"
    "                ):\n"
    "                    continue"
)
C5_DC_CLOSE_NEW = (
    "                    DEEPCENTER_SAFE_DIV_THRESHOLD,\n"
    "                ):\n"
    '                    _e1_reject = "deepcenter"'
)

# ---- gate 4: symmetry, then log, then the original control flow ----------
C5_TAIL_OLD = (
    "                if SAFE_DIV_SISTER_SYMMETRY_TAU > 0.0:\n"
    "                    _sym_denom = max((child_dist + parent_dist) / 2.0, 1e-6)\n"
    "                    if abs(child_dist - parent_dist) / _sym_denom > SAFE_DIV_SISTER_SYMMETRY_TAU:\n"
    '                        stats["safe_division_symmetry_rejected"] += 1\n'
    "                        continue\n"
    "                score = parent_dist + 0.15 * sister_dist\n"
    "                proposals.append((score, source_id, candidate_id, parent_dist, sister_dist))"
)
C5_TAIL_NEW = '''                _e1_sym_ratio = abs(child_dist - parent_dist) / max((child_dist + parent_dist) / 2.0, 1e-6)
                if (
                    not _e1_reject
                    and SAFE_DIV_SISTER_SYMMETRY_TAU > 0.0
                    and _e1_sym_ratio > SAFE_DIV_SISTER_SYMMETRY_TAU
                ):
                    _e1_reject = "symmetry"
                if E1_LOG_CANDIDATES:
                    # Only score when the geometry gates passed: the veto has then
                    # already cached this frame's heatmap, so it costs a numpy max.
                    _e1_dc_score = None
                    if _e1_reject in ("", "deepcenter", "symmetry"):
                        _e1_dc_score = deepcenter_score_point(
                            dataset,
                            int(candidate["t"]),
                            node_point(candidate),
                            deepcenter_bundle,
                            frame_cache,
                            deepcenter_cache,
                        )
                    E1_CANDIDATE_ROWS.append({
                        "dataset": dataset,
                        "t": int(t),
                        "source_id": int(source_id),
                        "candidate_id": int(candidate_id),
                        "existing_child_id": int(existing_child_id),
                        "source_z": float(source["z"]),
                        "source_y": float(source["y"]),
                        "source_x": float(source["x"]),
                        "cand_z": float(candidate["z"]),
                        "cand_y": float(candidate["y"]),
                        "cand_x": float(candidate["x"]),
                        "parent_dist_um": float(parent_dist),
                        "sister_dist_um": float(sister_dist),
                        "child_dist_um": float(child_dist),
                        "symmetry_ratio": float(_e1_sym_ratio),
                        "diverge_margin_um": float(_e1_diverge_margin),
                        "greedy_score": float(parent_dist + 0.15 * sister_dist),
                        "deepcenter_score": (
                            float("nan") if _e1_dc_score is None else float(_e1_dc_score)
                        ),
                        "n_source_ids": int(len(source_ids)),
                        "n_candidate_ids": int(len(candidate_ids)),
                        "frame_cap": int(frame_cap),
                        "is_mutual_nn": int(candidate_id == mutual_nn_id),
                        "reject_stage": _e1_reject or "accepted",
                    })
                # Original control flow, deferred but unchanged in order and effect.
                if _e1_reject == "mutual_nn":
                    stats["safe_division_mutual_nn_rejected"] += 1
                    continue
                if _e1_reject.startswith("divergence"):
                    stats["safe_division_divergence_rejected"] += 1
                    continue
                if _e1_reject == "deepcenter":
                    continue
                if _e1_reject == "symmetry":
                    stats["safe_division_symmetry_rejected"] += 1
                    continue
                score = parent_dist + 0.15 * sister_dist
                proposals.append((score, source_id, candidate_id, parent_dist, sister_dist))'''

# ---- cell 8: per-GT-division audit ---------------------------------------
C8_CTX_OLD = (
    "        pred_nodes_plain = nodes_by_id_to_plain(processed_nodes)\n"
    '        pred_edges_plain = [(int(e["source_id"]), int(e["target_id"])) for e in processed_edges]'
)
C8_CTX_NEW = '''        pred_nodes_plain = nodes_by_id_to_plain(processed_nodes)
        pred_edges_plain = [(int(e["source_id"]), int(e["target_id"])) for e in processed_edges]

        if E1_LOG_CANDIDATES:
            # One row per annotated GT division: did we generate a candidate near
            # it, and if so which gate killed it? "NONE" means the candidate was
            # never proposed, which no reranking of survivors could fix.
            _e1_scale = np.array(VOXEL_SCALE_UM, dtype=float)
            _e1_gt_out: dict[int, set] = {}
            for _e1_s, _e1_t in gt_edges_plain:
                _e1_gt_out.setdefault(_e1_s, set()).add(_e1_t)
            _e1_by_t: dict[int, list] = {}
            for _r in E1_CANDIDATE_ROWS:
                if _r["dataset"] == stem:
                    _e1_by_t.setdefault(int(_r["t"]), []).append(_r)
            for _gs, _kids in _e1_gt_out.items():
                if len(_kids) < 2 or _gs not in gt_nodes_plain:
                    continue
                _gp = gt_nodes_plain[_gs]
                _gt_t = int(_gp[0])
                _gp_um = np.array(_gp[1:], dtype=float) * _e1_scale
                _kid_um = [
                    np.array(gt_nodes_plain[_k][1:], dtype=float) * _e1_scale
                    for _k in _kids if _k in gt_nodes_plain
                ]
                _best = None
                for _r in _e1_by_t.get(_gt_t, []):
                    _sp = np.array([_r["source_z"], _r["source_y"], _r["source_x"]], dtype=float) * _e1_scale
                    _cp = np.array([_r["cand_z"], _r["cand_y"], _r["cand_x"]], dtype=float) * _e1_scale
                    _d_par = float(np.linalg.norm(_sp - _gp_um))
                    _d_kid = min(
                        (float(np.linalg.norm(_cp - _k)) for _k in _kid_um),
                        default=float("inf"),
                    )
                    if _best is None or (_d_par + _d_kid) < _best[0]:
                        _best = (_d_par + _d_kid, _d_par, _d_kid, _r["reject_stage"])
                E1_GT_DIVISION_AUDIT.append({
                    "dataset": stem,
                    "gt_source": int(_gs),
                    "t": _gt_t,
                    "n_gt_children": len(_kids),
                    "n_candidates_at_t": len(_e1_by_t.get(_gt_t, [])),
                    "nearest_parent_dist_um": -1.0 if _best is None else round(_best[1], 3),
                    "nearest_child_dist_um": -1.0 if _best is None else round(_best[2], 3),
                    "nearest_stage": "NONE" if _best is None else _best[3],
                })'''

C8_WRITE_OLD = (
    "    if validator_sample_rows:\n"
    '        with VALIDATOR_STATS_PATH.open("w", newline="") as f:'
)
C8_WRITE_NEW = '''    if E1_LOG_CANDIDATES:
        for _path, _rows, _label in (
            (E1_CANDIDATES_PATH, E1_CANDIDATE_ROWS, "candidates"),
            (E1_AUDIT_PATH, E1_GT_DIVISION_AUDIT, "GT divisions"),
        ):
            if not _rows:
                print(f"E1b: no {_label} to write")
                continue
            _fields = sorted({_k for _r in _rows for _k in _r})
            with _path.open("w", newline="") as f:
                _w = csv.DictWriter(f, fieldnames=_fields)
                _w.writeheader()
                for _r in _rows:
                    _w.writerow(_r)
            print(f"E1b: {len(_rows)} {_label} -> {_path}")
        _stages = {}
        for _r in E1_CANDIDATE_ROWS:
            _stages[_r["reject_stage"]] = _stages.get(_r["reject_stage"], 0) + 1
        print("E1b: candidate fate:", dict(sorted(_stages.items(), key=lambda kv: -kv[1])))
        _astages = {}
        for _r in E1_GT_DIVISION_AUDIT:
            _astages[_r["nearest_stage"]] = _astages.get(_r["nearest_stage"], 0) + 1
        print("E1b: nearest-candidate stage per GT division:",
              dict(sorted(_astages.items(), key=lambda kv: -kv[1])))
        _reach = [_r for _r in E1_GT_DIVISION_AUDIT
                  if _r["nearest_parent_dist_um"] >= 0
                  and _r["nearest_parent_dist_um"] <= 7.0
                  and _r["nearest_child_dist_um"] <= 7.0]
        print(f"E1b: GT divisions with a candidate within 7um on BOTH ends: "
              f"{len(_reach)}/{len(E1_GT_DIVISION_AUDIT)}")

    if validator_sample_rows:
        with VALIDATOR_STATS_PATH.open("w", newline="") as f:'''


PATCHES: list[tuple[int, str, str]] = [
    (0, C0_ANCHOR, C0_ADD),
    (5, C5_GLOBALS_ANCHOR, C5_GLOBALS),
    (5, C5_MNN_OLD, C5_MNN_NEW),
    (5, C5_DIV_OLD, C5_DIV_NEW),
    (5, C5_DC_OPEN_OLD, C5_DC_OPEN_NEW),
    (5, C5_DC_CLOSE_OLD, C5_DC_CLOSE_NEW),
    (5, C5_TAIL_OLD, C5_TAIL_NEW),
    (8, C8_CTX_OLD, C8_CTX_NEW),
    (8, C8_WRITE_OLD, C8_WRITE_NEW),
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

    required = {
        "0.941 GAP_CLOSE_UM": 'os.environ["BIOHUB_GAP_CLOSE_UM"] = "5.0"',
        "0.941 DC threshold": C0_ANCHOR,
        "DeepCenter epoch 2": 'os.environ["BIOHUB_DEEPCENTER_EXPECTED_EPOCH"] = "2"',
        "DIVERGE_UM still 2.25": 'os.environ["BIOHUB_SAFE_DIV_DIVERGE_UM"] = "2.25"',
        "FRAME cap still 0.0076": 'os.environ["BIOHUB_SAFE_DIV_FRAME_FRAC_CAP"] = "0.0076"',
        "GLOBAL cap still 0.00375": 'os.environ["BIOHUB_SAFE_DIV_GLOBAL_FRAC_CAP"] = "0.00375"',
        "mutual_nn stat preserved": 'stats["safe_division_mutual_nn_rejected"] += 1',
        "divergence stat preserved": 'stats["safe_division_divergence_rejected"] += 1',
        "symmetry stat preserved": 'stats["safe_division_symmetry_rejected"] += 1',
        "geometric stat preserved": 'stats["safe_division_geometric_candidates"] += 1',
        "audit table written": "E1_AUDIT_PATH",
    }
    for label, needle in required.items():
        if needle not in whole:
            raise SystemExit(f"Guard failed -- {label}: missing {needle!r}")

    # Each rejection counter must now appear exactly once (the deferred block),
    # not once per original gate exit -- a leftover would double-count.
    for counter, want in (
        ('stats["safe_division_divergence_rejected"] += 1', 1),
        ('stats["safe_division_mutual_nn_rejected"] += 1', 1),
        ('stats["safe_division_symmetry_rejected"] += 1', 1),
    ):
        got = whole.count(counter)
        if got != want:
            raise SystemExit(
                f"Guard failed -- {counter!r} appears {got}x, expected {want}x "
                "(a leftover gate exit would double-count)"
            )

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
    print(f"All {len(PATCHES)} patches applied exactly once; {len(required) + 3} guards pass.")


if __name__ == "__main__":
    main()
