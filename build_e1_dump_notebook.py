"""E1 step 1: dump labelled safe-division candidates for offline ranker training.

Source: public/analyticaobscura__biohub-lb-941/biohub-lb-941.ipynb (public LB 0.941).

Why
---

`add_safe_divisions_postlink` produces 100% of the divisions in our submission
(measured: `division_like_sources == safe_divisions_added` on every volume), and
it decides them with a cascade of independently-thresholded geometric gates:
mutual-NN, forward divergence, a DeepCenter veto, and a sister-symmetry ratio.
Because each gate is thresholded on its own, tightening one to buy precision
costs recall somewhere else -- which is exactly what the leaderboard shows.
Loosening them cost us 0.004 (A1-A3); the public field's latest +0.001 came from
tightening the DeepCenter veto. Division Jaccard sits at 0.2857, precision 0.50,
recall 0.40, and no setting of four scalar thresholds moves both.

A single learned scorer over the same evidence can. This build collects the
training data for it.

What it logs
------------

One row per candidate that *clears geometry* -- i.e. at the point where
`safe_division_geometric_candidates` is incremented, after mutual-NN and
divergence, but before the two gates that a ranker would replace. That
population is ~1237 per 4-volume set, of which the DeepCenter veto kills ~438
and the symmetry gate ~484. Those 922 are precisely the rows the gates disagree
about, so they are the ones worth learning from. The ~3520 killed upstream by
divergence are mostly *structurally* invalid (no unique successor at t+2) and
are deliberately not collected.

Behaviour is unchanged when BIOHUB_E1_LOG_CANDIDATES=0, and *identical* even
when it is 1: the same two `continue`s still fire, in the same order, with the
same `stats` side effects -- they are just evaluated into booleans first so the
row can record what each gate decided. `deepcenter_score_point` is called only
to record the raw score; it is pure and hits the heatmap cache the veto just
populated, so it costs a numpy max.

Labels come from the validator's own GT: for each held-out stem we match the
*raw* node set (not the filtered one, so pruned candidates are still labelled)
against the GT graph with the official 7um radius, and mark a row positive when
the GT parent has out-degree >= 2 and the GT id of our candidate is one of its
children.

Output: /kaggle/working/e1_safe_div_candidates.csv

Never hand-edit the generated notebook; re-run this instead.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "public" / "analyticaobscura__biohub-lb-941" / "biohub-lb-941.ipynb"
TARGET = ROOT / "biohub-e1-dump.ipynb"
# Kaggle derives the slug from the TITLE and ignores a non-matching `id`, so
# these two must agree or a push silently creates a second kernel under the
# title-derived slug. This pair is the one that already exists.
SLUG = "biohub-e1-candidate-dump"
TITLE = "Biohub E1 candidate dump"

DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
)

DATASET_SOURCES = [
    "pilkwang/biohub-deepcenter-unet3d-center-prior-v1",
    "pilkwang/biohub-temporal-unet3d-seed314159-v1",
    "pilkwang/biohub-tracking-support-pack-50ep-v1",
]

# --------------------------------------------------------------------------
# cell 0 -- turn the dump on, and widen the validator so there are enough
# labelled divisions to learn from.
# --------------------------------------------------------------------------
C0_ANCHOR = 'os.environ["BIOHUB_DEEPCENTER_SAFE_DIV_THRESHOLD"] = "0.25"'
C0_ADD = (
    C0_ANCHOR + "\n"
    "\n"
    "# E1 candidate dump. Measurement only -- the scoring path is untouched.\n"
    'os.environ["BIOHUB_E1_LOG_CANDIDATES"] = "1"\n'
    'os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "10"'
)

# --------------------------------------------------------------------------
# cell 5 -- module-level collectors, then the instrumentation itself.
# --------------------------------------------------------------------------
C5_GLOBALS_ANCHOR = "def add_safe_divisions_postlink("
C5_GLOBALS = '''# ---- E1 candidate dump (measurement only) --------------------------------
# Collects one row per safe-division candidate that clears geometry, together
# with what each of the two tunable gates decided about it. Off by default; the
# scoring path is byte-identical either way.
E1_LOG_CANDIDATES = os.environ.get("BIOHUB_E1_LOG_CANDIDATES", "0") != "0"
E1_CANDIDATE_ROWS: list[dict[str, object]] = []
# stem -> (raw pred_id -> gt_id, gt_id -> set(gt child ids)), filled by the validator.
E1_LABEL_CTX: dict[str, tuple[dict, dict]] = {}
E1_CANDIDATES_PATH = WORKING_DIR / "e1_safe_div_candidates.csv"


def add_safe_divisions_postlink('''

# Hoist the divergence margin so it can be logged even when the gate is off.
C5_DIVERGE_INIT_OLD = (
    "                if SAFE_DIV_REQUIRE_DIVERGENCE:\n"
    "                    c1_succ = out_by_source.get(existing_child_id, [])"
)
C5_DIVERGE_INIT_NEW = (
    "                _e1_diverge_margin = float(\"nan\")  # E1: NaN when the gate is off\n"
    "                if SAFE_DIV_REQUIRE_DIVERGENCE:\n"
    "                    c1_succ = out_by_source.get(existing_child_id, [])"
)

C5_DIVERGE_SET_OLD = (
    "                    grandchild_dist = edge_distance_um(c1_grandchild, q_grandchild)\n"
    "                    if grandchild_dist - sister_dist < SAFE_DIV_DIVERGE_UM:"
)
C5_DIVERGE_SET_NEW = (
    "                    grandchild_dist = edge_distance_um(c1_grandchild, q_grandchild)\n"
    "                    _e1_diverge_margin = grandchild_dist - sister_dist  # E1\n"
    "                    if grandchild_dist - sister_dist < SAFE_DIV_DIVERGE_UM:"
)

# Evaluate the DeepCenter veto into a boolean instead of continuing on it.
C5_DC_OPEN_OLD = (
    '                stats["safe_division_geometric_candidates"] += 1\n'
    "                if DEEPCENTER_SAFE_DIV_VETO and not deepcenter_accept_repair_point("
)
C5_DC_OPEN_NEW = (
    '                stats["safe_division_geometric_candidates"] += 1\n'
    "                _e1_dc_ok = True\n"
    "                if DEEPCENTER_SAFE_DIV_VETO and not deepcenter_accept_repair_point("
)

C5_DC_CLOSE_OLD = (
    "                    DEEPCENTER_SAFE_DIV_THRESHOLD,\n"
    "                ):\n"
    "                    continue"
)
C5_DC_CLOSE_NEW = (
    "                    DEEPCENTER_SAFE_DIV_THRESHOLD,\n"
    "                ):\n"
    "                    _e1_dc_ok = False"
)

# The symmetry gate, the log point, and the two original continues in order.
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
                _e1_sym_ok = not (
                    SAFE_DIV_SISTER_SYMMETRY_TAU > 0.0
                    and _e1_sym_ratio > SAFE_DIV_SISTER_SYMMETRY_TAU
                )
                if E1_LOG_CANDIDATES:
                    # Pure read of the heatmap cache the veto above just filled.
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
                        "deepcenter_ok": int(_e1_dc_ok),
                        "symmetry_ok": int(_e1_sym_ok),
                    })
                # Original control flow, unchanged: DeepCenter first, then symmetry.
                if not _e1_dc_ok:
                    continue
                if not _e1_sym_ok:
                    stats["safe_division_symmetry_rejected"] += 1
                    continue
                score = parent_dist + 0.15 * sister_dist
                proposals.append((score, source_id, candidate_id, parent_dist, sister_dist))'''

# --------------------------------------------------------------------------
# cell 8 -- capture the GT matching per stem, then join and write the CSV.
# --------------------------------------------------------------------------
C8_CTX_OLD = (
    "        pred_nodes_plain = nodes_by_id_to_plain(processed_nodes)\n"
    '        pred_edges_plain = [(int(e["source_id"]), int(e["target_id"])) for e in processed_edges]'
)
C8_CTX_NEW = '''        pred_nodes_plain = nodes_by_id_to_plain(processed_nodes)
        pred_edges_plain = [(int(e["source_id"]), int(e["target_id"])) for e in processed_edges]

        if E1_LOG_CANDIDATES:
            # Match the RAW node set, not the filtered one: candidates that a
            # later stage pruned still need a label, and their ids only exist here.
            _e1_raw_plain = nodes_by_id_to_plain(raw_nodes_by_id)
            _e1_p2g, _ = match_nodes_bipartite(
                _e1_raw_plain, gt_nodes_plain, max_dist=VALIDATOR_MATCH_RADIUS_UM
            )
            _e1_gt_out: dict[int, set] = {}
            for _e1_s, _e1_t in gt_edges_plain:
                _e1_gt_out.setdefault(_e1_s, set()).add(_e1_t)
            E1_LABEL_CTX[stem] = (_e1_p2g, _e1_gt_out)'''

C8_WRITE_OLD = (
    "    if validator_sample_rows:\n"
    '        with VALIDATOR_STATS_PATH.open("w", newline="") as f:'
)
C8_WRITE_NEW = '''    if E1_LOG_CANDIDATES and E1_CANDIDATE_ROWS:
        _e1_labelled = 0
        for _row in E1_CANDIDATE_ROWS:
            _ctx = E1_LABEL_CTX.get(_row["dataset"])
            if _ctx is None:
                # A test-set volume: no GT, so it carries features but no label.
                _row["label"] = -1
                _row["gt_parent_divides"] = -1
                continue
            _p2g, _gt_out = _ctx
            _gs = _p2g.get(_row["source_id"])
            _gc = _p2g.get(_row["candidate_id"])
            if _gs is None or _gc is None:
                _row["label"] = -1
                _row["gt_parent_divides"] = -1
                continue
            _children = _gt_out.get(_gs, ())
            _row["gt_parent_divides"] = int(len(_children) >= 2)
            _row["label"] = int(len(_children) >= 2 and _gc in _children)
            _e1_labelled += 1

        _e1_fields = sorted({k for _row in E1_CANDIDATE_ROWS for k in _row})
        with E1_CANDIDATES_PATH.open("w", newline="") as f:
            _e1_writer = csv.DictWriter(f, fieldnames=_e1_fields)
            _e1_writer.writeheader()
            for _row in E1_CANDIDATE_ROWS:
                _e1_writer.writerow(_row)
        _e1_pos = sum(1 for _row in E1_CANDIDATE_ROWS if _row.get("label") == 1)
        print(f"\\nE1: {len(E1_CANDIDATE_ROWS)} candidates logged, "
              f"{_e1_labelled} labelled, {_e1_pos} positive -> {E1_CANDIDATES_PATH}")

    if validator_sample_rows:
        with VALIDATOR_STATS_PATH.open("w", newline="") as f:'''


PATCHES: list[tuple[int, str, str]] = [
    (0, C0_ANCHOR, C0_ADD),
    (5, C5_GLOBALS_ANCHOR, C5_GLOBALS),
    (5, C5_DIVERGE_INIT_OLD, C5_DIVERGE_INIT_NEW),
    (5, C5_DIVERGE_SET_OLD, C5_DIVERGE_SET_NEW),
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

    # The scoring path must be untouched: assert the 0.941 knobs survive and no
    # `continue` was lost from the two gates we restructured.
    required = {
        "0.941 GAP_CLOSE_UM": 'os.environ["BIOHUB_GAP_CLOSE_UM"] = "5.0"',
        "0.941 DC threshold": C0_ANCHOR,
        "DeepCenter epoch 2": 'os.environ["BIOHUB_DEEPCENTER_EXPECTED_EPOCH"] = "2"',
        "DIVERGE_UM still 2.25": 'os.environ["BIOHUB_SAFE_DIV_DIVERGE_UM"] = "2.25"',
        "FRAME cap still 0.0076": 'os.environ["BIOHUB_SAFE_DIV_FRAME_FRAC_CAP"] = "0.0076"',
        "GLOBAL cap still 0.00375": 'os.environ["BIOHUB_SAFE_DIV_GLOBAL_FRAC_CAP"] = "0.00375"',
        "dc continue preserved": "if not _e1_dc_ok:\n                    continue",
        "sym continue preserved": 'if not _e1_sym_ok:\n                    stats["safe_division_symmetry_rejected"] += 1\n                    continue',
        "dump enabled": 'os.environ["BIOHUB_E1_LOG_CANDIDATES"] = "1"',
        "validator widened": 'os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "10"',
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
    print(f"All {len(PATCHES)} patches applied exactly once; {len(required)} guards pass.")


if __name__ == "__main__":
    main()
