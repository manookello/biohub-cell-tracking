"""Per-GT-division failure trace: exactly why each missed division is missed.

Source: public/analyticaobscura__biohub-lb-941/biohub-lb-941.ipynb (public LB 0.941).

Why
---

div_fn has held at 22 across 31 post-processing configurations, and two targeted
fixes both failed:

  * backdiv (MPM-style re-parenting) made zero steals with its donor guard on,
    and forcing steals gave div_fp 11 -> 29 with div_tp still 7.
  * detprobe (DET_THRESHOLD 0.965 -> 0.95) left "candidate ON TARGET" at 9/29
    while adding only 1,020 nodes.

Both of those measured CANDIDATE reachability. Neither measured whether the
daughters were DETECTED. Those are different claims and the distinction decides
the remaining schedule, because `add_safe_divisions_postlink` needs two separate
things to be true:

    source_ids    = [n for n in ids_by_t[t] if len(out_by_source.get(n, [])) == 1]
    candidate_ids = [n for n in child_frame_ids if n not in incoming and n not in used_targets]

A GT parent whose track is broken at the division frame has ZERO outgoing edges,
so it is not eligible as a source at all -- and no candidate-side work can ever
reach it. Every fix tried so far has been candidate-side.

What this emits
---------------

`div_failure_trace.csv`, one row per annotated GT division, answering:

  parent_detected      is the GT parent matched to a predicted node at all?
  d1/d2_detected       are the two GT daughters?
  pred_parent_outdeg   how many children does the predicted parent have?
                       0 = ineligible as a source (broken track)
                       1 = eligible, this is the case safe-div targets
                       2 = already forking
  d1/d2_has_parent     do the predicted daughters already have a parent?
  d1/d2_parent_is_p    ...and is it the predicted parent (i.e. already correct)?
  sister_pred_um       distance between the two predicted daughters

That is a complete cause breakdown. It distinguishes, with no further guessing:
detection failure (daughters absent) from eligibility failure (parent has no
outgoing edge) from association failure (daughters claimed elsewhere). Only the
first justifies a detector retrain.

Matching uses the same bipartite matcher and 7um radius as the official metric,
run on the RAW node set so that nodes a later stage pruned are still counted as
detected.

Measurement only: no scoring-path constant is touched, so submission.csv is
whatever the public 0.941 produces.

Never hand-edit the generated notebook; re-run this instead.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "public" / "analyticaobscura__biohub-lb-941" / "biohub-lb-941.ipynb"
TARGET = ROOT / "biohub-divtrace.ipynb"
SLUG = "biohub-divtrace"
TITLE = "Biohub divtrace"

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
C0_NEW = (
    C0_ANCHOR + "\n"
    "\n"
    "# Division failure trace. Measurement only -- the scoring path is untouched.\n"
    'os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "10"'
)

C8_TRACE_OLD = (
    "        pred_nodes_plain = nodes_by_id_to_plain(processed_nodes)\n"
    '        pred_edges_plain = [(int(e["source_id"]), int(e["target_id"])) for e in processed_edges]'
)
C8_TRACE_NEW = '''        pred_nodes_plain = nodes_by_id_to_plain(processed_nodes)
        pred_edges_plain = [(int(e["source_id"]), int(e["target_id"])) for e in processed_edges]

        # ---- per-GT-division failure trace --------------------------------
        # Match on the RAW node set: a daughter that a later stage pruned was
        # still DETECTED, and conflating the two is what this run exists to stop.
        _dt_raw_plain = nodes_by_id_to_plain(raw_nodes_by_id)
        _dt_p2g_raw, _dt_g2p_raw = match_nodes_bipartite(
            _dt_raw_plain, gt_nodes_plain, max_dist=VALIDATOR_MATCH_RADIUS_UM)
        _dt_scale = np.array(VOXEL_SCALE_UM, dtype=float)
        _dt_gt_out: dict[int, list] = {}
        for _dt_s, _dt_t in gt_edges_plain:
            _dt_gt_out.setdefault(_dt_s, []).append(_dt_t)
        _dt_pred_out: dict[int, list] = {}
        _dt_parent_of: dict[int, int] = {}
        for _dt_s, _dt_t in pred_edges_plain:
            _dt_pred_out.setdefault(_dt_s, []).append(_dt_t)
            _dt_parent_of[_dt_t] = _dt_s

        def _dt_pos(nid):
            return np.array(_dt_raw_plain[nid][1:], dtype=float) * _dt_scale

        for _dt_gs, _dt_kids in _dt_gt_out.items():
            if len(_dt_kids) < 2 or _dt_gs not in gt_nodes_plain:
                continue
            _dt_p = _dt_g2p_raw.get(_dt_gs)
            _dt_k = sorted(_dt_kids)[:2]
            _dt_c = [_dt_g2p_raw.get(_dt_kid) for _dt_kid in _dt_k]
            _dt_sister = -1.0
            if _dt_c[0] is not None and _dt_c[1] is not None:
                _dt_sister = round(float(np.linalg.norm(
                    _dt_pos(_dt_c[0]) - _dt_pos(_dt_c[1]))), 3)
            DIV_TRACE_ROWS.append({
                "dataset": stem,
                "gt_source": int(_dt_gs),
                "t": int(gt_nodes_plain[_dt_gs][0]),
                "parent_detected": int(_dt_p is not None),
                "d1_detected": int(_dt_c[0] is not None),
                "d2_detected": int(_dt_c[1] is not None),
                "both_daughters_detected": int(_dt_c[0] is not None and _dt_c[1] is not None),
                "pred_parent_outdeg": (-1 if _dt_p is None
                                       else len(_dt_pred_out.get(_dt_p, []))),
                "d1_has_parent": (-1 if _dt_c[0] is None
                                  else int(_dt_c[0] in _dt_parent_of)),
                "d2_has_parent": (-1 if _dt_c[1] is None
                                  else int(_dt_c[1] in _dt_parent_of)),
                "d1_parent_is_p": (-1 if (_dt_c[0] is None or _dt_p is None)
                                   else int(_dt_parent_of.get(_dt_c[0]) == _dt_p)),
                "d2_parent_is_p": (-1 if (_dt_c[1] is None or _dt_p is None)
                                   else int(_dt_parent_of.get(_dt_c[1]) == _dt_p)),
                "sister_pred_um": _dt_sister,
            })'''

C8_GLOBALS_OLD = "validator_sample_rows: list[dict[str, object]] = []"
C8_GLOBALS_NEW = (
    "DIV_TRACE_ROWS: list[dict[str, object]] = []\n"
    "DIV_TRACE_PATH = WORKING_DIR / \"div_failure_trace.csv\"\n"
    "validator_sample_rows: list[dict[str, object]] = []"
)

C8_WRITE_OLD = (
    "    if validator_sample_rows:\n"
    '        with VALIDATOR_STATS_PATH.open("w", newline="") as f:'
)
C8_WRITE_NEW = '''    if DIV_TRACE_ROWS:
        _dt_fields = sorted({_k for _r in DIV_TRACE_ROWS for _k in _r})
        with DIV_TRACE_PATH.open("w", newline="") as f:
            _dt_w = csv.DictWriter(f, fieldnames=_dt_fields)
            _dt_w.writeheader()
            for _r in DIV_TRACE_ROWS:
                _dt_w.writerow(_r)
        _n = len(DIV_TRACE_ROWS)
        _both = sum(1 for _r in DIV_TRACE_ROWS if _r["both_daughters_detected"])
        _pdet = sum(1 for _r in DIV_TRACE_ROWS if _r["parent_detected"])
        _elig = sum(1 for _r in DIV_TRACE_ROWS if _r["pred_parent_outdeg"] == 1)
        _dead = sum(1 for _r in DIV_TRACE_ROWS if _r["pred_parent_outdeg"] == 0)
        _forked = sum(1 for _r in DIV_TRACE_ROWS if _r["pred_parent_outdeg"] == 2)
        _claimed = sum(1 for _r in DIV_TRACE_ROWS
                       if _r["both_daughters_detected"]
                       and (_r["d1_has_parent"] == 1 or _r["d2_has_parent"] == 1)
                       and not (_r["d1_parent_is_p"] == 1 and _r["d2_parent_is_p"] == 1))
        print(f"\\nDIVISION FAILURE TRACE over {_n} annotated GT divisions -> {DIV_TRACE_PATH}")
        print(f"  parent detected            {_pdet}/{_n}")
        print(f"  BOTH daughters detected    {_both}/{_n}   <- if low, it is a DETECTOR problem")
        print(f"  pred parent out-degree 0   {_dead}/{_n}   <- ineligible as a safe-div source")
        print(f"  pred parent out-degree 1   {_elig}/{_n}   <- eligible, safe-div's target case")
        print(f"  pred parent out-degree 2   {_forked}/{_n}  <- already forking")
        print(f"  daughters detected but wrongly parented  {_claimed}/{_n}")

    if validator_sample_rows:
        with VALIDATOR_STATS_PATH.open("w", newline="") as f:'''


PATCHES: list[tuple[int, str, str]] = [
    (0, C0_ANCHOR, C0_NEW),
    (8, C8_GLOBALS_OLD, C8_GLOBALS_NEW),
    (8, C8_TRACE_OLD, C8_TRACE_NEW),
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
        "trace written": "DIV_TRACE_PATH",
        "matches raw nodes": "_dt_p2g_raw, _dt_g2p_raw = match_nodes_bipartite(",
        "official radius": "max_dist=VALIDATOR_MATCH_RADIUS_UM)",
        "out-degree recorded": '"pred_parent_outdeg"',
        "20-volume holdout": 'os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "10"',
        "threshold untouched": 'os.environ["BIOHUB_DET_THRESHOLD"] = "0.965"',
        "diverge untouched": 'os.environ["BIOHUB_SAFE_DIV_DIVERGE_UM"] = "2.25"',
        "caps untouched": 'os.environ["BIOHUB_SAFE_DIV_FRAME_FRAC_CAP"] = "0.0076"',
        "DeepCenter epoch 2": 'os.environ["BIOHUB_DEEPCENTER_EXPECTED_EPOCH"] = "2"',
    }
    for label, needle in required.items():
        if needle not in whole:
            raise SystemExit(f"Guard failed -- {label}: missing {needle!r}")

    # Cells 0-5 carry the scoring path; only cell 0's validator width may differ.
    base = json.loads(SOURCE.read_text(encoding="utf-8"))
    base_cells = [
        "".join(c["source"]) for c in base["cells"] if c["cell_type"] == "code"
    ]
    new_cells = [
        "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"
    ]
    for i in (1, 2, 3, 4, 5, 6, 7):
        if base_cells[i] != new_cells[i]:
            raise SystemExit(
                f"Guard failed -- cell {i} changed; this run must not touch the "
                "scoring path or the trace cannot be attributed to the base config"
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
    print(f"All {len(PATCHES)} patches applied exactly once; "
          f"{len(required) + 7} guards pass.")


if __name__ == "__main__":
    main()
