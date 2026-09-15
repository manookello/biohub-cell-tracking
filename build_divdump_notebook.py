"""Track A, step A1: dump the graph at the division stage for an offline ranker.

Source: baselines/baseline-0947-harmonic-fusion.ipynb (public LB 0.947).

Why
---

Post-processing sweeps cannot move divisions (31 configurations, div_fn fixed),
and the trace says why: the geometric ranker in `add_safe_divisions_postlink`
spends its per-frame budget on the tightest pairs, which are duplicate
detections, while 16 of 29 missed divisions are fully detected with the second
daughter linked elsewhere. The plan is a learned, parent-driven ranker trained on
one embryo and scored on the other. That needs data this pipeline never keeps.

What this dumps
---------------

The pinned 0.947 pipeline runs unchanged. Its validator is widened to every
non-twin train film with a GT division plus a small zero-division sample per
embryo (division FPs on films with nothing to find are part of the cost), and
the post-process sweep is switched off. For each of those films, at the exact
moment `filter_output_graph` calls the division stage:

    divdump/pre/<stem>.pkl.gz          nodes_by_id + edges handed to the stage
    divdump/pre/<stem>.added.pkl.gz    the edges the stock stage added
    divdump/node_features/<stem>.npz   per-node image features (division_node_features.py)
    divdump/final/<stem>.pkl.gz        the scored final graph, stage stats, validator row
    divdump/gt.pkl.gz                  GT nodes/edges/t_true per film
    divdump/DIVDUMP_INDEX.json         what ran, what was skipped, provenance

The snapshots are pickled, not re-encoded, so a local replay of the downstream
stages from `pre` + `added` can be checked for exact agreement with `final` --
that equality is the gate every later offline number depends on.

The wrapper rebinds the global `add_safe_divisions_postlink` in a cell inserted
after the scoring helpers; `filter_output_graph` looks the name up at call time.
The stock stage still runs and still decides the scored graph, so the validator
row is the untouched pipeline's.

Measurement only: the submission path is the baseline's.

Never hand-edit the generated notebook; re-run this instead.
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "baselines" / "baseline-0947-harmonic-fusion.ipynb"
SOURCE_SHA256 = "c08dda4a20b2164a5ce64c36c71f3ad740e572edc4bbaf083ce9b9ef0b4e18be"
FEATURES = ROOT / "division_node_features.py"
TARGET = ROOT / "biohub-divdump.ipynb"
STAGE_DIR = ROOT / "kaggle_push" / "divdump"
SLUG = "biohub-divdump"
TITLE = "Biohub divdump"

DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
)

DATASET_SOURCES = [
    "pilkwang/biohub-deepcenter-unet3d-center-prior-v1",
    "pilkwang/biohub-temporal-unet3d-seed314159-v1",
    "pilkwang/biohub-tracking-support-pack-50ep-v1",
]

ZERO_DIVISION_FILMS_PER_EMBRYO = 8
BUDGET_HOURS = 10.0  # stop dumping further films past this; Kaggle kills at 12h and keeps nothing

# Code cell indices in the SOURCE notebook (all 12 cells are code).
C0, C7, C8, C9, C10, C11 = 0, 7, 8, 9, 10, 11

C0_OLD = 'os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "4"'
C0_NEW = (
    '# divdump: every non-twin division film per embryo, plus a zero-division sample.\n'
    'os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "1000"\n'
    f'os.environ["BIOHUB_DIVDUMP_ZERO_DIV_PER_EMBRYO"] = "{ZERO_DIVISION_FILMS_PER_EMBRYO}"\n'
    f'os.environ["BIOHUB_DIVDUMP_BUDGET_H"] = "{BUDGET_HOURS}"\n'
    'import time as _divdump_clock\n'
    'DIVDUMP_T0 = _divdump_clock.time()'
)

C7_OLD = "        val_stems.extend(ranked[:VALIDATOR_N_PER_TYPE])"
C7_NEW = (
    "        # divdump: all division films, then a fixed zero-division sample.\n"
    "        _dd_div = [s for s in ranked if division_flags[s]][:VALIDATOR_N_PER_TYPE]\n"
    "        _dd_zero = [s for s in ranked if not division_flags[s]][\n"
    "            :int(os.environ.get(\"BIOHUB_DIVDUMP_ZERO_DIV_PER_EMBRYO\", \"0\"))]\n"
    "        val_stems.extend(_dd_div + _dd_zero)"
)

C9_LOOP_OLD = (
    "        for stem in val_stems:\n"
    "            raw_nodes_by_id, raw_edges = VAL_RAW_GRAPHS[stem]"
)
C9_LOOP_NEW = (
    "        for stem in val_stems:\n"
    "            if label == \"base\" and _dd_elapsed_h() > DIVDUMP_BUDGET_H:\n"
    "                DIVDUMP_INDEX[\"stopped_early_at\"] = stem\n"
    "                print(f\"DIVDUMP: budget {DIVDUMP_BUDGET_H}h reached at {stem}; \"\n"
    "                      \"remaining films are not scored or dumped\", flush=True)\n"
    "                break\n"
    "            raw_nodes_by_id, raw_edges = VAL_RAW_GRAPHS[stem]"
)

C9_ROW_OLD = (
    '            row["safe_divisions_added"] = _stage_stats.get("safe_divisions_added", 0)\n'
    "            rows.append(row)"
)
C9_ROW_NEW = (
    '            row["safe_divisions_added"] = _stage_stats.get("safe_divisions_added", 0)\n'
    "            rows.append(row)\n"
    "            _dd_save_final(stem, label, processed_nodes, processed_edges, _stage_stats, row)"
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
C10_NEW = (
    "# divdump: the sweep would re-run the whole post-process per candidate over\n"
    "# ~100 films; this run only needs the base configuration's graphs.\n"
    "PP_CANDIDATES: dict[str, dict] = {}"
)

PATCHES: list[tuple[int, str, str]] = [
    (C0, C0_OLD, C0_NEW),
    (C7, C7_OLD, C7_NEW),
    (C9, C9_LOOP_OLD, C9_LOOP_NEW),
    (C9, C9_ROW_OLD, C9_ROW_NEW),
    (C10, C10_OLD, C10_NEW),
]

# Inserted after the scoring helpers (code cell 8), before the validator runs.
DUMP_CELL = r'''# ---- A1 divdump: snapshot the graph at the division stage (measurement only) ----
# Generated by build_divdump_notebook.py. Rebinds the global the filter stage
# calls; the stock division stage still runs and still decides the scored graph.
import base64 as _dd_base64
import gzip as _dd_gzip
import hashlib as _dd_hashlib
import pickle as _dd_pickle
import types as _dd_types

import numpy as np

DIVDUMP_ROOT = WORKING_DIR / "divdump"
for _dd_sub in ("pre", "final", "node_features"):
    (DIVDUMP_ROOT / _dd_sub).mkdir(parents=True, exist_ok=True)
DIVDUMP_BUDGET_H = float(os.environ.get("BIOHUB_DIVDUMP_BUDGET_H", "10.0"))
DIVDUMP_FEATURES_SHA256 = "__FEATURES_SHA256__"

_dd_features_src = _dd_base64.b64decode("__FEATURES_B64__")
if _dd_hashlib.sha256(_dd_features_src).hexdigest() != DIVDUMP_FEATURES_SHA256:
    raise RuntimeError("embedded division_node_features.py does not match its pinned sha256")
division_node_features = _dd_types.ModuleType("division_node_features")
exec(compile(_dd_features_src.decode("utf-8"), "division_node_features.py", "exec"),
     division_node_features.__dict__)

DIVDUMP_ORIGINAL_SAFE_DIV = add_safe_divisions_postlink
# The validator's selection (cell 7) is final by now; VAL_GT is only built by the
# validator cell that follows, so the wrapper keys on the stem list instead.
DIVDUMP_VAL_SET = set(val_stems)
DIVDUMP_INDEX: dict[str, object] = {
    "generator": "build_divdump_notebook.py",
    "features_sha256": DIVDUMP_FEATURES_SHA256,
    "node_image_features": list(division_node_features.NODE_IMAGE_FEATURES),
    "films": {},
    "stopped_early_at": None,
}


def _dd_elapsed_h() -> float:
    return (time.time() - DIVDUMP_T0) / 3600.0


def _dd_dump(path: Path, payload) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with _dd_gzip.open(tmp, "wb") as handle:
        _dd_pickle.dump(payload, handle, protocol=4)
    tmp.replace(path)


def _dd_node_features(dataset: str, nodes_by_id: dict) -> tuple[np.ndarray, np.ndarray]:
    ids_by_t: dict[int, list[int]] = {}
    for node_id, node in nodes_by_id.items():
        ids_by_t.setdefault(int(node["t"]), []).append(int(node_id))
    all_ids: list[int] = []
    blocks: list[np.ndarray] = []
    for t in sorted(ids_by_t):
        ids = ids_by_t[t]
        # One frame at a time and never cached: a whole film is ~800 MB raw.
        frame = read_test_frame(dataset, t, {})
        coords = np.array([[nodes_by_id[i]["z"], nodes_by_id[i]["y"], nodes_by_id[i]["x"]] for i in ids],
                          dtype=np.float64)
        blocks.append(division_node_features.node_image_features(frame, coords))
        all_ids.extend(ids)
    width = len(division_node_features.NODE_IMAGE_FEATURES)
    features = np.concatenate(blocks) if blocks else np.zeros((0, width), dtype=np.float32)
    return np.asarray(all_ids, dtype=np.int64), features


def _dd_safe_div_wrapper(nodes_by_id, edges, stats, dataset=None, deepcenter_bundle=None,
                         frame_cache=None, deepcenter_cache=None):
    call = dict(dataset=dataset, deepcenter_bundle=deepcenter_bundle,
                frame_cache=frame_cache, deepcenter_cache=deepcenter_cache)
    if dataset not in DIVDUMP_VAL_SET or dataset in DIVDUMP_INDEX["films"]:
        return DIVDUMP_ORIGINAL_SAFE_DIV(nodes_by_id, edges, stats, **call)
    started = time.time()
    # The stage neither mutates its inputs nor keeps references, so pickling
    # before the call captures exactly what it was handed.
    _dd_dump(DIVDUMP_ROOT / "pre" / f"{dataset}.pkl.gz", {"nodes_by_id": nodes_by_id, "edges": edges})
    node_ids, node_features = _dd_node_features(dataset, nodes_by_id)
    np.savez_compressed(DIVDUMP_ROOT / "node_features" / f"{dataset}.npz",
                        node_ids=node_ids, features=node_features,
                        names=np.array(division_node_features.NODE_IMAGE_FEATURES))
    before = {(int(e["source_id"]), int(e["target_id"])) for e in edges}
    result = DIVDUMP_ORIGINAL_SAFE_DIV(nodes_by_id, edges, stats, **call)
    added = [dict(e) for e in result if (int(e["source_id"]), int(e["target_id"])) not in before]
    _dd_dump(DIVDUMP_ROOT / "pre" / f"{dataset}.added.pkl.gz", added)
    DIVDUMP_INDEX["films"][dataset] = {
        "nodes": len(nodes_by_id),
        "edges_in": len(edges),
        "edges_added": len(added),
        "node_features": int(len(node_ids)),
        "dump_seconds": round(time.time() - started, 1),
        "elapsed_h": round(_dd_elapsed_h(), 3),
    }
    print(f"DIVDUMP {dataset}: nodes={len(nodes_by_id)} edges={len(edges)} added={len(added)} "
          f"[{time.time() - started:.0f}s, {_dd_elapsed_h():.2f}h]", flush=True)
    return result


def _dd_save_final(stem, label, processed_nodes, processed_edges, stage_stats, row) -> None:
    if label != "base" or stem not in DIVDUMP_INDEX["films"]:
        return
    _dd_dump(DIVDUMP_ROOT / "final" / f"{stem}.pkl.gz", {
        "nodes_by_id": processed_nodes,
        "edges": processed_edges,
        "stats": dict(stage_stats),
        "row": dict(row),
    })


add_safe_divisions_postlink = _dd_safe_div_wrapper
print("DIVDUMP: division-stage snapshot wrapper installed; budget", DIVDUMP_BUDGET_H, "h")
'''

# Appended after the last cell: GT, provenance, and trimming the output.
FINAL_CELL = r'''# ---- A1 divdump: GT, provenance, output trim -----------------------------------
import shutil as _dd_shutil

_dd_dump(DIVDUMP_ROOT / "gt.pkl.gz", {stem: VAL_GT[stem] for stem in DIVDUMP_INDEX["films"]})
_dd_constants = [
    "SAFE_DIV_MAX_UM", "SAFE_DIV_SISTER_MAX_UM", "SAFE_DIV_SISTER_SYMMETRY_TAU",
    "SAFE_DIV_EXISTING_CHILD_MAX_UM", "SAFE_DIV_FRAME_FRAC_CAP", "SAFE_DIV_GLOBAL_FRAC_CAP",
    "SAFE_DIV_DIVERGE_UM", "SAFE_DIV_REQUIRE_DIVERGENCE", "SAFE_DIV_REQUIRE_MUTUAL_NN",
    "OUTPUT_DIVISION_GEOMETRY_FILTER", "OUTPUT_PRUNE_ISOLATED", "OUTPUT_FILTER_SHORT_TRACKS",
    "OUTPUT_MIN_TRACK_LEN", "OUTPUT_KEEP_DIVISION_COMPONENTS", "ADAPTIVE_SHORT_TRACK_RESCUE",
    "SHORT_TRACK_RESCUE_TRIGGER_REMOVED_FRAC", "SHORT_TRACK_RESCUE_MIN_LEN",
    "SHORT_TRACK_RESCUE_MIN_MEAN_EDGE_PROB", "SHORT_TRACK_RESCUE_MAX_MEAN_EDGE_DIST_UM",
    "SHORT_TRACK_RESCUE_MAX_NODES_FRAC", "SHORT_TRACK_RESCUE_MAX_NODES_ABS",
    "OUTPUT_LINEFIT_SMOOTH", "OUTPUT_LINEFIT_WEIGHT", "OUTPUT_LINEFIT_WINDOW",
    "VALIDATOR_MATCH_RADIUS_UM", "VALIDATOR_NODE_COUNT_PENALTY_A", "VALIDATOR_DIVISION_WEIGHT",
]
DIVDUMP_INDEX["constants"] = {name: globals()[name] for name in _dd_constants}
DIVDUMP_INDEX["val_stems"] = list(val_stems)
DIVDUMP_INDEX["base_summary"] = PP_RESULTS.get("base")
DIVDUMP_INDEX["elapsed_h"] = round(_dd_elapsed_h(), 3)
(DIVDUMP_ROOT / "DIVDUMP_INDEX.json").write_text(json.dumps(DIVDUMP_INDEX, indent=2, default=str) + "\n")
if VALIDATOR_STATS_PATH.exists():
    _dd_shutil.copy2(VALIDATOR_STATS_PATH, DIVDUMP_ROOT / "validator_results.csv")

_dd_missing = [s for s in DIVDUMP_INDEX["films"] if not (DIVDUMP_ROOT / "final" / f"{s}.pkl.gz").exists()]
if _dd_missing:
    raise RuntimeError(f"DIVDUMP: films dumped at the division stage but never scored: {_dd_missing}")
print(f"DIVDUMP: {len(DIVDUMP_INDEX['films'])}/{len(val_stems)} films dumped "
      f"(stopped early at {DIVDUMP_INDEX['stopped_early_at']}), {DIVDUMP_INDEX['elapsed_h']}h")

# Inference scaffolding and prediction graphs are reproducible and large.
for _dd_scratch in (REPO_DIR, WORKING_DIR / "secondary_seed_weights"):
    if _dd_scratch.is_symlink() or _dd_scratch.is_file():
        _dd_scratch.unlink()
    elif _dd_scratch.exists():
        _dd_shutil.rmtree(_dd_scratch)
'''


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def features_payload() -> tuple[str, str]:
    data = FEATURES.read_bytes()
    return hashlib.sha256(data).hexdigest(), base64.b64encode(data).decode("ascii")


def dump_cell_source() -> str:
    sha, b64 = features_payload()
    source = DUMP_CELL
    for token, value in (("__FEATURES_SHA256__", sha), ("__FEATURES_B64__", b64)):
        if source.count(token) != 1:
            raise SystemExit(f"template token {token} expected once, found {source.count(token)}")
        source = source.replace(token, value)
    return source


def main() -> None:
    if not SOURCE.is_file():
        raise SystemExit(f"Missing source notebook: {SOURCE}")
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise SystemExit(f"{SOURCE.name} changed since it was pinned; re-pin SOURCE_SHA256 deliberately")
    notebook = json.loads(raw.decode("utf-8"))
    cells = notebook["cells"]
    if len(cells) != 12 or any(c["cell_type"] != "code" for c in cells):
        raise SystemExit("expected the 12 all-code cells of the pinned baseline")

    for cell_no, old, new in PATCHES:
        source = "".join(cells[cell_no]["source"])
        hits = source.count(old)
        if hits != 1:
            raise SystemExit(
                f"Patch guard failed in code cell {cell_no}: expected exactly 1 match, "
                f"found {hits}.\n  looking for: {old[:130]!r}"
            )
        cells[cell_no]["source"] = source.replace(old, new).splitlines(keepends=True)

    for cell in cells:
        cell["outputs"] = []
        cell["execution_count"] = None

    dump = dump_cell_source()
    compile(dump, "<divdump cell>", "exec")
    compile(FINAL_CELL, "<divdump final cell>", "exec")
    cells.insert(C9, code_cell(dump))     # after the scoring helpers, before the validator
    cells.append(code_cell(FINAL_CELL))

    code = ["".join(c["source"]) for c in cells]
    whole = "\n".join(code)
    required = {
        "wrapper installed": "add_safe_divisions_postlink = _dd_safe_div_wrapper",
        "stock stage still called": "result = DIVDUMP_ORIGINAL_SAFE_DIV(nodes_by_id, edges, stats, **call)",
        "final graphs saved": "_dd_save_final(stem, label, processed_nodes, processed_edges, _stage_stats, row)",
        "time guard": "_dd_elapsed_h() > DIVDUMP_BUDGET_H",
        "sweep off": "PP_CANDIDATES: dict[str, dict] = {}",
        "division films selected": "_dd_div = [s for s in ranked if division_flags[s]]",
        "scoring path: DeepCenter epoch 2": 'os.environ["BIOHUB_DEEPCENTER_EXPECTED_EPOCH"] = "2"',
        "scoring path: divergence 2.25": 'os.environ["BIOHUB_SAFE_DIV_DIVERGE_UM"] = "2.25"',
        "scoring path: frame cap 0.0076": 'os.environ["BIOHUB_SAFE_DIV_FRAME_FRAC_CAP"] = "0.0076"',
        "edge-TTA still installed": "EDGE_TTA patch installed and enabled in",
    }
    for label, needle in required.items():
        if needle not in whole:
            raise SystemExit(f"Guard failed -- {label}: missing {needle!r}")

    # Ordering: the wrapper must bind after the stage it wraps is defined and
    # after the scoring helpers, and before the validator calls the filter.
    def first(needle: str) -> int:
        return next(i for i, c in enumerate(code) if needle in c)

    order = [
        first("def add_safe_divisions_postlink("),
        first("def match_nodes_bipartite("),
        first("add_safe_divisions_postlink = _dd_safe_div_wrapper"),
        first("def score_validator_config("),
    ]
    if order != sorted(order) or len(set(order)) != len(order):
        raise SystemExit(f"Guard failed -- cell order {order} does not wrap before the validator runs")

    # Cells that carry the scoring/prediction path must be byte-identical.
    base = json.loads(raw.decode("utf-8"))
    base_code = ["".join(c["source"]) for c in base["cells"]]
    for i in (1, 2, 3, 4, 5, 6, 8):
        if base_code[i] != code[i]:
            raise SystemExit(f"Guard failed -- base cell {i} changed; the dump must not alter the pipeline")

    text = json.dumps(notebook, indent=1) + "\n"
    TARGET.write_text(text, encoding="utf-8")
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
    meta_text = json.dumps(metadata, indent=2) + "\n"
    (TARGET.parent / f"{SLUG}.kernel-metadata.json").write_text(meta_text, encoding="utf-8")
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    (STAGE_DIR / TARGET.name).write_text(text, encoding="utf-8")
    (STAGE_DIR / "kernel-metadata.json").write_text(meta_text, encoding="utf-8")

    print(f"Wrote {TARGET.name} ({TARGET.stat().st_size} bytes) and staged it in "
          f"{STAGE_DIR.relative_to(ROOT)}")
    print(f"All {len(PATCHES)} patches applied exactly once; {len(required) + 2} guards pass; "
          f"{len(code)} code cells.")


if __name__ == "__main__":
    main()
