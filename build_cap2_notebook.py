"""cap2: one capture pass of the 0.953 pipeline over held-out train films, for three new datasets.

Source: baselines/baseline-0953-v1284.ipynb (public LB 0.953). Research report:
reports/Biohub datasets for a higher score.md.

What it captures (per film, all from the unchanged 0.953 pipeline)
------------------------------------------------------------------

Predictor sidecars (the predict script and the v1284 module are patched on disk after
the 0.953's own patches, before the validator predicts; the test run is untouched):

    cap2/sidecar/<stem>.npz
        det_coords (N,4) grid, det_refined (N,4) grid, det_features (N,224) f16   every detection
        low_coords (M,4) grid, low_score (M,), low_features (M,224) f16           every >=0.3 peak
        cand_src/cand_tgt/cand_prob                  transformer probabilities > CAP2_EDGE_MIN for
                                                     ALL candidate pairs (indices into coords)
        coords (N,4) voxel                           the array build_graph() received
    cap2/cache/<stem>.npz                            the 0.953's own low-detection cache

Post-process snapshots (filter_output_graph and motion_relink_edges are rebound to
wrappers that call the originals unchanged):

    cap2/graphs/<stem>.pkl.gz   raw input graph, every relink call (nodes, learned probs,
                                 output edges), final graph + stage stats
    cap2/gt.pkl.gz              GT nodes/edges/t_true per film
    cap2/validator_results.csv  the 0.953's per-film official-metric rows (its first
                                 held-out measurement)
    cap2/CAP2_INDEX.json

These feed: assoccap (the relink's candidate pairs, labelled by the scorer's FP rule),
detcap (every detection and low peak with features), mitocap (parent-side division
candidates). Labels are built offline; nothing here changes what the pipeline outputs.

Variants (two GPU kernels, run concurrently):

    a   every other non-twin 6bba film (63)
    b   all 69 non-twin 44b6 films + the valid zs03/zs04/zs05 Zebrahub crops (zs05 = held out)

The stock validator is switched on and pointed at exactly these films (staged into one
directory), the post-process sweep is emptied. A film whose post-process raises, or that
comes after the time budget, is recorded and passed through unprocessed, never raised.

    python build_cap2_notebook.py --variant a

Never hand-edit the generated notebook; re-run this instead.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path

import build_coordcap_notebook as coordcap

ROOT = Path(__file__).resolve().parent
BASE, BASE_SHA256 = coordcap.BASE, coordcap.BASE_SHA256
OWNER = coordcap.OWNER
CENSUS = ROOT / "train_gt_census.csv"
PUBLIC_TWINS = coordcap.PUBLIC_TWINS
CROPS_KERNEL = coordcap.CROPS_KERNEL
CAP2_EDGE_MIN = 0.01
BUDGET_H = 10.5  # measured from the kernel start the 0.953 records in cell 0

VARIANTS = {
    "a": {"embryos": ["6bba"], "every_other": True, "crop_embryos": []},
    "b": {"embryos": ["44b6"], "every_other": False, "crop_embryos": ["zs03", "zs04", "zs05"]},
}

C0_VALIDATOR_OLD = 'os.environ["BIOHUB_VALIDATOR_ENABLE"] = "0"          # in-sample train proxy, ~11 min of GPU per run\n'
C0_VALIDATOR_NEW = (
    'os.environ["BIOHUB_VALIDATOR_ENABLE"] = "1"          # cap2: the validator runs the capture films\n'
)
C0_NPT_OLD = 'os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "4"\n'
C0_NPT_NEW = 'os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "1000"  # cap2: selection is by CAP2_FILMS below\n'

C7_TRAIN_OLD = 'TRAIN_DIR = COMP_DIR / "train"\n'
C7_TRAIN_NEW = r'''# cap2: the validator reads exactly the capture films, staged into one directory.
import shutil as _cap2_shutil

CAP2_FILMS = json.loads(r"""__FILMS__""")
CAP2_CROP_EMBRYOS = set(json.loads(r"""__CROP_EMBRYOS__"""))
CAP2_CROPS_KERNEL = "__CROPS_KERNEL__"
CAP2_STAGE_FAILED: dict[str, str] = {}
TRAIN_DIR = WORKING_DIR / "cap2_train"
if TRAIN_DIR.exists():
    _cap2_shutil.rmtree(TRAIN_DIR)
TRAIN_DIR.mkdir(parents=True)


def _cap2_link(source: Path, link: Path) -> None:
    try:
        link.symlink_to(source, target_is_directory=True)
    except OSError:  # no symlink privilege (Windows test runs): copy instead
        _cap2_shutil.copytree(source, link)


for _cap2_stem in CAP2_FILMS:
    for _cap2_suffix in (".zarr", ".geff"):
        _cap2_src = COMP_DIR / "train" / f"{_cap2_stem}{_cap2_suffix}"
        if _cap2_src.exists():
            _cap2_link(_cap2_src, TRAIN_DIR / _cap2_src.name)
        else:
            CAP2_STAGE_FAILED[_cap2_stem] = f"missing {_cap2_src.name}"
if CAP2_CROP_EMBRYOS:
    _cap2_input = Path(os.environ.get("BIOHUB_CAP_INPUT_ROOT", "/kaggle/input"))
    _cap2_owner, _cap2_slug = CAP2_CROPS_KERNEL.split("/")
    _cap2_roots = sorted({p for p in [_cap2_input / _cap2_slug, _cap2_input / "notebooks" / _cap2_owner / _cap2_slug,
                                      *_cap2_input.glob(f"*/{_cap2_slug}"), *_cap2_input.glob(f"*/*/{_cap2_slug}")]
                          if p.is_dir()})
    try:
        if len(_cap2_roots) != 1:
            raise FileNotFoundError(f"{CAP2_CROPS_KERNEL}: expected one mount, found {_cap2_roots}")
        _cap2_manifest = sorted(_cap2_roots[0].rglob("CROPS_MANIFEST.json"))[0]
        for _cap2_stem, _cap2_crop in sorted(json.loads(_cap2_manifest.read_text())["crops"].items()):
            if _cap2_crop.get("embryo") not in CAP2_CROP_EMBRYOS or not (_cap2_crop.get("validation") or {}).get("ok"):
                continue
            _cap2_pair = [_cap2_manifest.parent / f"{_cap2_stem}{s}" for s in (".zarr", ".geff")]
            if all(p.exists() for p in _cap2_pair):
                for _cap2_src in _cap2_pair:
                    _cap2_link(_cap2_src, TRAIN_DIR / _cap2_src.name)
                CAP2_FILMS.append(_cap2_stem)
    except Exception as _cap2_exc:
        CAP2_STAGE_FAILED["crops"] = repr(_cap2_exc)
CAP2_SET = {s for s in CAP2_FILMS if s not in CAP2_STAGE_FAILED}
print(f"CAP2: staged {len(CAP2_SET)} films/crops into {TRAIN_DIR}; failures {CAP2_STAGE_FAILED}", flush=True)
'''
C7_SELECT_OLD = "        val_stems.extend(ranked[:VALIDATOR_N_PER_TYPE])"
C7_SELECT_NEW = "        val_stems.extend([s for s in ranked if s in CAP2_SET])  # cap2: exactly the capture films"

C10_OLD = '''PP_CANDIDATES: dict[str, dict] = {
    "gap45": {"GAP_CLOSE_UM": 4.5},
    "tight55": {"MOTION_RELINK_TIGHT_UM": 5.5},
    "relaxed9": {"MOTION_RELINK_RELAXED_UM": 9.0},
    "bonus125": {"MOTION_RELINK_LEARNED_BONUS": 1.25},
    "gap2step40": {"GAP2_MAX_STEP_UM": 4.0},
    "reuse28": {"GAP_CLOSE_REUSE_UM": 2.8},
    "dcgap035": {"DEEPCENTER_GAP_THRESHOLD": 0.35},
}'''
C10_NEW = "# cap2: no sweep -- only the base configuration's graphs are captured.\nPP_CANDIDATES: dict[str, dict] = {}"

# ---- runtime patches of the predict script and the v1284 module (on disk) --------------
PS_GLOBALS_OLD = "@torch.no_grad()\ndef predict_video("
PS_GLOBALS_NEW = (
    "_CAP2_EDGES: list = []\n"
    "_CAP2_EDGE_MIN = float(os.environ.get('CAP2_EDGE_MIN', '0') or 0)\n\n\n"
    "@torch.no_grad()\ndef predict_video("
)
PS_LOW_OLD = "                        _LOWDET.append((_low.astype(np.float32), _lsc.astype(np.float32)))\n"
PS_LOW_NEW = PS_LOW_OLD + (
    "                        if os.environ.get('CAP2_SIDECAR', '').strip():\n"
    "                            from v1284_coordinate_refinement import sample_features as _cap2_sample\n"
    "                            _cap2_dir = Path(os.environ['CAP2_SIDECAR']) / ds_path.stem\n"
    "                            _cap2_dir.mkdir(parents=True, exist_ok=True)\n"
    "                            np.savez(_cap2_dir / f'low_{int(t):04d}.npz', coords=_low, score=_lsc,\n"
    "                                     features=_cap2_sample(unet_out[:, f_idx], _low).float().cpu().numpy().astype(np.float16))\n"
)
PS_CAND_OLD = "            candidates = sorted(\n"
PS_CAND_NEW = (
    "            if _CAP2_EDGE_MIN > 0:\n"
    "                _c2i, _c2j = np.nonzero(probs > _CAP2_EDGE_MIN)\n"
    "                if _c2i.size:\n"
    "                    _CAP2_EDGES.append((np.asarray(idx_src)[_c2i].astype(np.int32),\n"
    "                                        np.asarray(idx_tgt)[_c2j].astype(np.int32),\n"
    "                                        probs[_c2i, _c2j].astype(np.float32)))\n"
) + PS_CAND_OLD
PS_WRITE_OLD = "        graph = build_graph(coords, edges)\n"
PS_WRITE_NEW = (
    "        if _CAP2_EDGE_MIN > 0 and os.environ.get('CAP2_SIDECAR', '').strip():\n"
    "            _c2d = Path(os.environ['CAP2_SIDECAR']) / name\n"
    "            _c2d.mkdir(parents=True, exist_ok=True)\n"
    "            if _CAP2_EDGES:\n"
    "                _c2s = np.concatenate([e[0] for e in _CAP2_EDGES]); _c2t = np.concatenate([e[1] for e in _CAP2_EDGES])\n"
    "                _c2p = np.concatenate([e[2] for e in _CAP2_EDGES])\n"
    "            else:\n"
    "                _c2s = np.empty(0, np.int32); _c2t = np.empty(0, np.int32); _c2p = np.empty(0, np.float32)\n"
    "            np.savez_compressed(_c2d / 'edges.npz', coords=np.asarray(coords, dtype=np.float32),\n"
    "                                cand_src=_c2s, cand_tgt=_c2t, cand_prob=_c2p,\n"
    "                                admitted=np.asarray(edges, dtype=np.float64))\n"
    "        _CAP2_EDGES.clear()\n"
) + PS_WRITE_OLD
MOD_RETURN_OLD = "    return result\n"
MOD_RETURN_NEW = (
    "    _cap2 = os.environ.get('CAP2_SIDECAR', '').strip()\n"
    "    if _cap2:\n"
    "        _cap2_dir = Path(_cap2) / ds_path.stem\n"
    "        _cap2_dir.mkdir(parents=True, exist_ok=True)\n"
    "        np.savez(_cap2_dir / f'det_{int(t):04d}.npz', coords=arr, refined=result,\n"
    "                 features=x.float().cpu().numpy().astype(np.float16))\n"
) + MOD_RETURN_OLD
SCRIPT_PATCHES = [
    ("predict", "cap2 globals", PS_GLOBALS_OLD, PS_GLOBALS_NEW),
    ("predict", "low-peak features", PS_LOW_OLD, PS_LOW_NEW),
    ("predict", "candidate probabilities", PS_CAND_OLD, PS_CAND_NEW),
    ("predict", "per-film candidate write", PS_WRITE_OLD, PS_WRITE_NEW),
    ("module", "detection features", MOD_RETURN_OLD, MOD_RETURN_NEW),
]

CELL_SIDECAR = r'''# ---- cap2: predictor sidecars (patched on disk AFTER the test run; the validator uses them) ----
# Generated by build_cap2_notebook.py. Any anchor miss raises here, before GPU is spent on
# the capture films: a capture without its sidecars is worthless.
CAP2_SCRIPT_PATCHES = json.loads(r"""__SCRIPT_PATCHES__""")
CAP2_ROOT = WORKING_DIR / "cap2"
CAP2_SIDECAR_RAW = WORKING_DIR / "cap2_sidecar_raw"
for _cap2_sub in ("sidecar", "cache", "graphs"):
    (CAP2_ROOT / _cap2_sub).mkdir(parents=True, exist_ok=True)
_cap2_paths = {"predict": _ps, "module": _ps.parent / "v1284_coordinate_refinement.py"}
_cap2_texts = {k: p.read_text() for k, p in _cap2_paths.items()}
for _cap2_target, _cap2_label, _cap2_old, _cap2_new in CAP2_SCRIPT_PATCHES:
    if _cap2_texts[_cap2_target].count(_cap2_old) != 1:
        raise RuntimeError(f"cap2 patch '{_cap2_label}': anchor count {_cap2_texts[_cap2_target].count(_cap2_old)}")
    _cap2_texts[_cap2_target] = _cap2_texts[_cap2_target].replace(_cap2_old, _cap2_new)
for _cap2_target, _cap2_path in _cap2_paths.items():
    compile(_cap2_texts[_cap2_target], str(_cap2_path), "exec")
    _cap2_path.write_text(_cap2_texts[_cap2_target])
os.environ["CAP2_SIDECAR"] = str(CAP2_SIDECAR_RAW)
os.environ["CAP2_EDGE_MIN"] = "__EDGE_MIN__"
print(f"CAP2: {len(CAP2_SCRIPT_PATCHES)} sidecar patches applied; sidecars -> {CAP2_SIDECAR_RAW}", flush=True)
'''

CELL_WRAP = r'''# ---- cap2: snapshot the post-process around the unchanged originals ----
# Generated by build_cap2_notebook.py. filter_output_graph and motion_relink_edges are looked
# up by global name at call time, so rebinding them here wraps the validator's calls.
import copy as _cap2_copy
import gzip as _cap2_gzip
import pickle as _cap2_pickle
import traceback as _cap2_traceback

CAP2_BUDGET_H = __BUDGET_H__
CAP2_T0 = float(os.environ.get("BIOHUB_KERNEL_START_TS", str(time.time())))
CAP2_ORIGINAL_FILTER = filter_output_graph
CAP2_ORIGINAL_RELINK = motion_relink_edges
CAP2_INDEX: dict[str, object] = {"generator": "build_cap2_notebook.py", "films": {}, "failed": {},
                                 "skipped_budget": [], "stage_failed": CAP2_STAGE_FAILED}
_cap2_state: dict[str, object] = {"dataset": None, "relink": []}
# The constants an offline replay of motion_relink_edges (and later stages) must reuse exactly.
CAP2_INDEX["constants"] = {
    k: v for k, v in globals().items()
    if k.startswith(("MOTION_RELINK_", "READMIT_", "OUTPUT_", "GAP", "SAFE_DIV_", "VOXEL_SCALE", "LOWDET", "DET_"))
    and isinstance(v, (bool, int, float, str, tuple, list))
}


def _cap2_dump(path: Path, payload) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with _cap2_gzip.open(tmp, "wb") as handle:
        _cap2_pickle.dump(payload, handle, protocol=4)
    tmp.replace(path)


def _cap2_consolidate(stem: str) -> dict:
    """Per-frame sidecar files -> one npz per film; the per-frame files are deleted."""
    raw = CAP2_SIDECAR_RAW / stem
    if not raw.exists():
        raise FileNotFoundError(f"no sidecar for {stem}")
    out: dict[str, np.ndarray] = {}
    for kind, keys in (("det", ("coords", "refined", "features")), ("low", ("coords", "score", "features"))):
        files = sorted(raw.glob(f"{kind}_*.npz"))
        parts: dict[str, list] = {k: [] for k in keys}
        for f in files:
            with np.load(f) as data:
                for k in keys:
                    parts[k].append(data[k])
        for k in keys:
            out[f"{kind}_{k}"] = np.concatenate(parts[k]) if parts[k] else np.empty((0,))
    with np.load(raw / "edges.npz") as data:
        for k in ("coords", "cand_src", "cand_tgt", "cand_prob", "admitted"):
            out[k] = data[k]
    np.savez_compressed(CAP2_ROOT / "sidecar" / f"{stem}.npz", **out)
    cache = Path(os.environ.get("BIOHUB_CACHE_DIR", "")) / f"{stem}.npz"
    if cache.exists():
        _cap2_shutil.copy2(cache, CAP2_ROOT / "cache" / cache.name)
    _cap2_shutil.rmtree(raw, ignore_errors=True)
    return {"detections": int(len(out["det_coords"])), "low_peaks": int(len(out["low_coords"])),
            "candidates": int(len(out["cand_prob"]))}


def _cap2_relink(nodes_by_id, stats, learned_edge_probs):
    out = CAP2_ORIGINAL_RELINK(nodes_by_id, stats, learned_edge_probs)
    if _cap2_state["dataset"] is not None:
        _cap2_state["relink"].append({
            "nodes": {int(k): (int(v["t"]), float(v["z"]), float(v["y"]), float(v["x"])) for k, v in nodes_by_id.items()},
            "learned_edge_probs": dict(learned_edge_probs),
            "out": [dict(e) for e in (out or [])],
        })
    return out


def _cap2_filter(nodes_by_id, raw_edges, dataset=None, deepcenter_bundle=None):
    if dataset not in CAP2_SET or dataset in CAP2_INDEX["films"] or dataset in CAP2_INDEX["failed"]:
        return CAP2_ORIGINAL_FILTER(nodes_by_id, raw_edges, dataset=dataset, deepcenter_bundle=deepcenter_bundle)
    elapsed_h = (time.time() - CAP2_T0) / 3600.0
    if elapsed_h > CAP2_BUDGET_H:
        CAP2_INDEX["skipped_budget"].append(dataset)
        return nodes_by_id, [], {"cap2_skipped_budget": 1, "safe_divisions_added": 0}
    started = time.time()
    record: dict[str, object] = {}
    try:
        record.update(_cap2_consolidate(dataset))
    except Exception:
        record["sidecar_error"] = _cap2_traceback.format_exc()[-1500:]
    raw_snapshot = {"nodes_by_id": _cap2_copy.deepcopy(nodes_by_id), "edges": _cap2_copy.deepcopy(raw_edges)}
    _cap2_state["dataset"], _cap2_state["relink"] = dataset, []
    try:
        result = CAP2_ORIGINAL_FILTER(nodes_by_id, raw_edges, dataset=dataset, deepcenter_bundle=deepcenter_bundle)
    except Exception:
        CAP2_INDEX["failed"][dataset] = _cap2_traceback.format_exc()[-3000:]
        _cap2_state["dataset"] = None
        return raw_snapshot["nodes_by_id"], [], {"cap2_failed": 1, "safe_divisions_added": 0}
    _cap2_state["dataset"] = None
    processed_nodes, processed_edges, stage_stats = result
    _cap2_dump(CAP2_ROOT / "graphs" / f"{dataset}.pkl.gz", {
        "raw": raw_snapshot, "relink_calls": _cap2_state["relink"],
        "final": {"nodes_by_id": processed_nodes, "edges": processed_edges, "stats": dict(stage_stats)},
    })
    record.update({"relink_calls": len(_cap2_state["relink"]), "final_nodes": len(processed_nodes),
                   "final_edges": len(processed_edges), "seconds": round(time.time() - started, 1),
                   "elapsed_h": round((time.time() - CAP2_T0) / 3600.0, 3)})
    CAP2_INDEX["films"][dataset] = record
    print(f"CAP2 {dataset}: {record}", flush=True)
    return result


filter_output_graph = _cap2_filter
motion_relink_edges = _cap2_relink
print(f"CAP2: wrappers installed for {len(CAP2_SET)} films; budget {CAP2_BUDGET_H} h from kernel start", flush=True)
'''

CELL_FINAL = r'''# ---- cap2: GT, provenance, output trim ----
_cap2_dump(CAP2_ROOT / "gt.pkl.gz", {stem: VAL_GT[stem] for stem in CAP2_INDEX["films"] if stem in VAL_GT})
if VALIDATOR_STATS_PATH.exists():
    _cap2_shutil.copy2(VALIDATOR_STATS_PATH, CAP2_ROOT / "validator_results.csv")
CAP2_INDEX["val_stems"] = list(val_stems)
CAP2_INDEX["base_summary"] = PP_RESULTS.get("base")
CAP2_INDEX["elapsed_h"] = round((time.time() - CAP2_T0) / 3600.0, 3)
CAP2_INDEX["edge_min"] = float(os.environ.get("CAP2_EDGE_MIN", "0"))
(CAP2_ROOT / "CAP2_INDEX.json").write_text(json.dumps(CAP2_INDEX, indent=2, default=str) + "\n")
print(f"CAP2 done: {len(CAP2_INDEX['films'])}/{len(val_stems)} films captured, failed {sorted(CAP2_INDEX['failed'])}, "
      f"budget-skipped {len(CAP2_INDEX['skipped_budget'])}, {CAP2_INDEX['elapsed_h']} h", flush=True)
for _cap2_scratch in (REPO_DIR, WORKING_DIR / "secondary_seed_weights", CAP2_SIDECAR_RAW, TRAIN_DIR):
    if _cap2_scratch.is_symlink() or _cap2_scratch.is_file():
        _cap2_scratch.unlink()
    elif _cap2_scratch.exists():
        _cap2_shutil.rmtree(_cap2_scratch, ignore_errors=True)
'''


def films(variant: str) -> list[str]:
    spec = VARIANTS[variant]
    rows = list(csv.DictReader(CENSUS.open()))
    chosen = sorted(r["dataset"] for r in rows if r["prefix"] in spec["embryos"] and r["dataset"] not in PUBLIC_TWINS)
    return chosen[::2] if spec["every_other"] else chosen


def names(variant: str) -> tuple[str, Path, Path]:
    slug = f"biohub-cap2-{variant}"
    return slug, ROOT / f"{slug}.ipynb", ROOT / "kaggle_push" / f"cap2-{variant}"


def fill(template: str, tokens: dict[str, str], label: str) -> str:
    for token, value in tokens.items():
        if template.count(token) != 1:
            raise SystemExit(f"{label}: template token {token} expected once, found {template.count(token)}")
        template = template.replace(token, value)
    compile(template, f"<{label}>", "exec")
    return template


def patch(source: str, old: str, new: str, label: str) -> str:
    if source.count(old) != 1:
        raise SystemExit(f"{label}: anchor expected once, found {source.count(old)}: {old[:80]!r}")
    return source.replace(old, new)


def code_cell(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": source.splitlines(keepends=True)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    variant = parser.parse_args(argv).variant
    slug, target, stage_dir = names(variant)
    film_list = films(variant)
    if not film_list or set(film_list) & PUBLIC_TWINS:
        raise SystemExit(f"{variant}: bad film list")

    raw = BASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA256:
        raise SystemExit(f"{BASE.name} changed since it was pinned")
    base = json.loads(raw.decode("utf-8"))
    nb = copy.deepcopy(base)
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for cell in code:
        cell["outputs"], cell["execution_count"] = [], None
    text = {i: "".join(c["source"]) for i, c in enumerate(code)}
    text[0] = patch(patch(text[0], C0_VALIDATOR_OLD, C0_VALIDATOR_NEW, "cell 0 validator"), C0_NPT_OLD, C0_NPT_NEW,
                    "cell 0 n-per-type")
    c7_train = fill(C7_TRAIN_NEW, {"__FILMS__": json.dumps(film_list),
                                   "__CROP_EMBRYOS__": json.dumps(VARIANTS[variant]["crop_embryos"]),
                                   "__CROPS_KERNEL__": CROPS_KERNEL}, "cell 7 staging")
    text[7] = patch(patch(text[7], C7_TRAIN_OLD, c7_train, "cell 7 TRAIN_DIR"), C7_SELECT_OLD, C7_SELECT_NEW,
                    "cell 7 selection")
    text[10] = patch(text[10], C10_OLD, C10_NEW, "cell 10 sweep")
    for i, cell in enumerate(code):
        cell["source"] = text[i].splitlines(keepends=True)
    if "_ps.parent/'v1284_coordinate_refinement.py'" not in text[4] or "_ps.write_text(" not in text[4]:
        raise SystemExit("Guard failed -- cell 4 no longer defines _ps / the v1284 module next to it")

    sidecar = fill(CELL_SIDECAR, {"__SCRIPT_PATCHES__": json.dumps(SCRIPT_PATCHES),
                                  "__EDGE_MIN__": repr(CAP2_EDGE_MIN)}, "sidecar cell")
    wrap = fill(CELL_WRAP, {"__BUDGET_H__": repr(BUDGET_H)}, "wrap cell")
    compile(CELL_FINAL, "<final cell>", "exec")
    # Code cells: 0-4 | sidecar | 5-8 | wrap | 9-12 | final. The sidecar patch must follow the
    # test run in cell 4 and precede the validator's predict in cell 8; the wrappers must
    # follow the definitions in cell 5 and precede the scoring in cell 9.
    new_code = [*code[:5], code_cell(sidecar), *code[5:9], code_cell(wrap), *code[9:], code_cell(CELL_FINAL)]
    intro = {"cell_type": "markdown", "metadata": {},
             "source": [f"# Biohub cap2 {variant} -- capture for assoccap / detcap / mitocap\n\n",
                        "Generated by `build_cap2_notebook.py`; do not edit by hand.\n"]}
    nb["cells"] = [intro, *new_code]
    out_text = json.dumps(nb, indent=1) + "\n"
    kernels = [CROPS_KERNEL] if VARIANTS[variant]["crop_embryos"] else []
    metadata = {
        "id": f"{OWNER}/{slug}", "title": f"Biohub cap2 {variant}", "code_file": target.name,
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": ["gpu"],
        "dataset_sources": coordcap.DATASET_SOURCES, "kernel_sources": kernels,
        "competition_sources": ["biohub-cell-tracking-during-development"], "model_sources": [],
        "docker_image": coordcap.DOCKER_IMAGE, "machine_shape": "NvidiaTeslaT4",
    }
    meta_text = json.dumps(metadata, indent=2) + "\n"
    target.write_text(out_text, encoding="utf-8")
    (target.parent / f"{slug}.kernel-metadata.json").write_text(meta_text, encoding="utf-8")
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / target.name).write_text(out_text, encoding="utf-8")
    (stage_dir / "kernel-metadata.json").write_text(meta_text, encoding="utf-8")
    print(f"Wrote {target.name}, staged in {stage_dir.relative_to(ROOT)}: {len(film_list)} films + crops of "
          f"{VARIANTS[variant]['crop_embryos'] or 'none'}")


if __name__ == "__main__":
    main()
