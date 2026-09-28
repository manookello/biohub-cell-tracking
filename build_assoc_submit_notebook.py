"""The 0.953 with our association head in the relink and/or our admission head in readmit/gap-fill
(and optionally our coordinate head).

Source: baselines/baseline-0953-v1284.ipynb (public LB 0.953). Three insertions, no other change:

  cell 4, before the test prediction launches:
      the cap2 predictor hooks (build_cap2_notebook.SCRIPT_PATCHES) are applied to the
      predict script and the v1284 module, so each test film leaves per-frame sidecars:
      224-d features for every detection and >=0.3 peak, and the transformer probability
      of every candidate pair > 0.01.
  cell 4 (optional, --coordhead): our coordinate head replaces the public v1284 head.
  cell 5, just before write_test_submission("base"):
      motion_relink_edges is rebound. For a test film it runs the stock relink once (for the
      flow field, as the 0.953 does), builds the candidate table with assoccap.build_rows (no
      GT), scores every pair with the association head, and runs the stock relink again with
      those probabilities in `learned_edge_probs` and the head's trained bonus. Any failure
      falls back to the stock relink for that call, recorded in assoc_head_report.json.
      --det-head: before each test film's post-process, the admission head re-ranks the free
      sub-threshold peaks in the cache (detcap features), rank for rank onto the stock scores,
      so readmit / gap-fill admit as many peaks as before, chosen by the head.

The assoccap / relink_replay sources are embedded sha256-pinned; the head file comes from our
private Kaggle Dataset and is sha256-pinned too.

    python build_assoc_submit_notebook.py --assoc-head heads/assochead_v1.pt \
        --assoc-dataset amosokello451/biohub-assochead-v1 \
        [--coordhead heads/coordhead_v1.pt --coordhead-dataset amosokello451/biohub-coordhead-v1]

Never hand-edit the generated notebook; re-run this instead.
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
from pathlib import Path

import build_cap2_notebook as cap2
import build_coordhead_submit_notebook as coordhead

ROOT = Path(__file__).resolve().parent
BASE, BASE_SHA256 = cap2.BASE, cap2.BASE_SHA256
OWNER = cap2.OWNER
C4_LAUNCH_OLD = "start_time = time.time()\navailable_gpu_count = _torch.cuda.device_count()\n"
C5_RUN_OLD = '\nwrite_test_submission("base")'
EMBEDDED = ["relink_replay.py", "assoccap.py", "detcap.py"]

CELL4_HOOKS = r'''# ---- assoc submit: predictor sidecars for the TEST films (build_assoc_submit_notebook.py) ----
ASSOC_SCRIPT_PATCHES = json.loads(r"""__SCRIPT_PATCHES__""")
ASSOC_SIDECAR_RAW = WORKING_DIR / "assoc_sidecar_raw"
_assoc_paths = {"predict": _ps, "module": _ps.parent / "v1284_coordinate_refinement.py"}
_assoc_texts = {k: p.read_text() for k, p in _assoc_paths.items()}
for _assoc_target, _assoc_label, _assoc_old, _assoc_new in ASSOC_SCRIPT_PATCHES:
    if _assoc_texts[_assoc_target].count(_assoc_old) != 1:
        raise RuntimeError(f"assoc patch '{_assoc_label}': anchor count {_assoc_texts[_assoc_target].count(_assoc_old)}")
    _assoc_texts[_assoc_target] = _assoc_texts[_assoc_target].replace(_assoc_old, _assoc_new)
for _assoc_target, _assoc_path in _assoc_paths.items():
    compile(_assoc_texts[_assoc_target], str(_assoc_path), "exec")
    _assoc_path.write_text(_assoc_texts[_assoc_target])
os.environ["CAP2_SIDECAR"] = str(ASSOC_SIDECAR_RAW)
os.environ["CAP2_EDGE_MIN"] = "__EDGE_MIN__"
print(f"ASSOC: {len(ASSOC_SCRIPT_PATCHES)} predictor hooks applied before the test run", flush=True)

'''

CELL5_WRAP = r'''
# ---- assoc submit: association head in the relink (build_assoc_submit_notebook.py) ----
import base64 as _assoc_b64
import hashlib as _assoc_hashlib
import sys as _assoc_sys
import types as _assoc_types

import torch as _assoc_torch

for _assoc_name, _assoc_sha, _assoc_src in json.loads(r"""__EMBEDDED__"""):
    _assoc_code = _assoc_b64.b64decode(_assoc_src)
    if _assoc_hashlib.sha256(_assoc_code).hexdigest() != _assoc_sha:
        raise RuntimeError(f"embedded {_assoc_name} does not match its pinned sha256")
    _assoc_mod = _assoc_types.ModuleType(_assoc_name[:-3])
    _assoc_mod.__file__ = str(WORKING_DIR / _assoc_name)  # the modules read __file__ at import
    _assoc_sys.modules[_assoc_name[:-3]] = _assoc_mod  # register first: dataclasses resolve via sys.modules
    exec(compile(_assoc_code.decode("utf-8"), _assoc_name, "exec"), _assoc_mod.__dict__)
import assoccap as _assoc_assoccap  # noqa: E402

import detcap as _assoc_detcap  # noqa: E402

ASSOC_ON = __ASSOC_ON__
DET_ON = __DET_ON__


def _assoc_load_head(slug: str, name: str, sha: str):
    found = sorted(Path("/kaggle/input").rglob(f"{slug}/{name}"))
    if len(found) != 1:
        raise RuntimeError(("head mount mismatch", slug, [str(p) for p in found]))
    if _assoc_hashlib.sha256(found[0].read_bytes()).hexdigest() != sha:
        raise RuntimeError(f"{name}: sha256 mismatch")
    saved = _assoc_torch.load(found[0], map_location="cpu", weights_only=False)
    net = _assoc_torch.nn.Sequential(_assoc_torch.nn.Linear(saved["n_in"], 64), _assoc_torch.nn.SiLU(),
                                     _assoc_torch.nn.Linear(64, 1))
    net.load_state_dict(saved["state_dict"])
    net.eval()
    return saved, net


if ASSOC_ON:
    ASSOC_HEAD, _assoc_net = _assoc_load_head("__ASSOC_DATASET_SLUG__", "__ASSOC_HEAD_NAME__", "__ASSOC_HEAD_SHA__")
    ASSOC_BONUS = float(ASSOC_HEAD["bonus"])
else:
    ASSOC_HEAD, _assoc_net, ASSOC_BONUS = None, None, None
if DET_ON:
    DET_HEAD, _det_net = _assoc_load_head("__DET_DATASET_SLUG__", "__DET_HEAD_NAME__", "__DET_HEAD_SHA__")
ASSOC_REPORT: dict[str, object] = {"bonus": ASSOC_BONUS, "films": {}, "fallbacks": {}, "det": {}}
ASSOC_ORIGINAL_FILTER = filter_output_graph
ASSOC_ORIGINAL_RELINK = motion_relink_edges
_assoc_state: dict[str, object] = {"dataset": None, "sidecar": None}


def _assoc_sidecar(stem: str) -> dict:
    raw = ASSOC_SIDECAR_RAW / stem
    out: dict[str, np.ndarray] = {}
    for kind, keys in (("det", ("coords", "refined", "features")), ("low", ("coords", "score", "features"))):
        parts: dict[str, list] = {k: [] for k in keys}
        for f in sorted(raw.glob(f"{kind}_*.npz")):
            with np.load(f) as data:
                for k in keys:
                    parts[k].append(data[k])
        for k in keys:
            out[f"{kind}_{k}"] = np.concatenate(parts[k]) if parts[k] else np.zeros((0, 224) if k == "features" else (0, 4))
    with np.load(raw / "edges.npz") as data:
        for k in ("coords", "cand_src", "cand_tgt", "cand_prob"):
            out[k] = data[k]
    return out


def _assoc_relink(nodes_by_id, stats, learned_edge_probs):
    dataset = _assoc_state["dataset"]
    if dataset is None or not ASSOC_ON:
        return ASSOC_ORIGINAL_RELINK(nodes_by_id, stats, learned_edge_probs)
    try:
        stock = ASSOC_ORIGINAL_RELINK(nodes_by_id, dict(stats), learned_edge_probs)
        call = {"nodes": {int(k): (int(v["t"]), float(v["z"]), float(v["y"]), float(v["x"])) for k, v in nodes_by_id.items()},
                "learned_edge_probs": learned_edge_probs or {}, "out": stock}
        if _assoc_state["sidecar"] is None:
            _assoc_state["sidecar"] = _assoc_sidecar(dataset)
        film = _assoc_assoccap.build_rows({"VOXEL_SCALE_UM": VOXEL_SCALE_UM}, call, _assoc_state["sidecar"], None,
                                          np.array([1.0, 4.0, 4.0]))
        f = film["node_features"].astype(np.float32)
        x = np.concatenate([f[film["row_src"]], f[film["row_tgt"]] - f[film["row_src"]], film["row_geo"]], axis=1)
        z = (x - ASSOC_HEAD["mean"].numpy()) / ASSOC_HEAD["scale"].numpy()
        with _assoc_torch.no_grad():
            p = _assoc_torch.sigmoid(_assoc_net(_assoc_torch.from_numpy(z.astype(np.float32)))[:, 0]).numpy()
        ids = film["node_ids"]
        probs = dict(learned_edge_probs or {})
        probs.update({(int(ids[s]), int(ids[g])): float(v) for s, g, v in zip(film["row_src"], film["row_tgt"], p)})
        saved_bonus = globals()["MOTION_RELINK_LEARNED_BONUS"]
        globals()["MOTION_RELINK_LEARNED_BONUS"] = ASSOC_BONUS
        try:
            out = ASSOC_ORIGINAL_RELINK(nodes_by_id, stats, probs)
        finally:
            globals()["MOTION_RELINK_LEARNED_BONUS"] = saved_bonus
        drop_tau = float(ASSOC_HEAD.get("drop_tau", 0.0))
        if drop_tau > 0:  # the relink links whatever is in its gate; drop links the head rejects
            out = [e for e in out if probs.get((int(e["source_id"]), int(e["target_id"])), 1.0) >= drop_tau]
        changed = len({(e["source_id"], e["target_id"]) for e in out} ^ {(e["source_id"], e["target_id"]) for e in stock})
        rec = ASSOC_REPORT["films"].setdefault(dataset, [])
        rec.append({"rows": int(len(p)), "edges": len(out), "changed_vs_stock": changed,
                    "feat_missing": int((film["node_feature_source"] == 0).sum())})
        return out
    except Exception as exc:
        ASSOC_REPORT["fallbacks"].setdefault(dataset, []).append(repr(exc)[:500])
        return ASSOC_ORIGINAL_RELINK(nodes_by_id, stats, learned_edge_probs)


def _det_rewrite(dataset: str, nodes_by_id: dict) -> None:
    """Replace the cache's low_score of the free peaks, rank for rank, by the admission head."""
    cache = Path(os.environ.get("BIOHUB_CACHE_DIR", "")) / f"{dataset}.npz"
    with np.load(cache) as data:
        cz = {k: data[k] for k in data.files}
    side = _assoc_state["sidecar"] = _assoc_state["sidecar"] or _assoc_sidecar(dataset)
    film = _assoc_detcap.build_film(dataset, {"low_coords": side["low_coords"], "low_score": side["low_score"],
                                              "low_features": side["low_features"]}, nodes_by_id, None)
    x = np.concatenate([film["features"].astype(np.float32), film["geo"]], axis=1)
    z = (x - DET_HEAD["mean"].numpy()) / DET_HEAD["scale"].numpy()
    with _assoc_torch.no_grad():
        prob = _assoc_torch.sigmoid(_det_net(_assoc_torch.from_numpy(z.astype(np.float32)))[:, 0]).numpy()
    stock = film["geo"][:, 0]
    remapped = np.empty_like(stock)
    remapped[np.argsort(-prob, kind="stable")] = np.sort(stock)[::-1]
    vox = (film["grid"].astype(np.float64)[:, 1:] * np.array([1.0, 4.0, 4.0])).astype(np.int16)
    key = {(int(t), int(a), int(b), int(c)): float(v) for t, (a, b, c), v in zip(film["grid"][:, 0], vox, remapped)}
    low = np.asarray(cz["low_coords"]).reshape(-1, 4)
    new_score = np.asarray(cz["low_score"], dtype=np.float32).copy()
    hits = 0
    for i, (t, a, b, c) in enumerate(low.astype(np.int64)):
        v = key.get((int(t), int(a), int(b), int(c)))
        if v is not None:
            new_score[i] = v
            hits += 1
    cz["low_score"] = new_score
    np.savez_compressed(cache, **cz)
    ASSOC_REPORT["det"][dataset] = {"free_peaks": int(len(stock)), "rewritten": hits,
                                    "admit_0.965_stock": int((stock >= 0.965).sum()),
                                    "admit_0.965_head": int((remapped >= 0.965).sum())}


def _assoc_filter(nodes_by_id, raw_edges, dataset=None, deepcenter_bundle=None):
    _assoc_state["dataset"], _assoc_state["sidecar"] = dataset, None
    if DET_ON and dataset is not None:
        try:
            _det_rewrite(dataset, nodes_by_id)
        except Exception as exc:
            ASSOC_REPORT["fallbacks"].setdefault(dataset, []).append("det: " + repr(exc)[:500])
    try:
        return ASSOC_ORIGINAL_FILTER(nodes_by_id, raw_edges, dataset=dataset, deepcenter_bundle=deepcenter_bundle)
    finally:
        _assoc_state["dataset"], _assoc_state["sidecar"] = None, None
        (WORKING_DIR / "assoc_head_report.json").write_text(json.dumps(ASSOC_REPORT, indent=2))


filter_output_graph = _assoc_filter
motion_relink_edges = _assoc_relink
print(f"ASSOC: association head {'on, bonus ' + str(ASSOC_BONUS) if ASSOC_ON else 'off'}; admission head {'on' if DET_ON else 'off'}", flush=True)
'''


def embedded_sources() -> list[list[str]]:
    out = []
    for name in EMBEDDED:
        data = (ROOT / name).read_bytes()
        out.append([name, hashlib.sha256(data).hexdigest(), base64.b64encode(data).decode("ascii")])
    return out


def fill(template: str, tokens: dict[str, str], label: str) -> str:
    for token, value in tokens.items():
        if template.count(token) != 1:
            raise SystemExit(f"{label}: template token {token} expected once, found {template.count(token)}")
        template = template.replace(token, value)
    return template


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--assoc-head", type=Path)
    parser.add_argument("--assoc-dataset")
    parser.add_argument("--det-head", type=Path)
    parser.add_argument("--det-dataset")
    parser.add_argument("--coordhead", type=Path)
    parser.add_argument("--coordhead-dataset")
    parser.add_argument("--slug", help="kernel slug (default derived from the datasets)")
    parser.add_argument("--owner", default=OWNER, help="Kaggle account that owns the kernel (a teammate's account "
                        "when ours is out of GPU quota; our head datasets must then be shared with it)")
    args = parser.parse_args(argv)
    owner = args.owner
    for head, ds, name in ((args.assoc_head, args.assoc_dataset, "assoc"), (args.det_head, args.det_dataset, "det"),
                           (args.coordhead, args.coordhead_dataset, "coordhead")):
        if (head is None) != (ds is None):
            raise SystemExit(f"--{name} head and dataset go together")
    if not (args.assoc_head or args.det_head):
        raise SystemExit("need --assoc-head and/or --det-head")
    for ds in filter(None, (args.assoc_dataset, args.det_dataset, args.coordhead_dataset)):
        if ds.split("/")[0] not in (OWNER, owner):
            raise SystemExit(f"{ds}: must be one of ours ({OWNER}/... or {owner}/...)")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest() if p else ""
    parts = [d.split("/")[1].removeprefix("biohub-") for d in (args.assoc_dataset, args.det_dataset, args.coordhead_dataset) if d]
    slug = args.slug or f"biohub-0953-{'-'.join(parts)}"
    target = ROOT / f"{slug}.ipynb"
    stage_dir = ROOT / "kaggle_push" / slug.removeprefix("biohub-")

    raw = BASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA256:
        raise SystemExit(f"{BASE.name} changed since it was pinned")
    nb = copy.deepcopy(json.loads(raw.decode("utf-8")))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for cell in code:
        cell["outputs"], cell["execution_count"] = [], None
    c4 = "".join(code[4]["source"])
    c5 = "".join(code[5]["source"])
    if c4.count(C4_LAUNCH_OLD) != 1 or c5.count(C5_RUN_OLD) != 1:
        raise SystemExit("Guard failed -- cell 4 launch / cell 5 write_test_submission anchors")
    hooks = fill(CELL4_HOOKS, {"__SCRIPT_PATCHES__": json.dumps(cap2.SCRIPT_PATCHES),
                               "__EDGE_MIN__": repr(cap2.CAP2_EDGE_MIN)}, "cell 4 hooks")
    c4 = c4.replace(C4_LAUNCH_OLD, hooks + C4_LAUNCH_OLD)
    if args.coordhead:
        head_sha = hashlib.sha256(args.coordhead.read_bytes()).hexdigest()
        ds_slug = args.coordhead_dataset.split("/")[1]
        if c4.count(coordhead.C4_OLD) != 1:
            raise SystemExit("Guard failed -- public head line")
        c4 = c4.replace(coordhead.C4_OLD, (
            f"_myhead = sorted(Path('/kaggle/input').rglob('{ds_slug}/{args.coordhead.name}'))\n"
            f"if len(_myhead) == 1:\n"
            f"    import hashlib as _head_hashlib\n"
            f"    if _head_hashlib.sha256(_myhead[0].read_bytes()).hexdigest() != '{head_sha}':\n"
            f"        raise RuntimeError('coordinate head sha256 mismatch')\n"))
    wrap = fill(CELL5_WRAP, {"__EMBEDDED__": json.dumps(embedded_sources()),
                             "__ASSOC_ON__": repr(bool(args.assoc_head)), "__DET_ON__": repr(bool(args.det_head)),
                             "__ASSOC_DATASET_SLUG__": args.assoc_dataset.split("/")[1] if args.assoc_dataset else "",
                             "__ASSOC_HEAD_NAME__": args.assoc_head.name if args.assoc_head else "",
                             "__ASSOC_HEAD_SHA__": sha(args.assoc_head),
                             "__DET_DATASET_SLUG__": args.det_dataset.split("/")[1] if args.det_dataset else "",
                             "__DET_HEAD_NAME__": args.det_head.name if args.det_head else "",
                             "__DET_HEAD_SHA__": sha(args.det_head)},
                "cell 5 wrap")
    c5 = c5.replace(C5_RUN_OLD, wrap + C5_RUN_OLD)
    code[4]["source"] = c4.splitlines(keepends=True)
    code[5]["source"] = c5.splitlines(keepends=True)
    for i, cell in enumerate(code):
        compile("".join(cell["source"]), f"<{slug} cell {i}>", "exec")

    datasets = [d for d in cap2.coordcap.DATASET_SOURCES
                if not (args.coordhead_dataset and d == coordhead.PUBLIC_HEAD_DATASET)]
    datasets += [d for d in (args.assoc_dataset, args.det_dataset, args.coordhead_dataset) if d]
    text = json.dumps(nb, indent=1) + "\n"
    metadata = {
        "id": f"{owner}/{slug}", "title": slug.replace("biohub-", "Biohub ").replace("-", " "),
        "code_file": target.name, "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": ["gpu"],
        "dataset_sources": datasets, "kernel_sources": [],
        "competition_sources": ["biohub-cell-tracking-during-development"], "model_sources": [],
        "docker_image": cap2.coordcap.DOCKER_IMAGE, "machine_shape": "NvidiaTeslaT4",
    }
    meta_text = json.dumps(metadata, indent=2) + "\n"
    target.write_text(text, encoding="utf-8")
    (target.parent / f"{slug}.kernel-metadata.json").write_text(meta_text, encoding="utf-8")
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / target.name).write_text(text, encoding="utf-8")
    (stage_dir / "kernel-metadata.json").write_text(meta_text, encoding="utf-8")
    print(f"Wrote {target.name}, staged in {stage_dir.relative_to(ROOT)}: mounts {datasets}")


if __name__ == "__main__":
    main()
