"""Our own coordinate-head dataset: detection <-> GT pairs with the frozen U-Net features.

Source: baselines/baseline-0953-v1284.ipynb (public LB 0.953; our fork of
kunaldesale2408/biohub-cell-tracking, byte-identical), code cells 0-4 verbatim except
one line (cell 2 `SLICE`), plus one capture cell.

Why
---

The 0.953's step over the 0.947 lineage is `anvithpothula/biohub-v1284-head-s075`: a
224 -> 32 -> 3 MLP that reads the primary U-Net's frozen features at each detected centre
(and its 6 neighbours) and moves the centre by at most 2 um, with the int16 rounding of
output coordinates removed. Detections live on a 1.625 um grid, so every centre carries
up to ~0.8 um of quantisation error per axis before the detector's own error, and every
distance gate downstream (relink, gap closing, divisions) reads those positions.

Its author trained it on 4,136 detection<->GT pairs from 20 train films and notes that a
4-film version was WORSE: "the null there was volume, not concept". The train set holds
131k annotated GT nodes (6bba 111k, 44b6 20k) and the Zebrahub crops ~670k dense ones.
This kernel produces that volume.

What it does
------------

Cells 0-4 materialise the pipeline and patch the predict script exactly as the 0.953
does (including the V1284 hook). SLICE is pinned to one test video, since the test
inference in cell 4 is not needed here. The capture cell then runs the patched predict
over train films in chunks with

    V1284_MODE=capture        refine() saves (coords, 224-d features) per frame, moves nothing
    BIOHUB_CACHE_DIR=""        no low-detection / edge dump (post-process inputs, not needed)
    BIOHUB_LOWDET_THRESHOLD=0

so the features are the ones the head sees at inference. After each chunk, each frame's
detections are matched 1:1 to that frame's GT nodes (Hungarian on micron distance, within
PAIR_RADIUS_UM). Only matched rows are kept; the raw capture is deleted:

    coordcap/pairs/<stem>.npz   features (M,224) f32 | det_grid (M,4) | gt_orig (M,4) f32 |
                                offset_um (M,3) f32 (z,y,x; GT - detection) | dist_um (M,)
    coordcap/films.csv          one row per film: embryo, frames, detections, GT, pairs, dist
    coordcap/CAPTURE_MANIFEST.json

Variants (one GPU kernel each, run concurrently):

    6bba    the 126 non-twin 6bba films
    44b6x   the 69 non-twin 44b6 films + every valid Zebrahub crop (zs05 kept for evaluation)

The four public-LB twins are excluded everywhere, so a head trained here cannot inflate
the public LB by memorising them. Nothing is submitted. A failed chunk is recorded,
never raised.

    python build_coordcap_notebook.py --variant 6bba

Never hand-edit the generated notebook; re-run this instead.
"""

from __future__ import annotations

import argparse
import ast
import copy
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "baselines" / "baseline-0953-v1284.ipynb"
BASE_SHA256 = "9cd5d1490dfdd434b21027c4e934478f9def530c6670a2a86f5480b03b5d696e"
BASE_CODE_CELLS = 5
CENSUS = ROOT / "train_gt_census.csv"
OWNER = "amosokello451"
PUBLIC_TWINS = {"44b6_0113de3b", "44b6_0b24845f", "6bba_05b6850b", "6bba_05db0fb1"}
CROPS_KERNEL = f"{OWNER}/biohub-zebrahub-crops"
DATASET_SOURCES = [
    "pilkwang/biohub-deepcenter-unet3d-center-prior-v1",
    "pilkwang/biohub-temporal-unet3d-seed314159-v1",
    "pilkwang/biohub-tracking-support-pack-50ep-v1",
    "anvithpothula/biohub-v1284-head-s075",
]
DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
)

VARIANTS = {
    "6bba": {"embryos": ["6bba"], "crops": False},
    "44b6x": {"embryos": ["44b6"], "crops": True},
}
PAIR_RADIUS_UM = 4.0      # stored; training filters tighter. Neighbouring nuclei sit ~5-8 um apart.
CHUNK_FILMS = 12          # pair + delete raw capture after every chunk: bounded disk, partial output survives
BUDGET_MIN = 630.0        # stop starting chunks past this; the kernel limit is 12 h

C2_SLICE_OLD = 'SLICE = ""\n'
C2_SLICE_NEW = 'SLICE = "0:1"  # coordcap: one test video; cell 4 test inference is not needed here\n'
# The hook the capture relies on, as the 0.953 installs it: inside the v1284 module (which
# cell 4 writes from a string literal) ...
REQUIRED_MODULE = [
    "if mode == 'capture':",
    "folder = Path(os.environ['V1284_CAPTURE']) / ds_path.stem",
    "np.savez_compressed(folder/f'{int(t):04d}.npz', coords=arr, features=x.cpu().numpy())",
]
# ... and in the cells themselves (the predict patches are string literals too, so these are
# matched against the escaped cell text).
REQUIRED = [
    "arr = _v1284_refine(ds_path, t, arr, unet_out[:, f_idx])",
    "_CACHE_DIR = os.environ.get('BIOHUB_CACHE_DIR', '').strip()",
    "_LOWDET_THRESHOLD = float(os.environ.get('BIOHUB_LOWDET_THRESHOLD', '0') or 0)",
    "def _visible_cuda_tokens(", "def _wait_for_prediction_shards(", "def _prediction_dir_for_method(",
]

CELL_CAPTURE = r'''# ---- coordcap: detection <-> GT pairs with the frozen features the V1284 head reads ----
# Generated by build_coordcap_notebook.py.
import shutil as _c_shutil
import traceback as _c_traceback

import numpy as _c_np
import tracksdata as _c_td
from scipy.optimize import linear_sum_assignment as _c_lsa

CAP_VARIANT = "__VARIANT__"
CAP_FILMS = json.loads(r"""__FILMS__""")
CAP_WITH_CROPS = __WITH_CROPS__
CAP_CROPS_KERNEL = "__CROPS_KERNEL__"
CAP_PAIR_RADIUS_UM = __PAIR_RADIUS_UM__
CAP_CHUNK = __CHUNK__
CAP_BUDGET_MIN = __BUDGET_MIN__
CAP_DEFAULT_UM = _c_np.array([1.625, 0.40625, 0.40625])
CAP_ROOT = WORKING_DIR / "coordcap"
CAP_RAW = CAP_ROOT / "raw"
CAP_PAIRS = CAP_ROOT / "pairs"
CAP_PAIRS.mkdir(parents=True, exist_ok=True)
CAP_INPUT_ROOT = Path(os.environ.get("BIOHUB_CAP_INPUT_ROOT", "/kaggle/input"))
CAP_FAILED: dict[str, str] = {}
CAP_FILM_ROWS: list[dict] = []
CAP_T0 = time.time()

_c_config = json.loads((REPO_DIR / Path(WEIGHTS_RELATIVE).parent / "config.json").read_text())
CAP_DOWNSAMPLE = _c_np.array(_c_config["downsample"], dtype=_c_np.float64)
if CAP_DOWNSAMPLE.shape != (3,):
    raise RuntimeError(f"unexpected primary downsample {_c_config['downsample']}")


# >>> helpers
def _c_voxel_um(zarr_path: Path) -> tuple[_c_np.ndarray, str]:
    """The film's level-0 voxel size from its OME-NGFF metadata, else the competition default."""
    for name in ("zarr.json", ".zattrs"):
        meta_path = Path(zarr_path) / name
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        multiscales = meta.get("multiscales") or meta.get("attributes", {}).get("ome", {}).get("multiscales") \
            or meta.get("attributes", {}).get("multiscales")
        try:
            for transform in multiscales[0]["datasets"][0]["coordinateTransformations"]:
                if transform.get("type") == "scale":
                    return _c_np.array(transform["scale"][-3:], dtype=_c_np.float64), name
        except (TypeError, KeyError, IndexError):
            pass
    return CAP_DEFAULT_UM.copy(), "default"


def _c_gt_by_frame(gt_path: Path) -> dict[int, _c_np.ndarray]:
    graph = _c_td.graph.IndexedRXGraph.from_geff(gt_path)
    graph = graph[0] if isinstance(graph, tuple) else graph
    by_t: dict[int, list] = {}
    for row in graph.node_attrs().iter_rows(named=True):
        by_t.setdefault(int(row["t"]), []).append((float(row["z"]), float(row["y"]), float(row["x"])))
    return {t: _c_np.asarray(v, dtype=_c_np.float64) for t, v in by_t.items()}


def _c_pair_film(stem: str, raw_dir: Path, gt_path: Path, voxel_um: _c_np.ndarray) -> dict:
    """1:1 Hungarian match of each frame's detections to its GT nodes, within the radius."""
    gt = _c_gt_by_frame(gt_path)
    feats, det_grid, gt_orig, offset, dist = [], [], [], [], []
    n_det = n_frames = 0
    for frame_file in sorted(raw_dir.glob("*.npz")):
        with _c_np.load(frame_file) as data:
            coords, features = data["coords"], data["features"]
        n_frames += 1
        n_det += len(coords)
        if not len(coords):
            continue
        t = int(coords[0, 0])
        truth = gt.get(t)
        if truth is None or not len(truth):
            continue
        det_orig = coords[:, 1:].astype(_c_np.float64) * CAP_DOWNSAMPLE
        delta_um = (truth[None, :, :] - det_orig[:, None, :]) * voxel_um
        cost = _c_np.linalg.norm(delta_um, axis=-1)
        big = cost.max() * 10 + 1e6
        rows, cols = _c_lsa(_c_np.where(cost <= CAP_PAIR_RADIUS_UM, cost, big))
        keep = cost[rows, cols] <= CAP_PAIR_RADIUS_UM
        rows, cols = rows[keep], cols[keep]
        feats.append(features[rows].astype(_c_np.float32))
        det_grid.append(coords[rows].astype(_c_np.int16))
        gt_orig.append(_c_np.concatenate([_c_np.full((len(cols), 1), t), truth[cols]], axis=1).astype(_c_np.float32))
        offset.append(delta_um[rows, cols].astype(_c_np.float32))
        dist.append(cost[rows, cols].astype(_c_np.float32))
    cat = lambda xs, shape, dtype: _c_np.concatenate(xs) if xs else _c_np.empty(shape, dtype)
    pairs = {
        "features": cat(feats, (0, 224), _c_np.float32), "det_grid": cat(det_grid, (0, 4), _c_np.int16),
        "gt_orig": cat(gt_orig, (0, 4), _c_np.float32), "offset_um": cat(offset, (0, 3), _c_np.float32),
        "dist_um": cat(dist, (0,), _c_np.float32),
    }
    _c_np.savez_compressed(CAP_PAIRS / f"{stem}.npz", **pairs, voxel_um=voxel_um, downsample=CAP_DOWNSAMPLE)
    n_gt = int(sum(len(v) for v in gt.values()))
    d = pairs["dist_um"]
    return {"stem": stem, "frames": n_frames, "detections": n_det, "gt_nodes": n_gt, "pairs": int(len(d)),
            "pair_rate": len(d) / n_gt if n_gt else 0.0,
            "dist_median": float(_c_np.median(d)) if len(d) else float("nan"),
            "dist_p90": float(_c_np.percentile(d, 90)) if len(d) else float("nan")}


def _c_capture_chunk(data_dir: Path, stems: list[str], tag: str) -> None:
    """The 0.953's own predict command over these films, in capture mode, two GPU shards."""
    splits_path = REPO_DIR / f"coordcap_{tag}_splits.json"
    splits_path.write_text(json.dumps([{"split": 0, "train": [], "test": list(stems)}], indent=2))
    cmd = [
        sys.executable, "scripts/predict_unet_transformer.py",
        "--data-dir", str(data_dir), "--splits", splits_path.name, "--split", "0",
        "--weights", WEIGHTS_RELATIVE, "--unet-batch-size", str(UNET_BATCH_SIZE),
        "--det-threshold", str(DET_THRESHOLD), "--ilp-edge-weight", str(ILP_EDGE_WEIGHT),
        "--ilp-appearance-weight", str(ILP_APPEARANCE_WEIGHT),
        "--ilp-disappearance-weight", str(ILP_DISAPPEARANCE_WEIGHT),
        "--ilp-division-weight", str(ILP_DIVISION_WEIGHT),
    ]
    if USE_ILP:
        cmd.append("--use-ilp")
    env = {**os.environ, "PYTHONPATH": "src", "V1284_MODE": "capture", "V1284_CAPTURE": str(CAP_RAW),
           "BIOHUB_CACHE_DIR": "", "BIOHUB_LOWDET_THRESHOLD": "0"}
    workers = min(2, _torch.cuda.device_count(), len(stems))
    methods = []
    if workers >= 2:
        tokens = _visible_cuda_tokens(workers)
        processes, commands = {}, {}
        for shard in range(workers):
            method = f"coordcap_{tag}_gpu{shard}"
            methods.append(method)
            commands[shard] = [*cmd, "--method", method, "--slice", f"{shard}::{workers}"]
            processes[shard] = subprocess.Popen(commands[shard], cwd=REPO_DIR, env={
                **env, "CUDA_VISIBLE_DEVICES": tokens[shard], "BIOHUB_GPU_SHARD": f"{shard}/{workers}"})
        _wait_for_prediction_shards(processes, commands)
    else:
        methods.append(f"coordcap_{tag}")
        subprocess.run([*cmd, "--method", methods[0]], cwd=REPO_DIR, env=env, check=True)
    for method in methods:  # the graphs themselves are not needed
        _c_shutil.rmtree(_prediction_dir_for_method(method).parent, ignore_errors=True)
# <<< helpers


def _c_stage_crops(target: Path) -> dict[str, str]:
    """{stem: embryo} for every valid crop, symlinked into a competition-layout directory."""
    owner, slug = CAP_CROPS_KERNEL.split("/")
    roots = sorted({p for p in [CAP_INPUT_ROOT / slug, CAP_INPUT_ROOT / "notebooks" / owner / slug,
                                *CAP_INPUT_ROOT.glob(f"*/{slug}"), *CAP_INPUT_ROOT.glob(f"*/*/{slug}")] if p.is_dir()})
    if len(roots) != 1:
        raise FileNotFoundError(f"{CAP_CROPS_KERNEL}: expected one mount, found {roots}")
    manifests = sorted(roots[0].rglob("CROPS_MANIFEST.json"))
    if len(manifests) != 1:
        raise FileNotFoundError(f"expected one CROPS_MANIFEST.json, found {len(manifests)}")
    crop_root = manifests[0].parent
    target.mkdir(parents=True, exist_ok=True)
    staged = {}
    for stem, crop in sorted(json.loads(manifests[0].read_text())["crops"].items()):
        pair = [crop_root / f"{stem}{suffix}" for suffix in (".zarr", ".geff")]
        if not (crop.get("validation") or {}).get("ok") or not all(p.exists() for p in pair):
            continue
        for source in pair:
            link = target / source.name
            if not link.exists():
                try:
                    link.symlink_to(source, target_is_directory=True)
                except OSError:  # no symlink privilege (Windows test runs): copy instead
                    _c_shutil.copytree(source, link)
        staged[stem] = str(crop.get("embryo", stem.split("_")[0]))
    return staged


_c_jobs: list[tuple[str, Path, list[str]]] = []  # (set, data dir, stems)
_c_train_dir = COMP_DIR / "train"
_c_films = [s for s in CAP_FILMS if (_c_train_dir / f"{s}.zarr").exists() and (_c_train_dir / f"{s}.geff").exists()]
if len(_c_films) != len(CAP_FILMS):
    CAP_FAILED["films_missing"] = str(sorted(set(CAP_FILMS) - set(_c_films)))
_c_jobs += [("comp", _c_train_dir, _c_films[i:i + CAP_CHUNK]) for i in range(0, len(_c_films), CAP_CHUNK)]
CAP_CROP_EMBRYO: dict[str, str] = {}
if CAP_WITH_CROPS:
    try:
        CAP_CROP_EMBRYO = _c_stage_crops(WORKING_DIR / "coordcap_crops")
        _c_crops = sorted(CAP_CROP_EMBRYO)
        _c_jobs += [("crops", WORKING_DIR / "coordcap_crops", _c_crops[i:i + CAP_CHUNK])
                    for i in range(0, len(_c_crops), CAP_CHUNK)]
    except Exception as _c_exc:
        CAP_FAILED["crops"] = repr(_c_exc)
print(f"COORDCAP {CAP_VARIANT}: {len(_c_films)} films + {len(CAP_CROP_EMBRYO)} crops in {len(_c_jobs)} chunks; "
      f"downsample {CAP_DOWNSAMPLE.tolist()}", flush=True)


def _c_write_outputs() -> None:
    if CAP_FILM_ROWS:
        with (CAP_ROOT / "films.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(CAP_FILM_ROWS[0]))
            writer.writeheader()
            writer.writerows(CAP_FILM_ROWS)
    (CAP_ROOT / "CAPTURE_MANIFEST.json").write_text(json.dumps({
        "generator": "build_coordcap_notebook.py", "variant": CAP_VARIANT,
        "pair_radius_um": CAP_PAIR_RADIUS_UM, "downsample": CAP_DOWNSAMPLE.tolist(),
        "det_threshold": DET_THRESHOLD, "films_planned": len(CAP_FILMS), "crops_planned": len(CAP_CROP_EMBRYO),
        "films_done": len(CAP_FILM_ROWS), "pairs": int(sum(r["pairs"] for r in CAP_FILM_ROWS)),
        "failures": CAP_FAILED, "minutes": (time.time() - CAP_T0) / 60.0,
    }, indent=2) + "\n")


for _c_index, (_c_set, _c_dir, _c_stems) in enumerate(_c_jobs):
    _c_tag = f"{_c_set}{_c_index:03d}"
    _c_elapsed = (time.time() - CAP_T0) / 60.0
    if _c_elapsed > CAP_BUDGET_MIN:
        CAP_FAILED[_c_tag] = f"skipped: budget ({_c_elapsed:.0f} of {CAP_BUDGET_MIN:.0f} min), {len(_c_stems)} films"
        continue
    _c_t = time.time()
    try:
        _c_capture_chunk(_c_dir, _c_stems, _c_tag)
    except Exception:
        CAP_FAILED[f"{_c_tag}/predict"] = _c_traceback.format_exc()[-3000:]
    for _c_stem in _c_stems:
        _c_raw = CAP_RAW / _c_stem
        try:
            if not _c_raw.exists():
                raise FileNotFoundError(f"no capture for {_c_stem}")
            _c_um, _c_um_source = _c_voxel_um(_c_dir / f"{_c_stem}.zarr")
            _c_row = _c_pair_film(_c_stem, _c_raw, _c_dir / f"{_c_stem}.geff", _c_um)
            _c_row.update({"set": _c_set, "embryo": CAP_CROP_EMBRYO.get(_c_stem, _c_stem.split("_")[0]),
                           "voxel_um": ",".join(f"{v:g}" for v in _c_um), "voxel_source": _c_um_source})
            CAP_FILM_ROWS.append(_c_row)
        except Exception:
            CAP_FAILED[f"{_c_tag}/{_c_stem}"] = _c_traceback.format_exc()[-1500:]
        _c_shutil.rmtree(_c_raw, ignore_errors=True)
    _c_write_outputs()
    _c_done = [r for r in CAP_FILM_ROWS if r["stem"] in set(_c_stems)]
    print(f"COORDCAP [{_c_tag}] {len(_c_done)}/{len(_c_stems)} films, {sum(r['pairs'] for r in _c_done)} pairs, "
          f"{(time.time() - _c_t) / 60:.1f} min; total {sum(r['pairs'] for r in CAP_FILM_ROWS)} pairs, "
          f"{(time.time() - CAP_T0) / 60:.0f} min", flush=True)

_c_write_outputs()
_c_shutil.rmtree(CAP_RAW, ignore_errors=True)
print(f"COORDCAP done: {len(CAP_FILM_ROWS)} films, {sum(r['pairs'] for r in CAP_FILM_ROWS)} pairs; "
      f"failures {sorted(CAP_FAILED) or 'none'}", flush=True)
'''


def v1284_module_source(cell4: str) -> str:
    """The v1284_coordinate_refinement.py text cell 4 writes, decoded from its string literal."""
    lines = [l for l in cell4.splitlines() if "v1284_coordinate_refinement.py').write_text(" in l]
    if len(lines) != 1:
        raise SystemExit(f"Guard failed -- expected one v1284 module write in cell 4, found {len(lines)}")
    line = lines[0]
    return ast.literal_eval(line[line.index("write_text(") + len("write_text("):line.rindex(")")])


def films(embryos: list[str]) -> list[str]:
    rows = list(csv.DictReader(CENSUS.open()))
    return sorted(r["dataset"] for r in rows if r["prefix"] in embryos and r["dataset"] not in PUBLIC_TWINS)


def names(variant: str) -> tuple[str, Path, Path]:
    slug = f"biohub-coordcap-{variant}"
    return slug, ROOT / f"{slug}.ipynb", ROOT / "kaggle_push" / f"coordcap-{variant}"


def capture_cell(variant: str) -> str:
    spec = VARIANTS[variant]
    film_list = films(spec["embryos"])
    if not film_list or any(f in PUBLIC_TWINS for f in film_list):
        raise SystemExit(f"{variant}: bad film list")
    source = CELL_CAPTURE
    for token, value in {
        "__VARIANT__": variant, "__FILMS__": json.dumps(film_list), "__WITH_CROPS__": repr(spec["crops"]),
        "__CROPS_KERNEL__": CROPS_KERNEL, "__PAIR_RADIUS_UM__": repr(PAIR_RADIUS_UM),
        "__CHUNK__": repr(CHUNK_FILMS), "__BUDGET_MIN__": repr(BUDGET_MIN),
    }.items():
        if source.count(token) != 1:
            raise SystemExit(f"template token {token} expected once, found {source.count(token)}")
        source = source.replace(token, value)
    compile(source, "<coordcap cell>", "exec")
    return source


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    variant = parser.parse_args(argv).variant
    slug, target, stage_dir = names(variant)

    raw = BASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA256:
        raise SystemExit(f"{BASE.name} changed since it was pinned")
    base = json.loads(raw.decode("utf-8"))
    head = [copy.deepcopy(c) for c in base["cells"] if c["cell_type"] == "code"][:BASE_CODE_CELLS]
    for cell in head:
        cell["outputs"], cell["execution_count"] = [], None
    c2 = "".join(head[2]["source"])
    if c2.count(C2_SLICE_OLD) != 1:
        raise SystemExit(f"cell 2 SLICE anchor expected once, found {c2.count(C2_SLICE_OLD)}")
    head[2]["source"] = c2.replace(C2_SLICE_OLD, C2_SLICE_NEW).splitlines(keepends=True)
    whole = "\n".join("".join(c["source"]) for c in head)
    for needle in REQUIRED:
        if needle not in whole:
            raise SystemExit(f"Guard failed -- cells 0-4 lack {needle!r}")
    module = v1284_module_source("".join(head[4]["source"]))
    for needle in REQUIRED_MODULE:
        if needle not in module:
            raise SystemExit(f"Guard failed -- the v1284 module lacks {needle!r}")

    intro = (f"# Biohub coordcap {variant} -- our own coordinate-head training pairs\n\n"
             "Generated by `build_coordcap_notebook.py`; do not edit by hand. See its docstring.\n")
    notebook = {
        "cells": [{"cell_type": "markdown", "metadata": {}, "source": intro.splitlines(keepends=True)},
                  *head, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                          "source": capture_cell(variant).splitlines(keepends=True)}],
        "metadata": base.get("metadata", {}), "nbformat": base.get("nbformat", 4),
        "nbformat_minor": base.get("nbformat_minor", 4),
    }
    text = json.dumps(notebook, indent=1) + "\n"
    metadata = {
        "id": f"{OWNER}/{slug}", "title": f"Biohub coordcap {variant}", "code_file": target.name,
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": ["gpu"],
        "dataset_sources": DATASET_SOURCES,
        "kernel_sources": [CROPS_KERNEL] if VARIANTS[variant]["crops"] else [],
        "competition_sources": ["biohub-cell-tracking-during-development"], "model_sources": [],
        "docker_image": DOCKER_IMAGE, "machine_shape": "NvidiaTeslaT4",
    }
    meta_text = json.dumps(metadata, indent=2) + "\n"
    target.write_text(text, encoding="utf-8")
    (target.parent / f"{slug}.kernel-metadata.json").write_text(meta_text, encoding="utf-8")
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / target.name).write_text(text, encoding="utf-8")
    (stage_dir / "kernel-metadata.json").write_text(meta_text, encoding="utf-8")
    print(f"Wrote {target.name}, staged in {stage_dir.relative_to(ROOT)}: "
          f"{len(films(VARIANTS[variant]['embryos']))} films, crops={VARIANTS[variant]['crops']}")


if __name__ == "__main__":
    main()
