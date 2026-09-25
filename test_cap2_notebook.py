"""Tests for build_cap2_notebook.py.

1. Build: both variants; cells 0/7/10 patched exactly as intended and every other baseline
   cell verbatim; the sidecar cell sits after the test run (cell 4) and before the
   validator's predict, the wrap cell after the post-process definitions (cell 5) and
   before scoring; structural lint passes; film lists are twin-free.
2. The capture patches applied to the REAL 0.953-patched predict script and v1284 module
   (fetched from a coordcap run into references/cap2_probe): every anchor hits once and
   both files compile.
3. The patched module, executed: refine() in the production 'candidate' mode with the
   public head writes a per-frame detection sidecar (coords, refined, 224-d f16 features)
   and still returns the refined coordinates.
4. The wrap cell, executed with stubs: sidecars consolidate into one npz per film, the raw
   graph / every relink call / the final graph are dumped, a raising post-process is
   recorded and passed through, a film past the budget is skipped.
5. The staging code, executed: capture films and the chosen crop embryos are staged,
   nothing else.

    python test_cap2_notebook.py
"""

from __future__ import annotations

import copy
import gzip
import json
import os
import pickle
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import build_cap2_notebook as builder
import test_notebooks

failures: list[str] = []
PROBE = builder.ROOT / "references" / "cap2_probe" / "tracking_repo" / "scripts"


def check(label: str, condition: bool, detail: str = "") -> bool:
    print(f"  {'PASS' if condition else 'FAIL'}  {label} {'' if condition else detail}")
    if not condition:
        failures.append(label)
    return bool(condition)


def code_cells(path: Path) -> list[str]:
    return ["".join(c["source"]) for c in json.loads(path.read_text(encoding="utf-8"))["cells"]
            if c["cell_type"] == "code"]


def test_build() -> None:
    print("\nbuild")
    base = code_cells(builder.BASE)
    for variant in builder.VARIANTS:
        builder.main(["--variant", variant])
        slug, target, stage = builder.names(variant)
        code = code_cells(target)
        check(f"{variant}: 16 code cells (13 baseline + sidecar + wrap + final)", len(code) == 16, f"{len(code)}")
        mapped = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 6, 6: 7, 7: 8, 8: 9, 9: 11, 10: 12, 11: 13, 12: 14}
        verbatim = [b for b, n in mapped.items() if b not in (0, 7, 10) and code[n] != base[b]]
        check(f"{variant}: every unpatched baseline cell verbatim", not verbatim, f"{verbatim}")
        check(f"{variant}: cell 0 enables the validator", 'os.environ["BIOHUB_VALIDATOR_ENABLE"] = "1"' in code[0])
        check(f"{variant}: sidecar after the test predict, before the validator predict",
              code[5].startswith("# ---- cap2: predictor sidecars") and "predict_unet_transformer.py" in code[4]
              and "val_stems" in code[8] and "CAP2_SET" in code[8])
        check(f"{variant}: wrap after the post-process defs, before scoring",
              "def filter_output_graph(" in code[6] and code[10].startswith("# ---- cap2: snapshot")
              and "def score_validator_config(" in code[11])
        check(f"{variant}: sweep emptied", "PP_CANDIDATES: dict[str, dict] = {}" in code[12])
        before = len(test_notebooks.failures)
        test_notebooks.test_cells(target)
        check(f"{variant}: structural lint passes", len(test_notebooks.failures) == before)
        films = builder.films(variant)
        check(f"{variant}: film list twin-free and sized", not set(films) & builder.PUBLIC_TWINS
              and len(films) == {"a": 63, "b": 69}[variant], f"{len(films)}")


def patched_probe() -> dict[str, str]:
    texts = {"predict": (PROBE / "predict_unet_transformer.py").read_text(encoding="utf-8"),
             "module": (PROBE / "v1284_coordinate_refinement.py").read_text(encoding="utf-8")}
    for target, label, old, new in builder.SCRIPT_PATCHES:
        count = texts[target].count(old)
        check(f"real {target}: '{label}' anchor hits once", count == 1, f"{count}")
        texts[target] = texts[target].replace(old, new)
    for target, text in texts.items():
        try:
            compile(text, target, "exec")
            check(f"real {target}: compiles after patching", True)
        except SyntaxError as exc:
            check(f"real {target}: compiles after patching", False, repr(exc))
    return texts


def test_module_executed(module_text: str) -> None:
    print("\npatched v1284 module, executed in candidate mode")
    import torch

    ns: dict = {"__name__": "v1284_cap2_under_test"}
    exec(compile(module_text, "v1284_coordinate_refinement.py", "exec"), ns)
    with tempfile.TemporaryDirectory() as raw:
        os.environ.update({"V1284_MODE": "candidate", "V1284_HEAD": str(builder.ROOT / "references/v1284/v1284_head.pt"),
                           "CAP2_SIDECAR": raw})
        try:
            with torch.no_grad():
                arr = np.array([[5, 2, 5, 5], [5, 3, 10, 12]], dtype=np.int16)
                out = ns["refine"](Path("/x/6bba_film.zarr"), 5, arr, torch.randn(1, 32, 6, 20, 20))
        finally:
            for key in ("V1284_MODE", "V1284_HEAD", "CAP2_SIDECAR"):
                os.environ.pop(key)
        with np.load(Path(raw) / "6bba_film" / "det_0005.npz") as saved:
            coords, refined, feats = saved["coords"], saved["refined"], saved["features"]
        check("sidecar holds pre-refine coords, refined coords and 224-d f16 features",
              np.array_equal(coords, arr) and np.allclose(refined, out) and feats.shape == (2, 224)
              and feats.dtype == np.float16)
        check("refine() still moves the detections (production behaviour kept)", not np.allclose(out, arr))


def wrap_namespace(tmp: Path, films: list[str], filter_impl, t0: float) -> dict:
    nb_code = code_cells(builder.names("a")[1])
    wrap = nb_code[10]
    raw = tmp / "sidecar_raw"
    ns = {
        "os": os, "time": time, "json": json, "np": np, "Path": Path,
        "_cap2_shutil": __import__("shutil"), "CAP2_ROOT": tmp / "cap2", "CAP2_SIDECAR_RAW": raw,
        "MOTION_RELINK_TIGHT_UM": 5.5, "_private_thing": object(),
        "CAP2_SET": set(films), "CAP2_STAGE_FAILED": {},
        "filter_output_graph": filter_impl,
        "motion_relink_edges": lambda nodes, stats, probs: [{"source_id": 1, "target_id": 2, "edge_prob": None}],
    }
    for sub in ("sidecar", "cache", "graphs"):
        (tmp / "cap2" / sub).mkdir(parents=True, exist_ok=True)
    os.environ["BIOHUB_KERNEL_START_TS"] = str(t0)
    os.environ["BIOHUB_CACHE_DIR"] = str(tmp / "edge_cache")
    try:
        exec(compile(wrap, "<wrap cell>", "exec"), ns)
    finally:
        os.environ.pop("BIOHUB_KERNEL_START_TS")
    return ns


def fake_sidecar(raw: Path, stem: str) -> None:
    d = raw / stem
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for t in (0, 1):
        np.savez(d / f"det_{t:04d}.npz", coords=np.array([[t, 1, 2, 3]], np.int16),
                 refined=np.array([[t, 1.1, 2.0, 3.2]], np.float32),
                 features=rng.standard_normal((1, 224)).astype(np.float16))
        np.savez(d / f"low_{t:04d}.npz", coords=np.array([[t, 1, 2, 3], [t, 4, 5, 6]], np.int16),
                 score=np.array([0.99, 0.4], np.float32), features=rng.standard_normal((2, 224)).astype(np.float16))
    np.savez_compressed(d / "edges.npz", coords=np.zeros((2, 4), np.float32), cand_src=np.array([0], np.int32),
                        cand_tgt=np.array([1], np.int32), cand_prob=np.array([0.7], np.float32),
                        admitted=np.zeros((1, 4)))


def test_wrap_executed() -> None:
    print("\nwrap cell, executed")
    with tempfile.TemporaryDirectory() as raw_dir:
        tmp = Path(raw_dir)
        films = ["6bba_ok", "6bba_boom", "6bba_late"]
        for stem in films:
            fake_sidecar(tmp / "sidecar_raw", stem)
        (tmp / "edge_cache").mkdir()
        np.savez(tmp / "edge_cache" / "6bba_ok.npz", coords=np.zeros((1, 4)))
        calls = []

        def original_filter(nodes_by_id, raw_edges, dataset=None, deepcenter_bundle=None):
            calls.append(dataset)
            if dataset == "6bba_boom":
                raise ValueError("post-process exploded")
            relinked = ns["motion_relink_edges"](nodes_by_id, {}, {(1, 2): 0.9})
            raw_edges[0]["distance_um"] = 1.0  # the real filter mutates its input edges
            return nodes_by_id, relinked, {"safe_divisions_added": 0, "motion_relink_edges": len(relinked)}

        ns = wrap_namespace(tmp, films, original_filter, t0=time.time())
        check("relink/post-process constants recorded for the offline replay",
              ns["CAP2_INDEX"]["constants"].get("MOTION_RELINK_TIGHT_UM") == 5.5, f"{ns['CAP2_INDEX']['constants']}")
        nodes = {1: {"node_id": 1, "t": 0, "z": 1.0, "y": 2.0, "x": 3.0}, 2: {"node_id": 2, "t": 1, "z": 1.0, "y": 2.0, "x": 3.0}}
        edges = [{"source_id": 1, "target_id": 2, "edge_prob": 0.8}]
        result = ns["filter_output_graph"](copy.deepcopy(nodes), copy.deepcopy(edges), dataset="6bba_ok")
        check("the original result is returned unchanged", result[1] == [{"source_id": 1, "target_id": 2, "edge_prob": None}])
        with gzip.open(tmp / "cap2" / "graphs" / "6bba_ok.pkl.gz", "rb") as handle:
            dump = pickle.load(handle)
        check("raw input snapshotted before the filter mutated it", "distance_um" not in dump["raw"]["edges"][0])
        check("every relink call captured with its learned probabilities",
              len(dump["relink_calls"]) == 1 and dump["relink_calls"][0]["learned_edge_probs"] == {(1, 2): 0.9}
              and dump["relink_calls"][0]["nodes"][1] == (0, 1.0, 2.0, 3.0))
        with np.load(tmp / "cap2" / "sidecar" / "6bba_ok.npz") as side:
            check("sidecar consolidated: 2 detections, 4 low peaks, 1 candidate, 224-d features",
                  side["det_features"].shape == (2, 224) and side["low_coords"].shape == (4, 4)
                  and side["cand_prob"].tolist() == [np.float32(0.7)])
        check("per-frame sidecar deleted, cache copied", not (tmp / "sidecar_raw" / "6bba_ok").exists()
              and (tmp / "cap2" / "cache" / "6bba_ok.npz").exists())

        boom = ns["filter_output_graph"](copy.deepcopy(nodes), copy.deepcopy(edges), dataset="6bba_boom")
        check("a raising post-process is recorded and passed through", "6bba_boom" in ns["CAP2_INDEX"]["failed"]
              and boom[1] == [] and boom[2].get("cap2_failed") == 1)
        ns["CAP2_BUDGET_H"] = -1.0
        late = ns["filter_output_graph"](copy.deepcopy(nodes), copy.deepcopy(edges), dataset="6bba_late")
        check("past the budget: skipped, recorded, the original never called",
              ns["CAP2_INDEX"]["skipped_budget"] == ["6bba_late"] and "6bba_late" not in calls and late[1] == [])
        other = ns["filter_output_graph"](copy.deepcopy(nodes), copy.deepcopy(edges), dataset="not_a_capture_film")
        check("films outside the capture set go straight to the original", calls[-1] == "not_a_capture_film"
              and not (tmp / "cap2" / "graphs" / "not_a_capture_film.pkl.gz").exists())
    os.environ.pop("BIOHUB_CACHE_DIR", None)


def test_staging_executed() -> None:
    print("\nstaging (cell 7 head), executed")
    code = code_cells(builder.names("b")[1])[8]
    staging = code[:code.index('print(f"CAP2: staged')] + 'pass\n'
    with tempfile.TemporaryDirectory() as raw_dir:
        tmp = Path(raw_dir)
        comp = tmp / "comp"
        for stem in builder.films("b")[:2]:
            for suffix in (".zarr", ".geff"):
                (comp / "train" / f"{stem}{suffix}").mkdir(parents=True)
        crops = tmp / "input" / "notebooks" / builder.OWNER / "biohub-zebrahub-crops" / "zebrahub_dense"
        crops.mkdir(parents=True)
        manifest = {"zs05_a": {"embryo": "zs05", "validation": {"ok": True}},
                    "zs04_a": {"embryo": "zs04", "validation": {"ok": True}},
                    "zs01_a": {"embryo": "zs01", "validation": {"ok": True}},
                    "zs03_bad": {"embryo": "zs03", "validation": {"ok": False}}}
        for stem in manifest:
            (crops / f"{stem}.zarr").mkdir()
            (crops / f"{stem}.geff").mkdir()
        (crops / "CROPS_MANIFEST.json").write_text(json.dumps({"crops": manifest}))
        ns = {"json": json, "os": os, "Path": Path, "COMP_DIR": comp, "WORKING_DIR": tmp / "work"}
        os.environ["BIOHUB_CAP_INPUT_ROOT"] = str(tmp / "input")
        try:
            exec(compile(staging, "<staging>", "exec"), ns)
        finally:
            os.environ.pop("BIOHUB_CAP_INPUT_ROOT")
        staged = sorted(p.name for p in (tmp / "work" / "cap2_train").iterdir())
        films2 = builder.films("b")[:2]
        check("staged: the present capture films + zs04/zs05 valid crops only; zs01 and invalid excluded",
              set(ns["CAP2_SET"]) == set(films2) | {"zs04_a", "zs05_a"}
              and "zs01_a.zarr" not in staged and "zs03_bad.zarr" not in staged, f"{sorted(ns['CAP2_SET'])}")
        check("films missing from train/ are recorded, not staged",
              len(ns["CAP2_STAGE_FAILED"]) == len(builder.films("b")) - 2)


def main() -> int:
    test_build()
    print("\ncapture patches on the real 0.953-patched predict script / module")
    texts = patched_probe()
    test_module_executed(texts["module"])
    test_wrap_executed()
    test_staging_executed()
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all cap2 checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
