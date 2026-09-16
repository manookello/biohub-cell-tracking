"""Tests for build_hoctmeasure_notebook.py.

HOCT's wheels and the Kaggle mounts do not exist here, so:

1. The build: base cells 0-3 verbatim, embedded files byte-identical, the HOCT source is the
   pinned public cell up to its entry point with only the device line changed, the kernel
   mounts what HOCT and the dump need, and the structural lint passes.
2. The sliced HOCT source, executed: `_hv_apply_veto` keeps division edges in mode 1 and
   vetoes them in mode 2; `_hv_rasterize_spheres` paints one label per node; `_hv_snap_to_nodes`
   maps HOCT centroids back one-to-one.
3. The notebook's own cells (4-7), executed against the synthetic two-embryo dump:
   - as they are, locally HOCT fails to load: nothing is measured, nothing raises, and the
     failure is recorded in STATE.json;
   - with HOCT replaced by a stand-in that proposes every pipeline edge: every film is
     measured, films.jsonl and SUMMARY.json are written, and the delta is exactly zero.

    python test_hoctmeasure_notebook.py
"""

from __future__ import annotations

import base64
import json
import os
import re
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

import build_hoctmeasure_notebook as builder
import eval_division_holdout as ev
import test_notebooks
import test_train_division_ranker as multi

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> bool:
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label} {detail}")
        failures.append(label)
    return bool(condition)


def ensure_torch_stub() -> None:
    try:
        import torch  # noqa: F401
    except Exception:
        stub = types.ModuleType("torch")
        stub.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
        sys.modules["torch"] = stub


def test_build() -> list[str]:
    print("\nbuild")
    builder.main()
    nb = json.loads(builder.TARGET.read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    base = json.loads(builder.BASE.read_text(encoding="utf-8"))
    base_code = ["".join(c["source"]) for c in base["cells"] if c["cell_type"] == "code"]
    check("8 code cells: base 0-3 + setup, HOCT, run, summary", len(code) == 8, f"{len(code)}")
    check("cells 0-3 verbatim", code[:4] == base_code[:4])
    payload = json.loads(code[4].split('HM_EMBEDDED = json.loads(r"""', 1)[1].split('""")', 1)[0])
    check("embedded files are the files on disk",
          all(base64.b64decode(payload[n]["b64"]) == p.read_bytes() for n, p in builder.EMBEDDED.items()))
    hoct = base64.b64decode(re.search(r'_hm_hoct_src = _hm_base64\.b64decode\("([A-Za-z0-9+/=]+)"\)', code[5]).group(1)).decode()
    public = json.loads(builder.PUBLIC.read_text(encoding="utf-8"))
    cell6 = ["".join(c["source"]) for c in public["cells"] if c["cell_type"] == "code"][builder.PUBLIC_CELL]
    expected = cell6[:cell6.index(builder.ENTRY_ANCHOR)].replace(builder.DEVICE_OLD, builder.DEVICE_NEW)
    check("HOCT source = public cell up to its entry point, device line only", hoct == expected
          and hoct.count(builder.DEVICE_NEW) == 1 and builder.DEVICE_OLD not in hoct and builder.ENTRY_ANCHOR not in hoct)
    meta = json.loads((builder.STAGE_DIR / "kernel-metadata.json").read_text())
    check("CPU kernel, internet off, HOCT datasets + divdump + competition mounted",
          meta["enable_gpu"] is False and meta["enable_internet"] is False
          and {"musculer/biohub-hoct-general-v0-official", "sjlee101/biohub-hoct-020-wheels"} <= set(meta["dataset_sources"])
          and meta["kernel_sources"] == [builder.DUMP_KERNEL] and meta["competition_sources"])
    before = len(test_notebooks.failures)
    test_notebooks.test_cells(builder.TARGET)
    check("structural lint passes", len(test_notebooks.failures) == before, f"{test_notebooks.failures[before:]}")
    return code, hoct


def test_hoct_functions(hoct: str) -> None:
    print("\nsliced HOCT functions, executed")
    os.environ["BIOHUB_HOCT_VETO"] = "0"
    hv = {"__name__": "hoct_veto", "json": json, "TEST_DIR": Path("."), "read_test_frame": None, "HM_DEVICE": "cpu"}
    exec(compile(hoct, "hoct_veto_cell.py", "exec"), hv)
    edges = [{"source_id": 1, "target_id": 2}, {"source_id": 1, "target_id": 3}, {"source_id": 2, "target_id": 4}]
    kept1, c1 = hv["_hv_apply_veto"](edges, {(2, 4)}, 1)
    kept2, c2 = hv["_hv_apply_veto"](edges, {(2, 4)}, 2)
    check("mode 1 keeps both division edges", len(kept1) == 3 and c1["removed"] == 0)
    check("mode 2 vetoes division edges HOCT did not propose", kept2 == [edges[2]] and c2["divisions_after"] == 0)
    det = np.array([[0, 10.0, 40.0, 40.0], [0, 10.0, 40.0, 80.0], [1, 10.0, 41.0, 40.0]])
    labels = hv["_hv_rasterize_spheres"](det, (2, 20, 120, 120))
    check("one label per node per frame", sorted(np.unique(labels[0]).tolist()) == [0, 1, 2]
          and sorted(np.unique(labels[1]).tolist()) == [0, 1])
    check("a label sits on its node", labels[0, 10, 40, 80] == 2 and labels[1, 10, 41, 40] == 1)
    snap = hv["_hv_snap_to_nodes"](np.array([0, 0, 1]), np.array([[10.2, 40.3, 79.6], [10.0, 40.0, 40.1], [10.0, 41.0, 40.0]]), det)
    check("HOCT centroids snap back one-to-one", snap.tolist() == [1, 0, 2])


def run_cells(code: list[str], work: Path, input_root: Path, fake_hoct: bool) -> dict:
    ns = {"__name__": "__main__", "WORKING_DIR": work, "COMP_DIR": work / "comp", "REPO_DIR": work / "repo"}
    os.environ["BIOHUB_HM_INPUT_ROOT"] = str(input_root)
    try:
        exec(compile(code[4], "<setup>", "exec"), ns)
        exec(compile(code[5], "<hoct>", "exec"), ns)
        if fake_hoct:
            dump = ns["HM_DUMP"]
            ns["HM_HOCT_OK"] = True
            ns["hm_hoct_pairs"] = lambda stem, nodes: {(int(e["source_id"]), int(e["target_id"])) for e in dump.final(stem)["edges"]}
        exec(compile(code[6], "<run>", "exec"), ns)
        exec(compile(code[7], "<summary>", "exec"), ns)
    finally:
        os.environ.pop("BIOHUB_HM_INPUT_ROOT", None)
    return ns


def fake_images(work: Path, stems: list[str], subdir: str = "comp/train") -> Path:
    """The setup cell refuses to run when a dumped film has no .zarr; give it empty ones."""
    root = work.joinpath(*subdir.split("/"))
    root.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        (root / f"{stem}.zarr").mkdir(exist_ok=True)
    return root


def test_cells(code: list[str]) -> None:
    ns_eval = ev.pipeline_namespace(multi.synth.CONSTANTS)
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        dump = tmp / "input" / "notebooks" / "amosokello451" / "biohub-divdump" / "divdump"
        multi.write_multi_dump(dump, ns_eval)

        print("\nnotebook cells, HOCT unavailable (as on this machine)")
        (tmp / "w1").mkdir()
        fake_images(tmp / "w1", multi.STEMS)
        try:
            ns = run_cells(code, tmp / "w1", tmp / "input", fake_hoct=False)
            raised = None
        except Exception as exc:
            raised, ns = exc, {}
        check("cells finish without raising", raised is None, f"{raised!r}")
        state = json.loads((tmp / "w1" / "hoctmeasure" / "STATE.json").read_text())
        check("HOCT load failure recorded", "hoct_load" in state["failures"] and state["hoct_loaded"] is False)
        check("no film measured", not (tmp / "w1" / "hoctmeasure" / "films.jsonl").exists())
        check("scaffolding removed from the output", not (tmp / "w1" / "hoctmeasure_src").exists())

        print("\nnotebook cells, HOCT stand-in proposing every pipeline edge")
        (tmp / "w2").mkdir()
        fake_images(tmp / "w2", multi.STEMS)
        ns = run_cells(code, tmp / "w2", tmp / "input", fake_hoct=True)
        out = tmp / "w2" / "hoctmeasure"
        films = [json.loads(line) for line in (out / "films.jsonl").read_text().splitlines()]
        check("every dumped film measured", len(films) == len(multi.STEMS) and all(f["status"] == "ok" for f in films))
        check("every base re-score equals the kernel's row", all(f["base_matches_kernel"] for f in films))
        summary = json.loads((out / "SUMMARY.json").read_text())
        check("summary: both embryos, zero delta in both modes",
              summary["groups"]["44b6"]["films"] == 3 and summary["groups"]["6bba"]["films"] == 3
              and all(summary["groups"]["all"][f"mode{m}"]["delta_proxy"] == 0.0 for m in (1, 2)))
        check("state records the order and elapsed time", len(json.loads((out / "STATE.json").read_text())["order"]) == len(multi.STEMS)
              and "elapsed_h" in json.loads((out / "STATE.json").read_text()))


def test_crops_build() -> None:
    """--crops: the same measurement on the external crop dump, with frames from the crops kernel."""
    print("\ncrops build and run (EXTERNAL = True)")
    builder.EXTERNAL = True
    try:
        builder.main()
        code = ["".join(c["source"]) for c in json.loads(builder.TARGET.read_text(encoding="utf-8"))["cells"]
                if c["cell_type"] == "code"]
        meta = json.loads((builder.STAGE_DIR / "kernel-metadata.json").read_text())
        check("crops kernel: own slug, crop dump and crop images mounted",
              meta["id"].endswith("/biohub-hoctmeasure-crops")
              and meta["kernel_sources"] == [builder.CROPS_DUMP_KERNEL, builder.CROPS_IMAGE_KERNEL],
              f"{meta['id']} {meta['kernel_sources']}")
        check("setup selects the external dump", "HM_COMPETITION_DUMP = False" in code[4]
              and "CROPS_MANIFEST.json" in code[4])
        ns_eval = ev.pipeline_namespace(multi.synth.CONSTANTS)
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            root = tmp / "input" / "notebooks" / "amosokello451"
            multi.write_multi_dump(root / "biohub-divdump-crops" / "divdump", ns_eval, multi.CROP_STEMS)
            dense = root / "biohub-zebrahub-crops" / "zebrahub_dense"
            dense.mkdir(parents=True)
            (dense / "CROPS_MANIFEST.json").write_text(json.dumps({"crops": {}}))
            for stem in multi.CROP_STEMS:
                (dense / f"{stem}.zarr").mkdir()
            (tmp / "w").mkdir()
            ns = run_cells(code, tmp / "w", tmp / "input", fake_hoct=True)
            check("frames resolved to the crops kernel output", ns["HM_TRAIN_DIR"] == dense, f"{ns['HM_TRAIN_DIR']}")
            summary = json.loads((tmp / "w" / "hoctmeasure" / "SUMMARY.json").read_text())
            check("external embryos grouped, all crops measured",
                  set(summary["groups"]) == {"zs03", "zs04", "all"} and summary["groups"]["all"]["films"] == len(multi.CROP_STEMS),
                  f"{sorted(summary['groups'])}")
    finally:
        builder.EXTERNAL = False
        builder.main()  # leave the competition kernel staged, as pushed
    meta = json.loads((builder.STAGE_DIR / "kernel-metadata.json").read_text())
    check("competition kernel restored as the staged default",
          meta["id"].endswith("/biohub-hoctmeasure") and meta["kernel_sources"] == [builder.DUMP_KERNEL])


def main() -> int:
    ensure_torch_stub()
    code, hoct = test_build()
    test_hoct_functions(hoct)
    test_cells(code)
    test_crops_build()
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all hoctmeasure notebook checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
