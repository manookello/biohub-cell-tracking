"""Tests for division_node_features.py and build_divdump_notebook.py.

The dump kernel runs for hours before anything reaches disk, so everything that
can fail without Kaggle is exercised here:

1. Node image features on synthetic frames: a bright blob reads as bright,
   contrasted and compact; border nodes do not crash; empty input is shaped.
2. The build: every patch lands once, the embedded feature module is the file on
   disk, the scoring cells are untouched, and the notebook passes the structural
   lint every generated notebook must pass.
3. The inserted dump cell, executed for real against a fake notebook namespace:
   it must pickle exactly what the stage was handed, record the stage's additions,
   return the stage's own result unchanged, dump each film once, and skip films
   that are not validator films.

    python test_divdump_notebook.py
"""

from __future__ import annotations

import gzip
import json
import os
import pickle
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import build_divdump_notebook as builder
import division_node_features as dnf
import test_notebooks

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> bool:
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label} {detail}")
        failures.append(label)
    return bool(condition)


def blob_frame(shape=(9, 64, 64), centre=(4, 30, 30), sigma_yx=2.0, amplitude=900.0, background=100.0):
    rng = np.random.default_rng(0)
    z, y, x = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]]
    blob = amplitude * np.exp(-(((y - centre[1]) ** 2 + (x - centre[2]) ** 2) / (2 * sigma_yx ** 2)
                                + ((z - centre[0]) ** 2) / 2.0))
    return (background + blob + rng.normal(0, 5, shape)).clip(0).astype(np.uint16)


def test_node_features() -> None:
    print("\nnode image features")
    frame = blob_frame()
    feats = dnf.node_image_features(frame, np.array([[4, 30, 30], [4, 10, 50], [0, 0, 0], [8, 63, 63]]))
    names = list(dnf.NODE_IMAGE_FEATURES)
    col = {name: i for i, name in enumerate(names)}
    check("shape (4, n_features) float32", feats.shape == (4, len(names)) and feats.dtype == np.float32)
    check("all finite, borders included", bool(np.isfinite(feats).all()))
    check("blob core brighter than background node", feats[0, col["img_core"]] > feats[1, col["img_core"]] + 0.5)
    check("blob has positive contrast", feats[0, col["img_contrast"]] > 0.5)
    check("background has ~zero contrast", abs(feats[1, col["img_contrast"]]) < 0.2)
    check("blob size proxy is compact but non-empty", 0.0 < feats[0, col["img_blob_frac"]] < 0.6)

    wide = dnf.node_image_features(blob_frame(sigma_yx=4.0), np.array([[4, 30, 30]]))
    check("a wider blob has a larger size proxy",
          wide[0, col["img_blob_frac"]] > feats[0, col["img_blob_frac"]])
    check("brightness-invariant: 2x intensity gives the same normalised core",
          np.allclose(dnf.node_image_features((frame.astype(np.float32) * 2), np.array([[4, 30, 30]]))[0],
                      feats[0], atol=1e-4))
    empty = dnf.node_image_features(frame, np.zeros((0, 3)))
    check("empty input returns (0, n_features)", empty.shape == (0, len(names)))


def test_build() -> None:
    print("\nbuild")
    builder.main()
    nb = json.loads(builder.TARGET.read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    check("14 code cells (12 + dump + final)", len(code) == 14, f"got {len(code)}")
    dump = next(c for c in code if "_dd_safe_div_wrapper" in c and "DIVDUMP_ORIGINAL_SAFE_DIV =" in c)
    sha = dnf_sha = __import__("hashlib").sha256(builder.FEATURES.read_bytes()).hexdigest()
    check("embedded feature module sha matches the file", f'DIVDUMP_FEATURES_SHA256 = "{sha}"' in dump)
    staged = builder.STAGE_DIR / builder.TARGET.name
    check("staged copy matches", staged.exists() and staged.read_bytes() == builder.TARGET.read_bytes())
    before = len(test_notebooks.failures)
    test_notebooks.test_cells(builder.TARGET)
    check("structural lint passes", len(test_notebooks.failures) == before,
          f"{test_notebooks.failures[before:]}")
    return dump


def test_dump_cell(dump_source: str) -> None:
    print("\ndump cell executed against a fake notebook namespace")
    with tempfile.TemporaryDirectory() as raw:
        work = Path(raw)
        frame = blob_frame(shape=(9, 64, 64))
        calls: list[tuple] = []

        def stock_stage(nodes_by_id, edges, stats, dataset=None, deepcenter_bundle=None,
                        frame_cache=None, deepcenter_cache=None):
            calls.append((dataset, len(edges)))
            return [*edges, {"source_id": 1, "target_id": 3, "edge_prob": None,
                             "distance_um": 4.2, "safe_division": 1}]

        def read_test_frame(dataset, t, cache):
            return frame

        ns = {
            "__name__": "notebook",
            "os": os, "time": time, "json": json, "Path": Path,
            "WORKING_DIR": work,
            "DIVDUMP_T0": time.time(),
            "val_stems": ["44b6_film"],
            "read_test_frame": read_test_frame,
            "add_safe_divisions_postlink": stock_stage,
        }
        exec(compile(dump_source, "<dump cell>", "exec"), ns)
        wrapper = ns["add_safe_divisions_postlink"]
        check("global rebound to the wrapper", wrapper is not stock_stage and wrapper.__name__ == "_dd_safe_div_wrapper")

        nodes = {
            1: {"node_id": 1, "t": 0, "z": 4.0, "y": 30.0, "x": 30.0},
            2: {"node_id": 2, "t": 1, "z": 4.0, "y": 31.0, "x": 30.0},
            3: {"node_id": 3, "t": 1, "z": 4.0, "y": 29.0, "x": 36.0, "gap_synthetic": 1},
        }
        edges = [{"source_id": 1, "target_id": 2, "edge_prob": 0.9, "distance_um": 0.4}]
        stats: dict = {}
        out = wrapper(nodes, edges, stats, dataset="44b6_film", deepcenter_bundle=None,
                      frame_cache={}, deepcenter_cache={})
        check("returns the stock stage's result", len(out) == 2 and out[1]["target_id"] == 3)

        root = work / "divdump"
        with gzip.open(root / "pre" / "44b6_film.pkl.gz", "rb") as fh:
            pre = pickle.load(fh)
        check("pre snapshot is exactly the input", pre == {"nodes_by_id": nodes, "edges": edges})
        with gzip.open(root / "pre" / "44b6_film.added.pkl.gz", "rb") as fh:
            added = pickle.load(fh)
        check("added edges recorded", added == [out[1]])
        with np.load(root / "node_features" / "44b6_film.npz") as npz:
            check("node features for every node", sorted(npz["node_ids"].tolist()) == [1, 2, 3]
                  and npz["features"].shape == (3, len(dnf.NODE_IMAGE_FEATURES)))

        wrapper(nodes, edges, stats, dataset="44b6_film")
        check("a film is dumped once (the stage still runs on the second call)",
              len(calls) == 2 and len(ns["DIVDUMP_INDEX"]["films"]) == 1)
        wrapper(nodes, edges, stats, dataset="test_film")
        check("non-validator films pass straight through",
              not (root / "pre" / "test_film.pkl.gz").exists() and len(calls) == 3)

        ns["_dd_save_final"]("44b6_film", "base", nodes, out, {"safe_divisions_added": 1}, {"div_tp": 0})
        ns["_dd_save_final"]("44b6_film", "other", nodes, out, {}, {})
        with gzip.open(root / "final" / "44b6_film.pkl.gz", "rb") as fh:
            final = pickle.load(fh)
        check("final graph saved for the base config only",
              final["edges"] == out and final["row"] == {"div_tp": 0})


def main() -> int:
    test_node_features()
    dump = test_build()
    test_dump_cell(dump)
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all divdump checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
