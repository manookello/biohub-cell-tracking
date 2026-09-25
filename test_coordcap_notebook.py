"""Tests for build_coordcap_notebook.py.

1. The build: cells 0-4 are the pinned 0.953 verbatim except cell 2's SLICE; the capture
   cell is last; the structural lint passes; twins are excluded; the crops kernel is
   mounted only by the 44b6x variant.
2. The capture hook, executed: the 0.953's own v1284 module, run in capture mode on a
   real tensor, writes the (coords, features) frame files the pairing reads.
3. The whole capture cell, executed against stubs of the predict subprocess (which
   writes frame files the way the hook does) and stand-in GT read through the same tracksdata calls:
   detections pair 1:1 with GT inside the radius, offsets are GT - detection in microns
   with the grid-to-voxel downsample applied, raw capture is deleted, a failing chunk
   is recorded while the others survive.

    python test_coordcap_notebook.py
"""

from __future__ import annotations

import ast
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import build_coordcap_notebook as builder
import test_notebooks

failures: list[str] = []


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
        check(f"{variant}: 6 code cells, 0/1/3/4 verbatim",
              len(code) == 6 and [code[i] for i in (0, 1, 3, 4)] == [base[i] for i in (0, 1, 3, 4)])
        check(f"{variant}: cell 2 differs only by SLICE",
              code[2] == base[2].replace(builder.C2_SLICE_OLD, builder.C2_SLICE_NEW) and code[2] != base[2])
        before = len(test_notebooks.failures)
        test_notebooks.test_cells(target)
        check(f"{variant}: structural lint passes", len(test_notebooks.failures) == before)
        films = json.loads(code[5].split('CAP_FILMS = json.loads(r"""', 1)[1].split('"""', 1)[0])
        embryo = builder.VARIANTS[variant]["embryos"][0]
        check(f"{variant}: every non-twin {embryo} film, no twin",
              all(f.startswith(embryo + "_") for f in films) and not set(films) & builder.PUBLIC_TWINS
              and len(films) == {"6bba": 126, "44b6": 69}[embryo], f"{len(films)}")
        meta = json.loads((stage / "kernel-metadata.json").read_text())
        check(f"{variant}: mounts", meta["id"] == f"{builder.OWNER}/{slug}"
              and meta["kernel_sources"] == ([builder.CROPS_KERNEL] if builder.VARIANTS[variant]["crops"] else [])
              and "anvithpothula/biohub-v1284-head-s075" in meta["dataset_sources"])


def v1284_module() -> dict:
    """The 0.953's own refinement module, extracted from cell 4 and executed."""
    c4 = code_cells(builder.BASE)[4]
    line = next(l for l in c4.splitlines() if "v1284_coordinate_refinement.py').write_text(" in l)
    source = ast.literal_eval(line[line.index("write_text(") + len("write_text("):line.rindex(")")])
    ns: dict = {"__name__": "v1284_under_test"}
    exec(compile(source, "v1284_coordinate_refinement.py", "exec"), ns)
    return ns


def test_hook() -> None:
    print("\ncapture hook (the 0.953's v1284 module), executed")
    import torch

    ns = v1284_module()
    with tempfile.TemporaryDirectory() as raw:
        os.environ["V1284_MODE"], os.environ["V1284_CAPTURE"] = "capture", raw
        try:
            feature = torch.randn(1, 32, 6, 20, 20)
            arr = np.array([[7, 2, 5, 5], [7, 3, 10, 12]], dtype=np.int16)
            out = ns["refine"](Path("/x/6bba_film.zarr"), 7, arr, feature)
        finally:
            os.environ.pop("V1284_MODE"), os.environ.pop("V1284_CAPTURE")
        with np.load(Path(raw) / "6bba_film" / "0007.npz") as saved:
            coords, features = saved["coords"], saved["features"]
        check("capture leaves coordinates untouched", out is arr)
        check("capture writes coords and 224-d features per frame, under the film stem",
              np.array_equal(coords, arr) and features.shape == (2, 224))


def write_geff(path: Path, nodes: list[tuple[int, float, float, float]]) -> None:
    """Stand-in GT: a JSON node table read by the fake tracksdata below."""
    path.mkdir()
    (path / "nodes.json").write_text(json.dumps([{"t": t, "z": z, "y": y, "x": x} for t, z, y, x in nodes]))


def install_fake_tracksdata() -> None:
    """tracksdata is Kaggle-only. The cell calls it exactly as the baseline's graph_from_geff
    does -- IndexedRXGraph.from_geff(path), then node_attrs().iter_rows(named=True)."""
    import types

    class Rows:
        def __init__(self, rows):
            self.rows = rows

        def iter_rows(self, named=True):
            return iter(self.rows)

    class Graph:
        def __init__(self, rows):
            self.rows = rows

        @classmethod
        def from_geff(cls, path):
            return cls(json.loads((Path(path) / "nodes.json").read_text())), {"meta": True}

        def node_attrs(self):
            return Rows(self.rows)

    module = types.ModuleType("tracksdata")
    module.graph = types.SimpleNamespace(IndexedRXGraph=Graph)
    sys.modules["tracksdata"] = module


def run_capture(tmp: Path, variant: str, fail_tag: str | None = None) -> dict:
    source = builder.capture_cell(variant)
    comp, working, repo = tmp / "comp", tmp / "working", tmp / "repo"
    (comp / "train").mkdir(parents=True)
    working.mkdir()
    (repo / "weights" / "unet_transformer" / "split_0").mkdir(parents=True)
    (repo / "weights" / "unet_transformer" / "split_0" / "config.json").write_text('{"downsample": [1, 4, 4]}')
    films = json.loads(source.split('CAP_FILMS = json.loads(r"""', 1)[1].split('"""', 1)[0])[:3]
    source = source.replace(source.split('CAP_FILMS = json.loads(r"""', 1)[1].split('"""', 1)[0], json.dumps(films), 1)
    source = source.replace("CAP_CHUNK = 12", "CAP_CHUNK = 2")
    # GT per film: frame 0 has two nodes; detections below are placed around them.
    for stem in films:
        (comp / "train" / f"{stem}.zarr").mkdir()
        write_geff(comp / "train" / f"{stem}.geff", [(0, 3.0, 41.0, 82.0), (0, 10.0, 100.0, 100.0), (1, 4.0, 40.0, 80.0)])
    rng = np.random.default_rng(0)
    launches: list[dict] = []

    def fake_launch(cmd, env):
        launches.append({"cmd": cmd, "env": env})
        stems = json.loads((repo / cmd[cmd.index("--splits") + 1]).read_text())[0]["test"]
        if "--slice" in cmd:
            start, _, step = cmd[cmd.index("--slice") + 1].split(":")
            stems = stems[int(start)::int(step)]
        tag = cmd[cmd.index("--method") + 1]
        if fail_tag and fail_tag in tag:
            raise subprocess.CalledProcessError(1, cmd)
        for stem in stems:
            folder = Path(env["V1284_CAPTURE"]) / stem
            folder.mkdir(parents=True, exist_ok=True)
            # grid (z, y/4, x/4): det A at orig (3, 40, 80) -> 0.406/0.81 um from GT (3, 41, 82);
            # det B far from everything; frame 1: det at orig (4, 40, 80) exactly on GT.
            np.savez_compressed(folder / "0000.npz", coords=np.array([[0, 3, 10, 20], [0, 30, 60, 60]], np.int16),
                                features=rng.standard_normal((2, 224)).astype(np.float32))
            np.savez_compressed(folder / "0001.npz", coords=np.array([[1, 4, 10, 20]], np.int16),
                                features=rng.standard_normal((1, 224)).astype(np.float32))

    class FakePopen:
        def __init__(self, cmd, cwd=None, env=None):
            fake_launch(cmd, env)

    class FakeSubprocess:
        Popen = FakePopen
        CalledProcessError = subprocess.CalledProcessError

        @staticmethod
        def run(cmd, cwd=None, env=None, check=False):
            fake_launch(cmd, env)

    class FakeTorch:
        class cuda:
            @staticmethod
            def device_count():
                return 2

    ns = {
        "json": json, "os": os, "sys": sys, "time": time, "csv": csv, "Path": Path, "subprocess": FakeSubprocess,
        "_torch": FakeTorch, "WORKING_DIR": working, "REPO_DIR": repo, "COMP_DIR": comp,
        "WEIGHTS_RELATIVE": "weights/unet_transformer/split_0/edge_predictor_best.pth", "UNET_BATCH_SIZE": 4,
        "DET_THRESHOLD": 0.965, "ILP_EDGE_WEIGHT": 1.0, "ILP_APPEARANCE_WEIGHT": 0.0,
        "ILP_DISAPPEARANCE_WEIGHT": 2.0, "ILP_DIVISION_WEIGHT": 1.2, "USE_ILP": True,
        "_visible_cuda_tokens": lambda n: [str(i) for i in range(n)],
        "_wait_for_prediction_shards": lambda procs, cmds: None,
        "_prediction_dir_for_method": lambda m: repo / "predictions" / "user" / m / "split_0",
    }
    os.environ["BIOHUB_CAP_INPUT_ROOT"] = str(tmp / "input")
    try:
        exec(compile(source, "<coordcap cell>", "exec"), ns)
    finally:
        os.environ.pop("BIOHUB_CAP_INPUT_ROOT", None)
    ns["_launches"], ns["_films"] = launches, films
    return ns


def test_capture_executed() -> None:
    print("\ncapture cell, executed against a stub predict and stand-in GT")
    install_fake_tracksdata()
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        ns = run_capture(tmp, "6bba")
        root = tmp / "working" / "coordcap"
        check("every film paired, no failures", len(ns["CAP_FILM_ROWS"]) == 3 and ns["CAP_FAILED"] == {},
              f"{ns['CAP_FAILED']}")
        with np.load(root / "pairs" / f"{ns['_films'][0]}.npz") as loaded:
            pairs = dict(loaded)
        check("two pairs per film: the near detection in each frame; the far one is dropped",
              len(pairs["dist_um"]) == 2, f"{pairs['dist_um']}")
        expected = np.array([[0.0, 1 * 0.40625, 2 * 0.40625], [0.0, 0.0, 0.0]], np.float32)
        check("offset = GT - detection, in microns, grid scaled by the (1,4,4) downsample",
              np.allclose(pairs["offset_um"], expected), f"{pairs['offset_um']}")
        check("dist is the offset's norm", np.allclose(pairs["dist_um"], np.linalg.norm(expected, axis=1)))
        check("features kept for paired rows only", pairs["features"].shape == (2, 224))
        env = ns["_launches"][0]["env"]
        check("predict runs in capture mode with the dumps off",
              env["V1284_MODE"] == "capture" and env["BIOHUB_CACHE_DIR"] == "" and env["BIOHUB_LOWDET_THRESHOLD"] == "0")
        sharded = [l for l in ns["_launches"] if "--slice" in l["cmd"]]
        check("a 2-film chunk runs on two GPU shards; the 1-film remainder as one process",
              len(sharded) == 2 and {l["env"]["CUDA_VISIBLE_DEVICES"] for l in sharded} == {"0", "1"}
              and len(ns["_launches"]) == 3)
        check("raw capture deleted, manifest + films.csv written",
              not (root / "raw").exists() and (root / "films.csv").exists()
              and json.loads((root / "CAPTURE_MANIFEST.json").read_text())["pairs"] == 6)
        rows = list(csv.DictReader((root / "films.csv").open()))
        check("film rows: embryo, GT count, pair rate", rows[0]["embryo"] == "6bba" and rows[0]["gt_nodes"] == "3"
              and abs(float(rows[0]["pair_rate"]) - 2 / 3) < 1e-9)

    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        ns = run_capture(tmp, "6bba", fail_tag="comp001")
        check("a failing chunk is recorded; the other chunk's films still pair",
              any(k.startswith("comp001/predict") for k in ns["CAP_FAILED"]) and len(ns["CAP_FILM_ROWS"]) == 2,
              f"{sorted(ns['CAP_FAILED'])}")


def main() -> int:
    test_build()
    test_hook()
    test_capture_executed()
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all coordcap checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
