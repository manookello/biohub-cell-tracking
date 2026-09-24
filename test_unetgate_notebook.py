"""Tests for build_unetgate_notebook.py.

The gate cell drives Kaggle-only machinery (tracksdata graphs, the patched predict
script, two GPUs), so it cannot run here end to end. What is proven locally:

1. The build: cells 0-11 are the pinned baseline byte for byte except the one cell-0
   line that switches the stock validator off; the gate cell comes last; every name it
   uses is bound by an earlier cell (structural lint); the three kernels are mounted.
2. The WHOLE gate cell, executed against stubs of the pipeline functions and a fake
   /kaggle/input: checkpoints resolve by kernel mount and are sha-checked (a wrong
   checkpoint or config drops the arm, recorded); only valid held-out-embryo crops are
   staged; every prediction runs with THAT arm's checkpoint in BIOHUB_SECONDARY_WEIGHTS
   under a unique method prefix, sharded over two GPUs; a failing arm x set is recorded
   while every other arm's rows are still written; TEST_DIR is restored.

    python test_unetgate_notebook.py
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import build_unetgate_notebook as builder
import test_notebooks

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> bool:
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label} {detail}")
        failures.append(label)
    return bool(condition)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_build() -> None:
    print("\nbuild")
    builder.main([])
    nb = json.loads(builder.TARGET.read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    base = json.loads(builder.BASE.read_text(encoding="utf-8"))
    base_code = ["".join(c["source"]) for c in base["cells"] if c["cell_type"] == "code"]
    check("13 code cells: the 12 baseline cells + the gate", len(code) == 13 and len(base_code) == 12)
    check("cells 1-11 verbatim", code[1:12] == base_code[1:12])
    check("cell 0 differs only by the validator switch",
          code[0] == base_code[0].replace(builder.C0_OLD, builder.C0_NEW)
          and code[0] != base_code[0] and 'os.environ["BIOHUB_VALIDATOR_ENABLE"] = "0"' in code[0])
    check("the gate cell is last", code[12].startswith("# ---- G-C gate"))
    check("the gate never touches submission.csv", "submission.csv" not in code[12])
    before = len(test_notebooks.failures)
    test_notebooks.test_cells(builder.TARGET)
    check("structural lint passes", len(test_notebooks.failures) == before, f"{test_notebooks.failures[before:]}")
    meta = json.loads((builder.STAGE_DIR / "kernel-metadata.json").read_text())
    check("mounts the crops and both fine-tune kernels",
          meta["kernel_sources"] == [builder.CROPS_KERNEL, f"{builder.OWNER}/biohub-unetft",
                                     f"{builder.OWNER}/biohub-unetft-d2-zebrahub-frozen"])
    check("GPU kernel, private, internet off",
          meta["enable_gpu"] and meta["is_private"] and not meta["enable_internet"])
    eval_44b6 = json.loads(code[12].split('GATE_EVAL_44B6 = json.loads(r"""', 1)[1].split('"""', 1)[0])
    check("44b6 set is the unetft fold-A eval set",
          eval_44b6 == builder.unetft.fold_a_splits()[0]["test"] and len(eval_44b6) == 21)
    local = {
        "control": builder.ROOT / "kaggle_out/unetft/unetft/control/unet_transformer_ft_control/split_0",
        "zebrahub_frozen": builder.ROOT / "kaggle_out/unetft_d2_frozen/unetft/zebrahub_frozen/"
                                          "unet_transformer_ft_zebrahub_frozen/split_0",
    }
    for arm in builder.arms("gate"):
        if arm["name"] in local and (local[arm["name"]] / "edge_predictor_best.pth").exists():
            check(f"{arm['name']} sha256 matches the downloaded checkpoint",
                  sha(local[arm["name"]] / "edge_predictor_best.pth") == arm["sha256"])
            check(f"{arm['name']} config.json is the pinned trainer config",
                  sha(local[arm["name"]] / "config.json") == builder.CONFIG_SHA256)


class FakeRows:
    def __init__(self, rows):
        self.rows = rows

    def iter_rows(self, named=True):
        return iter(self.rows)


class FakeGraph:
    def node_attrs(self):
        return FakeRows([{"node_id": i, "t": i, "z": 1.0, "y": 2.0, "x": 3.0} for i in range(3)])

    def edge_attrs(self):
        return FakeRows([{"source_id": 0, "target_id": 1, "edge_prob": 0.9},
                         {"source_id": 1, "target_id": 2, "edge_prob": 0.8}])


def fake_world(tmp: Path) -> dict:
    """/kaggle/input with the three kernel mounts, the competition train dir, and the arms."""
    inp = tmp / "input"
    kernels = inp / "notebooks" / builder.OWNER
    checkpoints = {}
    for name, spec in builder.CHECKPOINTS.items():
        if spec["kernel"] is None:
            continue
        ckpt = kernels / spec["kernel"].split("/")[1] / spec["path"]
        ckpt.parent.mkdir(parents=True)
        ckpt.write_bytes(f"weights-{name}".encode())
        (ckpt.parent / "config.json").write_text('{"window_size": 2}')
        checkpoints[name] = ckpt
    shipped = tmp / "secondary" / "edge_predictor_best.pth"
    shipped.parent.mkdir(parents=True)
    shipped.write_bytes(b"weights-shipped")
    (shipped.parent / "config.json").write_text('{"window_size": 2}')
    checkpoints["base"] = shipped

    crops = kernels / "biohub-zebrahub-crops" / "zebrahub_dense"
    crops.mkdir(parents=True)
    manifest = {
        "zs05_a": {"embryo": "zs05", "validation": {"ok": True}},
        "zs05_b": {"embryo": "zs05", "validation": {"ok": True}},
        "zs05_bad": {"embryo": "zs05", "validation": {"ok": False}},
        "zs04_a": {"embryo": "zs04", "validation": {"ok": True}},
    }
    for stem in manifest:
        (crops / f"{stem}.zarr").mkdir()
        (crops / f"{stem}.geff").mkdir()
    (crops / "CROPS_MANIFEST.json").write_text(json.dumps({"crops": manifest}))

    comp = tmp / "comp"
    eval_44b6 = builder.unetft.fold_a_splits()[0]["test"]
    for stem in eval_44b6:
        (comp / "train" / f"{stem}.zarr").mkdir(parents=True)
    for d in ("working", "repo"):
        (tmp / d).mkdir()
    return {"input": inp, "checkpoints": checkpoints, "comp": comp, "eval_44b6": eval_44b6}


def run_gate(tmp: Path, world: dict, checkpoints: dict, fail_merge_for: str | None = None,
             variant: str = "gate") -> dict:
    """Execute the generated gate cell with every pipeline dependency stubbed."""
    saved_ckpt, saved_cfg = builder.CHECKPOINTS, builder.CONFIG_SHA256
    builder.CHECKPOINTS = checkpoints
    builder.CONFIG_SHA256 = sha(world["checkpoints"]["base"].parent / "config.json")
    try:
        source = builder.gate_cell(variant)
    finally:
        builder.CHECKPOINTS, builder.CONFIG_SHA256 = saved_ckpt, saved_cfg

    launches: list[dict] = []

    class FakePopen:
        def __init__(self, cmd, cwd=None, env=None):
            launches.append({"cmd": cmd, "env": env})

    class FakeSubprocess:
        Popen = FakePopen

        @staticmethod
        def run(cmd, cwd=None, env=None, check=False):
            launches.append({"cmd": cmd, "env": env})

    class FakeCuda:
        @staticmethod
        def device_count():
            return 2

    class FakeTorch:
        cuda = FakeCuda

    def merge(workers, stems, prefix):
        if fail_merge_for and prefix.endswith(fail_merge_for):
            raise RuntimeError(f"shard mismatch for {prefix}")
        return tmp / "predictions" / prefix

    test_dirs_seen: list[Path] = []

    def filter_output_graph(nodes, edges, dataset, deepcenter_bundle=None):
        test_dirs_seen.append(ns["TEST_DIR"])
        return nodes, edges, {"safe_divisions_added": 1}

    def score_sample(pn, pe, gn, ge, t_true):
        return {"t_pred": len(pn), "t_true": t_true, "adjusted_edge_jaccard": 0.9, "weight": 2,
                "div_tp": 1, "div_fp": 0, "div_fn": 1}

    def aggregate_official(rows):
        return {"proxy_score": 0.95, "adjusted_edge_jaccard": 0.9, "division_jaccard": 0.5,
                "div_tp": sum(r["div_tp"] for r in rows), "div_fp": 0, "div_fn": sum(r["div_fn"] for r in rows)}

    real_test_dir = tmp / "real_test"
    ns = {
        "json": json, "os": os, "sys": sys, "time": time, "csv": csv, "Path": Path, "subprocess": FakeSubprocess,
        "_torch": FakeTorch, "WORKING_DIR": tmp / "working", "REPO_DIR": tmp / "repo", "COMP_DIR": world["comp"],
        "TEST_DIR": real_test_dir, "SECONDARY_WEIGHTS_PATH": world["checkpoints"]["base"],
        "WEIGHTS_RELATIVE": "weights/w.pth", "UNET_BATCH_SIZE": 4, "DET_THRESHOLD": 0.965,
        "ILP_EDGE_WEIGHT": 1.0, "ILP_APPEARANCE_WEIGHT": 0.0, "ILP_DISAPPEARANCE_WEIGHT": 2.0,
        "ILP_DIVISION_WEIGHT": 1.2, "USE_ILP": True,
        "_visible_cuda_tokens": lambda n: [str(i) for i in range(n)],
        "_wait_for_prediction_shards": lambda procs, cmds: None,
        "_merge_validator_shards": merge,
        "_prediction_dir_for_method": lambda m: tmp / "predictions" / m,
        "graph_from_geff": lambda p: FakeGraph(),
        "graph_to_plain": lambda g: ({0: (0, 1.0, 2.0, 3.0)}, []),
        "nodes_by_id_to_plain": lambda nodes: {k: (v["t"], v["z"], v["y"], v["x"]) for k, v in nodes.items()},
        "read_estimated_true_node_count": lambda p: 4.0,
        "filter_output_graph": filter_output_graph, "score_sample": score_sample,
        "aggregate_official": aggregate_official,
    }
    os.environ["BIOHUB_GATE_INPUT_ROOT"] = str(world["input"])
    try:
        exec(compile(source, "<gate cell>", "exec"), ns)
    finally:
        os.environ.pop("BIOHUB_GATE_INPUT_ROOT", None)
    ns["_launches"], ns["_test_dirs_seen"], ns["_real_test_dir"] = launches, test_dirs_seen, real_test_dir
    return ns


def arms_for(world: dict) -> dict:
    """builder.CHECKPOINTS with the fake files' sha256s."""
    checkpoints = copy.deepcopy(builder.CHECKPOINTS)
    for name, spec in checkpoints.items():
        spec["sha256"] = sha(world["checkpoints"][name])
    return checkpoints


def test_gate_executed() -> None:
    print("\ngate cell, executed against stubs")
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        world = fake_world(tmp)
        ns = run_gate(tmp, world, arms_for(world), fail_merge_for="zs05_base")
        check("every arm resolved by its kernel mount",
              {k: Path(v) for k, v in ns["GATE_CHECKPOINTS"].items()} == world["checkpoints"])
        sets = {k: v[1] for k, v in ns["GATE_SETS"].items()}
        check("sets: the 21 44b6 films, and only the valid zs05 crops",
              sets == {"44b6": world["eval_44b6"], "zs05": ["zs05_a", "zs05_b"]}, f"{sets}")
        shard_launches = [l for l in ns["_launches"] if "--slice" in l["cmd"]]
        check("each arm x set predicts on two shards (6 runs x 2)", len(shard_launches) == 12, f"{len(shard_launches)}")
        by_prefix: dict[str, set[str]] = {}
        for launch in shard_launches:
            method = launch["cmd"][launch["cmd"].index("--method") + 1]
            by_prefix.setdefault(method.rsplit("_gpu", 1)[0], set()).add(launch["env"]["BIOHUB_SECONDARY_WEIGHTS"])
        check("one method prefix per arm x set, each with exactly one checkpoint",
              len(by_prefix) == 6 and all(len(v) == 1 for v in by_prefix.values()), f"{by_prefix}")
        check("each prediction runs with its own arm's checkpoint",
              all(v == {str(world["checkpoints"][p.split("_", 2)[2]])} for p, v in by_prefix.items()), f"{by_prefix}")
        check("shards pinned to separate GPUs",
              sorted(l["env"]["CUDA_VISIBLE_DEVICES"] for l in shard_launches) == ["0"] * 6 + ["1"] * 6)
        check("ILP and the pinned thresholds are passed", all("--use-ilp" in l["cmd"] and "0.965" in l["cmd"]
                                                             for l in shard_launches))
        check("the failing arm x set is recorded, not raised",
              list(ns["GATE_FAILED"]) == ["zs05/base"] and "shard mismatch" in ns["GATE_FAILED"]["zs05/base"],
              f"{list(ns['GATE_FAILED'])}")
        check("every other arm x set is summarised",
              sorted((s["set"], s["arm"]) for s in ns["GATE_SUMMARY"])
              == sorted([("44b6", a) for a in ("control", "zebrahub_frozen", "base")]
                        + [("zs05", "control"), ("zs05", "zebrahub_frozen")]))
        check("rows carry T_pred/T_true per film", all(r["t_ratio"] == 3 / 4.0 for r in ns["GATE_ROWS"])
              and len(ns["GATE_ROWS"]) == 3 * 21 + 2 * 2)
        check("frames are read from each set's own directory",
              set(ns["_test_dirs_seen"]) == {world["comp"] / "train", tmp / "working" / "gate_holdout"})
        check("TEST_DIR is restored afterwards", ns["TEST_DIR"] == ns["_real_test_dir"])
        gate = tmp / "working" / "gate"
        manifest = json.loads((gate / "GATE_MANIFEST.json").read_text())
        check("outputs written: rows.csv, summary.csv, manifest with the failure",
              (gate / "rows.csv").exists() and (gate / "summary.csv").exists()
              and list(manifest["failures"]) == ["zs05/base"])

        bad = arms_for(world)
        bad["zebrahub_frozen"]["sha256"] = "0" * 64
        world["checkpoints"]["control"].parent.joinpath("config.json").write_text('{"window_size": 3}')
        ns = run_gate(tmp, world, bad)
        check("a wrong checkpoint sha and a drifted config each drop their arm, recorded",
              sorted(ns["GATE_FAILED"]) == ["checkpoint/control", "checkpoint/zebrahub_frozen"]
              and list(ns["GATE_CHECKPOINTS"]) == ["base"], f"{sorted(ns['GATE_FAILED'])}")

    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        world = fake_world(tmp)
        dup = world["input"] / "biohub-unetft"
        dup.mkdir()
        ns = run_gate(tmp, world, arms_for(world))
        check("two mounts of one kernel are refused, not guessed between",
              "checkpoint/control" in ns["GATE_FAILED"] and "expected one mount" in ns["GATE_FAILED"]["checkpoint/control"])


def test_calib() -> None:
    print("\ncalib variant")
    builder.main(["--variant", "calib"])
    slug, _, target, stage = builder.paths("calib")
    meta = json.loads((stage / "kernel-metadata.json").read_text())
    check("calib: own slug, mounts only the crops kernel",
          meta["id"] == f"{builder.OWNER}/biohub-unetgate-calib" and meta["kernel_sources"] == [builder.CROPS_KERNEL])
    before = len(test_notebooks.failures)
    test_notebooks.test_cells(target)
    check("calib notebook passes the structural lint", len(test_notebooks.failures) == before)
    gate_meta = json.loads((builder.STAGE_DIR / "kernel-metadata.json").read_text())
    check("the gate variant's staging is untouched", gate_meta["id"] == f"{builder.OWNER}/biohub-unetgate")

    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        world = fake_world(tmp)
        ns = run_gate(tmp, world, arms_for(world), variant="calib")
        check("calib: zs05 only, no failures", list(ns["GATE_SETS"]) == ["zs05"] and ns["GATE_FAILED"] == {},
              f"{list(ns['GATE_SETS'])} {ns['GATE_FAILED']}")
        thresholds: dict[str, set[str]] = {}
        for launch in ns["_launches"]:
            method = launch["cmd"][launch["cmd"].index("--method") + 1].rsplit("_gpu", 1)[0]
            thresholds.setdefault(method, set()).add(launch["cmd"][launch["cmd"].index("--det-threshold") + 1])
            check_env = launch["env"]["BIOHUB_SECONDARY_WEIGHTS"] == str(world["checkpoints"]["base"])
            if not check_env:
                check("calib: every run uses the shipped secondary", False, launch["env"]["BIOHUB_SECONDARY_WEIGHTS"])
        check("calib: each arm predicts at its own threshold, the anchor at the pinned 0.965",
              thresholds == {"gate_zs05_base": {"0.965"}, "gate_zs05_base_t950": {"0.95"},
                             "gate_zs05_base_t920": {"0.92"}, "gate_zs05_base_t880": {"0.88"},
                             "gate_zs05_base_t800": {"0.8"}}, f"{thresholds}")
        check("calib: rows record the threshold actually used",
              {(r["arm"], r["det_threshold"]) for r in ns["GATE_ROWS"]}
              == {("base", 0.965), ("base_t950", 0.95), ("base_t920", 0.92), ("base_t880", 0.88), ("base_t800", 0.8)})


def test_analyzer() -> None:
    print("\nanalyze_unetgate.py")
    import random

    import analyze_unetgate as analyzer

    base = json.loads(builder.BASE.read_text(encoding="utf-8"))
    whole = "\n".join("".join(c["source"]) for c in base["cells"] if c["cell_type"] == "code")
    start = whole.index("def edge_jaccard(")
    ns: dict = {"VALIDATOR_DIVISION_WEIGHT": 0.1}
    exec(whole[start:whole.index("\ndef ", start + 10)], ns)
    start = whole.index("def aggregate_official(")
    exec(whole[start:whole.index("import copy as _copy", start)], ns)
    rng = random.Random(0)
    keys = ("missed_gt_nodes", "spurious_pred_nodes", "edges_recovered", "edges_fragmented",
            "edges_lost_to_detection", "wrong_association_edges")
    rows = [{"weight": rng.randint(1, 500), "adjusted_edge_jaccard": rng.random(), "div_tp": rng.randint(0, 3),
             "div_fp": rng.randint(0, 3), "div_fn": rng.randint(0, 3), **{k: 0 for k in keys}} for _ in range(30)]
    check("aggregate() equals the notebook's aggregate_official",
          abs(analyzer.aggregate(rows) - ns["aggregate_official"](rows)["proxy_score"]) < 1e-12)

    with tempfile.TemporaryDirectory() as raw:
        gate = Path(raw)
        fields = ["set", "arm", "stem", "weight", "adjusted_edge_jaccard", "div_tp", "div_fp", "div_fn",
                  "t_pred", "t_true"]
        with (gate / "rows.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for set_name in ("44b6", "zs05"):
                for i in range(20):
                    for arm, bump in (("control", 0.0), ("zebrahub_frozen", 0.01), ("base", -0.01)):
                        writer.writerow({"set": set_name, "arm": arm, "stem": f"{set_name}_{i}", "weight": 100 + i,
                                         "adjusted_edge_jaccard": 0.8 + 0.005 * (i % 7) + bump, "div_tp": 1,
                                         "div_fp": 1, "div_fn": 1, "t_pred": 100, "t_true": 100})
        check("frozen better on every film of both sets -> PASS (exit 0)", analyzer.main([str(gate), "--boot", "300"]) == 0)
        lines = (gate / "rows.csv").read_text().splitlines()
        (gate / "rows.csv").write_text("\n".join(l for l in lines if not l.startswith("zs05,zebrahub_frozen,")) + "\n")
        check("a missing frozen-vs-control set -> UNDECIDED (exit 2)", analyzer.main([str(gate), "--boot", "100"]) == 2)


def main() -> int:
    test_build()
    test_gate_executed()
    test_calib()
    test_analyzer()
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all unetgate checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
