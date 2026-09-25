"""Tests for build_assoc_submit_notebook.py.

1. Build (with a head trained on synthetic films, with and without --coordhead): only cells
   4 and 5 change, each by the insertions intended; the hooks precede the test prediction
   and the wrap precedes write_test_submission("base"); the structural lint passes.
2. The inserted cell-5 code, executed against the REAL 0.953 motion_relink_edges (lifted by
   relink_replay) and a sidecar directory written the way the predictor hooks write it:
   the head's probabilities reach the relink and change its links toward the truth; a film
   without a sidecar falls back to the stock relink and is recorded.

    python test_assoc_submit_notebook.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

import build_assoc_submit_notebook as builder
import relink_replay
import test_assoc_pipeline as synth
import test_notebooks
import train_assoc_head

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> bool:
    print(f"  {'PASS' if condition else 'FAIL'}  {label} {'' if condition else detail}")
    if not condition:
        failures.append(label)
    return bool(condition)


def code_cells(path: Path) -> list[str]:
    return ["".join(c["source"]) for c in json.loads(path.read_text(encoding="utf-8"))["cells"]
            if c["cell_type"] == "code"]


def trained_head(tmp: Path) -> Path:
    """A head trained on the synthetic swirl films, through the real pipeline."""
    ns = relink_replay.load()
    rng = np.random.default_rng(5)
    cap = tmp / "cap2"
    for sub in ("graphs", "sidecar"):
        (cap / sub).mkdir(parents=True)
    gt = {}
    for stem in [f"6bba_f{i}" for i in range(3)] + [f"zs03_c{i}" for i in range(3)]:
        graphs, sidecar, g = synth.synth_film(ns, rng, gt_frac=1.0)
        synth.dump(cap / "graphs" / f"{stem}.pkl.gz", graphs)
        np.savez_compressed(cap / "sidecar" / f"{stem}.npz", **sidecar)
        gt[stem] = g
    synth.dump(cap / "gt.pkl.gz", gt)
    (cap / "CAP2_INDEX.json").write_text(json.dumps({"constants": relink_replay.notebook_constants()}, default=str))
    import assoccap
    assoccap.main([str(cap), "--out", str(tmp / "tables")])
    head = tmp / "assochead_test.pt"
    train_assoc_head.main(["--tables", str(tmp / "tables"), "--cap2", str(cap), "--epochs", "25", "--final", str(head)])
    import torch
    saved = torch.load(head, map_location="cpu", weights_only=False)
    saved["bonus"] = 5.0
    torch.save(saved, head)
    return head


def test_build(head: Path, tmp: Path) -> Path:
    print("\nbuild")
    base = code_cells(builder.BASE)
    coord = tmp / "coordhead_test.pt"
    coord.write_bytes(b"coord head")
    for extra in ([], ["--coordhead", str(coord), "--coordhead-dataset", f"{builder.OWNER}/biohub-coordhead-test"]):
        builder.main(["--assoc-head", str(head), "--assoc-dataset", f"{builder.OWNER}/biohub-assochead-test",
                      "--slug", "biohub-assoc-submit-test", *extra])
        target = builder.ROOT / "biohub-assoc-submit-test.ipynb"
        code = code_cells(target)
        check(f"only cells 4 and 5 change {extra[:1]}", [i for i in range(len(base)) if code[i] != base[i]] == [4, 5])
        check("hooks precede the test prediction launch",
              code[4].index("ASSOC_SCRIPT_PATCHES") < code[4].index(builder.C4_LAUNCH_OLD))
        check("wrap precedes write_test_submission('base')",
              code[5].index("motion_relink_edges = _assoc_relink") < code[5].rindex(builder.C5_RUN_OLD))
        check("coordhead swapped only when asked",
              ("biohub-coordhead-test/coordhead_test.pt" in code[4]) == bool(extra)
              and ("biohub-v1284-head-s075/v1284_head.pt" in code[4]) == (not extra))
        before = len(test_notebooks.failures)
        test_notebooks.test_cells(target)
        check("structural lint passes", len(test_notebooks.failures) == before)
        meta = json.loads((builder.ROOT / "kaggle_push" / "assoc-submit-test" / "kernel-metadata.json").read_text())
        check("mounts our heads", f"{builder.OWNER}/biohub-assochead-test" in meta["dataset_sources"]
              and (f"{builder.OWNER}/biohub-coordhead-test" in meta["dataset_sources"]) == bool(extra))
    return target


def test_wrap_executed(head: Path, target: Path, tmp: Path) -> None:
    print("\ninserted cell-5 code, executed against the real relink")
    import torch

    c5 = code_cells(target)[5]
    wrap = c5[c5.index("# ---- assoc submit: association head"):c5.rindex(builder.C5_RUN_OLD)]
    wrap = wrap.replace('Path("/kaggle/input")', "Path(INPUT)")
    mount = tmp / "input" / "datasets" / builder.OWNER / "biohub-assochead-test"
    mount.mkdir(parents=True)
    (mount / head.name).write_bytes(head.read_bytes())
    ns_relink = relink_replay.load()
    ns = {k: ns_relink[k] for k in ns_relink if k.startswith(("MOTION_RELINK_", "OUTPUT_MOTION", "VOXEL"))}
    ns.update({"json": json, "np": np, "Path": Path, "INPUT": str(tmp / "input"), "WORKING_DIR": tmp,
               "ASSOC_SIDECAR_RAW": tmp / "sidecar_raw",
               "filter_output_graph": None, "motion_relink_edges": None})
    # the real relink, defined in the same namespace as the wrap so the bonus global is honoured
    relink_src = relink_replay._slice(relink_replay._code_cells()[5], "def _position_um(", "def close_single_frame_gaps(")
    ns.update({"math": __import__("math"), "cKDTree": relink_replay.cKDTree,
               "linear_sum_assignment": relink_replay.linear_sum_assignment})
    exec(compile(relink_src, "relink", "exec"), ns)

    rng = np.random.default_rng(11)
    graphs, sidecar, (gt_nodes, truth, _) = synth.synth_film(ns_relink, rng, gt_frac=1.0)
    call = graphs["relink_calls"][0]
    raw = tmp / "sidecar_raw" / "6bba_test"
    raw.mkdir(parents=True)
    grid = sidecar["det_coords"]
    for t in sorted(set(grid[:, 0].astype(int).tolist())):
        m = grid[:, 0].astype(int) == t
        np.savez(raw / f"det_{t:04d}.npz", coords=grid[m], refined=grid[m], features=sidecar["det_features"][m])
    np.savez_compressed(raw / "edges.npz", coords=sidecar["coords"], cand_src=sidecar["cand_src"],
                        cand_tgt=sidecar["cand_tgt"], cand_prob=sidecar["cand_prob"])

    def fake_filter(nodes_by_id, raw_edges, dataset=None, deepcenter_bundle=None):
        return nodes_by_id, ns["motion_relink_edges"](nodes_by_id, {"motion_relink_tight_edges": 0,
                                                                    "motion_relink_relaxed_edges": 0,
                                                                    "motion_relink_frames": 0,
                                                                    "motion_relink_edges": 0}, {}), {}

    ns["filter_output_graph"] = fake_filter
    exec(compile(wrap, "<assoc wrap>", "exec"), ns)
    nodes = relink_replay.call_nodes(call)
    stock_edges = ns["ASSOC_ORIGINAL_RELINK"](dict(nodes), {"motion_relink_tight_edges": 0, "motion_relink_relaxed_edges": 0,
                                                           "motion_relink_frames": 0, "motion_relink_edges": 0}, {})
    _, head_edges, _ = ns["filter_output_graph"](dict(nodes), [], dataset="6bba_test")
    stock = relink_replay.association_counts(ns_relink, nodes, stock_edges, gt_nodes, truth)
    ours = relink_replay.association_counts(ns_relink, nodes, head_edges, gt_nodes, truth)
    report = ns["ASSOC_REPORT"]
    check("the head's probabilities reach the relink and change links",
          report["films"]["6bba_test"][0]["changed_vs_stock"] > 0 and not report["fallbacks"], f"{report}")
    check("the changed links are closer to the truth than the stock relink's",
          ours["tp"] > stock["tp"] and ours["fp"] < stock["fp"], f"stock {stock} head {ours}")
    check("the bonus global is restored after the call", ns["MOTION_RELINK_LEARNED_BONUS"] == ns_relink["MOTION_RELINK_LEARNED_BONUS"])
    _, fb_edges, _ = ns["filter_output_graph"](dict(nodes), [], dataset="no_sidecar_film")
    check("no sidecar -> stock relink, recorded as a fallback",
          "no_sidecar_film" in ns["ASSOC_REPORT"]["fallbacks"]
          and sorted((e["source_id"], e["target_id"]) for e in fb_edges)
          == sorted((e["source_id"], e["target_id"]) for e in stock_edges))
    check("report written", (tmp / "assoc_head_report.json").exists())


def main() -> int:
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        head = trained_head(tmp)
        target = test_build(head, tmp)
        try:
            test_wrap_executed(head, target, tmp)
        finally:
            for p in (target, builder.ROOT / "biohub-assoc-submit-test.kernel-metadata.json"):
                p.unlink(missing_ok=True)
            stage = builder.ROOT / "kaggle_push" / "assoc-submit-test"
            for p in stage.glob("*"):
                p.unlink()
            stage.rmdir()
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all assoc-submit checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
