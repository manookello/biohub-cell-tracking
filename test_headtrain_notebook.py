"""Test build_headtrain_notebook.py: execute its one cell against synthetic cap2 output.

The synthetic cap2 directory (under a fake /kaggle/input/notebooks/<owner>/biohub-cap2-a/cap2)
carries both halves: relink calls + detection features (for assoccap) and raw nodes + free
low peaks (for detcap). The cell must find it, run all four steps from its embedded,
sha-pinned sources, and leave both heads plus a REPORT with no failures.

    python test_headtrain_notebook.py
"""

from __future__ import annotations

import gzip
import json
import os
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np

import build_headtrain_notebook as builder
import relink_replay
import test_assoc_pipeline as assoc_synth
import test_detcap as det_synth

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> bool:
    print(f"  {'PASS' if condition else 'FAIL'}  {label} {'' if condition else detail}")
    if not condition:
        failures.append(label)
    return bool(condition)


def main() -> int:
    builder.main()
    nb = json.loads(builder.TARGET.read_text(encoding="utf-8"))
    cell = "".join(nb["cells"][1]["source"])
    meta = json.loads((builder.STAGE_DIR / "kernel-metadata.json").read_text())
    check("CPU kernel mounting both cap2 outputs", not meta["enable_gpu"] and meta["kernel_sources"] == builder.CAP2_KERNELS)
    ns_relink = relink_replay.load()
    rng = np.random.default_rng(2)
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        cap = tmp / "input" / "notebooks" / builder.OWNER / "biohub-cap2-a" / "cap2"
        (cap / "graphs").mkdir(parents=True)
        (cap / "sidecar").mkdir()
        gt = {}
        stems = [f"6bba_f{i}" for i in range(3)] + [f"44b6_f{i}" for i in range(2)] + \
                [f"zs03_c{i}" for i in range(2)] + [f"zs05_c{i}" for i in range(2)]
        for stem in stems:
            dense = stem.startswith("zs")
            graphs, side, g = assoc_synth.synth_film(ns_relink, rng, gt_frac=1.0 if dense else 0.35)
            dside, raw_nodes, dg = det_synth.synth(rng, dense=dense)
            graphs["raw"] = {"nodes_by_id": raw_nodes, "edges": []}
            side.update({k: dside[k] for k in ("low_coords", "low_score", "low_features")})
            # one GT dict serves both: assoccap reads the relink nodes' GT, detcap the peaks' GT
            merged_nodes = {**g[0], **{k + 10_000_000: v for k, v in dg[0].items()}}
            gt[stem] = (merged_nodes, g[1], g[2])
            with gzip.open(cap / "graphs" / f"{stem}.pkl.gz", "wb") as h:
                pickle.dump(graphs, h)
            np.savez_compressed(cap / "sidecar" / f"{stem}.npz", **side)
        with gzip.open(cap / "gt.pkl.gz", "wb") as h:
            pickle.dump(gt, h)
        (cap / "CAP2_INDEX.json").write_text(json.dumps({"constants": relink_replay.notebook_constants()}, default=str))
        work = tmp / "work"
        work.mkdir()
        env = {"BIOHUB_HT_INPUT_ROOT": str(tmp / "input"), "BIOHUB_HT_WORK": str(work),
               "BIOHUB_HT_EPOCHS_ASSOC": "4", "BIOHUB_HT_EPOCHS_DET": "5", "BIOHUB_HT_SKIP_DET": "0"}
        os.environ.update(env)
        try:
            exec(compile(cell, "<headtrain>", "exec"), {"__name__": "__main__"})
        finally:
            for k in env:
                os.environ.pop(k)
        report = json.loads((work / "headtrain" / "REPORT.json").read_text())
        check("all four steps ran without failure", sorted(report["steps"]) == ["assoccap", "assochead", "detcap", "dethead"]
              and not report["failures"], f"{report['failures']}")
        check("both heads written", (work / "headtrain" / "heads" / "assochead_v3.pt").exists()
              and (work / "headtrain" / "heads" / "dethead_v2.pt").exists())
        check("table summaries copied out", (work / "headtrain" / "ASSOCCAP_SUMMARY.json").exists()
              and (work / "headtrain" / "DETCAP_SUMMARY.json").exists())
        gate = json.loads((work / "headtrain" / "ASSOCCAP_SUMMARY.json").read_text())
        check("exact-replay gate ran and passed on every film", all(s["gate_ok"] for s in gate) and len(gate) == len(stems))
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all headtrain checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
