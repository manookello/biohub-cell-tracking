"""Tests for train_division_ranker.py on a two-embryo synthetic dump.

The real run needs the biohub-divdump output. This checks the plumbing before
then: both folds run end to end, selection only ever sees the training embryo,
the report and the final model are written, and the `stock` variant replays to
exactly the rows the kernel recorded -- so the control arm of every comparison
is the untouched pipeline.

The external protocol (`--train-dump`, the Zebrahub crop dump) is checked the same
way on a second synthetic dump whose stems carry external embryo prefixes: one model
fitted on the external films only, scored on each competition embryo, and a dump
that shares an embryo with the evaluation dump is refused.

Three films per embryo, each the synthetic dividing film from
test_eval_division_holdout.py, shifted and jittered so the candidate features vary.

    python test_train_division_ranker.py
"""

from __future__ import annotations

import gzip
import json
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import division_node_features as dnf
import eval_division_holdout as ev
import test_eval_division_holdout as synth
import train_division_ranker as tr

failures: list[str] = []
STEMS = [f"{embryo}_film{k}" for embryo in ("44b6", "6bba") for k in range(3)]
CROP_STEMS = [f"{embryo}_crop{k}" for embryo in ("zs03", "zs04") for k in range(3)]


def check(label: str, condition: bool, detail: str = "") -> bool:
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label} {detail}")
        failures.append(label)
    return bool(condition)


def write_multi_dump(root: Path, ns: dict, stems: list[str] = STEMS) -> dict[str, dict]:
    rng = np.random.default_rng(7)
    for sub in ("pre", "final", "node_features"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    gts, rows = {}, {}

    def dump(path: Path, payload) -> None:
        with gzip.open(path, "wb") as handle:
            pickle.dump(payload, handle, protocol=4)

    for k, stem in enumerate(stems):
        nodes, pre_edges, added, gt, _names = synth.synthetic_film()
        shift = float(k * 3.0)
        for node in nodes.values():
            node["x"] += shift + float(rng.normal(0.0, 0.3))
            node["y"] += float(rng.normal(0.0, 0.3))
        gt = ({i: (n["t"], n["z"], n["y"], n["x"]) for i, n in nodes.items()}, gt[1], gt[2])
        final_nodes, final_edges, stats = ev.replay(ns, nodes, [*pre_edges, *added], stem)
        row = ev.score(ns, final_nodes, final_edges, gt)
        dump(root / "pre" / f"{stem}.pkl.gz", {"nodes_by_id": nodes, "edges": pre_edges})
        dump(root / "pre" / f"{stem}.added.pkl.gz", added)
        dump(root / "final" / f"{stem}.pkl.gz", {"nodes_by_id": final_nodes, "edges": final_edges,
                                                 "stats": dict(stats), "row": row})
        ids = np.array(sorted(nodes), dtype=np.int64)
        feats = rng.normal(0.0, 1.0, size=(len(ids), len(dnf.NODE_IMAGE_FEATURES))).astype(np.float32)
        np.savez_compressed(root / "node_features" / f"{stem}.npz", node_ids=ids, features=feats,
                            names=np.array(dnf.NODE_IMAGE_FEATURES))
        gts[stem] = gt
        rows[stem] = row
    dump(root / "gt.pkl.gz", gts)
    (root / "DIVDUMP_INDEX.json").write_text(json.dumps({
        "val_stems": stems, "films": {s: {} for s in stems},
        "constants": synth.CONSTANTS, "stopped_early_at": None,
    }))
    return rows


def test_external(ns: dict) -> None:
    print("\nexternal protocol (train on a crop dump, evaluate on each competition embryo)")
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        comp_dir, crop_dir = tmp / "comp", tmp / "crops"
        comp_rows = write_multi_dump(comp_dir, ns)
        write_multi_dump(crop_dir, ns, CROP_STEMS)
        comp, crops = ev.Dump.open(comp_dir), ev.Dump.open(crop_dir)
        comp_paths = tr.ensure_tables(ns, comp, tmp / "cache", comp.stems)
        crop_paths = tr.ensure_tables(ns, crops, tmp / "train_cache", crops.stems)

        results, fitted = tr.run_external(ns, crop_paths, crops.stems, comp, comp_paths)
        check("one result per competition embryo", set(results) == {"X-44b6", "X-6bba"}, f"{sorted(results)}")
        crop_rows = sum(int((ev.load_table(crop_paths[s])[1] >= 0).sum()) for s in CROP_STEMS)
        check("fitted on the external films' rows only", fitted["labelled_rows"] == crop_rows,
              f"{fitted['labelled_rows']} vs {crop_rows}")
        check("both embryos scored with the same model", results["X-44b6"]["model"] is results["X-6bba"]["model"])
        for embryo in ("44b6", "6bba"):
            stock_tp = sum(comp_rows[s]["div_tp"] for s in STEMS if s.startswith(embryo))
            check(f"stock arm on {embryo} equals the kernel's rows",
                  results[f"X-{embryo}"]["summary"]["stock"]["div_tp"] == stock_tp)

        out = tmp / "out"
        proc = subprocess.run([sys.executable, str(Path(tr.__file__)), "--dump", str(comp_dir),
                               "--cache", str(tmp / "cache"), "--train-dump", str(crop_dir),
                               "--train-cache", str(tmp / "train_cache"), "--out", str(out), "--final"],
                              capture_output=True, text=True)
        check("external CLI finishes (0 = gate pass, 2 = gate fail)", proc.returncode in (0, 2),
              proc.stdout[-1200:] + proc.stderr[-1200:])
        report = json.loads((out / "report.json").read_text()) if (out / "report.json").exists() else {}
        check("report records the external protocol and both embryos",
              report.get("protocol") == "external" and set(report.get("folds", {})) == {"X-44b6", "X-6bba"})
        manifest = json.loads((out / "RANKER_MANIFEST.json").read_text()) if (out / "RANKER_MANIFEST.json").exists() else {}
        crop_pos = sum(int((ev.load_table(crop_paths[s])[1] == 1).sum()) for s in CROP_STEMS)
        check("final model fitted on the crop dump only", manifest.get("positives") == crop_pos,
              f"{manifest.get('positives')} vs {crop_pos}")

        proc = subprocess.run([sys.executable, str(Path(tr.__file__)), "--dump", str(comp_dir),
                               "--cache", str(tmp / "cache"), "--train-dump", str(comp_dir),
                               "--out", str(tmp / "out_shared")], capture_output=True, text=True)
        check("a train dump sharing an embryo with the eval dump is refused",
              proc.returncode not in (0, 2) and "shares embryos" in proc.stdout + proc.stderr,
              proc.stdout[-600:] + proc.stderr[-600:])


def main() -> int:
    ns = ev.pipeline_namespace(synth.CONSTANTS)

    print("\nhelpers")
    threshold, f05 = tr.best_f05_threshold(np.array([1, 1, 0, 0]), np.array([0.9, 0.8, 0.7, 0.1]))
    check("F0.5 threshold admits both positives and no negative", threshold == 0.8 and f05 == 1.0,
          f"{threshold}, {f05}")

    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        dump_dir = tmp / "dump"
        kernel_rows = write_multi_dump(dump_dir, ns)
        dump = ev.Dump.open(dump_dir)
        paths = tr.ensure_tables(ns, dump, tmp / "cache", dump.stems)

        _cols, y, groups = tr.labelled_rows(paths, [s for s in STEMS if s.startswith("6bba")])
        expected = sum(int((ev.load_table(paths[s])[1] >= 0).sum()) for s in STEMS if s.startswith("6bba"))
        check("labelled rows gathered from the training embryo only", len(y) == expected and set(groups) <= {0, 1, 2})
        check("positives present in the training embryo", int((y == 1).sum()) >= 3)

        print("\nfold end to end")
        result = tr.run_fold(ns, dump, paths, "A")
        summary = result["summary"]
        check("all four variants scored", set(summary) == {"none", "stock", "ranker", "ranker_nosteal"})
        stock_tp = sum(kernel_rows[s]["div_tp"] for s in STEMS if s.startswith("44b6"))
        check("stock arm equals the kernel's own rows", summary["stock"]["div_tp"] == stock_tp,
              f"{summary['stock']['div_tp']} vs {stock_tp}")
        check("no-division arm finds no division", summary["none"]["div_tp"] == 0)
        check("selection chose a known feature set", result["selection"]["chosen"] in tr.FEATURE_SETS)
        check("fold result keeps its embryo labels", result["train_embryo"] == "6bba" and result["eval_embryo"] == "44b6")

        print("\nCLI")
        out = tmp / "out"
        proc = subprocess.run([sys.executable, str(Path(tr.__file__)), "--dump", str(dump_dir),
                               "--cache", str(tmp / "cache"), "--out", str(out), "--final"],
                              capture_output=True, text=True)
        check("CLI finishes (0 = gate pass, 2 = gate fail)", proc.returncode in (0, 2),
              proc.stdout[-1200:] + proc.stderr[-1200:])
        report = json.loads((out / "report.json").read_text()) if (out / "report.json").exists() else {}
        check("report covers folds A and B", set(report.get("folds", {})) == {"A", "B"})
        check("fold output unchanged: 'G-A fold A' still printed", "G-A fold A:" in proc.stdout)
        manifest_path = out / "RANKER_MANIFEST.json"
        check("final model and manifest written", (out / "division_ranker.pkl").exists() and manifest_path.exists())
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            check("manifest pins the feature code and the model",
                  len(manifest["division_features_sha256"]) == 64 and len(manifest["model_sha256"]) == 64)

    test_external(ns)

    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all train_division_ranker checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
