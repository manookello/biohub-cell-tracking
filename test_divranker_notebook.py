"""Tests for build_divranker_notebook.py: build it, then run the whole notebook locally.

The kernel runs unattended for hours on Kaggle CPU, so it is executed here end to
end -- every cell, in order, as one namespace -- against the synthetic dumps from
test_train_division_ranker.py, with /kaggle/working and /kaggle/input redirected to
a temp directory.

1. External protocol (the build default): a competition dump (44b6 + 6bba) and a
   crop dump (zs03 + zs04) mounted side by side. Both gates and both table steps
   must run, the ranker must fit on the crops and report each competition embryo,
   and the caches must be cleaned out of the output.
2. A corrupted crop dump: its gate fails, training is skipped, and the notebook still
   finishes with a summary instead of raising.
3. No crop dump mounted: setup refuses to start, before any work, rather than
   silently running the embryo folds.
4. Fold protocol (EXTERNAL = False): the v2 behaviour, both folds on one dump.

    python test_divranker_notebook.py
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
import pickle
import sys
import tempfile
from pathlib import Path

import build_divranker_notebook as builder
import eval_division_holdout as ev
import test_notebooks
import test_train_division_ranker as synthetic

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> bool:
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label} {detail}")
        failures.append(label)
    return bool(condition)


def run_notebook(working: Path, input_root: Path) -> dict:
    nb = json.loads(builder.TARGET.read_text(encoding="utf-8"))
    ns: dict = {"__name__": "__main__"}
    os.environ["DIVRANKER_WORKING"] = str(working)
    os.environ["DIVRANKER_INPUT"] = str(input_root)
    try:
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                exec(compile("".join(cell["source"]), "<divranker notebook>", "exec"), ns)
    finally:
        os.environ.pop("DIVRANKER_WORKING", None)
        os.environ.pop("DIVRANKER_INPUT", None)
    return ns


def mount(root: Path, ns_eval: dict, crops: bool = True) -> tuple[Path, Path | None]:
    comp = root / "notebooks" / "amosokello451" / "biohub-divdump" / "divdump"
    synthetic.write_multi_dump(comp, ns_eval)
    crop = None
    if crops:
        crop = root / "notebooks" / "amosokello451" / "biohub-divdump-crops" / "divdump"
        synthetic.write_multi_dump(crop, ns_eval, synthetic.CROP_STEMS)
    return comp, crop


def test_build() -> None:
    print("\nbuild (external protocol)")
    builder.main()
    nb = json.loads(builder.TARGET.read_text(encoding="utf-8"))
    setup = "".join(nb["cells"][1]["source"])
    payload = json.loads(setup.split('EMBEDDED = json.loads(r"""', 1)[1].split('""")', 1)[0])
    for name, path in builder.EMBEDDED.items():
        entry = payload.get(name, {})
        check(f"embedded {name} is the file on disk",
              entry.get("sha256") == hashlib.sha256(path.read_bytes()).hexdigest()
              and base64.b64decode(entry.get("b64", "")) == path.read_bytes())
    meta = json.loads((builder.STAGE_DIR / "kernel-metadata.json").read_text())
    check("CPU kernel mounting the competition dump and the crop dump",
          meta["enable_gpu"] is False and meta["kernel_sources"] == [builder.DUMP_KERNEL, builder.CROPS_DUMP_KERNEL])
    check("external protocol baked in", "EXTERNAL = True" in setup)
    before = len(test_notebooks.failures)
    test_notebooks.test_cells(builder.TARGET)
    check("structural lint passes", len(test_notebooks.failures) == before, f"{test_notebooks.failures[before:]}")


def test_external_runs(ns_eval: dict) -> None:
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)

        print("\nfull notebook run: competition dump + crop dump")
        mount(tmp / "input", ns_eval)
        run_notebook(tmp / "working", tmp / "input")
        out = tmp / "working" / "divranker"
        summary = json.loads((out / "RUN_SUMMARY.json").read_text())
        check("protocol recorded as external", summary["protocol"] == "external")
        check("both replay gates passed", summary["replay_gate_passed"] is True
              and summary["steps"]["replay_gate"]["returncode"] == 0
              and summary["steps"]["replay_gate_train"]["returncode"] == 0, f"{summary['steps'].keys()}")
        check("both table steps succeeded", summary["steps"]["tables"]["returncode"] == 0
              and summary["steps"]["tables_train"]["returncode"] == 0)
        check("ranker ran and reported G-A", summary["gate_G_A"] in ("PASS", "FAIL"), f"{summary['gate_G_A']}")
        check("each competition embryo summarised", set(summary.get("folds", {})) == {"X-44b6", "X-6bba"},
              f"{sorted(summary.get('folds', {}))}")
        manifest = json.loads((out / "RANKER_MANIFEST.json").read_text()) if (out / "RANKER_MANIFEST.json").exists() else {}
        report = json.loads((out / "report.json").read_text()) if (out / "report.json").exists() else {}
        check("final model trained on the crop dump", report.get("protocol") == "external"
              and "biohub-divdump-crops" in str(report.get("train_dump")) and manifest.get("positives", 0) > 0)
        check("model, manifest and both reachability files written",
              all((out / n).exists() for n in ("division_ranker.pkl", "RANKER_MANIFEST.json",
                                               "reachability.json", "reachability_train.json")))
        check("table caches and embedded sources cleaned out of the output",
              not any((tmp / "working" / d).exists() for d in ("divtables", "divtables_train", "divranker_src")))

        print("\nfull notebook run: corrupted crop dump")
        _comp, crop = mount(tmp / "bad_input", ns_eval)
        victim = crop / "final" / f"{synthetic.CROP_STEMS[0]}.pkl.gz"
        with gzip.open(victim, "rb") as handle:
            final = pickle.load(handle)
        final["edges"] = final["edges"][:-1]
        with gzip.open(victim, "wb") as handle:
            pickle.dump(final, handle, protocol=4)
        try:
            run_notebook(tmp / "bad_working", tmp / "bad_input")
            raised = None
        except Exception as exc:  # the notebook must never raise past setup
            raised = exc
        check("a failing crop gate does not raise", raised is None, f"{raised!r}")
        bad = json.loads((tmp / "bad_working" / "divranker" / "RUN_SUMMARY.json").read_text())
        check("crop gate recorded as failed, competition gate still passed",
              bad["replay_gate_passed"] is False and bad["steps"]["replay_gate"]["returncode"] == 0
              and bad["steps"]["replay_gate_train"]["returncode"] != 0)
        check("training skipped behind the failed gate",
              bad["gate_G_A"] == "NOT_RUN" and "skipped" in bad["steps"]["ranker"])

        print("\nsetup with no crop dump mounted")
        mount(tmp / "no_crops", ns_eval, crops=False)
        try:
            run_notebook(tmp / "no_crops_working", tmp / "no_crops")
            message = None
        except RuntimeError as exc:
            message = str(exc)
        check("refuses to start instead of falling back to folds", message is not None and "no crop dump" in message,
              f"{message!r}")
        check("nothing ran", not (tmp / "no_crops_working" / "divranker" / "RUN_SUMMARY.json").exists())


def test_fold_protocol(ns_eval: dict) -> None:
    print("\nfold protocol (EXTERNAL = False)")
    builder.EXTERNAL = False
    try:
        builder.main()
        meta = json.loads((builder.STAGE_DIR / "kernel-metadata.json").read_text())
        check("fold build mounts the competition dump only", meta["kernel_sources"] == [builder.DUMP_KERNEL])
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            mount(tmp / "input", ns_eval, crops=False)
            run_notebook(tmp / "working", tmp / "input")
            summary = json.loads((tmp / "working" / "divranker" / "RUN_SUMMARY.json").read_text())
            check("fold run: protocol, gate, both folds",
                  summary["protocol"] == "embryo_folds" and summary["replay_gate_passed"] is True
                  and set(summary.get("folds", {})) == {"A", "B"}, f"{summary.get('protocol')} {sorted(summary.get('folds', {}))}")
    finally:
        builder.EXTERNAL = True
        builder.main()  # leave the staged kernel in the external configuration


def main() -> int:
    test_build()
    ns_eval = ev.pipeline_namespace(synthetic.synth.CONSTANTS)
    test_external_runs(ns_eval)
    test_fold_protocol(ns_eval)
    meta = json.loads((builder.STAGE_DIR / "kernel-metadata.json").read_text())
    check("staged kernel left in the external configuration",
          meta["kernel_sources"] == [builder.DUMP_KERNEL, builder.CROPS_DUMP_KERNEL])
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all divranker notebook checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
