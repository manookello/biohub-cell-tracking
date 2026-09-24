"""Tests for build_detthr_notebook.py.

1. Only the intended lines differ from the pinned baseline (cells 0 and 1), and the
   structural lint passes.
2. Cell 0's environment, executed, satisfies cell 1's configuration guard, executed --
   the check a mismatched edit would fail at the top of the Kaggle run.
3. Out-of-range thresholds are refused.

    python test_detthr_notebook.py
"""

from __future__ import annotations

import difflib
import json
import os
import re
import sys

import build_detthr_notebook as builder
import test_notebooks

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> bool:
    print(f"  {'PASS' if condition else 'FAIL'}  {label} {'' if condition else detail}")
    if not condition:
        failures.append(label)
    return bool(condition)


def code_cells(path) -> list[str]:
    return ["".join(c["source"]) for c in json.loads(path.read_text(encoding="utf-8"))["cells"]
            if c["cell_type"] == "code"]


def main() -> int:
    threshold = 0.88
    builder.main(["--threshold", str(threshold)])
    slug, target, stage = builder.names(threshold)
    new, base = code_cells(target), code_cells(builder.BASE)
    check("same 12 code cells", len(new) == len(base) == 12)
    check("cells 2-11 verbatim", new[2:] == base[2:])
    changed = {i: [l for l in difflib.unified_diff(base[i].splitlines(), new[i].splitlines(), lineterm="", n=0)
                   if l[:1] in "+-" and not l.startswith(("+++", "---"))] for i in (0, 1)}
    check("cell 0: exactly the threshold and the sweep margin",
          sorted(changed[0]) == sorted([
              '+os.environ["BIOHUB_DET_THRESHOLD"] = "0.88"  # pinned 0.965; build_detthr_notebook.py '
              "(unetgate-calib, zs05)",
              '+os.environ["BIOHUB_PPSWEEP_SELECT_MARGIN"] = "99"',
              '-os.environ["BIOHUB_DET_THRESHOLD"] = "0.965"',
              '-os.environ["BIOHUB_PPSWEEP_SELECT_MARGIN"] = "0.001"']), f"{changed[0]}")
    check("cell 1: exactly the guard's threshold and margin",
          sorted(changed[1]) == sorted(['+    "BIOHUB_DET_THRESHOLD": 0.88,', '-    "BIOHUB_DET_THRESHOLD": 0.965,',
                                        '+    "BIOHUB_PPSWEEP_SELECT_MARGIN": 99,']), f"{changed[1]}")

    saved = dict(os.environ)
    try:
        env_lines = [l for l in new[0].splitlines() if re.match(r'\s*os\.environ\["BIOHUB_[A-Z0-9_]+"\] = ', l)]
        exec("import os\n" + "\n".join(l.strip() for l in env_lines), {})
        try:
            exec(new[1], {"__name__": "guard"})
            check("cell 0's environment passes cell 1's configuration guard", True)
        except RuntimeError as exc:
            check("cell 0's environment passes cell 1's configuration guard", False, str(exc))
        os.environ["BIOHUB_DET_THRESHOLD"] = "0.965"
        try:
            exec(new[1], {"__name__": "guard"})
            check("the guard rejects the old threshold", False, "no exception")
        except RuntimeError as exc:
            check("the guard rejects the old threshold", "BIOHUB_DET_THRESHOLD" in str(exc))
    finally:
        os.environ.clear()
        os.environ.update(saved)

    before = len(test_notebooks.failures)
    test_notebooks.test_cells(target)
    check("structural lint passes", len(test_notebooks.failures) == before)
    meta = json.loads((stage / "kernel-metadata.json").read_text())
    check("kernel metadata: own slug, GPU, the three pilkwang datasets, no kernel inputs",
          meta["id"] == f"{builder.OWNER}/{slug}" and meta["enable_gpu"] and meta["kernel_sources"] == []
          and meta["dataset_sources"] == builder.unetft.DATASET_SOURCES)
    for bad in ("0.965", "0.97", "0.5"):
        try:
            builder.main(["--threshold", bad])
            check(f"threshold {bad} refused", False, "no exception")
        except SystemExit:
            check(f"threshold {bad} refused", True)
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all detthr checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
