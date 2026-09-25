"""Tests for build_coordhead_submit_notebook.py.

1. Only the head-locating line of cell 4 changes; every other cell is the pinned 0.953
   verbatim; the structural lint passes; the public head dataset is unmounted and ours is.
2. The inserted lines, executed against a fake /kaggle/input: the right file is found,
   and a file with a different sha256 is refused before the pipeline can use it.

    python test_coordhead_submit_notebook.py
"""

from __future__ import annotations

import difflib
import json
import sys
import tempfile
from pathlib import Path

import build_coordhead_submit_notebook as builder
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


def main() -> int:
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        head = tmp / "coordhead_test.pt"
        head.write_bytes(b"our head bytes")
        dataset = f"{builder.OWNER}/biohub-coordhead-test"
        builder.main(["--head", str(head), "--dataset", dataset])
        slug, target, stage = builder.names(dataset)
        new, base = code_cells(target), code_cells(builder.BASE)
        check("same code cells; all but cell 4 verbatim",
              len(new) == len(base) and all(new[i] == base[i] for i in range(len(base)) if i != 4))
        removed = [l for l in difflib.unified_diff(base[4].splitlines(), new[4].splitlines(), lineterm="", n=0)
                   if l.startswith("-") and not l.startswith("---")]
        check("cell 4: only the head-locating line is replaced", removed == ["-" + builder.C4_OLD.rstrip("\n")], f"{removed}")
        before = len(test_notebooks.failures)
        test_notebooks.test_cells(target)
        check("structural lint passes", len(test_notebooks.failures) == before)
        meta = json.loads((stage / "kernel-metadata.json").read_text())
        check("public head unmounted, ours mounted, pilkwang packs kept",
              builder.PUBLIC_HEAD_DATASET not in meta["dataset_sources"] and dataset in meta["dataset_sources"]
              and sum(d.startswith("pilkwang/") for d in meta["dataset_sources"]) == 3)

        start = new[4].index("# Our own coordinate head")
        end = new[4].index("os.environ['V1284_HEAD']")
        snippet = new[4][start:end].replace("Path('/kaggle/input')", "Path(INPUT)")
        mount = tmp / "input" / "datasets" / builder.OWNER / "biohub-coordhead-test"
        mount.mkdir(parents=True)
        (mount / head.name).write_bytes(head.read_bytes())
        ns = {"Path": Path, "os": __import__("os"), "INPUT": str(tmp / "input")}
        exec(snippet, ns)
        check("finds our head under the dataset mount", ns["_myhead"] == [mount / head.name])
        (mount / head.name).write_bytes(b"someone else's head")
        try:
            exec(snippet, {"Path": Path, "os": __import__("os"), "INPUT": str(tmp / "input")})
            check("a different head file is refused", False, "no exception")
        except RuntimeError as exc:
            check("a different head file is refused", "sha256 mismatch" in str(exc))
        for path in (target, target.parent / f"{slug}.kernel-metadata.json"):
            path.unlink()
        for path in stage.iterdir():
            path.unlink()
        stage.rmdir()
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all coordhead-submit checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
