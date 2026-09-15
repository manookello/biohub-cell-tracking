"""Tests for build_divdump_crops_notebook.py.

1. The build: every divdump patch plus the staging patch lands once, the staging runs
   before the validator selects films, the staged kernel mounts the crops, and the
   notebook passes the structural lint.
2. The staging patch, executed against a fake crops mount: usable crops are staged in
   competition layout; ZSNS001, invalid and incomplete crops are not; a repeat run
   starts from a clean directory.
3. The original divdump build is untouched by this builder's module-global swap.

    python test_divdump_crops_notebook.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import build_divdump_crops_notebook as builder
import build_divdump_notebook as dd
import test_notebooks

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> bool:
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label} {detail}")
        failures.append(label)
    return bool(condition)


def test_build() -> list[str]:
    print("\nbuild")
    dd_target_before = dd.TARGET.read_bytes() if dd.TARGET.exists() else None
    builder.main()
    nb = json.loads(builder.TARGET.read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    check("14 code cells (12 + dump + final)", len(code) == 14, f"got {len(code)}")
    check("divdump module globals restored",
          dd.TARGET.name == "biohub-divdump.ipynb" and dd.SLUG == "biohub-divdump" and len(dd.PATCHES) == 5)
    check("divdump's own notebook not overwritten",
          dd_target_before is None or dd.TARGET.read_bytes() == dd_target_before)
    meta = json.loads((builder.STAGE_DIR / "kernel-metadata.json").read_text())
    check("GPU kernel, crops mounted, slug", meta["enable_gpu"] is True
          and meta["kernel_sources"] == [builder.CROPS_KERNEL] and meta["id"].endswith("/biohub-divdump-crops"))
    check("staged notebook matches", (builder.STAGE_DIR / builder.TARGET.name).read_bytes() == builder.TARGET.read_bytes())
    before = len(test_notebooks.failures)
    test_notebooks.test_cells(builder.TARGET)
    check("structural lint passes", len(test_notebooks.failures) == before, f"{test_notebooks.failures[before:]}")
    return code


def staging_block(code: list[str]) -> str:
    cell = next(c for c in code if 'TRAIN_DIR = WORKING_DIR / "zh_train"' in c)
    start = cell.index("# divdump-crops:")
    end = cell.index('raise RuntimeError("no usable crops staged")') + len('raise RuntimeError("no usable crops staged")')
    return cell[start:end] + "\n"


def test_staging(code: list[str]) -> None:
    print("\nstaging patch executed against a fake crops mount")
    block = staging_block(code)
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        root = tmp / "input" / "notebooks" / "amosokello451" / "biohub-zebrahub-crops" / "zebrahub_dense"
        root.mkdir(parents=True)
        crops = {
            "zs01_zsns001tail_a": {"film": "ZSNS001_tail", "validation": {"ok": True}},
            "zs01_zsns001_b": {"film": "ZSNS001", "validation": {"ok": True}},
            "zs03_zsns003_c": {"film": "ZSNS003", "validation": {"ok": False}},
            "zs04_zsns004_d": {"film": "ZSNS004", "validation": {"ok": True}},
            "zs05_zsns005_e": {"film": "ZSNS005", "validation": {"ok": True}},
        }
        for stem in ("zs01_zsns001tail_a", "zs01_zsns001_b", "zs03_zsns003_c", "zs05_zsns005_e"):
            for suffix in (".zarr", ".geff"):
                (root / f"{stem}{suffix}").mkdir()
                (root / f"{stem}{suffix}" / "zarr.json").write_text("{}")
        (root / "CROPS_MANIFEST.json").write_text(json.dumps({"crops": crops}))
        work = tmp / "work"
        work.mkdir()

        def run() -> dict:
            ns = {"json": json, "os": os, "Path": Path, "WORKING_DIR": work}
            os.environ["BIOHUB_DDC_INPUT_ROOT"] = str(tmp / "input")
            try:
                exec(compile(block, "<crops staging>", "exec"), ns)
            finally:
                os.environ.pop("BIOHUB_DDC_INPUT_ROOT", None)
            return ns

        ns = run()
        staged = ns["ZH_STAGED"]
        check("usable crops staged, zs05 included", staged["crops"] == ["zs01_zsns001tail_a", "zs05_zsns005_e"], f"{staged}")
        check("ZSNS001 excluded, tail kept", staged["excluded"] == ["zs01_zsns001_b"])
        check("invalid and incomplete crops skipped",
              staged["invalid"] == ["zs03_zsns003_c"] and staged["missing"] == ["zs04_zsns004_d"])
        names = sorted(p.name for p in ns["TRAIN_DIR"].iterdir())
        check("competition layout: one .zarr and one .geff per crop",
              names == ["zs01_zsns001tail_a.geff", "zs01_zsns001tail_a.zarr", "zs05_zsns005_e.geff", "zs05_zsns005_e.zarr"],
              f"{names}")
        check("staged entries resolve to the crop contents",
              (ns["TRAIN_DIR"] / "zs05_zsns005_e.zarr" / "zarr.json").exists())
        check("staging record written", json.loads((work / "zh_train_staged.json").read_text()) == staged)
        ns = run()
        check("a repeat run restages cleanly", len(list(ns["TRAIN_DIR"].iterdir())) == 4)

        empty = tmp / "empty"
        empty.mkdir()
        os.environ["BIOHUB_DDC_INPUT_ROOT"] = str(empty)
        try:
            exec(compile(block, "<crops staging>", "exec"), {"json": json, "os": os, "Path": Path, "WORKING_DIR": work})
            raised = False
        except RuntimeError:
            raised = True
        finally:
            os.environ.pop("BIOHUB_DDC_INPUT_ROOT", None)
        check("no crops mount fails fast, before any GPU work", raised)


def main() -> int:
    code = test_build()
    test_staging(code)
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all divdump-crops checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
