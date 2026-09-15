"""Structural tests for build_zebrahub_crops_notebook.py.

The kernel needs the internet, zarr 3, geff and tracksdata, none of which exist on
this machine, so its I/O runs for the first time on Kaggle behind an in-kernel
smoke step. What is checked here:

1. The build succeeds, cells 0-3 are the baseline's verbatim, the embedded crop
   module is byte-identical to zebrahub_crops.py, and the structural lint passes.
2. The kernel is CPU-only with internet on and the wheels' datasets mounted.
3. Every film in the plan has dense tracks, every window fits its film (checked
   against the array lengths measured on 2026-09-13), and the projected output
   stays well inside Kaggle's 20 GB output limit.
4. The cell that processes a window really deletes a half-written crop and gates
   the run on the smoke result.

    python test_zebrahub_crops_notebook.py
"""

from __future__ import annotations

import base64
import json
import re
import sys

import build_zebrahub_crops_notebook as builder
import test_notebooks
import zebrahub_crops as zc

failures: list[str] = []

# Frame counts read from each film's .zarray on 2026-09-13.
FILM_FRAMES = {"ZSNS001": 791, "ZSNS001_tail": 791, "ZSNS003": 515, "ZSNS004": 600, "ZSNS005": 600}
MB_PER_CROP_FRAME = 4.0  # 64x256x256 uint16 is 8.4 MB raw; blosc zstd roughly halves it


def check(label: str, condition: bool, detail: str = "") -> bool:
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label} {detail}")
        failures.append(label)
    return bool(condition)


def main() -> int:
    print("\nbuild")
    builder.main()
    nb = json.loads(builder.TARGET.read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    base = json.loads(builder.BASE.read_text(encoding="utf-8"))
    base_code = ["".join(c["source"]) for c in base["cells"] if c["cell_type"] == "code"]
    check("cells 0-3 verbatim", code[:4] == base_code[:4])
    blob = re.search(r'_zh_base64\.b64decode\("([A-Za-z0-9+/=]+)"\)', code[4])
    check("embedded crop module is the file on disk",
          blob is not None and base64.b64decode(blob.group(1)) == builder.MODULE.read_bytes())
    # v1 died on Kaggle executing exactly these lines: exec of a dataclass module that
    # was never put in sys.modules. Run the cell's own loader, not an import.
    loader = code[4][: code[4].index("ZH_PLAN = ")]
    sys.modules.pop("zebrahub_crops", None)
    try:
        ns: dict = {"__name__": "notebook", "sys": sys, "json": json}
        exec(compile(loader, "<zebrahub cell 4 loader>", "exec"), ns)
        loaded = callable(getattr(ns["zc"], "crop_labels", None))
        error = ""
    except Exception as exc:
        loaded, error = False, repr(exc)
    check("the cell's embedded-module loader executes", loaded, error)
    before = len(test_notebooks.failures)
    test_notebooks.test_cells(builder.TARGET)
    check("structural lint passes", len(test_notebooks.failures) == before, f"{test_notebooks.failures[before:]}")

    print("\nkernel settings")
    meta = json.loads((builder.STAGE_DIR / "kernel-metadata.json").read_text())
    check("CPU kernel with internet on", meta["enable_gpu"] is False and meta["enable_internet"] is True)
    check("wheel datasets mounted", set(builder.DATASET_SOURCES) <= set(meta["dataset_sources"]))

    print("\nplan")
    check("every planned film has dense tracks", all(p["film"] in zc.FILMS for p in builder.PLAN))
    check("every window fits inside its film",
          all(0 <= t0 and t0 + p["window_len"] <= FILM_FRAMES[p["film"]]
              for p in builder.PLAN for t0 in p["window_starts"]))
    frames = sum(len(p["window_starts"]) * p["n_boxes"] * p["window_len"] for p in builder.PLAN)
    projected_gb = frames * MB_PER_CROP_FRAME / 1024
    check(f"projected output {projected_gb:.1f} GB stays under 15 GB", projected_gb < 15.0)
    embryos = {zc.FILMS[p["film"]]["embryo"] for p in builder.PLAN}
    check("at least three distinct external embryos planned", len(embryos) >= 3, f"{sorted(embryos)}")

    print("\nsafety wiring")
    run_cell = next(c for c in code if "if ZH_SMOKE_OK:" in c)
    check("the run is gated on the smoke step", run_cell.lstrip().splitlines()[1].startswith("if ZH_SMOKE_OK:"))
    check("a failed window deletes its partial crops", "shutil.rmtree(ZH_OUT" in run_cell.replace("_zh_", ""))
    summary_cell = code[-1]
    check("invalid crops are removed before the output is kept", "invalid_removed" in summary_cell)

    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all zebrahub crops notebook checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
