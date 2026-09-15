"""Tests for build_dctrain_notebook.py.

The DeepCenter run spends hours of GPU before it reports anything, so the parts
that can be wrong without a GPU are checked here:

1. The build itself: seeds hold out the embryos they claim, the embedded trainer
   decodes to the sha256-pinned bytes, the embedded driver is DRIVER_SRC.
2. The driver's epoch control, run for real against a fake trainer that writes
   the same history.csv the real one does: early stopping on patience, the
   max-epochs stop, the budget stop, and a trainer failure propagating as a
   non-zero exit instead of a silently short run.

    python test_dctrain_notebook.py
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import build_dctrain_notebook as builder

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> bool:
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label} {detail}")
        failures.append(label)
    return bool(condition)


FAKE_TRAINER = '''
import argparse
import csv
import sys
from pathlib import Path

BEST = {best}
FAIL_AT = {fail_at}

parser = argparse.ArgumentParser()
parser.add_argument("--output-dir", required=True)
parser.add_argument("--epochs", type=int, required=True)
parser.add_argument("--resume", action="store_true")
parser.add_argument("--overwrite", action="store_true")
args, _unknown = parser.parse_known_args()

out = Path(args.output_dir)
out.mkdir(parents=True, exist_ok=True)
history_path = out / "history.csv"
rows = list(csv.DictReader(history_path.open())) if history_path.exists() else []
if args.resume and not rows:
    sys.exit(3)  # the real trainer refuses --resume without checkpoint_last.pt
if not args.resume and rows:
    sys.exit(4)  # a fresh start must never find an old run
for epoch in range(len(rows) + 1, args.epochs + 1):
    if epoch == FAIL_AT:
        sys.exit(7)
    val = 0.1 + 0.01 * abs(epoch - BEST)
    rows.append({{"epoch": epoch, "train_loss": 0.5, "val_loss": val, "score": -val, "minutes": 0.001}})
with history_path.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "val_loss", "score", "minutes"])
    writer.writeheader()
    writer.writerows(rows)
'''


def run_driver(tmp: Path, name: str, *, best: int, fail_at: int, budget: float,
               max_epochs: int, chunk: int, patience: int) -> tuple[int, dict]:
    trainer = tmp / f"fake_trainer_{name}.py"
    trainer.write_text(FAKE_TRAINER.format(best=best, fail_at=fail_at))
    driver = tmp / "dc_driver.py"
    driver.write_text(builder.DRIVER_SRC)
    out = tmp / name
    result = subprocess.run(
        [sys.executable, str(driver),
         "--trainer", str(trainer), "--data-dir", str(tmp), "--output-dir", str(out),
         "--seed", "1", "--budget-min", str(budget), "--max-epochs", str(max_epochs),
         "--chunk-epochs", str(chunk), "--patience-epochs", str(patience),
         "--train-args", json.dumps(["--learning-rate", "1e-4"])],
        capture_output=True, text=True,
    )
    status_path = tmp / f"{name}_driver_status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    return result.returncode, status


def test_build() -> None:
    print("\nbuild")
    builder.main()
    for run in builder.RUNS:
        check(f"seed {run['seed']} holds out {run['val_embryo']}",
              builder.held_out_embryo(run["seed"]) == run["val_embryo"])

    nb = json.loads(builder.TARGET.read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    config = next(c for c in code if "DC_TRAINER_SHA256" in c)
    blobs = re.findall(r'_dc_base64\.b64decode\("([A-Za-z0-9+/=]+)"\)', config)
    check("two embedded payloads (trainer, driver)", len(blobs) == 2, f"found {len(blobs)}")
    if len(blobs) == 2:
        check("embedded trainer is the pinned bytes",
              hashlib.sha256(base64.b64decode(blobs[0])).hexdigest() == builder.TRAINER_SHA256)
        check("embedded driver is DRIVER_SRC",
              base64.b64decode(blobs[1]).decode("utf-8") == builder.DRIVER_SRC)

    base = json.loads(builder.BASE.read_text(encoding="utf-8"))
    base_code = ["".join(c["source"]) for c in base["cells"] if c["cell_type"] == "code"]
    check("first four code cells are the baseline's, verbatim",
          code[:builder.BASE_CODE_CELLS] == base_code[:builder.BASE_CODE_CELLS])
    staged = builder.STAGE_DIR / builder.TARGET.name
    check("staged copy matches the built notebook",
          staged.exists() and staged.read_bytes() == builder.TARGET.read_bytes())
    meta = json.loads((builder.STAGE_DIR / "kernel-metadata.json").read_text())
    check("staged metadata points at this notebook and slug",
          meta["code_file"] == builder.TARGET.name and meta["id"].endswith("/" + builder.SLUG))
    check("DeepCenter dataset is mounted",
          "pilkwang/biohub-deepcenter-unet3d-center-prior-v1" in meta["dataset_sources"])


def test_driver() -> None:
    print("\ndriver epoch control (fake trainer)")
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)

        rc, status = run_driver(tmp, "patience", best=4, fail_at=0, budget=1000,
                                max_epochs=50, chunk=2, patience=3)
        check("patience: exits 0", rc == 0, f"rc={rc}")
        check("patience: stops 3 epochs after the best (epoch 7)",
              status.get("epochs_completed") == 7, f"{status.get('epochs_completed')}")
        check("patience: reports best epoch 4", status.get("best_epoch") == 4)
        check("patience: status says early_stop",
              str(status.get("status", "")).startswith("early_stop"), f"{status.get('status')}")
        check("patience: first call trains exactly one epoch",
              status.get("calls", [{}])[0].get("to") == 1)

        rc, status = run_driver(tmp, "maxep", best=100, fail_at=0, budget=1000,
                                max_epochs=5, chunk=2, patience=50)
        check("max epochs: stops at 5", rc == 0 and status.get("epochs_completed") == 5,
              f"rc={rc} epochs={status.get('epochs_completed')}")
        check("max epochs: status", status.get("status") == "max_epochs", f"{status.get('status')}")

        rc, status = run_driver(tmp, "budget", best=100, fail_at=0, budget=0.0,
                                max_epochs=50, chunk=5, patience=50)
        check("budget: stops after the timing epoch", rc == 0 and status.get("epochs_completed") == 1,
              f"rc={rc} epochs={status.get('epochs_completed')}")
        check("budget: status", status.get("status") == "budget", f"{status.get('status')}")

        rc, status = run_driver(tmp, "failure", best=100, fail_at=3, budget=1000,
                                max_epochs=50, chunk=5, patience=50)
        check("trainer failure: driver exits non-zero", rc != 0, f"rc={rc}")
        check("trainer failure: recorded in status",
              str(status.get("status", "")).startswith("trainer_failed"), f"{status.get('status')}")


def test_compare_cell_never_raises() -> None:
    """v1 errored on Kaggle and Kaggle kept nothing, not even its log. The comparison
    cell must record an exception and let the notebook finish."""
    print("\ncompare cell records failures instead of raising")
    ns = {
        "__name__": "notebook", "json": json, "Path": Path,
        "DC_RUNS": builder.RUNS, "DC_FAILED": {}, "DC_SHIPPED": {}, "DC_EVAL_FRAMES": 4,
        "DC_TRAINER_PATH": Path(tempfile.gettempdir()) / "no_such_dc_trainer_for_test.py",
        "DC_TRAIN_DIR": Path("."), "DC_ROOT": Path("."),
    }
    try:
        exec(compile(builder.CELL_COMPARE, "<compare cell>", "exec"), ns)
        raised = None
    except Exception as exc:  # the point of the test is that this never happens
        raised = exc
    check("the cell does not raise", raised is None, f"{raised!r}")
    check("the failure is recorded", "compare" in ns["DC_FAILED"] and "traceback" in ns["DC_FAILED"]["compare"])
    check("defaults survive for the packaging cell",
          ns.get("DC_COMPARE") == {} and ns.get("DC_SHIPPED_TRAIN_EMBRYOS") == [])


def main() -> int:
    test_build()
    test_compare_cell_never_raises()
    test_driver()
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all dctrain checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
