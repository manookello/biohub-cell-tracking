"""DeepCenter v2, step B1: retrain the center prior with one embryo held out.

Source cells: baselines/baseline-0947-harmonic-fusion.ipynb (public LB 0.947),
code cells 0-3 only -- the config, guard, constants and offline-dependency cells,
verbatim, because the trainer's readers need the zarr/tracksdata/blosc2 wheels
those cells install.

Why
---

The shipped DeepCenter (`pilkwang/biohub-deepcenter-unet3d-center-prior-v1`) was
trained by `train_full_frame_center_detector.py`, whose `split_samples` holds out
a whole EMBRYO (the stem prefix). With the shipped `--seed 2026` the held-out
embryo is `6bba`, so the prior every 0.94x kernel mounts learned from the sparse
`44b6` embryo alone (0.8% annotated, 26 divisions). Its held-out loss bottomed at
epoch 2 (0.045) and climbed to 0.317 by epoch 500 at lr 1e-3 with no gradient
clipping, no weight decay and no intensity jitter. That is cross-embryo
overfitting, and the private test is a third embryo.

What this runs
--------------

Two regularised retrains, concurrently, one per T4 of a single session:

    s2026_val6bba   --seed 2026   trains on 44b6, validates on 6bba (shipped split)
    s5_val44b6      --seed 5      trains on 6bba, validates on 44b6 (the reverse)

Each runs the UNCHANGED trainer (sha256-pinned, embedded from archive.zip) under
a driver that times the first epoch, resumes in chunks while the wall-clock
budget allows, and stops once the held-out score has not improved for
PATIENCE_EPOCHS. The trainer is never patched; the driver only chooses --epochs.

Afterwards the shipped best.pt (epoch 2) and checkpoint_last.pt (epoch 500) are
re-scored with the SAME code on the SAME held-out frames as ours, so there is no
code or frame drift between the arms. The shipped model never saw 6bba, so
s2026_val6bba is an honest comparison; on s5_val44b6 the shipped model trained on
the validation embryo, and the result is flagged as such rather than hidden.

Gate G-B: on s2026_val6bba our best.pt must beat the shipped best.pt on BOTH the
held-out weighted-BCE loss and the max sparse F1. s5_val44b6 must not diverge.

Measurement only: writes no submission.csv.

Never hand-edit the generated notebook; re-run this instead.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import random
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "baselines" / "baseline-0947-harmonic-fusion.ipynb"
BASE_SHA256 = "c08dda4a20b2164a5ce64c36c71f3ad740e572edc4bbaf083ce9b9ef0b4e18be"
BASE_CODE_CELLS = 4  # config, guard, constants, dependencies/artifacts

PACK = ROOT / "archive.zip"
TRAINER_MEMBER = "source_scripts/train_full_frame_center_detector.py"
# ARTIFACT_MANIFEST.json of both the support pack and the DeepCenter dataset.
TRAINER_SHA256 = "96f39e25901fc3f728d08d945efa62c5eac28d4ef771d71889053b65396cde5e"

TARGET = ROOT / "biohub-dctrain.ipynb"
STAGE_DIR = ROOT / "kaggle_push" / "dctrain"
SLUG = "biohub-dctrain"
TITLE = "Biohub dctrain"

DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
)

DATASET_SOURCES = [
    "pilkwang/biohub-deepcenter-unet3d-center-prior-v1",
    "pilkwang/biohub-temporal-unet3d-seed314159-v1",
    "pilkwang/biohub-tracking-support-pack-50ep-v1",
]

# The comparators, from the DeepCenter dataset's ARTIFACT_MANIFEST.json.
SHIPPED_SHA256 = {
    "best.pt": "8040999a92f6b7bbd98fa8cf458141e045c0f9ad7c936bdb3b18e1f7edafe2a0",
    "checkpoint_last.pt": "8164d1ffa07f87e0506027a0392edeab7939a32bd5e3f756377c0d72885cf127",
}

EMBRYOS = ("44b6", "6bba")
RUNS = [
    {"name": "s2026_val6bba", "seed": 2026, "val_embryo": "6bba", "gpu": 0},
    {"name": "s5_val44b6", "seed": 5, "val_embryo": "44b6", "gpu": 1},
]

# Everything else stays at the shipped defaults (geometry, loss weights,
# normalisation), so the only differences from the shipped run are these.
TRAIN_ARGS = [
    "--learning-rate", "1e-4",        # shipped 1e-3: best at epoch 2, then diverged
    "--weight-decay", "1e-4",         # shipped 0
    "--grad-clip-norm", "1.0",        # shipped none
    "--brightness-jitter", "0.2",     # shipped 0; the test embryo's intensity is unseen
    "--frames-per-movie", "40",       # shipped 0 (all 100); halves the epoch, fixed subset
    "--batch-size", "8",
    "--num-workers", "2",             # two concurrent runs share the session's CPUs
    "--val-batches", "24",
]
BUDGET_MIN = 240.0
MAX_EPOCHS = 80
CHUNK_EPOCHS = 5
PATIENCE_EPOCHS = 10
EVAL_FRAMES = 360

DRIVER_SRC = r'''"""Budgeted, chunked, early-stopped driver for train_full_frame_center_detector.py.

The trainer is run unchanged. This wrapper only decides how many epochs to ask
for: it runs one epoch to measure the cost, then resumes in chunks while the
wall-clock budget allows, and stops once the held-out score has not improved for
--patience-epochs epochs.
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path


def read_history(path):
    if not path.exists():
        return []
    rows = []
    with path.open() as handle:
        for row in csv.DictReader(handle):
            try:
                rows.append({key: float(value) for key, value in row.items()})
            except (TypeError, ValueError):
                continue
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trainer", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--budget-min", type=float, required=True)
    parser.add_argument("--max-epochs", type=int, required=True)
    parser.add_argument("--chunk-epochs", type=int, required=True)
    parser.add_argument("--patience-epochs", type=int, required=True)
    parser.add_argument("--train-args", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    status_path = output_dir.parent / f"{output_dir.name}_driver_status.json"
    base_cmd = [
        sys.executable, args.trainer,
        "--data-dir", args.data_dir,
        "--output-dir", str(output_dir),
        "--seed", str(args.seed),
        "--gate-eval-frames", "0",
        *json.loads(args.train_args),
    ]
    started = time.time()
    calls = []
    status = "running"

    def write_status(final):
        history = read_history(output_dir / "history.csv")
        best = max(history, key=lambda r: r["score"]) if history else None
        status_path.write_text(json.dumps({
            "status": status,
            "final": final,
            "epochs_completed": int(history[-1]["epoch"]) if history else 0,
            "best_epoch": int(best["epoch"]) if best else None,
            "best_val_loss": best["val_loss"] if best else None,
            "elapsed_min": (time.time() - started) / 60.0,
            "calls": calls,
        }, indent=2) + "\n")

    while True:
        history = read_history(output_dir / "history.csv")
        done = int(history[-1]["epoch"]) if history else 0
        if history:
            best_epoch = int(max(history, key=lambda r: r["score"])["epoch"])
            if done - best_epoch >= args.patience_epochs:
                status = f"early_stop(best_epoch={best_epoch})"
                break
        if done >= args.max_epochs:
            status = "max_epochs"
            break
        elapsed = (time.time() - started) / 60.0
        if not calls:
            want = 1
        else:
            last = calls[-1]
            epoch_min = max(r["minutes"] for r in history[-3:])
            overhead = max(0.0, last["wall_min"] - last["epoch_min_sum"])
            room = args.budget_min - elapsed - overhead
            want = min(
                args.chunk_epochs,
                args.max_epochs - done,
                int(room // max(epoch_min, 1e-6)),
            )
            if want <= 0:
                status = "budget"
                break
        target = done + want
        cmd = [*base_cmd, "--epochs", str(target), "--resume" if done > 0 else "--overwrite"]
        print("DRIVER", json.dumps({
            "seed": args.seed, "from": done, "to": target, "elapsed_min": round(elapsed, 2),
        }), flush=True)
        call_start = time.time()
        result = subprocess.run(cmd)
        after = read_history(output_dir / "history.csv")
        calls.append({
            "from": done,
            "to": target,
            "wall_min": (time.time() - call_start) / 60.0,
            "epoch_min_sum": sum(r["minutes"] for r in after if int(r["epoch"]) > done),
            "returncode": result.returncode,
        })
        if result.returncode != 0:
            status = f"trainer_failed(rc={result.returncode})"
            write_status(True)
            sys.exit(result.returncode)
        write_status(False)

    write_status(True)
    print("DRIVER_DONE", json.dumps({"seed": args.seed, "status": status}), flush=True)


if __name__ == "__main__":
    main()
'''

INTRO_MD = """# Biohub dctrain -- DeepCenter v2, embryo-holdout retraining (B1)

Generated by `build_dctrain_notebook.py`; do not edit by hand.

The shipped center prior was trained on embryo `44b6` only (its trainer holds out
a whole embryo, and seed 2026 held out `6bba`), and its held-out loss diverged
after epoch 2. This run retrains it with regularisation in both directions and
re-scores the shipped checkpoints on the identical held-out frames:

| run | seed | trains on | validates on | honest vs shipped |
|---|---|---|---|---|
| `s2026_val6bba` | 2026 | 44b6 | 6bba | yes |
| `s5_val44b6` | 5 | 6bba | 44b6 | no -- shipped trained on 44b6 |

Outputs: `dc_v2_folds/<run>/` (checkpoints, history, split) and
`dc_v2/dc_compare.json` (the gate). Writes no submission.csv.
"""

CELL_CONFIG = r'''# ---- B1: DeepCenter v2 embryo-holdout retraining -- configuration ---------
# Generated by build_dctrain_notebook.py. The four cells above are the pinned
# 0.947 baseline's config / guard / constants / dependency cells, verbatim.
import base64 as _dc_base64
import hashlib as _dc_hashlib

DC_RUNS = json.loads(r"""__RUNS__""")
DC_TRAIN_ARGS = json.loads(r"""__TRAIN_ARGS__""")
DC_BUDGET_MIN = __BUDGET_MIN__
DC_MAX_EPOCHS = __MAX_EPOCHS__
DC_CHUNK_EPOCHS = __CHUNK_EPOCHS__
DC_PATIENCE_EPOCHS = __PATIENCE_EPOCHS__
DC_EVAL_FRAMES = __EVAL_FRAMES__
DC_TRAINER_SHA256 = "__TRAINER_SHA256__"
DC_SHIPPED_SHA256 = json.loads(r"""__SHIPPED_SHA256__""")
DC_ROOT = WORKING_DIR / "dc_v2"
DC_TRAIN_DIR = COMP_DIR / "train"
DC_ROOT.mkdir(parents=True, exist_ok=True)

_dc_trainer_bytes = _dc_base64.b64decode("__TRAINER_B64__")
if _dc_hashlib.sha256(_dc_trainer_bytes).hexdigest() != DC_TRAINER_SHA256:
    raise RuntimeError("embedded DeepCenter trainer does not match its pinned sha256")
DC_TRAINER_PATH = DC_ROOT / "train_full_frame_center_detector.py"
DC_TRAINER_PATH.write_bytes(_dc_trainer_bytes)
DC_DRIVER_PATH = DC_ROOT / "dc_driver.py"
DC_DRIVER_PATH.write_bytes(_dc_base64.b64decode("__DRIVER_B64__"))
compile(DC_DRIVER_PATH.read_text(), str(DC_DRIVER_PATH), "exec")

if not DC_TRAIN_DIR.is_dir():
    raise FileNotFoundError(f"competition train/ mount not found: {DC_TRAIN_DIR}")
_dc_by_embryo: dict[str, list[str]] = {}
for _dc_path in sorted(DC_TRAIN_DIR.iterdir()):
    if _dc_path.name.endswith(".zarr"):
        _dc_by_embryo.setdefault(_dc_path.name.split("_", 1)[0], []).append(_dc_path.name[:-5])
print("train films by embryo:", {k: len(v) for k, v in sorted(_dc_by_embryo.items())})
if sorted(_dc_by_embryo) != ["44b6", "6bba"]:
    raise RuntimeError(f"expected exactly embryos 44b6 and 6bba in train/, found {sorted(_dc_by_embryo)}")


def _dc_find_shipped(name: str) -> Path:
    seen: list[Path] = []
    for root in candidate_roots_for_slug("biohub-deepcenter-unet3d-center-prior-v1"):
        path = root / "weights" / "full_frame_center" / name
        if path.is_file() and path not in seen:
            seen.append(path)
    for path in seen:
        with path.open("rb") as handle:
            if _dc_hashlib.sha256(handle.read()).hexdigest() == DC_SHIPPED_SHA256[name]:
                return path
    raise FileNotFoundError(f"shipped DeepCenter {name} with the pinned sha256 not found; checked {seen}")


DC_SHIPPED = {name: _dc_find_shipped(name) for name in DC_SHIPPED_SHA256}
print("shipped DeepCenter comparators:", {k: str(v) for k, v in DC_SHIPPED.items()})
'''

CELL_TRAIN = r'''# ---- B1: train both folds concurrently, one T4 each ------------------------
import subprocess as _dc_subprocess
import torch as _dc_torch

_dc_gpus = _dc_torch.cuda.device_count()
if _dc_gpus < 1:
    raise RuntimeError("a CUDA GPU is required for DeepCenter training")
_dc_concurrent = _dc_gpus >= len(DC_RUNS)
_dc_budget = DC_BUDGET_MIN if _dc_concurrent else DC_BUDGET_MIN / len(DC_RUNS)
print(f"GPUs={_dc_gpus} concurrent={_dc_concurrent} budget per run={_dc_budget:.0f} min", flush=True)


def _dc_tail(path: Path, lines: int = 2) -> str:
    if not path.exists():
        return "(no log yet)"
    text = path.read_text(errors="replace").strip().splitlines()
    return " || ".join(text[-lines:])


def _dc_launch(run: dict, gpu: int):
    log = (DC_ROOT / f"{run['name']}.log").open("w")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1"}
    cmd = [
        sys.executable, str(DC_DRIVER_PATH),
        "--trainer", str(DC_TRAINER_PATH),
        "--data-dir", str(DC_TRAIN_DIR),
        "--output-dir", str(DC_ROOT / run["name"]),
        "--seed", str(run["seed"]),
        "--budget-min", str(_dc_budget),
        "--max-epochs", str(DC_MAX_EPOCHS),
        "--chunk-epochs", str(DC_CHUNK_EPOCHS),
        "--patience-epochs", str(DC_PATIENCE_EPOCHS),
        "--train-args", json.dumps(DC_TRAIN_ARGS),
    ]
    print(f"launch {run['name']} on GPU {gpu}: " + " ".join(cmd), flush=True)
    return _dc_subprocess.Popen(cmd, stdout=log, stderr=_dc_subprocess.STDOUT, env=env), log


# A failed run is RECORDED, never raised: Kaggle keeps no output -- not even the
# logs -- for a notebook that ends in an error, so raising here is what made the
# first run's failure unreadable. The gate cell refuses to pass on a failed run.
DC_FAILED: dict[str, dict] = {}


def _dc_wait(procs: dict) -> None:
    while any(proc.poll() is None for proc, _log in procs.values()):
        time.sleep(180)
        for name in procs:
            print(f"[{time.strftime('%H:%M:%S')}] {name} | {_dc_tail(DC_ROOT / f'{name}.log')}", flush=True)
    for _proc, log in procs.values():
        log.close()
    for name, (proc, _log) in procs.items():
        if proc.returncode != 0:
            tail = _dc_tail(DC_ROOT / f"{name}.log", 60)
            DC_FAILED[name] = {"returncode": proc.returncode, "log_tail": tail}
            print(f"---- {name} FAILED (rc={proc.returncode}); log tail ----\n{tail}", flush=True)


# Smoke: the REAL trainer on 4 films x 4 frames, a fresh epoch then --resume to
# epoch 2, plus the gate evaluation, on one GPU. v1 spent ~2 GPU-hours before it
# failed with no log; this walks the same code paths in minutes and keeps the
# long runs from starting on a broken path.
_dc_smoke_out = DC_ROOT / "smoke"
_dc_smoke_log = DC_ROOT / "smoke.log"
_dc_smoke_base = [
    sys.executable, str(DC_TRAINER_PATH), "--data-dir", str(DC_TRAIN_DIR), "--output-dir", str(_dc_smoke_out),
    "--seed", "2026", "--movie-limit", "4", "--frames-per-movie", "4", "--batch-size", "2",
    "--num-workers", "2", "--val-batches", "2", "--gate-eval-frames", "4",
]
_dc_smoke_ok = True
with _dc_smoke_log.open("w") as _dc_handle:
    for _dc_extra in (["--epochs", "1", "--overwrite"], ["--epochs", "2", "--resume"]):
        _dc_started = time.time()
        _dc_rc = _dc_subprocess.run(
            [*_dc_smoke_base, *_dc_extra], stdout=_dc_handle, stderr=_dc_subprocess.STDOUT,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
        ).returncode
        print(f"smoke {' '.join(_dc_extra)}: rc={_dc_rc} [{time.time() - _dc_started:.0f}s]", flush=True)
        if _dc_rc != 0:
            _dc_smoke_ok = False
            break
if not _dc_smoke_ok:
    DC_FAILED["smoke"] = {"returncode": _dc_rc, "log_tail": _dc_tail(_dc_smoke_log, 80)}
    print("SMOKE FAILED -- long runs skipped. Log tail:\n" + DC_FAILED["smoke"]["log_tail"], flush=True)
elif _dc_concurrent:
    _dc_wait({run["name"]: _dc_launch(run, run["gpu"]) for run in DC_RUNS})
else:
    for run in DC_RUNS:
        _dc_wait({run["name"]: _dc_launch(run, 0)})

for run in DC_RUNS:
    status_path = DC_ROOT / f"{run['name']}_driver_status.json"
    print(run["name"], status_path.read_text() if status_path.exists() else "(no driver status)", flush=True)
'''

COMPARE_HEADER = r'''# ---- B1: same code, same held-out frames -- ours vs the shipped checkpoints --
import importlib.util as _dc_importlib_util
import sys
import numpy as _dc_np
from torch.utils.data import DataLoader as _DcLoader
from torch.utils.data import Subset as _DcSubset

'''

COMPARE_BODY = r'''
_dc_spec = _dc_importlib_util.spec_from_file_location("dc_trainer", DC_TRAINER_PATH)
dct = _dc_importlib_util.module_from_spec(_dc_spec)
# @dataclass looks the module up in sys.modules; unregistered, v2's compare died here.
sys.modules["dc_trainer"] = dct
_dc_spec.loader.exec_module(dct)
_dc_device = _dc_torch.device("cuda")

# Keys that change the target or the loss. Any checkpoint trained with other
# values would be scored on a different objective, so it is refused outright.
DC_GEOMETRY_KEYS = [
    "pool_factor", "base_channels", "gauss_sigma", "pos_thresh", "bg_quantile",
    "w_pos", "w_bg", "w_ignore", "norm_lo_pct", "norm_hi_pct", "norm_clip_lo", "norm_clip_hi",
]
_dc_cfg = dct.FullFrameTrainingConfig()
_dc_cfg.frames_per_movie = 0
_dc_samples = dct.discover_samples(DC_TRAIN_DIR, _dc_cfg)
_dc_thresholds = dct.parse_float_list("0.10,0.15,0.20,0.25,0.30,0.40,0.50,0.60,0.70,0.80")


def _dc_load(path: Path):
    checkpoint = _dc_torch.load(path, map_location=_dc_device, weights_only=False)
    saved = checkpoint.get("config", {})
    drift = {
        key: (saved[key], getattr(_dc_cfg, key))
        for key in DC_GEOMETRY_KEYS
        if key in saved and saved[key] != getattr(_dc_cfg, key)
    }
    if drift:
        raise RuntimeError(f"{path}: target/loss geometry differs from the comparison config: {drift}")
    model = dct.DeepCenterUNet3D(base_channels=_dc_cfg.base_channels).to(_dc_device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


# Which embryos the SHIPPED model trained on, derived rather than assumed.
_dc_shipped_ck = _dc_torch.load(DC_SHIPPED["best.pt"], map_location="cpu", weights_only=False)
_dc_shipped_seed = int(_dc_shipped_ck.get("config", {}).get("seed", 2026))
_dc_shipped_train, _dc_shipped_val = dct.split_samples(_dc_samples, _dc_cfg.val_fraction, _dc_shipped_seed)
DC_SHIPPED_TRAIN_EMBRYOS = sorted({s["name"].split("_", 1)[0] for s in _dc_shipped_train})
print(f"shipped DeepCenter: seed={_dc_shipped_seed} trained on embryos {DC_SHIPPED_TRAIN_EMBRYOS}", flush=True)
del _dc_shipped_ck

DC_COMPARE.clear()
for run in DC_RUNS:
    out = DC_ROOT / run["name"]
    _dc_status_path = DC_ROOT / f"{run['name']}_driver_status.json"
    _dc_driver = json.loads(_dc_status_path.read_text()) if _dc_status_path.exists() else None
    if not (out / "best.pt").exists() or not (out / "split_manifest.json").exists():
        DC_COMPARE[run["name"]] = {
            "seed": run["seed"], "val_embryo": run["val_embryo"],
            "verdict_vs_shipped_best": "NO_CHECKPOINT", "honest_vs_shipped": None,
            "failure": DC_FAILED.get(run["name"]), "driver": _dc_driver,
        }
        print(f"{run['name']}: no best.pt -- nothing to compare", flush=True)
        continue
    split = json.loads((out / "split_manifest.json").read_text())
    prefix = run["val_embryo"] + "_"
    bad_val = [s for s in split["val"] if not s.startswith(prefix)]
    leaked = [s for s in split["train"] if s.startswith(prefix)]
    if not split["val"] or bad_val or leaked:
        raise RuntimeError(f"{run['name']}: split is not embryo-disjoint: bad_val={bad_val[:3]} leaked={leaked[:3]}")
    _, val_samples = dct.split_samples(_dc_samples, _dc_cfg.val_fraction, run["seed"])
    if sorted(s["name"] for s in val_samples) != sorted(split["val"]):
        raise RuntimeError(f"{run['name']}: comparison split differs from the training split")

    val_ds = dct.FullFrameDataset(val_samples, _dc_cfg, training=False)
    n_eval = min(DC_EVAL_FRAMES, len(val_ds))
    # Same linspace rule evaluate_gate_metrics uses, so loss and F1 see one frame set.
    indices = _dc_np.linspace(0, len(val_ds) - 1, n_eval).round().astype(int).tolist()
    loader = _DcLoader(_DcSubset(val_ds, indices), batch_size=8, shuffle=False, num_workers=2)

    rows: dict[str, dict] = {}
    arms = [
        ("ours_best", out / "best.pt"),
        ("ours_last", out / "checkpoint_last.pt"),
        ("shipped_best_ep2", DC_SHIPPED["best.pt"]),
        ("shipped_last_ep500", DC_SHIPPED["checkpoint_last.pt"]),
    ]
    for label, path in arms:
        model, checkpoint = _dc_load(path)
        val_loss = dct.evaluate(model, loader, _dc_device, None)
        gate_dir = DC_ROOT / "compare" / run["name"] / label
        gate_dir.mkdir(parents=True, exist_ok=True)
        gate = dct.evaluate_gate_metrics(
            model=model, dataset=val_ds, cfg=_dc_cfg, device=_dc_device, output_dir=gate_dir,
            thresholds=_dc_thresholds, max_frames=n_eval, peak_min_distance=1,
            match_radius_um=7.0, peak_sample_limit=5000,
        )
        f1 = [(r["f1_sparse"], r["threshold"]) for r in gate["threshold_metrics"] if _dc_np.isfinite(r["f1_sparse"])]
        best_f1, best_threshold = max(f1) if f1 else (float("nan"), None)
        rows[label] = {
            "path": str(path),
            "epoch": int(checkpoint.get("epoch", -1)),
            "val_loss": float(val_loss),
            "max_f1_sparse": float(best_f1),
            "best_threshold": best_threshold,
        }
        print(f"{run['name']:<16} {label:<20} epoch={rows[label]['epoch']:>4} "
              f"val_loss={val_loss:.5f} maxF1={best_f1:.4f}@{best_threshold}", flush=True)
        del model, checkpoint
        _dc_torch.cuda.empty_cache()

    shipped_saw_val = run["val_embryo"] in DC_SHIPPED_TRAIN_EMBRYOS
    ours, ref = rows["ours_best"], rows["shipped_best_ep2"]
    verdict = "PASS" if (ours["val_loss"] < ref["val_loss"] and ours["max_f1_sparse"] > ref["max_f1_sparse"]) else "FAIL"
    if run["name"] in DC_FAILED:
        verdict = "FAIL_RUN_ERRORED"  # a checkpoint from a crashed run never passes the gate
    DC_COMPARE[run["name"]] = {
        "seed": run["seed"],
        "val_embryo": run["val_embryo"],
        "eval_frames": n_eval,
        "shipped_trained_on_val_embryo": shipped_saw_val,
        "honest_vs_shipped": not shipped_saw_val,
        "verdict_vs_shipped_best": verdict,
        "rows": rows,
        "failure": DC_FAILED.get(run["name"]),
        "driver": _dc_driver,
    }

(DC_ROOT / "dc_compare.json").write_text(json.dumps(DC_COMPARE, indent=2) + "\n")
print("\nGATE G-B (ours best.pt vs shipped best.pt, identical held-out frames):")
for name, result in DC_COMPARE.items():
    honest = result.get("honest_vs_shipped")
    note = "honest" if honest else ("no checkpoint" if honest is None else "CONTAMINATED: shipped trained on this embryo")
    print(f"  {name:<16} {result['verdict_vs_shipped_best']}  ({note})")
'''

# The comparison runs inside a function so an exception is RECORDED and the
# notebook still finishes: Kaggle discards every output of a notebook that errors.
CELL_COMPARE = (
    COMPARE_HEADER
    + "DC_COMPARE: dict[str, dict] = {}\n"
    + "DC_SHIPPED_TRAIN_EMBRYOS: list[str] = []\n\n\n"
    + "def _dc_compare_all() -> None:\n"
    + "    global dct, DC_SHIPPED_TRAIN_EMBRYOS\n"
    + textwrap.indent(COMPARE_BODY, "    ")
    + "\n\ntry:\n"
    + "    _dc_compare_all()\n"
    + "except Exception as _dc_exc:\n"
    + "    import traceback as _dc_traceback\n"
    + "    DC_FAILED[\"compare\"] = {\"error\": repr(_dc_exc), \"traceback\": _dc_traceback.format_exc()[-4000:]}\n"
    + "    print(\"COMPARE FAILED:\\n\" + DC_FAILED[\"compare\"][\"traceback\"], flush=True)\n"
)

CELL_PACKAGE = r'''# ---- B1: package the fold checkpoints, drop the inference scaffolding -------
import shutil as _dc_shutil


def _dc_sha256(path: Path) -> str:
    digest = _dc_hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


DC_PACKAGE = WORKING_DIR / "dc_v2_folds"
_dc_manifest = {
    "generator": "build_dctrain_notebook.py",
    "trainer_sha256": DC_TRAINER_SHA256,
    "train_args": DC_TRAIN_ARGS,
    "budget_min_per_run": DC_BUDGET_MIN,
    "patience_epochs": DC_PATIENCE_EPOCHS,
    "shipped_train_embryos": DC_SHIPPED_TRAIN_EMBRYOS,
    "failures": DC_FAILED,
    "runs": {},
}
for run in DC_RUNS:
    src = DC_ROOT / run["name"]
    dst = DC_PACKAGE / run["name"]
    dst.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in ("best.pt", "checkpoint_last.pt", "config.json", "history.csv", "split_manifest.json"):
        if (src / name).is_file():
            _dc_shutil.move(str(src / name), str(dst / name))
            files[name] = _dc_sha256(dst / name)
    _dc_manifest["runs"][run["name"]] = {**run, "files": files, "compare": DC_COMPARE.get(run["name"], {})}
(DC_PACKAGE / "RUN_MANIFEST.json").write_text(json.dumps(_dc_manifest, indent=2) + "\n")

# The dependency cell materialised the inference repo (weights symlinked from the
# read-only input) and a copy of the secondary seed. Neither belongs in this output.
for _dc_scratch in (REPO_DIR, WORKING_DIR / "secondary_seed_weights"):
    if _dc_scratch.is_symlink() or _dc_scratch.is_file():
        _dc_scratch.unlink()
    elif _dc_scratch.exists():
        _dc_shutil.rmtree(_dc_scratch)

print(json.dumps({name: {"verdict": r["compare"].get("verdict_vs_shipped_best"),
                         "honest": r["compare"].get("honest_vs_shipped"),
                         "failed": name in DC_FAILED,
                         "best_epoch": (r["compare"].get("driver") or {}).get("best_epoch"),
                         "epochs": (r["compare"].get("driver") or {}).get("epochs_completed")}
                  for name, r in _dc_manifest["runs"].items()}, indent=2))
'''


def held_out_embryo(seed: int) -> str:
    """Replicates split_samples: sorted embryos, shuffled, first val_fraction taken.

    With two embryos and val_fraction 0.10, n_val = max(1, round(0.2)) = 1.
    """
    order = sorted(EMBRYOS)
    random.Random(seed).shuffle(order)
    return order[0]


def read_trainer() -> bytes:
    with zipfile.ZipFile(PACK) as zf:
        data = zf.read(TRAINER_MEMBER)
    actual = hashlib.sha256(data).hexdigest()
    if actual != TRAINER_SHA256:
        raise SystemExit(f"{TRAINER_MEMBER} in {PACK.name} has sha256 {actual}, expected {TRAINER_SHA256}")
    return data


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def build_cells(trainer: bytes) -> list[str]:
    replacements = {
        "__RUNS__": json.dumps(RUNS),
        "__TRAIN_ARGS__": json.dumps(TRAIN_ARGS),
        "__BUDGET_MIN__": repr(BUDGET_MIN),
        "__MAX_EPOCHS__": str(MAX_EPOCHS),
        "__CHUNK_EPOCHS__": str(CHUNK_EPOCHS),
        "__PATIENCE_EPOCHS__": str(PATIENCE_EPOCHS),
        "__EVAL_FRAMES__": str(EVAL_FRAMES),
        "__TRAINER_SHA256__": TRAINER_SHA256,
        "__SHIPPED_SHA256__": json.dumps(SHIPPED_SHA256),
        "__TRAINER_B64__": base64.b64encode(trainer).decode("ascii"),
        "__DRIVER_B64__": base64.b64encode(DRIVER_SRC.encode("utf-8")).decode("ascii"),
    }
    config = CELL_CONFIG
    for token, value in replacements.items():
        if config.count(token) != 1:
            raise SystemExit(f"template token {token} expected once in CELL_CONFIG, found {config.count(token)}")
        config = config.replace(token, value)
    return [config, CELL_TRAIN, CELL_COMPARE, CELL_PACKAGE]


def main() -> None:
    if not BASE.is_file():
        raise SystemExit(f"Missing base notebook: {BASE}")
    base_bytes = BASE.read_bytes()
    if hashlib.sha256(base_bytes).hexdigest() != BASE_SHA256:
        raise SystemExit(f"{BASE.name} changed since it was pinned; re-pin BASE_SHA256 deliberately")

    for run in RUNS:
        if held_out_embryo(run["seed"]) != run["val_embryo"]:
            raise SystemExit(
                f"{run['name']}: seed {run['seed']} holds out {held_out_embryo(run['seed'])}, "
                f"not {run['val_embryo']}"
            )
    if sorted(r["val_embryo"] for r in RUNS) != sorted(EMBRYOS):
        raise SystemExit("the two runs must hold out different embryos")
    if len({r["gpu"] for r in RUNS}) != len(RUNS):
        raise SystemExit("each run needs its own GPU")

    base = json.loads(base_bytes.decode("utf-8"))
    base_code = [c for c in base["cells"] if c["cell_type"] == "code"]
    head = [copy.deepcopy(c) for c in base_code[:BASE_CODE_CELLS]]
    head_text = "\n".join("".join(c["source"]) for c in head)
    for needle in ("def candidate_roots_for_slug(", "ensure_dependencies(ARTIFACTS)",
                   "COMP_DIR = next(", "WORKING_DIR = "):
        if needle not in head_text:
            raise SystemExit(f"Guard failed -- base cells 0-{BASE_CODE_CELLS - 1} lack {needle!r}")
    for i, cell in enumerate(head):
        cell["outputs"] = []
        cell["execution_count"] = None
        if "".join(cell["source"]) != "".join(base_code[i]["source"]):
            raise SystemExit(f"Guard failed -- base code cell {i} was not copied verbatim")

    new_sources = build_cells(read_trainer())
    for i, source in enumerate(new_sources):
        compile(source, f"<dctrain cell {BASE_CODE_CELLS + i}>", "exec")
    compile(DRIVER_SRC, "<dc_driver.py>", "exec")

    whole = "\n".join(new_sources)
    required = {
        "trainer pinned": f'DC_TRAINER_SHA256 = "{TRAINER_SHA256}"',
        "driver chooses epochs only": '"--resume" if done > 0 else "--overwrite"',
        "embryo-disjoint split asserted": "split is not embryo-disjoint",
        "shipped comparators pinned": SHIPPED_SHA256["best.pt"],
        "same frames for loss and F1": "Same linspace rule evaluate_gate_metrics uses",
        "contamination flagged": "shipped_trained_on_val_embryo",
        "geometry drift refused": "target/loss geometry differs",
    }
    for label, needle in required.items():
        if needle not in whole and needle not in DRIVER_SRC:
            raise SystemExit(f"Guard failed -- {label}: missing {needle!r}")
    if "submission.csv" in whole:
        raise SystemExit("Guard failed -- this is a measurement run and must not touch submission.csv")

    notebook = {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": INTRO_MD.splitlines(keepends=True)},
            *head,
            *[code_cell(s) for s in new_sources],
        ],
        "metadata": base.get("metadata", {}),
        "nbformat": base.get("nbformat", 4),
        "nbformat_minor": base.get("nbformat_minor", 4),
    }
    text = json.dumps(notebook, indent=1) + "\n"
    TARGET.write_text(text, encoding="utf-8")

    metadata = {
        "id": f"amosokello451/{SLUG}",
        "title": TITLE,
        "code_file": TARGET.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu"],
        "dataset_sources": DATASET_SOURCES,
        "kernel_sources": [],
        "competition_sources": ["biohub-cell-tracking-during-development"],
        "model_sources": [],
        "docker_image": DOCKER_IMAGE,
        "machine_shape": "NvidiaTeslaT4",
    }
    meta_text = json.dumps(metadata, indent=2) + "\n"
    meta_path = TARGET.parent / f"{SLUG}.kernel-metadata.json"
    meta_path.write_text(meta_text, encoding="utf-8")

    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    (STAGE_DIR / TARGET.name).write_text(text, encoding="utf-8")
    (STAGE_DIR / "kernel-metadata.json").write_text(meta_text, encoding="utf-8")

    print(f"Wrote {TARGET.name} ({TARGET.stat().st_size} bytes), {meta_path.name}, "
          f"and staged both in {STAGE_DIR.relative_to(ROOT)}")
    print(f"Runs: " + ", ".join(f"{r['name']} (seed {r['seed']}, val {r['val_embryo']})" for r in RUNS))
    print(f"{len(required)} guards pass; base cells 0-{BASE_CODE_CELLS - 1} verbatim.")


if __name__ == "__main__":
    main()
