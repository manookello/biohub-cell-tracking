"""Track C, step D2: fine-tune the secondary U-Net on dense Zebrahub crops, with and
without a frozen encoder, on fold A.

Source cells: baselines/baseline-0947-harmonic-fusion.ipynb (public LB 0.947),
code cells 0-3 verbatim (config, guard, constants, offline dependencies and the
integrity-checked materialisation of the support pack and the secondary seed).

Why recipe pairs
----------------

The seed314159 U-Net every public kernel mounts was trained on all 199 films,
including the 4 public-LB twins, with its "validation" drawn from its own
training set. Any checkpoint fine-tuned from it has seen both embryos, so
nothing trained here can be compared honestly against it. What CAN be compared
honestly is fine-tunes from the same base, on the same fold, differing only in
the recipe: the contamination is shared and the delta is the recipe's.

    control           competition 6bba films only -- NOT re-run here, see below
    zebrahub          the same films plus dense Zebrahub crops (every embryo but zs05)
    zebrahub_frozen   the same data, the U-Net encoder frozen (conv blocks, temporal
                      attention and their BatchNorm statistics); the decoder, the
                      detection head and the edge transformer still train

The control is `amosokello451/biohub-unetft` version 1 (2026-09-13): the same
recipe, seed, arguments and fold, and a trainer that differs only by patches that
are no-ops for it (absolute split paths, an empty freeze list). Re-running it would
spend a T4 for four hours to reproduce a known number, so this build publishes to a
NEW slug and leaves version 1's output -- the control checkpoint -- intact.

zebrahub vs zebrahub_frozen asks whether dense external data helps only when the
low-level features are protected. The first recipe pair (division weight 5 +
gamma/noise/contrast) lost: detection loss rose x18 and held-out recall fell 0.975
-> 0.962, the signature of an encoder pulled off its features. The summary measures
that drift directly: the relative L2 change of the encoder's weights, per arm; the
frozen arm must show exactly zero changed tensors.

The freeze is deliberately the encoder, not "the detection head only". The
detection head is a 1x1 conv over 32 features: retraining it alone can only
re-weight features the frozen trunk already computes, and the crop failure it
would have to fix is recall on unfamiliar imaging (0.44-0.77 per embryo). Freezing
more is one ARMS entry away (`"freeze": ["unet"]`).

Fold A trains on embryo 6bba (every non-twin film) and evaluates on the 44b6
films that carry a GT division. Both arms start from the exact secondary
checkpoint the 0.947 pipeline runs (sha256 pinned), one T4 each, batch 4 (a
single T4 cannot hold the shipped batch 8 at full resolution).

d2 v1 (2026-09-23) ran both crop arms concurrently and the host OOM-killed
zebrahub_frozen (rc -9) after loading: dense crops pad every window to ~627 nodes
against 33 for competition films. Crop arms now run one at a time, and
`--arms zebrahub_frozen` stages that arm alone under its own slug
(biohub-unetft-d2-zebrahub-frozen), leaving d2 v1's full-arm output in place.

Trainer changes (applied here at build time, each anchor-guarded, embedded
sha256-pinned; the kernel verifies the materialised original before using it):

    weight[div_rows] = 1.0          -> BIOHUB_DIV_LOSS_WEIGHT        (the no-op, made real)
    full-model init                 -> BIOHUB_FT_INIT_CHECKPOINT     (--unet-weights leaves the transformer random)
    --seed                          -> passed through to train()
    augmentations                   -> BIOHUB_FT_AUGMENTATIONS       (adds gamma, noise, contrast)
    output directory                -> BIOHUB_FT_OUTPUT_ROOT         (the default is the read-only weights symlink)
    itertools.cycle                 -> a re-iterating generator      (cycle caches every batch it yields)
    all parameters train            -> BIOHUB_FT_FREEZE              (named modules: no grad, eval-mode BatchNorm)
    per epoch                       -> history.csv, edge_predictor_last.pth, BIOHUB_FT_BUDGET_MIN stop
    before epoch 0                  -> the base checkpoint's held-out score, the shared reference

Gate G-C (evaluated by the follow-up validator run, not here): an external arm
must beat control on the pipeline's total score on the 44b6 division films AND on
the held-out Zebrahub embryo zs05, with T_pred/T_true reported per film. Here each
arm only gets the trainer's own held-out acc*recall, printed beside version 1's.

Measurement only: writes no submission.csv.

Never hand-edit the generated notebook; re-run this instead.
"""

from __future__ import annotations

import argparse
import base64
import copy
import csv
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "baselines" / "baseline-0947-harmonic-fusion.ipynb"
BASE_SHA256 = "c08dda4a20b2164a5ce64c36c71f3ad740e572edc4bbaf083ce9b9ef0b4e18be"
BASE_CODE_CELLS = 4

PACK = ROOT / "archive.zip"
TRAINER_MEMBER = "repo/scripts/train_unet_transformer.py"
UNET_MEMBER = "repo/src/biohub_tracking/models/temporal_unet.py"
# The support-pack integrity manifest in the baseline's cell 3 pins the same bytes.
TRAINER_SHA256 = "c4f6317736bb3bb1ec8f3f6e9a6d935a463e3f0f1f685481b2d13218d35dc9ea"
# seed314159 edge_predictor_best.pth: the 0.947 pipeline's secondary model.
INIT_SHA256 = "9bac2fa0dadc4a6fc1899e0caf187f4b553e0a7cd90ba1261a68b35ffe9e305f"
CENSUS = ROOT / "train_gt_census.csv"

TARGET = ROOT / "biohub-unetft.ipynb"
STAGE_DIR = ROOT / "kaggle_push" / "unetft"
# Not "biohub-unetft": pushing there would replace version 1's output, the control checkpoint.
SLUG = "biohub-unetft-d2"
TITLE = "Biohub unetft d2"

DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
)
DATASET_SOURCES = [
    "pilkwang/biohub-deepcenter-unet3d-center-prior-v1",
    "pilkwang/biohub-temporal-unet3d-seed314159-v1",
    "pilkwang/biohub-tracking-support-pack-50ep-v1",
]

PUBLIC_TWINS = {"44b6_0113de3b", "44b6_0b24845f", "6bba_05b6850b", "6bba_05db0fb1"}
TRAIN_EMBRYO = "6bba"
EVAL_EMBRYO = "44b6"

# TemporalUNet3D's down path: the conv blocks and the temporal attention between them.
ENCODER_PREFIXES = ["unet.encoder_blocks", "unet.temporal_blocks"]
# Both arms run the C2 control's recipe on the same data, one T4 each. The only
# difference is whether the encoder may move.
ARMS = [
    {"name": "zebrahub", "gpu": 0, "div_loss_weight": 1.0,
     "augmentations": ["brightness", "flip"], "external": True, "freeze": []},
    {"name": "zebrahub_frozen", "gpu": 1, "div_loss_weight": 1.0,
     "augmentations": ["brightness", "flip"], "external": True, "freeze": ENCODER_PREFIXES},
]
# The control arm, already run: kernel amosokello451/biohub-unetft v1, RUN_MANIFEST.json.
V1_CONTROL = {
    "kernel": "amosokello451/biohub-unetft", "version": 1,
    "initial_score": 0.9748360694147826, "best_score": 0.975124701868645, "best_epoch": 2,
    "epochs_completed": 4, "patched_trainer_sha256": "a92019de6aa4ca38e9a1e2c1614f36c2c37496d79481fea5a35a417859c9274c",
}
# Crops come from this kernel's output -- a measurement mount; nothing here is submitted.
EXTERNAL_KERNEL = "amosokello451/biohub-zebrahub-crops"
# Never trained on by either arm (or by the base), so a check on it is honest for all three.
EXTERNAL_HOLDOUT_EMBRYO = "zs05"
# ZSNS001's Ultrack export forks once per 34 nodes, flat over 800 frames; its own tail (same
# embryo, same frames) once per 204, ZSNS003-005 once per 140-256. The forks look geometrically
# like divisions, so they are broken continuations rejoined as forks: wrong edges, wrong
# divisions. Kernel amosokello451/biohub-forkgeom, 2026-09-15. The tail stays.
EXCLUDED_FILMS = ["ZSNS001"]
COMMON_ARGS = [
    "--epochs", "40",
    "--lr", "5e-5",
    "--batch-size", "4",
    "--num-workers", "2",
    "--max-iters", "1200",
    "--det-loss-weight", "1.0",
    "--det-neg-weight", "0.01",
    "--window-size", "2",
    "--pool-kernel-um", "5.0",
    "--downsample", "1,4,4",
    "--unet-layers", "32,64,128",
    "--unet-out-channels", "32",
    "--single-gpu",
    "--seed", "20260913",
]
BUDGET_MIN = 240.0

# --------------------------------------------------------------------------
# Trainer patches: (label, old, new). Each old must occur exactly once.
# --------------------------------------------------------------------------

P_IMPORTS_OLD = "import argparse\nimport json\nimport time\n"
P_IMPORTS_NEW = "import argparse\nimport json\nimport os\nimport time\n"

P_CYCLE_OLD = "from itertools import cycle as _cycle\n"
P_CYCLE_NEW = '''def _cycle(iterable):
    """Re-iterate forever. itertools.cycle keeps a copy of every batch it yields."""
    while True:
        yield from iterable


DIV_LOSS_WEIGHT = float(os.environ.get("BIOHUB_DIV_LOSS_WEIGHT", "1.0"))


def _ft_load_init(model, path):
    """Load a FULL UNetNodeTransformer state (U-Net, detection head, transformer)."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    state = {k.replace("unet.module.", "unet.", 1): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"init checkpoint does not match the model: missing={list(missing)[:5]} "
            f"unexpected={list(unexpected)[:5]}"
        )
    return len(state)


FT_FREEZE = [p.strip() for p in os.environ.get("BIOHUB_FT_FREEZE", "").split(",") if p.strip()]


def _ft_frozen_modules(model):
    """The submodules BIOHUB_FT_FREEZE names, also found through a DataParallel wrapper."""
    named = dict(model.named_modules())
    modules = []
    for prefix in FT_FREEZE:
        module = named.get(prefix, named.get(prefix.replace("unet.", "unet.module.", 1)))
        if module is None:
            raise RuntimeError(f"BIOHUB_FT_FREEZE names no module of the model: {prefix!r}")
        modules.append(module)
    return modules


def _ft_freeze(model):
    """No gradients, and eval mode: BatchNorm running statistics are encoder state too."""
    frozen = 0
    for module in _ft_frozen_modules(model):
        module.requires_grad_(False)
        module.eval()
        frozen += sum(p.numel() for p in module.parameters())
    return frozen
'''

P_LOSS_OLD = "    weight[div_rows] = 1.0\n"
P_LOSS_NEW = "    weight[div_rows] = DIV_LOSS_WEIGHT\n"

P_AUG_OLD = "DEFAULT_AUGMENTATIONS = [brightness_augment, flip_augment]\n"
P_AUG_NEW = '''def gamma_augment(imgs, coords, masks, *, rng, low=0.7, high=1.5):
    """Random gamma on the (non-negative) normalised intensities."""
    return imgs.clamp(min=0.0) ** float(rng.uniform(low, high)), coords, masks


def noise_augment(imgs, coords, masks, *, rng, max_sigma=0.05):
    """Additive Gaussian noise with a random standard deviation."""
    sigma = float(rng.uniform(0.0, max_sigma))
    noise = torch.from_numpy(rng.standard_normal(size=tuple(imgs.shape)).astype("float32")).to(imgs.dtype)
    return imgs + sigma * noise, coords, masks


def contrast_augment(imgs, coords, masks, *, rng, low=0.75, high=1.25):
    """Scale intensities about their mean."""
    mean = imgs.mean()
    return (imgs - mean) * float(rng.uniform(low, high)) + mean, coords, masks


_AUGMENTATION_REGISTRY = {
    "brightness": brightness_augment,
    "flip": flip_augment,
    "gamma": gamma_augment,
    "noise": noise_augment,
    "contrast": contrast_augment,
}
DEFAULT_AUGMENTATIONS = [
    _AUGMENTATION_REGISTRY[name.strip()]
    for name in os.environ.get("BIOHUB_FT_AUGMENTATIONS", "brightness,flip").split(",")
    if name.strip()
]
'''

P_OUTPUT_OLD = '    output_dir = WEIGHTS_PATH / method / f"split_{fold}"\n'
P_OUTPUT_NEW = (
    '    _ft_root = os.environ.get("BIOHUB_FT_OUTPUT_ROOT", "").strip()\n'
    '    output_dir = (Path(_ft_root) if _ft_root else WEIGHTS_PATH) / method / f"split_{fold}"\n'
)

P_INIT_OLD = '''    model = UNetNodeTransformer(
        unet=unet,
        unet_out_channels=unet_out_channels,
        pos_feat_dim=pos_feat_dim,
    ).to(device)
'''
P_INIT_NEW = P_INIT_OLD + '''
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    _ft_init = os.environ.get("BIOHUB_FT_INIT_CHECKPOINT", "").strip()
    if _ft_init:
        _ft_tensors = _ft_load_init(model, _ft_init)
        print(f"Initialised the FULL model from {_ft_init} ({_ft_tensors} tensors, 0 missing, 0 unexpected)",
              flush=True)
    if FT_FREEZE:
        if not _ft_init:
            raise RuntimeError("BIOHUB_FT_FREEZE without BIOHUB_FT_INIT_CHECKPOINT would freeze random weights")
        print(f"Frozen {FT_FREEZE}: {_ft_freeze(model):,} parameters, BatchNorm statistics included",
              flush=True)
'''

P_TRAIN_MODE_OLD = "    model.train()\n"
P_TRAIN_MODE_NEW = "    model.train()\n    _ft_freeze(model)  # model.train() just put the frozen BatchNorms back in training mode\n"

P_OPTIM_OLD = "    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)\n"
P_OPTIM_NEW = "    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)\n"

P_LOOP_OLD = "    for epoch in pbar:\n"
P_LOOP_NEW = '''    _ft_history_path = output_dir / "history.csv"
    _ft_budget_min = float(os.environ.get("BIOHUB_FT_BUDGET_MIN", "0") or 0)
    _ft_t0 = time.monotonic()
    _ft_rows = []

    def _ft_record(row):
        _ft_rows.append(row)
        with _ft_history_path.open("w") as handle:
            handle.write(",".join(row) + "\\n")
            for recorded in _ft_rows:
                handle.write(",".join(str(recorded[key]) for key in row) + "\\n")

    _b_loss, _b_acc, _b_recall = evaluate(model, test_loader, device, pool_kernel_um=pool_kernel_um)
    _ft_record({"epoch": -1, "edge_loss": float("nan"), "det_loss": float("nan"), "test_loss": _b_loss,
                "acc": _b_acc, "recall": _b_recall, "score": _b_acc * _b_recall,
                "minutes": (time.monotonic() - _ft_t0) / 60.0})
    print(f"  Initial checkpoint | test_loss={_b_loss:.4f} | acc={_b_acc:.4f} | recall={_b_recall:.4f} "
          f"| score={_b_acc * _b_recall:.4f}", flush=True)

    for epoch in pbar:
'''

P_EPOCH_OLD = '''            f"train={train_time:.1f}s test={test_time:.1f}s",
            flush=True,
        )
'''
P_EPOCH_NEW = P_EPOCH_OLD + '''        _ft_record({"epoch": epoch, "edge_loss": edge_loss, "det_loss": det_loss, "test_loss": test_loss,
                    "acc": test_acc, "recall": test_recall, "score": score,
                    "minutes": (time.monotonic() - _ft_t0) / 60.0})
        torch.save(
            {k.replace("unet.module.", "unet.", 1): v for k, v in model.state_dict().items()},
            output_dir / "edge_predictor_last.pth",
        )
        _ft_elapsed = (time.monotonic() - _ft_t0) / 60.0
        _ft_per_epoch = _ft_elapsed / (epoch + 1)
        if _ft_budget_min > 0 and _ft_elapsed + _ft_per_epoch > _ft_budget_min:
            print(f"  Budget: {_ft_elapsed:.1f} of {_ft_budget_min:.0f} min used; stopping after epoch {epoch}",
                  flush=True)
            break
'''

P_ARG_OLD = '    parser.add_argument("--single-gpu", dest="data_parallel", action="store_false",\n'
P_ARG_NEW = '    parser.add_argument("--seed", type=int, default=None)\n' + P_ARG_OLD

P_CALL_OLD = "            data_parallel=args.data_parallel,\n        )\n"
P_CALL_NEW = "            data_parallel=args.data_parallel,\n            seed=args.seed,\n        )\n"

P_FILES_OLD = (
    '        train_files = [data_dir / name for name in fold_data["train"]]\n'
    '        test_files = [data_dir / name for name in fold_data["test"]]\n'
)
P_FILES_NEW = (
    "        # Split entries may be absolute paths: external crops are mounted outside data_dir.\n"
    '        train_files = [Path(name) if Path(name).is_absolute() else data_dir / name for name in fold_data["train"]]\n'
    '        test_files = [Path(name) if Path(name).is_absolute() else data_dir / name for name in fold_data["test"]]\n'
)

TRAINER_PATCHES: list[tuple[str, str, str]] = [
    ("imports", P_IMPORTS_OLD, P_IMPORTS_NEW),
    ("cycle", P_CYCLE_OLD, P_CYCLE_NEW),
    ("division loss weight", P_LOSS_OLD, P_LOSS_NEW),
    ("augmentations", P_AUG_OLD, P_AUG_NEW),
    ("output directory", P_OUTPUT_OLD, P_OUTPUT_NEW),
    ("full-model init + freeze", P_INIT_OLD, P_INIT_NEW),
    ("freeze survives model.train()", P_TRAIN_MODE_OLD, P_TRAIN_MODE_NEW),
    ("optimizer over trainable parameters", P_OPTIM_OLD, P_OPTIM_NEW),
    ("initial eval + history", P_LOOP_OLD, P_LOOP_NEW),
    ("per-epoch record + budget", P_EPOCH_OLD, P_EPOCH_NEW),
    ("seed argument", P_ARG_OLD, P_ARG_NEW),
    ("seed passthrough", P_CALL_OLD, P_CALL_NEW),
    ("absolute split paths", P_FILES_OLD, P_FILES_NEW),
]

INTRO_MD = """# Biohub unetft d2 -- dense Zebrahub supervision, full vs frozen encoder

Generated by `build_unetft_notebook.py`; do not edit by hand.

Both arms fine-tune the exact secondary checkpoint the 0.947 pipeline runs with the same
recipe and the same data, evaluated on the **44b6** films that carry a GT division. The base
saw both competition embryos, so on 44b6 only deltas between arms are honest; the held-out
Zebrahub embryo **zs05** is seen by nobody and gives an honest absolute check later.

| arm | training data | frozen | augmentations |
|---|---|---|---|
| control (not re-run: `biohub-unetft` v1) | competition 6bba films | nothing | brightness, flip |
| zebrahub | 6bba films + dense Zebrahub crops (all embryos but zs05) | nothing | brightness, flip |
| zebrahub_frozen | the same | U-Net encoder + its BatchNorm statistics | brightness, flip |

Outputs: `unetft/<arm>/unet_transformer_ft_<arm>/split_0/`, `unetft/external_crops.json`,
`unetft/RUN_MANIFEST.json` (with each arm's encoder drift). Writes no submission.csv.
"""

CELL_CONFIG = r'''# ---- C1: patched trainer, fold-A split, pinned init checkpoint --------------
# Generated by build_unetft_notebook.py. The four cells above are the pinned
# 0.947 baseline's config / guard / constants / dependency cells, verbatim.
import base64 as _ft_base64
import hashlib as _ft_hashlib

FT_ARMS = json.loads(r"""__ARMS__""")
FT_COMMON_ARGS = json.loads(r"""__COMMON_ARGS__""")
FT_SPLITS = json.loads(r"""__SPLITS__""")
FT_BUDGET_MIN = __BUDGET_MIN__
FT_ENCODER_PREFIXES = json.loads(r"""__ENCODER_PREFIXES__""")
FT_V1_CONTROL = json.loads(r"""__V1_CONTROL__""")
FT_TRAINER_SHA256 = "__TRAINER_SHA256__"
FT_PATCHED_SHA256 = "__PATCHED_SHA256__"
FT_INIT_SHA256 = "__INIT_SHA256__"
FT_ROOT = WORKING_DIR / "unetft"
FT_TRAIN_DIR = COMP_DIR / "train"
FT_ROOT.mkdir(parents=True, exist_ok=True)


def _ft_sha256(path: Path) -> str:
    digest = _ft_hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


_ft_original = REPO_DIR / "scripts" / "train_unet_transformer.py"
if _ft_sha256(_ft_original) != FT_TRAINER_SHA256:
    raise RuntimeError("the materialised trainer is not the one these patches were written against")
_ft_patched = _ft_base64.b64decode("__PATCHED_B64__")
if _ft_hashlib.sha256(_ft_patched).hexdigest() != FT_PATCHED_SHA256:
    raise RuntimeError("embedded patched trainer does not match its pinned sha256")
FT_TRAINER_PATH = REPO_DIR / "scripts" / "train_unet_transformer_ft.py"
FT_TRAINER_PATH.write_bytes(_ft_patched)
compile(FT_TRAINER_PATH.read_text(), str(FT_TRAINER_PATH), "exec")

if _ft_sha256(SECONDARY_WEIGHTS_PATH) != FT_INIT_SHA256:
    raise RuntimeError("secondary checkpoint is not the pinned seed314159 edge_predictor_best.pth")
FT_INIT_CHECKPOINT = SECONDARY_WEIGHTS_PATH

_ft_available = {p.name[:-5] for p in FT_TRAIN_DIR.iterdir() if p.name.endswith(".zarr")}
_ft_fold = FT_SPLITS[0]
_ft_missing = sorted(set(_ft_fold["train"] + _ft_fold["test"]) - _ft_available)
if _ft_missing:
    raise RuntimeError(f"split names films absent from train/: {_ft_missing[:5]}")
if {s.split("_", 1)[0] for s in _ft_fold["train"]} & {s.split("_", 1)[0] for s in _ft_fold["test"]}:
    raise RuntimeError("fold A is not embryo-disjoint")
# >>> external crops
FT_FAILED: dict[str, dict] = {}
FT_EXTERNAL_HOLDOUT = "__HOLDOUT__"
FT_EXCLUDED_FILMS = set(json.loads(r"""__EXCLUDED_FILMS__"""))
FT_ARM_SPLITS: dict[str, Path] = {}
_ft_excluded: list[str] = []
_ft_external: list[str] = []
_ft_external_holdout: list[str] = []
_ft_input_root = Path(os.environ.get("BIOHUB_FT_INPUT_ROOT", "/kaggle/input"))
try:
    _ft_manifests = sorted(_ft_input_root.rglob("CROPS_MANIFEST.json"))
    if len(_ft_manifests) != 1:
        raise FileNotFoundError(f"expected one CROPS_MANIFEST.json under {_ft_input_root}, found {len(_ft_manifests)}")
    _ft_crop_root = _ft_manifests[0].parent
    for _ft_stem, _ft_crop in sorted(json.loads(_ft_manifests[0].read_text())["crops"].items()):
        if not (_ft_crop.get("validation") or {}).get("ok"):
            continue
        if _ft_crop.get("film") in FT_EXCLUDED_FILMS:
            _ft_excluded.append(_ft_stem)
            continue
        if not ((_ft_crop_root / f"{_ft_stem}.zarr").exists() and (_ft_crop_root / f"{_ft_stem}.geff").exists()):
            continue
        _ft_target = _ft_external_holdout if _ft_crop.get("embryo") == FT_EXTERNAL_HOLDOUT else _ft_external
        _ft_target.append(str(_ft_crop_root / _ft_stem))
    if not _ft_external:
        raise RuntimeError("no valid external training crops")
except Exception as _ft_exc:
    FT_FAILED["external_crops"] = {"error": repr(_ft_exc)}
    print("EXTERNAL CROPS UNAVAILABLE -- the external arm is dropped:", repr(_ft_exc), flush=True)
for _ft_arm in list(FT_ARMS):
    if _ft_arm["external"] and not _ft_external:
        FT_ARMS.remove(_ft_arm)
        continue
    _ft_split = [{"split": 0, "test": list(_ft_fold["test"]),
                  "train": list(_ft_fold["train"]) + (_ft_external if _ft_arm["external"] else [])}]
    FT_ARM_SPLITS[_ft_arm["name"]] = FT_ROOT / f"splits_foldA_{_ft_arm['name']}.json"
    FT_ARM_SPLITS[_ft_arm["name"]].write_text(json.dumps(_ft_split, indent=2))
FT_EXTERNAL = {"train": _ft_external, "holdout": _ft_external_holdout, "holdout_embryo": FT_EXTERNAL_HOLDOUT,
               "excluded": _ft_excluded, "excluded_films": sorted(FT_EXCLUDED_FILMS)}
(FT_ROOT / "external_crops.json").write_text(json.dumps(FT_EXTERNAL, indent=2))
# <<< external crops
print(f"fold A: {len(_ft_fold['train'])} competition films (+{len(_ft_external)} external crops for the "
      f"external arm), eval {len(_ft_fold['test'])} films; {len(_ft_external_holdout)} held-out "
      f"{FT_EXTERNAL_HOLDOUT} crops; arms {[a['name'] for a in FT_ARMS]}; init {FT_INIT_CHECKPOINT}", flush=True)
'''

CELL_TRAIN = r'''# ---- C2: both arms concurrently, one T4 each ------------------------------
import subprocess as _ft_subprocess
import torch as _ft_torch

_ft_gpus = _ft_torch.cuda.device_count()
if _ft_gpus < 1:
    raise RuntimeError("a CUDA GPU is required")
# Dense crops pad every window to ~627 nodes (competition films: 33). Two crop arms loading at
# once OOM-killed the host in d2 v1 (rc -9), so at most one crop arm may run at a time.
_ft_concurrent = _ft_gpus >= len(FT_ARMS) and sum(bool(a["external"]) for a in FT_ARMS) <= 1
_ft_budget = FT_BUDGET_MIN if _ft_concurrent else FT_BUDGET_MIN / len(FT_ARMS)


def _ft_tail(path: Path, lines: int = 2) -> str:
    if not path.exists():
        return "(no log yet)"
    return " || ".join(path.read_text(errors="replace").strip().splitlines()[-lines:])


def _ft_launch(arm: dict, gpu: int):
    log = (FT_ROOT / f"{arm['name']}.log").open("w")
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "PYTHONPATH": "src",
        "PYTHONUNBUFFERED": "1",
        "BIOHUB_DIV_LOSS_WEIGHT": str(arm["div_loss_weight"]),
        "BIOHUB_FT_AUGMENTATIONS": ",".join(arm["augmentations"]),
        "BIOHUB_FT_OUTPUT_ROOT": str(FT_ROOT / arm["name"]),
        "BIOHUB_FT_INIT_CHECKPOINT": str(FT_INIT_CHECKPOINT),
        "BIOHUB_FT_BUDGET_MIN": str(_ft_budget),
        "BIOHUB_FT_FREEZE": ",".join(arm["freeze"]),
    }
    cmd = [
        sys.executable, str(FT_TRAINER_PATH.relative_to(REPO_DIR)),
        "--method", f"unet_transformer_ft_{arm['name']}",
        "--data-dir", str(FT_TRAIN_DIR),
        "--splits", str(FT_ARM_SPLITS[arm["name"]]),
        "--split", "0",
        *FT_COMMON_ARGS,
    ]
    print(f"launch {arm['name']} on GPU {gpu}: " + " ".join(cmd), flush=True)
    return _ft_subprocess.Popen(cmd, cwd=REPO_DIR, env=env, stdout=log, stderr=_ft_subprocess.STDOUT), log


def _ft_wait(procs: dict) -> None:
    while any(proc.poll() is None for proc, _log in procs.values()):
        time.sleep(180)
        for name in procs:
            print(f"[{time.strftime('%H:%M:%S')}] {name} | {_ft_tail(FT_ROOT / f'{name}.log')}", flush=True)
    for _proc, log in procs.values():
        log.close()
    # A failed arm is RECORDED, never raised: Kaggle keeps no output from a notebook that
    # errors, so raising would also discard the surviving arm and both logs.
    for name, (proc, _log) in procs.items():
        if proc.returncode != 0:
            tail = _ft_tail(FT_ROOT / f"{name}.log", 60)
            FT_FAILED[name] = {"returncode": proc.returncode, "log_tail": tail}
            print(f"---- {name} FAILED (rc={proc.returncode}); log tail ----\n{tail}", flush=True)


if _ft_concurrent:
    _ft_wait({arm["name"]: _ft_launch(arm, arm["gpu"]) for arm in FT_ARMS})
else:
    for arm in FT_ARMS:
        _ft_wait({arm["name"]: _ft_launch(arm, 0)})
'''

CELL_SUMMARY = r'''# ---- C2: summary, manifest, output trim -----------------------------------
import shutil as _ft_shutil

_ft_manifest = {
    "generator": "build_unetft_notebook.py",
    "trainer_sha256": FT_TRAINER_SHA256,
    "patched_trainer_sha256": FT_PATCHED_SHA256,
    "init_sha256": FT_INIT_SHA256,
    "common_args": FT_COMMON_ARGS,
    "budget_min": FT_BUDGET_MIN,
    "splits": FT_SPLITS,
    "external": {k: (len(v) if isinstance(v, list) else v) for k, v in FT_EXTERNAL.items()},
    "failures": FT_FAILED,
    "encoder_prefixes": FT_ENCODER_PREFIXES,
    "control_v1": FT_V1_CONTROL,
    "arms": {},
}


# >>> encoder drift
def _ft_state(path) -> dict:
    state = _ft_torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    return {k.replace("unet.module.", "unet.", 1): v for k, v in state.items()}


def _ft_encoder_drift(init: dict, tuned: dict) -> dict:
    """How far the encoder moved: tensors changed at all (buffers included), and relative L2 of the floats."""
    keys = sorted(k for k in init if any(k.startswith(p + ".") for p in FT_ENCODER_PREFIXES))
    changed = [k for k in keys if not _ft_torch.equal(init[k], tuned[k])]
    floats = [k for k in keys if init[k].is_floating_point()]
    num = sum(float(((tuned[k].double() - init[k].double()) ** 2).sum()) for k in floats)
    den = sum(float((init[k].double() ** 2).sum()) for k in floats)
    return {"tensors": len(keys), "changed": len(changed), "changed_keys": changed[:10],
            "relative_l2": (num / den) ** 0.5 if den else None}
# <<< encoder drift


_ft_init_state = _ft_state(FT_INIT_CHECKPOINT)
print(f"control (v1, not re-run): initial {FT_V1_CONTROL['initial_score']:.4f}, best "
      f"{FT_V1_CONTROL['best_score']:.4f} @ epoch {FT_V1_CONTROL['best_epoch']}")
print(f"{'arm':<16} {'initial':>8} {'best':>8} {'vs ctrl':>8} {'best_ep':>7} {'epochs':>6} {'enc drift':>10} {'enc chg':>8}")
for arm in FT_ARMS:
    out = FT_ROOT / arm["name"] / f"unet_transformer_ft_{arm['name']}" / "split_0"
    if not (out / "history.csv").exists():
        _ft_manifest["arms"][arm["name"]] = {**arm, "failed": FT_FAILED.get(arm["name"], "no history.csv")}
        print(f"{arm['name']:<16} FAILED -- no history.csv")
        continue
    history = list(csv.DictReader((out / "history.csv").open()))
    initial = next(float(r["score"]) for r in history if int(float(r["epoch"])) == -1)
    tuned = [r for r in history if int(float(r["epoch"])) >= 0]
    best = max(tuned, key=lambda r: float(r["score"])) if tuned else None
    files = {name: _ft_sha256(out / name) for name in ("edge_predictor_best.pth", "edge_predictor_last.pth",
                                                        "config.json", "history.csv") if (out / name).exists()}
    drift = {name: _ft_encoder_drift(_ft_init_state, _ft_state(out / name))
             for name in ("edge_predictor_best.pth", "edge_predictor_last.pth") if (out / name).exists()}
    # Recorded, never raised (see _ft_wait): a leaky freeze voids the arm, not the run.
    if arm["freeze"] and any(d["changed"] for d in drift.values()):
        FT_FAILED[f"{arm['name']}_freeze_leaked"] = drift
        print(f"FREEZE LEAKED in {arm['name']}: {drift}", flush=True)
    _ft_manifest["arms"][arm["name"]] = {
        **arm, "initial_score": initial,
        "best_score": float(best["score"]) if best else None,
        "best_epoch": int(float(best["epoch"])) if best else None,
        "epochs_completed": len(tuned), "files": files, "encoder_drift": drift,
    }
    best_drift = drift.get("edge_predictor_best.pth", {})
    best_score = float(best["score"]) if best else float("nan")
    print(f"{arm['name']:<16} {initial:>8.4f} {best_score:>8.4f} "
          f"{best_score - FT_V1_CONTROL['best_score']:>+8.4f} {int(float(best['epoch'])) if best else -1:>7} "
          f"{len(tuned):>6} {best_drift.get('relative_l2') or 0.0:>10.2e} "
          f"{best_drift.get('changed', -1):>4}/{best_drift.get('tensors', -1):<3}")
(FT_ROOT / "RUN_MANIFEST.json").write_text(json.dumps(_ft_manifest, indent=2) + "\n")

for _ft_scratch in (REPO_DIR, WORKING_DIR / "secondary_seed_weights"):
    if _ft_scratch.is_symlink() or _ft_scratch.is_file():
        _ft_scratch.unlink()
    elif _ft_scratch.exists():
        _ft_shutil.rmtree(_ft_scratch)
'''


def read_trainer() -> str:
    with zipfile.ZipFile(PACK) as zf:
        data = zf.read(TRAINER_MEMBER)
    actual = hashlib.sha256(data).hexdigest()
    if actual != TRAINER_SHA256:
        raise SystemExit(f"{TRAINER_MEMBER} in {PACK.name} has sha256 {actual}, expected {TRAINER_SHA256}")
    return data.decode("utf-8")


def patched_trainer(source: str | None = None) -> str:
    text = source if source is not None else read_trainer()
    for label, old, new in TRAINER_PATCHES:
        hits = text.count(old)
        if hits != 1:
            raise SystemExit(f"trainer patch '{label}': expected exactly 1 match, found {hits}: {old[:90]!r}")
        text = text.replace(old, new)
    compile(text, "train_unet_transformer_ft.py", "exec")
    return text


def fold_a_splits() -> list[dict]:
    rows = list(csv.DictReader(CENSUS.open()))
    train = sorted(r["dataset"] for r in rows
                   if r["dataset"].startswith(TRAIN_EMBRYO + "_") and r["dataset"] not in PUBLIC_TWINS)
    test = sorted(r["dataset"] for r in rows
                  if r["dataset"].startswith(EVAL_EMBRYO + "_") and r["dataset"] not in PUBLIC_TWINS
                  and int(float(r["gt_divisions"])) > 0)
    return [{"split": 0, "train": train, "test": test}]


def code_cell(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": source.splitlines(keepends=True)}


def select_arms(spec: str | None) -> tuple[list[dict], str, str, Path, Path]:
    """(arms, slug, title, notebook, stage dir). A subset gets its own slug, so it never
    replaces the output of a kernel that ran the other arms."""
    if not spec:
        return ARMS, SLUG, TITLE, TARGET, STAGE_DIR
    names = [n.strip() for n in spec.split(",") if n.strip()]
    unknown = sorted(set(names) - {a["name"] for a in ARMS})
    if unknown or not names:
        raise SystemExit(f"--arms: unknown arm(s) {unknown}; choose from {[a['name'] for a in ARMS]}")
    # Renumber GPUs from 0: an arm's slot in the full pair means nothing on its own.
    arms = [{**arm, "gpu": i} for i, arm in enumerate(a for a in ARMS if a["name"] in names)]
    suffix = "-".join(a["name"] for a in arms).replace("_", "-")
    slug = f"{SLUG}-{suffix}"
    stage = ROOT / "kaggle_push" / slug.removeprefix("biohub-")
    return arms, slug, f"{TITLE} {suffix.replace('-', ' ')}", stage / TARGET.name, stage


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arms", help="comma-separated subset of ARMS, staged under its own slug")
    arms, slug, title, target, stage_dir = select_arms(parser.parse_args(argv).arms)
    raw = BASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA256:
        raise SystemExit(f"{BASE.name} changed since it was pinned")
    base = json.loads(raw.decode("utf-8"))
    base_code = [c for c in base["cells"] if c["cell_type"] == "code"]
    head = [copy.deepcopy(c) for c in base_code[:BASE_CODE_CELLS]]
    for cell in head:
        cell["outputs"], cell["execution_count"] = [], None
    head_text = "\n".join("".join(c["source"]) for c in head)
    for needle in ("SECONDARY_WEIGHTS_PATH = (", "_secondary_expected_sha256 = \"" + INIT_SHA256,
                   '"scripts/train_unet_transformer.py": "' + TRAINER_SHA256, "ensure_dependencies(ARTIFACTS)"):
        if needle not in head_text:
            raise SystemExit(f"Guard failed -- base cells 0-3 lack {needle!r}")

    patched = patched_trainer()
    # A frozen prefix that names no module fails on the GPU hours later; check the model source now.
    with zipfile.ZipFile(PACK) as zf:
        unet_source = zf.read(UNET_MEMBER).decode("utf-8")
    for prefix in sorted({p for arm in arms for p in arm["freeze"]}):
        # "unet.x" is TemporalUNet3D.x; anything else is an attribute of UNetNodeTransformer.
        source, attribute = (unet_source, prefix[5:]) if prefix.startswith("unet.") else (patched, prefix)
        if "." in attribute or f"        self.{attribute} = " not in source:
            raise SystemExit(f"Guard failed -- freeze prefix {prefix!r} names no attribute of the model")
    splits = fold_a_splits()
    if len(splits[0]["train"]) < 100 or not splits[0]["test"]:
        raise SystemExit(f"implausible fold A: {len(splits[0]['train'])} train, {len(splits[0]['test'])} test")

    config = CELL_CONFIG
    for token, value in {
        "__ARMS__": json.dumps(arms),
        "__COMMON_ARGS__": json.dumps(COMMON_ARGS),
        "__SPLITS__": json.dumps(splits),
        "__BUDGET_MIN__": repr(BUDGET_MIN),
        "__ENCODER_PREFIXES__": json.dumps(ENCODER_PREFIXES),
        "__V1_CONTROL__": json.dumps(V1_CONTROL),
        "__TRAINER_SHA256__": TRAINER_SHA256,
        "__PATCHED_SHA256__": hashlib.sha256(patched.encode("utf-8")).hexdigest(),
        "__INIT_SHA256__": INIT_SHA256,
        "__HOLDOUT__": EXTERNAL_HOLDOUT_EMBRYO,
        "__EXCLUDED_FILMS__": json.dumps(EXCLUDED_FILMS),
        "__PATCHED_B64__": base64.b64encode(patched.encode("utf-8")).decode("ascii"),
    }.items():
        if config.count(token) != 1:
            raise SystemExit(f"template token {token} expected once, found {config.count(token)}")
        config = config.replace(token, value)
    new_sources = [config, CELL_TRAIN, CELL_SUMMARY]
    for i, source in enumerate(new_sources):
        compile(source, f"<unetft cell {BASE_CODE_CELLS + i}>", "exec")
    if "submission.csv" in "\n".join(new_sources):
        raise SystemExit("Guard failed -- measurement run must not touch submission.csv")

    notebook = {
        "cells": [{"cell_type": "markdown", "metadata": {}, "source": INTRO_MD.splitlines(keepends=True)},
                  *head, *[code_cell(s) for s in new_sources]],
        "metadata": base.get("metadata", {}),
        "nbformat": base.get("nbformat", 4),
        "nbformat_minor": base.get("nbformat_minor", 4),
    }
    text = json.dumps(notebook, indent=1) + "\n"
    metadata = {
        "id": f"amosokello451/{slug}", "title": title, "code_file": target.name,
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": ["gpu"],
        "dataset_sources": DATASET_SOURCES, "kernel_sources": [EXTERNAL_KERNEL],
        "competition_sources": ["biohub-cell-tracking-during-development"], "model_sources": [],
        "docker_image": DOCKER_IMAGE, "machine_shape": "NvidiaTeslaT4",
    }
    meta_text = json.dumps(metadata, indent=2) + "\n"
    if target == TARGET:  # the full build also keeps its copy at the repo root; a subset lives only in its stage dir
        TARGET.write_text(text, encoding="utf-8")
        (TARGET.parent / f"{slug}.kernel-metadata.json").write_text(meta_text, encoding="utf-8")
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / target.name).write_text(text, encoding="utf-8")
    (stage_dir / "kernel-metadata.json").write_text(meta_text, encoding="utf-8")
    print(f"Wrote {slug} ({len(text)} bytes), arms {[a['name'] for a in arms]}, staged in "
          f"{stage_dir.relative_to(ROOT)}")
    print(f"{len(TRAINER_PATCHES)} trainer patches applied once; fold A train {len(splits[0]['train'])} / "
          f"eval {len(splits[0]['test'])}")


if __name__ == "__main__":
    main()
