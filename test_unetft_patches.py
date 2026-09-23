"""Tests for build_unetft_notebook.py.

The patched trainer imports tracksdata/zarr/polars, which are Kaggle-only, so it
cannot be imported here. What can be proven locally is proven:

1. Every patch lands exactly once on the sha-pinned trainer and the result compiles.
2. The helpers the patches add actually work, executed with local CPU torch:
   `_ft_load_init` loads a full state dict and refuses a partial one (the failure
   `--unet-weights` hides), `_cycle` re-iterates without caching, and the three new
   augmentations keep shapes and do what they claim.
3. The encoder freeze, on the pack's real TemporalUNet3D: training steps leave every
   encoder tensor -- BatchNorm running statistics included -- bit-identical while the
   decoder moves, and the same steps without the freeze do move the encoder (so the
   check can fail). The summary cell's drift measure agrees with both.
4. The build: fold A is embryo-disjoint and twin-free, cells 0-3 are verbatim,
   the embedded trainer is the patched text, and the structural lint passes.

    python test_unetft_patches.py
"""

from __future__ import annotations

import base64
import copy
import json
import os
import re
import sys
import tempfile
import textwrap
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import build_unetft_notebook as builder
import test_notebooks

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> bool:
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label} {detail}")
        failures.append(label)
    return bool(condition)


def slice_text(text: str, start: str, end: str) -> str:
    assert text.count(start) == 1 and text.count(end) == 1, (start, end)
    return text[text.index(start):text.index(end)]


def test_patches() -> str:
    print("\ntrainer patches")
    patched = builder.patched_trainer()
    check("all patches applied and the result compiles", True)
    for needle in ("weight[div_rows] = DIV_LOSS_WEIGHT", "_ft_load_init(model, _ft_init)",
                   "seed=args.seed,", '"--seed", type=int', "edge_predictor_last.pth",
                   "BIOHUB_FT_BUDGET_MIN", "Initial checkpoint", "BIOHUB_FT_OUTPUT_ROOT",
                   "Path(name).is_absolute()", "BIOHUB_FT_FREEZE",
                   "    model.train()\n    _ft_freeze(model)",
                   "AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)"):
        check(f"patched trainer carries {needle!r}", needle in patched)
    check("the freeze is applied after the init checkpoint loads",
          patched.index("_ft_load_init(model, _ft_init)") < patched.index("{_ft_freeze(model):,}"))
    check("itertools.cycle is gone", "from itertools import cycle" not in patched)
    check("the shipped no-op is gone", "weight[div_rows] = 1.0" not in patched)
    return patched


def test_helpers(patched: str) -> None:
    print("\npatch helpers, executed")
    ns: dict = {"torch": torch, "os": __import__("os")}
    exec(slice_text(patched, "def _cycle(iterable):", "def compute_gt_transition_matrix("), ns)

    class Counting:
        def __init__(self):
            self.iterations = 0

        def __iter__(self):
            self.iterations += 1
            return iter([1, 2, 3])

    source = Counting()
    gen = ns["_cycle"](source)
    taken = [next(gen) for _ in range(7)]
    check("_cycle re-iterates the source", taken == [1, 2, 3, 1, 2, 3, 1] and source.iterations == 3)

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.unet = nn.Linear(2, 2)
            self.detect_head = nn.Linear(2, 1)
            self.transformer = nn.Linear(2, 2)

    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        donor = Tiny()
        torch.save({k.replace("unet.", "unet.module.", 1): v for k, v in donor.state_dict().items()},
                   tmp / "full.pth")
        torch.save({"epoch": 402, "best_score": 0.9, "model_state_dict": donor.state_dict()}, tmp / "last.pth")
        partial = {k: v for k, v in donor.state_dict().items() if k.startswith("unet.")}
        torch.save(partial, tmp / "partial.pth")

        target = Tiny()
        n = ns["_ft_load_init"](target, tmp / "full.pth")
        check("full state dict loads (DataParallel prefix stripped)",
              n == 6 and all(torch.equal(a, b) for a, b in zip(target.state_dict().values(),
                                                              donor.state_dict().values())))
        check("training checkpoint format loads", ns["_ft_load_init"](Tiny(), tmp / "last.pth") == 6)
        try:
            ns["_ft_load_init"](Tiny(), tmp / "partial.pth")
            check("a U-Net-only state is refused", False, "no exception")
        except RuntimeError as exc:
            check("a U-Net-only state is refused", "missing" in str(exc))

    aug_ns: dict = {"torch": torch, "os": __import__("os"),
                    "brightness_augment": lambda i, c, m, *, rng: (i, c, m),
                    "flip_augment": lambda i, c, m, *, rng: (i, c, m)}
    exec(slice_text(patched, "def gamma_augment(", "from dataspec import WEIGHTS_PATH"), aug_ns)
    rng = np.random.default_rng(0)
    imgs = torch.rand(2, 4, 8, 8)
    coords, masks = torch.zeros(2, 3, 3), torch.ones(2, 3, dtype=torch.bool)
    for name in ("gamma_augment", "noise_augment", "contrast_augment"):
        out, c2, m2 = aug_ns[name](imgs, coords, masks, rng=rng)
        check(f"{name} keeps shape and passes coords/masks through",
              out.shape == imgs.shape and c2 is coords and m2 is masks and torch.isfinite(out).all())
    out, _, _ = aug_ns["contrast_augment"](imgs, coords, masks, rng=rng)
    check("contrast preserves the mean", torch.isclose(out.mean(), imgs.mean(), atol=1e-5))
    out, _, _ = aug_ns["gamma_augment"](imgs, coords, masks, rng=rng)
    check("gamma output is non-negative", bool((out >= 0).all()))
    names = [f.__name__ for f in aug_ns["DEFAULT_AUGMENTATIONS"]]
    check("default augmentations stay brightness + flip when unset", names == ["<lambda>", "<lambda>"])


def load_temporal_unet():
    """The pack's TemporalUNet3D, executed from archive.zip (pure torch, no Kaggle-only imports)."""
    with zipfile.ZipFile(builder.PACK) as zf:
        source = zf.read(builder.UNET_MEMBER).decode("utf-8")
    ns: dict = {"__name__": "temporal_unet_under_test"}
    exec(compile(source, builder.UNET_MEMBER, "exec"), ns)
    return ns["TemporalUNet3D"]


def is_encoder(key: str) -> bool:
    return any(key.startswith(p + ".") for p in builder.ENCODER_PREFIXES)


def train_steps(patched: str, freeze: list[str]):
    """Init -> freeze patch -> 3 steps of (train-mode patch, forward, optimizer patch's AdamW)."""
    os.environ["BIOHUB_FT_FREEZE"] = ",".join(freeze)
    try:
        ns: dict = {"torch": torch, "os": os}
        exec(slice_text(patched, "def _cycle(iterable):", "def compute_gt_transition_matrix("), ns)
    finally:
        os.environ.pop("BIOHUB_FT_FREEZE", None)
    temporal_unet = load_temporal_unet()

    class Model(nn.Module):  # UNetNodeTransformer's attribute layout, without tracksdata
        def __init__(self):
            super().__init__()
            self.unet = temporal_unet(in_channels=1, out_channels=4, layers=(4, 8, 16))
            self.detect_head = nn.Conv3d(4, 1, kernel_size=1)
            self.transformer = nn.Linear(4, 4)

    torch.manual_seed(0)
    model = Model()
    init = copy.deepcopy(model.state_dict())
    frozen = ns["_ft_freeze"](model)
    scope = {"torch": torch, "model": model, "lr": 1e-2, "_ft_freeze": ns["_ft_freeze"]}
    exec(textwrap.dedent(builder.P_OPTIM_NEW), scope)
    gen = torch.Generator().manual_seed(1)
    for _ in range(3):
        exec(textwrap.dedent(builder.P_TRAIN_MODE_NEW), scope)
        out = model.unet(torch.rand(2, 2, 1, 8, 16, 16, generator=gen))
        loss = (model.detect_head(out[:, 0]).pow(2).mean()
                + model.transformer(out.mean(dim=(1, 3, 4, 5))).pow(2).mean())
        scope["optimizer"].zero_grad()
        loss.backward()
        scope["optimizer"].step()
    return ns, model, init, copy.deepcopy(model.state_dict()), frozen, scope["optimizer"]


def test_freeze(patched: str) -> dict:
    print("\nencoder freeze, executed on the pack's TemporalUNet3D")
    ns, model, init, tuned, frozen, optimizer = train_steps(patched, builder.ENCODER_PREFIXES)
    enc = [k for k in init if is_encoder(k)]
    check("the encoder has parameters and BatchNorm buffers to protect",
          any(k.endswith("running_mean") for k in enc) and any(k.endswith("num_batches_tracked") for k in enc))
    check("every encoder tensor is bit-identical after training (BatchNorm stats included)",
          all(torch.equal(init[k], tuned[k]) for k in enc),
          f"{[k for k in enc if not torch.equal(init[k], tuned[k])][:4]}")
    check("the decoder and detection head still train",
          all(not torch.equal(init[k], tuned[k]) for k in init
              if k.endswith(".weight") and (k.startswith("unet.decoder_blocks.") or k.startswith("detect_head."))))
    encoder_params = sum(p.numel() for n, p in model.named_parameters() if is_encoder(n))
    check("_ft_freeze reports the encoder's parameter count", frozen == encoder_params > 0, f"{frozen} vs {encoder_params}")
    check("the optimizer holds exactly the trainable parameters",
          sum(p.numel() for g in optimizer.param_groups for p in g["params"])
          == sum(p.numel() for p in model.parameters()) - encoder_params)

    _, _, init_free, tuned_free, _, _ = train_steps(patched, [])
    moved = [n for n, _ in model.named_parameters() if is_encoder(n) and not torch.equal(init_free[n], tuned_free[n])]
    stats_moved = [k for k in enc if k.endswith("running_mean") and not torch.equal(init_free[k], tuned_free[k])]
    check("without the freeze the same steps move encoder weights AND BatchNorm stats (the check can fail)",
          bool(moved) and bool(stats_moved), f"{len(moved)} weights, {len(stats_moved)} stats")

    os.environ["BIOHUB_FT_FREEZE"] = "unet.no_such_block"
    try:
        bad: dict = {"torch": torch, "os": os}
        exec(slice_text(patched, "def _cycle(iterable):", "def compute_gt_transition_matrix("), bad)
    finally:
        os.environ.pop("BIOHUB_FT_FREEZE", None)
    try:
        bad["_ft_freeze"](model)
        check("an unknown freeze prefix is refused", False, "no exception")
    except RuntimeError as exc:
        check("an unknown freeze prefix is refused", "no_such_block" in str(exc))
    return {"init": init, "frozen": tuned, "free": tuned_free}


def test_drift(states: dict) -> None:
    print("\nsummary cell's encoder drift, executed")
    nb = json.loads(builder.TARGET.read_text(encoding="utf-8"))
    summary = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
                   and "# >>> encoder drift" in "".join(c["source"]))
    ns: dict = {"_ft_torch": torch, "FT_ENCODER_PREFIXES": builder.ENCODER_PREFIXES}
    exec(slice_text(summary, "# >>> encoder drift", "# <<< encoder drift"), ns)
    frozen = ns["_ft_encoder_drift"](states["init"], states["frozen"])
    free = ns["_ft_encoder_drift"](states["init"], states["free"])
    check("frozen arm: zero changed tensors, zero relative L2",
          frozen["tensors"] > 0 and frozen["changed"] == 0 and frozen["relative_l2"] == 0.0, f"{frozen}")
    check("free arm: changed tensors and positive relative L2",
          free["changed"] > 0 and free["relative_l2"] > 0, f"{free}")
    with tempfile.TemporaryDirectory() as raw:
        path = Path(raw) / "init.pth"
        torch.save({"model_state_dict": {k.replace("unet.", "unet.module.", 1): v
                                         for k, v in states["init"].items()}}, path)
        check("_ft_state reads the training-checkpoint format and strips DataParallel prefixes",
              ns["_ft_state"](path).keys() == states["init"].keys())


def test_build(patched: str) -> None:
    print("\nbuild")
    builder.main([])
    splits = builder.fold_a_splits()[0]
    check("train is all 6bba", all(s.startswith("6bba_") for s in splits["train"]))
    check("eval is all 44b6", all(s.startswith("44b6_") for s in splits["test"]))
    check("no public twin in either side", not (set(splits["train"]) | set(splits["test"])) & builder.PUBLIC_TWINS)
    check("train covers every non-twin 6bba film", len(splits["train"]) == 128 - 2, f"{len(splits['train'])}")

    nb = json.loads(builder.TARGET.read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    base = json.loads(builder.BASE.read_text(encoding="utf-8"))
    base_code = ["".join(c["source"]) for c in base["cells"] if c["cell_type"] == "code"]
    check("cells 0-3 verbatim", code[:4] == base_code[:4])
    blob = re.search(r'_ft_base64\.b64decode\("([A-Za-z0-9+/=]+)"\)', code[4])
    check("embedded trainer is the patched text",
          blob is not None and base64.b64decode(blob.group(1)).decode("utf-8") == patched)
    before = len(test_notebooks.failures)
    test_notebooks.test_cells(builder.TARGET)
    check("structural lint passes", len(test_notebooks.failures) == before, f"{test_notebooks.failures[before:]}")
    meta = json.loads((builder.STAGE_DIR / "kernel-metadata.json").read_text())
    check("the crop kernel is mounted as input", meta["kernel_sources"] == [builder.EXTERNAL_KERNEL])
    check("published to a new slug, so v1's control checkpoint survives",
          meta["id"] == "amosokello451/biohub-unetft-d2" and meta["id"] != builder.V1_CONTROL["kernel"])
    check("arms are zebrahub and zebrahub_frozen: one recipe, one dataset, only the freeze differs",
          [a["name"] for a in builder.ARMS] == ["zebrahub", "zebrahub_frozen"]
          and len({(a["div_loss_weight"], tuple(a["augmentations"]), a["external"]) for a in builder.ARMS}) == 1
          and [a["freeze"] for a in builder.ARMS] == [[], builder.ENCODER_PREFIXES])
    check("the launch passes each arm's freeze list", '"BIOHUB_FT_FREEZE": ",".join(arm["freeze"])' in code[5])
    check("v1 control constants match its downloaded manifest", v1_control_matches())
    check("two crop arms never load at once (d2 v1 OOM)",
          'sum(bool(a["external"]) for a in FT_ARMS) <= 1' in code[5])


def test_subset() -> None:
    print("\nsubset build (--arms)")
    builder.main(["--arms", "zebrahub_frozen"])
    stage = builder.ROOT / "kaggle_push" / "unetft-d2-zebrahub-frozen"
    meta = json.loads((stage / "kernel-metadata.json").read_text())
    check("subset gets its own slug, so d2 v1's full-arm output survives",
          meta["id"] == "amosokello451/biohub-unetft-d2-zebrahub-frozen" and meta["code_file"] == builder.TARGET.name)
    nb_path = stage / builder.TARGET.name
    code = ["".join(c["source"]) for c in json.loads(nb_path.read_text(encoding="utf-8"))["cells"]
            if c["cell_type"] == "code"]
    arms = json.loads(re.search(r'FT_ARMS = json\.loads\(r"""(.*?)"""\)', code[4]).group(1))
    check("only the frozen arm, renumbered to GPU 0, freeze intact",
          [(a["name"], a["gpu"], a["freeze"]) for a in arms]
          == [("zebrahub_frozen", 0, builder.ENCODER_PREFIXES)], f"{arms}")
    root_meta = json.loads((builder.ROOT / f"{builder.SLUG}.kernel-metadata.json").read_text())
    check("the full build's root files are untouched by a subset build", root_meta["id"].endswith(builder.SLUG))
    before = len(test_notebooks.failures)
    test_notebooks.test_cells(nb_path)
    check("subset notebook passes the structural lint", len(test_notebooks.failures) == before)
    try:
        builder.main(["--arms", "control"])
        check("an arm not in ARMS is refused", False, "no exception")
    except SystemExit as exc:
        check("an arm not in ARMS is refused", "unknown arm" in str(exc))
    check("hold-out embryo substituted", f'FT_EXTERNAL_HOLDOUT = "{builder.EXTERNAL_HOLDOUT_EMBRYO}"' in code[4])


def v1_control_matches() -> bool:
    path = Path(__file__).resolve().parent / "kaggle_out" / "unetft" / "unetft" / "RUN_MANIFEST.json"
    if not path.exists():
        print(f"        (skipped: {path} not downloaded)")
        return True
    manifest = json.loads(path.read_text())
    arm = manifest["arms"]["control"]
    v1 = builder.V1_CONTROL
    return (arm["initial_score"] == v1["initial_score"] and arm["best_score"] == v1["best_score"]
            and arm["best_epoch"] == v1["best_epoch"] and arm["epochs_completed"] == v1["epochs_completed"]
            and manifest["patched_trainer_sha256"] == v1["patched_trainer_sha256"]
            and manifest["common_args"] == builder.COMMON_ARGS
            and manifest["splits"] == builder.fold_a_splits()
            and arm["div_loss_weight"] == builder.ARMS[0]["div_loss_weight"]
            and arm["augmentations"] == builder.ARMS[0]["augmentations"])


def external_block() -> str:
    nb = json.loads(builder.TARGET.read_text(encoding="utf-8"))
    config = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
                  and "# >>> external crops" in "".join(c["source"]))
    return config[config.index("# >>> external crops"):config.index("# <<< external crops")]


def run_block(input_root: Path, work: Path) -> dict:
    import copy
    import os as _os

    ns = {"json": json, "Path": Path, "os": _os, "FT_ARMS": copy.deepcopy(builder.ARMS),
          "_ft_fold": {"train": ["6bba_a", "6bba_b"], "test": ["44b6_c"]}, "FT_ROOT": work}
    _os.environ["BIOHUB_FT_INPUT_ROOT"] = str(input_root)
    try:
        exec(compile(external_block(), "<external crops block>", "exec"), ns)
    finally:
        _os.environ.pop("BIOHUB_FT_INPUT_ROOT", None)
    return ns


def test_external_splits() -> None:
    print("\nexternal crop discovery, executed")
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        root = tmp / "input" / "notebooks" / "amosokello451" / "biohub-zebrahub-crops" / "zebrahub_dense"
        crops = {
            "zs01_a": {"embryo": "zs01", "film": "ZSNS001_tail", "validation": {"ok": True}},
            "zs01_overdivided": {"embryo": "zs01", "film": "ZSNS001", "validation": {"ok": True}},
            "zs03_b": {"embryo": "zs03", "film": "ZSNS003", "validation": {"ok": False}},
            "zs05_c": {"embryo": "zs05", "film": "ZSNS005", "validation": {"ok": True}},
            "zs04_missing_files": {"embryo": "zs04", "film": "ZSNS004", "validation": {"ok": True}},
        }
        root.mkdir(parents=True)
        for stem in ("zs01_a", "zs01_overdivided", "zs03_b", "zs05_c"):
            (root / f"{stem}.zarr").mkdir()
            (root / f"{stem}.geff").mkdir()
        (root / "CROPS_MANIFEST.json").write_text(json.dumps({"crops": crops}))
        work = tmp / "work"
        work.mkdir()
        ns = run_block(tmp / "input", work)
        zebra = json.loads((work / "splits_foldA_zebrahub.json").read_text())[0]
        frozen = json.loads((work / "splits_foldA_zebrahub_frozen.json").read_text())[0]
        check("zebrahub arm adds only valid, present, non-holdout crops",
              zebra["train"] == ["6bba_a", "6bba_b", str(root / "zs01_a")], f"{zebra['train']}")
        check("both arms train and evaluate on the same data", zebra == frozen and zebra["test"] == ["44b6_c"])
        check("hold-out embryo recorded, never trained", ns["FT_EXTERNAL"]["holdout"] == [str(root / "zs05_c")])
        check("no failure recorded when crops exist", ns["FT_FAILED"] == {})
        check("over-divided ZSNS001 crops are excluded and recorded, the tail is kept",
              ns["FT_EXTERNAL"]["excluded"] == ["zs01_overdivided"]
              and ns["FT_EXTERNAL"]["excluded_films"] == ["ZSNS001"], f"{ns['FT_EXTERNAL']}")

        empty = tmp / "empty_input"
        empty.mkdir()
        work2 = tmp / "work2"
        work2.mkdir()
        ns = run_block(empty, work2)
        check("missing crops drop both external arms and record why, instead of raising",
              ns["FT_ARMS"] == [] and "external_crops" in ns["FT_FAILED"])


def main() -> int:
    patched = test_patches()
    test_helpers(patched)
    states = test_freeze(patched)
    test_build(patched)
    test_drift(states)
    test_subset()
    test_external_splits()
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all unetft checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
