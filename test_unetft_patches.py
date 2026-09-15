"""Tests for build_unetft_notebook.py.

The patched trainer imports tracksdata/zarr/polars, which are Kaggle-only, so it
cannot be imported here. What can be proven locally is proven:

1. Every patch lands exactly once on the sha-pinned trainer and the result compiles.
2. The helpers the patches add actually work, executed with local CPU torch:
   `_ft_load_init` loads a full state dict and refuses a partial one (the failure
   `--unet-weights` hides), `_cycle` re-iterates without caching, and the three new
   augmentations keep shapes and do what they claim.
3. The build: fold A is embryo-disjoint and twin-free, cells 0-3 are verbatim,
   the embedded trainer is the patched text, and the structural lint passes.

    python test_unetft_patches.py
"""

from __future__ import annotations

import base64
import json
import re
import sys
import tempfile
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
                   "Path(name).is_absolute()"):
        check(f"patched trainer carries {needle!r}", needle in patched)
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


def test_build(patched: str) -> None:
    print("\nbuild")
    builder.main()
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
    check("arms are control and zebrahub with one recipe",
          [a["name"] for a in builder.ARMS] == ["control", "zebrahub"]
          and len({(a["div_loss_weight"], tuple(a["augmentations"])) for a in builder.ARMS}) == 1)
    check("hold-out embryo substituted", f'FT_EXTERNAL_HOLDOUT = "{builder.EXTERNAL_HOLDOUT_EMBRYO}"' in code[4])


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
        control = json.loads((work / "splits_foldA_control.json").read_text())[0]
        zebra = json.loads((work / "splits_foldA_zebrahub.json").read_text())[0]
        check("control trains on competition films only", control["train"] == ["6bba_a", "6bba_b"])
        check("zebrahub arm adds only valid, present, non-holdout crops",
              zebra["train"] == ["6bba_a", "6bba_b", str(root / "zs01_a")], f"{zebra['train']}")
        check("both arms evaluate on the same films", control["test"] == zebra["test"] == ["44b6_c"])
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
        check("missing crops drop the external arm instead of raising",
              [a["name"] for a in ns["FT_ARMS"]] == ["control"] and "external_crops" in ns["FT_FAILED"])
        check("control split is still written", (work2 / "splits_foldA_control.json").exists())


def main() -> int:
    patched = test_patches()
    test_helpers(patched)
    test_build(patched)
    test_external_splits()
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all unetft checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
