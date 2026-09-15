"""Division-stage dump over the dense Zebrahub crops: labels for the division ranker.

Why
---

The ranker trained on the competition's 151 GT divisions did not transfer between
embryos (divranker v2, gate G-A failed on both folds). The Zebrahub crops carry every
division: 57 usable crops from four external embryos, 1,681 divisions against the
competition's 151. The ranker learns from the pipeline's own candidates, so the pinned
0.947 pipeline has to run over the crops first -- that is this kernel.

How
---

Everything in `build_divdump_notebook.py` is reused unchanged: the same patches, the
same dump cell, the same final cell, the same guards that keep the scoring path
byte-identical. One extra patch replaces the validator's `TRAIN_DIR` with a
competition-layout directory of crop symlinks staged from the mounted
`biohub-zebrahub-crops` output. The validator then picks, predicts, scores and dumps
the crops exactly as it did the train films.

ZSNS001's main field of view is excluded: its tracks fork once per 34 nodes against
once per 204 in its own tail (kernel `biohub-forkgeom`), so its division labels are
wrong. Its tail and ZSNS003/004/005 are kept. The zs05 crops are included here --
the U-Net fine-tune holds zs05 out, but this ranker is judged on the competition
embryos, which no crop shares.

Output lands in `divdump/` with the layout `eval_division_holdout.py` reads.

Never hand-edit the generated notebook; re-run this instead.
"""

from __future__ import annotations

import json
from pathlib import Path

import build_divdump_notebook as dd

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "biohub-divdump-crops.ipynb"
STAGE_DIR = ROOT / "kaggle_push" / "divdump_crops"
SLUG = "biohub-divdump-crops"
TITLE = "Biohub divdump crops"
CROPS_KERNEL = "amosokello451/biohub-zebrahub-crops"
EXCLUDED_FILMS = ["ZSNS001"]

TRAIN_DIR_OLD = 'TRAIN_DIR = COMP_DIR / "train"\n'
TRAIN_DIR_NEW = r'''# divdump-crops: the validator reads the Zebrahub crops, staged as a train/ directory.
import shutil as _zh_shutil

TRAIN_DIR = WORKING_DIR / "zh_train"
ZH_EXCLUDED_FILMS = set(json.loads(r"""__EXCLUDED_FILMS__"""))
ZH_STAGED: dict[str, list[str]] = {"crops": [], "excluded": [], "invalid": [], "missing": []}
_zh_input_root = Path(os.environ.get("BIOHUB_DDC_INPUT_ROOT", "/kaggle/input"))
_zh_manifests = sorted(_zh_input_root.rglob("CROPS_MANIFEST.json"))
if len(_zh_manifests) != 1:
    raise RuntimeError(f"expected one CROPS_MANIFEST.json under {_zh_input_root}, found {len(_zh_manifests)}")
_zh_crop_root = _zh_manifests[0].parent
if TRAIN_DIR.exists():
    _zh_shutil.rmtree(TRAIN_DIR)
TRAIN_DIR.mkdir(parents=True)
for _zh_stem, _zh_crop in sorted(json.loads(_zh_manifests[0].read_text())["crops"].items()):
    if _zh_crop.get("film") in ZH_EXCLUDED_FILMS:
        ZH_STAGED["excluded"].append(_zh_stem)
        continue
    if not (_zh_crop.get("validation") or {}).get("ok"):
        ZH_STAGED["invalid"].append(_zh_stem)
        continue
    _zh_pair = [_zh_crop_root / f"{_zh_stem}{_zh_suffix}" for _zh_suffix in (".zarr", ".geff")]
    if not all(p.exists() for p in _zh_pair):
        ZH_STAGED["missing"].append(_zh_stem)
        continue
    for _zh_source in _zh_pair:
        _zh_link = TRAIN_DIR / _zh_source.name
        try:
            _zh_link.symlink_to(_zh_source, target_is_directory=True)
        except OSError:  # no symlink privilege (Windows test runs): copy instead
            _zh_shutil.copytree(_zh_source, _zh_link)
    ZH_STAGED["crops"].append(_zh_stem)
(WORKING_DIR / "zh_train_staged.json").write_text(json.dumps(ZH_STAGED, indent=2))
print(f"DIVDUMP-CROPS: staged {len(ZH_STAGED['crops'])} crops from {_zh_crop_root}; excluded "
      f"{len(ZH_STAGED['excluded'])} ({sorted(ZH_EXCLUDED_FILMS)}), invalid {len(ZH_STAGED['invalid'])}, "
      f"missing {len(ZH_STAGED['missing'])}", flush=True)
if not ZH_STAGED["crops"]:
    raise RuntimeError("no usable crops staged")
'''


def crops_patch() -> tuple[int, str, str]:
    new = TRAIN_DIR_NEW.replace("__EXCLUDED_FILMS__", json.dumps(EXCLUDED_FILMS))
    if "__EXCLUDED_FILMS__" in new:
        raise SystemExit("template token __EXCLUDED_FILMS__ not substituted")
    compile(new, "<crops staging>", "exec")
    return dd.C7, TRAIN_DIR_OLD, new


def main() -> None:
    # dd.main() reads these module globals at call time; point them at this kernel.
    saved = {name: getattr(dd, name) for name in ("TARGET", "STAGE_DIR", "SLUG", "TITLE", "PATCHES")}
    dd.TARGET, dd.STAGE_DIR, dd.SLUG, dd.TITLE = TARGET, STAGE_DIR, SLUG, TITLE
    # The staging patch goes first: C7_NEW edits a later line of the same cell.
    dd.PATCHES = [crops_patch(), *saved["PATCHES"]]
    try:
        dd.main()
    finally:
        for name, value in saved.items():
            setattr(dd, name, value)

    code = ["".join(c["source"]) for c in json.loads(TARGET.read_text(encoding="utf-8"))["cells"]]
    whole = "\n".join(code)
    for label, needle in {
        "validator reads the staged crops": 'TRAIN_DIR = WORKING_DIR / "zh_train"',
        "competition train dir gone": None,
        "ZSNS001 excluded": '"""["ZSNS001"]"""',
        "every division film still selected": "_dd_div = [s for s in ranked if division_flags[s]]",
    }.items():
        if needle is None:
            if 'TRAIN_DIR = COMP_DIR / "train"' in whole:
                raise SystemExit(f"Guard failed -- {label}")
        elif needle not in whole:
            raise SystemExit(f"Guard failed -- {label}: missing {needle!r}")
    if whole.index('TRAIN_DIR = WORKING_DIR / "zh_train"') > whole.index("def _stem_has_gt_division("):
        raise SystemExit("Guard failed -- crops are staged after the validator starts selecting")

    for meta_path in (TARGET.parent / f"{SLUG}.kernel-metadata.json", STAGE_DIR / "kernel-metadata.json"):
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        metadata["kernel_sources"] = [CROPS_KERNEL]
        meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"crops kernel mounted: {CROPS_KERNEL}; excluded films {EXCLUDED_FILMS}")


if __name__ == "__main__":
    main()
