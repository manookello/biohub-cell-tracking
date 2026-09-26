"""dcgate: score DeepCenter v2 end to end on held-out films, paired with cap2's rows.

DeepCenter v2 (kernel biohub-dctrain, build_dctrain_notebook.py) was retrained with
regularisation on the shipped split -- fold s2026_val6bba trains on embryo 44b6 exactly like
the shipped pilkwang checkpoint, and holds out 6bba. Its best validation loss (0.0359, epoch 8)
beats the shipped model's 0.045, but it was never deployed: the comparison step crashed.

This kernel is the 0.953 with only the DeepCenter checkpoint swapped (cell 0: checkpoint
resolved from the mounted dctrain output, expected-epoch check off; cell 3: its sha256
pinned), and its validator pointed at GATE_FILMS held-out 6bba films from cap2-a's list. Both
the shipped model and v2 are trained on 44b6 only, so this is a like-for-like replacement
test; per-film rows pair with cap2-a's shipped-DeepCenter rows.

Output: dcgate/validator_results.csv (+ GATE_MANIFEST.json). Nothing is submitted.

    python build_dcgate_notebook.py

Never hand-edit the generated notebook; re-run this instead.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import build_cap2_notebook as cap2

ROOT = Path(__file__).resolve().parent
BASE, BASE_SHA256, OWNER = cap2.BASE, cap2.BASE_SHA256, cap2.OWNER
FOLD = "s2026_val6bba"
FOLD_SHA256 = "334f42d87b6c11d69151cf6cd08236442742cb949431fc998b56acfbe6e275a9"  # RUN_MANIFEST best.pt
DCTRAIN_KERNEL = f"{OWNER}/biohub-dctrain"
GATE_FILMS = 24
SLUG = "biohub-dcgate-v2"
TARGET = ROOT / f"{SLUG}.ipynb"
STAGE_DIR = ROOT / "kaggle_push" / "dcgate-v2"

C0_EPOCH_OLD = 'os.environ["BIOHUB_DEEPCENTER_EXPECTED_EPOCH"] = "2"\n'
C0_EPOCH_NEW = 'os.environ["BIOHUB_DEEPCENTER_EXPECTED_EPOCH"] = "0"  # dcgate: v2 checkpoint, epoch check off\n'
C0_CKPT_OLD = ('os.environ["BIOHUB_DEEPCENTER_CHECKPOINT"] = "/kaggle/input/biohub-deepcenter-unet3d-center-prior-v1/'
               'weights/full_frame_center/best.pt"\n')
C0_CKPT_NEW = r'''# dcgate: DeepCenter v2 (__FOLD__) from the mounted biohub-dctrain output
import pathlib as _dcg_pathlib
_dcg_found = sorted({p for pat in ("biohub-dctrain/dc_v2_folds/__FOLD__/best.pt",
                                   "*/biohub-dctrain/dc_v2_folds/__FOLD__/best.pt",
                                   "*/*/biohub-dctrain/dc_v2_folds/__FOLD__/best.pt")
                     for p in _dcg_pathlib.Path("/kaggle/input").glob(pat)})
if len(_dcg_found) != 1:
    raise FileNotFoundError(("DeepCenter v2 checkpoint mount", [str(p) for p in _dcg_found]))
os.environ["BIOHUB_DEEPCENTER_CHECKPOINT"] = str(_dcg_found[0])
'''
C3_SHA_OLD = '_deepcenter_expected_sha256 = "8040999a92f6b7bbd98fa8cf458141e045c0f9ad7c936bdb3b18e1f7edafe2a0"  \n'
C3_SHA_NEW = '_deepcenter_expected_sha256 = "__FOLD_SHA__"  # dcgate: DeepCenter v2 __FOLD__\n'

CELL_FINAL = r'''# ---- dcgate: keep the validator rows, trim the rest ----
import shutil as _gate_shutil

_gate_root = WORKING_DIR / "dcgate"
_gate_root.mkdir(parents=True, exist_ok=True)
if VALIDATOR_STATS_PATH.exists():
    _gate_shutil.copy2(VALIDATOR_STATS_PATH, _gate_root / "validator_results.csv")
(_gate_root / "GATE_MANIFEST.json").write_text(json.dumps({
    "generator": "build_dcgate_notebook.py", "fold": "__FOLD__",
    "deepcenter_checkpoint": os.environ.get("BIOHUB_DEEPCENTER_CHECKPOINT"),
    "deepcenter_loaded": bool(globals().get("DEEPCENTER_VETO_DETECTOR")),
    "films": sorted(CAP2_SET), "val_stems": list(val_stems), "stage_failed": CAP2_STAGE_FAILED,
    "base_summary": PP_RESULTS.get("base"),
}, indent=2, default=str) + "\n")
print(f"DCGATE: {len(val_stems)} films scored with DeepCenter v2 __FOLD__", flush=True)
for _gate_scratch in (REPO_DIR, WORKING_DIR / "secondary_seed_weights", TRAIN_DIR):
    if _gate_scratch.is_symlink() or _gate_scratch.is_file():
        _gate_scratch.unlink()
    elif _gate_scratch.exists():
        _gate_shutil.rmtree(_gate_scratch, ignore_errors=True)
'''


def main() -> None:
    raw = BASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA256:
        raise SystemExit(f"{BASE.name} changed since it was pinned")
    nb = copy.deepcopy(json.loads(raw.decode("utf-8")))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for cell in code:
        cell["outputs"], cell["execution_count"] = [], None
    text = {i: "".join(c["source"]) for i, c in enumerate(code)}
    sub = lambda s: s.replace("__FOLD__", FOLD).replace("__FOLD_SHA__", FOLD_SHA256)
    text[0] = cap2.patch(text[0], cap2.C0_VALIDATOR_OLD, cap2.C0_VALIDATOR_NEW, "cell 0 validator")
    text[0] = cap2.patch(text[0], cap2.C0_NPT_OLD, cap2.C0_NPT_NEW, "cell 0 n-per-type")
    text[0] = cap2.patch(text[0], C0_EPOCH_OLD, C0_EPOCH_NEW, "cell 0 expected epoch")
    text[0] = cap2.patch(text[0], C0_CKPT_OLD, sub(C0_CKPT_NEW), "cell 0 checkpoint")
    text[3] = cap2.patch(text[3], C3_SHA_OLD, sub(C3_SHA_NEW), "cell 3 sha")
    films = cap2.films("a")[:GATE_FILMS]
    staging = cap2.fill(cap2.C7_TRAIN_NEW, {"__FILMS__": json.dumps(films), "__CROP_EMBRYOS__": "[]",
                                            "__CROPS_KERNEL__": cap2.CROPS_KERNEL}, "staging")
    text[7] = cap2.patch(cap2.patch(text[7], cap2.C7_TRAIN_OLD, staging, "cell 7 TRAIN_DIR"),
                         cap2.C7_SELECT_OLD, cap2.C7_SELECT_NEW, "cell 7 selection")
    text[10] = cap2.patch(text[10], cap2.C10_OLD, cap2.C10_NEW, "cell 10 sweep")
    for i, cell in enumerate(code):
        cell["source"] = text[i].splitlines(keepends=True)
        compile(text[i], f"<dcgate cell {i}>", "exec")
    final = sub(CELL_FINAL)
    compile(final, "<dcgate final>", "exec")
    nb["cells"] = [{"cell_type": "markdown", "metadata": {},
                    "source": [f"# Biohub dcgate -- DeepCenter v2 {FOLD} on held-out 6bba films\n\n",
                               "Generated by `build_dcgate_notebook.py`; do not edit by hand.\n"]},
                   *code, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                           "source": final.splitlines(keepends=True)}]
    out = json.dumps(nb, indent=1) + "\n"
    metadata = {
        "id": f"{OWNER}/{SLUG}", "title": "Biohub dcgate v2", "code_file": TARGET.name,
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": ["gpu"],
        "dataset_sources": cap2.coordcap.DATASET_SOURCES, "kernel_sources": [DCTRAIN_KERNEL],
        "competition_sources": ["biohub-cell-tracking-during-development"], "model_sources": [],
        "docker_image": cap2.coordcap.DOCKER_IMAGE, "machine_shape": "NvidiaTeslaT4",
    }
    meta = json.dumps(metadata, indent=2) + "\n"
    TARGET.write_text(out, encoding="utf-8")
    (TARGET.parent / f"{SLUG}.kernel-metadata.json").write_text(meta, encoding="utf-8")
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    (STAGE_DIR / TARGET.name).write_text(out, encoding="utf-8")
    (STAGE_DIR / "kernel-metadata.json").write_text(meta, encoding="utf-8")
    print(f"Wrote {TARGET.name}, staged in {STAGE_DIR.relative_to(ROOT)}: {len(films)} 6bba films, DeepCenter {FOLD}")


if __name__ == "__main__":
    main()
