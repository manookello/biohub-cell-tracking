"""coordgate: score a coordinate head end to end on held-out films, paired with cap2's rows.

Why
---

coordhead v1 cut held-out position error (zs05 -11.8% vs the public head's -6.0%) and still
scored 0.950 on the public LB against the 0.953's public head. Position error does not
predict the score, so heads are now judged by the score itself: the 0.953's own validator
(official metric, per film) with the head swapped in, on held-out train films that the
cap2 runs also score with the public head. Same pipeline, same films, only the head
differs -> paired per-film deltas.

Films: the first GATE_PER_EMBRYO films of cap2-a's 6bba list and of cap2-b's 44b6 list.
Twins are excluded (they are the public LB). No crops: the question is competition imaging.

Output: coordgate/validator_results.csv (+ GATE_MANIFEST.json). Nothing is submitted.

    python build_coordgate_notebook.py --head heads/coordhead_v2c.pt --dataset amosokello451/biohub-coordhead-v2c

Never hand-edit the generated notebook; re-run this instead.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import build_cap2_notebook as cap2
import build_coordhead_submit_notebook as coordhead

ROOT = Path(__file__).resolve().parent
BASE, BASE_SHA256, OWNER = cap2.BASE, cap2.BASE_SHA256, cap2.OWNER
GATE_PER_EMBRYO = 16

CELL_FINAL = r'''# ---- coordgate: keep the validator rows, trim the rest ----
import shutil as _gate_shutil

_gate_root = WORKING_DIR / "coordgate"
_gate_root.mkdir(parents=True, exist_ok=True)
if VALIDATOR_STATS_PATH.exists():
    _gate_shutil.copy2(VALIDATOR_STATS_PATH, _gate_root / "validator_results.csv")
(_gate_root / "GATE_MANIFEST.json").write_text(json.dumps({
    "generator": "build_coordgate_notebook.py", "head": "__HEAD_NAME__", "head_sha256": "__HEAD_SHA__",
    "films": sorted(CAP2_SET), "val_stems": list(val_stems), "stage_failed": CAP2_STAGE_FAILED,
    "base_summary": PP_RESULTS.get("base"),
}, indent=2, default=str) + "\n")
print(f"COORDGATE: {len(val_stems)} films scored with {'__HEAD_NAME__'}", flush=True)
for _gate_scratch in (REPO_DIR, WORKING_DIR / "secondary_seed_weights", TRAIN_DIR):
    if _gate_scratch.is_symlink() or _gate_scratch.is_file():
        _gate_scratch.unlink()
    elif _gate_scratch.exists():
        _gate_shutil.rmtree(_gate_scratch, ignore_errors=True)
'''


def gate_films() -> list[str]:
    return cap2.films("a")[:GATE_PER_EMBRYO] + cap2.films("b")[:GATE_PER_EMBRYO]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args(argv)
    owner, ds_slug = args.dataset.split("/")
    if owner != OWNER:
        raise SystemExit(f"--dataset must be one of ours ({OWNER}/...)")
    head_sha = hashlib.sha256(args.head.read_bytes()).hexdigest()
    slug = f"biohub-coordgate-{ds_slug.removeprefix('biohub-')}"
    target = ROOT / f"{slug}.ipynb"
    stage_dir = ROOT / "kaggle_push" / slug.removeprefix("biohub-")

    raw = BASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA256:
        raise SystemExit(f"{BASE.name} changed since it was pinned")
    nb = copy.deepcopy(json.loads(raw.decode("utf-8")))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for cell in code:
        cell["outputs"], cell["execution_count"] = [], None
    text = {i: "".join(c["source"]) for i, c in enumerate(code)}
    text[0] = cap2.patch(cap2.patch(text[0], cap2.C0_VALIDATOR_OLD, cap2.C0_VALIDATOR_NEW, "cell 0 validator"),
                         cap2.C0_NPT_OLD, cap2.C0_NPT_NEW, "cell 0 n-per-type")
    staging = cap2.fill(cap2.C7_TRAIN_NEW, {"__FILMS__": json.dumps(gate_films()), "__CROP_EMBRYOS__": "[]",
                                            "__CROPS_KERNEL__": cap2.CROPS_KERNEL}, "staging")
    text[7] = cap2.patch(cap2.patch(text[7], cap2.C7_TRAIN_OLD, staging, "cell 7 TRAIN_DIR"),
                         cap2.C7_SELECT_OLD, cap2.C7_SELECT_NEW, "cell 7 selection")
    text[10] = cap2.patch(text[10], cap2.C10_OLD, cap2.C10_NEW, "cell 10 sweep")
    text[4] = cap2.patch(text[4], coordhead.C4_OLD, (
        f"# coordgate: head under test, sha256-pinned\n"
        f"_myhead = sorted(Path('/kaggle/input').rglob('{ds_slug}/{args.head.name}'))\n"
        f"if len(_myhead) == 1:\n"
        f"    import hashlib as _head_hashlib\n"
        f"    if _head_hashlib.sha256(_myhead[0].read_bytes()).hexdigest() != '{head_sha}':\n"
        f"        raise RuntimeError('coordinate head sha256 mismatch')\n"), "cell 4 head")
    for i, cell in enumerate(code):
        cell["source"] = text[i].splitlines(keepends=True)
    final = CELL_FINAL.replace("__HEAD_NAME__", args.head.name).replace("__HEAD_SHA__", head_sha)
    compile(final, "<coordgate final>", "exec")
    nb["cells"] = [{"cell_type": "markdown", "metadata": {},
                    "source": [f"# Biohub coordgate -- {args.head.name} on held-out films\n\n",
                               "Generated by `build_coordgate_notebook.py`; do not edit by hand.\n"]},
                   *code, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                           "source": final.splitlines(keepends=True)}]
    text_out = json.dumps(nb, indent=1) + "\n"
    datasets = [d for d in cap2.coordcap.DATASET_SOURCES if d != coordhead.PUBLIC_HEAD_DATASET] + [args.dataset]
    metadata = {
        "id": f"{OWNER}/{slug}", "title": slug.replace("biohub-", "Biohub ").replace("-", " "),
        "code_file": target.name, "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": ["gpu"],
        "dataset_sources": datasets, "kernel_sources": [],
        "competition_sources": ["biohub-cell-tracking-during-development"], "model_sources": [],
        "docker_image": cap2.coordcap.DOCKER_IMAGE, "machine_shape": "NvidiaTeslaT4",
    }
    meta_text = json.dumps(metadata, indent=2) + "\n"
    target.write_text(text_out, encoding="utf-8")
    (target.parent / f"{slug}.kernel-metadata.json").write_text(meta_text, encoding="utf-8")
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / target.name).write_text(text_out, encoding="utf-8")
    (stage_dir / "kernel-metadata.json").write_text(meta_text, encoding="utf-8")
    print(f"Wrote {target.name}, staged in {stage_dir.relative_to(ROOT)}: {len(gate_films())} films, head {args.head.name}")


if __name__ == "__main__":
    main()
