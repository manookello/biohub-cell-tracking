"""The pinned 0.947 with a lower detection threshold: a submission candidate.

Source: baselines/baseline-0947-harmonic-fusion.ipynb (public LB 0.947), verbatim except:

    cell 0   BIOHUB_DET_THRESHOLD 0.965 -> --threshold
    cell 0   BIOHUB_PPSWEEP_SELECT_MARGIN 0.001 -> 99   (the sweep measures, never rewrites submission.csv)
    cell 1   the configuration guard, updated to expect both

Why
---

`biohub-unetgate-calib` (2026-09-24) scored the shipped pipeline on 16 crops of the
held-out Zebrahub embryo zs05 -- imaging no model here has seen -- at five detection
thresholds. Every step down helped, each with a paired-bootstrap CI above zero:

    0.965 (pinned) 0.64713 | 0.95 +0.0093 | 0.92 +0.0189 | 0.88 +0.0243 | 0.80 +0.0301

and it explained the whole gain of the U-Net fine-tunes (frozen - base@0.80 +0.004
[-0.007, +0.015]). The 0.965 was tuned on public-LB films the U-Net memorised; on
unseen imaging the shipped model under-detects. On the competition films the pipeline
also under-produces nodes (T_pred/T_true 0.708 on 44b6), so more detections move the
node count toward the truth, not past it.

The public LB cannot confirm this -- its films are memorised twins. Per the own-models
plan it is a no-regression check only: a drop <= 0.002 is tolerated. The stock
validator stays on (8 memorised train films, pinned-run reference proxy 0.94904) as a
second no-regression reading.

    python build_detthr_notebook.py --threshold 0.88

Never hand-edit the generated notebook; re-run this instead.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import build_unetft_notebook as unetft

ROOT = Path(__file__).resolve().parent
BASE = unetft.BASE
BASE_SHA256 = unetft.BASE_SHA256
OWNER = "amosokello451"
PINNED_THRESHOLD = 0.965

C0_THRESHOLD_OLD = 'os.environ["BIOHUB_DET_THRESHOLD"] = "0.965"\n'
C0_MARGIN_OLD = 'os.environ["BIOHUB_PPSWEEP_SELECT_MARGIN"] = "0.001"\n'
C0_MARGIN_NEW = 'os.environ["BIOHUB_PPSWEEP_SELECT_MARGIN"] = "99"\n'
C1_THRESHOLD_OLD = '    "BIOHUB_DET_THRESHOLD": 0.965,\n'
C1_MARGIN_ANCHOR = "_EXPECTED_NUMERIC = {\n"


def names(threshold: float) -> tuple[str, Path, Path]:
    """(slug, notebook, stage dir)."""
    slug = f"biohub-0947-det{round(threshold * 1000):03d}"
    return slug, ROOT / f"{slug}.ipynb", ROOT / "kaggle_push" / slug.removeprefix("biohub-")


def patch(source: str, old: str, new: str, label: str) -> str:
    if source.count(old) != 1:
        raise SystemExit(f"{label}: anchor expected once, found {source.count(old)}: {old!r}")
    return source.replace(old, new)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--threshold", type=float, required=True)
    threshold = parser.parse_args(argv).threshold
    if not 0.75 <= threshold < PINNED_THRESHOLD:
        raise SystemExit(f"--threshold {threshold}: expected [0.75, {PINNED_THRESHOLD}) -- "
                         "outside the range unetgate-calib measured, or not a change")
    slug, target, stage_dir = names(threshold)

    raw = BASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA256:
        raise SystemExit(f"{BASE.name} changed since it was pinned")
    base = json.loads(raw.decode("utf-8"))
    nb = copy.deepcopy(base)
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for cell in code:
        cell["outputs"], cell["execution_count"] = [], None

    c0 = "".join(code[0]["source"])
    c0 = patch(c0, C0_THRESHOLD_OLD, f'os.environ["BIOHUB_DET_THRESHOLD"] = "{threshold}"  '
               f"# pinned 0.965; build_detthr_notebook.py (unetgate-calib, zs05)\n", "cell 0 threshold")
    c0 = patch(c0, C0_MARGIN_OLD, C0_MARGIN_NEW, "cell 0 sweep margin")
    code[0]["source"] = c0.splitlines(keepends=True)
    c1 = "".join(code[1]["source"])
    c1 = patch(c1, C1_THRESHOLD_OLD, f'    "BIOHUB_DET_THRESHOLD": {threshold},\n', "cell 1 guard threshold")
    c1 = patch(c1, C1_MARGIN_ANCHOR, C1_MARGIN_ANCHOR + '    "BIOHUB_PPSWEEP_SELECT_MARGIN": 99,\n',
               "cell 1 guard margin")
    code[1]["source"] = c1.splitlines(keepends=True)
    for i, cell in enumerate(code):
        compile("".join(cell["source"]), f"<{slug} cell {i}>", "exec")

    text = json.dumps(nb, indent=1) + "\n"
    target.write_text(text, encoding="utf-8")
    metadata = {
        "id": f"{OWNER}/{slug}", "title": slug.replace("biohub-", "Biohub ").replace("-", " "),
        "code_file": target.name, "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": ["gpu"],
        "dataset_sources": unetft.DATASET_SOURCES, "kernel_sources": [],
        "competition_sources": ["biohub-cell-tracking-during-development"], "model_sources": [],
        "docker_image": unetft.DOCKER_IMAGE, "machine_shape": "NvidiaTeslaT4",
    }
    meta_text = json.dumps(metadata, indent=2) + "\n"
    (target.parent / f"{slug}.kernel-metadata.json").write_text(meta_text, encoding="utf-8")
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / target.name).write_text(text, encoding="utf-8")
    (stage_dir / "kernel-metadata.json").write_text(meta_text, encoding="utf-8")
    print(f"Wrote {target.name}, staged in {stage_dir.relative_to(ROOT)}: DET_THRESHOLD {threshold}, sweep pinned")


if __name__ == "__main__":
    main()
