"""The 0.953 with OUR coordinate head in place of the public v1284 head: a submission candidate.

Source: baselines/baseline-0953-v1284.ipynb (public LB 0.953), verbatim except the one
line in cell 4 that locates the head, which now finds our file in our private Kaggle
Dataset and refuses to run unless its sha256 is the one trained here:

    _myhead = sorted(Path('/kaggle/input').rglob('biohub-v1284-head-s075/v1284_head.pt'))
 -> _myhead = sorted(Path('/kaggle/input').rglob('<our slug>/<file>'))  + sha256 pin

Mounts: the three pilkwang datasets, plus our head dataset instead of
anvithpothula/biohub-v1284-head-s075. The head is trained by `train_coord_head.py` on the
biohub-coordcap pairs (same architecture and file format, so no other code changes).

    python build_coordhead_submit_notebook.py --head heads/coordhead_v1.pt \
        --dataset amosokello451/biohub-coordhead-v1

Never hand-edit the generated notebook; re-run this instead.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import build_coordcap_notebook as coordcap

ROOT = Path(__file__).resolve().parent
BASE, BASE_SHA256 = coordcap.BASE, coordcap.BASE_SHA256
OWNER = coordcap.OWNER
PUBLIC_HEAD_DATASET = "anvithpothula/biohub-v1284-head-s075"
C4_OLD = "_myhead = sorted(Path('/kaggle/input').rglob('biohub-v1284-head-s075/v1284_head.pt'))\n"


def names(dataset: str) -> tuple[str, Path, Path]:
    slug = f"biohub-0953-{dataset.split('/')[1].removeprefix('biohub-')}"
    return slug, ROOT / f"{slug}.ipynb", ROOT / "kaggle_push" / slug.removeprefix("biohub-")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--head", type=Path, required=True, help="the trained head file (published in --dataset)")
    parser.add_argument("--dataset", required=True, help="owner/slug of the private Kaggle Dataset holding it")
    args = parser.parse_args(argv)
    owner, dataset_slug = args.dataset.split("/")
    if owner != OWNER:
        raise SystemExit(f"--dataset must be one of ours ({OWNER}/...)")
    head_sha = hashlib.sha256(args.head.read_bytes()).hexdigest()
    slug, target, stage_dir = names(args.dataset)

    raw = BASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA256:
        raise SystemExit(f"{BASE.name} changed since it was pinned")
    nb = copy.deepcopy(json.loads(raw.decode("utf-8")))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for cell in code:
        cell["outputs"], cell["execution_count"] = [], None
    c4 = "".join(code[4]["source"])
    if c4.count(C4_OLD) != 1:
        raise SystemExit(f"cell 4 head anchor expected once, found {c4.count(C4_OLD)}")
    c4_new = (
        f"# Our own coordinate head (train_coord_head.py on biohub-coordcap pairs), sha256-pinned.\n"
        f"_myhead = sorted(Path('/kaggle/input').rglob('{dataset_slug}/{args.head.name}'))\n"
        f"if len(_myhead) == 1:\n"
        f"    import hashlib as _head_hashlib\n"
        f"    _head_sha = _head_hashlib.sha256(_myhead[0].read_bytes()).hexdigest()\n"
        f"    if _head_sha != '{head_sha}':\n"
        f"        raise RuntimeError(('coordinate head sha256 mismatch', _head_sha))\n"
    )
    code[4]["source"] = c4.replace(C4_OLD, c4_new).splitlines(keepends=True)
    for i, cell in enumerate(code):
        compile("".join(cell["source"]), f"<{slug} cell {i}>", "exec")
    if PUBLIC_HEAD_DATASET.split("/")[1] in "".join(code[4]["source"]):
        raise SystemExit("Guard failed -- cell 4 still references the public head")

    text = json.dumps(nb, indent=1) + "\n"
    metadata = {
        "id": f"{OWNER}/{slug}", "title": slug.replace("biohub-", "Biohub ").replace("-", " "),
        "code_file": target.name, "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": ["gpu"],
        "dataset_sources": [d for d in coordcap.DATASET_SOURCES if d != PUBLIC_HEAD_DATASET] + [args.dataset],
        "kernel_sources": [], "competition_sources": ["biohub-cell-tracking-during-development"],
        "model_sources": [], "docker_image": coordcap.DOCKER_IMAGE, "machine_shape": "NvidiaTeslaT4",
    }
    meta_text = json.dumps(metadata, indent=2) + "\n"
    target.write_text(text, encoding="utf-8")
    (target.parent / f"{slug}.kernel-metadata.json").write_text(meta_text, encoding="utf-8")
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / target.name).write_text(text, encoding="utf-8")
    (stage_dir / "kernel-metadata.json").write_text(meta_text, encoding="utf-8")
    print(f"Wrote {target.name}, staged in {stage_dir.relative_to(ROOT)}: head {args.head.name} sha256 {head_sha[:12]}..., "
          f"mounts {metadata['dataset_sources']}")


if __name__ == "__main__":
    main()
