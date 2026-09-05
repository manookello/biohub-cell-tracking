"""Build the 0.941 bank + fixed-instrument notebook.

Source: public/analyticaobscura__biohub-lb-941/biohub-lb-941.ipynb
        (Kaggle `analyticaobscura/biohub-lb-941`, public LB 0.941).

That notebook is the public 0.940 plus exactly two knobs:
    BIOHUB_GAP_CLOSE_UM                  5.8  -> 5.0
    BIOHUB_DEEPCENTER_SAFE_DIV_THRESHOLD 0.12 -> 0.25   (veto made STRICTER)
plus the matching cell-1 guard update for GAP_CLOSE_UM. We take it unmodified so
this run banks a 0.941 floor, and add ONE change of our own:

    E0  BIOHUB_VALIDATOR_N_PER_TYPE  2 -> 10

Why E0 matters more than anything else we could spend a run on: the built-in
validator defaults to 2 held-out volumes per embryo-type prefix, which gave us
4 volumes and **7 division events**. On that sample our A1-A3 experiment read
PROXY_SCORE=0.9504 while the leaderboard read 0.936 -- a +0.014 error, against a
~+0.004 offset seen on a public kernel. We were steering on noise. N=10 gives
~20 volumes and ~35+ division events, which is the instrument every later
measurement in the division work depends on.

E0 touches ONLY the validator (cells 7-8). It cannot change submission.csv, so
banking the 0.941 score and rebuilding the instrument cost one run, not two.

Like the other builders here, this refuses to emit if any patch does not match
exactly once. Never hand-edit the generated notebook; re-run this instead.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "public" / "analyticaobscura__biohub-lb-941" / "biohub-lb-941.ipynb"
TARGET = ROOT / "biohub-bank0941-val10.ipynb"
SLUG = "biohub-bank0941-val10"
TITLE = "Biohub bank0941 val10"

DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
)

DATASET_SOURCES = [
    "pilkwang/biohub-deepcenter-unet3d-center-prior-v1",
    "pilkwang/biohub-temporal-unet3d-seed314159-v1",
    "pilkwang/biohub-tracking-support-pack-50ep-v1",
]

# Anchor the E0 insert on a line we have verified is unique in cell 0.
_ANCHOR = 'os.environ["BIOHUB_DEEPCENTER_SAFE_DIV_THRESHOLD"] = "0.25"'

PATCHES: list[tuple[int, str, str]] = [
    (
        0,
        "BIOHUB_SCORE_AXIS = 'public 0.940 base + "
        '{"BIOHUB_DEEPCENTER_SAFE_DIV_THRESHOLD": "0.25", "BIOHUB_GAP_CLOSE_UM": "5.0"}\'',
        "BIOHUB_SCORE_AXIS = 'public 0.941 banked, unmodified scoring path; "
        "E0 validator N_PER_TYPE 2->10 (measurement only)'",
    ),
    (
        0,
        _ANCHOR,
        _ANCHOR + "\n"
        "\n"
        "# E0 (measurement only -- affects the held-out validator, never submission.csv).\n"
        "#   The default of 2 gave 4 volumes and 7 division events, on which our A1-A3 run\n"
        "#   read PROXY_SCORE=0.9504 while the LB read 0.936. 10 gives ~20 volumes and ~35+\n"
        '#   division events, which is what the division work needs to be measurable at all.\n'
        'os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "10"',
    ),
]


def main() -> None:
    if not SOURCE.is_file():
        raise SystemExit(
            f"Missing source notebook: {SOURCE}\n"
            "Pull it with: kaggle kernels pull analyticaobscura/biohub-lb-941 "
            "-p public/analyticaobscura__biohub-lb-941 -m"
        )

    notebook = json.loads(SOURCE.read_text(encoding="utf-8"))
    code_indices = [
        i for i, cell in enumerate(notebook["cells"]) if cell["cell_type"] == "code"
    ]

    for cell_no, old, new in PATCHES:
        cell = notebook["cells"][code_indices[cell_no]]
        source = "".join(cell["source"])
        hits = source.count(old)
        if hits != 1:
            raise SystemExit(
                f"Patch guard failed in code cell {cell_no}: expected exactly 1 match, "
                f"found {hits}.\n  looking for: {old[:110]!r}"
            )
        cell["source"] = source.replace(old, new).splitlines(keepends=True)

    whole = "\n".join(
        "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"
    )

    # The banked 0.941 scoring path must be byte-exact. Assert every knob that
    # separates 0.941 from 0.940, plus the epoch-2 DeepCenter selector, plus the
    # cell-1 guard that would otherwise raise on the GAP_CLOSE_UM change.
    required = {
        "GAP_CLOSE_UM = 5.0": 'os.environ["BIOHUB_GAP_CLOSE_UM"] = "5.0"',
        "cell-1 guard agrees": '"BIOHUB_GAP_CLOSE_UM": 5.0,',
        "DEEPCENTER_SAFE_DIV_THRESHOLD = 0.25": _ANCHOR,
        "DEEPCENTER_EXPECTED_EPOCH = 2": 'os.environ["BIOHUB_DEEPCENTER_EXPECTED_EPOCH"] = "2"',
        "DIVERGE_UM still 2.25": 'os.environ["BIOHUB_SAFE_DIV_DIVERGE_UM"] = "2.25"',
        "FRAME_FRAC_CAP still 0.0076": 'os.environ["BIOHUB_SAFE_DIV_FRAME_FRAC_CAP"] = "0.0076"',
        "GLOBAL_FRAC_CAP still 0.00375": 'os.environ["BIOHUB_SAFE_DIV_GLOBAL_FRAC_CAP"] = "0.00375"',
        "E0 validator N=10": 'os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "10"',
    }
    for label, needle in required.items():
        if needle not in whole:
            raise SystemExit(f"Guard failed -- {label}: missing {needle!r}")

    # A1-A3 regressed by 0.004; none of it may survive into the banked config.
    for stale in ('"BIOHUB_SAFE_DIV_DIVERGE_UM"] = "1.5"',
                  '"BIOHUB_SAFE_DIV_FRAME_FRAC_CAP"] = "0.011"',
                  '"BIOHUB_SAFE_DIV_GLOBAL_FRAC_CAP"] = "0.006"'):
        if stale in whole:
            raise SystemExit(f"A1-A3 regression leaked into the banked config: {stale!r}")

    TARGET.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")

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
    meta_path = TARGET.parent / f"{SLUG}.kernel-metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {TARGET.name} ({TARGET.stat().st_size} bytes)")
    print(f"Wrote {meta_path.name}")
    print(f"All {len(PATCHES)} patches applied exactly once; {len(required)} guards pass.")


if __name__ == "__main__":
    main()
