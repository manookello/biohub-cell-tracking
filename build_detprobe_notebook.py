"""Does the detector see the missing daughters at all? Lower DET_THRESHOLD and re-audit.

Reuses the GT-division audit instrumentation from `build_e1b_audit_notebook.py`
and changes exactly one further thing: the detection threshold.

Why this run
------------

Division recall has not moved once. div_fn has been pinned at 22 across
**31 post-processing configurations**: 11 in the ppsweep-div run, 11 in
tta-motion, 9 in backdiv. div_tp has never left 7.

The last of those closed the remaining post-processing hypothesis. The
MPM-derived backward-association pass (arXiv 2002.10749) exists precisely to
recover a daughter that the forward 1-to-1 assignment already gave to another
parent. Result:

  back_m20 / back_m10 / back_m10_s10   byte-identical to base -- zero steals
                                        cleared the margin gate
  back_m05                              one steal, div_fp 11 -> 12, no new tp
  back_m10_orphan (guard off, forced)   div_fp 11 -> 29, div_tp still 7

Forcing steals produced eighteen false forks and not one true one. So the
daughters are not sitting in the graph under a worse parent. They are not in the
graph. "Detected but claimed" is falsified; the failure is upstream of linking.

Which leaves one cheap question before any retrain: are they missing because the
detector cannot resolve them, or merely because DET_THRESHOLD = 0.965 is too
strict? That is an inference-time parameter, so it needs a real run -- but only
one, and it is decisive:

  * if lowering it turns "candidate ON TARGET" up from 9/29, the daughters ARE
    detectable and the work is threshold / NMS / node-budget tuning -- days;
  * if 9/29 barely moves, the detector genuinely cannot separate them and only a
    retrain will, which is the whole of the remaining schedule.

0.95 is the probe point. Nobody public has gone below 0.965, and our own ladder
showed 0.97 is worse than 0.965, so the gradient already points down.

The cost is understood in advance: adj = J * (1 - 0.1*(T_pred - T_true)/T_true),
and more nodes means a larger T_pred. We already over-predict on 8 of 20 volumes.
So this run is a MEASUREMENT, not a candidate submission -- read
`e1_gt_division_audit.csv`, not the proxy score.

Never hand-edit the generated notebook; re-run this instead.
"""

from __future__ import annotations

import json
from pathlib import Path

from build_e1b_audit_notebook import PATCHES as AUDIT_PATCHES, SOURCE

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "biohub-detprobe.ipynb"
SLUG = "biohub-detprobe"
TITLE = "Biohub detprobe"

DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
)

DATASET_SOURCES = [
    "pilkwang/biohub-deepcenter-unet3d-center-prior-v1",
    "pilkwang/biohub-temporal-unet3d-seed314159-v1",
    "pilkwang/biohub-tracking-support-pack-50ep-v1",
]

DET_OLD = 'os.environ["BIOHUB_DET_THRESHOLD"] = "0.965"'
DET_NEW = (
    'os.environ["BIOHUB_DET_THRESHOLD"] = "0.95"  # PROBE, not a submission candidate.\n'
    "#   Everything public sits at 0.965 and our ladder showed 0.97 is worse, so the\n"
    "#   gradient points down and below 0.965 is untested by anyone. The question this\n"
    "#   answers is not the score -- it is whether the 20 GT divisions that currently\n"
    "#   have NO candidate within 7um acquire one when the detector is allowed to fire\n"
    "#   more freely. Read e1_gt_division_audit.csv, not PROXY_SCORE."
)

# Cell 1 re-asserts the threshold and raises "Configuration drift detected" if it
# does not match, so the guard has to move with the knob. It caught the first
# version of this build within a minute of starting -- working as intended.
GUARD_OLD = '    "BIOHUB_DET_THRESHOLD": 0.965,'
GUARD_NEW = '    "BIOHUB_DET_THRESHOLD": 0.95,'

PATCHES = list(AUDIT_PATCHES) + [(0, DET_OLD, DET_NEW), (1, GUARD_OLD, GUARD_NEW)]


def main() -> None:
    if not SOURCE.is_file():
        raise SystemExit(f"Missing source notebook: {SOURCE}")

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
                f"found {hits}.\n  looking for: {old[:130]!r}"
            )
        cell["source"] = source.replace(old, new).splitlines(keepends=True)

    whole = "\n".join(
        "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"
    )

    required = {
        "threshold lowered": 'os.environ["BIOHUB_DET_THRESHOLD"] = "0.95"',
        "cell-1 guard agrees": '"BIOHUB_DET_THRESHOLD": 0.95,',
        "audit table written": "E1_AUDIT_PATH",
        "audit reports reachability": "GT divisions with a candidate within 7um on BOTH ends",
        "candidate log on": 'os.environ["BIOHUB_E1_LOG_CANDIDATES"] = "1"',
        "20-volume holdout": 'os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "10"',
        "DeepCenter epoch 2": 'os.environ["BIOHUB_DEEPCENTER_EXPECTED_EPOCH"] = "2"',
        "post-process untouched": 'os.environ["BIOHUB_SAFE_DIV_DIVERGE_UM"] = "2.25"',
        "caps untouched": 'os.environ["BIOHUB_SAFE_DIV_FRAME_FRAC_CAP"] = "0.0076"',
    }
    for label, needle in required.items():
        if needle not in whole:
            raise SystemExit(f"Guard failed -- {label}: missing {needle!r}")

    # The point is to change ONE upstream thing. Nothing downstream may drift, or
    # a changed audit count could not be attributed to the threshold.
    if '"BIOHUB_DET_THRESHOLD"] = "0.965"' in whole:
        raise SystemExit("Guard failed -- the old threshold survived")
    for counter in ('stats["safe_division_divergence_rejected"] += 1',
                    'stats["safe_division_mutual_nn_rejected"] += 1'):
        if whole.count(counter) != 1:
            raise SystemExit(f"Guard failed -- {counter!r} is not exactly once")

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
    print(f"All {len(PATCHES)} patches applied exactly once; "
          f"{len(required) + 3} guards pass.")


if __name__ == "__main__":
    main()
