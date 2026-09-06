"""Fork the public 0.942 sweep harness with our own evidence-backed candidates.

Source: public/analyticaobscura__biohub-lb-942/biohub-lb-942.ipynb (public LB 0.942).

What the 0.942 is
-----------------

Not a new model and not new data -- it mounts the same three pilkwang datasets as
the 0.940 and 0.941. It is a *search harness*: inference runs once, the raw
validator graphs are cached, and then each candidate post-process configuration
re-runs only `filter_output_graph` on the held-out volumes. The best config by
PROXY_SCORE re-writes submission.csv, gated on `>= base + SELECT_MARGIN` proxy
and `<= MAX_ADJ_LOSS` adjusted-edge-Jaccard loss.

Every one of its seven candidates is a linking / gap-closing knob. Not one of
them touches divisions -- which is where our own audit says the score is.

What this fork adds
-------------------

Three candidates, each with a measured basis from `e1_gt_division_audit.csv` and
`e1_safe_div_candidates.csv` (kernel `amosokello451/biohub-e1b-audit`, 20 held-out
volumes, 29 annotated GT divisions, 21,926 logged candidates):

  div212    SAFE_DIV_DIVERGE_UM 2.25 -> 2.12
            Two on-target GT divisions were rejected by this gate with margins of
            2.245um and 2.128um -- they missed by 0.005 and 0.12um. The gate needs
            margin >= DIVERGE_UM, so admitting BOTH requires <= 2.128; 2.12 clears
            it. Cost is bounded and computed: 379 extra candidates, 2.3% of the
            16,422 the gate rejects. The rejected margins are concentrated far
            below the cutoff (p50 0.13um, p90 1.71um, p99 2.21um), which is why
            this is surgical where A1-A3's 1.5 was not -- that admitted ~2500 and
            cost -0.004 on the leaderboard.

  dcsd024   DEEPCENTER_SAFE_DIV_THRESHOLD 0.25 -> 0.24
            One on-target GT division (44b6_7a302da0 t=90, 0.41um from the parent
            and 2.30um from the daughter) was vetoed with a DeepCenter score of
            0.2439. Note the *other* DeepCenter-vetoed division scored 0.0103, so
            recovering both would need <= 0.010 and admit 96% of all vetoed
            candidates -- not viable. This recovers the reachable one only.

  mintrack7 OUTPUT_MIN_TRACK_LEN 6 -> 7
            The metric is adj = J * (1 - 0.1*(T_pred - T_true)/T_true), so
            over-prediction is penalised in proportion. We over-predict on 8 of
            20 held-out volumes, worst 6bba_207c6aaf at +47.1% (costing 0.031 adj,
            and it is also our worst volume at adj 0.631). Pruning one more frame
            of short track is the only sweepable knob that directly reduces T_pred.

Sizing
------

`filter_output_graph` builds its own frame and heatmap caches per call, so every
config re-reads zarr and re-runs DeepCenter -- the per-pass cost is real and does
not amortise across configs. Our 20-volume run spent roughly 30-45 min in
post-processing alone. With base + 10 candidates + the greedy combo that is 12
passes, so the held-out set is sized at N_PER_TYPE=6 (12 volumes, still 1.5x the
0.942's own 8) to stay well inside the 12h kernel limit. The harness prints
per-config minutes, so the next run can be sized from measurement instead.

Never hand-edit the generated notebook; re-run this instead.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "public" / "analyticaobscura__biohub-lb-942" / "biohub-lb-942.ipynb"
TARGET = ROOT / "biohub-ppsweep-div.ipynb"
SLUG = "biohub-ppsweep-div"
TITLE = "Biohub ppsweep div"

DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
)

DATASET_SOURCES = [
    "pilkwang/biohub-deepcenter-unet3d-center-prior-v1",
    "pilkwang/biohub-temporal-unet3d-seed314159-v1",
    "pilkwang/biohub-tracking-support-pack-50ep-v1",
]

C0_OLD = (
    "BIOHUB_SCORE_AXIS = 'public 0.939 base + holdout-selected post-process configuration'"
)
C0_NEW = (
    "BIOHUB_SCORE_AXIS = 'public 0.942 sweep harness + division candidates from the "
    "e1b GT-division audit (div212, dcsd024, mintrack7)'"
)

C0_VAL_OLD = 'os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "4"'
C0_VAL_NEW = (
    'os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "6"  # 12 held-out volumes, 1.5x the 0.942.\n'
    "#   Each sweep config re-runs filter_output_graph (and therefore DeepCenter) over every\n"
    "#   held-out volume, so passes do not amortise; 12 volumes x 12 passes keeps this well\n"
    "#   inside the kernel time limit. Per-config minutes are printed, so size the next run\n"
    "#   from measurement rather than from this guess."
)

C10_OLD = '''PP_CANDIDATES: dict[str, dict] = {
    "gap45": {"GAP_CLOSE_UM": 4.5},
    "tight55": {"MOTION_RELINK_TIGHT_UM": 5.5},
    "relaxed9": {"MOTION_RELINK_RELAXED_UM": 9.0},
    "bonus125": {"MOTION_RELINK_LEARNED_BONUS": 1.25},
    "gap2step40": {"GAP2_MAX_STEP_UM": 4.0},
    "reuse28": {"GAP_CLOSE_REUSE_UM": 2.8},
    "dcgap035": {"DEEPCENTER_GAP_THRESHOLD": 0.35},
}'''

C10_NEW = '''PP_CANDIDATES: dict[str, dict] = {
    # --- the public 0.942's own candidates, all linking / gap-closing ---------
    "gap45": {"GAP_CLOSE_UM": 4.5},
    "tight55": {"MOTION_RELINK_TIGHT_UM": 5.5},
    "relaxed9": {"MOTION_RELINK_RELAXED_UM": 9.0},
    "bonus125": {"MOTION_RELINK_LEARNED_BONUS": 1.25},
    "gap2step40": {"GAP2_MAX_STEP_UM": 4.0},
    "reuse28": {"GAP_CLOSE_REUSE_UM": 2.8},
    "dcgap035": {"DEEPCENTER_GAP_THRESHOLD": 0.35},
    # --- ours, from the e1b GT-division audit (20 volumes, 29 GT divisions) ---
    # Two on-target divisions were rejected by the divergence gate at margins of
    # 2.245um and 2.128um; the gate admits margin >= DIVERGE_UM, so 2.12 takes
    # both. Costs 379 extra candidates (2.3% of the 16,422 it rejects) because
    # the rejected margins sit far below the cutoff (p50 0.13, p90 1.71um).
    "div212": {"SAFE_DIV_DIVERGE_UM": 2.12},
    # A third on-target division (44b6_7a302da0 t=90, 0.41um from parent) was
    # vetoed at a DeepCenter score of 0.2439, just under the 0.25 threshold.
    "dcsd024": {"DEEPCENTER_SAFE_DIV_THRESHOLD": 0.24},
    # adj = J * (1 - 0.1*(T_pred-T_true)/T_true) and we over-predict on 8 of 20
    # held-out volumes (worst +47.1%, costing 0.031 adj). This is the only
    # sweepable knob that directly reduces T_pred.
    "mintrack7": {"OUTPUT_MIN_TRACK_LEN": 7},
}'''


PATCHES: list[tuple[int, str, str]] = [
    (0, C0_OLD, C0_NEW),
    (0, C0_VAL_OLD, C0_VAL_NEW),
    (10, C10_OLD, C10_NEW),
]


def main() -> None:
    if not SOURCE.is_file():
        raise SystemExit(
            f"Missing source notebook: {SOURCE}\n"
            "  kaggle kernels pull analyticaobscura/biohub-lb-942 "
            "-p public/analyticaobscura__biohub-lb-942 -m"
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
                f"found {hits}.\n  looking for: {old[:130]!r}"
            )
        cell["source"] = source.replace(old, new).splitlines(keepends=True)

    whole = "\n".join(
        "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"
    )

    # Every override we add must be declared sweepable, or pp_apply raises KeyError
    # partway through the sweep and the run dies after paying for inference.
    sweepable_block = whole.split("PP_SWEEP_KEYS = [", 1)
    if len(sweepable_block) != 2:
        raise SystemExit("Guard failed -- PP_SWEEP_KEYS not found")
    sweepable = sweepable_block[1].split("]", 1)[0]
    for key in ("SAFE_DIV_DIVERGE_UM", "DEEPCENTER_SAFE_DIV_THRESHOLD",
                "OUTPUT_MIN_TRACK_LEN"):
        if f'"{key}"' not in sweepable:
            raise SystemExit(f"Guard failed -- {key} is not in PP_SWEEP_KEYS")

    required = {
        "0.941 GAP_CLOSE_UM base": 'os.environ["BIOHUB_GAP_CLOSE_UM"] = "5.0"',
        "DeepCenter epoch 2": 'os.environ["BIOHUB_DEEPCENTER_EXPECTED_EPOCH"] = "2"',
        "base DIVERGE_UM untouched": 'os.environ["BIOHUB_SAFE_DIV_DIVERGE_UM"] = "2.25"',
        "base caps untouched": 'os.environ["BIOHUB_SAFE_DIV_FRAME_FRAC_CAP"] = "0.0076"',
        "selection margin guard": "PP_SELECT_MARGIN",
        "adj-loss guard": "PP_MAX_ADJ_LOSS",
        "resubmit path": "write_test_submission(selected_label)",
        "div212 present": '"div212": {"SAFE_DIV_DIVERGE_UM": 2.12}',
        "dcsd024 present": '"dcsd024": {"DEEPCENTER_SAFE_DIV_THRESHOLD": 0.24}',
        "mintrack7 present": '"mintrack7": {"OUTPUT_MIN_TRACK_LEN": 7}',
        "holdout widened": 'os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "6"',
    }
    for label, needle in required.items():
        if needle not in whole:
            raise SystemExit(f"Guard failed -- {label}: missing {needle!r}")

    # A1-A3 regressed by 0.004; none of its values may reappear as the base.
    for stale in ('"BIOHUB_SAFE_DIV_DIVERGE_UM"] = "1.5"',
                  '"BIOHUB_SAFE_DIV_FRAME_FRAC_CAP"] = "0.011"',
                  '"BIOHUB_SAFE_DIV_GLOBAL_FRAC_CAP"] = "0.006"'):
        if stale in whole:
            raise SystemExit(f"A1-A3 regression leaked into the base config: {stale!r}")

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

    n_cands = whole.count('": {"')
    print(f"Wrote {TARGET.name} ({TARGET.stat().st_size} bytes)")
    print(f"Wrote {meta_path.name}")
    print(f"All {len(PATCHES)} patches applied exactly once; "
          f"{len(required) + 3} guards pass.")


if __name__ == "__main__":
    main()
