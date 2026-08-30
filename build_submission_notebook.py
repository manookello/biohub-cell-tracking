"""Emit a submission notebook from the 0.902 baseline with one inference variant applied.

Why this exists
---------------

The baseline notebook reads every knob out of the environment in cell 4 and
binds it to a module constant in cell 5, so a variant is nothing more than a few
extra `os.environ[...]` lines appended to cell 4. Doing that by hand on
`biohub-0-902-motion-division-calibration.ipynb` would mean editing the one
artifact every other builder reads as its source, which is how a reference gets
quietly corrupted.

The variants themselves come from `build_cache_notebook.VARIANTS` -- the same
dict the GPU cache uses. That shared definition is the point: a variant measured
offline and a variant submitted to the leaderboard cannot drift apart, because
there is only one place the numbers live.

    python build_submission_notebook.py --variant ilp_a0_d15
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_cache_notebook import ENV_ONLY_KNOBS, VARIANTS
from build_predict_patches import patches_for, render_patch_cell
# Same splice the replay uses, so the notebook that submits carries the exact
# wrapper the sweep measured. Duplicating it here would be a second copy to
# drift; test_notebooks.py asserts every sweep/replay/submit notebook holds it
# byte for byte.
from build_replay_notebook import splice_assoc_wrapper
import local_ranker_src

HERE = Path(__file__).resolve().parent
BASELINE = HERE / "biohub-0-902-motion-division-calibration.ipynb"

PRESET_CELL = 4
CONFIG_CELL = 5
PREDICT_CELL = 9
FILTER_CELL = 11

# The predict cell's own TTA patch ends here; our patches are spliced in just
# above it so they rewrite the same file before it is executed.
PREDICT_ANCHOR = "def list_test_stems()"

# DeepCenter center-prior veto. CLAUDE.md records this branch as "dead --
# gated zero nodes even when enabled", but that conclusion was drawn with the
# weights absent: our kernel-metadata never mounted
# pilkwang/biohub-deepcenter-unet3d-center-prior-v1, so
# `load_deepcenter_veto_detector()` found no checkpoint and every veto was a
# no-op. The ~250 lines of loader and scoring code are already in the baseline
# and already default to this exact path; only the mount and these gates were
# missing. Values follow anhadmahajan06/biohub-track-your-cells-development,
# which runs the same loader against the same artifact.
#
# REQUIRE_DEEPCENTER_VETO=1 matters most: it makes a missing checkpoint a hard
# failure instead of a silent fallback to the behaviour we already have.
DEEPCENTER_ENV: dict[str, str] = {
    "USE_DEEPCENTER_VETO": "1",
    "REQUIRE_DEEPCENTER_VETO": "1",
    "DEEPCENTER_CHECKPOINT":
        "/kaggle/input/biohub-deepcenter-unet3d-center-prior-v1"
        "/weights/full_frame_center/best.pt",
    "DEEPCENTER_EXPECTED_EPOCH": "2",
    "DEEPCENTER_GAP_VETO": "1",
    "DEEPCENTER_GAP_THRESHOLD": "0.25",
    "DEEPCENTER_SAFE_DIV_VETO": "1",
    "DEEPCENTER_GAP_CONFIRM_MIN_SPAN_UM": "8.5",
}

DEEPCENTER_DATASET = "pilkwang/biohub-deepcenter-unet3d-center-prior-v1"


def check_deepcenter_readable(config_source: str, filter_source: str) -> None:
    """Refuse to emit a DeepCenter notebook whose gates nothing reads.

    Same contract as `check_constants_exist`: a knob that no cell consumes
    would ship a notebook labelled 'deepcenter' that behaves exactly like the
    run before it -- which is how this branch got recorded as dead in the first
    place.
    """
    both = config_source + filter_source
    missing = [k for k in DEEPCENTER_ENV if f"BIOHUB_{k}" not in both]
    if missing:
        raise SystemExit(
            "--deepcenter sets gates no cell reads: "
            f"{missing} -- the veto would be silently off"
        )


def render_preset(variant: str, assoc_mode: str = "replace",
                  assoc_max_out_degree: int = 1, ranker: bool = False,
                  deepcenter: bool = False) -> str:
    """The `os.environ` lines that select `variant`, plus a provenance banner."""
    overrides = VARIANTS[variant]
    lines = [
        "",
        "# --- inference variant ------------------------------------------------",
        f"# Variant '{variant}', from build_cache_notebook.VARIANTS -- the same",
        "# definition the offline cache and sweep measured, so what ships is what",
        "# was scored. Cell 5 reads these; setting them after that cell is inert.",
        f'os.environ["BIOHUB_VARIANT"] = "{variant}"',
    ]
    for key, value in overrides.items():
        lines.append(f'os.environ["BIOHUB_{key}"] = "{value}"')
    if not overrides:
        lines.append("# (baseline: no overrides -- this is the unmodified 0.902 pipeline)")
    lines += [
        "",
        "# --- association -------------------------------------------------------",
        "# Read by the wrapper spliced into the filter cell, not by cell 5, so",
        "# setting them here does take effect. 'fill' keeps the ILP edge set",
        "# instead of replacing it with a nearest-neighbour rematch: measured",
        "# 2026-08-26 at tier A 0.8962 -> 0.9208, tier B 0.8893 -> 0.9044.",
        f'os.environ["BIOHUB_ASSOC_MODE"] = "{assoc_mode}"',
        f'os.environ["BIOHUB_ASSOC_MAX_OUT_DEGREE"] = "{assoc_max_out_degree}"',
    ]
    if ranker:
        lines += [
            "",
            "# --- local association ranker ------------------------------------------",
            "# pilkwang/biohub-local-association-ranker-unet300-v1: a 22-feature MLP",
            "# scoring candidate associations from graph geometry alone. Used as a",
            "# tie-breaker for contested targets, per the artifact's runtime_intent;",
            "# it reorders candidates, it never vetoes an edge.",
            'os.environ["BIOHUB_ASSOC_RANKER"] = "1"',
            'os.environ["BIOHUB_ASSOC_RANKER_WEIGHT"] = "0.85"',
            'os.environ["BIOHUB_ASSOC_RANKER_PRIMARY_WEIGHT"] = "0.15"',
        ]
    if deepcenter:
        lines += [
            "",
            "# --- DeepCenter center-prior veto --------------------------------------",
            "# Read by cell 5 and by load_deepcenter_veto_detector() in the filter",
            f"# cell. Needs {DEEPCENTER_DATASET}",
            "# mounted; REQUIRE_DEEPCENTER_VETO=1 turns a missing checkpoint into a",
            "# hard failure rather than a silent no-op.",
        ]
        for key, value in DEEPCENTER_ENV.items():
            lines.append(f'os.environ["BIOHUB_{key}"] = "{value}"')
    return "\n".join(lines) + "\n"


def inject_predict_patches(predict_source: str, variant: str) -> str:
    """Splice the inference patches into the predict cell, above its stem helper.

    Without this an env-only knob is inert: cell 4 would set
    BIOHUB_BIDIRECTIONAL_WEIGHT, nothing would read it, and the run would emit
    the *unpatched* graph under a label claiming the mechanism was on. That is
    the single most dangerous failure mode in this whole workflow, because the
    result looks plausible -- it is simply the previous variant's score.
    """
    if PREDICT_ANCHOR not in predict_source:
        raise SystemExit(
            f"predict cell: {PREDICT_ANCHOR!r} anchor not found -- cannot place "
            "the inference patches, and shipping without them would silently "
            "disable every env-gated mechanism"
        )
    selected = patches_for(VARIANTS[variant])
    print(f"predict patches selected for '{variant}': {selected or '(none)'}")
    head, _, tail = predict_source.partition(PREDICT_ANCHOR)
    return (
        head.rstrip("\n") + "\n\n"
        + render_patch_cell(selected).strip("\n")
        + "\n\n\n" + PREDICT_ANCHOR + tail
    )


def check_constants_exist(config_source: str, variant: str) -> None:
    """Refuse to emit a notebook whose overrides nothing reads.

    Cell 5 is the only place these names are bound. A knob spelled slightly
    wrong would sail through the push, run for ten GPU minutes, and produce the
    baseline submission under a label claiming otherwise -- the exact shape of
    the bug that produced the 0.898 run.
    """
    missing = [
        key for key in VARIANTS[variant]
        if key not in ENV_ONLY_KNOBS  # those have no cell-5 name by design
        and f'{key} = float(os.environ.get("BIOHUB_{key}"' not in config_source
        and f'{key} = int(os.environ.get("BIOHUB_{key}"' not in config_source
        and f'{key} = os.environ.get("BIOHUB_{key}"' not in config_source
    ]
    if missing:
        raise SystemExit(
            f"variant '{variant}' names constants cell {CONFIG_CELL} does not read "
            f"from the environment: {missing}"
        )


def build(baseline: Path, out: Path, variant: str,
          assoc_mode: str = "replace", assoc_max_out_degree: int = 1,
          ranker: bool = False, deepcenter: bool = False) -> None:
    nb = json.loads(baseline.read_text(encoding="utf-8"))
    cells = nb["cells"]

    config_source = "".join(cells[CONFIG_CELL]["source"])
    check_constants_exist(config_source, variant)
    if deepcenter:
        check_deepcenter_readable(config_source, "".join(cells[FILTER_CELL]["source"]))

    preset = "".join(cells[PRESET_CELL]["source"]).rstrip("\n") + "\n" + render_preset(
        variant, assoc_mode, assoc_max_out_degree, ranker, deepcenter)
    try:
        compile(preset, "<preset>", "exec")
    except SyntaxError as exc:
        raise SystemExit(f"generated preset cell does not compile: {exc}") from exc

    cells[PRESET_CELL]["source"] = preset.splitlines(keepends=True)
    cells[PRESET_CELL]["outputs"] = []
    cells[PRESET_CELL]["execution_count"] = None

    predict = inject_predict_patches("".join(cells[PREDICT_CELL]["source"]), variant)
    try:
        compile(predict, "<predict>", "exec")
    except SyntaxError as exc:
        raise SystemExit(f"generated predict cell does not compile: {exc}") from exc
    cells[PREDICT_CELL]["source"] = predict.splitlines(keepends=True)
    cells[PREDICT_CELL]["outputs"] = []
    cells[PREDICT_CELL]["execution_count"] = None

    # Last line of defence: an env-only knob is only real if the patch that
    # reads it is present in the shipped notebook.
    gates = sorted(set(VARIANTS[variant]) & ENV_ONLY_KNOBS)
    for gate in gates:
        if f"BIOHUB_{gate}" not in predict:
            raise SystemExit(
                f"variant '{variant}' sets {gate!r} but no patch in the predict "
                "cell reads it -- the mechanism would be silently off"
            )
    print(f"predict patches injected; env gates active: {gates or '(none)'}")

    filter_source = splice_assoc_wrapper("".join(cells[FILTER_CELL]["source"]), ranker)
    try:
        compile(filter_source, "<filter>", "exec")
    except SyntaxError as exc:
        raise SystemExit(f"generated filter cell does not compile: {exc}") from exc
    cells[FILTER_CELL]["source"] = filter_source.splitlines(keepends=True)
    cells[FILTER_CELL]["outputs"] = []
    cells[FILTER_CELL]["execution_count"] = None
    print(f"association wrapper spliced; mode={assoc_mode} "
          f"max_out_degree={assoc_max_out_degree} ranker={ranker}")

    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size:,} bytes)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--variant", default="ilp_a0_d15", choices=sorted(VARIANTS))
    parser.add_argument("--assoc-mode", default="replace", choices=("replace", "fill"),
                        help="'replace' reproduces the shipped pipeline; 'fill' keeps the "
                             "ILP edges (tier A 0.8962 -> 0.9208, tier B 0.8893 -> 0.9044)")
    parser.add_argument("--assoc-max-out-degree", type=int, default=1, choices=(1, 2),
                        help="2 lets an ILP division survive linking; measured WORSE on "
                             "tier B, so 1 is the shipping default")
    parser.add_argument("--ranker", action="store_true",
                        help="score contested associations with the public local "
                             "association ranker (CPU; needs the artifact attached)")
    parser.add_argument("--deepcenter", action="store_true",
                        help="enable the DeepCenter center-prior veto (needs "
                             f"{DEEPCENTER_DATASET} mounted). The branch only ever "
                             "measured inert because the weights were never attached")
    args = parser.parse_args(argv)

    slug = args.variant.replace("_", "-")
    if args.assoc_mode != "replace":
        slug += f"-{args.assoc_mode}"
        if args.assoc_max_out_degree != 1:
            slug += f"-d{args.assoc_max_out_degree}"
    if args.ranker:
        slug += "-ranker"
    if args.deepcenter:
        slug += "-dc"
    out = args.out or HERE / f"biohub-submit-{slug}.ipynb"
    print(f"variant '{args.variant}': {VARIANTS[args.variant] or '(baseline)'}")
    build(args.baseline, out, args.variant, args.assoc_mode,
          args.assoc_max_out_degree, args.ranker, args.deepcenter)
    if args.ranker:
        print("ATTACH the ranker dataset when pushing: "
              f"{local_ranker_src.PROVENANCE['artifact']}")
    if args.deepcenter:
        print(f"ATTACH the DeepCenter dataset when pushing: {DEEPCENTER_DATASET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
