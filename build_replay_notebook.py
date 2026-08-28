"""Emit a CPU-only submission notebook that replays a cached prediction graph.

Why this exists
---------------

The model is frozen, and every knob that produced the leaderboard scores lives
in `filter_output_graph` -- a pure transform over the predicted `.geff` plus a
few intensity lookups. `build_cache_notebook.py` already spends the GPU once and
writes `cache/pred/<variant>__thr_<t>/<stem>.geff` for all 28 videos, four of
which *are* the competition test stems. So a submission can be produced with no
accelerator at all: stage the cached graphs where the baseline's submission
writer already looks for them, and run that writer unchanged.

The notebook this builds is the 0.902 baseline with **cell 9, the inference
cell, removed** and a staging cell in its place. Nothing else about the write
path is touched -- same helpers, same coordinate rounding, same four assertions.

    python build_replay_notebook.py --variant ilp_div02

Push it as a CPU kernel with the cache kernel mounted:

    python push_to_kaggle.py --user amosokello451 \\
        --notebook biohub-replay-ilp-div02.ipynb

What it cannot do: a cache-replay notebook produces nothing on movies the cache
does not cover. It is a way to spend a measured result without re-spending the
GPU, not a substitute for the inference notebook.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import local_ranker_src
import notebook_src
from build_cache_notebook import VARIANTS

HERE = Path(__file__).resolve().parent
BASELINE = HERE / "biohub-0-902-motion-division-calibration.ipynb"

PRESET_CELL = 4
CONFIG_CELL = 5
SETUP_CELL = 7
PREDICT_CELL = 9
FILTER_CELL = 11

# The submission writer finds its graphs with this glob. The staging cell exists
# to satisfy it exactly, so if the line ever moves the build must stop rather
# than emit a notebook that silently finds nothing.
GEFF_GLOB = 'geffs = sorted((REPO_DIR / "predictions").glob(f"*/{METHOD}/split_0/*.geff"))'

# Lifted verbatim from the baseline's inference cell -- the staging cell has to
# bind `test_stems` the same way the writer's dataset-coverage assertion expects.
STEM_HELPER_ANCHOR = "def list_test_stems() -> list[str]:"


HEADER_MD = """# Biohub - cached-graph replay

**This notebook runs no inference and needs no accelerator.**

The detector and the edge transformer are frozen; every point of leaderboard
movement since 0.901 came from the linking and repair stack in
`filter_output_graph`. A previous GPU kernel already wrote the predicted `.geff`
graph for every test video into a cache. This notebook mounts that cache, stages
the graphs for variant `__VARIANT__` where the submission writer looks for them,
and runs the *unmodified* writer over them.

So what is submitted here is exactly what the GPU notebook would have written
for this variant -- the same graphs, the same post-processing, the same
assertions -- without spending GPU quota to recompute a frozen model's output.

Provenance is checked, not assumed: the staging cell refuses to run unless the
cache manifest records this variant with the overrides
`__OVERRIDES_HUMAN__`.
"""

STAGE_MD = """## Stage the cached graphs

Replaces the inference cell. Four cached `.geff` graphs are linked into
`tracking_repo/predictions/replay/<method>/split_0/`, which is where the
submission cell's glob already looks.
"""


STAGE_CELL = '''# --- cached-graph staging (replaces the inference cell) ---------------------
#
# The baseline notebook shells out to predict_unet_transformer.py here and then
# post-processes whatever landed in tracking_repo/predictions/. This cell skips
# the GPU half: it takes graphs a completed cache kernel already wrote and puts
# them at that same path, so everything downstream is byte-for-byte the code
# that produced every previous submission.
import shutil

REPLAY_VARIANT = os.environ["BIOHUB_REPLAY_VARIANT"]
REPLAY_THRESHOLD = os.environ.get("BIOHUB_REPLAY_THRESHOLD", "0.97")

# What build_cache_notebook.VARIANTS said this variant is, frozen at build time.
# The manifest must agree, or the graphs are not the configuration we measured.
REPLAY_EXPECTED_OVERRIDES = json.loads(r"""__OVERRIDES_JSON__""")


def _find_cache_root() -> Path:
    """Locate the mounted cache without hardcoding the kernel slug."""
    explicit = os.environ.get("BIOHUB_CACHE_ROOT", "").strip()
    if explicit:
        return Path(explicit)
    for base in (Path("/kaggle/input"), WORKING_DIR):
        if not base.exists():
            continue
        for candidate in sorted(base.rglob("cache/manifest.json")):
            return candidate.parent
    raise FileNotFoundError(
        "no cache/manifest.json under /kaggle/input -- mount the cache kernel "
        "as a kernel source, e.g. push_to_kaggle.py --kernel-source "
        "<user>/biohub-cache-div"
    )


def list_test_stems() -> list[str]:
    if not TEST_DIR.exists():
        raise FileNotFoundError(f"Test directory does not exist: {TEST_DIR}")
    stems = sorted(path.name[:-5] for path in TEST_DIR.iterdir() if path.name.endswith(".zarr"))
    if not stems:
        raise FileNotFoundError(f"No test .zarr files found in {TEST_DIR}")
    return stems


test_stems = list_test_stems()
print(f"Found {len(test_stems)} test videos")
print(test_stems)

CACHE_ROOT = _find_cache_root()
manifest = json.loads((CACHE_ROOT / "manifest.json").read_text())
print(f"cache root: {CACHE_ROOT}")
print(f"cache tag : {manifest.get('experiment_tag')}  "
      f"({len(manifest.get('datasets', []))} videos, "
      f"{manifest.get('total_minutes', 0):.0f} GPU minutes)")

# --- provenance gate -------------------------------------------------------
# A graph produced under different ILP weights than the ones we measured would
# score differently while every label in this notebook claimed otherwise. That
# failure looks exactly like success, so it is checked rather than trusted.
runs = [
    run for run in manifest.get("runs", [])
    if run.get("variant") == REPLAY_VARIANT
    and f"{float(run.get('threshold', 0)):g}" == REPLAY_THRESHOLD
]
if not runs:
    available = sorted({
        f"{run.get('variant')}__thr_{float(run.get('threshold', 0)):g}"
        for run in manifest.get("runs", [])
    })
    raise SystemExit(
        f"cache has no run for '{REPLAY_VARIANT}' at threshold {REPLAY_THRESHOLD}. "
        f"Available: {available}"
    )
run = runs[-1]
if run.get("overrides") != REPLAY_EXPECTED_OVERRIDES:
    raise SystemExit(
        f"variant '{REPLAY_VARIANT}' means {REPLAY_EXPECTED_OVERRIDES} in "
        f"build_cache_notebook.VARIANTS but the cache recorded "
        f"{run.get('overrides')} -- these graphs are not that configuration"
    )
print(f"variant   : {REPLAY_VARIANT}  {run.get('overrides')}")
print(f"produced  : {run.get('graphs')} graphs in {run.get('minutes', 0):.1f} GPU min")

# --- stage -----------------------------------------------------------------
PRED_SOURCE = CACHE_ROOT / "pred" / f"{REPLAY_VARIANT}__thr_{REPLAY_THRESHOLD}"
PRED_STAGE = REPO_DIR / "predictions" / "replay" / METHOD / "split_0"
if not PRED_SOURCE.is_dir():
    raise FileNotFoundError(f"cached predictions missing: {PRED_SOURCE}")

remove_path(PRED_STAGE)
PRED_STAGE.mkdir(parents=True, exist_ok=True)
for stem in test_stems:
    source = PRED_SOURCE / f"{stem}.geff"
    if not source.exists():
        raise FileNotFoundError(
            f"{stem}: no cached graph at {source}. The cache covers "
            f"{len(manifest.get('datasets', []))} videos; this test stem is not "
            "among them, and this notebook cannot produce one without a GPU."
        )
    if source.is_dir():
        link_or_copy_tree(source, PRED_STAGE / f"{stem}.geff")
    else:
        shutil.copy2(source, PRED_STAGE / f"{stem}.geff")

staged = sorted(path.name[:-5] for path in PRED_STAGE.glob("*.geff"))
if staged != sorted(test_stems):
    raise SystemExit(f"staged {staged}, expected {sorted(test_stems)}")
print(f"staged {len(staged)} graphs -> {PRED_STAGE}")

# The submission cell reports prediction time; this run spent none.
predict_seconds = 0.0
'''


def render_preset(variant: str, assoc_mode: str = "replace",
                  assoc_max_out_degree: int = 1) -> str:
    """The `os.environ` lines that point the staging cell at one cached variant.

    The variant's own overrides go in as a **comment**. They are inference-side
    knobs, already baked into the cached graph, and nothing in this notebook
    reads them -- setting them live would imply a mechanism that is not running.
    """
    overrides = VARIANTS[variant]
    lines = [
        "",
        "# --- cached-graph replay ----------------------------------------------",
        f"# Replaying variant '{variant}' from build_cache_notebook.VARIANTS:",
        f"#     {overrides or '(baseline: no inference overrides)'}",
        "# Those are inference-side and are already baked into the cached graph.",
        "# They are recorded here for provenance only -- this notebook runs no",
        "# inference, so setting them as environment variables would be a lie.",
        f'os.environ["BIOHUB_VARIANT"] = "{variant}"',
        f'os.environ["BIOHUB_REPLAY_VARIANT"] = "{variant}"',
        'os.environ["BIOHUB_REPLAY_THRESHOLD"] = "__THRESHOLD__"',
        "",
        "# --- association -------------------------------------------------------",
        "# Unlike the sweep, this notebook has no globals()-rebinding driver, so",
        "# the association config is selected here and read by the wrapper spliced",
        "# into the filter cell. Cell 5 parses the *baseline* knobs, but the",
        "# wrapper parses these itself at definition time -- which is after this",
        "# cell -- so setting them here does take effect.",
        f'os.environ["BIOHUB_ASSOC_MODE"] = "{assoc_mode}"',
        f'os.environ["BIOHUB_ASSOC_MAX_OUT_DEGREE"] = "{assoc_max_out_degree}"',
    ]
    return "\n".join(lines) + "\n"


ASSOC_ANCHOR = "DEEPCENTER_VETO_DETECTOR = load_deepcenter_veto_detector()"


def splice_assoc_wrapper(writer: str, with_ranker: bool = False) -> str:
    """Insert the shared association wrapper between the helpers and the driver.

    The baseline filter cell defines every helper and then runs the pipeline in
    the same cell, so the wrapper cannot simply be appended the way the sweep
    appends it -- by the time the cell ends, `submission.csv` is already
    written. It is spliced at the same boundary `build_sweep_notebook`'s
    `patch_filter_cell` uses: `load_deepcenter_veto_detector()` is the first
    statement of the driver, so everything above it is definitions.

    Placement matters and is asserted: `motion_relink_edges` must already be
    defined (the wrapper shadows it by name), and nothing may have called
    `filter_output_graph` yet.

    The wrapper text comes from `notebook_src.ASSOC_WRAPPER`, the same source
    the sweep renders, so the notebook that submits cannot drift from the one
    that measured. `test_notebooks.py` asserts both carry it byte for byte.
    """
    if ASSOC_ANCHOR not in writer:
        raise SystemExit(
            "filter cell: DEEPCENTER_VETO_DETECTOR anchor not found, so the "
            "association wrapper has nowhere safe to go. Without it the replay "
            "would silently ship baseline linking under a 'fill' label."
        )
    head, tail = writer.split(ASSOC_ANCHOR, 1)
    if "def motion_relink_edges(" not in head:
        raise SystemExit(
            "filter cell: motion_relink_edges is not defined above the anchor; "
            "the wrapper would shadow nothing"
        )
    blocks = []
    if with_ranker:
        # Host-scope bindings the vendored blocks expect. `_ranker_context` calls
        # cKDTree at module level; the source notebook imports it in this cell,
        # ours only pulls it in inside the gap-repair helpers. Bind it here
        # rather than editing vendored text. Without this the run reaches the
        # filter cell -- after ten GPU minutes of inference -- and dies with
        # `NameError: name 'cKDTree' is not defined`, which is exactly what
        # happened on the first push of this notebook.
        blocks.append(
            "# --- host bindings for the vendored ranker blocks ---\n"
            "from scipy.spatial import cKDTree"
        )
        # Order is load-bearing: the loader defines LOCAL_ASSOCIATION_RANKER and
        # runs its own preflight, the context block defines the feature builders
        # that close over it, and RANKER_ASSOC uses both. ASSOC_WRAPPER then
        # looks `ranker_edge_evidence` up and refuses to run if it is absent.
        code = local_ranker_src.notebook_code()
        blocks.append(local_ranker_src.loader_block(code))
        blocks.append(local_ranker_src.context_block(code))
        blocks.append(notebook_src.RANKER_ASSOC.strip("\n"))
    blocks.append(notebook_src.ASSOC_WRAPPER.strip("\n"))

    return (
        head.rstrip("\n") + "\n\n\n"
        + "\n\n\n".join(b.strip("\n") for b in blocks) + "\n\n\n"
        + ASSOC_ANCHOR + tail
    )


def check_preset_passthrough(baseline_preset: str, generated: str) -> None:
    """Every post-processing knob must survive into the replay unchanged.

    The whole claim of this notebook is that it applies the same post-processing
    the sweep scored. That holds only if cell 4 passes through intact, so it is
    asserted rather than eyeballed.
    """
    if not generated.startswith(baseline_preset.rstrip("\n")):
        raise SystemExit(
            "the replay preset no longer starts with the baseline preset -- the "
            "post-processing configuration would differ from the one measured"
        )
    if 'os.environ["BIOHUB_USE_DEEPCENTER_VETO"] = \'0\'' not in generated:
        raise SystemExit(
            "cell 4 no longer disables the DeepCenter veto. It is inert in this "
            "preset and its loader wants torch, which a CPU kernel should not "
            "need -- check the baseline before shipping"
        )


def extract_stem_helper(predict_source: str) -> str:
    """Return the baseline's `list_test_stems` so we can prove ours matches it."""
    if STEM_HELPER_ANCHOR not in predict_source:
        raise SystemExit(f"inference cell: {STEM_HELPER_ANCHOR!r} not found")
    body = predict_source.partition(STEM_HELPER_ANCHOR)[2]
    stop = body.find("\ntest_stems =")
    if stop == -1:
        raise SystemExit("inference cell: could not delimit list_test_stems")
    return (STEM_HELPER_ANCHOR + body[:stop]).strip("\n")


def build(baseline: Path, out: Path, variant: str, threshold: str,
          assoc_mode: str = "replace", assoc_max_out_degree: int = 1) -> None:
    nb = json.loads(baseline.read_text(encoding="utf-8"))
    cells = nb["cells"]

    overrides = VARIANTS[variant]
    overrides_json = json.dumps(overrides, indent=2)
    if '"""' in overrides_json:
        raise SystemExit('overrides JSON would break the r"""...""" literal')

    baseline_preset = "".join(cells[PRESET_CELL]["source"])
    preset = baseline_preset.rstrip("\n") + "\n" + render_preset(
        variant, assoc_mode, assoc_max_out_degree).replace("__THRESHOLD__", threshold)
    check_preset_passthrough(baseline_preset, preset)

    config = "".join(cells[CONFIG_CELL]["source"])
    setup = "".join(cells[SETUP_CELL]["source"])
    writer = "".join(cells[FILTER_CELL]["source"])

    writer = splice_assoc_wrapper(writer)

    if GEFF_GLOB not in writer:
        raise SystemExit(
            "the submission writer's prediction glob has changed. The staging "
            "cell materialises graphs specifically to satisfy it, so a moved "
            "glob means the replay would find nothing:\n  " + GEFF_GLOB
        )

    # Our staging cell reimplements list_test_stems; if the baseline's version
    # ever diverges, the two notebooks would enumerate different test sets.
    stem_helper = extract_stem_helper("".join(cells[PREDICT_CELL]["source"]))
    stage = STAGE_CELL.replace("__OVERRIDES_JSON__", overrides_json)
    if stem_helper not in stage:
        raise SystemExit(
            "the baseline's list_test_stems no longer matches the copy in "
            "STAGE_CELL -- the replay would enumerate a different test set:\n"
            f"{stem_helper}"
        )

    header = HEADER_MD.replace("__VARIANT__", variant).replace(
        "__OVERRIDES_HUMAN__", json.dumps(overrides) if overrides else "{} (baseline)")

    for name, source in (("preset", preset), ("stage", stage)):
        try:
            compile(source, f"<{name}>", "exec")
        except SyntaxError as exc:
            raise SystemExit(f"generated {name} cell does not compile: {exc}") from exc

    def code(source: str) -> dict:
        return {"cell_type": "code", "execution_count": None, "metadata": {},
                "outputs": [], "source": source.splitlines(keepends=True)}

    def markdown(source: str) -> dict:
        return {"cell_type": "markdown", "metadata": {},
                "source": source.splitlines(keepends=True)}

    nb["cells"] = [
        markdown(header),
        code(preset),
        code(config),
        code(setup),
        markdown(STAGE_MD),
        code(stage),
        code(writer),
    ]
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size:,} bytes)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--variant", required=True, choices=sorted(VARIANTS),
                        help="cached inference variant to replay")
    parser.add_argument("--threshold", default="0.97",
                        help="which cached detection threshold to replay")
    parser.add_argument("--assoc-mode", default="replace", choices=("replace", "fill"),
                        help="'replace' reproduces the 0.907 pipeline; 'fill' keeps the "
                             "ILP edges and relinks only what they left unlinked "
                             "(measured +0.0246 tier A / +0.0151 tier B, 2026-08-26)")
    parser.add_argument("--assoc-max-out-degree", type=int, default=1, choices=(1, 2),
                        help="2 lets an ILP division survive linking. Measured WORSE on "
                             "tier B than 1, so it is not the shipping default")
    args = parser.parse_args(argv)

    slug = args.variant.replace("_", "-")
    if args.assoc_mode != "replace":
        slug += f"-{args.assoc_mode}"
        if args.assoc_max_out_degree != 1:
            slug += f"-d{args.assoc_max_out_degree}"
    out = args.out or HERE / f"biohub-replay-{slug}.ipynb"
    print(f"variant '{args.variant}': {VARIANTS[args.variant] or '(baseline)'}")
    print(f"assoc: mode={args.assoc_mode} max_out_degree={args.assoc_max_out_degree}")
    build(args.baseline, out, args.variant, args.threshold,
          args.assoc_mode, args.assoc_max_out_degree)
    print(f"push with: python push_to_kaggle.py --user <user> --notebook {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
