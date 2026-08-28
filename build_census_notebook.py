"""Build the CPU-only GT census notebook from the 0.902 baseline.

Neither `build_v2_notebook.py` (division recall) nor `build_validation_notebook.py`
(scoring on train) answers the two questions that now gate every further tuning
decision:

1. **Is the division term live at all?** `metrics.summarise` drops the division
   term entirely when `division_tp + division_fp + division_fn == 0` across the
   split. The four train videos scored on 2026-07-30 had *zero* GT divisions, so
   the 0.1-weighted term may simply not exist on the 4-video test split -- which
   would make the whole v2 division-recall line of work worth exactly nothing.
2. **What is `estimated_number_of_nodes` per video?** It is the denominator of
   the signed node-ratio bonus, and it is the one term we can move without
   touching the model.

Plus a third, cheap to answer while we are in there: the competition `test/`
directory holds 4 videos whose stems all appear in the 197-video `train/`
listing. If those are the same movies, `train/` gives us ground truth for the
public leaderboard and the whole calibration loop can run offline.

This notebook runs on **CPU** -- it reads GEFF tracks and zarr metadata only,
never a voxel volume beyond one YX plane per overlap check. It writes no
`submission.csv`.

    python build_census_notebook.py [--out biohub-gt-census.ipynb]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = HERE / "biohub-0-902-motion-division-calibration.ipynb"

# Cell indices in the baseline notebook. Same map build_validation_notebook.py uses.
PRESET_CELL = 4    # sets BIOHUB_* env vars
CONFIG_CELL = 5    # reads BIOHUB_* into module constants (COMP_DIR, TEST_DIR, REPO_DIR)
SETUP_CELL = 7     # offline dependency install + repo materialisation


HEADER_MD = """# Biohub GT Census (CPU)

Reads the competition's **ground truth** and metadata only -- no detection, no
GPU, no submission. It answers three questions that decide where the remaining
score is:

1. **Do GT lineages divide?** `metrics.summarise` drops the division term when a
   split contains no divisions at all, so if the answer is "rarely", the
   0.1-weighted division Jaccard is not a target worth chasing.
2. **What is `estimated_number_of_nodes` per video?** That is the denominator of
   the signed node-ratio bonus `J * (1 - 0.1 * (N_pred - N_total) / N_total)`.
3. **Are the 4 `test/` videos the same movies as their same-named `train/`
   entries?** If so, `train/` carries labels for the public leaderboard.

Outputs: `train_gt_census.csv`, `test_train_overlap.csv`.
"""

CENSUS_MD = """## Census

Everything below is metadata-scale. Track graphs hold ~50-160 nodes each, and
the only voxels read are one YX plane per test video for the overlap check.
"""


# --------------------------------------------------------------------------
# Cell 4 addition: keep the run cheap and CPU-only.
# --------------------------------------------------------------------------

PRESET_PATCH = '''
# --- GT census ----------------------------------------------------------
# No inference runs here, so the graph parameters above are inert. These only
# stop the setup cell from reaching for anything GPU-shaped.
os.environ["BIOHUB_CENSUS_MODE"] = "1"
os.environ["BIOHUB_RUN_VISUAL_EDA"] = "0"
os.environ["BIOHUB_RUN_OUTPUT_DIAGNOSTICS"] = "0"
'''


# --------------------------------------------------------------------------
# Cell 5 addition: census paths.
# --------------------------------------------------------------------------

CONFIG_PATCH = '''
# ==========================================================================
# Census mode.
#
# dataspec.py hardcodes the "competitions/"-prefixed mount; a notebook with the
# competition attached usually gets the plain one. Try both, same as the
# validation harness does.
# ==========================================================================
TRAIN_DIR_CANDIDATES = [path / "train" for path in COMP_DIR_CANDIDATES]
_explicit_train = os.environ.get("BIOHUB_CENSUS_DIR", "").strip()
if _explicit_train:
    TRAIN_DIR = Path(_explicit_train)
else:
    TRAIN_DIR = next((p for p in TRAIN_DIR_CANDIDATES if p.exists()), TRAIN_DIR_CANDIDATES[0])

CENSUS_PATH = WORKING_DIR / "train_gt_census.csv"
OVERLAP_PATH = WORKING_DIR / "test_train_overlap.csv"

# Cap the census for smoke tests; "" means every labelled video.
CENSUS_LIMIT = int(os.environ.get("BIOHUB_CENSUS_LIMIT", "0"))

CONFIG_DISPLAY.update({
    "census_mode": True,
    "train_dir": str(TRAIN_DIR),
    "census_path": str(CENSUS_PATH),
    "overlap_path": str(OVERLAP_PATH),
    "census_limit": CENSUS_LIMIT,
})

print("TRAIN_DIR:", TRAIN_DIR, "exists:", TRAIN_DIR.exists())
'''


# --------------------------------------------------------------------------
# The census cell.
# --------------------------------------------------------------------------

CENSUS_CELL = '''import hashlib
import sys as _sys

import numpy as np

for _p in (str(REPO_DIR / "src"), str(REPO_DIR / "scripts")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import zarr
import tracksdata as td
from geff import GeffMetadata

TKEY = td.DEFAULT_ATTR_KEYS.T


def describe_dir(path):
    """(n_zarr, n_geff, n_other) for one competition subdirectory."""
    n_zarr = n_geff = n_other = 0
    for child in path.iterdir():
        if child.name.endswith(".zarr"):
            n_zarr += 1
        elif child.name.endswith(".geff"):
            n_geff += 1
        else:
            n_other += 1
    return n_zarr, n_geff, n_other


print("=" * 72)
print("COMP_DIR layout:", COMP_DIR)
print("=" * 72)
for child in sorted(COMP_DIR.iterdir()):
    if child.is_dir():
        n_zarr, n_geff, n_other = describe_dir(child)
        print(f"  {child.name}/  {n_zarr} zarr | {n_geff} geff | {n_other} other")
    else:
        print(f"  {child.name}  ({child.stat().st_size} bytes)")


def open_level0(zarr_path):
    """Return (array, scale) for the full-resolution level of an OME-NGFF zarr."""
    group = zarr.open(str(zarr_path), mode="r")
    attrs = dict(group.attrs)
    multiscales = attrs["multiscales"][0]
    level_path = multiscales["datasets"][0]["path"]
    transform = multiscales["datasets"][0]["coordinateTransformations"][0]
    scale = tuple(float(v) for v in transform["scale"][-3:])
    return group[level_path], scale


def plane_digest(arr):
    """md5 of one mid-movie YX plane -- enough to tell two movies apart."""
    idx = [0] * arr.ndim
    for axis in range(arr.ndim - 2):
        idx[axis] = arr.shape[axis] // 2
    plane = arr[tuple(idx[: arr.ndim - 2])]
    return hashlib.md5(np.ascontiguousarray(plane).tobytes()).hexdigest()


# ==========================================================================
# 1. Is test/ a relabelled slice of train/?
# ==========================================================================
print()
print("=" * 72)
print("test/ vs train/ overlap")
print("=" * 72)

test_stems = sorted(p.name[:-5] for p in TEST_DIR.iterdir() if p.name.endswith(".zarr"))
print(f"test videos: {len(test_stems)} -> {test_stems}")

overlap_rows = []
for stem in test_stems:
    row = {"stem": stem}
    test_zarr = TEST_DIR / f"{stem}.zarr"
    train_zarr = TRAIN_DIR / f"{stem}.zarr"
    train_geff = TRAIN_DIR / f"{stem}.geff"
    row["train_zarr_exists"] = train_zarr.exists()
    row["train_geff_exists"] = train_geff.exists()
    row["test_geff_exists"] = (TEST_DIR / f"{stem}.geff").exists()
    try:
        t_arr, t_scale = open_level0(test_zarr)
        row["test_shape"] = "x".join(str(v) for v in t_arr.shape)
        row["test_scale"] = ",".join(f"{v:g}" for v in t_scale)
        row["test_digest"] = plane_digest(t_arr)
    except Exception as exc:
        row["test_shape"] = f"ERROR: {exc}"
        row["test_digest"] = ""
    if train_zarr.exists():
        try:
            r_arr, r_scale = open_level0(train_zarr)
            row["train_shape"] = "x".join(str(v) for v in r_arr.shape)
            row["train_scale"] = ",".join(f"{v:g}" for v in r_scale)
            row["train_digest"] = plane_digest(r_arr)
        except Exception as exc:
            row["train_shape"] = f"ERROR: {exc}"
            row["train_digest"] = ""
    else:
        row["train_shape"] = ""
        row["train_scale"] = ""
        row["train_digest"] = ""
    row["same_movie"] = bool(
        row.get("test_digest")
        and row.get("test_digest") == row.get("train_digest")
        and row.get("test_shape") == row.get("train_shape")
    )
    overlap_rows.append(row)
    print(
        f"  {stem}: train_zarr={row['train_zarr_exists']} "
        f"train_geff={row['train_geff_exists']} same_movie={row['same_movie']} "
        f"shapes {row['test_shape']} vs {row['train_shape']}"
    )

with open(OVERLAP_PATH, "w", newline="", encoding="utf-8") as handle:
    fields = sorted({k for r in overlap_rows for k in r})
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(overlap_rows)
print("wrote", OVERLAP_PATH)


# ==========================================================================
# 2. Census every labelled train video.
# ==========================================================================
print()
print("=" * 72)
print("train GT census")
print("=" * 72)

geff_paths = sorted(TRAIN_DIR.glob("*.geff"))
if CENSUS_LIMIT:
    geff_paths = geff_paths[:CENSUS_LIMIT]
print(f"labelled train videos: {len(geff_paths)}")

census_rows = []
for i, geff_path in enumerate(geff_paths):
    stem = geff_path.stem
    row = {"dataset": stem, "prefix": stem.split("_")[0]}
    try:
        result = td.graph.IndexedRXGraph.from_geff(geff_path)
        graph = result[0] if isinstance(result, tuple) else result
        node_ids = graph.node_ids()
        out_degree = np.asarray(graph.out_degree(node_ids))
        in_degree = np.asarray(graph.in_degree(node_ids))
        times = np.asarray(graph.node_attrs(attr_keys=[TKEY])[TKEY].to_list())

        row["gt_nodes"] = int(graph.num_nodes())
        row["gt_edges"] = int(graph.num_edges())
        # A division is a GT node with two or more outgoing edges.
        row["gt_divisions"] = int((out_degree >= 2).sum())
        row["gt_max_out_degree"] = int(out_degree.max()) if len(out_degree) else 0
        # Roots/leaves count the traced lineages: GT is a handful of hand-traced
        # tracks, not a dense annotation.
        row["gt_roots"] = int((in_degree == 0).sum())
        row["gt_leaves"] = int((out_degree == 0).sum())
        row["gt_t_min"] = int(times.min()) if len(times) else -1
        row["gt_t_max"] = int(times.max()) if len(times) else -1
    except Exception as exc:
        row["gt_nodes"] = -1
        row["error_tracks"] = repr(exc)[:200]

    try:
        meta = GeffMetadata.read(geff_path)
        value = (meta.extra or {}).get("estimated_number_of_nodes")
        row["estimated_n_total"] = float(value) if value is not None else float("nan")
    except Exception as exc:
        row["estimated_n_total"] = float("nan")
        row["error_meta"] = repr(exc)[:200]

    try:
        arr, scale = open_level0(TRAIN_DIR / f"{stem}.zarr")
        row["zarr_shape"] = "x".join(str(v) for v in arr.shape)
        row["n_frames"] = int(arr.shape[0])
        row["voxel_scale"] = ",".join(f"{v:g}" for v in scale)
    except Exception as exc:
        row["zarr_shape"] = ""
        row["error_zarr"] = repr(exc)[:200]

    census_rows.append(row)
    if i < 10 or i % 25 == 0:
        print(
            f"  [{i + 1}/{len(geff_paths)}] {stem}: nodes={row.get('gt_nodes')} "
            f"edges={row.get('gt_edges')} divisions={row.get('gt_divisions')} "
            f"roots={row.get('gt_roots')} n_total={row.get('estimated_n_total')}"
        )

with open(CENSUS_PATH, "w", newline="", encoding="utf-8") as handle:
    fields = sorted({k for r in census_rows for k in r})
    # Keep the columns that get read first at the front.
    lead = [
        "dataset", "prefix", "gt_nodes", "gt_edges", "gt_divisions",
        "gt_roots", "gt_leaves", "estimated_n_total", "n_frames",
    ]
    ordered = [c for c in lead if c in fields] + [c for c in fields if c not in lead]
    writer = csv.DictWriter(handle, fieldnames=ordered)
    writer.writeheader()
    writer.writerows(census_rows)
print("wrote", CENSUS_PATH)


# ==========================================================================
# 3. The two numbers that decide what to work on next.
# ==========================================================================
ok = [r for r in census_rows if r.get("gt_nodes", -1) >= 0]
print()
print("=" * 72)
print("SUMMARY")
print("=" * 72)
print(f"  labelled videos          : {len(ok)}")
if ok:
    total_div = sum(r["gt_divisions"] for r in ok)
    with_div = sum(1 for r in ok if r["gt_divisions"] > 0)
    print(f"  total GT divisions       : {total_div}")
    print(f"  videos with >=1 division : {with_div} / {len(ok)}")
    print(f"  total GT nodes / edges   : {sum(r['gt_nodes'] for r in ok)} / "
          f"{sum(r['gt_edges'] for r in ok)}")
    print(f"  median GT nodes          : {int(np.median([r['gt_nodes'] for r in ok]))}")
    print(f"  median GT roots (tracks) : {int(np.median([r['gt_roots'] for r in ok]))}")
    for prefix in sorted({r["prefix"] for r in ok}):
        sub = [r for r in ok if r["prefix"] == prefix]
        ratios = [
            r["estimated_n_total"] for r in sub
            if r["estimated_n_total"] == r["estimated_n_total"]
        ]
        print(
            f"  prefix {prefix}: {len(sub)} videos | "
            f"divisions={sum(r['gt_divisions'] for r in sub)} | "
            f"median n_total={int(np.median(ratios)) if ratios else 'n/a'} | "
            f"median gt_edges={int(np.median([r['gt_edges'] for r in sub]))}"
        )
    if total_div == 0:
        print()
        print("  => No divisions anywhere in the labelled split. metrics.summarise")
        print("     drops the division term in that case, so score == adj_edge_jaccard")
        print("     and every division-recall knob is dead weight.")

overlap_hits = [r for r in overlap_rows if r["same_movie"]]
print(f"  test videos also in train: {len(overlap_hits)} / {len(overlap_rows)}")
if overlap_hits:
    print("  => The public leaderboard is measurable offline for:",
          ", ".join(r["stem"] for r in overlap_hits))
'''


def build(baseline: Path, out: Path) -> None:
    notebook = json.loads(baseline.read_text(encoding="utf-8"))
    cells = notebook["cells"]

    def code_cell(source: str) -> dict:
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": source.splitlines(keepends=True),
        }

    def markdown_cell(source: str) -> dict:
        return {
            "cell_type": "markdown",
            "metadata": {},
            "source": source.splitlines(keepends=True),
        }

    preset = "".join(cells[PRESET_CELL]["source"]).rstrip("\n") + "\n" + PRESET_PATCH
    config = "".join(cells[CONFIG_CELL]["source"]).rstrip("\n") + "\n" + CONFIG_PATCH
    setup = "".join(cells[SETUP_CELL]["source"])

    for name, source in (("preset", preset), ("config", config), ("census", CENSUS_CELL)):
        try:
            compile(source, f"<{name}>", "exec")
        except SyntaxError as exc:
            raise SystemExit(f"generated {name} cell does not compile: {exc}") from exc

    notebook["cells"] = [
        markdown_cell(HEADER_MD),
        code_cell(preset),
        code_cell(config),
        code_cell(setup),
        markdown_cell(CENSUS_MD),
        code_cell(CENSUS_CELL),
    ]
    out.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out} ({len(notebook['cells'])} cells)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--out", type=Path, default=HERE / "biohub-gt-census.ipynb")
    args = parser.parse_args(argv)

    if not args.baseline.exists():
        print(f"baseline notebook not found: {args.baseline}", file=sys.stderr)
        return 1
    build(args.baseline, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
