"""Build the A1-A3 experiment notebook from the public 0.940 baseline.

Source: public/nusrati-0940/0-940.ipynb (Kaggle `nusrati/0-940`, public LB 0.940).

Three changes, all in the safe-division post-link stage:

  A1  SAFE_DIV_DIVERGE_UM      2.25   -> 1.5     (looser forward-divergence gate)
  A2  SAFE_DIV_FRAME_FRAC_CAP  0.0076 -> 0.011   (per-frame division quota)
      SAFE_DIV_GLOBAL_FRAC_CAP 0.00375 -> 0.006  (global division quota)
  A3  add the two missing per-frame-cap counters (diagnostic only)

Evidence, from run_stats.csv of amosokello451/biohub-0933-control (4 test volumes):
  safe_division_divergence_rejected = 1621 vs 362 surviving geometric candidates
    -> the divergence gate rejects ~78% of everything clearing geometry, and
       higher DIVERGE_UM is stricter. 4.5 scored 0.938, 2.25 scored 0.940, so the
       gradient points down and 2.25 (the code default) is the loosest ever run.
  safe_division_skipped_cap = 0 on every volume, yet 55 of 362 proposals vanish
    between candidate and added -> the *per-frame* cap is binding and has no
    counter (silent `break`). A3 makes that visible; A2 opens the quota so A1's
    extra proposals are not thrown away by a cap nobody re-tuned after the
    acceptance radii were widened (both caps sit BELOW the code defaults
    0.008 / 0.004).

Like the other builders here, this refuses to emit if any patch does not match
exactly once -- a silent miss would produce a notebook that looks patched and is
not.  Never hand-edit the generated notebook; re-run this instead.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "public" / "nusrati-0940" / "0-940.ipynb"
TARGET = ROOT / "biohub-a13-diverge15-caps.ipynb"
SLUG = "biohub-a13-diverge15-caps"
TITLE = "Biohub A13 diverge15 caps"

DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
)

DATASET_SOURCES = [
    "pilkwang/biohub-deepcenter-unet3d-center-prior-v1",
    "pilkwang/biohub-temporal-unet3d-seed314159-v1",
    "pilkwang/biohub-tracking-support-pack-50ep-v1",
]

# (cell index, old, new).  Every one must match exactly once.
PATCHES: list[tuple[int, str, str]] = [
    # ---- label -----------------------------------------------------------
    (
        0,
        "BIOHUB_SCORE_AXIS = 'v19c reported LB 0.939 sister separation radius 14um arm'",
        "BIOHUB_SCORE_AXIS = 'A1-A3: diverge 2.25->1.5, frame cap 0.0076->0.011, "
        "global cap 0.00375->0.006, + per-frame-cap counters'",
    ),
    # ---- A1: looser forward-divergence gate ------------------------------
    (
        0,
        'os.environ["BIOHUB_SAFE_DIV_DIVERGE_UM"] = "2.25"  # Forward-divergence '
        "precision gate (default 2.25); larger=stricter, rejects non-separating "
        "spurious forks. kimi-v18 LB sweep peaked ~4.0-4.5.",
        'os.environ["BIOHUB_SAFE_DIV_DIVERGE_UM"] = "1.5"  # A1: larger=stricter. '
        "This gate rejected 1621 of 1983 proposals (~78%) in our run_stats, by far the "
        "dominant filter.\n"
        "#   4.5 scored LB 0.938 and 2.25 scored LB 0.940, so the gradient points DOWN; "
        "2.25 is merely the code\n"
        "#   default and is the loosest value anyone public has run. 1.5 is the first "
        "step into untested territory.",
    ),
    # ---- A2: open the quota to match the widened radii --------------------
    (
        0,
        'os.environ["BIOHUB_SAFE_DIV_FRAME_FRAC_CAP"] = "0.0076"',
        'os.environ["BIOHUB_SAFE_DIV_FRAME_FRAC_CAP"] = "0.011"  # A2: was 0.0076, '
        "below the code default 0.008.\n"
        "#   Frozen across every public kernel 0.933-0.940 while SAFE_DIV_MAX_UM and "
        "SISTER_MAX_UM were widened,\n"
        "#   which is why the ladder decays +0.003 -> +0.001 -> 0.000: a fixed quota "
        "throttling wider gates.",
    ),
    (
        0,
        'os.environ["BIOHUB_SAFE_DIV_GLOBAL_FRAC_CAP"] = "0.00375"',
        'os.environ["BIOHUB_SAFE_DIV_GLOBAL_FRAC_CAP"] = "0.006"  # A2: was 0.00375, '
        "below the code default 0.004.\n"
        "#   Not yet binding (safe_division_skipped_cap == 0) but at 87% of ceiling on "
        "44b6_0113de3b; raised so\n"
        "#   it does not become the next throttle once the frame cap opens.",
    ),
    # ---- A3: make the silent per-frame-cap drop visible --------------------
    (
        5,
        '        "safe_division_symmetry_rejected": 0,  # G1 sister-symmetry gate '
        "rejects (tau=0.6)",
        '        "safe_division_symmetry_rejected": 0,  # G1 sister-symmetry gate '
        "rejects (tau=0.6)\n"
        '        "safe_division_frame_cap_hits": 0,  # A3: frames where the per-frame '
        "quota bound\n"
        '        "safe_division_skipped_frame_cap": 0,  # A3: proposals dropped by it '
        "(previously a silent break)",
    ),
    (
        5,
        "        added_this_frame = 0\n"
        "        for _, source_id, candidate_id, parent_dist, _ in proposals:\n"
        "            if len(added) >= global_cap:\n"
        '                stats["safe_division_skipped_cap"] += 1\n'
        "                break\n"
        "            if added_this_frame >= frame_cap:\n"
        "                break\n",
        "        added_this_frame = 0\n"
        "        for _rank, (_, source_id, candidate_id, parent_dist, _) in "
        "enumerate(proposals):\n"
        "            if len(added) >= global_cap:\n"
        '                stats["safe_division_skipped_cap"] += 1\n'
        "                break\n"
        "            if added_this_frame >= frame_cap:\n"
        "                # A3: this break was silent. Count the frames it fires on and "
        "the proposals it discards,\n"
        "                # so the per-frame quota is as visible in run_stats.csv as the "
        "global one already is.\n"
        '                stats["safe_division_frame_cap_hits"] += 1\n'
        '                stats["safe_division_skipped_frame_cap"] += len(proposals) - '
        "_rank\n"
        "                break\n",
    ),
]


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
                f"found {hits}.\n  looking for: {old[:110]!r}"
            )
        cell["source"] = (source.replace(old, new)).splitlines(keepends=True)

    # No stale literals may survive anywhere in the notebook.
    whole = "\n".join(
        "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"
    )
    for stale in ('"BIOHUB_SAFE_DIV_DIVERGE_UM"] = "2.25"',
                  '"BIOHUB_SAFE_DIV_FRAME_FRAC_CAP"] = "0.0076"',
                  '"BIOHUB_SAFE_DIV_GLOBAL_FRAC_CAP"] = "0.00375"'):
        if stale in whole:
            raise SystemExit(f"Stale literal survived the patch: {stale!r}")

    # The epoch-2 DeepCenter selector must be intact: EXPECTED_EPOCH is what
    # actually chooses the checkpoint (cell 3's SHA gate does not), and 500
    # silently loads the diverged checkpoint_last.pt instead of best.pt.
    if '"BIOHUB_DEEPCENTER_EXPECTED_EPOCH"] = "2"' not in whole:
        raise SystemExit("DEEPCENTER_EXPECTED_EPOCH is not 2 -- would load the diverged checkpoint")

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
        # Pinned to the image the 0.940 ran on. This pipeline installs its
        # dependencies offline with --no-index --no-deps, so a newer base image
        # with different numpy/torch is a real reproducibility hazard.
        "docker_image": DOCKER_IMAGE,
        "machine_shape": "NvidiaTeslaT4",
    }
    meta_path = TARGET.with_suffix("").with_suffix("")
    meta_path = TARGET.parent / f"{SLUG}.kernel-metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {TARGET.name} ({TARGET.stat().st_size} bytes)")
    print(f"Wrote {meta_path.name}")
    print(f"All {len(PATCHES)} patches applied exactly once; guards pass.")


if __name__ == "__main__":
    main()
