"""Offline tests for the cached-graph replay notebook.

The staging cell is the only new code in `biohub-replay-*.ipynb`; everything
downstream of it is the baseline's shipped submission writer. So this extracts
that cell out of the *generated* notebook and execs it against a hand-built fake
cache, the same way test_v2_notebook.py tests `boost_divisions`.

Testing the generated artifact rather than the template matters: a builder that
renders a broken cell would otherwise pass its own unit tests and fail on Kaggle
ten minutes into a run.

    python test_replay_notebook.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
VARIANT = "ilp_a0_d15"
NOTEBOOK = HERE / f"biohub-replay-{VARIANT.replace('_', '-')}.ipynb"
OVERRIDES = {"ILP_APPEARANCE_WEIGHT": 0.0, "ILP_DISAPPEARANCE_WEIGHT": 1.5}
STEMS = ["44b6_0113de3b", "44b6_0b24845f", "6bba_05b6850b", "6bba_05db0fb1"]
METHOD = "unet_transformer"

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> bool:
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label} {detail}")
        failures.append(label)
    return bool(condition)


def stage_cell() -> str:
    """The staging cell, identified by its own banner rather than by index."""
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    sources = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    matches = [s for s in sources if "cached-graph staging" in s]
    if len(matches) != 1:
        raise SystemExit(f"expected exactly one staging cell, found {len(matches)}")
    return matches[0]


# --------------------------------------------------------------------------
# A fake Kaggle layout: a cache kernel output, a competition test mount, and
# the working copy of the inference repo.
# --------------------------------------------------------------------------

def build_world(
    root: Path,
    *,
    manifest_overrides: dict | None = None,
    manifest_variant: str = VARIANT,
    cached_stems: list[str] | None = None,
    threshold: float = 0.97,
) -> dict:
    cache = root / "input" / "biohub-cache-div" / "cache"
    pred = cache / "pred" / f"{manifest_variant}__thr_{threshold:g}"
    pred.mkdir(parents=True)
    for stem in (STEMS if cached_stems is None else cached_stems):
        graph = pred / f"{stem}.geff"
        graph.mkdir()
        # A .geff is a zarr tree; its contents are irrelevant to staging.
        (graph / "zarr.json").write_text('{"fake": true}')

    manifest = {
        "datasets": STEMS,
        "tier_a": STEMS,
        "thresholds": [threshold],
        "experiment_tag": "fake",
        "total_minutes": 258.0,
        "runs": [{
            "variant": manifest_variant,
            "overrides": OVERRIDES if manifest_overrides is None else manifest_overrides,
            "threshold": threshold,
            "minutes": 61.9,
            "graphs": len(STEMS),
        }],
    }
    (cache / "manifest.json").write_text(json.dumps(manifest, indent=2))

    test_dir = root / "input" / "competition" / "test"
    test_dir.mkdir(parents=True)
    for stem in STEMS:
        (test_dir / f"{stem}.zarr").mkdir()

    working = root / "working"
    (working / "tracking_repo").mkdir(parents=True)
    return {"cache": cache, "test_dir": test_dir, "working": working}


def remove_path(path: Path) -> None:
    """Copied from the baseline setup cell -- the staging cell calls it."""
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


def link_or_copy_tree(src: Path, dst: Path) -> None:
    """Copied from the baseline setup cell -- the staging cell calls it."""
    remove_path(dst)
    try:
        os.symlink(src, dst, target_is_directory=True)
    except Exception:
        shutil.copytree(src, dst)


def run_stage(world: dict, source: str, env: dict[str, str]) -> dict:
    """Exec the staging cell with the globals its earlier cells would have bound."""
    namespace: dict[str, object] = {
        "os": os, "json": json, "Path": Path,
        "WORKING_DIR": world["working"],
        "TEST_DIR": world["test_dir"],
        "REPO_DIR": world["working"] / "tracking_repo",
        "METHOD": METHOD,
        "remove_path": remove_path,
        "link_or_copy_tree": link_or_copy_tree,
        "print": lambda *a, **k: None,
    }
    saved = {k: os.environ.get(k) for k in
             ("BIOHUB_REPLAY_VARIANT", "BIOHUB_REPLAY_THRESHOLD", "BIOHUB_CACHE_ROOT")}
    try:
        for key, value in env.items():
            os.environ[key] = value
        for key in saved:
            if key not in env:
                os.environ.pop(key, None)
        exec(compile(source, "<stage>", "exec"), namespace)
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return namespace


def expect_failure(world: dict, source: str, env: dict[str, str], label: str,
                   needle: str) -> None:
    try:
        run_stage(world, source, env)
    except (SystemExit, FileNotFoundError) as exc:
        check(label, needle in str(exc), f"-- message was: {exc}")
    else:
        check(label, False, "-- the cell ran without raising")


def main() -> int:
    if not NOTEBOOK.exists():
        raise SystemExit(
            f"{NOTEBOOK.name} not found -- build it first:\n"
            f"  python build_replay_notebook.py --variant {VARIANT}"
        )
    source = stage_cell()
    print(f"{NOTEBOOK.name}  (staging cell, {len(source.splitlines())} lines)")

    # --- happy path --------------------------------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        world = build_world(Path(tmp))
        env = {"BIOHUB_REPLAY_VARIANT": VARIANT,
               "BIOHUB_CACHE_ROOT": str(world["cache"])}
        ns = run_stage(world, source, env)

        staged_dir = world["working"] / "tracking_repo" / "predictions" / "replay" / METHOD / "split_0"
        staged = sorted(p.name for p in staged_dir.glob("*.geff"))
        check("stages one graph per test stem",
              staged == sorted(f"{s}.geff" for s in STEMS), f"-- got {staged}")
        check("stages where the submission writer globs",
              sorted(p.name for p in
                     (world["working"] / "tracking_repo" / "predictions")
                     .glob(f"*/{METHOD}/split_0/*.geff")) == staged)
        check("binds test_stems from the test mount", ns.get("test_stems") == STEMS,
              f"-- got {ns.get('test_stems')}")
        check("binds predict_seconds = 0.0", ns.get("predict_seconds") == 0.0)
        check("staged graphs are readable",
              (staged_dir / f"{STEMS[0]}.geff" / "zarr.json").exists())

        # Re-running must not double up or trip over the previous staging.
        run_stage(world, source, env)
        check("re-running the cell is idempotent",
              sorted(p.name for p in staged_dir.glob("*.geff")) == staged)

    # --- the cache is found without being told where it is -----------------
    with tempfile.TemporaryDirectory() as tmp:
        world = build_world(Path(tmp))
        # No BIOHUB_CACHE_ROOT: the rglob has to find it under WORKING_DIR.
        shutil.move(str(world["cache"]), str(world["working"] / "cache"))
        ns = run_stage(world, source, {"BIOHUB_REPLAY_VARIANT": VARIANT})
        check("discovers cache/manifest.json without an explicit root",
              ns.get("CACHE_ROOT") == world["working"] / "cache",
              f"-- got {ns.get('CACHE_ROOT')}")

    # --- provenance gate ---------------------------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        world = build_world(Path(tmp), manifest_overrides={
            "ILP_APPEARANCE_WEIGHT": 0.0,
            "ILP_DISAPPEARANCE_WEIGHT": 1.5,
            "ILP_DIVISION_WEIGHT": 0.2,
        })
        expect_failure(
            world, source,
            {"BIOHUB_REPLAY_VARIANT": VARIANT, "BIOHUB_CACHE_ROOT": str(world["cache"])},
            "rejects a cache whose overrides disagree with VARIANTS",
            "not that configuration",
        )

    with tempfile.TemporaryDirectory() as tmp:
        world = build_world(Path(tmp), manifest_variant="bidir20")
        expect_failure(
            world, source,
            {"BIOHUB_REPLAY_VARIANT": VARIANT, "BIOHUB_CACHE_ROOT": str(world["cache"])},
            "rejects a cache that never ran this variant",
            "no run for",
        )

    with tempfile.TemporaryDirectory() as tmp:
        world = build_world(Path(tmp))
        expect_failure(
            world, source,
            {"BIOHUB_REPLAY_VARIANT": VARIANT,
             "BIOHUB_REPLAY_THRESHOLD": "0.96875",
             "BIOHUB_CACHE_ROOT": str(world["cache"])},
            "rejects a threshold the cache does not hold",
            "no run for",
        )

    # --- incomplete coverage ----------------------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        world = build_world(Path(tmp), cached_stems=STEMS[:3])
        expect_failure(
            world, source,
            {"BIOHUB_REPLAY_VARIANT": VARIANT, "BIOHUB_CACHE_ROOT": str(world["cache"])},
            "refuses to ship a partial submission",
            "no cached graph",
        )

    # --- no cache mounted at all ------------------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        world = build_world(Path(tmp))
        shutil.rmtree(world["cache"])
        expect_failure(
            world, source, {"BIOHUB_REPLAY_VARIANT": VARIANT},
            "explains an unmounted cache instead of failing obscurely",
            "mount the cache kernel",
        )

    # --- and the notebook still passes the shared structural checks --------
    print()
    result = subprocess.run(
        [sys.executable, str(HERE / "test_notebooks.py"), str(NOTEBOOK)],
        text=True, capture_output=True,
    )
    print(result.stdout.strip())
    check("structural checks pass", result.returncode == 0, result.stderr.strip()[-500:])

    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all replay checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
