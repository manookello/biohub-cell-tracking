"""Push a notebook to Kaggle, wait for the GPU run, then submit it.

Staging matters here: the project directory holds ~435 MB of archives, so the
notebook and its metadata are copied into a clean folder and the push is
pointed at that folder instead of the project root.

    python push_to_kaggle.py --user YOUR_KAGGLE_USERNAME
    python push_to_kaggle.py --user YOUR_KAGGLE_USERNAME --stop-after push

The validation harness writes validation_metrics.csv rather than a
submission.csv, so it is run-only -- --notebook implies --stop-after run unless
--stop-after says otherwise:

    python push_to_kaggle.py --user YOUR_KAGGLE_USERNAME \\
        --notebook biohub-validation-harness.ipynb

Needs credentials the CLI accepts: ~/.kaggle/kaggle.json (Kaggle -> Settings ->
API -> Create New Token), KAGGLE_USERNAME + KAGGLE_KEY, or KAGGLE_API_TOKEN.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE = HERE / "kaggle_push"
COMPETITION = "biohub-cell-tracking-during-development"
NOTEBOOK = "biohub-v2-division-recall.ipynb"
METADATA = "kernel-metadata.json"

# Notebooks that write no submission.csv: pushing them is a measurement run, so
# the default stops after the run rather than trying to submit nothing. The
# third field is the accelerator -- the census reads GT metadata only, so asking
# for a GPU would just burn quota waiting in a longer queue.
RUN_ONLY = {
    "biohub-validation-harness.ipynb": (
        "biohub-validation-harness", "Biohub validation harness", "gpu",
    ),
    "biohub-gt-census.ipynb": (
        "biohub-gt-census", "Biohub GT census", "cpu",
    ),
    "biohub-predict-cache.ipynb": (
        "biohub-predict-cache", "Biohub predict cache", "gpu",
    ),
    # The sweep replays filter_output_graph over cached .geff graphs, so it
    # needs no GPU -- and Kaggle CPU sessions do not draw on the GPU quota,
    # which is the whole point of splitting predict away from post-processing.
    "biohub-sweep.ipynb": (
        "biohub-sweep", "Biohub sweep", "cpu",
    ),
    "biohub-sweep-divilp.ipynb": (
        "biohub-sweep-divilp", "Biohub sweep divilp", "cpu",
    ),
    "biohub-sweep-linking.ipynb": (
        "biohub-sweep-linking", "Biohub sweep linking", "cpu",
    ),
    "biohub-sweep-assoc.ipynb": (
        "biohub-sweep-assoc", "Biohub sweep assoc", "cpu",
    ),
    # Cache kernels: GPU, and they write .geff (+ .assoc.parquet sidecars) for a
    # later CPU sweep to replay, never a submission.csv.
    "biohub-cache-topk.ipynb": (
        "biohub-cache-topk", "Biohub cache topk", "gpu",
    ),
    "biohub-predict-cache.ipynb": (
        "biohub-predict-cache", "Biohub predict cache", "gpu",
    ),
    "biohub-cache-div.ipynb": (
        "biohub-cache-div", "Biohub cache div", "gpu",
    ),
    "biohub-cache-ilp28.ipynb": (
        "biohub-cache-ilp28", "Biohub cache ilp28", "gpu",
    ),
    "biohub-cache-bidir.ipynb": (
        "biohub-cache-bidir", "Biohub cache bidir", "gpu",
    ),
    "biohub-cache-ilp.ipynb": (
        "biohub-cache-ilp", "Biohub cache ilp", "gpu",
    ),
    "biohub-diag-graph.ipynb": (
        "biohub-diag-graph", "Biohub diag graph", "cpu",
    ),
    "biohub-diag-centroid.ipynb": (
        "biohub-diag-centroid", "Biohub diag centroid", "cpu",
    ),
}

# Notebooks that DO write a submission.csv, so they must not be treated as
# run-only -- this table only supplies slug/title/accelerator. Kept separate from
# RUN_ONLY because membership there is what forces --stop-after run.
#
# These run real inference. That is not a preference: two cached-graph replay
# submissions (55508523 on 2026-08-14 and 55812973 on 2026-08-27) both came back
# COMPLETE with a blank public score, while every notebook that ran inference
# scored normally -- including a control resubmitted 40 minutes after the first
# blank one, which scored 0.905. Until that is understood, submit from here.
SUBMIT_NOTEBOOKS = {
    # --- 0.947 lineage (baselines/baseline-0947-harmonic-fusion.ipynb) ------
    # The baseline's cell 10 runs a post-process sweep on held-out TRAIN
    # volumes and, if any candidate beats base by BIOHUB_PPSWEEP_SELECT_MARGIN,
    # calls write_test_submission() again -- it REWRITES submission.csv with a
    # different configuration. We ran that margin at 0.001, half the code
    # default, against a proxy scored on films the U-Net was trained on.
    #
    # It has already cost us: 56080632 (942tta base) scored 0.946 and 56083842
    # (same base, sweep-selected tight55 on a +0.00225 proxy delta) scored
    # 0.944. So `pinned` sets the margin to 99 -- the sweep still runs and
    # still prints its table, but it can no longer change what we ship. That
    # makes it a pure measurement instrument and makes the submitted config
    # knowable, which the 0.947 run's was not.
    "biohub-0947-pinned.ipynb": (
        "biohub-0947-pinned", "Biohub 0947 pinned", "gpu",
    ),
    # One knob off `pinned`: SECONDARY_EDGE_WEIGHT 0.15 -> 0.20, the setting
    # rishabhr0y/biohub-948-sew20 names in its own title. Treat as a coin
    # flip -- zhuzhenghaomax's 0.948 is byte-identical to sew20 except it
    # reverts this knob to 0.15, with a comment saying 0.20 measured 0.935.
    # Both kernels are titled 0.948 and they disagree on its sign.
    "biohub-0947-sew20.ipynb": (
        "biohub-0947-sew20", "Biohub 0947 sew20", "gpu",
    ),

    # --- 0.933 lineage (baselines/baseline-0933-bidir30.ipynb) ---------------
    # Phase 1 knob ladder: copies of the 0.933 baseline with exactly one knob
    # moved, produced by make_0933_variant.py, which refuses to write unless
    # the environ line AND the notebook's own _EXPECTED_* guard both changed.
    # Title must slugify to the id or Kaggle orphans the kernel.
    "biohub-0933-bidir40.ipynb": (
        "biohub-0933-bidir40", "Biohub 0933 bidir40", "gpu",
    ),
    "biohub-0933-div05.ipynb": (
        "biohub-0933-div05", "Biohub 0933 div05", "gpu",
    ),
    "biohub-0933-bidir50.ipynb": (
        "biohub-0933-bidir50", "Biohub 0933 bidir50", "gpu",
    ),
    # Byte-identical copy of the baseline. Its only job is to produce the
    # validator_results.csv the 0.933's own run never kept, so every knob delta
    # is measured against a control scored on the same volumes in the same
    # session -- the discipline the CV pack requires and we have twice lacked.
    "biohub-0933-control.ipynb": (
        "biohub-0933-control", "Biohub 0933 control", "gpu",
    ),
    # The 0.934 differs from the 0.933 in exactly one setting: the
    # bidirectional edge weight, moved DOWN 0.30 -> 0.15. Raising it (0.40,
    # 0.50) scored 0.931 and 0.932. These extend the winning direction.
    "biohub-0933-bidir05.ipynb": (
        "biohub-0933-bidir05", "Biohub 0933 bidir05", "gpu",
    ),
    "biohub-0933-bidir00.ipynb": (
        "biohub-0933-bidir00", "Biohub 0933 bidir00", "gpu",
    ),

    # --- 0.902 lineage (retired 2026-08-30, kept for provenance) -------------
    "biohub-submit-ilp-a0-d15-fill.ipynb": (
        "biohub-submit-ilp-a0-d15-fill", "Biohub submit ilp a0 d15 fill", "gpu",
    ),
    "biohub-submit-ilp-a0-d15-fill-ranker.ipynb": (
        "biohub-submit-ilp-a0-d15-fill-ranker",
        "Biohub submit ilp a0 d15 fill ranker", "gpu",
    ),
    "biohub-submit-ilp-a0-d15.ipynb": (
        "biohub-submit-ilp-a0-d15", "Biohub submit ilp a0 d15", "gpu",
    ),
    "biohub-submit-dual-seed.ipynb": (
        "biohub-submit-dual-seed", "Biohub submit dual seed", "gpu",
    ),
    # dual_seed x fill. Our two best-measured ingredients have never been
    # combined: dual_seed scored 0.912 (still our best) with the shipped
    # 'replace' association, and `fill` was only ever submitted on top of
    # ilp_a0_d15 (0.908). The assoc sweep of 2026-08-29 confirms `fill` is the
    # best association mode on tier B for every cached variant it was tried on.
    "biohub-submit-dual-seed-fill.ipynb": (
        "biohub-submit-dual-seed-fill", "Biohub submit dual seed fill", "gpu",
    ),
    # dual_seed + the DeepCenter center-prior veto. Exactly one change from our
    # best submission (dual_seed, 0.912), so the delta is attributable.
    # Title must slugify to the id -- Kaggle creates the kernel at the title's
    # slug and ignores the id, so "deepcenter" here would orphan the ref.
    "biohub-submit-dual-seed-dc.ipynb": (
        "biohub-submit-dual-seed-dc", "Biohub submit dual seed dc", "gpu",
    ),
    # dual_seed + DeepCenter + the adoptable half of the public harmonic_0935
    # preset, mounting the same input set as that notebook.
    "biohub-submit-dual-seed-dc-harmonic.ipynb": (
        "biohub-submit-dual-seed-dc-harmonic",
        "Biohub submit dual seed dc harmonic", "gpu",
    ),
    "biohub-submit-bidir20.ipynb": (
        "biohub-submit-bidir20", "Biohub submit bidir20", "gpu",
    ),
}

# Extra Kaggle *datasets* a notebook needs beyond the template's three. Kaggle
# mounts these at /kaggle/input/<owner>/<slug>. A notebook that reads an
# unattached dataset does not fail at push time -- it fails minutes into the
# run, after the accelerator has already been spent.
DATASET_SOURCES = {
    # The 0.947 lineage resolves its DeepCenter checkpoint from a hardcoded
    # path under this slug. The metadata template does not carry it, and a
    # missing mount is silent: load_deepcenter_veto_detector() finds no
    # checkpoint, every veto becomes a no-op, and the run still produces a
    # plausible submission. Cell 11 prints `DeepCenter veto: loaded=...` --
    # check it.
    "biohub-0947-pinned.ipynb": [
        "pilkwang/biohub-deepcenter-unet3d-center-prior-v1",
    ],
    "biohub-0947-sew20.ipynb": [
        "pilkwang/biohub-deepcenter-unet3d-center-prior-v1",
    ],
    "biohub-submit-ilp-a0-d15-fill-ranker.ipynb": [
        "pilkwang/biohub-local-association-ranker-unet300-v1",
    ],
    # The DeepCenter loader in the filter cell defaults to a path under this
    # dataset. Without the mount it finds no checkpoint and every veto is a
    # no-op -- which is why the branch was recorded as gating zero nodes.
    "biohub-submit-dual-seed-dc.ipynb": [
        "pilkwang/biohub-deepcenter-unet3d-center-prior-v1",
    ],
    # The same input set as anhadmahajan06/biohub-track-your-cells-development.
    # DeepCenter is load-bearing. The other two are weight packs that notebook
    # mounts but never references; carried here so the input set matches, and
    # so they are already attached if we write a loader for them. The banner
    # image dataset it also mounts is decoration and is not carried.
    # The 0.933 lineage resolves DeepCenter from a hardcoded path under this
    # slug and its secondary seed by SHA256 scan of /kaggle/input. The stage
    # template already supplies the support pack and the seed314159 pack, so
    # DeepCenter is the only extra it needs.
    "biohub-0933-bidir40.ipynb": [
        "pilkwang/biohub-deepcenter-unet3d-center-prior-v1",
    ],
    "biohub-0933-div05.ipynb": [
        "pilkwang/biohub-deepcenter-unet3d-center-prior-v1",
    ],
    "biohub-0933-bidir50.ipynb": [
        "pilkwang/biohub-deepcenter-unet3d-center-prior-v1",
    ],
    "biohub-0933-control.ipynb": [
        "pilkwang/biohub-deepcenter-unet3d-center-prior-v1",
    ],
    "biohub-0933-bidir05.ipynb": [
        "pilkwang/biohub-deepcenter-unet3d-center-prior-v1",
    ],
    "biohub-0933-bidir00.ipynb": [
        "pilkwang/biohub-deepcenter-unet3d-center-prior-v1",
    ],
    "biohub-submit-dual-seed-dc-harmonic.ipynb": [
        "pilkwang/biohub-deepcenter-unet3d-center-prior-v1",
        "muhanqiu/biohub-ft-weights-v1",
        "xiaoleilian/biohub-unet3d-weights",
    ],
}


def dataset_sources_for(notebook: str) -> list[str]:
    return list(DATASET_SOURCES.get(notebook, []))


# Notebooks that read another kernel's output. Kaggle mounts a kernel source at
# /kaggle/input/<slug>, which is where the sweep's _find_cache_root() looks for
# cache/manifest.json -- without this the sweep pushes fine and then dies on the
# first cell that touches the cache. {user} is filled in at stage time so the
# ref follows --user rather than being pinned to one account.
KERNEL_SOURCES = {
    "biohub-sweep.ipynb": ["{user}/biohub-predict-cache"],
    "biohub-sweep-divilp.ipynb": ["{user}/biohub-cache-div"],
    "biohub-sweep-linking.ipynb": ["{user}/biohub-cache-div"],
    # The assoc ladder replays ilp_a0_d15 and ilp_div02, both of which only
    # biohub-cache-div holds.
    "biohub-sweep-assoc.ipynb": ["{user}/biohub-cache-div"],
    "biohub-diag-graph.ipynb": ["{user}/biohub-cache-div"],
    "biohub-diag-centroid.ipynb": ["{user}/biohub-cache-div"],
}

# Cached-graph replay notebooks (build_replay_notebook.py). They are named after
# the variant they replay, so their defaults are derived from the filename
# instead of enumerated. They run no inference -- asking for a GPU would burn
# quota on a queue -- and they die on the staging cell if the cache kernel is
# not mounted, so both are wired here rather than left to the caller.
REPLAY_PREFIX = "biohub-replay-"
REPLAY_CACHE_KERNEL = "{user}/biohub-cache-div"


def replay_defaults(notebook: str) -> tuple[str, str, str] | None:
    """(slug, title, accelerator) for a replay notebook, else None.

    The title must slugify back to the slug or Kaggle creates the kernel
    somewhere else -- see stage(). 'biohub-replay-ilp-div02' -> 'Biohub replay
    ilp div02' -> 'biohub-replay-ilp-div02' round-trips.
    """
    stem = Path(notebook).stem
    if not stem.startswith(REPLAY_PREFIX):
        return None
    return stem, stem.replace("-", " ").capitalize(), "cpu"


def kernel_sources_for(notebook: str) -> list[str]:
    if notebook in KERNEL_SOURCES:
        return list(KERNEL_SOURCES[notebook])
    if replay_defaults(notebook):
        return [REPLAY_CACHE_KERNEL]
    return []

# Kaggle reports these once the run stops; anything else means still going.
TERMINAL = {"complete", "error", "cancelAcknowledged", "cancelRequested"}


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    print("$", " ".join(cmd))
    # The CLI opens the notebook with the locale codec, which on Windows is
    # cp1252 -- it chokes on the micron signs and arrows in the markdown cells.
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    return subprocess.run(cmd, text=True, capture_output=True, env=env, **kw)


def check_credentials() -> None:
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return
    # Recent CLI versions authenticate from this alone.
    if os.environ.get("KAGGLE_API_TOKEN"):
        return
    token = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle")) / "kaggle.json"
    if token.exists():
        return
    sys.exit(
        f"No Kaggle credentials.\n"
        f"  Create a token at https://www.kaggle.com/settings -> API -> Create New Token\n"
        f"  then save the downloaded kaggle.json to {token}\n"
        f"  (or set KAGGLE_USERNAME and KAGGLE_KEY)"
    )


def slugify(title: str) -> str:
    """Reproduce Kaggle's title -> slug rule.

    This matters more than it looks: when the title does not slugify to the id,
    Kaggle silently creates the kernel at the *title* slug and ignores the id.
    The push then reports success while every later status/submit call targets a
    ref that does not exist.
    """
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", title.lower())).strip("-")


def stage(user: str, slug: str, private: bool, notebook: str, title: str | None,
          accelerator: str, kernel_sources: list[str] | None = None) -> str:
    """Copy notebook + rewritten metadata into a clean folder, return kernel id.

    The metadata template names the v2 notebook, so code_file (and the title,
    which Kaggle shows verbatim) are rewritten for whatever is being pushed.
    """
    source = HERE / notebook
    if not source.exists():
        sys.exit(f"notebook not found: {source}")

    meta = json.loads((HERE / METADATA).read_text(encoding="utf-8"))
    kernel_id = f"{user}/{slug}"
    meta["id"] = kernel_id
    meta["is_private"] = private
    meta["code_file"] = notebook
    if title:
        meta["title"] = title
    # enable_gpu alone gets an unusable P100, so the accelerator is set as a
    # pair: machine_shape only means anything while enable_gpu is true.
    meta["enable_gpu"] = accelerator == "gpu"
    if accelerator == "gpu":
        meta.setdefault("machine_shape", "NvidiaTeslaT4")
    else:
        meta.pop("machine_shape", None)

    sources = kernel_sources_for(notebook) + list(kernel_sources or [])
    meta["kernel_sources"] = [s.format(user=user) for s in sources]

    extra_datasets = [
        d for d in dataset_sources_for(notebook)
        if d not in meta.get("dataset_sources", [])
    ]
    if extra_datasets:
        meta["dataset_sources"] = list(meta.get("dataset_sources", [])) + extra_datasets
        print(f"  extra datasets: {extra_datasets}")

    effective_title = meta.get("title", "")
    title_slug = slugify(effective_title)
    if title_slug != slug:
        sys.exit(
            f"title/slug mismatch -- Kaggle would create the kernel at the title\n"
            f"  slug and silently ignore the id, so status and submit would then\n"
            f"  target a ref that does not exist.\n"
            f"    title:      {effective_title!r}\n"
            f"    slugifies:  {title_slug}\n"
            f"    kernel id:  {slug}\n"
            f"  Fix: --slug {title_slug}   (or give a --title that slugifies to {slug})"
        )

    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir()
    shutil.copy2(source, STAGE / notebook)
    (STAGE / METADATA).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    staged = sorted(p.name for p in STAGE.iterdir())
    print(f"staged {kernel_id} in {STAGE}: {staged}")
    print(f"  accelerator: {accelerator} | kernel_sources: {meta['kernel_sources'] or '(none)'}")
    if len(staged) != 2:
        sys.exit(f"unexpected files staged: {staged}")
    return kernel_id


def push(kernel_id: str) -> str | None:
    """Push the staged notebook, verify it landed, and return the new version.

    The version matters: this is a *code competition*, so
    `kaggle competitions submit -k <slug> -f submission.csv` without `-v` is
    refused with "Code competition submissions require both the output file
    name and the version number". That happened on 2026-08-29 after a
    successful 46-minute GPU run -- the inference was fine, only the submit
    step failed, and it had to be redone by hand. Kaggle prints the number in
    "Kernel version N successfully pushed", so read it here rather than making
    the caller remember `--version`.

    `kaggle kernels push` exits **0** when it refuses the push. It prints
    something like `Kernel push error: Maximum batch GPU session count of 2
    reached.` and returns success, so a return-code check passes, the caller
    reports "pushed", and every later status/submit call targets a kernel
    version that was never created. Same failure shape as the title/id slug
    mismatch: a cheerful log line over a run that does not exist.

    So confirm the success string rather than trusting the exit code.
    """
    result = run(["kaggle", "kernels", "push", "-p", str(STAGE)])
    blob = (result.stdout + result.stderr).strip()
    print(blob)
    if result.returncode != 0:
        sys.exit(f"push failed (exit {result.returncode})")

    lowered = blob.lower()
    if "successfully pushed" not in lowered:
        hint = ""
        if "session count" in lowered:
            hint = ("\n  Kaggle caps concurrent batch sessions. Wait for a running "
                    "kernel to finish, then re-push -- nothing was created.")
        sys.exit(f"push was refused despite exit 0:\n  {blob}{hint}")
    print(f"pushed -> https://www.kaggle.com/code/{kernel_id}")

    match = re.search(r"kernel version\s+(\d+)\s+successfully pushed", lowered)
    if not match:
        print("  WARNING: could not read the version from the push output; "
              "pass --version explicitly or the submit step will be refused")
        return None
    version = match.group(1)
    print(f"  kernel version: {version}")
    return version


def wait(kernel_id: str, poll: int, timeout_min: int) -> None:
    """Poll until the run leaves the queue. Kaggle GPU runs here take hours."""
    deadline = time.monotonic() + timeout_min * 60
    last = None
    while time.monotonic() < deadline:
        result = run(["kaggle", "kernels", "status", kernel_id])
        blob = (result.stdout + result.stderr).strip()
        status = next(
            (s for s in TERMINAL | {"running", "queued"} if s.lower() in blob.lower()),
            None,
        )
        if status != last:
            print(f"  status: {status or blob}")
            last = status
        if status in TERMINAL:
            if status != "complete":
                print(run(["kaggle", "kernels", "logs", kernel_id]).stdout[-4000:])
                sys.exit(f"run ended as '{status}' -- not submitting")
            return
        time.sleep(poll)
    sys.exit(f"still running after {timeout_min} min; re-run with --stop-after submit later")


def submit(kernel_id: str, version: str | None, message: str) -> None:
    cmd = [
        "kaggle", "competitions", "submit", COMPETITION,
        "-k", kernel_id,
        "-f", "submission.csv",
        "-m", message,
    ]
    if version:
        cmd += ["-v", version]
    result = run(cmd)
    print(result.stdout.strip() or result.stderr.strip())
    if result.returncode != 0:
        sys.exit(f"submit failed (exit {result.returncode})")
    print("submitted -- check https://www.kaggle.com/competitions/"
          f"{COMPETITION}/submissions")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", required=True, help="your Kaggle username")
    parser.add_argument("--notebook", default=NOTEBOOK, help="notebook to push")
    parser.add_argument("--slug", default=None, help="kernel slug; defaults to the notebook stem")
    parser.add_argument("--title", default=None, help="kernel title shown on Kaggle")
    parser.add_argument("--message", default="v2: division recall calibration (MAX_SCORE=12, terminal off)")
    parser.add_argument("--version", default=None, help="kernel version to submit, e.g. 1")
    parser.add_argument("--public", action="store_true", help="push as a public notebook")
    parser.add_argument(
        "--accelerator", choices=("gpu", "cpu"), default=None,
        help="default: 'cpu' for notebooks registered as CPU-only, else 'gpu'",
    )
    parser.add_argument(
        "--kernel-source", action="append", default=[], metavar="OWNER/SLUG",
        help="extra kernel output to mount at /kaggle/input/<slug>; repeatable",
    )
    parser.add_argument("--poll", type=int, default=120, help="status poll interval, seconds")
    parser.add_argument("--timeout-min", type=int, default=720)
    parser.add_argument(
        "--stop-after",
        choices=("stage", "push", "run", "submit"),
        default=None,
        help="default: 'run' for notebooks that write no submission.csv, else 'submit'",
    )
    args = parser.parse_args()

    run_only = RUN_ONLY.get(args.notebook)
    # Must slugify from the metadata title -- see the check in stage().
    defaults = (
        run_only
        or SUBMIT_NOTEBOOKS.get(args.notebook)
        or replay_defaults(args.notebook)
    )
    if defaults is None and not args.slug:
        # This used to fall back to a hardcoded slug, which meant any notebook
        # not listed here silently pushed *over* an unrelated existing kernel.
        # It cost biohub-v2-division-recall-calibration on 2026-08-27. A push is
        # destructive and irreversible, so an unknown notebook is now an error.
        sys.exit(
            f"{args.notebook} is not registered in RUN_ONLY and is not a "
            f"biohub-replay-* notebook, so there is no slug for it.\n"
            f"  Pushing anyway would overwrite whatever kernel the fallback "
            f"named -- add it to RUN_ONLY in {Path(__file__).name}, or pass an "
            f"explicit --slug (and --title that slugifies to it)."
        )
    default_slug, default_title, default_accel = defaults or (None, None, "gpu")
    slug = args.slug or default_slug
    title = args.title or default_title
    accelerator = args.accelerator or default_accel
    stop_after = args.stop_after or ("run" if run_only else "submit")
    if run_only and stop_after == "submit":
        sys.exit(f"{args.notebook} writes no submission.csv -- --stop-after submit cannot work")

    check_credentials()
    kernel_id = stage(args.user, slug, private=not args.public,
                      notebook=args.notebook, title=title, accelerator=accelerator,
                      kernel_sources=args.kernel_source)
    if stop_after == "stage":
        return 0

    pushed_version = push(kernel_id)
    if stop_after == "push":
        print("Notebook is uploaded and running. Re-run with --stop-after submit to finish.")
        return 0

    wait(kernel_id, args.poll, args.timeout_min)
    if stop_after == "run":
        print(f"Run complete. Logs: kaggle kernels output {kernel_id} -p .")
        return 0

    # An explicit --version wins; otherwise use the version this push created.
    submit(kernel_id, args.version or pushed_version, args.message)
    return 0


if __name__ == "__main__":
    sys.exit(main())
