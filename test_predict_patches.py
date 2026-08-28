"""Apply every inference patch to the real support-pack script, offline.

The patch cell raises at runtime when an anchor does not match, which is the
right behaviour -- but discovering it there costs a GPU session and a place in
the queue. The anchors are long literal excerpts of a file that ships inside
`archive.zip`, so the whole thing can be checked here in a second.

Order matters and is part of what is tested: the dual-seed anchors assume the
8-view D4 TTA patch has already been applied (one of them matches on
`det_logits[f] / _nv`, which does not exist before it), and the notebook applies
them in that order -- TTA in the inference cell, then the injected patch block.

    python test_predict_patches.py
"""

from __future__ import annotations

import ast
import json
import os
import re
import textwrap
import zipfile
from pathlib import Path

import build_predict_patches
from build_cache_notebook import VARIANTS
from build_predict_patches import PATCHES, patches_for, render_patch_cell

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "archive.zip"
BASELINE = HERE / "biohub-0-902-motion-division-calibration.ipynb"
PREDICT = "repo/scripts/predict_unet_transformer.py"
PREDICT_CELL = 9

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> bool:
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label} {detail}")
        failures.append(label)
    return bool(condition)


def pack_source() -> str:
    with zipfile.ZipFile(ARCHIVE) as archive:
        return archive.read(PREDICT).decode("utf-8")


def tta_patch() -> tuple[str, str]:
    """The `_old`/`_new` pair the baseline's inference cell applies."""
    cell = "".join(json.loads(BASELINE.read_text(encoding="utf-8"))["cells"][PREDICT_CELL]["source"])
    pair = []
    for name in ("_old", "_new"):
        match = re.search(rf'{name} = ("""|\'\'\')(.*?)\1', cell, re.S)
        if match is None:
            raise SystemExit(f"could not find {name} in the baseline inference cell")
        pair.append(ast.literal_eval(match.group(0).split("=", 1)[1].strip()))
    return pair[0], pair[1]


def test_assoc_capture_selects_top_k() -> None:
    """The top-K capture must actually pick the K best parents per target.

    The other checks here only prove the patch *lands* and the result compiles.
    This one costs a GPU cache run to get wrong, and `np.argpartition` is easy
    to get wrong along the wrong axis -- transposing it would silently record
    the K best *children per parent*, which is not the axis the 0.5 softmax
    cutoff collapses and would make the whole sidecar useless.

    The snippet is sliced out of the patch string so it cannot drift from what
    actually runs.
    """
    import numpy as np

    print("\nassoc_topk capture logic")
    patched = build_predict_patches._ASSOC_CAPTURE_PATCHED
    snippet = patched.split("            candidates = sorted(", 1)[0]
    snippet = textwrap.dedent(snippet)

    # 4 candidate parents x 3 targets. Column j's largest entries are known.
    probs = np.array([
        [0.10, 0.70, 0.05],
        [0.60, 0.10, 0.15],
        [0.20, 0.15, 0.70],
        [0.10, 0.05, 0.10],
    ])
    n_src, n_tgt = probs.shape
    rows: list[tuple[int, int, float]] = []
    env = {
        "os": os, "np": np, "probs": probs, "n_src": n_src, "n_tgt": n_tgt,
        # non-identity global ids, so an idx_src/idx_tgt mix-up shows up
        "idx_src": [100, 101, 102, 103], "idx_tgt": [200, 201, 202],
        "_assoc_rows": rows,
    }
    saved = os.environ.get("BIOHUB_ASSOC_TOPK")
    try:
        os.environ["BIOHUB_ASSOC_TOPK"] = "2"
        exec(compile(snippet, "<assoc-capture>", "exec"), env)
    finally:
        if saved is None:
            os.environ.pop("BIOHUB_ASSOC_TOPK", None)
        else:
            os.environ["BIOHUB_ASSOC_TOPK"] = saved

    check("records K rows per target", len(rows) == 2 * n_tgt, f"got {len(rows)}")

    by_target: dict[int, set[int]] = {}
    for source_id, target_id, _prob in rows:
        by_target.setdefault(target_id, set()).add(source_id)
    check(
        "target 200 gets its two best parents (101, 102)",
        by_target.get(200) == {101, 102}, f"got {by_target.get(200)}",
    )
    check(
        "target 201 gets its two best parents (100, 102)",
        by_target.get(201) == {100, 102}, f"got {by_target.get(201)}",
    )
    check(
        "target 202 gets its two best parents (102, 101)",
        by_target.get(202) == {102, 101}, f"got {by_target.get(202)}",
    )
    check(
        "probabilities are carried, not recomputed",
        any(abs(p - 0.70) < 1e-9 for _s, _t, p in rows),
    )
    # K larger than the number of parents must not raise
    rows.clear()
    env["_assoc_rows"] = rows
    saved = os.environ.get("BIOHUB_ASSOC_TOPK")
    try:
        os.environ["BIOHUB_ASSOC_TOPK"] = "99"
        exec(compile(snippet, "<assoc-capture>", "exec"), env)
    finally:
        if saved is None:
            os.environ.pop("BIOHUB_ASSOC_TOPK", None)
        else:
            os.environ["BIOHUB_ASSOC_TOPK"] = saved
    check("K > n_src is clamped, not an error", len(rows) == n_src * n_tgt,
          f"got {len(rows)}")

    # off by default
    rows.clear()
    env["_assoc_rows"] = rows
    os.environ.pop("BIOHUB_ASSOC_TOPK", None)
    exec(compile(snippet, "<assoc-capture>", "exec"), env)
    check("capture is off when BIOHUB_ASSOC_TOPK is unset", rows == [], f"got {rows}")


def main() -> int:
    if not ARCHIVE.exists():
        raise SystemExit(f"{ARCHIVE.name} not found -- it carries the script the anchors target")

    src = pack_source()
    print(f"{PREDICT}: {len(src.splitlines())} lines from {ARCHIVE.name}")

    old, new = tta_patch()
    if check("TTA anchor matches the support pack exactly once", src.count(old) == 1,
             f"-- found {src.count(old)}"):
        src = src.replace(old, new, 1)
    check("TTA patch produced the 8-view form the later anchors assume", "_nv" in src)

    tta_src = src

    # Each mechanism is tested against a *fresh* TTA-patched script. They are
    # not all applied to one file on purpose: `bidirectional` and `dual_seed`
    # rewrite the same block, which is exactly the conflict asserted below.
    for name, patch in PATCHES.items():
        src = tta_src
        for i, rep in enumerate(patch["replacements"], 1):
            count = src.count(rep["old"])
            if check(f"{name} replacement {i} matches exactly once", count == 1,
                     f"-- found {count}; anchor starts {rep['old'].splitlines()[0][:60]!r}"):
                src = src.replace(rep["old"], rep["new"], 1)
        try:
            compile(src, PREDICT, "exec")
            check(f"{name}: patched predict script compiles", True)
        except SyntaxError as exc:
            check(f"{name}: patched predict script compiles", False, f"-- {exc}")

    # Declared conflicts must be real, and real conflicts must be declared.
    for name, patch in PATCHES.items():
        for other in patch.get("conflicts", ()):
            src = tta_src
            for rep in PATCHES[name]["replacements"]:
                src = src.replace(rep["old"], rep["new"], 1)
            missed = sum(1 for rep in PATCHES[other]["replacements"] if src.count(rep["old"]) != 1)
            check(f"declared conflict {name} vs {other} is real", missed > 0,
                  "-- both applied cleanly, so the conflict declaration is stale")

    # Every variant must produce a selection that can actually be rendered.
    for variant, overrides in VARIANTS.items():
        try:
            selected = patches_for(overrides)
            render_patch_cell(selected)
            check(f"variant '{variant}' selects a renderable patch set {selected or '[]'}", True)
        except SystemExit as exc:
            check(f"variant '{variant}' selects a renderable patch set", False, f"-- {exc}")

    src = tta_src

    # Every gate a variant can set must actually be read by the patched script,
    # or the mechanism is off while the label says otherwise.
    declared = {
        name
        for patch in PATCHES.values()
        for name in (patch["env"], *patch.get("extra_env", ()))
    }
    for name in PATCHES:
        patched = tta_src
        for rep in PATCHES[name]["replacements"]:
            patched = patched.replace(rep["old"], rep["new"], 1)
        cell_source = render_patch_cell([name])
        for gate in sorted(declared & {n for n in (PATCHES[name]["env"], *PATCHES[name].get("extra_env", ()))}):
            check(f"{name}: {gate} is read by the patched script or its setup",
                  gate in patched or gate in cell_source)
        check(f"{name}: patch cell compiles", _compiles(cell_source))

    test_assoc_capture_selects_top_k()

    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all predict-patch checks passed")
    return 0


def _compiles(source: str) -> bool:
    try:
        compile(source, "<patch-cell>", "exec")
        return True
    except SyntaxError:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
