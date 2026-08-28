"""Structural checks that apply to every generated notebook.

`test_v2_notebook.py` unit-tests one stage's behaviour. This file covers the
class of bug that is invisible on a laptop but fatal on Kaggle: a notebook that
looks fine, pushes fine, queues for hours, and then dies -- or worse, quietly
measures the wrong thing.

Two checks earn their keep:

1. **Every code cell compiles.** Cheap, and the builders assemble cells by
   string concatenation.
2. **Name resolution respects cell order.** A notebook is executed top to
   bottom, so a cell may only use names bound by an *earlier* cell. The
   validation harness already hit this: its probe cell is inserted at index 9
   but ``VOXEL_SCALE_UM`` is not defined until the filter cell at index 13, so
   the probe had to import the scale from the pack instead of reaching forward.
   Nothing about that failure is visible until the cell runs on Kaggle.

   Bindings are deliberately over-approximated -- anything assigned anywhere in
   a cell, including inside a function body, counts as bound by that cell. That
   direction of error yields false negatives, never false positives, which is
   what a lint that gates a push should do.

    python test_notebooks.py                  # every generated notebook
    python test_notebooks.py path/to/nb.ipynb
"""

from __future__ import annotations

import ast
import base64
import builtins
import hashlib
import json
import re
import sys
from pathlib import Path

import notebook_src
import validation_sets

HERE = Path(__file__).resolve().parent

# Generated notebook -> the builder that emits it, named in the failure message
# so the fix goes to the source rather than the artifact.
GENERATED = {
    "biohub-validation-harness.ipynb": "build_validation_notebook.py",
    "biohub-v2-division-recall.ipynb": "build_v2_notebook.py",
    "biohub-gt-census.ipynb": "build_census_notebook.py",
    "biohub-predict-cache.ipynb": "build_cache_notebook.py",
    "biohub-sweep.ipynb": "build_sweep_notebook.py",
}

# Kaggle injects these into a notebook's namespace, and IPython supplies the
# last two; a static reader cannot see any of them being bound.
NOTEBOOK_BUILTINS = {"get_ipython", "display", "In", "Out", "exit", "quit", "_"}

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> bool:
    """Record a check and return its result, so callers can stop on a failure
    whose follow-up checks would only produce noise."""
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label} {detail}")
        failures.append(label)
    return bool(condition)


def load_cells(path: Path) -> list[str]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


# --------------------------------------------------------------------------
# Binding / usage extraction.
# --------------------------------------------------------------------------

def _target_names(node: ast.AST) -> set[str]:
    """Names bound by an assignment target, unpacking tuples and lists."""
    names: set[str] = set()
    if isinstance(node, ast.Name):
        names.add(node.id)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for element in node.elts:
            names |= _target_names(element)
    elif isinstance(node, ast.Starred):
        names |= _target_names(node.value)
    # Attribute and Subscript targets (a.b = ..., a[0] = ...) bind nothing new.
    return names


def bound_names(tree: ast.AST) -> set[str]:
    """Every name a cell could bind, function bodies included.

    Over-approximating on purpose -- see the module docstring.
    """
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            args = getattr(node, "args", None)
            if args is not None:
                for arg in (
                    *args.posonlyargs, *args.args, *args.kwonlyargs,
                    args.vararg, args.kwarg,
                ):
                    if arg is not None:
                        names.add(arg.arg)
        elif isinstance(node, ast.Lambda):
            a = node.args
            for arg in (*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg):
                if arg is not None:
                    names.add(arg.arg)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                names |= _target_names(target)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            names |= _target_names(node.target)
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            names |= _target_names(node.target)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    names |= _target_names(item.optional_vars)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            names.update(node.names)
        elif isinstance(node, ast.NamedExpr):
            names |= _target_names(node.target)
        elif isinstance(node, ast.MatchAs) and node.name:
            names.add(node.name)
    return names


def used_names(tree: ast.AST) -> set[str]:
    return {
        node.id for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }


def test_cells(path: Path) -> None:
    sources = load_cells(path)
    builder = GENERATED.get(path.name, "?")
    print(f"\n{path.name}  ({len(sources)} code cells, from {builder})")

    trees: list[ast.AST] = []
    for i, src in enumerate(sources):
        try:
            trees.append(ast.parse(src))
        except SyntaxError as exc:
            check(f"{path.name} cell {i} parses", False, f"{exc} -- fix {builder}")
            trees.append(ast.parse(""))
    check(f"{path.name}: all {len(sources)} cells compile", len(failures) == 0)

    available = set(dir(builtins)) | NOTEBOOK_BUILTINS
    unresolved: list[tuple[int, list[str]]] = []
    for i, tree in enumerate(trees):
        this_cell = bound_names(tree)
        missing = sorted(used_names(tree) - available - this_cell)
        if missing:
            unresolved.append((i, missing))
        available |= this_cell

    check(
        f"{path.name}: every name is bound by an earlier cell",
        not unresolved,
        "".join(f"\n          cell {i} uses {names}" for i, names in unresolved)
        + (f"\n          (a cell cannot reach forward -- fix {builder})" if unresolved else ""),
    )


# --------------------------------------------------------------------------
# Harness-specific: prove it will score the videos we think it will.
# --------------------------------------------------------------------------

def test_validation_harness(path: Path) -> None:
    """The harness's whole value is that its number predicts the LB.

    That only holds if it scores the four `test/` stems. The previous run
    scored four `44b6` videos instead -- ~6% of the leaderboard weight and zero
    divisions -- because BIOHUB_VAL_DATASETS defaulted to empty and the code
    fell back to BIOHUB_SLICE=":4".
    """
    print(f"\n{path.name}: validation set wiring")
    sources = load_cells(path)
    preset = next(s for s in sources if "BIOHUB_VAL_DATASETS" in s)

    check("no unsubstituted token", "__VAL_DATASETS__" not in preset)

    line = next(
        l for l in preset.splitlines()
        if l.strip().startswith('os.environ["BIOHUB_VAL_DATASETS"]')
    )
    listed = [s.strip() for s in line.split('"')[3].split(",") if s.strip()]
    check(
        f"scores the 4 public-LB stems (got {len(listed)})",
        set(listed) == set(validation_sets.TIER_A),
        f"\n          got      {sorted(listed)}"
        f"\n          expected {sorted(validation_sets.TIER_A)}",
    )

    # With datasets named, the slice must resolve empty or the predict cell
    # raises SystemExit -- belt and braces, since both are set in the same cell.
    check(
        "slice defaults off when datasets are named",
        '_default_slice = "" if os.environ["BIOHUB_VAL_DATASETS"].strip() else ":4"' in preset,
    )
    check(
        "named set is enforced against the directory listing",
        any("BIOHUB_VAL_DATASETS names videos not in" in s for s in sources),
    )


def test_scoring_helpers_agree(paths: list[Path]) -> None:
    """The harness and the sweep must score identically.

    Both rebuild the pipeline's dict-graph as a tracksdata graph before calling
    `evaluate`. The sweep takes that code from `notebook_src.SCORING_HELPERS`;
    the harness still carries its own copy inline. If the two ever diverge, the
    harness and the sweep would report different numbers for the same
    configuration and there would be no way to tell which one was lying.
    """
    print("\nscoring helpers are identical across notebooks")
    body = notebook_src.SCORING_HELPERS.strip("\n")
    # Compare on non-blank stripped lines: the two are spliced at different
    # indent-neutral positions, so incidental whitespace is not drift.
    wanted = [l.rstrip() for l in body.splitlines() if l.strip()]

    for path in paths:
        if path.name not in (
            "biohub-validation-harness.ipynb", "biohub-sweep.ipynb",
        ) or not path.exists():
            continue
        text = "\n".join(load_cells(path))
        missing = [l for l in wanted if l not in text]
        check(
            f"{path.name} carries the shared scoring helpers",
            not missing,
            f"\n          {len(missing)} line(s) differ, first: {missing[0]!r}"
            "\n          (reconcile with notebook_src.SCORING_HELPERS)" if missing else "",
        )


def test_assoc_wrapper_agrees(paths: list[Path]) -> None:
    """The notebook that submits must carry the wrapper the sweep measured.

    The sweep appends `notebook_src.ASSOC_WRAPPER` after the baseline helpers;
    the replay splices the same text into the middle of the filter cell,
    because that cell both defines the helpers and runs the pipeline. Two
    different insertion mechanisms, one source string -- if they ever drift,
    the submission would ship linking behaviour that was never scored, under a
    label claiming it was. That is the same failure shape as the 0.898 run.

    Also asserts the replay actually *selects* a mode: a spliced wrapper that
    nothing switches on is baseline behaviour wearing a 'fill' filename.
    """
    print("\nassociation wrapper is identical across notebooks")
    body = notebook_src.ASSOC_WRAPPER.strip("\n")
    wanted = [l.rstrip() for l in body.splitlines() if l.strip()]

    seen = 0
    for path in paths:
        if not path.exists():
            continue
        name = path.name
        if not name.startswith(("biohub-sweep", "biohub-replay", "biohub-submit")):
            continue
        text = "\n".join(load_cells(path))
        if "_baseline_motion_relink_edges" not in text:
            continue  # a replay built before the wrapper existed
        seen += 1
        missing = [l for l in wanted if l not in text]
        check(
            f"{name} carries the shared association wrapper",
            not missing,
            f"\n          {len(missing)} line(s) differ, first: {missing[0]!r}"
            "\n          (reconcile with notebook_src.ASSOC_WRAPPER)" if missing else "",
        )
        if name.startswith(("biohub-replay", "biohub-submit")):
            check(
                f"{name} selects an association mode explicitly",
                'os.environ["BIOHUB_ASSOC_MODE"]' in text,
                "\n          the wrapper is spliced in but nothing sets "
                "BIOHUB_ASSOC_MODE, so it would run baseline linking",
            )
            # The wrapper shadows by name, so it must come after the definition
            # it shadows and before the driver that calls it.
            wrap = text.index("_baseline_motion_relink_edges")
            base = text.index("def motion_relink_edges(")
            drive = text.index("DEEPCENTER_VETO_DETECTOR = load_deepcenter_veto_detector()")
            check(
                f"{name} splices the wrapper between the helpers and the driver",
                base < wrap < drive,
                f"\n          baseline@{base} wrapper@{wrap} driver@{drive}",
            )
    if seen == 0:
        check("at least one notebook carries the association wrapper", False,
              "\n          no built sweep or replay notebook contains it")


def test_official_metric(path: Path) -> None:
    """The sweep must carry BOTH of the host's post-patch metric files, intact.

    `archive.zip` ships the pre-patch copies the host replaced mid-competition.
    Scoring against them made tier A read 0.8800 for a submission the
    leaderboard scored 0.9010.

    Both files changed, and only one looks changed. `division_metrics.py` is an
    obvious rewrite. `metrics.py` keeps the same public API, the same
    constants, and the same 13 function names -- 12 of 13 bodies are identical
    once docstrings are stripped. The lone difference is
    `_evaluate_matched_graph`, the function that counts edge TP/FP/FN. Patching
    only the division file is a silent no-op on the score, which is exactly the
    mistake this test exists to prevent.
    """
    print("\nofficial metric is vendored into the sweep")
    text = "\n".join(load_cells(path))

    payload_json = re.search(
        r"_metric_payloads = json\.loads\(r\"\"\"(.*?)\"\"\"\)", text, re.S
    )
    if not check("notebook carries a metric payload block", payload_json is not None):
        return
    payloads = {p["name"]: p for p in json.loads(payload_json.group(1))}

    expected = {"metrics.py", "division_metrics.py"}
    if not check(
        "both metric files are embedded",
        set(payloads) == expected,
        f"\n          embedded: {sorted(payloads)}; expected: {sorted(expected)}",
    ):
        return

    # The behaviours the patch introduced, per file. Text markers rather than
    # symbols, because the edge-side changes live inside one function body.
    markers = {
        "metrics.py": ("_is_merge_dup", "_out_rank", "_target_t", "ADJUSTMENT_ALPHA"),
        "division_metrics.py": (
            "DivisionScores", "_branch_component_evidence", "_gt_weak_component_ids",
        ),
    }

    for name in sorted(expected):
        vendor = HERE / f"official_{name}"
        if not check(f"official_{name} is present on disk", vendor.exists()):
            continue

        raw = vendor.read_bytes()
        embedded = base64.b64decode(payloads[name]["b64"])
        check(
            f"{name}: payload matches the vendor file byte for byte",
            embedded == raw,
            f"\n          {len(embedded):,} bytes embedded vs {len(raw):,} on disk",
        )
        check(
            f"{name}: embedded sha256 matches the payload",
            payloads[name]["sha"] == hashlib.sha256(embedded).hexdigest(),
        )

        source = embedded.decode("utf-8")
        absent = sorted(m for m in markers[name] if m not in source)
        check(
            f"{name}: carries the post-patch behaviour",
            not absent,
            f"\n          markers absent: {absent} -- this looks like the pack's copy",
        )
        stale = sorted(
            m for m in ("_weakly_connected_components", "_has_stage_coverage")
            if m in source
        )
        check(
            f"{name}: is not the pre-patch copy",
            not stale,
            f"\n          pre-patch internals present: {stale}",
        )

    # The runtime check may only name symbols the official division source
    # actually defines, or the kernel dies 40 CPU-minutes in.
    tree = ast.parse(payloads["division_metrics.py"]["b64"] and
                     base64.b64decode(payloads["division_metrics.py"]["b64"]).decode("utf-8"))
    defined = {
        n.name for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    } | bound_names(tree)

    required = re.search(r"_dm_missing = sorted\((.*?)if not hasattr", text, re.S)
    if check("runtime verify block is present", required is not None):
        names = set(re.findall(r'"(\w+)"', required.group(1)))
        missing = sorted(n for n in names if n not in defined)
        check(
            f"all {len(names)} probed symbols exist in the official source",
            not missing,
            f"\n          absent: {missing}",
        )


def main() -> int:
    args = sys.argv[1:]
    paths = [Path(a) for a in args] if args else [
        HERE / name for name in GENERATED if (HERE / name).exists()
    ]
    if not paths:
        print("no generated notebooks found -- run the build_*.py scripts first")
        return 1

    for path in paths:
        if not path.exists():
            check(f"{path} exists", False)
            continue
        test_cells(path)
        if path.name == "biohub-validation-harness.ipynb":
            test_validation_harness(path)
        if path.name == "biohub-sweep.ipynb":
            test_official_metric(path)

    test_scoring_helpers_agree(paths)
    # Widened beyond GENERATED on purpose: replay and submit notebooks are named
    # after the variant they ship, so they cannot be enumerated in a fixed
    # registry, and they are precisely the ones whose drift would reach the
    # leaderboard.
    test_assoc_wrapper_agrees(sorted(
        set(paths)
        | set(HERE.glob("biohub-replay-*.ipynb"))
        | set(HERE.glob("biohub-submit-*.ipynb"))
    ))

    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all structural checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
