"""Copy `baselines/baseline-0933-bidir30.ipynb` and change one knob, safely.

Not a builder in the sense of `build_submission_notebook.py` -- there is no
variant table and no cell reassembly. It is a find/replace over the notebook
JSON with the one check that actually matters:

    the `os.environ[...]` line and the guard's `_EXPECTED_*` entry must both
    change, or the run aborts in the guard cell before it touches a GPU.

That guard is the notebook's own protection against shipping a config it did
not intend. Editing the environ line alone makes the run die at cell 2; editing
the guard alone makes it lie. This script refuses to write unless both moved.

    python make_0933_variant.py --set BIOHUB_BIDIRECTIONAL_EDGE_WEIGHT=0.40 \
        --out biohub-0933-bidir40.ipynb
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = HERE / "baselines" / "baseline-0933-bidir30.ipynb"


GUARD_ANCHOR = '_EXPECTED_NUMERIC = {'


def add_to_guard(cells: list[dict], key: str, value: str) -> int:
    """Insert `key` into the guard's numeric block so the run verifies it.

    The baseline only guards six knobs. Moving any other one leaves the guard
    silent about the thing we actually changed, so a variant that quietly
    reverted would still pass. Adding the entry keeps the guard honest.
    """
    hits = 0
    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell["source"])
        if GUARD_ANCHOR not in src:
            continue
        new = src.replace(
            GUARD_ANCHOR, f'{GUARD_ANCHOR}\n    "{key}": {value},', 1,
        )
        cell["source"] = new.splitlines(keepends=True)
        cell["outputs"] = []
        cell["execution_count"] = None
        hits += 1
    return hits


def sync_stale_literals(cells: list[dict], key: str, old: str, new: str,
                        apply: bool) -> list[str]:
    """Find (and optionally fix) other hardcoded copies of the old value.

    The `_EXPECTED_NUMERIC` block is not the notebook's only guard. The
    bidirectional weight has a *second* one that inlines its expected value
    twice:

        if not _bidirectional_math.isclose(_bidirectional_weight_guard, 0.30, ...)
            raise ValueError({"expected_bidirectional_weight": 0.30, ...})

    Changing only the environ line and `_EXPECTED_NUMERIC` gets you a run that
    dies at cell 5 with a ValueError -- which is what happened to
    `biohub-0933-bidir40` on 2026-08-31. Search is scoped to cells that mention
    the key, so an unrelated 0.30 elsewhere is left alone. Every hit is printed.
    """
    lit = re.compile(rf'(?<![\w.]){re.escape(old)}(?![\w.])')
    found: list[str] = []
    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell["source"])
        # `key` already carries the BIOHUB_ prefix -- do not add a second one.
        if key not in src:
            continue
        out_lines = []
        changed = False
        for line in src.splitlines(keepends=True):
            if 'os.environ["BIOHUB_' in line or f'"{key}"' in line:
                out_lines.append(line)          # already handled by apply_knob
                continue
            if lit.search(line):
                found.append(line.strip())
                if apply:
                    line = lit.sub(new, line)
                    changed = True
            out_lines.append(line)
        if changed:
            cell["source"] = "".join(out_lines).splitlines(keepends=True)
            cell["outputs"] = []
            cell["execution_count"] = None
    return found


def apply_knob(cells: list[dict], key: str, value: str) -> tuple[int, int, str]:
    """Rewrite `key` in both the environ line and the guard.

    Returns (environ hits, guard hits, the previous environ value).
    """
    env_hits = guard_hits = 0
    old_value = ""
    env_pat = re.compile(rf'(os\.environ\["{re.escape(key)}"\]\s*=\s*)([\'"])([^\'"]*)\2')
    # guard entries are `"KEY": 0.30,` (numeric) or `"KEY": "text",`
    guard_pat = re.compile(rf'(^\s*"{re.escape(key)}"\s*:\s*)([^,\n]+)(,)', re.M)

    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell["source"])
        seen = env_pat.search(src)
        if seen:
            old_value = seen.group(3)
        new, n_env = env_pat.subn(rf'\g<1>\g<2>{value}\g<2>', src)
        env_hits += n_env

        def _guard_sub(m: re.Match) -> str:
            raw = m.group(2).strip()
            # keep the literal's type: quoted stays quoted, bare number stays bare
            repl = f'"{value}"' if raw.startswith(('"', "'")) else value
            return f"{m.group(1)}{repl}{m.group(3)}"

        new, n_guard = guard_pat.subn(_guard_sub, new)
        guard_hits += n_guard

        if n_env or n_guard:
            cell["source"] = new.splitlines(keepends=True)
            cell["outputs"] = []
            cell["execution_count"] = None
    return env_hits, guard_hits, old_value


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, default=BASELINE)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--set", dest="sets", action="append", required=True,
                    metavar="KEY=VALUE", help="repeatable")
    ap.add_argument("--add-to-guard", dest="add_guard", action="append", default=[],
                    metavar="KEY",
                    help="insert KEY into the notebook's _EXPECTED_NUMERIC block "
                         "when the baseline does not already guard it")
    ap.add_argument("--sync", action="store_true",
                    help="also update other hardcoded copies of the old value in "
                         "cells that reference the key (the notebook has a second, "
                         "inline guard for at least one knob)")
    args = ap.parse_args()

    nb = json.loads(args.baseline.read_text(encoding="utf-8"))
    cells = nb["cells"]

    for item in args.sets:
        key, _, value = item.partition("=")
        key, value = key.strip(), value.strip()
        if not value:
            raise SystemExit(f"--set {item!r}: missing value")
        if key in args.add_guard:
            n = add_to_guard(cells, key, value)
            if n != 1:
                raise SystemExit(
                    f"--add-to-guard {key}: expected exactly one "
                    f"{GUARD_ANCHOR!r} block, found {n}"
                )
            print(f"{key}: inserted into the guard's numeric block")
        env_hits, guard_hits, old_value = apply_knob(cells, key, value)
        print(f"{key}: {old_value or '?'} -> {value}   "
              f"environ lines={env_hits}  guard entries={guard_hits}")
        if old_value:
            stale = sync_stale_literals(cells, key, old_value, value, args.sync)
            for line in stale:
                verb = "synced" if args.sync else "STALE"
                print(f"  {verb}: {line}")
            if stale and not args.sync:
                raise SystemExit(
                    f"{len(stale)} hardcoded copies of {old_value!r} remain in cells "
                    f"that reference {key}. The notebook has more than one guard; "
                    "leaving these makes the run die mid-flight. Re-run with --sync "
                    "to update them."
                )
        if env_hits == 0:
            raise SystemExit(
                f"{key} is not set by any os.environ line in the baseline -- "
                "setting it would be inert"
            )
        if guard_hits == 0:
            raise SystemExit(
                f"{key} is not listed in the notebook's _EXPECTED_* guard. Add it "
                "there first, or the run cannot verify what it actually used."
            )

    args.out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
