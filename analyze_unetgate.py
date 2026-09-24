"""Read a biohub-unetgate output and decide gate G-C.

The kernel scores every arm on the same films, so arms are compared PAIRED: a
bootstrap resamples films (not rows) and recomputes the official aggregate for both
arms on each resample. The aggregate is the notebook's `aggregate_official`:

    proxy = sum(adj_i * w_i) / sum(w_i) + 0.1 * divJ(pooled tp, fp, fn),  w_i = edge tp+fp+fn

G-C passes when zebrahub_frozen beats control on BOTH sets with a 95% interval above 0.

    python analyze_unetgate.py kaggle_out/unetgate/gate

With the calibration run added (its re-run of `base` becomes `base#1`, the anchor):

    python analyze_unetgate.py kaggle_out/unetgate/gate kaggle_out/unetgate_calib/gate \
        --pair base#1:base --pair base_t880:base --pair zebrahub_frozen:base_t880
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

DIVISION_WEIGHT = 0.1
PAIRS = [("zebrahub_frozen", "control"), ("zebrahub_frozen", "base"), ("control", "base")]


def load(gate_dirs: list[Path]) -> dict[tuple[str, str], dict[str, dict]]:
    """{(set, arm): {stem: row}} over one or more runs. Films are the same crops and films in
    every run, so arms pair across runs. An arm name a later run repeats (e.g. calib's
    re-run of `base`) is kept apart as `name#<run index>`: it is a reproducibility check."""
    out: dict[tuple[str, str], dict[str, dict]] = {}
    for index, gate_dir in enumerate(gate_dirs):
        run: dict[tuple[str, str], dict[str, dict]] = {}
        with (gate_dir / "rows.csv").open() as handle:
            for row in csv.DictReader(handle):
                run.setdefault((row["set"], row["arm"]), {})[row["stem"]] = row
        for (set_name, arm), rows in run.items():
            key = (set_name, arm if (set_name, arm) not in out else f"{arm}#{index}")
            out[key] = rows
    return out


def aggregate(rows: list[dict]) -> float:
    w = np.array([float(r["weight"]) for r in rows])
    adj = np.array([float(r["adjusted_edge_jaccard"]) for r in rows])
    tp, fp, fn = (sum(int(float(r[k])) for r in rows) for k in ("div_tp", "div_fp", "div_fn"))
    div_j = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return float((adj * w).sum() / (w.sum() or 1.0)) + DIVISION_WEIGHT * div_j


def paired(a: dict[str, dict], b: dict[str, dict], n_boot: int, seed: int) -> dict:
    stems = sorted(set(a) & set(b))
    if set(a) != set(b):
        raise SystemExit(f"arms were scored on different films: {sorted(set(a) ^ set(b))[:5]}")
    ra, rb = [a[s] for s in stems], [b[s] for s in stems]
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(stems), len(stems))
        deltas.append(aggregate([ra[i] for i in idx]) - aggregate([rb[i] for i in idx]))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    per_film = [float(a[s]["adjusted_edge_jaccard"]) - float(b[s]["adjusted_edge_jaccard"]) for s in stems]
    return {"delta": aggregate(ra) - aggregate(rb), "lo": float(lo), "hi": float(hi), "n": len(stems),
            "better": sum(d > 0 for d in per_film), "worse": sum(d < 0 for d in per_film)}


def t_ratio(rows: dict[str, dict]) -> float:
    return sum(float(r["t_pred"]) for r in rows.values()) / sum(float(r["t_true"]) for r in rows.values())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("gate_dirs", type=Path, nargs="+", help="one or more unetgate `gate/` directories")
    parser.add_argument("--pair", action="append", default=[], metavar="A:B",
                        help="extra arm pair to compare (A - B); repeatable")
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260924)
    args = parser.parse_args(argv)
    data = load(args.gate_dirs)
    sets = sorted({s for s, _ in data})
    pairs = [*PAIRS, *(tuple(p.split(":", 1)) for p in args.pair)]

    print(f"{'set':<6} {'arm':<18} {'proxy':>8} {'T_pred/T_true':>13} {'films':>5}")
    for (set_name, arm), rows in sorted(data.items()):
        print(f"{set_name:<6} {arm:<18} {aggregate(list(rows.values())):>8.5f} {t_ratio(rows):>13.3f} {len(rows):>5}")

    print(f"\n{'set':<6} {'pair':<36} {'delta':>9} {'95% CI':>22} {'films +/-':>10}")
    verdict = {}
    for set_name in sets:
        for a, b in pairs:
            if (set_name, a) not in data or (set_name, b) not in data:
                continue
            r = paired(data[(set_name, a)], data[(set_name, b)], args.boot, args.seed)
            print(f"{set_name:<6} {a + ' - ' + b:<36} {r['delta']:>+9.5f} "
                  f"[{r['lo']:>+9.5f}, {r['hi']:>+9.5f}] {r['better']:>4}/{r['worse']:<4}")
            if (a, b) == ("zebrahub_frozen", "control"):
                verdict[set_name] = r["lo"] > 0

    needed = {"44b6", "zs05"}
    if set(verdict) != needed:
        print(f"\nG-C: UNDECIDED -- frozen vs control missing on {sorted(needed - set(verdict))}")
        return 2
    passed = all(verdict.values())
    print(f"\nG-C: {'PASS' if passed else 'FAIL'} -- frozen > control with CI above 0 on "
          f"{[s for s, ok in verdict.items() if ok] or 'no set'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
