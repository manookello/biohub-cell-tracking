"""Pair a gate run's per-film validator rows with the stock 0.953's rows (cap2) on the same films.

Both files are the 0.953 validator's validator_results.csv (official metric per film). The
aggregate is the notebook's aggregate_official (edge-weighted adjusted Jaccard + 0.1 * pooled
division Jaccard); the delta is bootstrapped over films.

    python analyze_gate_pairs.py --stock kaggle_out/cap2_a/cap2/validator_results.csv kaggle_out/cap2_b/cap2/validator_results.csv \
        --arm v1=kaggle_out/coordgate-coordhead-v1/coordgate/validator_results.csv --arm v2c=...
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from analyze_unetgate import aggregate


def rows(paths: list[Path]) -> dict[str, dict]:
    out = {}
    for p in paths:
        for r in csv.DictReader(p.open()):
            if r.get("config", "base") == "base":
                out[r["stem"]] = r
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stock", type=Path, nargs="+", required=True)
    parser.add_argument("--arm", action="append", required=True, metavar="NAME=CSV")
    parser.add_argument("--boot", type=int, default=5000)
    args = parser.parse_args(argv)
    stock = rows(args.stock)
    rng = np.random.default_rng(20260926)
    for spec in args.arm:
        name, path = spec.split("=", 1)
        arm = rows([Path(path)])
        stems = sorted(set(arm) & set(stock))
        for label, subset in (("all", stems), *((e, [s for s in stems if s.startswith(e)]) for e in ("6bba", "44b6"))):
            if not subset:
                continue
            a, b = [arm[s] for s in subset], [stock[s] for s in subset]
            deltas = []
            for _ in range(args.boot):
                idx = rng.integers(0, len(subset), len(subset))
                deltas.append(aggregate([a[i] for i in idx]) - aggregate([b[i] for i in idx]))
            lo, hi = np.percentile(deltas, [2.5, 97.5])
            per = [float(x["adjusted_edge_jaccard"]) - float(y["adjusted_edge_jaccard"]) for x, y in zip(a, b)]
            tp = lambda rs: tuple(sum(int(float(r[k])) for r in rs) for k in ("div_tp", "div_fp", "div_fn"))
            print(f"{name:<6} {label:<5} n={len(subset):>2}  stock {aggregate(b):.5f}  arm {aggregate(a):.5f}  "
                  f"delta {aggregate(a) - aggregate(b):+.5f} [{lo:+.5f}, {hi:+.5f}]  films +{sum(d > 0 for d in per)}/"
                  f"-{sum(d < 0 for d in per)}  div stock {tp(b)} arm {tp(a)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
