"""Measure the HOCT consensus veto on the 0.947 pipeline's own final graphs.

The public kernel `sjlee101/biohub-lf-hoctveto-div-b` applies the veto to the test
films only; its +0.004 figure comes from a separate offline study. Here it is
measured on the `biohub-divdump` output: for each of the 102 competition films,
the final graph the pinned 0.947 pipeline produced and the GT it was scored on.

Per film:
    base   the final graph re-scored with the pipeline's own scorer; it must equal the
           row the kernel recorded, or the film's numbers are not trusted
    mode1  edges HOCT does not propose are dropped; both edges of a division are kept
    mode2  as mode1, but division edges are vetoed too (what the public kernel submits)

Nodes never change, so the node-count penalty is identical across the three arms.

Everything here is pure: HOCT, the scorer and the veto rule are passed in as callables,
so the loop, the budget and the statistics are tested locally without HOCT installed.
"""

from __future__ import annotations

import math
import random
import time
import traceback
from collections import Counter

import numpy as np

EMBRYOS = ("44b6", "6bba")
MODES = (1, 2)
ROW_KEYS_EXACT = ("edge_tp", "edge_fp", "edge_fn", "t_pred", "div_tp", "div_fp", "div_fn", "weight")
SUMMARY_KEYS = ("proxy_score", "adjusted_edge_jaccard", "division_jaccard", "div_tp", "div_fp", "div_fn")


def embryo(stem: str) -> str:
    return stem.split("_", 1)[0]


def order_films(stems: list[str], nodes: dict[str, int], seed: int = 20260915) -> list[str]:
    """Smallest film first (a cheap timing check), then the embryos interleaved in a seeded
    shuffle, so a run cut short by its budget still covers both embryos evenly."""
    if not stems:
        return []
    first = min(stems, key=lambda s: (nodes[s], s))
    rng = random.Random(seed)
    per = {}
    for e in sorted({embryo(s) for s in stems}):
        films = sorted(s for s in stems if embryo(s) == e and s != first)
        rng.shuffle(films)
        per[e] = films
    out = [first]
    for i in range(max((len(v) for v in per.values()), default=0)):
        for e in sorted(per):
            if i < len(per[e]):
                out.append(per[e][i])
    return out


class RateModel:
    """Predicted HOCT seconds for a film: fixed + slope * nodes/1000. Starts at the public
    kernel's T4 fit and is replaced by the median of what this machine actually measures."""

    def __init__(self, sec_per_1k: float = 9.0, fixed_s: float = 10.0):
        self.sec_per_1k, self.fixed_s = sec_per_1k, fixed_s
        self.samples: list[float] = []

    def predict(self, n_nodes: int) -> float:
        return self.fixed_s + self.sec_per_1k * n_nodes / 1000.0

    def observe(self, n_nodes: int, seconds: float) -> None:
        if n_nodes > 0:
            self.samples.append(max(0.0, seconds - self.fixed_s) * 1000.0 / n_nodes)
            self.sec_per_1k = float(np.median(self.samples))


def rows_match(a: dict, b: dict) -> bool:
    return all(a.get(k) == b.get(k) for k in ROW_KEYS_EXACT)


def measure_film(stem: str, nodes: dict, edges: list, gt, kernel_row: dict, hoct_pairs, veto_fn, score_fn,
                 clock=time.time) -> dict:
    """One film, all three arms. Raises on failure; `run` records it."""
    rec: dict = {"stem": stem, "embryo": embryo(stem), "nodes": len(nodes), "edges": len(edges)}
    base = score_fn(nodes, edges, gt)
    rec["base"] = base
    rec["base_matches_kernel"] = rows_match(base, kernel_row)
    t0 = clock()
    pairs = hoct_pairs(stem, nodes)
    rec["hoct_seconds"] = round(clock() - t0, 2)
    pipeline_pairs = {(int(e["source_id"]), int(e["target_id"])) for e in edges}
    rec["hoct_proposed"] = len(pairs)
    rec["agree"] = len(pipeline_pairs & set(pairs))
    for mode in MODES:
        kept, counters = veto_fn(edges, pairs, mode)
        rec[f"mode{mode}"] = score_fn(nodes, kept, gt)
        rec[f"veto{mode}"] = dict(counters)
    return rec


def run(stems: list[str], load_film, hoct_pairs, veto_fn, score_fn, budget_s: float, sink=None,
        clock=time.time, rate: RateModel | None = None) -> list[dict]:
    """Measure films in order until the budget would be exceeded. Never raises.

    load_film(stem) -> (nodes_by_id, edges, gt_entry, kernel_row)."""
    rate = rate or RateModel()
    started = clock()
    records = []
    for stem in stems:
        rec: dict = {"stem": stem, "embryo": embryo(stem)}
        try:
            nodes, edges, gt, kernel_row = load_film(stem)
            rec["nodes"] = len(nodes)
            predicted = rate.predict(len(nodes))
            elapsed = clock() - started
            if elapsed + predicted > budget_s:
                rec.update(status="skip_budget", predicted_s=round(predicted, 1), elapsed_s=round(elapsed, 1))
            else:
                rec = measure_film(stem, nodes, edges, gt, kernel_row, hoct_pairs, veto_fn, score_fn, clock)
                rate.observe(rec["nodes"], rec["hoct_seconds"])
                rec.update(status="ok", predicted_s=round(predicted, 1))
        except Exception as exc:  # one film never stops the run
            rec.update(status="failed", error=f"{type(exc).__name__}: {str(exc)[:300]}",
                       traceback=traceback.format_exc()[-2000:])
        rec["elapsed_s"] = round(clock() - started, 1)
        records.append(rec)
        if sink is not None:
            sink(rec)
    return records


def _pick(summary: dict) -> dict:
    return {k: summary[k] for k in SUMMARY_KEYS if k in summary}


def summarize(records: list[dict], aggregate_fn, n_boot: int = 2000, seed: int = 7) -> dict:
    """Per embryo and overall: aggregate arms, the proxy delta of each veto mode, and a paired
    bootstrap over films (resampling films, re-aggregating both arms on the same draw)."""
    trusted = [r for r in records if r.get("status") == "ok" and r.get("base_matches_kernel")]
    out = {
        "films": Counter(r.get("status") for r in records),
        "base_mismatch": sorted(r["stem"] for r in records if r.get("status") == "ok" and not r.get("base_matches_kernel")),
        "groups": {},
    }
    out["films"] = dict(out["films"])
    rng = np.random.default_rng(seed)
    groups = {e: [r for r in trusted if r["embryo"] == e] for e in sorted({r["embryo"] for r in trusted})}
    groups["all"] = trusted
    for name, recs in groups.items():
        if not recs:
            out["groups"][name] = {"films": 0}
            continue
        base_rows = [r["base"] for r in recs]
        g = {"films": len(recs), "nodes": int(sum(r["nodes"] for r in recs)),
             "hoct_seconds": round(sum(r["hoct_seconds"] for r in recs), 1),
             "base": _pick(aggregate_fn(base_rows))}
        draws = [rng.integers(0, len(recs), len(recs)) for _ in range(n_boot)] if len(recs) > 1 else []
        for mode in MODES:
            rows = [r[f"mode{mode}"] for r in recs]
            arm = _pick(aggregate_fn(rows))
            delta = arm["proxy_score"] - g["base"]["proxy_score"]
            boot = [aggregate_fn([rows[i] for i in d])["proxy_score"] - aggregate_fn([base_rows[i] for i in d])["proxy_score"]
                    for d in draws]
            g[f"mode{mode}"] = {
                **arm, "delta_proxy": delta,
                "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))] if boot else None,
                "p_positive": float(np.mean(np.asarray(boot) > 0)) if boot else None,
                "films_better": sum(1 for r in recs if r[f"mode{mode}"]["adjusted_edge_jaccard"] > r["base"]["adjusted_edge_jaccard"]),
                "films_worse": sum(1 for r in recs if r[f"mode{mode}"]["adjusted_edge_jaccard"] < r["base"]["adjusted_edge_jaccard"]),
                "edges_removed": int(sum(r[f"veto{mode}"].get("removed", 0) for r in recs)),
            }
        out["groups"][name] = g
    return out


def format_summary(summary: dict) -> str:
    lines = [f"films: {summary['films']}  base-row mismatches: {len(summary['base_mismatch'])}"]
    for name, g in summary["groups"].items():
        if not g.get("films"):
            lines.append(f"{name:5s} no trusted films")
            continue
        b = g["base"]
        lines.append(f"{name:5s} films={g['films']:3d} base proxy={b['proxy_score']:.5f} tp/fp/fn={b['div_tp']}/{b['div_fp']}/{b['div_fn']}")
        for mode in MODES:
            m = g[f"mode{mode}"]
            ci = "n/a" if m["ci95"] is None else f"[{m['ci95'][0]:+.5f}, {m['ci95'][1]:+.5f}]"
            lines.append(f"      mode{mode} proxy={m['proxy_score']:.5f} delta={m['delta_proxy']:+.5f} ci95={ci} "
                         f"tp/fp/fn={m['div_tp']}/{m['div_fp']}/{m['div_fn']} films +/-={m['films_better']}/{m['films_worse']} "
                         f"removed={m['edges_removed']}")
    return "\n".join(lines)


def is_finite_row(row: dict) -> bool:
    return all(isinstance(row.get(k), (int, float)) and math.isfinite(row[k]) for k in SUMMARY_KEYS if k in row)
