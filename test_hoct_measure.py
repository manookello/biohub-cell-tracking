"""Tests for hoct_measure.py on the synthetic two-embryo dump, with fake HOCT outputs.

HOCT is not installable here, so it is replaced by callables with known answers:
- HOCT proposing every pipeline edge: both veto modes must reproduce the base rows exactly;
- HOCT proposing nothing: mode 2 removes every edge, mode 1 keeps only division edges;
- a HOCT that raises on one film: that film is recorded as failed, the others still run;
- a tiny budget: films are skipped, not run.
The scorer is the pipeline's own (eval_division_holdout.pipeline_namespace).

    python test_hoct_measure.py
"""

from __future__ import annotations

import sys
import tempfile
from collections import Counter
from pathlib import Path

import eval_division_holdout as ev
import hoct_measure as hm
import test_eval_division_holdout as synth
import test_train_division_ranker as multi

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> bool:
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label} {detail}")
        failures.append(label)
    return bool(condition)


def veto(edges, pairs, mode):
    """The public kernel's _hv_apply_veto rule, restated for the unit test only (the notebook
    runs the sliced original, whose behaviour test_hoctmeasure_notebook.py checks)."""
    out_deg = Counter(int(e["source_id"]) for e in edges)
    kept = [e for e in edges if (int(e["source_id"]), int(e["target_id"])) in pairs or (mode == 1 and out_deg[int(e["source_id"])] >= 2)]
    return kept, {"removed": len(edges) - len(kept)}


def main() -> int:
    ns = ev.pipeline_namespace(synth.CONSTANTS)

    print("\norder")
    stems = ["44b6_a", "44b6_b", "44b6_c", "6bba_a", "6bba_b"]
    nodes = {"44b6_a": 50, "44b6_b": 10, "44b6_c": 70, "6bba_a": 20, "6bba_b": 30}
    order = hm.order_films(stems, nodes)
    check("smallest film first", order[0] == "44b6_b")
    check("every film once", sorted(order) == sorted(stems))
    check("embryos interleaved after the first", [hm.embryo(s) for s in order[1:3]] == ["44b6", "6bba"])
    check("deterministic", order == hm.order_films(stems, nodes))

    print("\nrate model")
    rate = hm.RateModel()
    rate.observe(10_000, 10.0 + 50.0)
    check("slope learned from a measured film", abs(rate.sec_per_1k - 5.0) < 1e-9 and abs(rate.predict(2000) - 20.0) < 1e-9)

    with tempfile.TemporaryDirectory() as raw:
        dump_dir = Path(raw) / "dump"
        multi.write_multi_dump(dump_dir, ns)
        dump = ev.Dump.open(dump_dir)

        def load_film(stem):
            final = dump.final(stem)
            return final["nodes_by_id"], final["edges"], dump.gt[stem], final["row"]

        score = lambda n, e, g: ev.score(ns, n, e, g)
        all_edges = lambda stem, n: {(int(e["source_id"]), int(e["target_id"])) for e in dump.final(stem)["edges"]}

        print("\nHOCT agrees with every pipeline edge")
        recs = hm.run(dump.stems, load_film, all_edges, veto, score, budget_s=1e9)
        check("all films measured", all(r["status"] == "ok" for r in recs), f"{[r['status'] for r in recs]}")
        check("base re-score equals the kernel's row", all(r["base_matches_kernel"] for r in recs))
        check("both modes equal base", all(hm.rows_match(r[f"mode{m}"], r["base"]) for r in recs for m in hm.MODES))
        summary = hm.summarize(recs, ns["aggregate_official"], n_boot=50)
        check("zero delta and zero-width CI", all(summary["groups"][g][f"mode{m}"]["delta_proxy"] == 0.0
                                                   and summary["groups"][g][f"mode{m}"]["ci95"] == [0.0, 0.0]
                                                   for g in ("44b6", "6bba", "all") for m in hm.MODES))
        check("groups cover both embryos", summary["groups"]["44b6"]["films"] == 3 and summary["groups"]["all"]["films"] == 6)
        print(hm.format_summary(summary))

        print("\nHOCT proposes nothing")
        recs = hm.run(dump.stems, load_film, lambda stem, n: set(), veto, score, budget_s=1e9)
        check("mode 2 keeps no edge", all(r["mode2"]["edge_tp"] == 0 and r["mode2"]["edge_fp"] == 0 for r in recs))
        has_div = [r for r in recs if r["base"]["div_tp"] + r["base"]["div_fp"] > 0]
        check("mode 1 keeps division edges (films with a division keep some edges)",
              bool(has_div) and all(r["mode1"]["edge_tp"] + r["mode1"]["edge_fp"] > 0 for r in has_div))
        check("node count unchanged across arms", all(r["mode1"]["t_pred"] == r["mode2"]["t_pred"] == r["base"]["t_pred"] for r in recs))

        print("\nfailures and budget")
        def flaky(stem, n):
            if stem == dump.stems[1]:
                raise RuntimeError("SCIP could not solve")
            return all_edges(stem, n)
        sunk = []
        recs = hm.run(dump.stems, load_film, flaky, veto, score, budget_s=1e9, sink=sunk.append)
        check("a failing film is recorded, not raised", recs[1]["status"] == "failed" and "SCIP" in recs[1]["error"])
        check("the other films still run", sum(r["status"] == "ok" for r in recs) == len(dump.stems) - 1)
        check("every record reaches the sink", len(sunk) == len(dump.stems))
        summary = hm.summarize(recs, ns["aggregate_official"], n_boot=20)
        check("failed films excluded from the statistics", summary["groups"]["all"]["films"] == len(dump.stems) - 1
              and summary["films"].get("failed") == 1)

        recs = hm.run(dump.stems, load_film, all_edges, veto, score, budget_s=0.0)
        check("zero budget skips every film", all(r["status"] == "skip_budget" for r in recs))
        empty = hm.summarize(recs, ns["aggregate_official"])
        check("summary of nothing does not crash", empty["groups"]["all"] == {"films": 0})

        tampered = dict(dump.final(dump.stems[0])["row"], edge_tp=-1)
        rec = hm.measure_film(dump.stems[0], *load_film(dump.stems[0])[:3], tampered, all_edges, veto, score)
        check("a base row that disagrees with the kernel is flagged", rec["base_matches_kernel"] is False)

    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all hoct_measure checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
