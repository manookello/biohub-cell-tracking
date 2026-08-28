"""Unit-test the Step 1 association wrapper out of the generated sweep notebook.

Why this exists
---------------

`test_notebooks.py` proves the sweep cell *compiles* and that no cell uses a
name bound only later. Neither says the wrapper is correct, and the wrapper is
the whole experiment: if `fill` silently drops ILP edges, or lets a target take
two parents, the sweep still runs and still prints plausible numbers -- it just
measures something other than what the row label claims. That is exactly the
failure shape that produced the 0.898 submission.

So this execs the wrapper against hand-built graphs with known answers, the
same way `test_replay_notebook.py` execs the staging cell.

The wrapper is extracted from the *generated* notebook rather than imported
from the builder, so what is tested is what will actually run on Kaggle.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "biohub-sweep-assoc.ipynb"

BEGIN = "# ---------------------------------------------------------------- association"
END = "SWEEP_CONFIGS = json.loads("

PASS = FAIL = 0


def check(label: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  PASS  {label}")
    else:
        FAIL += 1
        print(f"  FAIL  {label}" + (f"\n          {detail}" if detail else ""))


def extract_wrapper() -> str:
    if not NOTEBOOK.exists():
        raise SystemExit(
            f"missing {NOTEBOOK.name}. Build it first:\n"
            "  python build_sweep_notebook.py --sweep assoc --datasets all "
            "--variant ilp_a0_d15,ilp_div02 --out biohub-sweep-assoc.ipynb"
        )
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        source = "".join(cell.get("source", []))
        if BEGIN in source and END in source:
            block = source.split(BEGIN, 1)[1].split(END, 1)[0]
            return BEGIN + block
    raise SystemExit("could not find the association block in the sweep notebook")


def make_env(baseline_matches):
    """A module namespace with just what the wrapper closes over."""

    def baseline_motion_relink_edges(nodes_by_id, stats, learned_edge_probs=None):
        return [dict(edge) for edge in baseline_matches]

    return {
        "os": os,
        "np": np,
        "math": math,
        "VOXEL_SCALE_UM": (1.625, 0.40625, 0.40625),
        "motion_relink_edges": baseline_motion_relink_edges,
    }


def nodes(*spec):
    """spec: (node_id, t, z, y, x)"""
    return {
        nid: {"node_id": nid, "t": t, "z": float(z), "y": float(y), "x": float(x)}
        for nid, t, z, y, x in spec
    }


def relink(source_id, target_id):
    return {
        "source_id": source_id, "target_id": target_id, "edge_prob": 0.0,
        "distance_um": 1.0, "motion_distance_um": 1.0,
        "motion_relinked": 1, "motion_pass": "tight",
    }


def main() -> int:
    block = extract_wrapper()

    print(f"association wrapper  ({len(block.splitlines())} lines from {NOTEBOOK.name})\n")

    # ---------------------------------------------------------------- replace
    env = make_env([relink(1, 2)])
    exec(compile(block, "<assoc>", "exec"), env)
    fn = env["motion_relink_edges"]
    nb_nodes = nodes((1, 0, 0, 0, 0), (2, 1, 0, 0, 0))

    stats: dict[str, int] = {}
    out = fn(nb_nodes, stats, {(9, 9): 0.99})
    check(
        "replace mode returns the baseline matching untouched",
        [(e["source_id"], e["target_id"]) for e in out] == [(1, 2)],
        f"got {[(e['source_id'], e['target_id']) for e in out]}",
    )
    check("replace mode records assoc_mode_fill=0", stats.get("assoc_mode_fill") == 0)

    # ------------------------------------------------------------------- fill
    # ILP linked 1->2. The relink proposes 1->3 (a different target) and 4->5.
    # Under fill the ILP edge must survive and 4->5 is added; 1->3 must be
    # refused because ASSOC_MAX_OUT_DEGREE defaults to 1.
    env = make_env([relink(1, 3), relink(4, 5)])
    exec(compile(block, "<assoc>", "exec"), env)
    fn = env["motion_relink_edges"]
    env["ASSOC_MODE"] = "fill"
    nb_nodes = nodes(
        (1, 0, 0, 0, 0), (2, 1, 0, 0, 0), (3, 1, 0, 10, 0),
        (4, 0, 0, 20, 0), (5, 1, 0, 20, 0),
    )
    stats = {}
    out = fn(nb_nodes, stats, {(1, 2): 0.9})
    pairs = sorted((e["source_id"], e["target_id"]) for e in out)
    check("fill keeps the ILP edge", (1, 2) in pairs, f"got {pairs}")
    check("fill adds the non-conflicting relink edge", (4, 5) in pairs, f"got {pairs}")
    check(
        "fill refuses a second child at ASSOC_MAX_OUT_DEGREE=1",
        (1, 3) not in pairs, f"got {pairs}",
    )
    check("fill counts the kept ILP edge", stats.get("assoc_ilp_edges_kept") == 1,
          f"got {stats.get('assoc_ilp_edges_kept')}")
    check("fill counts the added relink edge", stats.get("assoc_relink_edges_added") == 1,
          f"got {stats.get('assoc_relink_edges_added')}")
    check("fill reports motion_relink_edges as the final total",
          stats.get("motion_relink_edges") == len(out))

    # --------------------------------------------------- fill + out-degree 2
    env = make_env([relink(1, 3)])
    exec(compile(block, "<assoc>", "exec"), env)
    fn = env["motion_relink_edges"]
    env["ASSOC_MODE"] = "fill"
    env["ASSOC_MAX_OUT_DEGREE"] = 2
    nb_nodes = nodes((1, 0, 0, 0, 0), (2, 1, 0, 0, 0), (3, 1, 0, 10, 0))
    stats = {}
    out = fn(nb_nodes, stats, {(1, 2): 0.9, (1, 3): 0.8})
    pairs = sorted((e["source_id"], e["target_id"]) for e in out)
    check(
        "out-degree 2 lets an ILP division survive",
        pairs == [(1, 2), (1, 3)], f"got {pairs}",
    )
    check("division is counted", stats.get("assoc_divisions_kept") == 1,
          f"got {stats.get('assoc_divisions_kept')}")

    # ------------------------------------------------------ in-degree stays 1
    env = make_env([])
    exec(compile(block, "<assoc>", "exec"), env)
    fn = env["motion_relink_edges"]
    env["ASSOC_MODE"] = "fill"
    env["ASSOC_MAX_OUT_DEGREE"] = 2
    nb_nodes = nodes((1, 0, 0, 0, 0), (2, 0, 0, 10, 0), (3, 1, 0, 0, 0))
    stats = {}
    out = fn(nb_nodes, stats, {(1, 3): 0.4, (2, 3): 0.95})
    pairs = [(e["source_id"], e["target_id"]) for e in out]
    check(
        "a target never takes two parents, and the better one wins",
        pairs == [(2, 3)], f"got {pairs}",
    )
    check("the losing parent is counted as dropped",
          stats.get("assoc_ilp_edges_dropped_degree") == 1,
          f"got {stats.get('assoc_ilp_edges_dropped_degree')}")

    # ------------------------------------------------------------- prob floor
    env = make_env([])
    exec(compile(block, "<assoc>", "exec"), env)
    fn = env["motion_relink_edges"]
    env["ASSOC_MODE"] = "fill"
    env["ASSOC_ILP_PROB_MIN"] = 0.5
    nb_nodes = nodes((1, 0, 0, 0, 0), (2, 1, 0, 0, 0), (3, 0, 0, 10, 0), (4, 1, 0, 10, 0))
    stats = {}
    out = fn(nb_nodes, stats, {(1, 2): 0.9, (3, 4): 0.1})
    pairs = [(e["source_id"], e["target_id"]) for e in out]
    check("ASSOC_ILP_PROB_MIN drops low-probability ILP edges",
          pairs == [(1, 2)], f"got {pairs}")

    # ------------------------------------------------------------ dangling gt
    env = make_env([])
    exec(compile(block, "<assoc>", "exec"), env)
    fn = env["motion_relink_edges"]
    env["ASSOC_MODE"] = "fill"
    nb_nodes = nodes((1, 0, 0, 0, 0), (2, 1, 0, 0, 0))
    stats = {}
    out = fn(nb_nodes, stats, {(1, 2): 0.9, (1, 77): 0.99, (88, 2): 0.99})
    pairs = [(e["source_id"], e["target_id"]) for e in out]
    check(
        "an ILP edge naming a pruned node is skipped, not crashed on",
        pairs == [(1, 2)], f"got {pairs}",
    )

    # --------------------------------------------------------- distance in um
    env = make_env([])
    exec(compile(block, "<assoc>", "exec"), env)
    fn = env["motion_relink_edges"]
    env["ASSOC_MODE"] = "fill"
    # 4 voxels in z = 4 * 1.625 = 6.5 um
    nb_nodes = nodes((1, 0, 0, 0, 0), (2, 1, 4, 0, 0))
    out = fn(nb_nodes, {}, {(1, 2): 0.9})
    check(
        "re-emitted ILP edges carry distance_um in microns, not voxels",
        abs(out[0]["distance_um"] - 6.5) < 1e-9,
        f"got {out[0]['distance_um']}",
    )

    # -------------------------------------------------- env-driven selection
    # The replay/submission notebook cannot use the sweep's globals()-rebinding
    # driver, so it selects the shipping config by setting BIOHUB_ASSOC_* in its
    # preset cell. If that wiring silently failed, the submission would ship
    # baseline behaviour under a label claiming `fill` -- so assert it directly.
    saved = {k: os.environ.get(k) for k in
             ("BIOHUB_ASSOC_MODE", "BIOHUB_ASSOC_MAX_OUT_DEGREE", "BIOHUB_ASSOC_ILP_PROB_MIN")}
    try:
        os.environ["BIOHUB_ASSOC_MODE"] = "fill"
        os.environ["BIOHUB_ASSOC_MAX_OUT_DEGREE"] = "2"
        os.environ["BIOHUB_ASSOC_ILP_PROB_MIN"] = "0.25"
        env = make_env([])
        exec(compile(block, "<assoc>", "exec"), env)
        check("BIOHUB_ASSOC_MODE is read from the environment",
              env["ASSOC_MODE"] == "fill", f"got {env['ASSOC_MODE']!r}")
        check("BIOHUB_ASSOC_MAX_OUT_DEGREE is read and int-parsed",
              env["ASSOC_MAX_OUT_DEGREE"] == 2, f"got {env['ASSOC_MAX_OUT_DEGREE']!r}")
        check("BIOHUB_ASSOC_ILP_PROB_MIN is read and float-parsed",
              abs(env["ASSOC_ILP_PROB_MIN"] - 0.25) < 1e-9,
              f"got {env['ASSOC_ILP_PROB_MIN']!r}")

        # and it must actually change behaviour end to end, not just the constant
        fn = env["motion_relink_edges"]
        nb_nodes = nodes((1, 0, 0, 0, 0), (2, 1, 0, 0, 0), (3, 1, 0, 10, 0))
        out = fn(nb_nodes, {}, {(1, 2): 0.9, (1, 3): 0.8})
        pairs = sorted((e["source_id"], e["target_id"]) for e in out)
        check("env selection reaches behaviour: division survives via env alone",
              pairs == [(1, 2), (1, 3)], f"got {pairs}")
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    # unset environment must reproduce the baseline exactly
    env = make_env([relink(1, 2)])
    exec(compile(block, "<assoc>", "exec"), env)
    check("with no BIOHUB_ASSOC_* set, defaults are baseline behaviour",
          env["ASSOC_MODE"] == "replace" and env["ASSOC_MAX_OUT_DEGREE"] == 1
          and env["ASSOC_ILP_PROB_MIN"] == 0.0)

    # ------------------------------------------------- ranker-ordered conflicts
    # The ranker's whole job is deciding which source wins a contested target.
    # With in-degree capped at 1 and two sources claiming node 3, the winner
    # must follow the ranker's evidence, NOT edge_prob -- otherwise the ranker
    # is loaded, scored, and silently ignored, which no shape check would catch.
    env = make_env([])
    exec(compile(block, "<assoc>", "exec"), env)
    fn = env["motion_relink_edges"]
    env["ASSOC_MODE"] = "fill"
    env["ASSOC_RANKER"] = True
    # Stub the scorer: source 1 has the higher edge_prob, source 2 the higher
    # ranker evidence. They disagree on purpose.
    env["ranker_edge_evidence"] = lambda nodes, edges, stats: {(1, 3): 0.10, (2, 3): 0.90}
    nb_nodes = nodes((1, 0, 0, 0, 0), (2, 0, 0, 10, 0), (3, 1, 0, 0, 0))
    stats = {}
    out = fn(nb_nodes, stats, {(1, 3): 0.95, (2, 3): 0.20})
    pairs = [(e["source_id"], e["target_id"]) for e in out]
    check(
        "the ranker decides a contested target, overriding edge_prob",
        pairs == [(2, 3)],
        f"got {pairs} -- expected [(2, 3)]; [(1, 3)] means the evidence was ignored",
    )
    check("ranker pair count is recorded", stats.get("assoc_ranker_pairs_used") == 2,
          f"got {stats.get('assoc_ranker_pairs_used')}")

    # and with the ranker off, edge_prob must decide exactly as before
    env = make_env([])
    exec(compile(block, "<assoc>", "exec"), env)
    fn = env["motion_relink_edges"]
    env["ASSOC_MODE"] = "fill"
    env["ASSOC_RANKER"] = False
    env["ranker_edge_evidence"] = lambda nodes, edges, stats: {(1, 3): 0.10, (2, 3): 0.90}
    stats = {}
    out = fn(nb_nodes, stats, {(1, 3): 0.95, (2, 3): 0.20})
    pairs = [(e["source_id"], e["target_id"]) for e in out]
    check(
        "with the ranker off, edge_prob still decides (no silent behaviour change)",
        pairs == [(1, 3)], f"got {pairs}",
    )
    check("no ranker pairs are used when it is off",
          stats.get("assoc_ranker_pairs_used") == 0,
          f"got {stats.get('assoc_ranker_pairs_used')}")

    print(f"\n{PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
