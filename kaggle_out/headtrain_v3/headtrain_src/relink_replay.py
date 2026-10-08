"""Offline replay of the 0.953's association stage, lifted verbatim from the pinned notebook.

`motion_relink_edges` (and `_position_um`) come from cell 5 of
baselines/baseline-0953-v1284.ipynb and `match_nodes_bipartite` from its validator cell,
executed here unchanged. The relink cost is

    motion + FLOW_RAW_COST * raw - LEARNED_BONUS * prob(source, target)

where `prob` is looked up in the `learned_edge_probs` dict. In the stock pipeline that dict
holds only the edges the ILP kept, so every alternative a Hungarian pass weighs has
prob = 0. An association head that fills the dict for every candidate pair changes the
relink with no change to its code -- which is what this module lets us measure offline.

    ns = load(constants)                     # constants: CAP2_INDEX["constants"] from a cap2 run
    edges = replay(ns, call)                 # call: one entry of graphs/<stem>.pkl.gz["relink_calls"]
    gate(ns, calls) -> mismatches            # replay with the captured probs must equal the capture

Association errors are counted with the official scorer's rule (official_metrics.py):
a predicted edge is scored when its source matches a GT node with a GT child
(`out_valid`) or its target matches one with a GT parent (`in_valid`); it is a TP when
the matched pair is a GT edge.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "baselines" / "baseline-0953-v1284.ipynb"


def _code_cells() -> list[str]:
    return ["".join(c["source"]) for c in json.loads(BASE.read_text(encoding="utf-8"))["cells"]
            if c["cell_type"] == "code"]


def _slice(source: str, start: str, end: str) -> str:
    if source.count(start) != 1:
        raise RuntimeError(f"expected one {start!r} in the pinned notebook")
    i = source.index(start)
    return source[i:source.index(end, i)]


def notebook_constants() -> dict:
    """The constants the pinned notebook resolves: its cell-0 BIOHUB_* environment applied to
    the module-level definitions. A cap2 run records the runtime values; prefer those."""
    code = _code_cells()
    env = dict(re.findall(r'os\.environ\["(BIOHUB_\w+)"\]\s*=\s*"([^"]*)"', code[0]))
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        ns: dict = {"os": os}
        for line in "\n".join(code).splitlines():
            if re.match(r"(MOTION_RELINK_\w+|OUTPUT_MOTION_RELINK|VOXEL_SCALE_UM)\s*=", line):
                exec(line, ns)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return {k: v for k, v in ns.items() if k != "os" and not k.startswith("__")}


def load(constants: dict | None = None) -> dict:
    code = _code_cells()
    relink = _slice(code[5], "def _position_um(", "def close_single_frame_gaps(")
    matcher = _slice("\n".join(code), "def match_nodes_bipartite(", "\ndef compute_edge_confusion(")
    consts = notebook_constants()
    if constants:
        consts.update({k: (tuple(v) if k == "VOXEL_SCALE_UM" else v) for k, v in constants.items()
                       if k.startswith(("MOTION_RELINK_", "OUTPUT_MOTION_RELINK", "VOXEL_SCALE_UM"))})
    ns: dict = {"np": np, "math": math, "cKDTree": cKDTree, "linear_sum_assignment": linear_sum_assignment, **consts}
    exec(compile(relink, "0953:motion_relink_edges", "exec"), ns)
    exec(compile(matcher, "0953:match_nodes_bipartite", "exec"), ns)
    return ns


def call_nodes(call: dict) -> dict[int, dict]:
    return {int(k): {"node_id": int(k), "t": t, "z": z, "y": y, "x": x} for k, (t, z, y, x) in call["nodes"].items()}


def replay(ns: dict, call: dict, probs: dict | None = None, bonus: float | None = None) -> list[dict]:
    saved = ns["MOTION_RELINK_LEARNED_BONUS"]
    if bonus is not None:
        ns["MOTION_RELINK_LEARNED_BONUS"] = bonus
    try:
        return ns["motion_relink_edges"](call_nodes(call), {"motion_relink_tight_edges": 0,
                                                            "motion_relink_relaxed_edges": 0,
                                                            "motion_relink_frames": 0, "motion_relink_edges": 0},
                                         call["learned_edge_probs"] if probs is None else probs)
    finally:
        ns["MOTION_RELINK_LEARNED_BONUS"] = saved


def _edge_key(e: dict) -> tuple:
    return (int(e["source_id"]), int(e["target_id"]), float(e["edge_prob"]), float(e["distance_um"]))


def gate(ns: dict, calls: list[dict]) -> list[str]:
    """Replaying each captured call with its captured probabilities must reproduce it exactly."""
    problems = []
    for index, call in enumerate(calls):
        got = sorted(_edge_key(e) for e in replay(ns, call))
        want = sorted(_edge_key(e) for e in call["out"])
        if got != want:
            problems.append(f"call {index}: {len(got)} replayed vs {len(want)} captured edges, "
                            f"{len(set(got) ^ set(want))} differ")
    return problems


def gt_index(gt_nodes: dict, gt_edges: list) -> tuple[set, set, set]:
    """(GT edge set, ids with a GT child, ids with a GT parent)."""
    edges = {(int(s), int(t)) for s, t in gt_edges}
    return edges, {s for s, _ in edges}, {t for _, t in edges}


def association_counts(ns: dict, nodes: dict[int, dict], edges: list[dict], gt_nodes: dict, gt_edges: list) -> dict:
    """TP / scored FP / GT-edge FN of an edge set against GT, by the official rule."""
    pred_plain = {i: (int(n["t"]), float(n["z"]), float(n["y"]), float(n["x"])) for i, n in nodes.items()}
    p2g, _g2p = ns["match_nodes_bipartite"](pred_plain, gt_nodes, max_dist=7.0)
    gt_set, out_valid, in_valid = gt_index(gt_nodes, gt_edges)
    tp = fp = 0
    hit = set()
    for e in edges:
        gs, gt_ = p2g.get(int(e["source_id"])), p2g.get(int(e["target_id"]))
        if gs is not None and gt_ is not None and (gs, gt_) in gt_set:
            tp += 1
            hit.add((gs, gt_))
        elif (gs is not None and gs in out_valid) or (gt_ is not None and gt_ in in_valid):
            fp += 1
    return {"tp": tp, "fp": fp, "fn": len(gt_set) - len(hit), "gt_edges": len(gt_set)}
