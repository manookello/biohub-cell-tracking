"""Track A, step A4: replay the division stage offline and score it by embryo.

Input is the output of the `biohub-divdump` kernel (build_divdump_notebook.py):
for every dumped film, the exact graph handed to the division stage, the edges
the stock stage added, the kernel's final graph and validator row, per-node image
features and the GT.

Everything downstream of the division stage is the pipeline's own code, sliced
out of the pinned baseline notebook and executed here, not re-implemented:

    division variant -> post_division_stages (prune isolated, short-track filter,
                        line-fit smoothing, from filter_output_graph)
                     -> score_sample / aggregate_official (the validator's scorer)

The gate before any variant is believed: replaying the stock stage's recorded
additions must reproduce the kernel's final graph and its validator row exactly,
on every film. `--check` runs that gate.

    python eval_division_holdout.py --dump kaggle_out/divdump --check
    python eval_division_holdout.py --dump kaggle_out/divdump --tables --cache cache/divtables
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import gzip
import hashlib
import io
import json
import math
import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import division_features as df

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / "baselines" / "baseline-0947-harmonic-fusion.ipynb"
BASELINE_SHA256 = "c08dda4a20b2164a5ce64c36c71f3ad740e572edc4bbaf083ce9b9ef0b4e18be"
VOXEL_SCALE_UM = (1.625, 0.40625, 0.40625)
SCORING_CELL = 8
FILTER_CELL = 5

ROW_KEYS_EXACT = ("edge_tp", "edge_fp", "edge_fn", "t_pred", "div_tp", "div_fp", "div_fn", "weight")
ROW_KEYS_FLOAT = ("edge_jaccard", "adjusted_edge_jaccard", "div_jaccard")
# Line-fit smoothing calls np.polyfit, whose LAPACK path differs in the last bits
# between Kaggle's numpy build and a local one: measured on the first real dump,
# ~40% of nodes moved by at most 1.7e-13 voxel while every edge and every scored
# row matched exactly. Positions are therefore compared to this tolerance, which
# is ~9 orders of magnitude below the metric's 7 um match radius; topology and
# the scored row must still match exactly.
POSITION_TOLERANCE_VOXEL = 1e-9


# --------------------------------------------------------------------------
# The pipeline's own code, sliced from the pinned baseline.
# --------------------------------------------------------------------------

def _slice(code: str, start: str, end: str, label: str, include_end: bool) -> str:
    for anchor, name in ((start, "start"), (end, "end")):
        if code.count(anchor) != 1:
            raise SystemExit(f"{label}: {name} anchor occurs {code.count(anchor)} times, expected 1: {anchor!r}")
    head = code.index(start)
    tail = code.index(end) + (len(end) if include_end else 0)
    if tail <= head:
        raise SystemExit(f"{label}: end anchor precedes start anchor")
    return code[head:tail]


def pipeline_namespace(constants: dict) -> dict:
    """Exec the baseline's downstream stages and scorer with the dumped constants."""
    raw = BASELINE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASELINE_SHA256:
        raise SystemExit(f"{BASELINE.name} changed since it was pinned")
    cells = ["".join(c["source"]) for c in json.loads(raw.decode("utf-8"))["cells"] if c["cell_type"] == "code"]
    filter_cell = cells[FILTER_CELL]

    if constants.get("OUTPUT_DIVISION_GEOMETRY_FILTER"):
        raise SystemExit("the dumped run had the division geometry filter on; the replay does not carry it")

    helpers = _slice(filter_cell, "def edge_distance_um(", "def _next_node_id(", "geometry helpers", False)
    stages = _slice(filter_cell, "def filter_short_track_components(", "def filter_output_graph(", "stages", False)
    post = _slice(
        filter_cell,
        "    if OUTPUT_DIVISION_GEOMETRY_FILTER and edges:",
        '    print(f"  [{dataset}] FINAL: {len(nodes_by_id)} nodes, {len(edges)} edges")',
        "post-division segment",
        True,
    )
    post_fn = (
        "def post_division_stages(nodes_by_id, edges, stats, dataset):\n"
        + post
        + "\n    return nodes_by_id, edges, stats\n"
    )

    ns: dict = {
        "__name__": "replay", "np": np, "math": math, "json": json, "Path": Path,
        "VOXEL_SCALE_UM": VOXEL_SCALE_UM,
        # Referenced only inside the (off) geometry-filter branch.
        "DIV_PARENT_MAX_UM": 0.0, "DIV_SISTER_MAX_UM": 0.0, "DIV_DROP_TO_SINGLE_IF_BAD": True,
    }
    ns.update(constants)
    for label, source in (("helpers", helpers), ("stages", stages), ("post", post_fn),
                          ("scoring", cells[SCORING_CELL])):
        exec(compile(source, f"<baseline {label}>", "exec"), ns)
    for name in ("post_division_stages", "score_sample", "aggregate_official",
                 "match_nodes_bipartite", "nodes_by_id_to_plain"):
        if name not in ns:
            raise SystemExit(f"replay namespace is missing {name}")
    return ns


# --------------------------------------------------------------------------
# Dump access.
# --------------------------------------------------------------------------

def _load_pickle(path: Path):
    with gzip.open(path, "rb") as handle:
        return pickle.load(handle)


@dataclass
class Dump:
    root: Path
    index: dict
    gt: dict
    stems: list[str] = field(default_factory=list)

    @classmethod
    def open(cls, root: Path) -> "Dump":
        index_path = root / "DIVDUMP_INDEX.json"
        if not index_path.exists():
            nested = sorted(root.rglob("DIVDUMP_INDEX.json"))
            if len(nested) != 1:
                raise SystemExit(f"no unique DIVDUMP_INDEX.json under {root}")
            root = nested[0].parent
            index_path = nested[0]
        index = json.loads(index_path.read_text())
        gt = _load_pickle(root / "gt.pkl.gz")
        stems = [s for s in index["val_stems"] if s in index["films"]]
        return cls(root, index, gt, stems)

    def pre(self, stem: str) -> dict:
        return _load_pickle(self.root / "pre" / f"{stem}.pkl.gz")

    def added(self, stem: str) -> list:
        return _load_pickle(self.root / "pre" / f"{stem}.added.pkl.gz")

    def final(self, stem: str) -> dict:
        return _load_pickle(self.root / "final" / f"{stem}.pkl.gz")

    def node_features(self, stem: str) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
        with np.load(self.root / "node_features" / f"{stem}.npz") as data:
            return data["node_ids"], data["features"], tuple(str(n) for n in data["names"])


def embryo(stem: str) -> str:
    return stem.split("_", 1)[0]


# --------------------------------------------------------------------------
# Replay and scoring.
# --------------------------------------------------------------------------

def _clone(obj):
    return pickle.loads(pickle.dumps(obj, protocol=4))


def replay(ns: dict, nodes_by_id: dict, edges_after_division: list, dataset: str):
    nodes = _clone(nodes_by_id)
    edges = _clone(edges_after_division)
    stats = collections.defaultdict(int)
    with contextlib.redirect_stdout(io.StringIO()):
        nodes, edges, stats = ns["post_division_stages"](nodes, edges, stats, dataset)
    return nodes, edges, stats


def score(ns: dict, nodes: dict, edges: list, gt_entry) -> dict:
    gt_nodes_plain, gt_edges_plain, t_true = gt_entry
    pred_nodes = ns["nodes_by_id_to_plain"](nodes)
    pred_edges = [(int(e["source_id"]), int(e["target_id"])) for e in edges]
    return ns["score_sample"](pred_nodes, pred_edges, gt_nodes_plain, gt_edges_plain, t_true)


def check_film(ns: dict, dump: Dump, stem: str) -> list[str]:
    """Differences between the stock replay and the kernel's own final graph/row."""
    pre = dump.pre(stem)
    final = dump.final(stem)
    nodes, edges, _stats = replay(ns, pre["nodes_by_id"], [*pre["edges"], *dump.added(stem)], stem)
    problems: list[str] = []
    if set(nodes) != set(final["nodes_by_id"]):
        problems.append(f"node sets differ ({len(nodes)} vs {len(final['nodes_by_id'])})")
    else:
        frames_differ = sum(1 for node_id, node in nodes.items() if node["t"] != final["nodes_by_id"][node_id]["t"])
        worst = max(
            (abs(float(node[k]) - float(final["nodes_by_id"][node_id][k]))
             for node_id, node in nodes.items() for k in ("z", "y", "x")),
            default=0.0,
        )
        moved = sum(
            1 for node_id, node in nodes.items()
            if any(abs(float(node[k]) - float(final["nodes_by_id"][node_id][k])) > POSITION_TOLERANCE_VOXEL
                   for k in ("z", "y", "x"))
        )
        if frames_differ:
            problems.append(f"{frames_differ} node frames differ")
        if moved:
            problems.append(f"{moved} node positions differ (max {worst:.3e} voxel)")
    ours = sorted((int(e["source_id"]), int(e["target_id"])) for e in edges)
    theirs = sorted((int(e["source_id"]), int(e["target_id"])) for e in final["edges"])
    if ours != theirs:
        problems.append(f"edge lists differ ({len(ours)} vs {len(theirs)})")
    row = score(ns, nodes, edges, dump.gt[stem])
    for key in ROW_KEYS_EXACT:
        if row[key] != final["row"][key]:
            problems.append(f"row {key}: {row[key]} vs {final['row'][key]}")
    for key in ROW_KEYS_FLOAT:
        if not math.isclose(row[key], final["row"][key], rel_tol=0.0, abs_tol=1e-12):
            problems.append(f"row {key}: {row[key]} vs {final['row'][key]}")
    return problems


# --------------------------------------------------------------------------
# Candidate tables (cached) and GT reachability.
# --------------------------------------------------------------------------

@dataclass
class FilmTable:
    stem: str
    table: dict
    labels: np.ndarray
    n_edges: int
    graph: df.GraphArrays


def film_table(ns: dict, dump: Dump, stem: str, cfg: df.CandidateConfig) -> FilmTable:
    pre = dump.pre(stem)
    g = df.graph_arrays(pre["nodes_by_id"], pre["edges"])
    node_ids, feats, names = dump.node_features(stem)
    aligned = df.align_node_features(g, node_ids, feats)
    table = df.enumerate_candidates(g, cfg, node_image=aligned, image_names=names)
    gt_nodes_plain, gt_edges_plain, _t_true = dump.gt[stem]
    p2g, _g2p = ns["match_nodes_bipartite"](
        ns["nodes_by_id_to_plain"](pre["nodes_by_id"]), gt_nodes_plain,
        max_dist=float(dump.index["constants"]["VALIDATOR_MATCH_RADIUS_UM"]),
    )
    labels = df.label_candidates(table, g, p2g, gt_edges_plain)
    return FilmTable(stem, table, labels, len(pre["edges"]), g)


def reachability(ns: dict, dump: Dump, stem: str, film: FilmTable) -> list[dict]:
    """One row per annotated GT division: can the candidate generator reach it at all?"""
    pre = dump.pre(stem)
    gt_nodes_plain, gt_edges_plain, _ = dump.gt[stem]
    _p2g, g2p = ns["match_nodes_bipartite"](
        ns["nodes_by_id_to_plain"](pre["nodes_by_id"]), gt_nodes_plain,
        max_dist=float(dump.index["constants"]["VALIDATOR_MATCH_RADIUS_UM"]),
    )
    gt_out: dict[int, list[int]] = {}
    for s, t in gt_edges_plain:
        gt_out.setdefault(int(s), []).append(int(t))
    g = film.graph
    pair_rows = {
        (int(g.ids[p]), int(g.ids[q])): k for k, (p, q) in enumerate(zip(film.table["p"], film.table["q"]))
    }
    stock = {(int(e["source_id"]), int(e["target_id"])) for e in dump.added(stem)}
    rows = []
    for gsrc, kids in gt_out.items():
        if len(kids) < 2:
            continue
        p = g2p.get(gsrc)
        d = [g2p.get(k) for k in sorted(kids)[:2]]
        entry = {
            "stem": stem, "embryo": embryo(stem), "gt_source": gsrc,
            "parent_matched": p is not None,
            "both_daughters_matched": all(x is not None for x in d),
            "parent_children": -1, "child_is_daughter": False,
            "candidate_for_other_daughter": False, "candidate_label": None,
            "stock_forked_here": False,
        }
        if p is not None:
            k = g.index_of[int(p)]
            entry["parent_children"] = int(g.n_children[k])
            entry["stock_forked_here"] = any(src == p for src, _ in stock)
            if entry["both_daughters_matched"] and g.n_children[k] == 1:
                child = int(g.ids[g.first_child[k]])
                if child in d:
                    entry["child_is_daughter"] = True
                    other = d[1] if child == d[0] else d[0]
                    row = pair_rows.get((int(p), int(other)))
                    if row is not None:
                        entry["candidate_for_other_daughter"] = True
                        entry["candidate_label"] = int(film.labels[row])
        rows.append(entry)
    return rows


def save_table(path: Path, film: FilmTable) -> None:
    arrays = {f"col_{k}": np.asarray(v) for k, v in film.table.items()}
    np.savez_compressed(path, labels=film.labels, n_edges=np.int64(film.n_edges), **arrays)


def load_table(path: Path) -> tuple[dict, np.ndarray, int]:
    with np.load(path) as data:
        table = {k[4:]: data[k] for k in data.files if k.startswith("col_")}
        return table, data["labels"], int(data["n_edges"])


# --------------------------------------------------------------------------
# CLI.
# --------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="exact-replay gate over every film")
    parser.add_argument("--tables", action="store_true", help="build candidate tables + reachability")
    parser.add_argument("--cache", type=Path, default=ROOT / "cache" / "divtables")
    parser.add_argument("--offset", type=int, default=0, help="skip this many films (chunked runs)")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    dump = Dump.open(args.dump)
    ns = pipeline_namespace(dump.index["constants"])
    stems = dump.stems[args.offset:]
    stems = stems[: args.limit] if args.limit else stems
    print(f"dump: {dump.root} | {len(stems)} films | stopped early at {dump.index.get('stopped_early_at')}")

    if args.check:
        bad = 0
        for stem in stems:
            problems = check_film(ns, dump, stem)
            print(f"  {'OK  ' if not problems else 'DIFF'} {stem} {'; '.join(problems)}", flush=True)
            bad += bool(problems)
        print(f"\nREPLAY GATE: {len(stems) - bad}/{len(stems)} films reproduce the kernel exactly")
        if bad:
            return 1

    if args.tables:
        args.cache.mkdir(parents=True, exist_ok=True)
        cfg = df.CandidateConfig()
        reach: list[dict] = []
        totals = collections.Counter()
        for stem in stems:
            film = film_table(ns, dump, stem, cfg)
            save_table(args.cache / f"{stem}.npz", film)
            reach.extend(reachability(ns, dump, stem, film))
            n = len(film.labels)
            totals.update({"candidates": n, "positive": int((film.labels == 1).sum()),
                           "negative": int((film.labels == 0).sum())})
            print(f"  {stem}: {n} candidates, {(film.labels == 1).sum()} pos, {(film.labels == 0).sum()} neg",
                  flush=True)
        (args.cache / "reachability.json").write_text(json.dumps(reach, indent=2) + "\n")
        by = collections.defaultdict(collections.Counter)
        for r in reach:
            c = by[r["embryo"]]
            c["gt_divisions"] += 1
            c["parent_matched"] += r["parent_matched"]
            c["both_daughters_matched"] += r["both_daughters_matched"]
            c["child_is_daughter"] += r["child_is_daughter"]
            c["candidate_for_other_daughter"] += r["candidate_for_other_daughter"]
            c["stock_forked_here"] += r["stock_forked_here"]
        print(f"\ncandidates: {dict(totals)}")
        for emb, c in sorted(by.items()):
            print(f"reachability {emb}: {dict(c)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
