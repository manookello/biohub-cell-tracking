"""Offline checks for the generated v2 notebook.

The notebook itself needs Kaggle data and a GPU, so these tests cover the two
things that can be checked on a laptop: every code cell still compiles, and the
new boost_divisions stage behaves on a hand-built graph with known answers.

    python test_v2_notebook.py [notebook.ipynb]
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
VOXEL_SCALE_UM = (1.625, 0.40625, 0.40625)

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label} {detail}")
        failures.append(label)


# --------------------------------------------------------------------------
# 1. Every code cell compiles.
# --------------------------------------------------------------------------

def load_cells(path: Path) -> list[str]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_compiles(sources: list[str]) -> None:
    print("compile check")
    for i, src in enumerate(sources):
        try:
            compile(src, f"<cell {i}>", "exec")
            print(f"  PASS  cell {i} compiles ({len(src):,} chars)")
        except SyntaxError as exc:
            print(f"  FAIL  cell {i}: {exc}")
            failures.append(f"cell {i} syntax")


# --------------------------------------------------------------------------
# 2. boost_divisions behaviour, run against the real source text.
# --------------------------------------------------------------------------

def extract_divboost(sources: list[str]) -> str:
    """Pull the two new functions out of the filter cell verbatim."""
    filter_src = max(sources, key=len)
    start = filter_src.index("def _divboost_backward_depth(")
    end = filter_src.index("def filter_output_graph(")
    return filter_src[start:end]


def build_namespace(code: str, **config) -> dict:
    """Exec the extracted stage with the helpers it closes over."""
    def edge_distance_um(source, target):
        dz = (float(source["z"]) - float(target["z"])) * VOXEL_SCALE_UM[0]
        dy = (float(source["y"]) - float(target["y"])) * VOXEL_SCALE_UM[1]
        dx = (float(source["x"]) - float(target["x"])) * VOXEL_SCALE_UM[2]
        return math.sqrt(dz * dz + dy * dy + dx * dx)

    def _position_um(node):
        return np.array([
            float(node["z"]) * VOXEL_SCALE_UM[0],
            float(node["y"]) * VOXEL_SCALE_UM[1],
            float(node["x"]) * VOXEL_SCALE_UM[2],
        ])

    defaults = dict(
        DIVBOOST_ENABLE=True,
        DIVBOOST_MAX_UM=8.5,
        DIVBOOST_SISTER_MAX_UM=11.0,
        DIVBOOST_SISTER_MIN_UM=2.6,
        DIVBOOST_EXISTING_CHILD_MAX_UM=9.0,
        DIVBOOST_SYMMETRY_W=1.4,
        DIVBOOST_SISTER_W=0.15,
        DIVBOOST_MAX_SCORE=16.0,
        DIVBOOST_REQUIRE_MOTHER_HISTORY=True,
        DIVBOOST_MOTHER_MIN_TRACK_LEN=3,
        DIVBOOST_ALLOW_TERMINAL=True,
        DIVBOOST_TERMINAL_MAX_UM=7.0,
        DIVBOOST_FRAME_FRAC_CAP=1.0,
        DIVBOOST_GLOBAL_FRAC_CAP=1.0,
        DIVBOOST_FRAME_ABS_CAP=120,
    )
    defaults.update(config)

    ns = dict(
        np=np,
        math=math,
        cKDTree=cKDTree,
        edge_distance_um=edge_distance_um,
        _position_um=_position_um,
        **defaults,
    )
    exec(code, ns)
    return ns


def new_stats() -> dict:
    return {
        k: 0
        for k in (
            "divboost_free_children",
            "divboost_candidates",
            "divboost_one_child_divisions",
            "divboost_terminal_divisions",
            "divboost_added_divisions",
            "divboost_added_edges",
            "divboost_skipped_cap",
        )
    }


def node(nid, t, z, y, x):
    return {"node_id": nid, "t": t, "z": float(z), "y": float(y), "x": float(x)}


def edge(s, t, dist=1.0):
    return {"source_id": s, "target_id": t, "edge_prob": 0.9, "distance_um": dist}


def straight_track(start_id, t0, length, z=10.0, y=100.0, x=100.0, step=2.0):
    """A mother track long enough to clear DIVBOOST_MOTHER_MIN_TRACK_LEN."""
    nodes, edges = {}, []
    for k in range(length):
        nid = start_id + k
        nodes[nid] = node(nid, t0 + k, z, y + step * k, x)
        if k:
            edges.append(edge(nid - 1, nid))
    return nodes, edges


def test_one_child_division(code: str) -> None:
    print("one-child division")
    ns = build_namespace(code)
    nodes, edges = straight_track(1, 0, 5)          # ids 1..5, t 0..4, mother = 5
    # y is the fine axis: 0.40625 um/voxel, so +12 voxels ~ 4.9 um.
    nodes[100] = node(100, 5, 10.0, 108.0 + 12, 100.0)   # kept daughter
    nodes[101] = node(101, 5, 10.0, 108.0 - 12, 100.0)   # free daughter, symmetric
    edges.append(edge(5, 100, 4.875))

    out = ns["boost_divisions"](nodes, edges, (stats := new_stats()))
    added = [e for e in out if e.get("divboost")]
    check("adds one edge", len(added) == 1, f"got {len(added)}")
    check("mother is 5", bool(added) and added[0]["source_id"] == 5)
    check("target is the free node", bool(added) and added[0]["target_id"] == 101)
    check("counted as one-child", stats["divboost_one_child_divisions"] == 1)
    check("original edges preserved", all(e in out for e in edges))
    check("input list not mutated", len(edges) == 5)


def test_duplicate_detection_rejected(code: str) -> None:
    print("duplicate detection guard (sister floor)")
    ns = build_namespace(code)
    nodes, edges = straight_track(1, 0, 5)
    nodes[100] = node(100, 5, 10.0, 110.0, 100.0)
    nodes[101] = node(101, 5, 10.0, 111.0, 100.0)   # 1 voxel away ~ 0.4 um
    edges.append(edge(5, 100, 1.0))

    out = ns["boost_divisions"](nodes, edges, new_stats())
    check("rejects co-located pair", not any(e.get("divboost") for e in out))


def test_asymmetric_rejected_by_score(code: str) -> None:
    print("asymmetry penalty")
    ns = build_namespace(code, DIVBOOST_MAX_SCORE=6.0)
    nodes, edges = straight_track(1, 0, 5)
    nodes[100] = node(100, 5, 10.0, 109.0, 100.0)        # ~0.4 um from mother
    nodes[101] = node(101, 5, 10.0, 108.0 + 20, 100.0)   # ~8.1 um, lopsided
    edges.append(edge(5, 100, 0.40625))

    out = ns["boost_divisions"](nodes, edges, new_stats())
    check("lopsided pair scores out", not any(e.get("divboost") for e in out))

    ns2 = build_namespace(code, DIVBOOST_MAX_SCORE=100.0)
    nodes2, edges2 = straight_track(1, 0, 5)
    nodes2[100] = node(100, 5, 10.0, 109.0, 100.0)
    nodes2[101] = node(101, 5, 10.0, 108.0 + 20, 100.0)
    edges2.append(edge(5, 100, 0.40625))
    out2 = ns2["boost_divisions"](nodes2, edges2, new_stats())
    check("same pair accepted once the cap is lifted", any(e.get("divboost") for e in out2))


def test_mother_history_gate(code: str) -> None:
    print("mother history gate")
    nodes, edges = straight_track(1, 0, 2)          # depth at node 2 is only 1
    nodes[100] = node(100, 2, 10.0, 102.0 + 12, 100.0)
    nodes[101] = node(101, 2, 10.0, 102.0 - 12, 100.0)
    edges.append(edge(2, 100, 4.875))

    gated = build_namespace(code)["boost_divisions"](
        dict(nodes), list(edges), new_stats()
    )
    check("short mother track blocked", not any(e.get("divboost") for e in gated))

    ungated = build_namespace(code, DIVBOOST_REQUIRE_MOTHER_HISTORY=False)["boost_divisions"](
        dict(nodes), list(edges), new_stats()
    )
    check("accepted with the gate off", any(e.get("divboost") for e in ungated))


def test_terminal_division(code: str) -> None:
    print("terminal division")
    ns = build_namespace(code)
    nodes, edges = straight_track(1, 0, 5)          # mother 5 has no child
    nodes[100] = node(100, 5, 10.0, 108.0 + 12, 100.0)
    nodes[101] = node(101, 5, 10.0, 108.0 - 12, 100.0)

    out = ns["boost_divisions"](nodes, edges, (stats := new_stats()))
    added = [e for e in out if e.get("divboost")]
    check("adds two edges", len(added) == 2, f"got {len(added)}")
    check("both from mother 5", all(e["source_id"] == 5 for e in added))
    check("counted as terminal", stats["divboost_terminal_divisions"] == 1)


def test_no_double_claim(code: str) -> None:
    print("a free node is claimed at most once")
    ns = build_namespace(code)
    nodes, edges = straight_track(1, 0, 5)
    nodes.update(straight_track(200, 0, 5, y=100.0 + 6)[0])
    edges.extend(straight_track(200, 0, 5, y=100.0 + 6)[1])
    nodes[100] = node(100, 5, 10.0, 108.0 + 12, 100.0)
    nodes[101] = node(101, 5, 10.0, 108.0 - 12, 100.0)
    nodes[300] = node(300, 5, 10.0, 114.0 + 12, 100.0)
    edges.append(edge(5, 100, 4.875))
    edges.append(edge(204, 300, 4.875))

    out = ns["boost_divisions"](nodes, edges, new_stats())
    added = [e for e in out if e.get("divboost")]
    targets = [e["target_id"] for e in added]
    check("no target claimed twice", len(targets) == len(set(targets)), str(targets))
    sources = [e["source_id"] for e in added]
    check("no mother gets a third child", len(sources) == len(set(sources)), str(sources))


def test_caps(code: str) -> None:
    print("budget caps")
    ns = build_namespace(code, DIVBOOST_GLOBAL_FRAC_CAP=0.0)
    nodes, edges = straight_track(1, 0, 5)
    nodes[100] = node(100, 5, 10.0, 108.0 + 12, 100.0)
    nodes[101] = node(101, 5, 10.0, 108.0 - 12, 100.0)
    edges.append(edge(5, 100, 4.875))
    out = ns["boost_divisions"](nodes, edges, new_stats())
    check("tiny global cap still yields at most one", sum(1 for e in out if e.get("divboost")) <= 1)


def test_disabled_is_identity(code: str) -> None:
    print("baseline preset is a no-op")
    ns = build_namespace(code, DIVBOOST_ENABLE=False)
    nodes, edges = straight_track(1, 0, 5)
    nodes[101] = node(101, 5, 10.0, 108.0 - 12, 100.0)
    nodes[100] = node(100, 5, 10.0, 108.0 + 12, 100.0)
    edges.append(edge(5, 100, 4.875))
    out = ns["boost_divisions"](nodes, edges, new_stats())
    check("returns the input list unchanged", out is edges)


# --------------------------------------------------------------------------
# 2b. Preset resolution, executed rather than pattern-matched.
#
# The 0.898 submission passed every structural check while running a
# configuration that is not on the sweep ladder at all. Cell 4 writes
# BIOHUB_DIVBOOST_ENABLE=1 unconditionally, so under the old env-wins
# precedence BIOHUB_V2_PRESET=baseline left divboost *on*, while
# REQUIRE_MOTHER_HISTORY -- which had no line in cell 4 -- followed the preset
# and turned off. Nothing that greps source text can see that; the only way to
# catch it is to run the two cells together and read the resolved flags.
# --------------------------------------------------------------------------

def resolve_flags(sources: list[str], preset: str) -> dict[str, object]:
    """Exec cell 4 then the v2 block of cell 5, and report what they settle on.

    `preset` is forced *after* cell 4 has written its env, which is exactly the
    situation the bug lived in: a live env var contradicting the preset.
    """
    preset_src = next(s for s in sources if 'os.environ["BIOHUB_V2_PRESET"]' in s)
    config_src = next(s for s in sources if "def _v2_flag(" in s)

    start = config_src.index("V2_PRESET = os.environ.get(")
    end = config_src.index('print("Biohub learned UNet')
    v2_block = config_src[start:end]

    saved = dict(os.environ)
    try:
        ns: dict[str, object] = {"CONFIG_DISPLAY": {}}
        exec(compile(preset_src, "<preset cell>", "exec"), ns)
        os.environ["BIOHUB_V2_PRESET"] = preset
        exec(compile(v2_block, "<config cell v2 block>", "exec"), ns)
    finally:
        os.environ.clear()
        os.environ.update(saved)
    return ns


def test_preset_resolution(sources: list[str]) -> None:
    print("preset resolution (executed)")

    base = resolve_flags(sources, "baseline")
    v2_flags = [k for k in base if k.startswith("DIVBOOST_") and isinstance(base[k], bool)]
    on_at_baseline = [k for k in v2_flags if base[k]]
    check(
        "baseline resolves every v2 flag off",
        not on_at_baseline,
        f"still on: {on_at_baseline}",
    )

    live = resolve_flags(sources, "v2")
    check("v2 preset enables divboost", live["DIVBOOST_ENABLE"] is True)
    check(
        "evidence gate is set explicitly, not left implicit",
        'os.environ["BIOHUB_DIVBOOST_REQUIRE_MOTHER_HISTORY"]'
        in next(s for s in sources if 'os.environ["BIOHUB_V2_PRESET"]' in s),
    )

    shipped = resolve_flags(sources, str(live["V2_PRESET"]))
    print(
        "  rung: preset={V2_PRESET} enable={DIVBOOST_ENABLE} "
        "max_score={DIVBOOST_MAX_SCORE} history={DIVBOOST_REQUIRE_MOTHER_HISTORY} "
        "terminal={DIVBOOST_ALLOW_TERMINAL}".format(**shipped)
    )


# --------------------------------------------------------------------------
# 3. Structural checks on the notebook wiring.
# --------------------------------------------------------------------------

def test_wiring(sources: list[str]) -> None:
    print("notebook wiring")
    filter_src = max(sources, key=len)
    # The preset cell mentions BIOHUB_V2_PRESET too, so key off _v2_flag,
    # which only the config cell defines.
    config_src = next(s for s in sources if "def _v2_flag(" in s)
    preset_src = next(s for s in sources if 'os.environ["BIOHUB_V2_PRESET"]' in s)

    check("cKDTree imported", "from scipy.spatial import cKDTree" in filter_src)
    check(
        "called after add_safe_divisions_postlink",
        re.search(
            r"add_safe_divisions_postlink\(.*?\n    \)\n    edges = boost_divisions\(",
            filter_src,
            re.S,
        )
        is not None,
    )
    check("stats keys registered", '"divboost_added_divisions": 0,' in filter_src)
    check("preset switch present", 'os.environ.get("BIOHUB_V2_PRESET", "v2")' in config_src)
    check("baseline preset disables v2", '_V2 = V2_PRESET != "baseline"' in config_src)
    check("preset cell sets the live values", 'os.environ["BIOHUB_DIVBOOST_ENABLE"]' in preset_src)
    # Cell 4 must not shadow the env-var name the config cell reads.
    check(
        "no collision with the BIOHUB_PRESET label",
        'os.environ["BIOHUB_PRESET"]' not in preset_src,
    )

    # boost_divisions must run before the pruning/short-track stages so its
    # new edges are visible to them.
    order = [
        filter_src.index("edges = boost_divisions("),
        filter_src.index("if OUTPUT_PRUNE_ISOLATED:"),
        filter_src.index("nodes_by_id, edges = filter_short_track_components("),
    ]
    check("stage order preserved", order == sorted(order), str(order))


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "biohub-v2-division-recall.ipynb"
    sources = load_cells(path)
    code = extract_divboost(sources)

    test_compiles(sources)
    test_wiring(sources)
    test_preset_resolution(sources)
    test_one_child_division(code)
    test_duplicate_detection_rejected(code)
    test_asymmetric_rejected_by_score(code)
    test_mother_history_gate(code)
    test_terminal_division(code)
    test_no_double_claim(code)
    test_caps(code)
    test_disabled_is_identity(code)

    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
