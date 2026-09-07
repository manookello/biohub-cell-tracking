"""Verify the MPM-style backward-association division pass.

`add_backward_divisions` is the first thing we have written that REMOVES edges
from the graph, so it gets tested against the invariants the notebook's own final
audit asserts (single parent per node, out-degree <= 2, consecutive frames) as
well as against the behaviour it is supposed to have.

The scenario each unit builds is the exact failure the pass exists to fix: a
daughter that is geometrically obvious as a second child of P, but which the
forward 1-to-1 assignment already gave to a different parent Q -- so
`add_safe_divisions_postlink` can never see it, because it only considers nodes
with no incoming edge.

Run: python test_backdiv.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
NB = ROOT / "biohub-backdiv.ipynb"

VOXEL_SCALE_UM = (1.625, 0.40625, 0.40625)
VY = 1.0 / VOXEL_SCALE_UM[1]  # voxels per micron in y


def code_cells(path: Path) -> list[str]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def extract_function(source: str, name: str) -> str:
    start = source.index(f"def {name}(")
    rest = source[start:]
    m = re.search(r"\n(?=def |class |@)", rest[1:])
    return rest[: len(rest) if m is None else m.start() + 2]


def namespace(**over):
    def _position_um(node):
        return np.array(
            [
                float(node["z"]) * VOXEL_SCALE_UM[0],
                float(node["y"]) * VOXEL_SCALE_UM[1],
                float(node["x"]) * VOXEL_SCALE_UM[2],
            ],
            dtype=np.float64,
        )

    ns = {
        "np": np, "cKDTree": cKDTree, "_position_um": _position_um,
        "BACKWARD_DIV_ENABLE": 1,
        "BACKWARD_DIV_MAX_UM": 9.0,
        "BACKWARD_DIV_SISTER_MAX_UM": 14.0,
        "BACKWARD_DIV_MARGIN_UM": 1.0,
        "BACKWARD_DIV_LEARNED_BONUS": 0.0,
        "BACKWARD_DIV_ALLOW_ORPHAN_PARENT": 0,
        "BACKWARD_DIV_FRAME_FRAC_CAP": 0.0076,
        "BACKWARD_DIV_GLOBAL_FRAC_CAP": 0.00375,
    }
    ns.update(over)
    return ns


STAT_KEYS = [
    "backward_div_parents_considered", "backward_div_wrong_out_degree",
    "backward_div_margin_rejected", "backward_div_sister_rejected",
    "backward_div_donor_childless_rejected", "backward_div_skipped_cap",
    "backward_div_skipped_frame_cap", "backward_div_added",
]


def build(n_filler=300, units=((1, True),), n_frames=5):
    """Filler chains plus division units.

    Filler exists only to lift the frac-cap quotas off their floor of 1, which is
    what they collapse to on a toy graph. Each unit is (frame, donor_has_spare):
    P holds child C, Q holds D even though D sits 2um from P and 8um from Q.
    """
    nodes: dict[int, dict] = {}
    edges: list[dict] = []
    nid = 0

    def add(t, y_um, x_um=0.0, z=10.0):
        nonlocal nid
        nodes[nid] = {"node_id": nid, "t": int(t), "z": z,
                      "y": y_um * VY, "x": x_um * VY}
        nid += 1
        return nid - 1

    rng = np.random.default_rng(0)
    for k in range(n_filler):
        prev = None
        base = 400.0 + k * 40.0          # far from every unit
        for t in range(n_frames):
            cur = add(t, base + rng.uniform(-0.5, 0.5), x_um=k * 3.0)
            if prev is not None:
                edges.append({"source_id": prev, "target_id": cur, "edge_prob": 0.9})
            prev = cur

    expected = []
    for u, (t, donor_spare) in enumerate(units):
        off = u * 60.0
        p = add(t, off + 0.0)
        c = add(t + 1, off + 2.0)        # 2um from P
        d = add(t + 1, off - 2.0)        # 2um from P, 4um from C
        q = add(t, off - 10.0)           # 8um from D
        edges.append({"source_id": p, "target_id": c, "edge_prob": 0.9})
        edges.append({"source_id": q, "target_id": d, "edge_prob": 0.4})
        if donor_spare:
            e = add(t + 1, off - 12.0)   # Q keeps this one
            edges.append({"source_id": q, "target_id": e, "edge_prob": 0.9})
        expected.append((p, c, d, q))
    return nodes, edges, expected


def run(src, ns, nodes, edges, stats):
    scope = dict(ns)
    exec(compile(src, "<backdiv>", "exec"), scope)
    return scope["add_backward_divisions"](nodes, list(edges), stats)


def invariants(nodes, edges):
    """The three properties the notebook asserts on submission.csv."""
    parents: dict[int, int] = {}
    out: dict[int, int] = {}
    for e in edges:
        s, t_ = int(e["source_id"]), int(e["target_id"])
        if t_ in parents:
            return f"multi-parent on node {t_}"
        parents[t_] = s
        out[s] = out.get(s, 0) + 1
        if int(nodes[s]["t"]) + 1 != int(nodes[t_]["t"]):
            return f"non-consecutive edge {s}->{t_}"
    bad = [s for s, n in out.items() if n > 2]
    return f"out-degree > 2 on {bad[:3]}" if bad else ""


def main() -> int:
    if not NB.is_file():
        print(f"FAIL: missing {NB}")
        return 1
    src = extract_function("\n".join(code_cells(NB)), "add_backward_divisions")

    checks = failures = 0

    def check(name, ok, detail=""):
        nonlocal checks, failures
        checks += 1
        if ok:
            print(f"  {name}: OK  {detail}")
        else:
            failures += 1
            print(f"  {name}: FAIL  {detail}")

    print("=== disabled: must be the identity ===")
    nodes, edges, _ = build()
    st = {k: 0 for k in STAT_KEYS}
    out = run(src, namespace(BACKWARD_DIV_ENABLE=0), nodes, edges, st)
    check("identity when off", out is not None and len(out) == len(edges)
          and sorted((int(e["source_id"]), int(e["target_id"])) for e in out)
          == sorted((int(e["source_id"]), int(e["target_id"])) for e in edges),
          f"edges={len(out)}")

    print("\n=== enabled: the claimed daughter is re-parented ===")
    nodes, edges, expected = build(units=((1, True),))
    st = {k: 0 for k in STAT_KEYS}
    out = run(src, namespace(), nodes, edges, st)
    p, c, d, q = expected[0]
    pairs = {(int(e["source_id"]), int(e["target_id"])) for e in out}
    check("division created", (p, c) in pairs and (p, d) in pairs,
          f"P->C={(p, c) in pairs} P->D={(p, d) in pairs} added={st['backward_div_added']}")
    check("old edge removed", (q, d) not in pairs)
    check("edge count unchanged", len(out) == len(edges),
          f"{len(edges)} -> {len(out)}")
    check("invariants hold", invariants(nodes, out) == "", invariants(nodes, out))

    print("\n=== the margin gate ===")
    nodes, edges, _ = build(units=((1, True),))
    st = {k: 0 for k in STAT_KEYS}
    out = run(src, namespace(BACKWARD_DIV_MARGIN_UM=99.0), nodes, edges, st)
    check("huge margin steals nothing", st["backward_div_added"] == 0
          and st["backward_div_margin_rejected"] > 0,
          f"added={st['backward_div_added']} margin_rejected={st['backward_div_margin_rejected']}")

    print("\n=== the donor guard ===")
    nodes, edges, _ = build(units=((1, False),))   # Q's only child is D
    st = {k: 0 for k in STAT_KEYS}
    out = run(src, namespace(), nodes, edges, st)
    check("donor with one child protected", st["backward_div_added"] == 0
          and st["backward_div_donor_childless_rejected"] > 0,
          f"rejected={st['backward_div_donor_childless_rejected']}")
    st2 = {k: 0 for k in STAT_KEYS}
    out2 = run(src, namespace(BACKWARD_DIV_ALLOW_ORPHAN_PARENT=1), nodes, edges, st2)
    check("override permits it", st2["backward_div_added"] == 1,
          f"added={st2['backward_div_added']}")
    check("invariants still hold", invariants(nodes, out2) == "", invariants(nodes, out2))

    print("\n=== the sister gate ===")
    nodes, edges, _ = build(units=((1, True),))
    st = {k: 0 for k in STAT_KEYS}
    run(src, namespace(BACKWARD_DIV_SISTER_MAX_UM=1.0), nodes, edges, st)
    check("tight sister radius blocks it", st["backward_div_added"] == 0
          and st["backward_div_sister_rejected"] > 0,
          f"sister_rejected={st['backward_div_sister_rejected']}")

    print("\n=== several units across frames ===")
    nodes, edges, expected = build(units=((0, True), (1, True), (2, True)))
    st = {k: 0 for k in STAT_KEYS}
    out = run(src, namespace(), nodes, edges, st)
    got = sum(1 for (p, c, d, q) in expected
              if {(p, c), (p, d)} <= {(int(e["source_id"]), int(e["target_id"])) for e in out})
    check("multiple divisions", got >= 2, f"{got}/3 units forked, "
          f"added={st['backward_div_added']}, cap_skips="
          f"{st['backward_div_skipped_cap']}+{st['backward_div_skipped_frame_cap']}")
    check("invariants hold at scale", invariants(nodes, out) == "", invariants(nodes, out))
    check("edge count still unchanged", len(out) == len(edges),
          f"{len(edges)} -> {len(out)}")

    print(f"\n{checks - failures}/{checks} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
