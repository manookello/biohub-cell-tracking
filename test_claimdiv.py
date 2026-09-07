"""Verify the parent-driven claimed-candidate division pass.

The case that matters is the one `backdiv` could not reach: the daughter's WRONG
parent is geometrically CLOSER than the true fork parent. divtrace says that is
the common situation -- sisters sit ~10.5um apart, so the true parent is roughly
midway and something else is often nearer. A pass that demands the new parent be
an improvement rejects every one of them, which is exactly what happened.

Run: python test_claimdiv.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
NB = ROOT / "biohub-claimdiv.ipynb"

VOXEL_SCALE_UM = (1.625, 0.40625, 0.40625)
VY = 1.0 / VOXEL_SCALE_UM[1]


def code_cells(p: Path):
    nb = json.loads(p.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def extract(src: str, name: str) -> str:
    s = src.index(f"def {name}(")
    rest = src[s:]
    m = re.search(r"\n(?=def |class |@)", rest[1:])
    return rest[: len(rest) if m is None else m.start() + 2]


def ns(**over):
    def _position_um(node):
        return np.array([float(node["z"]) * VOXEL_SCALE_UM[0],
                         float(node["y"]) * VOXEL_SCALE_UM[1],
                         float(node["x"]) * VOXEL_SCALE_UM[2]], dtype=np.float64)
    d = {
        "np": np, "cKDTree": cKDTree, "_position_um": _position_um,
        "CLAIMED_DIV_ENABLE": 1,
        "CLAIMED_DIV_MAX_UM": 9.0,
        "CLAIMED_DIV_SISTER_MAX_UM": 14.0,
        "CLAIMED_DIV_MARGIN_UM": 0.0,
        "CLAIMED_DIV_ALLOW_ORPHAN_DONOR": 1,
        "CLAIMED_DIV_MAX_DONOR_CHILDREN": 1,
        "CLAIMED_DIV_FRAME_FRAC_CAP": 0.0076,
        "CLAIMED_DIV_GLOBAL_FRAC_CAP": 0.00375,
    }
    d.update(over)
    return d


KEYS = ["claimed_div_parents_considered", "claimed_div_sister_rejected",
        "claimed_div_orphan_skipped", "claimed_div_margin_rejected",
        "claimed_div_donor_childless_rejected",
        "claimed_div_donor_forking_rejected", "claimed_div_skipped_cap",
        "claimed_div_skipped_frame_cap", "claimed_div_added"]


def build(d_offset_um, q_offset_um, donor_spare=False, orphan=False,
          n_filler=300, n_frames=5):
    """P holds C; D sits `d_offset_um` from P and is claimed by Q at `q_offset_um`.

    Setting |q_offset - d_offset| < |d_offset| makes the WRONG parent the closer
    one, which is the configuration divtrace says is typical.
    """
    nodes, edges, nid = {}, [], 0

    def add(t, y_um, x_um=0.0):
        nonlocal nid
        nodes[nid] = {"node_id": nid, "t": int(t), "z": 10.0,
                      "y": y_um * VY, "x": x_um * VY}
        nid += 1
        return nid - 1

    rng = np.random.default_rng(0)
    for k in range(n_filler):
        prev = None
        for t in range(n_frames):
            cur = add(t, 500.0 + k * 40.0 + rng.uniform(-0.5, 0.5), x_um=k * 3.0)
            if prev is not None:
                edges.append({"source_id": prev, "target_id": cur, "edge_prob": 0.9})
            prev = cur

    p = add(1, 0.0)
    c = add(2, 2.0)
    d = add(2, d_offset_um)
    edges.append({"source_id": p, "target_id": c, "edge_prob": 0.9})
    q = None
    if not orphan:
        q = add(1, q_offset_um)
        edges.append({"source_id": q, "target_id": d, "edge_prob": 0.5})
        if donor_spare:
            e = add(2, q_offset_um - 1.0)
            edges.append({"source_id": q, "target_id": e, "edge_prob": 0.9})
    return nodes, edges, (p, c, d, q)


def run(src, namespace, nodes, edges, stats):
    scope = dict(namespace)
    exec(compile(src, "<claimdiv>", "exec"), scope)
    return scope["add_claimed_divisions"](nodes, list(edges), stats)


def invariants(nodes, edges):
    parents, out = {}, {}
    for e in edges:
        s, t_ = int(e["source_id"]), int(e["target_id"])
        if t_ in parents:
            return f"multi-parent on {t_}"
        parents[t_] = s
        out[s] = out.get(s, 0) + 1
        if int(nodes[s]["t"]) + 1 != int(nodes[t_]["t"]):
            return f"non-consecutive {s}->{t_}"
    bad = [s for s, k in out.items() if k > 2]
    return f"out-degree>2 {bad[:3]}" if bad else ""


def main() -> int:
    if not NB.is_file():
        print(f"FAIL: missing {NB}")
        return 1
    src = extract("\n".join(code_cells(NB)), "add_claimed_divisions")
    checks = failures = 0

    def check(name, ok, detail=""):
        nonlocal checks, failures
        checks += 1
        print(f"  {name}: {'OK' if ok else 'FAIL'}  {detail}")
        if not ok:
            failures += 1

    # Wrong parent FARTHER: D is -3um from P, Q sits at -12um so is 9um from D.
    print("=== wrong parent is farther (the easy case) ===")
    nodes, edges, (p, c, d, q) = build(-3.0, -12.0)
    st = {k: 0 for k in KEYS}
    out = run(src, ns(), nodes, edges, st)
    pairs = {(int(e["source_id"]), int(e["target_id"])) for e in out}
    check("fork created", (p, c) in pairs and (p, d) in pairs, f"added={st['claimed_div_added']}")
    check("old edge removed", (q, d) not in pairs)
    check("edge count unchanged", len(out) == len(edges), f"{len(edges)}->{len(out)}")
    check("invariants", invariants(nodes, out) == "", invariants(nodes, out))

    # Wrong parent CLOSER: D at -3um from P, Q at -5um so only 2um from D.
    print("\n=== wrong parent is CLOSER -- what backdiv could not do ===")
    nodes, edges, (p, c, d, q) = build(-3.0, -5.0)
    st0 = {k: 0 for k in KEYS}
    run(src, ns(CLAIMED_DIV_MARGIN_UM=0.0), nodes, edges, st0)
    check("margin 0.0 rejects it", st0["claimed_div_added"] == 0
          and st0["claimed_div_margin_rejected"] > 0,
          f"added={st0['claimed_div_added']} margin_rej={st0['claimed_div_margin_rejected']}")
    st1 = {k: 0 for k in KEYS}
    out1 = run(src, ns(CLAIMED_DIV_MARGIN_UM=-3.0), nodes, edges, st1)
    pairs1 = {(int(e["source_id"]), int(e["target_id"])) for e in out1}
    check("negative margin recovers it", st1["claimed_div_added"] == 1
          and (p, d) in pairs1 and (q, d) not in pairs1,
          f"added={st1['claimed_div_added']}")
    check("invariants", invariants(nodes, out1) == "", invariants(nodes, out1))

    print("\n=== disabled ===")
    nodes, edges, _ = build(-3.0, -12.0)
    st = {k: 0 for k in KEYS}
    out = run(src, ns(CLAIMED_DIV_ENABLE=0), nodes, edges, st)
    check("identity when off",
          sorted((int(e["source_id"]), int(e["target_id"])) for e in out)
          == sorted((int(e["source_id"]), int(e["target_id"])) for e in edges))

    print("\n=== orphans are left to safe-div ===")
    nodes, edges, _ = build(-3.0, 0.0, orphan=True)
    st = {k: 0 for k in KEYS}
    run(src, ns(CLAIMED_DIV_MARGIN_UM=-9.0), nodes, edges, st)
    check("orphan skipped", st["claimed_div_added"] == 0
          and st["claimed_div_orphan_skipped"] > 0,
          f"skipped={st['claimed_div_orphan_skipped']}")

    print("\n=== donor policy (corrected after run 1) ===")
    # A donor whose ONLY child is the daughter: orphaning it is the target case,
    # and v1's guard blocking it is why margin >= -1.0 produced zero steals.
    nodes, edges, _ = build(-3.0, -12.0, donor_spare=False)
    st = {k: 0 for k in KEYS}
    run(src, ns(), nodes, edges, st)
    check("sole-child donor CAN be orphaned", st["claimed_div_added"] == 1,
          f"added={st['claimed_div_added']}")
    st = {k: 0 for k in KEYS}
    run(src, ns(CLAIMED_DIV_ALLOW_ORPHAN_DONOR=0), nodes, edges, st)
    check("v1 policy still selectable", st["claimed_div_added"] == 0
          and st["claimed_div_donor_childless_rejected"] > 0,
          f"rej={st['claimed_div_donor_childless_rejected']}")

    # A donor that is ALREADY forking must never be robbed -- doing so trades a
    # real division for a speculative one, and cost div_tp 7 -> 4 in run 1.
    nodes, edges, _ = build(-3.0, -12.0, donor_spare=True)
    st = {k: 0 for k in KEYS}
    run(src, ns(), nodes, edges, st)
    check("forking donor is never robbed", st["claimed_div_added"] == 0
          and st["claimed_div_donor_forking_rejected"] > 0,
          f"forking_rej={st['claimed_div_donor_forking_rejected']}")

    print("\n=== sister gate ===")
    nodes, edges, _ = build(-3.0, -12.0)
    st = {k: 0 for k in KEYS}
    run(src, ns(CLAIMED_DIV_SISTER_MAX_UM=1.0), nodes, edges, st)
    check("tight sister radius blocks", st["claimed_div_added"] == 0
          and st["claimed_div_sister_rejected"] > 0,
          f"rej={st['claimed_div_sister_rejected']}")

    print(f"\n{checks - failures}/{checks} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

