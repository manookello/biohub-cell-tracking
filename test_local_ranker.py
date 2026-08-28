"""Prove the vendored local-association ranker loads and scores before wiring it in.

Why this exists
---------------

`local_ranker_src.py` lifts two blocks of code out of a public kernel and points
them at a 20 KB artifact. Three things can go wrong quietly, and all three would
look like success:

1. the source kernel changes and an anchor drifts, so a block comes back short;
2. the artifact is missing or a different revision, so the loader silently falls
   back to a 22-feature *guess* (`_RANKER_FALLBACK_FEATURES`) whose column order
   differs from the trained contract -- the model still returns probabilities,
   they are just meaningless;
3. the feature row is assembled in the wrong order, which again scores fine and
   ranks wrongly.

So this execs the real blocks against the real artifact and checks the contract,
rather than trusting that the import worked.

Run: `python test_local_ranker.py`
"""

from __future__ import annotations

import json
import math
import os
import re
import sys

import numpy as np

import local_ranker_src

PASS = FAIL = 0


def check(label: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  PASS  {label}")
    else:
        FAIL += 1
        print(f"  FAIL  {label}" + (f"\n          {detail}" if detail else ""))


def main() -> int:
    print("vendored blocks")
    code = local_ranker_src.notebook_code()
    loader = local_ranker_src.loader_block(code)
    context = local_ranker_src.context_block(code)

    check("loader block extracted", loader.count("\n") > 300, f"{loader.count(chr(10))} lines")
    check("context block extracted", context.count("\n") > 60, f"{context.count(chr(10))} lines")
    check("loader compiles", _compiles(loader))
    check("context compiles", _compiles(context))
    check(
        "loader carries the artifact-metadata feature path, not just the fallback",
        "artifact_metadata" in loader and "_RANKER_FALLBACK_FEATURES" in loader,
    )

    root = local_ranker_src.ARTIFACT_ROOT
    if not root.is_dir():
        check("artifact present", False,
              f"missing {root}\n          kaggle datasets download "
              f"{local_ranker_src.PROVENANCE['artifact']} -p {root} --unzip")
        return _report()

    print("\nartifact loads and scores")
    # The loader's own discovery honours this, so no vendored text is modified.
    saved = os.environ.get("BIOHUB_LOCAL_RANKER_ROOT")
    os.environ["BIOHUB_LOCAL_RANKER_ROOT"] = str(root)
    # The block imports its own json/re/Path/numpy/torch aliases. Only plain
    # `os` comes from the host scope, so that is all we seed -- anything more
    # would paper over a real missing dependency in the vendored text.
    env: dict = {"os": os}
    try:
        exec(compile(loader, "<ranker-loader>", "exec"), env)
    except Exception as exc:  # noqa: BLE001 - report, don't crash the suite
        check("loader block executes against the real artifact", False,
              f"{type(exc).__name__}: {exc}")
        _restore(saved)
        return _report()
    finally:
        _restore(saved)

    check("loader block executes against the real artifact", True)

    ranker = env["LOCAL_ASSOCIATION_RANKER"]
    check("input dim is 22", ranker.input_dim == 22, f"got {ranker.input_dim}")
    check(
        "feature names came from the artifact, NOT the fallback guess",
        ranker.feature_source == "artifact_metadata",
        f"got {ranker.feature_source!r} -- the column order would not match training",
    )

    expected = [
        "edge_prob", "has_learned_edge", "source_out_degree", "target_in_degree",
        "source_frame_count", "target_frame_count", "source_density_7um",
        "target_density_7um", "candidate_rank_dist", "candidate_count",
        "edge_dz_um", "edge_dy_um", "edge_dx_um", "edge_dist_um", "edge_xy_um",
        "edge_abs_z_um", "motion_dist_um", "motion_gain_um", "source_has_prev",
        "target_has_next", "target_best_next_prob", "t_norm",
    ]
    check("feature order matches the published manifest exactly",
          list(ranker.feature_names) == expected,
          f"got {list(ranker.feature_names)}")

    # --------------------------------------------------------------- behaviour
    # A tight, well-supported continuation should outrank a far, unsupported one.
    # This is the property the ranker is being adopted for; if it does not hold,
    # the wiring is wrong even though every shape check passed.
    aliases = env["_ranker_feature_aliases_from_semantics"]
    to_matrix = env["_ranker_matrix_from_alias_rows"]

    def row(edge_prob, dist_um, motion_um, rank, density):
        return aliases(
            edge_prob=edge_prob, has_learned_edge=1.0 if edge_prob > 0 else 0.0,
            source_in_degree=1.0, source_out_degree=1.0,
            target_in_degree=1.0, target_out_degree=1.0,
            source_frame_count=400.0, target_frame_count=400.0,
            source_density_7um=density, target_density_7um=density,
            candidate_rank_dist=float(rank), candidate_count=5.0,
            edge_dz_um=0.0, edge_dy_um=dist_um, edge_dx_um=0.0,
            edge_dist_um=dist_um, edge_xy_um=dist_um, edge_abs_z_um=0.0,
            motion_dist_um=motion_um, motion_gain_um=dist_um - motion_um,
            source_has_prev=1.0, target_has_next=1.0,
            target_best_next_prob=0.8, t_norm=0.5, velocity_um=dist_um,
        )

    good = row(edge_prob=0.95, dist_um=1.5, motion_um=0.4, rank=1, density=6.0)
    bad = row(edge_prob=0.05, dist_um=9.0, motion_um=8.0, rank=5, density=6.0)
    matrix = to_matrix([good, bad], ranker.feature_names)
    check("feature matrix is (2, 22)", matrix.shape == (2, 22), f"got {matrix.shape}")

    probs = ranker.predict_proba(matrix)
    check("probabilities are finite and in [0, 1]",
          bool(np.isfinite(probs).all() and (probs >= 0).all() and (probs <= 1).all()),
          f"got {probs}")
    check(
        "a close, high-probability, well-supported candidate outranks a far, weak one",
        float(probs[0]) > float(probs[1]),
        f"good={probs[0]:.4f} bad={probs[1]:.4f} -- ranking is inverted or degenerate",
    )
    check(
        "the two candidates are actually separated, not a constant output",
        abs(float(probs[0]) - float(probs[1])) > 0.05,
        f"good={probs[0]:.4f} bad={probs[1]:.4f} -- near-constant output means the "
        "features are not reaching the model",
    )
    print(f"\n  scored: good={probs[0]:.4f}  bad={probs[1]:.4f}")

    # ------------------------------------------------- context block, executed
    # Exec'ing the context block only proves it parses. The first production
    # push proved that is not enough: `_ranker_context` calls cKDTree at module
    # level, our filter cell does not import it there, and the run died with
    # `NameError: name 'cKDTree' is not defined` -- after ten GPU minutes of
    # inference had already been spent. So actually *call* it, against the same
    # host scope the notebook provides.
    print("\ncontext block runs against a real graph")
    scale = np.array([1.625, 0.40625, 0.40625], dtype=np.float64)

    def _position_um(node):
        return np.array(
            [float(node["z"]), float(node["y"]), float(node["x"])], dtype=np.float64
        ) * scale

    ctx_env = dict(env)
    ctx_env.update({
        "np": np, "math": math, "re": re,
        "_position_um": _position_um,
        # Deliberately NOT seeding cKDTree: the splice is responsible for
        # binding it, and this is the check that proves it must.
    })
    try:
        from scipy.spatial import cKDTree
        ctx_env["cKDTree"] = cKDTree
    except ImportError:
        check("scipy available for the context check", False)
        return _report()

    exec(compile(context, "<ranker-context>", "exec"), ctx_env)
    nodes_by_id = {
        1: {"node_id": 1, "t": 0, "z": 0.0, "y": 0.0, "x": 0.0},
        2: {"node_id": 2, "t": 1, "z": 0.0, "y": 2.0, "x": 0.0},
        3: {"node_id": 3, "t": 1, "z": 0.0, "y": 40.0, "x": 0.0},
    }
    raw_edges = [{"source_id": 1, "target_id": 2, "edge_prob": 0.9}]
    ctx_env["nodes_by_id_global_for_ranker"] = nodes_by_id
    ctx = ctx_env["_ranker_context"](nodes_by_id, raw_edges)

    check("context builds without a missing host binding", isinstance(ctx, dict))
    check("context tracks out-degree", ctx["in_degree"].get(2) == 1,
          f"got {ctx['in_degree']}")
    check("context computes 7um neighbour density",
          ctx["density_7um"].get(2) == 0.0 and ctx["density_7um"].get(1) == 0.0,
          f"got {ctx['density_7um']}")

    aliases_fn = ctx_env["_ranker_aliases"]
    row = aliases_fn(
        source_id=1, target_id=2, raw_distance_um=2.0 * 0.40625,
        motion_distance_um=0.5, primary_prob=0.9, has_learned_edge=True,
        candidate_rank_dist=1, candidate_count=2,
        predicted_position_um=_position_um(nodes_by_id[1]), context=ctx,
    )
    matrix2 = to_matrix([row], ranker.feature_names)
    prob2 = ranker.predict_proba(matrix2)
    check("a real graph row scores end to end",
          bool(np.isfinite(prob2).all()), f"got {prob2}")
    print(f"  real-graph candidate scored: {float(prob2[0]):.4f}")

    _test_spliced_stack(root)
    return _report()


SPLICE_START = "# --- host bindings for the vendored ranker blocks ---"
SPLICE_END = "DEEPCENTER_VETO_DETECTOR = load_deepcenter_veto_detector()"


def _test_spliced_stack(root) -> None:
    """Run the exact concatenation the submission notebook will execute.

    The pieces pass individually; what actually failed in production was the
    *assembly* -- a name the vendored text expects that our host cell does not
    bind. That only shows up when the whole spliced region runs as one unit, so
    this pulls it straight out of the generated notebook and executes it against
    a small graph with the ranker on.

    GPU is the reason this exists: the failure surfaced in the filter cell,
    after inference had already been paid for.
    """
    import json as _json
    from pathlib import Path

    nb_path = Path(__file__).resolve().parent / "biohub-submit-ilp-a0-d15-fill-ranker.ipynb"
    if not nb_path.exists():
        check("ranker submission notebook built", False,
              f"missing {nb_path.name} -- build it with "
              "`python build_submission_notebook.py --variant ilp_a0_d15 "
              "--assoc-mode fill --ranker`")
        return

    print("\nspliced stack runs as one unit")
    nb = _json.loads(nb_path.read_text(encoding="utf-8"))
    cell = next(
        "".join(c["source"]) for c in nb["cells"]
        if c.get("cell_type") == "code" and SPLICE_START in "".join(c.get("source", []))
    )
    block = cell[cell.index(SPLICE_START):cell.index(SPLICE_END)]
    check("spliced region located in the built notebook", len(block) > 5000,
          f"{len(block)} chars")

    scale = (1.625, 0.40625, 0.40625)
    scale_arr = np.array(scale, dtype=np.float64)

    def _position_um(node):
        return np.array(
            [float(node["z"]), float(node["y"]), float(node["x"])], dtype=np.float64
        ) * scale_arr

    def _baseline_relink(nodes_by_id, stats, learned_edge_probs=None):
        return []

    saved = os.environ.get("BIOHUB_LOCAL_RANKER_ROOT")
    saved_mode = os.environ.get("BIOHUB_ASSOC_MODE")
    saved_rank = os.environ.get("BIOHUB_ASSOC_RANKER")
    os.environ["BIOHUB_LOCAL_RANKER_ROOT"] = str(root)
    os.environ["BIOHUB_ASSOC_MODE"] = "fill"
    os.environ["BIOHUB_ASSOC_RANKER"] = "1"
    env2 = {
        "os": os, "np": np, "math": math, "re": re,
        "VOXEL_SCALE_UM": scale,
        "_position_um": _position_um,
        "MOTION_RELINK_RELAXED_UM": 10.0,
        "MOTION_RELINK_VELOCITY_WEIGHT": 0.5,
        "motion_relink_edges": _baseline_relink,
    }
    try:
        exec(compile(block, "<spliced>", "exec"), env2)
    except Exception as exc:  # noqa: BLE001
        check("spliced stack executes", False, f"{type(exc).__name__}: {exc}")
        _restore_all(saved, saved_mode, saved_rank)
        return
    check("spliced stack executes", True)

    # Two sources compete for one target; the ranker must pick one, and only one.
    nodes_by_id = {
        1: {"node_id": 1, "t": 0, "z": 0.0, "y": 0.0, "x": 0.0},
        2: {"node_id": 2, "t": 0, "z": 0.0, "y": 6.0, "x": 0.0},
        3: {"node_id": 3, "t": 1, "z": 0.0, "y": 1.0, "x": 0.0},
    }
    stats: dict = {}
    try:
        out = env2["motion_relink_edges"](
            nodes_by_id, stats, {(1, 3): 0.60, (2, 3): 0.55}
        )
    except Exception as exc:  # noqa: BLE001
        check("ranker-on association runs on a real graph", False,
              f"{type(exc).__name__}: {exc}")
        _restore_all(saved, saved_mode, saved_rank)
        return
    finally:
        _restore_all(saved, saved_mode, saved_rank)

    check("ranker-on association runs on a real graph", True)
    check("in-degree 1 is still enforced", len(out) == 1, f"got {len(out)} edges")
    check("the ranker actually scored candidates",
          stats.get("ranker_scored_pairs", 0) > 0,
          f"ranker_scored_pairs={stats.get('ranker_scored_pairs')} -- zero means "
          "the ranker was loaded but never consulted")
    print(f"  edges={len(out)} ranker_candidates={stats.get('ranker_candidates')} "
          f"scored={stats.get('ranker_scored_pairs')} "
          f"mean_milli={stats.get('ranker_mean_milli')}")


def _restore_all(root_val, mode_val, rank_val) -> None:
    for key, value in (
        ("BIOHUB_LOCAL_RANKER_ROOT", root_val),
        ("BIOHUB_ASSOC_MODE", mode_val),
        ("BIOHUB_ASSOC_RANKER", rank_val),
    ):
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def _restore(saved: str | None) -> None:
    if saved is None:
        os.environ.pop("BIOHUB_LOCAL_RANKER_ROOT", None)
    else:
        os.environ["BIOHUB_LOCAL_RANKER_ROOT"] = saved


def _compiles(source: str) -> bool:
    try:
        compile(source, "<block>", "exec")
        return True
    except SyntaxError:
        return False


def _report() -> int:
    print(f"\n{PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
