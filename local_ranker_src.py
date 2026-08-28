"""The public local-association ranker, vendored out of the notebook that uses it.

What this is
------------

`pilkwang/biohub-local-association-ranker-unet300-v1` is a 20 KB MLP
(22 -> 64 -> 32 -> 1, LayerNorm, val score 0.978) that scores a *candidate
association* between a node at t and a node at t+1. Its 22 features are all
derived from the prediction graph and node geometry -- no imagery, no U-Net, no
GPU:

    edge_prob, has_learned_edge, source_out_degree, target_in_degree,
    source_frame_count, target_frame_count, source_density_7um,
    target_density_7um, candidate_rank_dist, candidate_count,
    edge_d{z,y,x}_um, edge_dist_um, edge_xy_um, edge_abs_z_um,
    motion_dist_um, motion_gain_um, source_has_prev, target_has_next,
    target_best_next_prob, t_norm

Why it matters here
-------------------

Our own measurement says dense-region association is where the score is lost:
on `6bba_05db0fb1` (55.6% of the public leaderboard weight) we emit 131 edge
false positives with a nearest-neighbour spacing of 7.45 um against a 10 um
gate, so several candidates fit geometrically and the tie-break decides. That
tie-break is currently `motion + 0.05*raw - 1.0*prob`, where every alternative
scores `prob = 0.0` by construction. This ranker is a learned replacement for
exactly that decision, and it needs no GPU.

Why vendored rather than reimplemented
--------------------------------------

The feature contract is exact and order-sensitive; a silently mismatched column
would degrade the score while looking like it worked. So the text is extracted
verbatim from the published notebook rather than rewritten, the same way
`dual_seed_patches.json` vendors its patches and `official_metrics.py` vendors
the scorer.

And rather than keeping a *copy*, the blocks are extracted from the pulled
notebook on demand. The pulled kernel is the single source of truth, so there is
no second artifact to drift -- the same reason `test_predict_patches.py` reads
the predict script straight out of `archive.zip`.

Provenance is recorded in `PROVENANCE`; `test_local_ranker.py` asserts the
anchors still match and that the artifact loads and scores.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

# The kernel the ranker code is lifted from, and the artifact it loads.
PROVENANCE = {
    "code_source": "yusuketogashi/no-hack-biohub-cell-another-approch-3rd",
    "code_source_url": (
        "https://www.kaggle.com/code/yusuketogashi/no-hack-biohub-cell-another-approch-3rd"
    ),
    "code_author_public_lb": 0.918,   # rank 113 of 2580 on 2026-08-20
    "artifact": "pilkwang/biohub-local-association-ranker-unet300-v1",
    "artifact_author_public_lb": 0.921,  # rank 89 of 2580 on 2026-08-20
    "retrieved": "2026-08-27",
    "note": (
        "Two independent teams above us on the leaderboard use this artifact. "
        "That is stronger evidence than our own offline metric, which on "
        "2026-08-27 transferred only 4.1% of a measured +0.0246 tier-A gain to "
        "the leaderboard."
    ),
}

NOTEBOOK = (
    HERE / "resources" / "notebooks" / "no-hack-biohub-cell-another-approch-3rd"
    / "no-hack-biohub-cell-another-approch-3rd.ipynb"
)

# Vendored artifact, downloaded alongside the notebook.
ARTIFACT_ROOT = HERE / "resources" / "packs" / "local-association-ranker"

# (start_anchor, end_anchor) -- both must appear exactly once.
# Starts at the block's own aliased imports (json/re/Path/numpy/torch) so the
# text is self-contained. Only plain `os` is left to the host scope -- the
# notebook imports it at the top and the loader reads BIOHUB_LOCAL_RANKER_ROOT
# from it. Deliberately starts *after* the kernel's `from __future__ import
# annotations`, which is only legal at the head of a compiled unit.
_LOADER_ANCHORS = (
    "import json as _ranker_json",
    "print('Local association semantic feature preflight: PASS')",
)
_CONTEXT_ANCHORS = (
    "def _ranker_norm_name(value: str) -> str:",
    "return _ranker_matrix_from_alias_rows(alias_rows, LOCAL_ASSOCIATION_RANKER.feature_names)",
)


def notebook_code(path: Path | None = None) -> str:
    """Every code cell of the source kernel, concatenated."""
    nb_path = path or NOTEBOOK
    if not nb_path.exists():
        raise SystemExit(
            f"missing {nb_path}.\n"
            "  Pull it first:\n"
            "    kaggle kernels pull yusuketogashi/no-hack-biohub-cell-another-approch-3rd "
            "-p resources\\notebooks\\no-hack-biohub-cell-another-approch-3rd -m"
        )
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    return "\n".join(
        "".join(cell.get("source", []))
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
    )


def _slice_between(code: str, start: str, end: str, label: str) -> str:
    """Text from `start` through `end`, refusing anything ambiguous.

    Both anchors must occur exactly once. A duplicated anchor would silently
    take the wrong span, and a missing one would hand back an empty block that
    imports cleanly and scores nothing -- both failures look like success.
    """
    for anchor, name in ((start, "start"), (end, "end")):
        count = code.count(anchor)
        if count != 1:
            raise SystemExit(
                f"{label}: {name} anchor occurs {count} times, expected exactly 1:\n"
                f"  {anchor!r}\n"
                "  The source kernel changed -- re-pull it and re-check the anchors."
            )
    head = code.index(start)
    tail = code.index(end) + len(end)
    if tail <= head:
        raise SystemExit(f"{label}: end anchor precedes start anchor")
    return code[head:tail]


def loader_block(code: str | None = None) -> str:
    """Artifact discovery, the MLP, the 22-feature contract, and a self-probe.

    Ends with the notebook's own preflight, which scores three synthetic rows
    and asserts the shapes. Keeping that is deliberate: it turns a wrong or
    missing artifact into an immediate failure instead of a quiet degradation.
    """
    return _slice_between(code or notebook_code(), *_LOADER_ANCHORS, label="loader")


def context_block(code: str | None = None) -> str:
    """Per-graph feature construction: `_ranker_context` / `_ranker_aliases`.

    `_ranker_context` walks the graph once per video to build in/out degrees,
    per-frame id lists, micron positions, 7 um neighbour densities and the best
    outgoing probability per node. `_ranker_aliases` turns one candidate pair
    into the 22-feature row.

    Note it closes over a global the host notebook defines,
    `nodes_by_id_global_for_ranker`; whatever embeds this must bind it.
    """
    return _slice_between(code or notebook_code(), *_CONTEXT_ANCHORS, label="context")


if __name__ == "__main__":
    code = notebook_code()
    loader = loader_block(code)
    context = context_block(code)
    print(f"source kernel : {PROVENANCE['code_source']}")
    print(f"artifact      : {PROVENANCE['artifact']}")
    print(f"loader block  : {loader.count(chr(10)) + 1} lines")
    print(f"context block : {context.count(chr(10)) + 1} lines")
    print(f"artifact root : {ARTIFACT_ROOT} (exists={ARTIFACT_ROOT.is_dir()})")
