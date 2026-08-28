"""The two offline validation sets, derived from `train_gt_census.csv`.

Every builder that needs a video list imports from here, so the sets cannot
drift apart between the harness, the prediction cache and the sweep.

Why two tiers
-------------

**Tier A is the public leaderboard.** The GT census (`biohub-gt-census`, run
2026-07-31) found all four `test/*.zarr` movies md5-identical to same-named
`train/*.zarr` movies, and `train/<stem>.geff` exists for each. Scoring the
pipeline on those four stems against train GT reproduces the public LB offline.
It is used as a *measurement oracle*: nothing in the submission path reads GT.

**Tier B is the transfer check.** Tier A is 2127 GT edges and 3 divisions
total -- small enough to overfit in an afternoon. Tier B is a disjoint,
6bba-weighted set with ~35 divisions, and a config ships only if it improves
both.

Why the sets look the way they do
---------------------------------

The metric weights samples by ``w_i = TP + FP + FN``, which tracks ``gt_edges``.
The `44b6` prefix has a median of 209 GT edges and almost no divisions -- both
Tier A `44b6` movies have exactly 2 traced lineages (~50 edges) and zero
divisions -- so `44b6` carries ~6% of the public score. `6bba` carries the rest
and holds 125 of the 151 GT divisions in the whole train split.

That is why the previous harness run measured nothing useful: it used
``BIOHUB_SLICE=":4"``, and the first four videos alphabetically are all `44b6`.
Tier B is therefore 6bba-heavy and division-filtered, and `44b6` is present only
in enough volume to catch a prefix-specific regression.
"""

from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
CENSUS_PATH = HERE / "train_gt_census.csv"

# The four competition `test/` stems. Ordered densest-GT first so a run that
# dies on the GPU clock has still scored the videos that dominate the weight.
TIER_A: tuple[str, ...] = (
    "6bba_05db0fb1",   # 1183 GT edges, 3 divisions -- the only divisions on the public LB
    "6bba_05b6850b",   #  845 GT edges
    "44b6_0113de3b",   #   50 GT edges
    "44b6_0b24845f",   #   49 GT edges
)

TIER_B_N_6BBA = 16
TIER_B_N_44B6 = 8


def load_census(path: Path | None = None) -> list[dict[str, str]]:
    with open(path or CENSUS_PATH, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _int(row: dict[str, str], key: str) -> int:
    """Census cells are strings and a failed video writes gt_nodes=-1."""
    try:
        return int(float(row.get(key) or -1))
    except ValueError:
        return -1


def select_tier_b(
    census: list[dict[str, str]] | None = None,
    n_6bba: int = TIER_B_N_6BBA,
    n_44b6: int = TIER_B_N_44B6,
) -> list[str]:
    """Deterministic Tier B: the highest-weight labelled videos, 6bba-first.

    `6bba` candidates additionally require ``gt_divisions >= 1``. Without that
    filter the division Jaccard is dropped from the score entirely
    (``summarise`` warns and falls back to ``score = adj_edge_jaccard`` when
    ``tp+fp+fn == 0``), and division precision is the term we most need to
    measure. `44b6` is not division-filtered -- only 21 of them have any, and
    they are there to catch prefix regressions, not to carry the estimate.

    Sorting by ``gt_edges`` descending is not a beauty contest: ``gt_edges`` is
    very nearly the metric's per-sample weight, so it buys the most stable
    estimate per GPU-minute. Ties break on the stem for reproducibility.
    """
    rows = census if census is not None else load_census()
    excluded = set(TIER_A)

    def pick(prefix: str, count: int, require_divisions: bool) -> list[str]:
        pool = [
            row for row in rows
            if row.get("prefix") == prefix
            and row["dataset"] not in excluded
            and _int(row, "gt_nodes") > 0
            and _int(row, "gt_edges") > 0
            and (not require_divisions or _int(row, "gt_divisions") >= 1)
        ]
        pool.sort(key=lambda row: (-_int(row, "gt_edges"), row["dataset"]))
        return [row["dataset"] for row in pool[:count]]

    return pick("6bba", n_6bba, True) + pick("44b6", n_44b6, False)


def resolve(spec: str) -> list[str]:
    """Turn a --datasets spec into a concrete, de-duplicated stem list.

    Accepts ``tier_a`` / ``tier_b`` / ``all``, or an explicit comma-separated
    list of stems for a one-off run.
    """
    key = spec.strip().lower()
    if key in ("tier_a", "tiera", "public"):
        return list(TIER_A)
    if key in ("tier_b", "tierb", "transfer"):
        return select_tier_b()
    if key == "all":
        stems = list(TIER_A) + select_tier_b()
    else:
        stems = [s.strip() for s in spec.split(",") if s.strip()]
        if not stems:
            raise ValueError(f"--datasets {spec!r} resolves to no videos")

    seen: set[str] = set()
    return [s for s in stems if not (s in seen or seen.add(s))]


def summarise(stems: list[str], census: list[dict[str, str]] | None = None) -> dict:
    """GT totals for a stem list -- the sanity check before spending GPU time."""
    rows = {row["dataset"]: row for row in (census if census is not None else load_census())}
    known = [rows[s] for s in stems if s in rows]
    return {
        "videos": len(stems),
        "known": len(known),
        "missing": [s for s in stems if s not in rows],
        "gt_edges": sum(_int(r, "gt_edges") for r in known),
        "gt_divisions": sum(_int(r, "gt_divisions") for r in known),
        "prefixes": {
            prefix: sum(1 for r in known if r.get("prefix") == prefix)
            for prefix in sorted({r.get("prefix", "?") for r in known})
        },
    }


if __name__ == "__main__":
    for name in ("tier_a", "tier_b"):
        stems = resolve(name)
        print(f"{name}: {summarise(stems)}")
        for stem in stems:
            print(f"    {stem}")
