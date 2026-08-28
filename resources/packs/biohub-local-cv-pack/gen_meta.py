#!/usr/bin/env python3
"""Generate dataset-metadata.json for biohub-local-cv-pack.

Description = README.md verbatim. Schemas are read from the actual CSV headers so
they cannot drift from the files. Per-file descriptions flip the usability
"file information" item at creation time (versioning drops them — fresh create only).
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).parent

FILE_DESCS = {
    "folds_prefix_holdout.csv": "The fold protocol: one row per clean train volume (195). Fold A tunes on the 6bba family (n=126) and evaluates on 44b6 (n=69); fold B reverses. The four public-test twin volumes are flagged in is_public_test_twin and must be excluded from evaluation.",
    "gt_per_volume_stats.csv": "Per-volume ground-truth statistics for all 195 clean train volumes: annotated node/edge counts, the volume-metadata node-count estimate (est), frames spanned, nodes-per-frame level/dispersion/trend, division counts, and frame-to-frame displacement percentiles in anisotropy-scaled units (scale 1.625, 0.40625, 0.40625). disp_p99 is a natural gating radius; est is a natural node budget.",
    "fork162_per_volume_run_stats.csv": "Per-volume pipeline telemetry (77 columns) from our measurement run of a recovered public 0.916-targeting fork variant across the same 195 train volumes: node/edge counts, edge-to-node ratio, division-like sources, gap-closing and motion-relink counters, and per-run timing. A calibration reference for what a 0.915-class pipeline emits per volume.",
    "public_leaderboard_2026-08-20.csv": "Full 2,580-row public leaderboard snapshot downloaded with the Kaggle CLI on 2026-08-20T20:16Z. The 0.915-displayed block spans ranks 332-574 (243 teams); bronze (top 10%, rank 258) sits at displayed 0.917.",
    "leaderboard_timeline.csv": "Dated leaderboard reads showing the 0.915 block's decay: a frozen 0.915 fork entry fell rank 360 to 531 between 2026-08-19 and 2026-08-20 with its score unchanged, while the bronze-line display crossed 0.916 to 0.917. Blank cells were not measured at that read.",
    "score.py": "Local scoring harness for Kaggle kernels: locates the competition's own tracking_cellmot scorer under /kaggle/input, builds the per-volume prediction graph, and reports per-volume and fold-level scores against ground truth.",
    "eval_setup.py": "Shared setup for the harness: paths, volume enumeration, and the public-test twin deny-list.",
    "control.py": "Re-scores an unchanged reference pipeline alongside any candidate run. Require control drift 0.000000 before believing any measured delta.",
    "build_pack.py": "Deterministic builder that derives the fold and statistics CSVs in this pack from the campaign's measured artifacts.",
}

COL_DESCS = {
    "volume": "Volume identifier (family prefix + hash), e.g. 44b6_0c582fdc.",
    "name": "Volume identifier (family prefix + hash).",
    "prefix": "Volume family prefix: 44b6 or 6bba.",
    "fold_A_role": "Role in fold A: tune (6bba) or evaluate (44b6).",
    "fold_B_role": "Role in fold B: tune (44b6) or evaluate (6bba).",
    "is_public_test_twin": "True for the four train volumes that are byte-twins of the public test volumes; exclude from evaluation.",
    "nodes": "Annotated ground-truth nodes in this volume (sparse annotation - not all cells).",
    "edges": "Annotated ground-truth edges (frame-to-frame links).",
    "est": "Volume-metadata estimate of the full number of nodes (estimated_number_of_nodes).",
    "frames_spanned": "Number of frames spanned by the annotations.",
    "t_min": "First annotated frame index.",
    "t_max": "Last annotated frame index.",
    "nodes_per_frame": "Mean annotated nodes per frame.",
    "nodes_per_frame_cv": "Coefficient of variation of nodes per frame.",
    "nodes_per_frame_poisson_cv": "Poisson counting-floor CV for the same mean.",
    "nodes_per_frame_cv_excess_ratio": "Observed CV over the Poisson floor; below ~1 means no exploitable per-frame structure.",
    "nodes_per_frame_growth_ratio_q4_q1": "Last-quartile over first-quartile nodes-per-frame ratio (growth).",
    "nodes_per_frame_trend_spearman": "Spearman correlation of nodes-per-frame against time (blank when undefined).",
    "divisions": "Annotated division events (nodes with two children).",
    "disp_med": "Median frame-to-frame displacement, anisotropy-scaled units.",
    "disp_p95": "95th-percentile displacement.",
    "disp_p99": "99th-percentile displacement (a natural linking gate).",
    "disp_max": "Maximum displacement.",
    "read_utc": "UTC timestamp of the leaderboard read.",
    "board_teams": "Total teams on the public leaderboard at the read.",
    "frozen_0915_fork_rank": "Public rank of a frozen 0.915 fork entry at the read.",
    "bronze_rank": "Rank of the bronze cutoff (top 10%) at the read.",
    "bronze_display_score": "Displayed (3-decimal) score at the bronze cutoff.",
    "block_0915_rank_min": "First rank of the 0.915-displayed block.",
    "block_0915_rank_max": "Last rank of the 0.915-displayed block.",
    "block_0915_teams": "Teams displaying exactly 0.915 at the read.",
    "source": "Where the read comes from.",
    "Rank": "Public leaderboard rank at snapshot time.",
    "TeamId": "Kaggle team id.",
    "TeamName": "Kaggle team display name.",
    "LastSubmissionDate": "Timestamp of the team's last scored submission.",
    "Score": "Displayed public score (3 decimals; Kaggle ranks on full precision).",
    "SubmissionCount": "Number of submissions by the team.",
    "TeamMemberUserNames": "Comma-separated Kaggle usernames on the team.",
}

SCHEMA_FILES = ["folds_prefix_holdout.csv", "gt_per_volume_stats.csv",
                "leaderboard_timeline.csv", "public_leaderboard_2026-08-20.csv"]

resources = []
for path, desc in FILE_DESCS.items():
    entry = {"path": path, "description": desc}
    if path in SCHEMA_FILES:
        with open(HERE / path, newline="", encoding="utf-8-sig") as f:
            header = next(csv.reader(f))
        fields = []
        for col in header:
            fields.append({"name": col,
                           "description": COL_DESCS.get(col, "")})
        entry["schema"] = {"fields": fields}
    resources.append(entry)

meta = {
    "title": "Biohub Local CV Pack: Folds, GT Stats, Scorer",
    "id": "dariushafshar/biohub-local-cv-pack",
    "licenses": [{"name": "CC0-1.0"}],
    "subtitle": "Prefix-holdout folds, per-volume GT stats, scorer harness, board timeline",
    "description": (HERE / "README.md").read_text(),
    "keywords": ["biology", "computer vision", "research", "tabular"],
    "resources": resources,
}

assert len(meta["title"]) <= 50, len(meta["title"])
assert len(meta["description"]) >= 1500
(HERE / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
print("wrote dataset-metadata.json | title", len(meta["title"]), "chars | desc",
      len(meta["description"]), "chars |", len(resources), "resources")
