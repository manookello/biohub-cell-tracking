#!/usr/bin/env python3
"""Build the biohub-local-cv-pack dataset files from already-verified campaign artifacts.

Deterministic; no network. Inputs:
  /tmp/gtstats-out/gt_stats.json          (output of kernel dariushafshar/golem-biohub-gtstats v2)
  ./fork162_per_volume_run_stats.csv      (staged from /tmp/fcv2/run_stats.csv)
  ./public_leaderboard_2026-08-20.csv     (staged from the 2026-08-20T20:16Z CLI download)
Outputs (in cwd): gt_per_volume_stats.csv, folds_prefix_holdout.csv, leaderboard_timeline.csv
"""
import csv
import json
import math

TWINS = {"44b6_0113de3b", "44b6_0b24845f", "6bba_05b6850b", "6bba_05db0fb1"}

with open("/tmp/gtstats-out/gt_stats.json") as f:
    gt = json.load(f)
per = gt["per_dataset"]
assert len(per) == 195, f"expected 195 clean train volumes, got {len(per)}"

# 1. gt_per_volume_stats.csv -----------------------------------------------
cols = ["name", "prefix", "nodes", "edges", "est", "frames_spanned", "t_min", "t_max",
        "nodes_per_frame", "nodes_per_frame_cv", "nodes_per_frame_poisson_cv",
        "nodes_per_frame_cv_excess_ratio", "nodes_per_frame_growth_ratio_q4_q1",
        "nodes_per_frame_trend_spearman", "divisions",
        "disp_med", "disp_p95", "disp_p99", "disp_max"]
with open("gt_per_volume_stats.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(cols + ["is_public_test_twin"])
    for r in sorted(per, key=lambda r: r["name"]):
        row = []
        for c in cols:
            v = r.get(c)
            if isinstance(v, float) and math.isnan(v):
                v = ""
            row.append(v)
        w.writerow(row + [r["name"] in TWINS])

# 2. folds_prefix_holdout.csv ----------------------------------------------
# Fold A: tune on 6bba (n=126), evaluate on 44b6 (n=69). Fold B reverses.
with open("folds_prefix_holdout.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["volume", "prefix", "fold_A_role", "fold_B_role", "is_public_test_twin"])
    n44 = n6b = 0
    for r in sorted(per, key=lambda r: r["name"]):
        p = r["prefix"]
        if p == "44b6":
            n44 += 1
            a, b = "evaluate", "tune"
        else:
            n6b += 1
            a, b = "tune", "evaluate"
        w.writerow([r["name"], p, a, b, r["name"] in TWINS])
    assert (n44, n6b) == (69, 126), (n44, n6b)

# 3. leaderboard_timeline.csv ----------------------------------------------
# Only fully-sourced reads; blank = not measured at that read.
rows = [
    # read_utc, board_teams, fork_rank_at_frozen_0915, bronze_rank, bronze_display, block_rank_min, block_rank_max, block_teams, source
    ["2026-08-19T06:00Z", 2514, 360, 251, 0.916, "", "", "", "full-leaderboard CSV pull (campaign ledger)"],
    ["2026-08-20T15:30Z", 2576, 421, "", 0.917, "", "", "", "full-leaderboard CSV pull (campaign ledger)"],
    ["2026-08-20T20:16Z", 2580, 531, 258, 0.917, 332, 574, 243, "public_leaderboard_2026-08-20.csv (included)"],
]
with open("leaderboard_timeline.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["read_utc", "board_teams", "frozen_0915_fork_rank", "bronze_rank",
                "bronze_display_score", "block_0915_rank_min", "block_0915_rank_max",
                "block_0915_teams", "source"])
    w.writerows(rows)

print("built: gt_per_volume_stats.csv folds_prefix_holdout.csv leaderboard_timeline.csv")
