# Pipeline loss budget and learned-component inventory (0.953 -> 0.970)

Scope: local project files only (memory notes, CLAUDE.md, baselines/, kaggle_out/, git log, builder sources). Metric: `score = adjusted_edge_jaccard + 0.1 * division_jaccard`, with `adj = max(0, J * (1 - 0.1 * (N_pred - N_total)/N_total))`. Adjusted edge Jaccard is averaged per video, weighted by `TP+FP+FN`. Division Jaccard is pooled over all videos. Sources: [official_metrics.py](D:/Biohub%20Prediction/official_metrics.py) (lines 419-448, 499-530) and [biohub-scoring-levers.md](C:/Users/OKELLO/.claude/projects/D--Biohub-Prediction/memory/biohub-scoring-levers.md).

Path abbreviations: `MEM/` = `C:\Users\OKELLO\.claude\projects\D--Biohub-Prediction\memory\`; `KO/` = `D:\Biohub Prediction\kaggle_out\`.

**Important caveat on the baseline:** no local measurement exists of the 0.953 pipeline itself. Its notebook sets `BIOHUB_VALIDATOR_ENABLE=0`, and no 0.953 kernel output was downloaded to `kaggle_out/` ([baselines/baseline-0953-v1284.ipynb](D:/Biohub%20Prediction/baselines/baseline-0953-v1284.ipynb) cell 0). Every held-out decomposition below comes from the 0.947 lineage it forks. On the LB, the 0.953 is +0.006 over that lineage.

---

## Q1. Where exactly is the remaining score lost? (quantitative loss budget)

### Takeaway
On competition films, the edge term accounts for most of the loss (edge Jaccard ~0.90-0.92). About 76-87% of edge-error units come from **association errors**, and detection misses supply the rest. In an association error the parent is linked to a neighbouring cell about 6.6-7.5 µm from the true daughter, and each one costs 1 FN plus 1-2 FPs. Division Jaccard sits at only 0.11-0.23, so the division term is worth roughly +0.03-0.08 of ceiling. On unseen imaging (the honest Zebrahub zs05 crops) the picture flips: **detection misses dominate** (25% of GT edges lost), and divisions are essentially zero.

### Cited findings

**Reference measurements (0.947 lineage, held-out train films; weights memorised, see Q3)**
- Pinned 0.947 validator, 8 films (4x 44b6, 4x 6bba): proxy 0.94904 = adj_edge 0.92596 + 0.1 x divJ 0.2308, divisions tp/fp/fn 3/1/9. The LB for the same config is 0.947, so the proxy runs about 0.002 optimistic — [MEM/biohub-0947-funnel-saturated.md](C:/Users/OKELLO/.claude/projects/D--Biohub-Prediction/memory/biohub-0947-funnel-saturated.md); [git ec1c286]
- The same 8 films pooled (my aggregation of `config=base` rows): edge TP 5535, FP 246, FN 216. The FN split is 79 lost to detection and 137 fragmented, with 0 wrong-association edges. Raw edge J = 0.9230, weighted adj = 0.92596, T_pred/T_true = 0.905 — [KO/0947-pinned/validator_results.csv](D:/Biohub%20Prediction/kaggle_out/0947-pinned/validator_results.csv)
- Divdump, 102 held-out train films (stock 0.947 pipeline), by embryo — [KO/divdump/divdump/validator_results.csv](D:/Biohub%20Prediction/kaggle_out/divdump/divdump/validator_results.csv):
  - 44b6 (29 films): TP 7296, FP 473, FN 383 (99 detection + 284 fragmented), wrong-association 9. adj_w 0.9081. Divisions 7/16/19 (J 0.167). T_pred/T_true 0.752.
  - 6bba (73 films): TP 59864, FP 3197, FN 3243 (1473 detection + 1770 fragmented), wrong-association 76. adj_w 0.9031. Divisions 19/49/103 (J 0.111). T_pred/T_true 1.031.
  - Pooled proxy 0.9159, divisions 26/65/122 — [MEM/biohub-own-datasets-plan.md](C:/Users/OKELLO/.claude/projects/D--Biohub-Prediction/memory/biohub-own-datasets-plan.md)
- Error definitions used by those columns: `lost_to_detection` = a GT edge with an endpoint that has no matched prediction; `fragmented` = both endpoints matched but the edge is absent; `wrong_association` = a predicted edge between two matched nodes that is not a GT edge — [biohub-detprobe.ipynb](D:/Biohub%20Prediction/biohub-detprobe.ipynb) (the `decompose_errors` source around line 2132)
- An edge FP counts only when its source matches a GT node that has a GT child, or its target matches a GT node that has a GT parent. Edges that continue past an annotated track's end or start are **not** penalised. The notebook's `compute_edge_confusion` and the official `pred_valid = out_valid | in_valid` agree on this — [official_metrics.py](D:/Biohub%20Prediction/official_metrics.py) lines 155-195; [baselines/baseline-0947-harmonic-fusion.ipynb](D:/Biohub%20Prediction/baselines/baseline-0947-harmonic-fusion.ipynb) cell 8

**New decomposition, derived for this note.** I read the 102 divdump final graphs plus `gt.pkl.gz` with `eval_division_holdout.Dump` and matched them with the notebook's own `match_nodes_bipartite` at 7 µm. The FP counts reproduce the validator: 44b6 = 473 exactly, 6bba = 3217 vs 3197. Sources: [KO/divdump/divdump/final/](D:/Biohub%20Prediction/kaggle_out/divdump/divdump/final), [gt.pkl.gz](D:/Biohub%20Prediction/kaggle_out/divdump/divdump/gt.pkl.gz), [eval_division_holdout.py](D:/Biohub%20Prediction/eval_division_holdout.py).
- 44b6 FPs, 473 in total:
  - 235: a matched GT parent linked to an unmatched node while its true child exists.
  - 229: an unmatched node linked into a matched GT child that has a GT parent.
  - 9: both endpoints matched, wrong pair.
  - Of the 284 fragmented FNs, 225 have a parent holding a different child and 59 have a parent with no child (a broken track).
- 6bba FPs: 1571 parent-side, 1570 child-side, 76 both-matched. Of the 1770 fragmented FNs, 1377 have the parent holding another child and 393 have none.
- Detection FNs: 44b6 has 65 with a missing parent and 34 with a missing child; 6bba has 1083 and 390.
- Where the parent links to the wrong node, the true GT child **is detected and matched to another predicted node** in 92% of cases on 44b6 and 84% on 6bba. The wrongly chosen node sits a median **6.59 µm** (44b6) / **7.52 µm** (6bba) from the true child, with only 6% / 4% closer than 4 µm. These are **swaps onto neighbouring cells, not duplicate detections**. (derived, same sources)
- Position error of matched detections (median / p90 / p99): 44b6 1.40 / 3.29 / 6.21 µm; 6bba 1.70 / 3.48 / 6.04 µm. About 6% of matches are more than 4 µm off. (derived, same sources)
- Error units on 44b6: association accounts for 284 FN + ~464 FP (~87%) and detection for 99 FN. On 6bba: association ~1770 FN + ~3141 FP (~76%) and detection 1473 FN (~23%). (derived from the counts above)

**Ceilings on the edge term** (raw edge J, all else held fixed; my arithmetic on the counts above)

| set | J now | all FP removed | all detection FN fixed | all fragmented FN fixed (FPs kept) | half of detection FN fixed | half of fragmented FN fixed (FPs kept) |
|---|---|---|---|---|---|---|
| pinned 8 (0.947) | 0.9230 | +0.0395 | +0.0132 | +0.0228 | +0.0066 | +0.0114 |
| divdump 44b6 | 0.8950 | +0.0551 | +0.0121 | +0.0348 | +0.0061 | +0.0174 |
| divdump 6bba | 0.9029 | +0.0457 | +0.0222 | +0.0267 | +0.0111 | +0.0133 |
| zs05 crops (honest) | 0.6561 | +0.0559 | +0.2298 | +0.0356 | +0.1149 | +0.0178 |

Because each mislink also carries ~1.6 FPs, fixing half the fragmented FNs **together with their paired FPs** is worth about +0.022 on the pinned 8 (tp 5603 / fp 178 / fn 147 → J 0.945). That alone exceeds the 0.017 gap to 0.970. (derived)

**Unseen imaging (honest for every model)**
- zs05 crops, 16 of them, shipped secondary at 0.965: proxy 0.6471, edge TP 72217, FP 8637, FN 29210. Of the FNs, **25288 are lost to detection** and 3922 are fragmented. Wrong-association 3410. T_pred/T_true 1.134. Divisions 2/27/778 — [KO/unetgate/gate/summary.csv](D:/Biohub%20Prediction/kaggle_out/unetgate/gate/summary.csv), [rows.csv](D:/Biohub%20Prediction/kaggle_out/unetgate/gate/rows.csv)
- All four Zebrahub embryos on the stock 0.947 pipeline: adj_w zs01 0.425, zs03 0.682, zs04 0.466, zs05 0.647. Detection loss dominates the FNs everywhere (e.g. zs04: 42032 of 46249). Divisions total 5/76/1676 — [KO/divdump_crops/validator_results.csv](D:/Biohub%20Prediction/kaggle_out/divdump_crops/validator_results.csv); [MEM/biohub-own-datasets-plan.md]
- Lowering the detection threshold on zs05 helps monotonically: 0.95 +0.0093, 0.92 +0.0189, 0.88 +0.0243, 0.80 +0.0301, every CI above 0 — [KO/unetgate_calib/gate/summary.csv](D:/Biohub%20Prediction/kaggle_out/unetgate_calib/gate/summary.csv); [git 22a9c54]
- On memorised films the same move hurts. det 0.88 on the 8 pinned films: proxy 0.94478 vs 0.94904 (-0.0043, all in adj_edge), T_pred/T_true 0.905 → 0.946. The LB went 0.947 → 0.946 — [KO/0947-det880/validator_results.csv](D:/Biohub%20Prediction/kaggle_out/0947-det880/validator_results.csv); [MEM/biohub-0953-v1284-head.md](C:/Users/OKELLO/.claude/projects/D--Biohub-Prediction/memory/biohub-0953-v1284-head.md)

**Node-count term**
- Under-predicting pays because the adjustment has no cap: keeping 90% of nodes gives +0.0092, 70% gives +0.0277 — [MEM/biohub-scoring-levers.md]
- Current ratios: 44b6 T_pred/T_true 0.75 (multiplier ≈1.025, a bonus already); 6bba 1.03 (≈0.997, a small penalty); pinned 8 0.905 — [KO/divdump/divdump/validator_results.csv]; [KO/0947-pinned/validator_results.csv]
- Risk: the organisers have patched a metric exploit before and re-scored every submission — [MEM/biohub-scoring-levers.md]

**Division term**
- divJ 0.2308 on the pinned 8 (only 12 GT events); pooled 102 films 26/65/122 → J ≈ 0.122. Taking J_div to 1.0 is worth +0.077-0.088. Sensitivities: 0.33 → +0.031, 0.50 → +0.048 relative to J_div 0.02 — [MEM/biohub-scoring-levers.md]; [KO/divdump/divdump/validator_results.csv]
- Stock geometric divisions are worth +0.0176 proxy on 44b6 (0.9071 with none vs 0.9247 stock) and +0.011 on 6bba (0.9031 vs 0.9142) — [KO/divranker_v2/divranker/report.json](D:/Biohub%20Prediction/kaggle_out/divranker_v2/divranker/report.json)
- The public LB holds only 3 GT divisions, all in `6bba_05db0fb1`, and that film is 55.6% of public weight — [MEM/biohub-dataset-facts.md](C:/Users/OKELLO/.claude/projects/D--Biohub-Prediction/memory/biohub-dataset-facts.md)

**Where divisions fail.** Divtrace over 29 GT divisions on 20 held-out volumes:
- Parent detected 29/29; both daughters detected 22/29.
- 7 detection failures, 1 ineligible parent (out-degree 0), 5 already forking.
- **16/29 have both daughters present but the second daughter linked to the wrong node** — [MEM/biohub-division-failure-trace.md](C:/Users/OKELLO/.claude/projects/D--Biohub-Prediction/memory/biohub-division-failure-trace.md)

**Where the stock candidate generator leaves divisions.** Of the 29 GT divisions:
- 9 get an on-target candidate; 15 get only far candidates (median 28 µm); 5 get none.
- Reranking survivors is capped at +0.010 — [MEM/biohub-division-recall-ceiling.md](C:/Users/OKELLO/.claude/projects/D--Biohub-Prediction/memory/biohub-division-recall-ceiling.md)

**Context**
- The leader is at 0.970 (Sergio Alvarez), the top-20 line is 0.954, and the best public notebooks score 0.947-0.948 — [MEM/biohub-kaggle-mechanics.md](C:/Users/OKELLO/.claude/projects/D--Biohub-Prediction/memory/biohub-kaggle-mechanics.md)

### Inferences
- **Plausible yields toward +0.017.** All of these are estimates on memorised competition films.

  | source | plausible yield | assumption |
  |---|---|---|
  | Association / fragmentation (with paired FPs) | +0.010 to +0.025 | 25-50% of mislinks fixed |
  | Divisions | +0.005 to +0.020 | J_div 0.2 → 0.3-0.4 (see Q2) |
  | Detection FN | +0.003 to +0.010 on competition-like imaging | larger only if the private embryo resembles zs05 |
  | Coordinate precision | +0.002 to +0.006 | the 0.953's LB step came partly from the v1284 head; it improves matching and association inputs |
  | Node budget | ±0.01 | a policy risk, not a model gain |

- The 44b6/6bba vs zs05 contrast makes the private-test embryo's imaging the dominant uncertainty. If its images resemble competition train, association is the lever. If they are shifted like the Zebrahub crops, detection recall (calibration) dominates by an order of magnitude.
- Wrong-child swaps sit at 6.6-7.5 µm, close to typical sister spacing (median predicted 10.55 µm) and to the 7 µm match radius. A learned association model with neighbourhood context (flow, appearance) is the component the data points to, rather than more detector capacity.

### Gaps
- No held-out decomposition of the **0.953** pipeline itself: validator off, no downloaded run. Each 0.953 stage's separate contribution (flow relink, readmit, gap-fill, v1284 head) is not measured locally. Only the LB delta of +0.006 over the 0.947 is known.
- The per-mislink FP pairing (~1.6 FPs per fragmented FN) comes from aggregate counts. It is not a per-edge causal link.
- The private-embryo imaging statistics are unknown.

---

## Q2. Inventory of learned components in the 0.953 pipeline: training data, weaknesses, what was tried

### Takeaway
Every detection and edge model in the 0.953 is a pilkwang U-Net + node transformer trained on all 199 train films, including the 4 public twins. The DeepCenter prior was trained on the sparse 44b6 embryo only. The v1284 coordinate head is the only piece trained by someone else outside that set, on 4,136 pairs. The ILP and the transformer emit **zero** divisions. Every division in the output is manufactured by geometric post-processing.

### Cited findings

**Mounted datasets in the 0.953:** `pilkwang/biohub-deepcenter-unet3d-center-prior-v1`, `pilkwang/biohub-temporal-unet3d-seed314159-v1`, `pilkwang/biohub-tracking-support-pack-50ep-v1`, `anvithpothula/biohub-v1284-head-s075` — [baselines/pull-0953/kernel-metadata.json](D:/Biohub%20Prediction/baselines/pull-0953/kernel-metadata.json)

**1. Primary U-Net + node transformer (support pack, `UNetNodeTransformer` = `TemporalUNet3D` + `SimpleNodeTransformer`)**
- Architecture: a 3D+T U-Net for detection and features, then a transformer that cross-attends nodes at t and t+1 to score edges. It is trained jointly in `train_unet_transformer.py`, and inference imports the class from that file — [CLAUDE.md](D:/Biohub%20Prediction/CLAUDE.md)
- Training data: a "400ep snapshot" whose split is not recorded. Treat it as all-train — [MEM/biohub-weights-memorized.md](C:/Users/OKELLO/.claude/projects/D--Biohub-Prediction/memory/biohub-weights-memorized.md)
- Known defects:
  - The division loss weight is a no-op: `weight[div_rows] = 1.0` still ships (`train_unet_transformer.py:70`).
  - The ILP has `ilp_edge_weight=-1.0` and `ilp_division_weight=+1.0`, so a division can never pay (`predict_unet_transformer.py:77,80`). The notebook runs `ILP_DIVISION_WEIGHT=1.2`.
  - Sources: [KO/0947-pinned/tracking_repo/scripts/](D:/Biohub%20Prediction/kaggle_out/0947-pinned/tracking_repo/scripts); [baselines/baseline-0953-v1284.ipynb](D:/Biohub%20Prediction/baselines/baseline-0953-v1284.ipynb) cell 0; [MEM/biohub-division-blockers.md](C:/Users/OKELLO/.claude/projects/D--Biohub-Prediction/memory/biohub-division-blockers.md)
- The transformer's scores for **rejected** candidate edges never leave the predictor. The downstream Hungarian relink sees `prob=0` for every alternative, so the learned term acts only as a tie-breaker. With `threshold=0.5` on a parent-softmax, the ILP receives in-degree ≤ 1 candidates — [MEM/biohub-pipeline-discards-model.md](C:/Users/OKELLO/.claude/projects/D--Biohub-Prediction/memory/biohub-pipeline-discards-model.md)
- Zero divisions from the model or ILP: `division_like_sources == safe_divisions_added` on every test volume (0.933 lineage 81/65/8/153; 0.947 lineage 46/15/9/28) — [MEM/biohub-0940-division-ladder.md](C:/Users/OKELLO/.claude/projects/D--Biohub-Prediction/memory/biohub-0940-division-ladder.md); [MEM/biohub-0947-funnel-saturated.md]

**2. Secondary seed U-Net (`pilkwang/biohub-temporal-unet3d-seed314159-v1`)**
- `method: unet_transformer_alltrain_seed314159_v1`, `train_datasets: 199`, and it includes the 4 public stems. The 40 "validation" films are also in train. best_epoch 381 (best_score 0.978). Cost was about 130 GPU-h on an RTX 5090, which cannot be reproduced on Kaggle before the deadline — [MEM/biohub-weights-memorized.md]
- It is fused with the primary: `SECONDARY_DETECTION_WEIGHT` 0.80, bidirectional harmonic fusion at 0.15. `SECONDARY_EDGE_WEIGHT` 0.20 measured −0.00035 — [git 9b5b5bf]; [baselines/README.md](D:/Biohub%20Prediction/baselines/README.md)
- Fine-tune attempts (track C):
  - Fold-A recipe pair. Control flat (0.97484 → 0.97512 at epoch 2). Treatment (div weight 5 + augmentations) worse: det loss 0.0024 → 0.044, recall 0.975 → 0.962 — [KO/unetft/unetft/*/history.csv](D:/Biohub%20Prediction/kaggle_out/unetft)
  - D2 with Zebrahub crops. Full fine-tune best 0.97449, encoder drift 0.12-0.13. Frozen encoder best 0.97541, which is within the ±0.003 noise — [KO/unetft_d2](D:/Biohub%20Prediction/kaggle_out/unetft_d2), [KO/unetft_d2_frozen](D:/Biohub%20Prediction/kaggle_out/unetft_d2_frozen)
  - Pipeline gate G-C on zs05. Control +0.027 and frozen +0.034 over shipped. On 44b6: base 0.935, control 0.922, frozen 0.927 — [KO/unetgate/gate/summary.csv]
  - **Calibration control:** at matched node counts the fine-tunes add nothing (control − base@0.92 = +0.008 [−0.006, +0.022]; frozen − base@0.80 = +0.004 [−0.007, +0.015]). Track C was closed — [KO/unetgate_calib/gate/summary.csv]; [git 22a9c54]
- Caveat on the trainer's selection metric: it is acc×recall (e.g. 0.974836 at init), which barely moves across all arms — [KO/unetft*/history.csv]

**3. DeepCenter center prior (`pilkwang/biohub-deepcenter-unet3d-center-prior-v1`)**
- Trained with `--seed 2026`, which holds out `6bba`, so it learned from the sparse **44b6 only** — [MEM/biohub-deepcenter-epoch-selector.md](C:/Users/OKELLO/.claude/projects/D--Biohub-Prediction/memory/biohub-deepcenter-epoch-selector.md); [MEM/biohub-embryo-disjoint-test.md](C:/Users/OKELLO/.claude/projects/D--Biohub-Prediction/memory/biohub-embryo-disjoint-test.md)
- Checkpoints: `best.pt` is epoch 2 (val 0.045); `checkpoint_last.pt` is epoch 500 (val 0.317, diverged). The 0.953 sets `DEEPCENTER_EXPECTED_EPOCH=2`, so it runs best.pt. Max sparse F1 is only 0.145 at threshold 0.4, while the notebook uses 0.25 (gap veto) and 0.25 (safe-div veto) — [MEM/biohub-deepcenter-epoch-selector.md]; [baselines/baseline-0953-v1284.ipynb] cell 0
- Effect:
  - The veto is bimodal. Moving the safe-div threshold 0.25 → 0.12 leaves tp/fp/fn identical. On the largest volume it checked 305 and rejected 242 — [MEM/biohub-0947-funnel-saturated.md]
  - Mounting it on the 0.902 lineage moved the LB 0.912 → 0.912 — [MEM/biohub-baseline-switch.md](C:/Users/OKELLO/.claude/projects/D--Biohub-Prediction/memory/biohub-baseline-switch.md)
  - It killed 2 of 9 on-target division candidates in the e1b audit — [MEM/biohub-division-recall-ceiling.md]
- DeepCenter v2 (track B), `biohub-dctrain` v2:
  - Both folds trained for 21 epochs. Fold s2026_val6bba reached min val 0.0359 at epoch 8, vs the shipped 0.045. Fold s5_val44b6 reached min val 0.0104 at epoch 11.
  - The **compare step crashed** (a dataclass/sys.modules bug), so no pipeline comparison was ever made and v2 was never deployed.
  - Sources: [KO/dctrain_v2/dc_v2_folds/RUN_MANIFEST.json](D:/Biohub%20Prediction/kaggle_out/dctrain_v2/dc_v2_folds/RUN_MANIFEST.json), [history.csv files](D:/Biohub%20Prediction/kaggle_out/dctrain_v2/dc_v2_folds)

**4. v1284 coordinate head (`anvithpothula/biohub-v1284-head-s075`)**
- Format and behaviour:
  - A 34 KB MLP (224 → 32 → SiLU → 3) with `{state_dict, mean[224], scale[224]}`.
  - Input: the primary U-Net's frozen features at each detected centre plus 6 neighbours.
  - Output: a bounded move of ≤ 2 µm.
  - Applied at "first-seen fused detector centers" via a text patch to `predict_unet_transformer.py`, which also removes the int16 rounding of coordinates.
  - Detections sit on a 1.625 µm grid (downsample 1,4,4).
  - Sources: [baselines/baseline-0953-v1284.ipynb] cell 4; [MEM/biohub-0953-v1284-head.md]
- The author trained on 4,136 pairs from 20 films. Held out by movie: ridge −10.8%, MLP −10.4% distance to GT. A 4-movie version was 14.9% worse ("volume, not concept") — [baselines/baseline-0953-v1284.ipynb] cell 4 comments
- Our replacement, `coordhead_v1`:
  - Trained on comp + crops (383k rows, zs05 held out).
  - Held-out mean distance change, ours vs public: 6bba→44b6 −3.8% vs −14.8% (the public head is likely in-sample on 44b6); 44b6→6bba −9.0% vs −7.9%; comp+crops→zs05 **−11.8% (16/16 films) vs −6.0%**; 6bba+crops→44b6 −9.65%.
  - Published as the private dataset `amosokello451/biohub-coordhead-v1`. The submission kernel is staged in `kaggle_push/0953-coordhead-v1` but **not pushed (the weekly GPU quota was exhausted)**.
  - Sources: [KO/coordhead_report_v1.txt](D:/Biohub%20Prediction/kaggle_out/coordhead_report_v1.txt); [git b0b8742]; [MEM/biohub-0953-v1284-head.md]

**5. External learned component tried: HOCT `general_v0` (royerlab, pretrained outside the competition) as an edge-consensus veto**
- Mode 1 gave +0.00165 on all 102 films, but the gain was entirely 6bba; 44b6 was −0.00016.
- Mode 2 cost divisions (tp 26 → 20).
- On the 57 external crops: +0.0000126, i.e. nothing. HOCT agrees with 99.7-99.9% of pipeline edges. Verdict: not worth a pick.
- Sources: [MEM/biohub-hoct-veto.md](C:/Users/OKELLO/.claude/projects/D--Biohub-Prediction/memory/biohub-hoct-veto.md); [git 95b87c1, 4f56f58]

**6. Division ranker (track A, our own learned component, not in the 0.953)**
- v2, competition-trained:
  - Fold A (6bba → 44b6): proxy 0.9236 vs stock 0.9247, eval AP 0.132, AUC 0.876.
  - Fold B (44b6 → 6bba): 0.9083 vs 0.9142, eval AP 0.019.
  - Failed G-A. Parent-driven candidates reach ~72% of GT divisions, vs stock ~12%.
  - Sources: [KO/divranker_v2/divranker/report.json]; [MEM/biohub-own-datasets-plan.md]
- v3, trained on external crops:
  - Inner AP 0.003-0.004.
  - 44b6: 0.9178 vs 0.9247 (tp/fp 8/39 vs 7/16). 6bba: 0.9042 vs 0.9142 (6/126 vs 19/49).
  - Only 16-43% of crop GT divisions have both daughters matched (vs ~80% on competition films). **Track A closed.**
  - Sources: [KO/divranker_v3/divranker/report.json](D:/Biohub%20Prediction/kaggle_out/divranker_v3/divranker/report.json); [git 74e6554]

### Inferences
- No component is trained with (a) dense labels, (b) embryo-disjoint selection, or (c) an explicit division target. That is exactly the gap between what the data needs and what the models see.
- The edge transformer is the component whose rejected-candidate scores never reach the relink stage. A learned association scorer trained on dense tracks, exposed to the relink as top-K alternatives, would address the dominant error class from Q1. This is an inference, not measured.

### Gaps
- The primary support pack's training split and epoch count are not recorded ("400ep snapshot" vs a slug saying 50ep).
- DeepCenter v2 was never compared inside the pipeline.
- The effect of `coordhead_v1` on the full pipeline or LB is unmeasured, because the push is pending.

---

## Q3. What does the 0.953 add over the 0.947, and which parts are learned vs heuristic?

### Takeaway
The 0.953 adds four stages. **Only one is learned: the v1284 coordinate head.** The other three are heuristics: a neighbourhood-flow motion prior in the Hungarian relink, re-admission of discarded detector peaks next to open track ends, and a gap filler that bridges up to 3 frames through sub-threshold peaks (≥0.5, drawn from a 0.3-threshold dump). The runtime changes are hardening; the validator is disabled.

### Cited findings

**Environment variables new or changed in the 0.953 vs the 0.947** (my diff of `os.environ["BIOHUB_*"]` assignments across both notebooks) — [baselines/baseline-0953-v1284.ipynb](D:/Biohub%20Prediction/baselines/baseline-0953-v1284.ipynb), [baselines/baseline-0947-harmonic-fusion.ipynb](D:/Biohub%20Prediction/baselines/baseline-0947-harmonic-fusion.ipynb):
- Flow relink (heuristic, "agent/frontier943_flow"/"flow2"): `MOTION_RELINK_FLOW_MODE=seed`, `FLOW_K=12`, `FLOW_RADIUS_UM=40`, `FLOW_EXCLUDE_UM=1.5`, `FLOW_MIN_SAMPLES=4`, `FLOW_GATE=1`, `FLOW_ITER=1`, `FLOW_RAW_ADMIT=1`, `FLOW_TIGHT_UM=7.0`, `FLOW_Z_WEIGHT=1.0`, `FLOW_RAW_COST=0`; also `MOTION_RELINK_TIGHT_UM=5.5`.
  - `motion_relink_edges` first makes tight seed matches, builds a median-displacement field from the nearest seed matches (excluding a source's own seed), then assigns every source against that field with `linear_sum_assignment`.
  - The cost is `motion + FLOW_RAW_COST*raw − LEARNED_BONUS*prob`. It is still strictly 1-to-1.
  - Source: cell 5, `motion_relink_edges` / `_flow_predictor`.
- Readmit (heuristic, "frontier947_readmit"): `READMIT_RADIUS_UM=4`, `READMIT_MIN_SCORE=0.965`. `readmit_discarded_detections` brings back peaks the ILP discarded when they sit within 4 µm of a track end at t−1 or a track start at t+1. The relink then runs again (cell 5).
- Gap-fill (heuristic, "frontier947_gapfill"): `GAPFILL_MAX_GAP=3`, `MIN_SCORE=0.5`, `STEP_UM=5.0`, `PEAK_RADIUS_UM=3.5`, `EXCLUDE_UM=2.0`, `ALLOW_SYNTHETIC=0`, `CONTEXT=1`, `MAX_ADDED_FRAC=0.03`, `LOWDET_THRESHOLD=0.3`, `CACHE_DIR`, `CACHE_EDGE_THRESHOLD=1.0`.
  - `fill_gaps_from_low_detections` bridges a track end at t to a track start at t+g+1 through sub-threshold peaks, sampled along the straight line, with a Hungarian over span plus peak deviation. Added nodes are capped at 3% (cell 5).
  - The peaks come from a low-detection dump patched into the predictor (cell 4).
- v1284 head (learned): `V1284_MODE=candidate`, the head read from the mounted dataset, and a patch to `predict_unet_transformer.py` that removes `coords.astype(np.int16)` (cell 4).
- Hardening, output-neutral per the comments: `VALIDATOR_ENABLE=0`, `ILP_TIMEOUT_S=1200`, `REPAIR_DEADLINE_S=27000`, `FRAME_CACHE_MAX_FRAMES=48` (cell 0).
- Unchanged from the 0.947: the division config (`SAFE_DIV_MAX_UM=9`, `SISTER_MAX_UM=14`, `SYMMETRY_TAU=0.6`, `DIVERGE_UM=2.25`, caps 0.0076/0.00375), `DET_THRESHOLD=0.965`, `ILP_DIVISION_WEIGHT=1.2`, DeepCenter epoch 2 with thresholds 0.25, bidirectional 0.15 harmonic (cell 0).
- Cell 5 defines 36 functions, including the new `load_low_detections`, `build_low_detection_pool`, `readmit_discarded_detections`, `fill_gaps_from_low_detections` and `_gapfill_bump` (my parse of the notebook).
- The 0.953 is by kunaldesale2408, forked byte-identical as `amosokello451/biohub-cell-tracking`, submission 56528831 on 2026-09-24 — [MEM/biohub-0953-v1284-head.md]

### Inferences
- Readmit and gap-fill target detection FNs and broken tracks (the "src_no_child" fragmented FNs and detection FNs in Q1). Flow relink targets the neighbour-swap association errors. The v1284 head reduces the ~1.4-1.7 µm median position error that feeds both matching and association. All four aim at the Q1 error classes, but the three heuristics do not use a trained association model.
- The gap-fill peak pool is a by-product of the detector's own heatmap. A better-calibrated detector on unseen imaging would feed it directly (see zs05 calibration in Q1).

### Gaps
- No per-stage ablation of the four additions exists locally. The branch names hint that flow was developed at a ~0.943 frontier and readmit/gap-fill at 0.947, but no deltas are recorded.

---

## Q4. Why does the model produce near-zero divisions, and what data would a learned division component need?

### Takeaway
Divisions are mechanically suppressed at three points: a no-op loss weight, an ILP where a fork can never pay, and a strictly 1-to-1 relink. Every division in the output therefore comes from a geometric post-process restricted to **unclaimed** daughters. A learned division component would need parent-driven candidates that include claimed daughters, many more positive labels than the 151 competition divisions, and labels from a graph whose detections are good enough that both daughters are matched.

### Cited findings
- The three blockers are the loss weight `weight[div_rows] = 1.0`, the ILP `edge −1.0` vs `division +1.0`, and Hungarian 1-to-1 relink — [MEM/biohub-division-blockers.md]; confirmed still present in [KO/0947-pinned/tracking_repo/scripts/train_unet_transformer.py:70 and predict_unet_transformer.py:77,80](D:/Biohub%20Prediction/kaggle_out/0947-pinned/tracking_repo/scripts)
- The safe-div candidate set is `[id ... if id not in incoming ...]`, i.e. orphans only. 19 of 29 GT divisions fail before any gate sees them — [MEM/biohub-division-recall-ceiling.md]
- The funnel is saturated. Nine arms on the pinned 0.947 are all ≤ base, including the DeepCenter threshold, gap 5.8, tau0, the 0.948 division config and diverge 1.5 — [MEM/biohub-0947-funnel-saturated.md]
- Division labels:
  - 151 GT divisions in 199 films (1 per 883 nodes). 44b6 has 26 in 21 films; 6bba has 125 in 66 films — [MEM/biohub-dataset-facts.md]; [MEM/biohub-embryo-disjoint-test.md]
  - Zebrahub crops v3: 8,724 fork events in 669,710 nodes, but ZSNS001's main crops are over-divided export artefacts (1 fork per 34 nodes). After excluding them, **41 training crops carry 901 divisions (1 per 288 nodes)** and 16 zs05 crops are held out — [KO/zebrahub_crops_v3 CROPS_MANIFEST.json summary](D:/Biohub%20Prediction/kaggle_out/zebrahub_crops_v3); [git c4dc6e4]; [MEM/biohub-zebrahub-external-data.md](C:/Users/OKELLO/.claude/projects/D--Biohub-Prediction/memory/biohub-zebrahub-external-data.md)
- Division geometry:
  - Division step ~8.5 µm vs ~3 µm for a continuation. A 12 µm gate reaches 86% of divisions, 15 µm reaches 100% — [MEM/biohub-zebrahub-external-data.md]
  - Median predicted sister separation 10.55 µm (min 5.01, max 16.23) — [MEM/biohub-division-failure-trace.md]
- Ranker features: image features per node (`img_core, img_mean, img_max, img_ring, img_contrast, img_blob_frac, img_z_asym`) are dumped for all 102 films — [KO/divdump/divdump/DIVDUMP_INDEX.json](D:/Biohub%20Prediction/kaggle_out/divdump/divdump/DIVDUMP_INDEX.json). Adding image features raised inner AP on fold A (geometry 0.027 → all 0.059) but hurt fold B (0.075 → 0.021) — [KO/divranker_v2/divranker/report.json]
- Parent-driven repair (`add_claimed_divisions`, claimdiv):
  - Run 1 on the 0.941: margin ≥ −1 made zero steals; margin −3 dropped tp 7 → 4.
  - v2 fixed the donor policy but was cancelled Kaggle-side.
  - It has been retargeted to the 0.947 but I found no result in `kaggle_out/`.
  - Sources: [git da8f07c, 9a42ae0, 19ca6f3]
- The treatment arm that set U-Net div weight 5 was confounded with augmentations and got worse. A division-weight-only arm was never run — [MEM/biohub-own-datasets-plan.md]
- The top competitor found synthetic volumes gave "no clear improvement" — [MEM/biohub-zebrahub-external-data.md]

### Inferences
- A learned division model needs:
  - a candidate source that includes claimed daughters (the 16/29 case);
  - positives on the order of 10^3 rather than 10^2 (the clean crops' 901 plus 151 competition divisions);
  - labels drawn from a graph with ≥ ~80% both-daughter match rate. The crop graphs fail this at 16-43% because of detection domain shift.
- One route: train a mitosis/fork classifier directly on **GT-anchored** crops, i.e. GT parent plus candidate children sampled from GT and detection positions, instead of on pipeline candidates from a weak crop graph.
- Threshold transfer failed across embryos (the fold-B AP collapse). Within-film rank selection or calibration on a third source is required.

### Gaps
- No measurement of claimdiv on the 0.947/0.953 lineage.
- No division-weight-only U-Net fine-tune.
- No trained mitosis-appearance head on U-Net features.

---

## Q5. Which failures came from data (sparse labels, memorisation, domain shift) rather than code?

### Takeaway
The data-caused failures are:
- **memorisation**, which contaminates every train-film proxy and the public LB;
- **sparse labels** (2.8% annotated, 151 divisions), which sink a competition-trained division ranker across embryos;
- **imaging domain shift**, which gives a weak crop graph (proxy 0.56-0.65) and poor crop-derived ranker labels, and makes the 0.965 detection threshold under-detect on unseen imaging.

The code-caused failures are the three division blockers, the discarded transformer alternatives, and backdiv's daughter-driven design.

### Cited findings
- **Memorisation:** pilkwang weights were trained on all 199 films including the 4 public twins, and "validation" was on train films — [MEM/biohub-weights-memorized.md]. The public LB is 4 memorised films; 95.3% of its weight is two 6bba films — [MEM/biohub-dataset-facts.md]. Proxy gains of +0.00225 and +0.0033 transferred to nothing on the LB — [git da8f07c]; [MEM/biohub-ppsweep-must-stay-pinned.md](C:/Users/OKELLO/.claude/projects/D--Biohub-Prediction/memory/biohub-ppsweep-must-stay-pinned.md)
- **Third-embryo private test:** train embryos are 44b6 and 6bba, and the private test is a third embryo, so judging must use embryo-holdout folds — [MEM/biohub-embryo-disjoint-test.md]
- **Sparse labels:**
  - 2.82% annotated; 44b6 has 2.1 cells/frame annotated and 0.77% coverage — [MEM/biohub-dataset-facts.md]
  - The ranker's fold-B threshold (chosen on 21 positives) did not transfer (eval AP 0.007–0.019) — [MEM/biohub-own-datasets-plan.md]; [KO/divranker_v2/divranker/report.json]
  - 44b6 has 26 divisions, so one event is worth ~0.1/26 of score — [MEM/biohub-embryo-disjoint-test.md]
- **Domain shift:**
  - Crop graph proxy 0.563, node recall 0.44–0.77 per embryo. This is not a label bug: the GT→prediction offset averages under 0.2 µm per axis over 79k zs04 nodes, std ~2 µm — [MEM/biohub-own-datasets-plan.md]; [git 74e6554]
  - The shipped secondary under-detects on zs05 (the threshold curve still rises at 0.80) — [KO/unetgate_calib/gate/summary.csv]
  - Zebrahub voxel 1.24/0.439/0.439 µm vs competition 1.625/0.40625/0.40625 — [KO/zebrahub_crops_v3 CROPS_MANIFEST.json]; [MEM/biohub-zebrahub-external-data.md]
- **Label artefacts:** ZSNS001 Ultrack forks are broken continuations re-joined as forks, and they are geometrically indistinguishable from real divisions — [git c4dc6e4]; [MEM/biohub-zebrahub-external-data.md]
- **Displacement heterogeneity:** per-volume p99 displacement spans 8.4× (1.97–16.55 µm); 64% of volumes exceed the old 6 µm gate — [MEM/biohub-dataset-facts.md]
- **Code, not data:**
  - the no-op loss weight and the ILP arithmetic — [MEM/biohub-division-blockers.md]
  - relink discarding the model's edges — [MEM/biohub-pipeline-discards-model.md]
  - backdiv's daughter-driven grouping — [MEM/biohub-division-failure-trace.md]
  - the DeepCenter checkpoint selector (`EXPECTED_EPOCH`) running the diverged epoch-500 model in the 0.933 — [MEM/biohub-deepcenter-epoch-selector.md]
  - the ppsweep auto-selection rewriting the submission (cost 0.946 → 0.944) — [MEM/biohub-ppsweep-must-stay-pinned.md]

### Inferences
- Because memorised weights flatter train-film proxies, the most trustworthy signals for new trained artifacts are (a) zs05 or other external embryos and (b) our own embryo-holdout folds with same-fold comparators. The coordinate head is the one component that passed on both, with 16/16 zs05 films improving.

### Gaps
- How closely the private third embryo's imaging resembles 44b6/6bba vs Zebrahub is unknown.

---

## Q6. What data already on disk could train new models, and what is missing?

### Takeaway
On disk:
- ~528k detection↔GT pairs with 224-d frozen U-Net features and micron offsets, from 195 competition films and 105 crops;
- a full division-stage dump for 102 films (pre and final graphs, GT, 7 image features per node);
- a crop dump over 57 crops;
- manifests for 669,710 dense Zebrahub nodes.

The crops' image volumes and the coordinate-head checkpoint live on Kaggle, not locally. Missing: dense association labels with candidate-edge features, the transformer's top-K scores for rejected edges, division-appearance labels on good graphs, and a captured 0.953 measurement.

### Cited findings

**Coordcap pairs**
- 6bba variant: 126 films, **104,501 pairs**, 254 min, det threshold 0.965, pair radius 4 µm. The 44b6x variant: 69 films + 105 crops, **424,050 pairs**, 202 min. 0 failures in both — [KO/coordcap_6bba/coordcap/CAPTURE_MANIFEST.json](D:/Biohub%20Prediction/kaggle_out/coordcap_6bba/coordcap/CAPTURE_MANIFEST.json), [KO/coordcap_44b6x/coordcap/CAPTURE_MANIFEST.json](D:/Biohub%20Prediction/kaggle_out/coordcap_44b6x/coordcap/CAPTURE_MANIFEST.json)
- Per-embryo pairs from films.csv: 44b6 19,155 (of 20,094 GT nodes); 6bba 104,501 (of 111,031); zs01 187,065; zs03 66,044; zs04 64,206; zs05 87,580. Detections: 44b6 2.26M, 6bba 2.42M — [KO/coordcap_44b6x/coordcap/films.csv](D:/Biohub%20Prediction/kaggle_out/coordcap_44b6x/coordcap/films.csv), [KO/coordcap_6bba/coordcap/films.csv](D:/Biohub%20Prediction/kaggle_out/coordcap_6bba/coordcap/films.csv)
- Per-film npz schema: `features (N,224) float32`, `det_grid (N,4) int16`, `gt_orig (N,4)`, `offset_um (N,3)`, `dist_um (N,)`, `voxel_um`, `downsample`. That is 300 npz files, 442 MB on disk — [KO/coordcap_6bba/coordcap/pairs/](D:/Biohub%20Prediction/kaggle_out/coordcap_6bba/coordcap/pairs)
- Filtered to ≤3 µm: 459,088 pairs (44b6 17,461; 6bba 91,889; zs01 169,597; zs03 52,289; zs04 52,149; zs05 75,703). Median det→GT 1.72 µm — [KO/coordhead_report_v1.txt]; [MEM/biohub-0953-v1284-head.md]
- Limitation: only **matched** detections are captured. Unmatched and false detections, and edge or association context, are not.

**Divdump**
- 102 held-out films (73 6bba, 29 44b6). Contents: `pre/` (204 files: nodes/edges before division plus the added list), `final/` (102 final graphs), `node_features/` (102 npz with 7 image features per node), `gt.pkl.gz` (GT nodes and edges plus T_true per film), `DIVDUMP_INDEX.json` (constants, per-film counts). 102/102 pass the exact-replay gate — [KO/divdump/divdump/](D:/Biohub%20Prediction/kaggle_out/divdump/divdump); [MEM/biohub-own-datasets-plan.md]
- This is enough to replay the post-division stages offline and score them exactly with `eval_division_holdout.py` (used for the Q1 derivation) — [eval_division_holdout.py](D:/Biohub%20Prediction/eval_division_holdout.py)

**Divdump-crops**
- 57 crops (non-ZSNS001), replay 57/57 exact. Validator: proxy 0.563, divisions 5/76/1676 — [KO/divdump_crops/](D:/Biohub%20Prediction/kaggle_out/divdump_crops); [git 74e6554]
- Ranker tables: 1.70M labelled rows and 602 positives from crops — [MEM/biohub-own-datasets-plan.md]
- The reachability JSONs are on disk — [KO/divranker_v3/divranker/reachability_train.json](D:/Biohub%20Prediction/kaggle_out/divranker_v3/divranker)

**Zebrahub dense crops (images on Kaggle only)**
- Kernel `amosokello451/biohub-zebrahub-crops` v3 holds 105 crops (zs01 57, zs03/04/05 16 each), 669,710 nodes and 615,503 edges, in competition format 64×256×256 at 1.625/0.40625 µm.
- Source track tables: ZSNS001 21.7M rows, tail 7.5M, ZSNS003 4.06M, ZSNS004 7.24M, ZSNS005 6.46M.
- Hosts allow Zebrahub data and say there is no test overlap.
- Sources: [KO/zebrahub_crops_v3/zebrahub_dense/CROPS_MANIFEST.json](D:/Biohub%20Prediction/kaggle_out/zebrahub_crops_v3); [MEM/biohub-zebrahub-external-data.md]

**Other on-disk measurement tables**
- unetgate/calib rows (per-film proxy, errors, T_pred/T_true), the 0947-pinned / det880 / sew20 validator rows, HOCT SUMMARY.json, and the forkgeom reports — [KO/](D:/Biohub%20Prediction/kaggle_out)

**Trained weights**
- `heads/coordhead_v1.pt`, published as `amosokello451/biohub-coordhead-v1` — [MEM/biohub-0953-v1284-head.md]
- The DeepCenter v2 fold checkpoints exist only in the dctrain kernel output. Weights are gitignored — [KO/dctrain_v2/dc_v2_folds/RUN_MANIFEST.json]; [git 4280827]

**Budget**
- GPU quota was exhausted on 2026-09-25 and resets Fridays at 00:00 UTC. The competition deadline is 2026-09-29 — [MEM/biohub-0953-v1284-head.md]; [MEM/biohub-kaggle-mechanics.md]

### Inferences
- **Highest-value gap for the dominant error class:** an association dataset. For each matched GT parent at t, record all candidate targets within ~15 µm at t+1, with U-Net features for both nodes, the flow-predicted displacement, the transformer edge probability and neighbour context, labelled by the GT child. The pieces already exist: the coordcap capture patch (features at detections), divdump (graphs plus GT), and dense Zebrahub tracks for large volumes of positives. No such table exists yet.
- The coordcap features can support a detection-calibration or "is-a-real-cell" head as well as coordinates, if unmatched detections are added as negatives. The current capture keeps only 1:1 matches within 4 µm.
- A division-appearance dataset could be sampled GT-anchored: dense crops (901 clean divisions) plus 151 competition divisions, with features from the coordcap-style U-Net feature sampler at the parent (t−1, t) and daughters (t+1). This avoids depending on the weak crop pipeline graph that sank ranker v3.

### Gaps
- No local copy of the crop image volumes or U-Net features at non-matched detections.
- No top-K transformer edge-score sidecar was ever built. It was proposed in [MEM/biohub-pipeline-discards-model.md] and needs a predictor patch plus a GPU re-cache.
- No dump from the 0.953 pipeline itself (flow, readmit and gap-fill stages).

---

## Q7. What did each own-model experiment conclude? (summary ledger)

### Takeaway
Of the own-model tracks, only the coordinate head beat its comparator on honest held-out data. The division ranker, DeepCenter v2, the U-Net fine-tune and the HOCT veto were each closed, crashed before comparison, or shown to be a calibration effect.

### Cited findings

| track | data | result | status | source |
|---|---|---|---|---|
| A: division ranker v2 (competition folds) | divdump 102 films | fold A 0.9236 vs 0.9247; fold B 0.9083 vs 0.9142; threshold did not transfer | G-A failed | [KO/divranker_v2/divranker/report.json] |
| A: ranker v3 (external crops) | divdump-crops 57 crops, 602 positives | 44b6 0.9178 vs 0.9247; 6bba 0.9042 vs 0.9142; inner AP ~0.004 | **closed** | [KO/divranker_v3/divranker/report.json]; [git 74e6554] |
| B: DeepCenter v2 | both embryo folds, 21 epochs | s2026 min val 0.0359 (shipped 0.045); compare crashed | never deployed | [KO/dctrain_v2/dc_v2_folds/] |
| C: U-Net FT recipe pair | fold A | control flat; treatment (div w5 + aug) worse | confounded | [KO/unetft/]; [MEM/biohub-own-datasets-plan.md] |
| D2: U-Net FT on crops (full / frozen) | 41 training crops | trainer score within noise; zs05 +0.027 / +0.034 but explained by detection calibration | **closed** | [KO/unetgate*/gate/summary.csv]; [git 22a9c54] |
| det threshold 0.88 | 0.947 | memorised proxy −0.0043; LB 0.946 | superseded | [KO/0947-det880/validator_results.csv]; [MEM/biohub-0953-v1284-head.md] |
| HOCT veto | 102 films + 57 crops | +0.00165 (6bba only); crops +0.00001 | not worth a pick | [MEM/biohub-hoct-veto.md] |
| Coordinate head v1 | 528k pairs (383k used) | zs05 −11.8% vs public −6.0%; 44b6→6bba −9.0% vs −7.9% | published; submission pending the GPU reset | [KO/coordhead_report_v1.txt]; [git b0b8742] |
| Safe-division gates (9 arms) | pinned 8 films | all ≤ base | saturated | [MEM/biohub-0947-funnel-saturated.md] |
| Post-process for divisions (31 configs + threshold) | 20 held-out | div_fn stuck at 22 | closed | [MEM/biohub-division-recall-ceiling.md] |

### Inferences
- The one success shares these traits: a small head on frozen U-Net features, a regression target, very many dense labels (10^5 pairs), and validation on an external embryo. That is the template most likely to transfer to another learned head, such as association scoring, detection re-scoring or a mitosis head.
- Failures share the opposite traits: few positives, labels depending on a weak pipeline graph, or retraining the memorised backbone where gains cannot be told apart from calibration.

### Gaps
- `coordhead_v1`'s LB or pipeline effect is unknown. claimdiv on the 0.947 lineage has no recorded result. There is no ablation of the 0.953's stages.
