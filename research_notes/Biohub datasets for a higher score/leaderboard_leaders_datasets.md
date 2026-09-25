# Trained artifacts used by top Biohub public notebooks, and what the 0.96–0.975 leaders have said

Research date: 2026-09-25. Sources are the Kaggle CLI/API (run 2026-09-25 from this machine), Kaggle discussion threads fetched with `api.forums_topic_show`, dataset metadata and manifests, and one web search. Raw pulls are in `D:\Biohub Prediction\public\research_pull\`: `kernels_top40.json`, one folder per kernel (`<owner>__<slug>`), `topics\*.txt|json` (50 threads) and `datasets\*`. Anything dated before 2026-09-10 is marked **[possibly stale]**.

Discussion URL pattern: `https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/<id>`.

---

## Q1. Which public notebooks score ≥0.950, and which datasets do they mount?

### Takeaway
Every high-ranked public notebook mounts the same three pilkwang packs. The public notebooks that claim 0.953 add exactly one more dataset: `anvithpothula/biohub-v1284-head-s075`. As of 2026-09-25, no public notebook ranked by score mounts anything new beyond v1284. The top-ranked public kernel, `amanatar/optimized-biohub-max-score` (run 2026-09-25), is a v1284 fork with the same four datasets. The Kaggle API does not return kernel scores, so the exact scores below come from notebook titles, notebook markdown or dataset descriptions, not from the API.

### Cited Findings
- **Top public kernels by score, from `kaggle kernels list --competition … --sort-by scoreDescending`, 2026-09-25, and the `dataset_sources` in each kernel-metadata.json:**
  1. `amanatar/optimized-biohub-max-score` (run 2026-09-25, 24 votes). Mounts pilkwang deepcenter-unet3d-center-prior-v1, temporal-unet3d-seed314159-v1, tracking-support-pack-50ep-v1, plus anvithpothula/biohub-v1284-head-s075. The notebook has no markdown and no score claim. — [kernel](https://www.kaggle.com/code/amanatar/optimized-biohub-max-score)
  2. `kunaldesale2408/biohub-cell-tracking` (run 2026-09-24, 201 votes). Mounts the same 3 pilkwang packs plus v1284. This is the requester's 0.953 fork parent. — [kernel](https://www.kaggle.com/code/kunaldesale2408/biohub-cell-tracking)
  3. `anvithpothula/biohub-x138` (run 2026-09-21, 177 votes). Mounts the 3 pilkwang packs plus v1284. The v1284 dataset description says the head "produced 0.953 score in … biohub-x138". — [kernel](https://www.kaggle.com/code/anvithpothula/biohub-x138); [dataset](https://www.kaggle.com/datasets/anvithpothula/biohub-v1284-head-s075)
  4. `amanatar/biohub-geometric-fusion` (run 2026-09-21, 168 votes). Mounts only the 3 pilkwang packs, no v1284. — [kernel](https://www.kaggle.com/code/amanatar/biohub-geometric-fusion)
  5. `evgendvorkin/biohub-0-947-lb-proxy-score-0-9490` (run 2026-09-22). Mounts the 3 pilkwang packs. Its markdown version table tops out at "v31 | 0.947 | proxy 0.9511 | adj 0.9280 | divJ 0.2308" with `DET_THRESHOLD = 0.965`. It ranks above a notebook that claims 0.953, so either a later version scored higher or the ordering is not strictly by score. — [kernel](https://www.kaggle.com/code/evgendvorkin/biohub-0-947-lb-proxy-score-0-9490)
  6. `raunakdey07/biohub-harmonic-fusion-v3` (run 2026-09-25). Mounts the 3 pilkwang packs plus v1284. Its markdown says "Harmonic Fusion V3 (0.953 Record Edition) … achieving a 0.953 on the public leaderboard". — [kernel](https://www.kaggle.com/code/raunakdey07/biohub-harmonic-fusion-v3)
  7. `flexonafft/biohub-harmonic-fusion` (0.947 lineage, run 2026-09-10, 287 votes) and `flexonafft/biohub-lineage-forge-precision-tracking` (run 2026-09-22). Both mount the 3 pilkwang packs only. — [kernel](https://www.kaggle.com/code/flexonafft/biohub-harmonic-fusion)
  8. `reyhanksatria/biohub-cell-tracking-0-947-lb` (claims 0.947). After it come many 0.947 forks (sjlee101 lf-dctta family, zhincez, beraterolelk, thtennant frontier947 …), all on the 3 pilkwang packs. — [kernel](https://www.kaggle.com/code/reyhanksatria/biohub-cell-tracking-0-947-lb)
- **Kernels that list v1284 as a source** (`kernels_list(dataset=…)`): kunaldesale2408/biohub-cell-tracking, anvithpothula/biohub-x138, raunakdey07/biohub-harmonic-fusion-v3, anvithpothula/biohub-v1284-head-s075-notebook (run 2026-09-24). amanatar/optimized-biohub-max-score also mounts it, per its metadata. — [dataset](https://www.kaggle.com/datasets/anvithpothula/biohub-v1284-head-s075)
- **Title-only claim of 0.951:** `haideptry/biohub-0-951-sota-deepcenter-fast-ilp-19m` (run 2026-09-21) mounts the 3 pilkwang packs plus `giorgosi/biohub-divnet-v2`, a DivNet 3D division gate. Its markdown says "0.951+ LB", but it does **not** appear in the top 40 by score, so the claim is unverified and probably not its scored result. The same author also has `biohub-0-948-sota-density-rank-2xt4-fast` and `biohub-sota-0-948-density-adaptive-2xt4-22m`. — [kernel](https://www.kaggle.com/code/haideptry/biohub-0-951-sota-deepcenter-fast-ilp-19m)
- **[Possibly stale, ~2026-09-09]** In the `busyaprime/biohub-knob-provenance` public_claims.csv, `amanatar/improved-metric-hack-last-call` has best_public_score 0.966 (GOLD, 62 votes), `amanatar/biohub-v6-ultra-best` 0.964 and `amanatar/biohub-metric-hack-last-call` 0.963. These are "metric hack" kernels. Their scores most likely come from the division-metric exploit that the host patched and rescored in July (topic 727154, 728324), so they are not comparable to post-rescore scores. They do not appear in today's score-sorted list. — [dataset](https://www.kaggle.com/datasets/busyaprime/biohub-knob-provenance)

### Inferences
- Among public notebooks, 0.953 is the ceiling that has been shown, and v1284 is the only extra trained artifact that ≥0.950 public notebooks mount. The gap from 0.953 to the leaders (0.975) is not bridged by any public artifact.
- amanatar/optimized-biohub-max-score ranks first by score, so it scores ≥ kunaldesale's 0.953. Its exact score and its diff from kunaldesale were not established.

### Gaps
- The API does not return exact public scores for kernels. The Kaggle web UI shows them, but it renders with JavaScript and was not scraped.
- The `amanatar/optimized-biohub-max-score` code was pulled to `public\research_pull\amanatar__optimized-biohub-max-score\` but not diffed against kunaldesale.

---

## Q2. What does each notable public dataset contain, and which scores are credited to it?

### Takeaway
The only widely used weights are the pilkwang packs (22k/8.4k/7.3k downloads). Every other trained artifact is niche (under 320 downloads), and none is credited with a verified public score above 0.953. Several teams have published their own fine-tunes, synthetic-pretrained models and division nets, all built on the same TemporalUNet3D + node-transformer format. None comes with an LB claim above the public plateau.

### Cited Findings: the core stack
- **`pilkwang/biohub-tracking-support-pack-50ep-v1`** (22,183 downloads, updated 2026-07-08 **[possibly stale]**). Contains `repo/` (train/predict_unet_transformer.py, TemporalUNet3D, SimpleNodeTransformer, metrics), the 50-epoch split_0 `edge_predictor_best.pth`, source_scripts and requirements. Licence CC0. — [dataset](https://www.kaggle.com/datasets/pilkwang/biohub-tracking-support-pack-50ep-v1)
- **`pilkwang/biohub-temporal-unet3d-seed314159-v1`** (8,399 downloads, 2026-07-20 **[possibly stale]**). Same repo layout; the second-seed UNet+transformer used as the "secondary" model. Topic 743222 and topic 742064 say its own `split_manifest.json` shows it was trained on all 199 train videos. — [dataset](https://www.kaggle.com/datasets/pilkwang/biohub-temporal-unet3d-seed314159-v1); [743222](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/743222); [742064](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/742064)
- **`pilkwang/biohub-deepcenter-unet3d-center-prior-v1`** (7,349 downloads, 2026-07-07 **[possibly stale]**). A full-frame center detector: `weights/full_frame_center/best.pt` and `checkpoint_last.pt` (~38 MB each), gate calibration CSVs, `history.csv`, `split_manifest.json`, and the training script `train_full_frame_center_detector.py`. — [dataset](https://www.kaggle.com/datasets/pilkwang/biohub-deepcenter-unet3d-center-prior-v1)
- **`anvithpothula/biohub-v1284-head-s075`** (311 downloads, 6 votes, updated 2026-09-20). One file, `v1284_head.pt` (33,913 bytes). CC0. Subtitle: "biohub competition, produced 0.953 score". Description: "produced 0.953 score in https://www.kaggle.com/code/anvithpothula/biohub-x138". — [dataset](https://www.kaggle.com/datasets/anvithpothula/biohub-v1284-head-s075)
- `pilkwang/biohub-local-association-ranker-unet300-v1` (1,230 downloads, 2026-07-10 **[stale]**) is a 20 KB association ranker. It was used by the August "no-hack" kernels (yusuketogashi, tangai1 …) and is not used by the current top kernels. — [dataset](https://www.kaggle.com/datasets/pilkwang/biohub-local-association-ranker-unet300-v1)

### Cited Findings: other trained artifacts published 2026-09-10 or later (none mounted by a top-ranked public kernel)
- **`giorgosi/biohub-divnet-v2`** (502 downloads, 2026-09-07 **[borderline stale]**, CC BY 4.0). `best_overall.pt` (5.6 MB). The manifest describes a "division event detection (per-node, 3-frame + marker)" model: `divnet_unet3d_gap` with 16 base channels, 5 input channels (image lags −1..2 plus a Gaussian center marker), a 16×32×32 crop, 4 folds and seed 314159. Trained on 199 movies, 17,346 samples and 151 divisions. OOF AUC is 0.845 single and 0.887 ensembled; hits@1 = 0.278 and hits@10 = 0.662. Kernels that use it are the haideptry 0.948/"0.951" family and andnyu reproductions. — [dataset](https://www.kaggle.com/datasets/giorgosi/biohub-divnet-v2)
- **`bhpepper/biohub-synthetic-5fold-ensemble-v1`** (268 downloads, 2026-09-19). Five `synthetic_fold{0-4}_best.pth` checkpoints plus `synthetic_5fold_swa.pth`, ~8.36 MB each, which matches the size of the pilkwang edge_predictor. `ensemble_summary.json` reports mean proxy score 0.967 and mean recall 0.968, plus "parameter drift vs stage1 base 0.164". Those are proxy numbers, not LB. Used only by andnyu/biohub-947-synthetic-edge and andnyu/biohub-synthetic-conditional-third-model (0 votes). — [dataset](https://www.kaggle.com/datasets/bhpepper/biohub-synthetic-5fold-ensemble-v1)
- **`georgexue666/biohub-precision-pool2-weights`** (127 downloads, 2026-09-20). A 3D UNet heatmap detector with **pool=2** (twice the XY resolution of the public pool-4 model), base 24 channels and physical σ = 0.8 µm. Three checkpoints are included (epochs 22/12/19, val recall@K at 4 µm ≈ 0.73), along with a matching pool-2 temporal edge predictor (`pool2_edge_best_ep10.pth`). Trained on "D1.json (128 train movies, 32 validation movies)". No public kernel uses it. — [dataset](https://www.kaggle.com/datasets/georgexue666/biohub-precision-pool2-weights)
- **`leonixis/biohub-v5-candidates`** (110 downloads, 2026-09-21). Per-epoch checkpoints (ep025/040/045/055/059) from an "all-train (199 videos, 60 epochs, warm start from v3res) run; LB checkpoint-pick set". Related repacks: `leonixis/biohub-p400-pipeline` ("pilkwang 400ep"), `biohub-p314159-pipeline`, `biohub-deepcenter-pipeline`, and `biohub-v1/v2/v3-pipeline`. — [dataset](https://www.kaggle.com/datasets/leonixis/biohub-v5-candidates)
- **`majidaleissa/biohub-bio122-cross-domain-secondary-v1`** (102 downloads, 2026-09-22). Three `edge_predictor_best.pth` files (split_0/1/2) in the pilkwang pack format. The name suggests a "cross-domain secondary" model, i.e. trained across embryos. There is no description and no kernels use it. — [dataset](https://www.kaggle.com/datasets/majidaleissa/biohub-bio122-cross-domain-secondary-v1)
- **`josephadamski91/biohub-v1327-w3-real-model`** (231 downloads, 2026-09-12). `model.pth` (8.3 MB). The receipt says "256 centered real-W3 detector updates from exact V1274; transformer frozen", i.e. a detector-only fine-tune of the pilkwang-format model. Used by alfonso1799 "top-3-push" v49/v50 and ozermehmet candidates, none top-ranked. — [dataset](https://www.kaggle.com/datasets/josephadamski91/biohub-v1327-w3-real-model)
- **`easonyanyan/biohub-exposure-bias-weights-v1`** (2026-09-20). edge_predictor checkpoints (best, ep8/11/12), no description. `youyuany123/biohub-finetuned-unet-v2` (2026-09-21). A single split_0 edge_predictor. `fagbolapeter/biohub-trained-4ep` (2026-09-21). A 4-epoch fine-tune plus `splits_all199.json`. `soutasakurai/biohub-vector-field-unet-checkpoint-public` (2026-09-15). A different architecture, "biohub-vector-field-unet3d": 3 input channels plus 2 difference channels, 11 outputs (flow scale 16 µm, split scale 8 µm), trained on 199 sequences. `shalukumari456/biohub-divnet-w` (26 KB, 2026-09-23) and `biohub-divsynth` / `biohub-cpsam-novel` (a Cellpose-SAM centroid set). None of these has an LB claim or a top-ranked user. — [easonyanyan](https://www.kaggle.com/datasets/easonyanyan/biohub-exposure-bias-weights-v1); [soutasakurai](https://www.kaggle.com/datasets/soutasakurai/biohub-vector-field-unet-checkpoint-public); [shalukumari456](https://www.kaggle.com/datasets/shalukumari456/biohub-divnet-w)
- **HOCT assets:** `sjlee101/biohub-hoct-020-wheels` holds unmodified hoct 0.2.0 / spatial_graph / pooch wheels. Its description says "Weights are NOT included: use musculer/biohub-hoct-general-v0-official (general_v0.pt)". It is used by the sjlee101 lf-hoctveto family and by malikhammadfarooq's speedup fork (September 10–14). `rudispresence/biohub-stabledet-hoct-code` holds StableDet-HOCT and point-query lineage inference code. — [sjlee101](https://www.kaggle.com/datasets/sjlee101/biohub-hoct-020-wheels); [rudispresence](https://www.kaggle.com/datasets/rudispresence/biohub-stabledet-hoct-code)
- **External-data mirrors:** `giorgosi/biohub-zsns001-relay-leg1…11` and `zsns003-relay-leg1…4` are about 11–17 GB each, uploaded 2026-09-19 and 2026-09-20. From the names, these look like chunked uploads of the Zebrahub ZSNS001/ZSNS003 films. Each has fewer than 21 downloads. — [leg1](https://www.kaggle.com/datasets/giorgosi/biohub-zsns001-relay-leg1)
- **Synthetic training data:** the CC0 set from José Freitas is 18.5 GB: 1,539 static volumes and 2,174 time sequences with full lineage, 165,267 labelled divisions and 4.06M nodes. It is published as notebook output (`josefreitasalvesneto/biohub-synthetic-dataset`), not as a Dataset. The division rate is deliberately inflated to 4.07% of nodes against about 0.26% in real data. — [topic 732103](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/732103) **[possibly stale, 2026-08-01]**

### Inferences
- No public artifact carries a verified LB above 0.953. The pool-2 detector and the "hires" idea (next section) are the only public signals pointing toward higher-resolution detection.

### Gaps
- Most descriptions are empty. What majidaleissa, easonyanyan and youyuany123 trained on is unknown.
- `musculer/biohub-hoct-general-v0-official` was not inspected.

---

## Q3. What have the top-10 leaderboard teams disclosed?

### Takeaway
None of the top-10 teams has published a write-up. What they have said in the forum:

- **Sergio Alvarez (0.975):** synthetic volumes gave no clear gain. He points to external zebrafish data (the Ultrack/Zebrahub embryo) being similar and legal to use.
- **Tang (0.970):** retrain the model rather than tune post-processing on the public checkpoint. Order the work detection → linking → division. Most of his gain came from model improvements.
- **Soheil Ayati (0.968):** validate whole movies with the official scorer and movie-level OOF splits, and first classify misses as missing nodes versus wrong associations.

There is also third-party, unverified evidence tied to yu4u (0.973). It points to a self-trained, higher-resolution ("hires", XY downsample ×2) 3-model ensemble with a long-trained detector, loaded from a private inference pack.

### Cited Findings: leaders' own words
- **Sergio Alvarez** (tied first, 0.975), 2026-09-05, topic 739731: "I've tried the synthetic volume idea for ~2 weeks with no clear improvement in my scores, so I dropped it … it helped improve a little in the CZII competition (Polnet was used there)". He suggests the DaXi microscope paper as a reference. **[possibly stale]** — [739731](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/739731)
- **Sergio Alvarez**, 2026-09-15, topic 741386, on the public Ultrack embryo (2024_03_22_dorado/stabilized.zarr): "they are not the same embryos used in training, but they are very similar and the spacing is the same … you just have to extract chunks from it because it's not the same 64×256×256 size". On the labels: "I think it's based on their methods (ultrack?/hoct?) + manual review". — [741386](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/741386)
- **Sergio Alvarez**, 2026-09-05, topic 739686: "Every node/edges removal I've done reflected public lb/cv score". His public LB and CV track each other. — [739686](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/739686)
- **Tang** (0.970), 2026-08-16, topic 734604: "I'd recommend retraining the model instead of just using the public ckpt. unet+transformer is a strong approach, but there are still things you can improve, like preprocessing, model architecture … the current ckpt has kind of hit a wall". On 2026-08-19: "for modeling, use gpt or something to rebuild the training pipeline from the public notebook … treat it like a normal CV task"; he is "not working on" track optimisation. **[possibly stale]** — [734604](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/734604)
- **Tang**, topic 737543 (2026-08-27 and 2026-08-29): "there's a 'correct' order … detection -> linking -> division. detection should come first" and "in my case, most of the gains come from model improvements." **[possibly stale]** — [737543](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/737543)
- **Tang**, 2026-08-15, topic 735352: "Build a reliable CV, and trust it. Use external datasets or synthetic data to make our model more robust on division cells prediction." **[possibly stale]** — [735352](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/735352)
- **Soheil Ayati** (0.968), 2026-08-23, topic 737101 (20 votes): "Break your missed edges into two categories: missing endpoint nodes and incorrect associations … many 'linking' issues actually originated earlier during node selection, so improving the edge model won't necessarily help. Always validate complete movies using the official scorer and movie-level OOF splits. Edge-level random CV can be highly misleading." **[possibly stale]** — [737101](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/737101)
- **OzanM.** (0.965) posted only an unrelated reply. No posts were found in the 50 downloaded threads from Gabriel, yu4u, ymg_aq, tatsutaka, unicellular, z7777, VOXEL ART or slime.

### Cited Findings: other signals from the upper field
- **Third-party claim, unverified.** The recon notes of team adonis122, published as a Dataset, say that on 2026-09-18 they pulled `yongjilyu/biohub-ct-sp402` ("author = yu4u") and found plain `predict_unet_transformer.py` + ILP with det-threshold 0.99 and ILP appearance 1.0 / disappearance 2.0. The delta was "402ep weights: a self-trained detector at 402 epochs" from a private pack `yongjilyu/biohub-ct-inference-pack`. That kernel now returns 403 Forbidden (checked 2026-09-25), and the link from yongjilyu to yu4u is not established. — [adonis122/biohub-vm-drops RECON_20260918_public_scan.md](https://www.kaggle.com/datasets/adonis122/biohub-vm-drops)
- **Verified today.** yongjilyu's one remaining public kernel is `yongjilyu/biohub-ct-sub` (run 2026-09-18, GPU T4, internet off). Its docstring reads "3-model hires ensemble + ILP inference … Val: 0.8766 (19-video fold). Runtime for ~199 hidden samples: ~4.5h". What it does:
  - loads `/kaggle/input/datasets/yongjilyu/biohub-ct-inference-pack` (private; `dataset_sources` is blank in the metadata) with its own `celltrack` package;
  - rebuilds the test cache at **XY downsample ×2** (`vol[:, :, ::2, ::2]`), where the public stack uses ×4;
  - averages logits over `hires1/2/3.pth`;
  - runs the ILP with `--det-threshold 0.88079708 --edge-threshold 0.40 --max-link-um 8 --ilp-appearance 1.0 --ilp-disappearance 1.0`.

  — [kernel](https://www.kaggle.com/code/yongjilyu/biohub-ct-sub); local copy `public\research_pull\yongjilyu__biohub-ct-sub\biohub-ct-sub.py`
- **hikaggler** (a 0.947 public-notebook score; his own pipeline reaches 0.939), 2026-09-17/18, topic 741749. On a 24-video hold-out, pretraining the detector and linker on the José synthetic sequences (497 of 2,174, 80 epochs), then fine-tuning on the 175 real videos for 60 epochs, gave +0.012–0.018 over training from scratch (0.9146 → 0.9269). Using all 2,174 sequences was worse (−0.005). The gain "buys nothing on divisions". Things that did not move the LB: a deeper or wider U-Net, 60 → 131 epochs, strong augmentation, Gaussian or local-softmax losses, a 2 → 9 frame window, and a trained division head (±0.001 LB). Conditional two-model fusion helped; plain averaging did not. Node-count calibration predicted LB movement best. His local CV vs LB correlation was r ≈ −0.2 in the 0.93–0.95 band. — [741749](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/741749)
- **OmerZalman** (~0.95), 2026-09-21, topic 742266: "you have to improve all parts and a guy who was like 0.969 told me this as well". Hearsay. — [742266](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/742266)
- **hengck23**, 2026-09-08/15, topic 740145:
  - a peak-refinement net prunes 13.1% of peaks at 99.45% recall and cuts localisation error from 1.18 to 0.97 voxels. He uses it to build better dense training labels, not at inference.
  - He published `hengck23/end2end-cell-linker-raw-edge-ja-0-9-no-ilp` (raw edge Jaccard ~0.90, "trained without kaggle annotation … dense3d label + augmentation").
  - He points to Ultrack UNet weights (`public.czbiohub.org/royerlab/ultrack/unet_weights/unet-daxi.pt`, `unet-simview.pt`) and argues the Kaggle GT derives from Ultrack segmentation, sometimes marking "cell corners".

  — [740145](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/740145)
- **Host ruling:** Zebrahub imaging and tracking data (including `*_tracks.csv`) are allowed, with "no overlap with the test set" (Thibgolds, 2026-08-13). — [734330](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/734330)
- **Plateau reports on the public stack:** Justin CH123 (topic 742266) ran 10 single-knob changes, all lost, with LB loss tracking the change in node count. imissher (topic 743222, 2026-09-25) ran 8 experiments, all negative; "Motion relink off" was +0.017 locally and −0.002 on LB. sghwr (topic 742131) found that blending private models into the public stack never improved the public LB. — [742266](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/742266); [743222](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/743222); [742131](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/742131)
- **Shake-up risk:** Georgy Mamarin, topic 735352 (2026-09-17), cites @ramarlina's ±0.14 movie-to-movie spread on a leave-one-embryo-out hold-out. He says the public board "runs about 10% above that hold-out" and that the public set is 29% of test. — [735352](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/735352)

### Inferences
- What the leaders have said converges on own-trained models, with detection first. The public stack's post-processing is exhausted. The concrete (unverified) glimpse of an upper-board pipeline is a self-trained ensemble at twice the public XY resolution, a long-trained detector, and a plain ILP with a lower det-threshold (0.88) and a 0.40 edge threshold.
- Synthetic pretraining is contested. It gave +0.012–0.018 in one mid-table report but "no clear improvement" for the rank-1 team.
- External real zebrafish data (Zebrahub / the Ultrack embryo) is legal and was pointed to by the rank-1 team. It is a plausible source for more training volume, including for v1284-style heads that the requester notes are volume-limited.

### Gaps
- No top-10 team has posted a solution write-up; these usually appear after the deadline.
- Gabriel, yu4u, ymg_aq, tatsutaka, unicellular, z7777, VOXEL ART and slime left no forum trace in the 50 threads downloaded.
- 6 threads failed on 429 rate limits: 726521 (HOCT), 723655, 717109, 716952, 716793, 716062.
- The web search found only GitHub repos from mid-table participants (e.g. [JunhaoLiXD/Biohub_Cell_Tracking](https://github.com/JunhaoLiXD/Biohub_Cell_Tracking)) and no leader write-ups.

---

## Q4. Current public LB top-20 and deadline

### Takeaway
The public LB top is **0.975** (Gabriel and Sergio Alvarez), and 0.964 is needed for the top 20. The competition closes **2026-09-29 23:59 (UTC)**, and 3,897 teams have entered.

### Cited Findings
- From `kaggle competitions list -s biohub`: deadline **2026-09-29 23:59:00**, category Research, reward 60,000 USD, **3,897 teams**. — [competition](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development)
- Public LB from `kaggle competitions leaderboard … -s`, 2026-09-25:

| # | Team | Score | Last submission |
|---|---|---|---|
| 1 | Gabriel | 0.975 | 09-25 |
| 2 | Sergio Alvarez | 0.975 | 09-24 |
| 3 | yu4u | 0.973 | 09-23 |
| 4 | ymg_aq | 0.971 | 09-25 |
| 5 | tatsutaka | 0.971 | 09-24 |
| 6 | Tang | 0.970 | 09-24 |
| 7 | unicellular | 0.969 | 09-25 |
| 8 | z7777 | 0.969 | 09-25 |
| 9 | VOXEL ART | 0.968 | 09-25 |
| 10 | Soheil Ayati | 0.968 | 09-24 |
| 11 | slime | 0.968 | 09-25 |
| 12 | Kayla L. | 0.967 | 09-25 |
| 13 | Burhan Ul Tayyab | 0.967 | 09-24 |
| 14 | Zyy7390 | 0.966 | 09-25 |
| 15 | Ryo Hasegawa | 0.966 | 09-25 |
| 16 | Corwin | 0.965 | 09-25 |
| 17 | Shoko | 0.965 | 09-24 |
| 18 | OzanM. | 0.965 | 09-24 |
| 19 | The Boys | 0.964 | 09-25 |
| 20 | Yaroslav | 0.964 | 09-25 |

  — [leaderboard](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/leaderboard)
- The adonis122 recon notes recorded a top 5 on 2026-09-18 of yu4u 0.973, Sergio Alvarez 0.970, Soheil Ayati 0.968, unicellular 0.966 and Tang 0.966. The frontier therefore moved about +0.005 in a week. — [adonis122/biohub-vm-drops](https://www.kaggle.com/datasets/adonis122/biohub-vm-drops)

### Inferences
- There is a gap of more than 0.011 between the best public notebook (~0.953) and the top 20 (≥0.964). About 4 days remained at the time of this research.

### Gaps
- The requester's own current rank was not looked up.
