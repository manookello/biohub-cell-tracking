# Trained components (and their training-data design) that most improve 3D+t cell-tracking scores

Scope note: as of 2026-09-25. The Biohub metric is `adj_edge_jaccard + 0.1 * division_jaccard`, nodes matched within 7 um. The closest CTC analogues are LNK (the linking part of AOGM) for edge Jaccard, and BC(i) / division F1 / "FP div + FN div" counts for division Jaccard. Evidence is marked **[3D]** when it is on 3D fluorescence nuclei data and **[2D]** when it is 2D only.

## Q1. Learned linking / association (Trackastra, HOCT, Ultrack, GNNs, Linajea). What training data do they need, and what do they gain over heuristic linking?

### Takeaway
Learned association gives very large gains over distance-only linking, mostly on divisions. On 2D bacteria, Trackastra cut false-positive divisions from 298 to 2 and false-negative divisions from 194 to 3 against distance+ILP. Every method with published gains trains on **fully annotated** (dense) lineages, or on dense annotations inside masked neighbourhoods. None of them trains on 2.8%-sparse edges. On 3D the strongest evidence is Linajea+cell-state classifier (C. elegans) and HOCT (CTC, 16 datasets, 2D and 3D). Topology-only GNN message passing underperforms, because candidate graphs are not homophilous.

### Cited Findings
- **Trackastra [2D only in the paper]:** a transformer predicts pairwise associations inside a sliding temporal window (s=6) from per-object features. The loss is BCE on a "parental softmax" (each cell has at most one parent) plus a sigmoid term (λ=1e-2). Element weights are λ_div=10 for division edges and λ_cont=1, and associations are trained up to Δt=2. Augmentation covers flips, shifts, rotations, shear, scaling, intensity changes and temporal subsampling. Training needs full segmentation and tracking GT (CTC format): bacteria had 31 videos, ~100k cells and ~9k divisions; DeepCell had ~600k cells and ~2k divisions — [Trackastra arXiv 2405.15700](https://arxiv.org/html/2405.15700)
- Trackastra bacteria table [2D]:
  - Distance greedy: TRA 0.944, AOGM 1511, FP edges 447, FN edges 451, FP divs 298, FN divs 194.
  - Distance ILP: TRA 0.962, AOGM 1065, FP divs 165, FN divs 193.
  - Trackastra with points only (no appearance features) + ILP: AOGM 136, FP/FN divs 20/29.
  - Trackastra greedy: AOGM 36, FP/FN divs 5/3.
  - Trackastra ILP: AOGM 23, FP/FN divs 2/3.
  - So learned association alone, with greedy linking, cuts AOGM by ~70% against the best prior method — [Trackastra PDF](https://arxiv.org/pdf/2405.15700)
- Trackastra ablations [2D]:
  - Removing the parental softmax: AOGM 14.8 → 18.8.
  - Removing positional encodings: AOGM 136 → 235.
  - Greedy vs ILP on Trackastra scores: AOGM 36 vs 23.
  - Source: [Trackastra arXiv](https://arxiv.org/html/2405.15700)
- DeepCell comparison [2D]: the Ben-Haim GNN (CellTrackerGNN) had Div F1 0.18 with AOGM 128.3. Trackastra greedy had Div F1 0.90 (AOGM 11.9) and Caliban LAP had 0.97. A message-passing edge classifier can have good TRA and still very poor division F1 — [Trackastra PDF](https://arxiv.org/pdf/2405.15700)
- The Trackastra paper itself reports no 3D results. The authors only "expect" it to scale to 3D — [Trackastra arXiv](https://arxiv.org/html/2405.15700). The repo does ship a `ctc` model trained on "all Cell Tracking Challenge 2D and 3D datasets with ground truth", described as the successor to the ISBI 2024 CTC generalizable-linking winner — [trackastra pretrained.json](https://github.com/weigertlab/trackastra/blob/main/trackastra/model/pretrained.json). Linking modes: `greedy_nodiv`, `greedy`, `ilp` (motile) — [weigertlab/trackastra](https://github.com/weigertlab/trackastra)
- **HOCT [2D+3D, CTC]:**
  - Architecture: edge-centric. Node self-attention (4 layers, 3D RoPE) builds edge tokens [z_i‖z_j]. Then 4 edge self-attention layers with a line-to-line 3D distance bias, and a parental-softmax head.
  - Inputs: only 19 hand-crafted features — t,z,y,x, equivalent diameter, intensity min/max/mean/std, 3×3 inertia tensor, and distance to the FOV border. No image encoder.
  - Candidate edges: detections within τ=300 px across frames. True-edge rate is ≈20%.
  - Loss: focal loss (γ=3.5) on the parental-softmax probabilities, with division edges up-weighted 3.5×.
  - Training: 16 CTC datasets / 32 sequences, crops, 3D affine transforms, feature dropout p=0.2, 50k steps, ~18 h on one H200.
  - Source: [HOCT arXiv 2607.11754](https://arxiv.org/html/2607.11754v1)
- HOCT results [CTC hidden test]:
  - Overall: CLB 0.930, LNK 0.985, BIO 0.875, ranked 1st on all three.
  - Fluo-N3DH-CE: CLB 0.950, LNK 0.986, BIO 0.913.
  - Bacteria benchmark: AOGM 6.36±1.35 vs Trackastra+SAM2.1 at 6.53±1.68; division F1 0.9962.
  - Source: [HOCT arXiv](https://arxiv.org/html/2607.11754v1)
- HOCT edge-aggregator ablation (CLB / LNK / BIO):
  - FAGCN GNN: 0.909 / 0.981 / 0.837
  - GAT: 0.916 / 0.982 / 0.851
  - Edge-Transformer with no geometric bias: 0.922 / 0.982 / 0.862
  - HOCT: 0.926 / 0.983 / 0.867
  - Line-graph homophily is H_adj = 0.01±0.04. For a true edge, only 29% of edges that share a node are also true. So graph topology carries almost no signal, and GNN aggregation is not what gives the gain — [HOCT arXiv](https://arxiv.org/html/2607.11754v1)
- HOCT ILP ablation (CLB):
  - Δt=1 only: 0.909
  - + variable appearance probability: 0.914
  - + long links alone: 0.877 (worse)
  - + long links + two-pass tracklet solver: 0.897
  - All three: 0.920
  - Source: [HOCT arXiv](https://arxiv.org/html/2607.11754v1)
- HOCT incremental correction: a frozen HOCT backbone plus a logistic-regression head, refit on 20 annotations/round for 20 rounds, cut AOGM from 1418 to 587 (−58.6%) with uncertainty sampling. Trackastra+LoRA only managed −6.75%. Refitting a small head on frozen edge embeddings is sample-efficient — [HOCT arXiv](https://arxiv.org/html/2607.11754v1)
- **Linajea [3D light-sheet embryos, sparse labels]:**
  - Model: a 4D U-Net predicts a Gaussian-blob cell indicator plus per-voxel **movement vectors pointing to the same or parent nucleus centre in the previous frame**. Node and edge costs feed an ILP.
  - Trained from ~10k–30k sparse point annotations (8–24 h of annotation), with the loss restricted to a mask around each annotation.
  - Mouse: 75.8% of 1-h lineages fully correct vs 31.8% for TGMM.
  - Errors per GT edge: 0.049 (mouse), 0.050 (Drosophila), 0.078 (zebrafish).
  - Replacing movement vectors with nearest-neighbour greedy linking landed "between TGMM and our method".
  - Sources: [Linajea bioRxiv](https://www.biorxiv.org/content/10.1101/2021.07.28.454016v1.full); [Nature Biotech](https://www.nature.com/articles/s41587-022-01427-7)
- **Ultrack [3D]:** needs no training data. It selects segments from a hierarchy of hypotheses with an ILP. CTC hidden-test rankings at submission: 1st CTB on Fluo-N3DH-CE (TRA 0.987), Fluo-N3DL-DRO (TRA 0.802) and TRIF (TRA 0.955). For DRO/TRIF, image processing beat a U-Net trained on pseudo-labels from classical segmentation — [Ultrack arXiv 2308.04526](https://arxiv.org/pdf/2308.04526)
- **Ben-Haim & Riklin Raviv GNN (ECCV 2022):**
  - Method: edge classification on a spatio-temporal graph, with deep-metric-learning node features and a message-passing network that updates both nodes and edges. Needs full GT tracks.
  - CTC TRA: Fluo-N3DH-SIM+ 0.974, ranked 1/11. That is the only 3D dataset in the paper, and it is synthetic.
  - C2C12 ablation: the edge encoder is decisive. PDN without it scored AA 0.205; EP-MPNN scored AA 0.994.
  - Source: [Ben-Haim arXiv 2202.04731](https://arxiv.org/pdf/2202.04731)

### Inferences
- For Biohub, the learned-association lever is not "a bigger transformer". It is **explicit division supervision in the association loss**: parental softmax, division-edge weight ×3.5–10, focal loss, and Δt=2 candidates. The current node transformer is trained only on the sparse GT edges. With 151 divisions it has almost no division signal, which fits the fact that the ILP produces zero divisions.
- HOCT shows 19 geometric/intensity features can beat image-encoder models. A HOCT-style edge classifier trained on **dense Zebrahub Ultrack tracks** (670k nodes) with a Biohub-like candidate graph is feasible and cheap to run. The internal notes record a pretrained-HOCT veto giving +0.004. A retrained or fine-tuned head (logistic head on frozen HOCT edge embeddings, fit on Biohub's sparse edges) is the sample-efficient next step suggested by HOCT's incremental-correction result.
- Linajea is the closest published analogue to Biohub: 3D light-sheet embryos, sparse point labels, a U-Net centre heatmap and an ILP. Its main learned linking signal is a **backward movement-vector (offset-to-parent-centre) head** trained only in masked annotated neighbourhoods. A movement-vector head on the existing U-Net could replace the Hungarian motion relink's velocity term with a learned one.
- Mapping: CTC LNK ≈ 0.98–0.99 for the top 3D methods, compared with Biohub edge Jaccard ≈ 0.91–0.93. The Biohub gap likely comes more from detection/node matching than from linking. See Q6.

### Gaps
- There is no published 3D Trackastra number. I found no number for the `ctc` model's 3D performance specifically.
- HOCT per-dataset numbers were read for CE only. I did not retrieve DRO/TRIF (3D light-sheet embryo) figures.
- None of these papers trains association on ~3%-sparse edges. The Linajea masking recipe is the only sparse-label evidence for association.

## Q2. Division detection: dedicated classifiers and parent-daughter predictors in 3D+t. How are their training sets built, and what do they gain?

### Takeaway
The best 3D evidence (Hirsch et al., MICCAI 2022, C. elegans, built on Linajea) is a **per-candidate cell-state classifier** (3D ResNet18: parent / daughter / continuation / polar body). Its scores enter the ILP as node costs, with hard constraints that parent→daughter edges come in pairs. It cut false-positive divisions by ~17× (0.89 → 0.053 per 1000 GT edges) and total division errors by ~2.6× (1.2 → 0.46). Edge errors (FP 3.6 → 3.7, FN 5.5 → 5.6 per 1000) did not change. It took #1 DET/TRA on Fluo-N3DH-CE. Adding the ILP was also necessary: without it, FP divisions were 1.6.

### Cited Findings
- Hirsch et al. cell-state classifier:
  - A 3D ResNet18 classifies each detected candidate as parent (about to divide), daughter (just divided), continuation, or polar body.
  - The ILP gains per-node binary state variables, with constraints: exactly one state per selected node; if u is parent and edge (u,v) is selected, v must be daughter, and vice versa.
  - Weights w_parent/w_daughter/w_continue scale the classifier scores, and there is a constant division cost w_div.
  - All ILP weights are fit with a structured SVM against the "best effort" solution given the candidates.
  - Source: [Hirsch et al. arXiv 2208.11467](https://arxiv.org/abs/2208.11467)
- Ablation on mskcc-confocal, per 1000 GT edges:

  | Configuration | FP | FN | FPdiv | FNdiv | div sum | TRA |
  |---|---|---|---|---|---|---|
  | No ILP | 5.0 | 4.6 | 1.6 | 0.25 | 1.9 | 0.99464 |
  | Linajea (ILP, no classifier) | 3.6 | 5.5 | 0.89 | 0.26 | 1.2 | 0.99418 |
  | + cell-state classifier | 3.4 | 5.7 | 0.11 | 0.27 | 0.38 | 0.99437 |
  | + classifier + sSVM | 3.7 | 5.6 | 0.053 | 0.40 | 0.46 | 0.99480 |
  | + polar-body filter | 2.5 | 5.5 | 0.048 | 0.39 | 0.44 | 0.99441 |

  Source: [Hirsch et al. PDF](https://arxiv.org/pdf/2208.11467)
- nih-ls isotropic light-sheet C. elegans, per 1000 GT edges: Linajea FPdiv 1.5 / FNdiv 0.40 / div sum 1.86. With classifier + sSVM: 0.20 / 0.49 / 0.69. Divisions off by one frame were not counted as errors — [Hirsch et al. PDF](https://arxiv.org/pdf/2208.11467)
- CTC Fluo-N3DH-CE: JAN-US (this method) reached DET 0.981 / TRA 0.979, beating Elephant (0.979 / 0.975) at submission time — [Hirsch et al. PDF](https://arxiv.org/pdf/2208.11467)
- Trackastra and HOCT handle divisions inside the association model rather than with a separate classifier:
  - Trackastra: parental softmax plus λ_div=10 — [Trackastra](https://arxiv.org/html/2405.15700)
  - HOCT: focal loss with division weight 3.5×, and at most 2 outgoing edges per node in the ILP — [HOCT](https://arxiv.org/html/2607.11754v1)
- Kaiser et al. (2024) report that making a multi-hypothesis tracker mitosis-aware, with test-time-augmentation-based aleatoric uncertainty, improves biologically-inspired metrics "by a factor of approximately 6". I could not retrieve per-dataset numbers — [arXiv 2403.15011](https://arxiv.org/abs/2403.15011)
- A Kaggle Biohub public solution reported that geometric post-hoc division edges were **disabled** because they lowered the LB in controlled experiments. Its best reproduced public configurations were 0.941 and 0.944 — [JunhaoLiXD/Biohub_Cell_Tracking](https://github.com/JunhaoLiXD/Biohub_Cell_Tracking)

### Inferences
- The most directly transferable recipe is a **node-level cell-state classifier**: parent-at-t / daughter-at-t+1 / continuation. It runs on the pipeline's own detections, takes a small 3D+t crop (e.g., t−1..t+1) around each candidate, and is trained on the 151 annotated divisions plus dense Zebrahub divisions. Its score becomes (a) a node cost in the ILP, allowing forks only where parent and two daughters are consistent, or (b) a gate on the existing "safe division" heuristic.
- The result above shows the classifier mostly removes **false** divisions (17×) and does not add recall. That fits Biohub's division Jaccard of ~0.2 only if a large share of current division errors are FPs. The internal notes say 66% of missed divisions never get a candidate, and many second daughters are linked to the wrong node. That suggests pairing the classifier with a **parent-driven daughter-search** candidate generator.
- Training-set construction implied by these papers:
  - Positives: GT parent at t and daughters at t+1. Hirsch treats off-by-one-frame divisions as correct, so labels could be widened to ±1 frame.
  - Negatives: continuation cells, including hard negatives near divisions (mother at t−2, daughters at t+2) and close non-sister neighbour pairs.
  - Class weighting: Trackastra and HOCT use explicit division up-weighting (×3.5–10). I found no source giving a specific oversampling ratio for a separate classifier.

### Gaps
- Hirsch et al. do not report class balance, crop size or temporal window for the ResNet18 in the pages I read. Those may be in the supplement, which I did not retrieve.
- I found no 3D light-sheet zebrafish division-classifier paper with quantitative division F1.
- Kaiser et al. per-dataset division numbers were not retrieved.

## Q3. Training with sparse labels: masking, positive-unlabeled learning, pseudo-labelling / self-training, teacher-student, test-time adaptation.

### Takeaway
The proven 3D recipe for sparse point labels is **loss masking around annotations**, from both Linajea and ELEPHANT. ELEPHANT built a full 23,829-nucleus C. elegans lineage with ~2% manual annotation through incremental self-training plus proofreading. At CTC scale, training on **dataset-specific silver truth** (dense pseudo-labels from top methods) improved results. The gain was usually small or moderate, but 10–15%+ on sparsely annotated datasets. Positive-unlabeled (PU) losses and heatmap pseudo-label domain adaptation help detection, but that evidence is 2D histopathology/cell culture.

### Cited Findings
- Linajea trains the cell-indicator network with a mask of user-defined radius around each point annotation, and computes MSE only inside it, so it never learns "background" in unannotated regions. The movement-vector loss uses two masked regions whose weighting changes at iteration 200k — [Linajea bioRxiv](https://www.biorxiv.org/content/10.1101/2021.07.28.454016v1.full)
- ELEPHANT: detection and linking (flow) models are trained incrementally from sparse annotations. On CE1, a complete lineage over 195 timepoints (23,829 nuclei) was built in <8 h, starting from 4 annotated nuclei. About 2% (483 nuclei) were manually annotated — [ELEPHANT eLife 2022 (search summary)](https://elifesciences.org/articles/69380); [PubMed](https://pubmed.ncbi.nlm.nih.gov/34989675/)
- CTC 10-year paper on silver truth:
  - Gold truth covers only 17.8% of cell instances on average; silver truth covers 99.1%.
  - Per-dataset silver-truth training improved performance, mostly from the silver truth alone. The gain was "small or moderate" for most datasets and "between 10% and 15% or higher" for sparse-annotation datasets.
  - Fluo-N3DH-CE did **worse** with merged-all-datasets training because of higher density, overlap and mitosis, and lower temporal sampling.
  - Source: [Maška et al. 2023, Nature Methods (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10333123/)
- Ultrack's authors trained a U-Net on pseudo-labels from classical segmentation for DRO/TRIF (3D). The pure image-processing variant beat it, so naive pseudo-labels from a weaker method can hurt — [Ultrack PDF](https://arxiv.org/pdf/2308.04526)
- PU learning for cell detection with incomplete annotations [2D histopathology]: unannotated regions are treated as unlabeled, not negative, and a negative-class loss is derived from positive + unlabeled samples. It improved detection on four public datasets — [Zhao et al. arXiv 2106.15918](https://arxiv.org/abs/2106.15918); [extended, arXiv 2302.08050](https://arxiv.org/abs/2302.08050)
- Heatmap pseudo-labelling for unsupervised domain adaptation in cell detection [2D]: pseudo heatmaps are regenerated as clean Gaussians at predicted peaks, filtered by uncertainty, and added by curriculum. It "improved detection performance under different conditions" — [Cho et al. arXiv 2303.05269](https://arxiv.org/abs/2303.05269)
- The Biohub host baseline trains with "only edges with ground truth ... used for backpropagation — background detections and unannotated cells are ignored during training". It notes the baseline "was not trained to convergence" — [royerlab/kaggle-cell-tracking-competition](https://github.com/royerlab/kaggle-cell-tracking-competition)

### Inferences
- The observed under-detection on unseen imaging, and fine-tuning that only shifted the threshold, point to **calibration and domain shift** rather than capacity. The literature's matching remedies are:
  - Confidence-filtered self-training on the test-like embryo's unlabeled frames: Gaussian-regenerated heatmaps, peaks above a high threshold, plus temporal consistency (a detection kept only if linked at t±1).
  - PU-style handling of unannotated voxels instead of treating them as background.
  - Both have 2D evidence only. Ultrack's negative result warns that pseudo-labels from a *weaker* model can hurt.
- Zebrahub Ultrack tracks are effectively a **silver truth** for zebrafish. The CTC result (10–15% gains when gold truth is sparse) is the strongest published support for using them. The "merged training hurt CE" finding is a warning: dense external data should be mixed with in-domain Biohub labels, not substituted for them, and judged by embryo-holdout.

### Gaps
- I found no published 3D light-sheet nuclei paper that quantifies test-time adaptation (e.g., BN statistics adaptation or TENT) for detection.
- ELEPHANT's exact loss-masking details and flow-vs-nearest-neighbour linking gains were not retrieved: the eLife page failed to load and bioRxiv returned HTTP 1015.

## Q4. Sub-voxel localisation / centroid regression heads. Does better localisation improve linking?

### Takeaway
I found only indirect evidence that position accuracy matters for linking. Trackastra's positional-encoding ablation shows coordinates are the dominant association signal: removing positional encodings nearly doubled AOGM (136 → 235). HOCT reaches state of the art on geometry-only features. Linajea's gain comes from regressing *where the parent centre is*. I found no paper that isolates "centroid refinement → linking gain" in 3D.

### Cited Findings
- Trackastra: removing positional encodings raised AOGM from 136 to 235 [2D] — [Trackastra arXiv](https://arxiv.org/html/2405.15700)
- HOCT uses only geometric/intensity features (position, diameter, inertia tensor, intensity stats) and a 3D line-to-line distance bias. The geometric bias adds +0.004 CLB over an unbiased edge transformer — [HOCT arXiv](https://arxiv.org/html/2607.11754v1)
- Linajea regresses movement vectors to the previous-frame (parent) centre. Removing them for nearest-neighbour greedy linking was "substantially worse" [3D] — [Linajea bioRxiv](https://www.biorxiv.org/content/10.1101/2021.07.28.454016v1.full)
- The CTC 10-year paper reports that detection-driven strategies won on Fluo-N3DH-CE, and that detection quality correlates with track-fraction success (rho = 0.698 between TRA and TF) — [Maška et al. 2023 (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10333123/)

### Inferences
- In Biohub, a node counts only if it is within 7 um of GT, and an edge counts only if both endpoints match. So localisation acts through node matching, a threshold effect, more than through association. The observed +0.006 LB from a ≤2 um coordinate head fits this. The residual gain is probably concentrated in fast-moving or anisotropic-z cases near the 7 um boundary.
- A natural extension, backed by the Linajea evidence, is to turn the coordinate head into an **offset-to-previous-frame-centre (movement vector) head** trained on the same 383k detection-GT pairs plus Zebrahub tracks. That turns a localisation gain into a linking-cost gain.

### Gaps
- I found no 3D study that quantifies linking accuracy as a function of centroid error. The Chenouard 2014 particle-tracking comparison ([Nature Methods](https://www.nature.com/articles/nmeth.2808)) was not retrieved in enough detail to cite a specific result.

## Q5. Edge-level classifiers trained on the pipeline's own candidate edges (learning-to-rank / hard negatives). How to build the training set so it matches inference.

### Takeaway
Every strong learned linker builds training examples from the **same candidate-graph construction used at inference**:
- HOCT: all detection pairs within a radius, ~20% positives, focal loss.
- Trackastra: all objects in a window, a dense association matrix.
- Hirsch: ILP weights fit by structured SVM against the best feasible solution *on the predicted candidates*.

The consistent design choices are:
- Label candidate edges by matching predicted detections to GT.
- Keep all near-miss pairs as hard negatives.
- Up-weight division edges.
- Normalise over incoming edges (parental softmax), so each target gets one parent.

### Cited Findings
- HOCT candidate edges are detections within τ=300 px in later frames, with a true-edge rate of ≈20%. It uses focal loss γ=3.5 with division ×3.5, per-dataset sampling weights of 1.0–4.0, and feature dropout 0.2 — [HOCT arXiv](https://arxiv.org/html/2607.11754v1)
- Hirsch et al. fit the ILP weights (node selection, node score, track start, division, parent/daughter/continue, edge) with a structured SVM. The target is the "best effort" labelling y′, meaning the best feasible solution *given the predicted cell candidates and movement vectors*, under a Hamming loss. The sSVM matched hand-tuned grid search, and the Δ cost can trade FP against FN — [Hirsch et al. PDF](https://arxiv.org/pdf/2208.11467)
- Trackastra trains the association matrix over all objects in a window: parental softmax plus a weighted BCE, division ×10, Δt ≤ 2 — [Trackastra arXiv](https://arxiv.org/html/2405.15700)
- HOCT: a frozen backbone plus a logistic head refit on ~20 labels/round reduced AOGM by 58.6% over 20 rounds. It refits in ~2 min per round, against 40–55 min for LoRA — [HOCT arXiv](https://arxiv.org/html/2607.11754v1)

### Inferences
- Recipe for Biohub:
  1. Run the frozen detector on train films, or on Zebrahub films for dense labels.
  2. Build the exact inference candidate graph: same radius, same Δt, and after the same NMS/threshold.
  3. Match detections to GT within 7 um.
  4. Label an edge positive only when both endpoints match GT nodes linked in GT. Label it negative when both endpoints match GT nodes that are *not* linked in GT (a confident hard negative). Leave it unlabeled when either endpoint is unmatched in sparse Biohub GT; this is the PU issue from Q3.
  5. On dense Zebrahub, every edge can be labelled.
- A structured-SVM or grid fit of ILP weights on the *own* candidate graph (Hirsch) is a principled replacement for hand-tuned post-processing gates. It directly fixes an ILP where "a fork can never pay" by learning w_div together with parent/daughter scores.

### Gaps
- None of these sources evaluates edge classifiers trained on ~3%-sparse edge labels. The PU-edge design above is my inference, not a published result.

## Q6. What do CTC top 3D methods report as the biggest levers (TRA/DET/LNK), and how do they map to edge Jaccard + division Jaccard?

### Takeaway
The CTC 10-year analysis finds **detection quality, not the linking algorithm, separates methods**: there was no significant difference between ML and traditional linking. Top 3D embryo methods (Fluo-N3DH-CE) are detection-driven:
- JAN-US (Linajea + cell-state classifier): TRA 0.979
- Elephant: TRA 0.975
- Ultrack: TRA 0.987
- HOCT: LNK 0.986

Among published methods, divisions are the component where a learned model (a cell-state classifier or division-weighted association) gives multi-fold error reductions.

### Cited Findings
- The CTC paper found "no remarkable differences in the performance of machine learning-based and traditional linking techniques". Detection-driven strategies lead on Fluo-N3DH-CE. TRA correlates with track fractions (rho = 0.698) and with complete tracks (rho = 0.608). Most workflows tune tracking "indirectly or even manually as a post-processing step", which "limits the improvement" — [Maška et al. 2023 (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10333123/)
- Division-accuracy measures in the CTC are BC(i), branching correctness within a tolerance of i frames, and CCA, cell-cycle accuracy. High mitotic rate correlates with difficulty — [Maška et al. 2023 (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10333123/)
- CTC hidden-test results (from the Ultrack paper): Fluo-N3DH-CE 1st TRA 0.987; DRO 1st TRA 0.802; TRIF 1st TRA 0.955. In the leaderboard description, JAN-US "classif[ies] the cell states to detect division and assist the ILP", and MPI-GE-CBG is "DL-based with nearest neighbor linking" — [Ultrack PDF](https://arxiv.org/pdf/2308.04526)
- Hirsch argues a third-decimal TRA gain is meaningful: TRA 0.975 → 0.979 is a 16% reduction in manual curation — [Hirsch et al. PDF](https://arxiv.org/pdf/2208.11467)
- The metric "AOGM scores are larger when modeling mitosis events than just ignoring the mitosis edges", which shows how hard divisions are to score well — [arXiv 2012.12084](https://arxiv.org/pdf/2012.12084)
- Kaggle Biohub public solutions referenced in the search: a JunhaoLi repo reports reproduced public LB 0.941 and 0.944 from dual pretrained TemporalUNet3D + transformer association + ILP + motion/gap repair + DeepCenter division gates — [JunhaoLiXD/Biohub_Cell_Tracking](https://github.com/JunhaoLiXD/Biohub_Cell_Tracking)

### Inferences
- **Edge Jaccard** ≈ LNK computed only on nodes that match GT within 7 um, penalised by node-count mismatch. Because edge TPs need both endpoints matched, DET-like errors (missed or mislocated nodes) cap edge Jaccard even when linking is perfect. The CTC finding that detection separates methods therefore maps to "detector recall/calibration on the unseen embryo plus localisation" as the first lever for edge Jaccard.
- **Division Jaccard** ≈ BC(0) with a Jaccard denominator. It is worth 0.1×, but it is at ~0.2 with large headroom. A 2–3× reduction in division errors (the Hirsch magnitude) could plausibly move it to ~0.4–0.5. That would be ≈ +0.02–0.03 on the final score, larger than most remaining edge-Jaccard gains. This is an extrapolation from C. elegans with dense labels, not a measured Biohub number.
- Suggested priority from the evidence:
  1. A division / cell-state classifier (or division-weighted association head) wired into ILP costs with pair constraints. Build it from dense Zebrahub divisions plus Biohub's 151, with hard negatives from its own detections.
  2. Detector adaptation for the unseen embryo: silver-truth / self-training on unlabeled frames with confidence and temporal-consistency filters, and PU-style losses.
  3. A HOCT-style edge classifier (or a logistic head on frozen HOCT embeddings) trained on the pipeline's own candidate graph.
  4. A movement-vector head extending the coordinate head.

### Gaps
- I found no published direct mapping between CTC TRA/LNK and a Jaccard-of-edges metric. The mapping above is my reasoning.
- I found no final private-LB write-ups for this Kaggle competition. It appeared unfinished or unannounced as of 2026-09-25 in my searches.
