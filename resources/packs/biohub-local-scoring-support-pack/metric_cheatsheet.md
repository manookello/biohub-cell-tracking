# The biohub cell-tracking metric, on one page

The score for a dataset is

    score = adjusted_edge_jaccard + 0.1 * division_jaccard

**Node matching.** Each predicted node is matched to at most one ground-truth node by optimal assignment on
the physical centroid distance, capped at 7 microns. The scale is anisotropic and read from each dataset's
metadata; for this data z is 1.625 microns per voxel, y and x are 0.40625, so a match is about the real
distance in tissue, not the voxel distance.

**Edge Jaccard.** A predicted link is a true positive when both of its endpoints match ground-truth nodes
that are themselves linked in the ground truth. False negatives are ground-truth links with no matched
predicted link; false positives are matched-endpoint links that disagree with the ground truth.
`edge_jaccard = TP / (TP + FP + FN)`.

**The adjustment.** The base Jaccard is scaled by a penalty for predicting too many nodes,
`adjusted = max(0, jaccard * (1 - 0.1 * (N_pred - N_true) / N_true))`, where `N_true` is the estimated true
node count carried in the ground-truth metadata. Predict far more nodes than exist and the score is docked;
predict fewer than the estimate and the factor is above 1, which is how a clean prediction of a sparsely
labelled dataset scores above 1.0. Treat 1.0 as a soft reference, not a ceiling.

**Division Jaccard.** A division is a cell with two or more children. A ground-truth division is recovered
when the predicted graph has a connected piece that covers the frame before the split, reaches into both
daughter branches, and contains a predicted dividing node. It is weighted at 0.1, so links matter far more
than divisions, but a tracker that never splits leaves that tenth on the table.

**Across datasets** the division counts are pooled before the Jaccard is taken, and the adjusted edge Jaccard
is each dataset's own adjusted value averaged with weight equal to its edge count.

**Submission format.** One CSV with two row types grouped by dataset:
`id,dataset,row_type,node_id,t,z,y,x,source_id,target_id`. Node rows set `row_type=node` with
`node_id,t,z,y,x` (integer voxel coordinates) and `source_id=target_id=-1`. Edge rows set `row_type=edge`
with `source_id,target_id` referencing node ids and the rest `-1`. The leading `id` is a throwaway index.

All of the above is exactly what `tracking_cellmot/` (the organisers' own BSD-3 scorer, vendored here)
computes. `local_score.py` calls it for you on the train split.
