"""Per-node image features for the division ranker.

Why image features at all
-------------------------

Every division decision in the 0.94x pipeline is geometric: distances, a
sister-symmetry ratio, a divergence margin. The trace showed the failure is
ranking -- in 16 of 29 missed divisions both daughters are present and the second
one is simply linked elsewhere, and the geometric ranker spends the per-frame
budget on tight pairs that are duplicate detections. Mitosis has an image
signature the geometry cannot see: the nucleus condenses and brightens in the
frames before the split, and the daughters come out small, bright and alike.

Contract
--------

This file is embedded verbatim (sha256-pinned) into the Kaggle notebooks that
compute these features -- the GPU dump now, the integrated submission later -- so
a ranker trained on dumped features sees identical features at inference. Change
it and the pin in every builder that embeds it must be moved deliberately.

Pure numpy. `frame` is one raw (Z, Y, X) volume; `coords_zyx` are node centres
in original voxel units, the pipeline's coordinate contract. Intensities are
normalised per frame by (p50, p99.5) of a subsample, so films and embryos with
different brightness land on one scale.
"""

from __future__ import annotations

import numpy as np

NODE_IMAGE_FEATURES = (
    "img_core",       # mean of the central 3x3 at the node's z
    "img_mean",       # mean of the whole 3x13x13 crop
    "img_max",        # max of the crop
    "img_ring",       # mean of the in-plane ring at radius >= 4 voxels (local background)
    "img_contrast",   # core - ring
    "img_blob_frac",  # fraction of the central plane above the core/ring midpoint (size proxy)
    "img_z_asym",     # plane above minus plane below (z profile skew)
)

HALF_Z = 1
HALF_YX = 6
RING_MIN_YX = 4.0


def frame_intensity_scale(frame: np.ndarray) -> tuple[float, float]:
    """(offset, scale) from p50 and p99.5 of a 1/32 subsample of the frame."""
    sample = np.asarray(frame[::2, ::4, ::4], dtype=np.float32)
    lo, hi = np.percentile(sample, [50.0, 99.5])
    return float(lo), float(max(float(hi) - float(lo), 1e-6))


def node_image_features(frame: np.ndarray, coords_zyx: np.ndarray) -> np.ndarray:
    """Return an (N, len(NODE_IMAGE_FEATURES)) float32 array, one row per node."""
    coords = np.asarray(coords_zyx, dtype=np.float64).reshape(-1, 3)
    n = len(coords)
    if n == 0:
        return np.zeros((0, len(NODE_IMAGE_FEATURES)), dtype=np.float32)
    frame = np.asarray(frame)
    if frame.ndim != 3:
        raise ValueError(f"expected a (Z, Y, X) frame, got shape {frame.shape}")

    lo, scale = frame_intensity_scale(frame)
    padded = np.pad(frame, ((HALF_Z, HALF_Z), (HALF_YX, HALF_YX), (HALF_YX, HALF_YX)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (2 * HALF_Z + 1, 2 * HALF_YX + 1, 2 * HALF_YX + 1)
    )
    size_z, size_y, size_x = frame.shape
    iz = np.clip(np.rint(coords[:, 0]).astype(np.int64), 0, size_z - 1)
    iy = np.clip(np.rint(coords[:, 1]).astype(np.int64), 0, size_y - 1)
    ix = np.clip(np.rint(coords[:, 2]).astype(np.int64), 0, size_x - 1)
    crops = (windows[iz, iy, ix].astype(np.float32) - lo) / scale  # (N, 3, 13, 13)

    mid = crops[:, HALF_Z]
    c = HALF_YX
    core = mid[:, c - 1:c + 2, c - 1:c + 2].mean(axis=(1, 2))
    yy, xx = np.mgrid[-c:c + 1, -c:c + 1]
    ring_mask = np.sqrt(yy.astype(np.float64) ** 2 + xx.astype(np.float64) ** 2) >= RING_MIN_YX
    ring = mid[:, ring_mask].mean(axis=1)
    mean = crops.mean(axis=(1, 2, 3))
    peak = crops.max(axis=(1, 2, 3))
    contrast = core - ring
    midpoint = ring + 0.5 * contrast
    blob_frac = (mid > midpoint[:, None, None]).mean(axis=(1, 2))
    z_asym = crops[:, 0].mean(axis=(1, 2)) - crops[:, 2].mean(axis=(1, 2))

    return np.stack([core, mean, peak, ring, contrast, blob_frac, z_asym], axis=1).astype(np.float32)
