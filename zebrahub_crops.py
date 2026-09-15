"""Competition-format crops with dense labels from the public Zebrahub DaXi films.

Why
---

The competition's training labels are 2.8% sparse. The hosts allow Zebrahub data
("There is no overlap with the test set", thread 734330), and its DaXi films
(ZSNS001-005) carry dense Ultrack tracks: every nucleus a node, every link an
edge, roughly one division per 170 nodes. Cutting competition-sized crops out of
those films, rescaled to the competition voxel grid and written in the
competition's own file format, gives the U-Net trainer, the DeepCenter trainer and
the pinned pipeline dense supervision they can read unchanged.

This module is the pure part -- geometry, resampling, label extraction, crop
selection -- so it can be tested locally. Network access, zarr and geff writing
live in the notebook built by build_zebrahub_crops_notebook.py, which embeds this
file sha256-pinned.

Conventions
-----------

All coordinates are (z, y, x). "Source" means level-0 voxels of a Zebrahub film;
"crop" means voxels of the 64x256x256 competition-grid output. A crop voxel index i
samples the source at ``origin + i * step`` with ``step = target_scale / source_scale``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

ZEBRAHUB_BASE = "https://public.czbiohub.org/royerlab/zebrahub/imaging/single-objective"
SOURCE_SCALE_ZYX = (1.24, 0.439, 0.439)          # Zebrahub level 0, um / voxel
TARGET_SCALE_ZYX = (1.625, 0.40625, 0.40625)     # competition, um / voxel
CROP_SHAPE_ZYX = (64, 256, 256)
QUANTILE_KEYS = ("0.0", "0.001", "0.01", "0.1", "0.9", "0.99", "0.999", "1.0")

# Films with dense tracks. ZSNS001_tail is a second field of view of ZSNS001's
# embryo, so it shares the embryo prefix and must sit on the same side of any split.
FILMS = {
    "ZSNS001": {"embryo": "zs01", "tracks": "ZSNS001_tracks.csv", "schema": "track_um"},
    "ZSNS001_tail": {"embryo": "zs01", "tracks": "ZSNS001_tail_tracks.csv", "schema": "tail_um"},
    "ZSNS003": {"embryo": "zs03", "tracks": "ZSNS003_tracks.csv", "schema": "node_voxels"},
    "ZSNS004": {"embryo": "zs04", "tracks": "ZSNS004_tracks.csv", "schema": "node_voxels"},
    "ZSNS005": {"embryo": "zs05", "tracks": "ZSNS005_tracks.csv", "schema": "node_voxels"},
}

# The tracks CSVs come in three layouts (headers read 2026-09-15). ZSNS003-005 are
# node tables in level-0 voxels. ZSNS001 and its tail are *track* tables in microns
# (ZSNS001 z reaches 527 against a 448-voxel axis): no parent node id, only a parent
# track, so node links are rebuilt from frame order. ZSNS001 rows are unsorted.
TRACK_SCHEMAS = {
    "node_voxels": {"read": ("t", "z", "y", "x", "id", "parent_id")},
    "track_um": {"read": ("track_id", "t", "z", "y", "x", "parent_track_id"),
                 "track": "track_id", "parent": "parent_track_id", "node": None},
    "tail_um": {"read": ("track_id", "NodeID", "ParentTrackID", "t", "z", "y", "x"),
                "track": "track_id", "parent": "ParentTrackID", "node": "NodeID"},
}


def normalize_tracks(raw, schema: str, source_scale=SOURCE_SCALE_ZYX):
    """Any tracks CSV -> (DataFrame t,z,y,x,id,parent_id in level-0 voxels, stats).

    For track tables a node's parent is the previous node of its track when that node is
    exactly one frame earlier; a track's first node links to the last node of its parent
    track when that ends exactly one frame earlier. Anything else becomes a track start,
    never a non-consecutive edge, and is counted in the stats."""
    import pandas as pd

    if schema == "node_voxels":
        out = pd.DataFrame({
            "t": raw["t"].astype(np.int32), "z": raw["z"].astype(np.float32),
            "y": raw["y"].astype(np.float32), "x": raw["x"].astype(np.float32),
            "id": raw["id"].astype(np.int64), "parent_id": raw["parent_id"].astype(np.int64),
        })
        return out, {"schema": schema, "rows": int(len(out)), "linked": int((out["parent_id"] >= 0).sum())}

    spec = TRACK_SCHEMAS[schema]
    scale = np.asarray(source_scale, dtype=np.float64)
    df = pd.DataFrame({
        "track": raw[spec["track"]].astype(np.int64).to_numpy(),
        "t": np.rint(raw["t"].to_numpy(dtype=np.float64)).astype(np.int64),
        "z": raw["z"].to_numpy(dtype=np.float64) / scale[0],
        "y": raw["y"].to_numpy(dtype=np.float64) / scale[1],
        "x": raw["x"].to_numpy(dtype=np.float64) / scale[2],
        "parent_track": raw[spec["parent"]].fillna(-1).astype(np.int64).to_numpy(),
        "id": (raw[spec["node"]].astype(np.int64).to_numpy() if spec["node"]
               else np.arange(1, len(raw) + 1, dtype=np.int64)),
    })
    duplicates = int(df.duplicated(["track", "t"]).sum())
    df = df.drop_duplicates(["track", "t"]).sort_values(["track", "t"], kind="stable").reset_index(drop=True)

    track = df["track"].to_numpy()
    t = df["t"].to_numpy()
    ids = df["id"].to_numpy()
    same = np.zeros(len(df), dtype=bool)
    same[1:] = track[1:] == track[:-1]
    step = np.zeros(len(df), dtype=np.int64)
    step[1:] = t[1:] - t[:-1]
    parent_id = np.full(len(df), -1, dtype=np.int64)
    within = same & (step == 1)
    parent_id[1:][within[1:]] = ids[:-1][within[1:]]

    last = np.ones(len(df), dtype=bool)
    last[:-1] = track[:-1] != track[1:]
    last_id = dict(zip(track[last].tolist(), ids[last].tolist()))
    last_t = dict(zip(track[last].tolist(), t[last].tolist()))
    starts = np.flatnonzero(~same & (df["parent_track"].to_numpy() >= 0))
    linked_starts = 0
    for i in starts:
        p = int(df["parent_track"].iat[i])
        if p in last_id and last_t[p] == t[i] - 1:
            parent_id[i] = last_id[p]
            linked_starts += 1

    out = pd.DataFrame({
        "t": t.astype(np.int32), "z": df["z"].astype(np.float32), "y": df["y"].astype(np.float32),
        "x": df["x"].astype(np.float32), "id": ids, "parent_id": parent_id,
    })
    stats = {
        "schema": schema, "rows": int(len(out)), "duplicates_dropped": duplicates,
        "tracks": int((~same).sum()), "within_track_links": int(within.sum()),
        "within_track_gaps": int((same & (step != 1)).sum()),
        "starts_with_parent": int(len(starts)), "starts_linked": linked_starts,
    }
    return out, stats


def coordinate_coverage(tracks, array_zyx) -> dict:
    """Unit sanity for a loaded film: the fraction of nodes outside the array, and the
    per-axis p99 as a fraction of the array size. Microns read as voxels overflow the
    array; voxels read as microns shrink into a corner."""
    pts = tracks[["z", "y", "x"]].to_numpy(dtype=np.float64)
    size = np.asarray(array_zyx, dtype=np.float64)
    outside = float(np.any((pts < -0.5) | (pts > size - 0.5), axis=1).mean()) if len(pts) else 1.0
    p99 = np.percentile(pts, 99, axis=0) / size if len(pts) else np.zeros(3)
    return {"outside_frac": outside, "p99_frac_zyx": [round(float(v), 4) for v in p99]}


def step_zyx(source_scale=SOURCE_SCALE_ZYX, target_scale=TARGET_SCALE_ZYX) -> np.ndarray:
    """Source voxels advanced per crop voxel along each axis."""
    return np.asarray(target_scale, dtype=np.float64) / np.asarray(source_scale, dtype=np.float64)


def source_extent(crop_shape=CROP_SHAPE_ZYX, source_scale=SOURCE_SCALE_ZYX,
                  target_scale=TARGET_SCALE_ZYX) -> tuple[int, int, int]:
    """Source voxels a crop needs per axis: the last sample position plus one for interpolation."""
    step = step_zyx(source_scale, target_scale)
    return tuple(int(math.floor((n - 1) * s)) + 2 for n, s in zip(crop_shape, step))


def source_to_crop(points_zyx: np.ndarray, origin_zyx, source_scale=SOURCE_SCALE_ZYX,
                   target_scale=TARGET_SCALE_ZYX) -> np.ndarray:
    return (np.asarray(points_zyx, dtype=np.float64) - np.asarray(origin_zyx, dtype=np.float64)) \
        / step_zyx(source_scale, target_scale)


def crop_to_source(points_zyx: np.ndarray, origin_zyx, source_scale=SOURCE_SCALE_ZYX,
                   target_scale=TARGET_SCALE_ZYX) -> np.ndarray:
    return np.asarray(origin_zyx, dtype=np.float64) \
        + np.asarray(points_zyx, dtype=np.float64) * step_zyx(source_scale, target_scale)


def resample_box(box: np.ndarray, crop_shape=CROP_SHAPE_ZYX, source_scale=SOURCE_SCALE_ZYX,
                 target_scale=TARGET_SCALE_ZYX) -> np.ndarray:
    """Linear resampling of a source box (whose [0,0,0] is the crop origin) onto the crop grid."""
    step = step_zyx(source_scale, target_scale)
    out = ndimage.affine_transform(
        np.asarray(box, dtype=np.float32), matrix=np.diag(step), offset=0.0,
        output_shape=tuple(crop_shape), order=1, mode="nearest",
    )
    return np.clip(np.rint(out), 0, 65535).astype(np.uint16)


# --------------------------------------------------------------------------
# Chunked source access.
# --------------------------------------------------------------------------

def chunk_key(t: int, cz: int, cy: int, cx: int, channel: int = 0) -> str:
    """Zarr v2 key with dimension_separator '/' for a (T, C, Z, Y, X) array."""
    return f"{t}/{channel}/{cz}/{cy}/{cx}"


def chunks_for_box(origin_zyx, extent_zyx, chunk_zyx) -> list[tuple[int, int, int]]:
    ranges = [range(o // c, (o + e - 1) // c + 1) for o, e, c in zip(origin_zyx, extent_zyx, chunk_zyx)]
    return [(z, y, x) for z in ranges[0] for y in ranges[1] for x in ranges[2]]


def assemble_box(fetch_chunk, origin_zyx, extent_zyx, chunk_zyx, array_zyx) -> np.ndarray:
    """Stitch a source box from chunks. ``fetch_chunk((cz, cy, cx))`` returns that chunk as an
    array of its true (possibly edge-truncated) shape."""
    box = np.zeros(tuple(extent_zyx), dtype=np.uint16)
    for cz, cy, cx in chunks_for_box(origin_zyx, extent_zyx, chunk_zyx):
        chunk = fetch_chunk((cz, cy, cx))
        chunk_origin = (cz * chunk_zyx[0], cy * chunk_zyx[1], cx * chunk_zyx[2])
        expected = tuple(min(c, a - s) for c, a, s in zip(chunk_zyx, array_zyx, chunk_origin))
        if tuple(chunk.shape) != expected:
            raise ValueError(f"chunk {(cz, cy, cx)} has shape {chunk.shape}, expected {expected}")
        lo = [max(o, s) for o, s in zip(origin_zyx, chunk_origin)]
        hi = [min(o + e, s + n) for o, e, s, n in zip(origin_zyx, extent_zyx, chunk_origin, chunk.shape)]
        if any(h <= l for l, h in zip(lo, hi)):
            continue
        src = tuple(slice(l - s, h - s) for l, h, s in zip(lo, hi, chunk_origin))
        dst = tuple(slice(l - o, h - o) for l, h, o in zip(lo, hi, origin_zyx))
        box[dst] = chunk[src]
    return box


def chunk_from_bytes(raw: bytes, chunk_index_zyx, chunk_zyx, array_zyx, dtype="<u2") -> np.ndarray:
    """Reshape a decompressed chunk. Zarr v2 stores edge chunks at FULL chunk size; trim them."""
    full = np.frombuffer(raw, dtype=np.dtype(dtype)).reshape(tuple(chunk_zyx))
    origin = [i * c for i, c in zip(chunk_index_zyx, chunk_zyx)]
    keep = tuple(slice(0, min(c, a - o)) for c, a, o in zip(chunk_zyx, array_zyx, origin))
    return full[keep]


# --------------------------------------------------------------------------
# Crop selection.
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class CropSpec:
    film: str
    embryo: str
    origin_zyx: tuple[int, int, int]
    t0: int
    n_frames: int
    node_count: int

    @property
    def stem(self) -> str:
        z, y, x = self.origin_zyx
        return f"{self.embryo}_{self.film.lower().replace('_', '')}_z{z}y{y}x{x}_t{self.t0}"


def chunk_aligned_origins(array_zyx, chunk_zyx, extent_zyx) -> list[tuple[int, int, int]]:
    """Box origins that each fit inside a single chunk, so a crop frame never needs a second
    chunk read. A chunk holds ``span // extent`` boxes per axis, spread evenly without
    overlap; edge chunks too thin for one box are skipped. Zebrahub's 362-voxel chunks
    (ZSNS001) hold one box per axis, centred; the whole-plane chunks of ZSNS003-005 hold
    several, which all share one chunk read per frame."""
    per_axis = []
    for size, chunk, extent in zip(array_zyx, chunk_zyx, extent_zyx):
        starts = []
        for k in range(size // chunk + (1 if size % chunk else 0)):
            lo = k * chunk
            span = min(chunk, size - lo)
            n = span // extent
            if n == 0:
                continue
            gap = (span - n * extent) // (n + 1)
            starts.extend(lo + gap + j * (extent + gap) for j in range(n))
        per_axis.append(starts)
    return [(z, y, x) for z in per_axis[0] for y in per_axis[1] for x in per_axis[2]]


def count_nodes_in_boxes(tracks_zyx: np.ndarray, origins, extent_zyx) -> np.ndarray:
    pts = np.asarray(tracks_zyx, dtype=np.float64)
    counts = np.zeros(len(origins), dtype=np.int64)
    for i, origin in enumerate(origins):
        lo = np.asarray(origin, dtype=np.float64)
        hi = lo + np.asarray(extent_zyx, dtype=np.float64)
        counts[i] = int(np.all((pts >= lo) & (pts < hi), axis=1).sum())
    return counts


def select_crops(film: str, tracks, array_zyx, chunk_zyx, n_frames_total: int, n_boxes: int,
                 window_len: int, window_starts: list[int], min_nodes_per_frame: float = 20.0,
                 extent_zyx=None) -> list[CropSpec]:
    """Densest chunk-aligned boxes per window. ``tracks`` is a DataFrame with t,z,y,x."""
    extent = tuple(extent_zyx or source_extent())
    origins = chunk_aligned_origins(array_zyx, chunk_zyx, extent)
    specs: list[CropSpec] = []
    for t0 in window_starts:
        if t0 < 0 or t0 + window_len > n_frames_total:
            raise ValueError(f"window {t0}+{window_len} outside {n_frames_total} frames")
        window = tracks[(tracks["t"] >= t0) & (tracks["t"] < t0 + window_len)]
        counts = count_nodes_in_boxes(window[["z", "y", "x"]].to_numpy(), origins, extent)
        order = np.argsort(-counts, kind="stable")
        for i in order[:n_boxes]:
            if counts[i] < min_nodes_per_frame * window_len:
                break
            specs.append(CropSpec(film, FILMS[film]["embryo"], tuple(int(v) for v in origins[i]),
                                  int(t0), int(window_len), int(counts[i])))
    return specs


# --------------------------------------------------------------------------
# Labels.
# --------------------------------------------------------------------------

@dataclass
class CropLabels:
    node_ids: np.ndarray      # (N,) uint64, the Ultrack ids
    t: np.ndarray             # (N,) int64, frame within the crop window
    zyx: np.ndarray           # (N, 3) float64 crop voxels (unrounded)
    edges: np.ndarray         # (E, 2) uint64 source, target
    n_divisions: int


def crop_labels(tracks, spec: CropSpec, crop_shape=CROP_SHAPE_ZYX) -> CropLabels:
    """Nodes inside the crop box and window; edges whose both ends survive; divisions as
    surviving parents with two surviving children."""
    window = tracks[(tracks["t"] >= spec.t0) & (tracks["t"] < spec.t0 + spec.n_frames)]
    crop = source_to_crop(window[["z", "y", "x"]].to_numpy(), spec.origin_zyx)
    upper = np.asarray(crop_shape, dtype=np.float64) - 1.0
    inside = np.all((crop >= 0.0) & (crop <= upper), axis=1)
    kept = window[inside]
    zyx = crop[inside]
    ids = kept["id"].to_numpy().astype(np.uint64)
    id_set = set(ids.tolist())
    parents = kept["parent_id"].to_numpy()
    child_ids = ids
    mask = np.array([int(p) >= 0 and int(p) in id_set for p in parents], dtype=bool)
    edges = np.stack([parents[mask].astype(np.uint64), child_ids[mask]], axis=1) if mask.any() \
        else np.zeros((0, 2), dtype=np.uint64)
    if len(edges):
        _, counts = np.unique(edges[:, 0], return_counts=True)
        n_div = int((counts >= 2).sum())
    else:
        n_div = 0
    return CropLabels(ids, kept["t"].to_numpy().astype(np.int64) - spec.t0, zyx, edges, n_div)


def rounded_coordinates(zyx: np.ndarray, crop_shape=CROP_SHAPE_ZYX) -> np.ndarray:
    """Integer crop voxels as the competition GT stores them, clipped into the volume."""
    upper = np.asarray(crop_shape, dtype=np.int64) - 1
    return np.clip(np.rint(zyx).astype(np.int64), 0, upper)


def quantiles(frames: list[np.ndarray], sample_every: int = 4) -> dict[str, float]:
    sample = np.concatenate([np.asarray(f)[::2, ::sample_every, ::sample_every].ravel() for f in frames])
    values = np.quantile(sample.astype(np.float64), [float(k) for k in QUANTILE_KEYS])
    return {k: float(v) for k, v in zip(QUANTILE_KEYS, values)}


def multiscales_attrs(target_scale=TARGET_SCALE_ZYX) -> list[dict]:
    """The competition image group's multiscales block, verbatim in structure."""
    return [{
        "version": "0.5",
        "axes": [
            {"name": "T", "type": "time", "unit": "second"},
            {"name": "Z", "type": "space", "unit": "micrometer"},
            {"name": "Y", "type": "space", "unit": "micrometer"},
            {"name": "X", "type": "space", "unit": "micrometer"},
        ],
        "datasets": [{"path": "0", "coordinateTransformations": [
            {"type": "scale", "scale": [1.0, *[float(s) for s in target_scale]]}]}],
        "name": "0",
    }]
