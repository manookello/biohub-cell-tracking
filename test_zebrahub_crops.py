"""Tests for zebrahub_crops.py on synthetic volumes and tracks with known answers.

    python test_zebrahub_crops.py
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import zebrahub_crops as zc

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> bool:
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label} {detail}")
        failures.append(label)
    return bool(condition)


def test_geometry() -> None:
    print("\ngeometry")
    step = zc.step_zyx()
    check("steps are target/source", np.allclose(step, [1.625 / 1.24, 0.40625 / 0.439, 0.40625 / 0.439]))
    extent = zc.source_extent()
    check("extent covers the last crop sample plus interpolation margin",
          all(e - 1 >= (n - 1) * s for e, n, s in zip(extent, zc.CROP_SHAPE_ZYX, step)) and extent == (84, 237, 237),
          f"{extent}")
    pts = np.array([[10.0, 20.0, 30.0], [100.5, 3.25, 400.0]])
    origin = (7, 11, 13)
    back = zc.crop_to_source(zc.source_to_crop(pts, origin), origin)
    check("source <-> crop round trip", np.allclose(back, pts))
    check("origin maps to crop zero", np.allclose(zc.source_to_crop(np.array([origin]), origin), 0.0))
    physical = (zc.source_to_crop(np.array([[1.0, 1.0, 1.0]]), (0, 0, 0))[0] * zc.TARGET_SCALE_ZYX)
    check("one source voxel is the same physical distance on both grids",
          np.allclose(physical, zc.SOURCE_SCALE_ZYX))


def test_resample() -> None:
    print("\nresampling")
    extent = zc.source_extent()
    box = np.full(extent, 100, dtype=np.uint16)
    point = np.array([40.0, 120.0, 90.0])
    box[40, 120, 90] = 60000
    box = np.asarray(box)
    out = zc.resample_box(box)
    check("output shape and dtype", out.shape == zc.CROP_SHAPE_ZYX and out.dtype == np.uint16)
    peak = np.array(np.unravel_index(int(np.argmax(out)), out.shape), dtype=float)
    expected = zc.source_to_crop(point[None, :], (0, 0, 0))[0]
    check("a bright source voxel lands at its mapped crop position (<= 1 voxel)",
          np.all(np.abs(peak - expected) <= 1.0), f"peak {peak} expected {expected}")
    ramp = np.broadcast_to(np.arange(extent[2], dtype=np.float32), extent).astype(np.uint16)
    out = zc.resample_box(ramp)
    xs = np.arange(zc.CROP_SHAPE_ZYX[2]) * zc.step_zyx()[2]
    check("a linear ramp resamples to the sampled positions",
          np.allclose(out[0, 0, :].astype(float), np.rint(xs), atol=1.0))


def test_chunks() -> None:
    print("\nchunk assembly")
    rng = np.random.default_rng(0)
    array = rng.integers(0, 4000, size=(20, 30, 25), dtype=np.uint16)
    chunk = (8, 12, 10)

    def fetch(idx):
        cz, cy, cx = idx
        return array[cz * 8:(cz + 1) * 8, cy * 12:(cy + 1) * 12, cx * 10:(cx + 1) * 10]

    origin, extent = (5, 7, 3), (12, 20, 19)
    box = zc.assemble_box(fetch, origin, extent, chunk, array.shape)
    check("box spanning chunk boundaries equals a direct slice",
          np.array_equal(box, array[5:17, 7:27, 3:22]))
    check("chunks_for_box lists exactly the touched chunks",
          sorted(zc.chunks_for_box(origin, extent, chunk)) ==
          sorted((z, y, x) for z in (0, 1, 2) for y in (0, 1, 2) for x in (0, 1, 2)))
    full = np.zeros((8, 12, 10), dtype=np.uint16)
    full[:4, :6, :5] = 7
    trimmed = zc.chunk_from_bytes(full.tobytes(), (2, 2, 2), chunk, array.shape)
    check("edge chunk is trimmed to the array bound", trimmed.shape == (4, 6, 5) and (trimmed == 7).all())
    check("chunk key matches the Zebrahub layout", zc.chunk_key(400, 1, 2, 2) == "400/0/1/2/2")
    origins = zc.chunk_aligned_origins((448, 2174, 2423), (128, 362, 362), zc.source_extent())
    # z: 448 = 3 full chunks + a 64-slice edge chunk (too thin); y: 2174 = 6 chunks + a
    # 2-voxel edge; x: 2423 = 6 chunks + a 251-voxel edge chunk, which still holds a box.
    check("ZSNS001 chunk-aligned origins: 3 z x 6 y x 7 x",
          len(origins) == 3 * 6 * 7, f"{len(origins)}")
    inside_one_chunk = all(
        (o // c) == ((o + e - 1) // c)
        for origin in origins for o, e, c in zip(origin, zc.source_extent(), (128, 362, 362))
    )
    check("every aligned box sits inside a single chunk", inside_one_chunk)

    extent = zc.source_extent()
    plane = zc.chunk_aligned_origins((258, 1929, 2038), (128, 1929, 2038), extent)
    check("whole-plane chunks (ZSNS003) are tiled: 2 z x 8 y x 8 x boxes",
          len(plane) == 2 * 8 * 8, f"{len(plane)}")
    ys = sorted({o[1] for o in plane})
    check("tiled boxes do not overlap and stay inside the plane",
          all(b - a >= extent[1] for a, b in zip(ys, ys[1:])) and ys[-1] + extent[1] <= 1929)
    check("tiled boxes still need one chunk each",
          all((o // c) == ((o + e - 1) // c)
              for origin in plane for o, e, c in zip(origin, extent, (128, 1929, 2038))))


def synthetic_tracks() -> pd.DataFrame:
    rows = []
    # Track A: inside the box, frames 10-14, linear, parent chain.
    for k, t in enumerate(range(10, 15)):
        rows.append({"track_id": 1, "t": t, "z": 50.0, "y": 100.0 + k, "x": 100.0, "id": 100 + t,
                     "parent_track_id": -1, "parent_id": (100 + t - 1) if t > 10 else -1})
    # Division at t=15: parent id 114 has two children.
    rows.append({"track_id": 2, "t": 15, "z": 50.0, "y": 110.0, "x": 100.0, "id": 1115,
                 "parent_track_id": 1, "parent_id": 114})
    rows.append({"track_id": 3, "t": 15, "z": 50.0, "y": 100.0, "x": 100.0, "id": 1116,
                 "parent_track_id": 1, "parent_id": 114})
    # Track B: outside the box in x.
    for t in range(10, 16):
        rows.append({"track_id": 4, "t": t, "z": 50.0, "y": 100.0, "x": 5000.0, "id": 200 + t,
                     "parent_track_id": -1, "parent_id": (200 + t - 1) if t > 10 else -1})
    # Node inside the box but outside the window.
    rows.append({"track_id": 5, "t": 40, "z": 50.0, "y": 100.0, "x": 100.0, "id": 999,
                 "parent_track_id": -1, "parent_id": -1})
    # A child whose parent is outside the box: must become a start, not a dangling edge.
    rows.append({"track_id": 6, "t": 12, "z": 50.0, "y": 150.0, "x": 150.0, "id": 777,
                 "parent_track_id": 4, "parent_id": 211})
    return pd.DataFrame(rows)


def test_labels() -> None:
    print("\nlabels")
    tracks = synthetic_tracks()
    spec = zc.CropSpec("ZSNS001", "zs01", (20, 50, 50), t0=10, n_frames=6, node_count=0)
    labels = zc.crop_labels(tracks, spec)
    check("only in-box, in-window nodes", sorted(labels.node_ids.tolist()) ==
          sorted([110, 111, 112, 113, 114, 1115, 1116, 777]), f"{sorted(labels.node_ids.tolist())}")
    edges = {tuple(e) for e in labels.edges.tolist()}
    check("edges only between surviving nodes", edges ==
          {(110, 111), (111, 112), (112, 113), (113, 114), (114, 1115), (114, 1116)}, f"{edges}")
    check("one division", labels.n_divisions == 1)
    check("frames are window-local", labels.t.min() == 0 and labels.t.max() == 5)
    k = int(np.flatnonzero(labels.node_ids == 110)[0])
    check("coordinates mapped to crop voxels", np.allclose(labels.zyx[k], zc.source_to_crop(
        np.array([[50.0, 100.0, 100.0]]), spec.origin_zyx)[0]))
    rounded = zc.rounded_coordinates(np.array([[-0.4, 255.6, 12.5]]))
    check("rounded coordinates clip into the volume", rounded.tolist() == [[0, 255, 12]])
    check("stem carries the embryo prefix", spec.stem.startswith("zs01_") and "_t10" in spec.stem)


def test_selection_and_attrs() -> None:
    print("\nselection and attributes")
    extent = zc.source_extent()
    array, chunk = (256, 724, 724), (128, 362, 362)
    origins = zc.chunk_aligned_origins(array, chunk, extent)
    rng = np.random.default_rng(1)
    dense_origin = np.asarray(origins[3], dtype=float)
    pts = dense_origin + rng.uniform(0, 1, size=(3000, 3)) * (np.asarray(extent) - 1)
    frames = rng.integers(0, 50, size=len(pts))
    tracks = pd.DataFrame({"t": frames, "z": pts[:, 0], "y": pts[:, 1], "x": pts[:, 2]})
    specs = zc.select_crops("ZSNS003", tracks, array, chunk, n_frames_total=50, n_boxes=2,
                            window_len=10, window_starts=[0, 30], min_nodes_per_frame=5.0)
    check("densest box chosen first in each window",
          [s.origin_zyx for s in specs] == [tuple(origins[3])] * 2, f"{[s.origin_zyx for s in specs]}")
    check("sparse boxes below the floor are not taken", all(s.node_count >= 50 for s in specs))
    q = zc.quantiles([rng.integers(0, 1000, size=(64, 256, 256), dtype=np.uint16)])
    check("quantile keys match the competition", tuple(q) == zc.QUANTILE_KEYS and q["0.001"] <= q["0.999"])
    ms = zc.multiscales_attrs()
    check("multiscales scale is [1, 1.625, 0.40625, 0.40625]",
          ms[0]["datasets"][0]["coordinateTransformations"][0]["scale"] == [1.0, 1.625, 0.40625, 0.40625])


def test_track_tables() -> None:
    print("\ntrack-table normalisation (ZSNS001 / tail layouts)")
    sz, sy, sx = zc.SOURCE_SCALE_ZYX
    rows = []
    for t in range(0, 4):  # track 1: t0-3, then divides into tracks 2 and 3 at t4
        rows.append((1, t, 10.0 * sz, 20.0 * sy, 30.0 * sx, -1))
    for tr in (2, 3):
        for t in (4, 5):
            rows.append((tr, t, 10.0 * sz, (20.0 + tr) * sy, 30.0 * sx, 1))
    for t in (0, 1, 3):  # track 4 has a one-frame hole between t1 and t3
        rows.append((4, t, 50.0 * sz, 50.0 * sy, 50.0 * sx, -1))
    rows.append((5, 9, 50.0 * sz, 50.0 * sy, 50.0 * sx, 4))  # parent ended at t3: not adjacent
    raw = pd.DataFrame(rows, columns=["track_id", "t", "z", "y", "x", "parent_track_id"]).sample(frac=1.0, random_state=3)
    out, stats = zc.normalize_tracks(raw, "track_um")
    key = {(int(r.t), round(float(r.y), 3)): r for r in out.itertuples()}
    node = lambda t, y: key[(t, round(y, 3))]
    check("microns converted to level-0 voxels", np.isclose(node(0, 20.0).z, 10.0) and np.isclose(node(0, 20.0).x, 30.0))
    check("within-track chain", node(3, 20.0).parent_id == node(2, 20.0).id and node(0, 20.0).parent_id == -1)
    check("both daughters link to the parent's last node",
          node(4, 22.0).parent_id == node(3, 20.0).id and node(4, 23.0).parent_id == node(3, 20.0).id)
    check("a within-track hole becomes a start, not a 2-frame edge", node(3, 50.0).parent_id == -1)
    t9 = out[out["t"] == 9].iloc[0]
    check("a non-adjacent parent track is not linked", int(t9["parent_id"]) == -1)
    check("stats count the hole and the unlinked start",
          stats["within_track_gaps"] == 1 and stats["starts_with_parent"] == 3 and stats["starts_linked"] == 2, f"{stats}")
    check("ids unique", out["id"].is_unique)
    spec = zc.CropSpec("ZSNS001", "zs01", (0, 0, 0), t0=0, n_frames=6, node_count=0)
    check("crop labels see the division", zc.crop_labels(out, spec).n_divisions == 1)

    tail = raw.rename(columns={"parent_track_id": "ParentTrackID"}).copy()
    tail["ParentTrackID"] = tail["ParentTrackID"].where(tail["ParentTrackID"] >= 0)  # blank -> NaN
    tail["t"] = tail["t"].astype(float)
    tail["NodeID"] = np.arange(1000, 1000 + len(tail))
    out2, _ = zc.normalize_tracks(tail, "tail_um")
    check("tail layout (NaN parents, float t, NodeID) gives the same links",
          sorted(zip(out2["t"], out2["parent_id"] >= 0)) == sorted(zip(out["t"], out["parent_id"] >= 0))
          and set(out2["id"]) <= set(tail["NodeID"]))
    cov = zc.coordinate_coverage(out, (448, 2174, 2423))
    check("coverage reports in-array nodes", cov["outside_frac"] == 0.0, f"{cov}")
    check("every film names a known schema", all(f["schema"] in zc.TRACK_SCHEMAS for f in zc.FILMS.values()))


def main() -> int:
    test_track_tables()
    test_geometry()
    test_resample()
    test_chunks()
    test_labels()
    test_selection_and_attrs()
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all zebrahub_crops checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
