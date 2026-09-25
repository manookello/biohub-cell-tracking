"""Tests for train_coord_head.py.

1. make_head / bounded are the 0.953's own: same weights give the same output as the
   module extracted from the pinned 0.953 notebook.
2. On synthetic capture directories where the offset is a learnable function of the
   features, every holdout protocol reduces the distance to GT, and the report runs.
3. The saved --final head is a drop-in: the 0.953's own refine(), in its production
   'candidate' mode, loads it and moves detections by exactly what predict() says
   (converted from microns to the 1.625 um grid).

    python test_train_coord_head.py
"""

from __future__ import annotations

import csv
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

import test_coordcap_notebook as capture_tests
import train_coord_head as trainer

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> bool:
    print(f"  {'PASS' if condition else 'FAIL'}  {label} {'' if condition else detail}")
    if not condition:
        failures.append(label)
    return bool(condition)


def write_capture(root: Path, films: dict[str, str], rng: np.random.Generator, w: np.ndarray, n: int = 300) -> None:
    (root / "pairs").mkdir(parents=True)
    rows = []
    for stem, embryo in films.items():
        feats = rng.standard_normal((n, 224)).astype(np.float32)
        offset = np.tanh(feats @ w).astype(np.float32) * 0.9 + rng.normal(0, 0.05, (n, 3)).astype(np.float32)
        np.savez_compressed(root / "pairs" / f"{stem}.npz", features=feats, offset_um=offset,
                            dist_um=np.linalg.norm(offset, axis=1).astype(np.float32),
                            det_grid=np.zeros((n, 4), np.int16), gt_orig=np.zeros((n, 4), np.float32))
        rows.append({"stem": stem, "embryo": embryo, "pairs": n})
    with (root / "films.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    print("\nhead is the 0.953's own")
    module = capture_tests.v1284_module()
    torch.manual_seed(1)
    ours, theirs = trainer.make_head(), module["make_head"]()
    for layer in (ours[0], ours[2]):
        torch.nn.init.normal_(layer.weight)
    theirs.load_state_dict(ours.state_dict())
    x = torch.randn(50, 224)
    check("make_head + bounded match the 0.953 module", torch.allclose(trainer.bounded(ours, x), module["bounded"](theirs, x)))
    check("bounded output never exceeds 2 um", float(torch.linalg.vector_norm(trainer.bounded(ours, 100 * x), dim=-1).max()) < 2.0)

    print("\nsynthetic captures")
    rng = np.random.default_rng(0)
    w = rng.normal(0, 0.15, (224, 3))
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        write_capture(tmp / "cap_6bba", {f"6bba_{i:02d}": "6bba" for i in range(6)}, rng, w)
        write_capture(tmp / "cap_44b6x", {**{f"44b6_{i:02d}": "44b6" for i in range(4)},
                                          **{f"zs03_c{i}": "zs03" for i in range(3)},
                                          **{f"zs05_c{i}": "zs05" for i in range(2)}}, rng, w)
        pairs = trainer.load([tmp / "cap_6bba", tmp / "cap_44b6x"], max_dist=3.0)
        check("loads every film with its embryo", len(pairs.stems) == 15 and pairs.embryo["zs05_c0"] == "zs05")
        results = trainer.report(pairs, epochs=15)
        check("all five protocols ran", [r["protocol"] for r in results] ==
              ["6bba->44b6", "44b6->6bba", "comp->zs05", "comp+crops->zs05", "6bba+crops->44b6"])
        check("every protocol moves centres closer to GT on held-out rows",
              all(r["change"] < -0.1 and r["films_improved"] == 1.0 for r in results), f"{results}")

        final = tmp / "heads" / "coordhead.pt"
        assert trainer.main([str(tmp / "cap_6bba"), str(tmp / "cap_44b6x"), "--epochs", "10", "--final", str(final)]) == 0
        saved = torch.load(final, map_location="cpu", weights_only=True)
        check("saved in the 0.953's format", sorted(saved) == ["mean", "scale", "state_dict"]
              and tuple(saved["mean"].shape) == (224,))
        check("--final trains on competition films only by default",
              all(s.startswith(("6bba", "44b6")) for s in
                  __import__("json").loads(final.with_suffix(".json").read_text())["films"]))

        print("\ndrop-in: the 0.953's refine() in candidate mode, with our head")
        feature = torch.randn(1, 32, 6, 20, 20)
        arr = np.array([[3, 2, 5, 5], [3, 3, 10, 12], [3, 1, 15, 3]], dtype=np.int16)
        os.environ["V1284_MODE"], os.environ["V1284_HEAD"] = "candidate", str(final)
        try:
            module["_CACHE"] = None
            with torch.no_grad():  # as in production: predict_video is @torch.no_grad()
                refined = module["refine"](Path("/x/film.zarr"), 3, arr, feature)
        finally:
            os.environ.pop("V1284_MODE"), os.environ.pop("V1284_HEAD")
        feats = module["sample_features"](feature, arr).float().numpy()
        expected = arr.astype(np.float32).copy()
        expected[:, 1:] += trainer.predict(saved, feats) / 1.625
        check("refine() moves each centre by our head's prediction, in grid units",
              np.allclose(refined, expected, atol=1e-5), f"{refined} vs {expected}")
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all coord-head checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
