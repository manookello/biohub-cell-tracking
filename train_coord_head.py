"""Train our own V1284-format coordinate head from biohub-coordcap pairs, and judge it honestly.

Input: one or more coordcap output directories (each with `pairs/<stem>.npz` and
`films.csv`, from build_coordcap_notebook.py). Every row is a detected centre, its 224-d
frozen U-Net feature, and the micron offset to the GT node it was matched to.

The head is the 0.953's own architecture and file format -- `make_head()` (224 -> 32 ->
SiLU -> 3), the bounded output `2 d / (1 + |d|)` (so no move exceeds 2 um), saved as
{state_dict, mean, scale} -- so the file drops into the 0.953 in place of
anvithpothula/biohub-v1284-head-s075 with no code change.

Protocols (what each number is honest for):

    6bba->44b6, 44b6->6bba   embryo holdout on competition films; the U-Net saw every film,
                             but the head's own fit is honest across embryos
    comp->zs05               held-out Zebrahub embryo: unseen imaging, dense GT
    comp+crops->zs05/44b6    whether the dense crops help
    public v1284             the shipped head on the same held-out rows (it was trained on
                             20 unnamed train films, so on competition rows it may be optimistic)

Metric: mean distance to GT before (the raw detection) and after the move, and the relative
change; also per-film share improved. Lower is better.

    python train_coord_head.py kaggle_out/coordcap_6bba/coordcap kaggle_out/coordcap_44b6x/coordcap \
        --report --final heads/coordhead_v1.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

PUBLIC_HEAD = Path(__file__).resolve().parent / "references" / "v1284" / "v1284_head.pt"
HOLDOUT_EXTERNAL = "zs05"


def make_head() -> torch.nn.Sequential:
    """Byte-for-byte the 0.953's make_head()."""
    head = torch.nn.Sequential(torch.nn.Linear(224, 32), torch.nn.SiLU(), torch.nn.Linear(32, 3))
    torch.nn.init.zeros_(head[-1].weight)
    torch.nn.init.zeros_(head[-1].bias)
    return head


def bounded(head: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """The 0.953's bounded(): any output has norm < 2 um."""
    delta = head(x)
    return 2.0 * delta / (1.0 + torch.linalg.vector_norm(delta, dim=-1, keepdim=True))


@dataclass
class Pairs:
    features: np.ndarray   # (N, 224) float32
    offset: np.ndarray     # (N, 3) um, GT - detection
    dist: np.ndarray       # (N,)
    film: np.ndarray       # (N,) film index into `stems`
    stems: list[str]
    embryo: dict[str, str]

    def select(self, mask: np.ndarray) -> "Pairs":
        return Pairs(self.features[mask], self.offset[mask], self.dist[mask], self.film[mask], self.stems, self.embryo)

    def embryos(self) -> np.ndarray:
        return np.array([self.embryo[self.stems[i]] for i in self.film])


def load(dirs: list[Path], max_dist: float) -> Pairs:
    feats, offs, dists, films, stems, embryo = [], [], [], [], [], {}
    for root in dirs:
        rows = {r["stem"]: r for r in csv.DictReader((root / "films.csv").open())}
        for path in sorted((root / "pairs").glob("*.npz")):
            stem = path.stem
            if stem in embryo:
                raise SystemExit(f"{stem} appears in two capture directories")
            with np.load(path) as data:
                keep = data["dist_um"] <= max_dist
                feats.append(data["features"][keep].astype(np.float32))
                offs.append(data["offset_um"][keep].astype(np.float32))
                dists.append(data["dist_um"][keep].astype(np.float32))
            films.append(np.full(int(keep.sum()), len(stems), dtype=np.int32))
            stems.append(stem)
            embryo[stem] = rows[stem]["embryo"] if stem in rows else stem.split("_")[0]
    if not stems:
        raise SystemExit(f"no pairs under {dirs}")
    return Pairs(np.concatenate(feats), np.concatenate(offs), np.concatenate(dists), np.concatenate(films),
                 stems, embryo)


def fit(train: Pairs, *, epochs: int = 40, lr: float = 2e-3, weight_decay: float = 1e-4, batch: int = 2048,
        seed: int = 0, val_frac: float = 0.1, verbose: bool = False, crop_weight: float = 1.0) -> dict:
    """Mean Euclidean error to GT, AdamW, early stop on a film-grouped inner validation split."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    films = np.unique(train.film)
    val_films = set(rng.choice(films, max(1, int(len(films) * val_frac)), replace=False).tolist()) if len(films) > 1 else set()
    is_val = np.isin(train.film, list(val_films))
    fit_rows, val_rows = train.select(~is_val), train.select(is_val)
    mean = fit_rows.features.mean(axis=0)
    scale = fit_rows.features.std(axis=0) + 1e-6
    x = torch.from_numpy((fit_rows.features - mean) / scale)
    y = torch.from_numpy(fit_rows.offset)
    # Row weights: crop (Zebrahub) rows down-weighted by crop_weight; competition rows 1.
    w = torch.from_numpy(np.where(np.isin(fit_rows.embryos(), ["6bba", "44b6"]), 1.0, crop_weight).astype(np.float32))
    xv = torch.from_numpy((val_rows.features - mean) / scale)
    yv = torch.from_numpy(val_rows.offset)
    head = make_head()
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    best = (float("inf"), None)
    for epoch in range(epochs):
        head.train()
        order = torch.from_numpy(rng.permutation(len(x)))
        for start in range(0, len(x), batch):
            idx = order[start:start + batch]
            err = torch.linalg.vector_norm(bounded(head, x[idx]) - y[idx], dim=-1)
            loss = (err * w[idx]).sum() / w[idx].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            val = float(torch.linalg.vector_norm(bounded(head, xv) - yv, dim=-1).mean()) if len(xv) else float(loss)
        if verbose:
            print(f"    epoch {epoch:2d} inner-val error {val:.4f} um")
        if val < best[0]:
            best = (val, {k: v.clone() for k, v in head.state_dict().items()})
    head.load_state_dict(best[1])
    return {"state_dict": head.state_dict(), "mean": torch.from_numpy(mean), "scale": torch.from_numpy(scale)}


def predict(saved: dict, features: np.ndarray) -> np.ndarray:
    head = make_head()
    head.load_state_dict(saved["state_dict"])
    head.eval()
    mean = saved["mean"].float().numpy()
    scale = saved["scale"].float().numpy()
    with torch.no_grad():
        return bounded(head, torch.from_numpy((features - mean) / scale).float()).numpy()


def evaluate(saved: dict, rows: Pairs) -> dict:
    moved = rows.offset - predict(saved, rows.features)
    before = np.linalg.norm(rows.offset, axis=1)
    after = np.linalg.norm(moved, axis=1)
    per_film = []
    for f in np.unique(rows.film):
        m = rows.film == f
        per_film.append(after[m].mean() < before[m].mean())
    return {"n": int(len(before)), "films": len(per_film), "before_um": float(before.mean()),
            "after_um": float(after.mean()), "change": float(after.mean() / before.mean() - 1.0),
            "films_improved": float(np.mean(per_film)) if per_film else float("nan")}


def report(pairs: Pairs, epochs: int) -> list[dict]:
    public = torch.load(PUBLIC_HEAD, map_location="cpu", weights_only=True) if PUBLIC_HEAD.exists() else None
    emb = pairs.embryos()
    comp = np.isin(emb, ["6bba", "44b6"])
    crops_train = ~comp & (emb != HOLDOUT_EXTERNAL)
    holdout_ext = emb == HOLDOUT_EXTERNAL
    protocols = [
        ("6bba->44b6", emb == "6bba", emb == "44b6"),
        ("44b6->6bba", emb == "44b6", emb == "6bba"),
        ("comp->zs05", comp, holdout_ext),
        ("comp+crops->zs05", comp | crops_train, holdout_ext),
        ("6bba+crops->44b6", (emb == "6bba") | crops_train, emb == "44b6"),
    ]
    results = []
    print(f"{'protocol':<20} {'n':>7} {'films':>5} {'before':>8} {'after':>8} {'change':>8} {'films+':>7} "
          f"{'public':>8}")
    for name, train_mask, eval_mask in protocols:
        if not train_mask.any() or not eval_mask.any():
            print(f"{name:<20} skipped (no rows)")
            continue
        saved = fit(pairs.select(train_mask), epochs=epochs)
        ours = evaluate(saved, pairs.select(eval_mask))
        theirs = evaluate(public, pairs.select(eval_mask)) if public else None
        results.append({"protocol": name, **ours, "public_change": theirs["change"] if theirs else None})
        print(f"{name:<20} {ours['n']:>7} {ours['films']:>5} {ours['before_um']:>8.4f} {ours['after_um']:>8.4f} "
              f"{ours['change']:>+8.2%} {ours['films_improved']:>7.0%} "
              f"{(theirs['change'] if theirs else float('nan')):>+8.2%}")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("capture_dirs", type=Path, nargs="+")
    parser.add_argument("--max-dist", type=float, default=3.0, help="train/eval only on pairs this close (um)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--report", action="store_true", help="run the holdout protocols")
    parser.add_argument("--final", type=Path, help="fit on the --final-train rows and save the head here")
    parser.add_argument("--final-train", default="comp", choices=["comp", "comp+crops"])
    args = parser.parse_args(argv)
    pairs = load(args.capture_dirs, args.max_dist)
    emb = pairs.embryos()
    print(f"{len(pairs.dist)} pairs from {len(pairs.stems)} films/crops; "
          + ", ".join(f"{e} {int((emb == e).sum())}" for e in sorted(set(emb))))
    results = report(pairs, args.epochs) if args.report else []
    if args.final:
        comp = np.isin(emb, ["6bba", "44b6"])
        mask = comp if args.final_train == "comp" else comp | (emb != HOLDOUT_EXTERNAL)
        saved = fit(pairs.select(mask), epochs=args.epochs)
        args.final.parent.mkdir(parents=True, exist_ok=True)
        torch.save(saved, args.final)
        (args.final.with_suffix(".json")).write_text(json.dumps({
            "train": args.final_train, "rows": int(mask.sum()), "max_dist_um": args.max_dist,
            "films": sorted({pairs.stems[i] for i in np.unique(pairs.film[mask])}), "protocols": results,
        }, indent=2) + "\n")
        print(f"saved {args.final} ({int(mask.sum())} rows, train={args.final_train})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
