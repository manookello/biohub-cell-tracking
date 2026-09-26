"""Train the admission head on detcap tables and judge it at matched counts.

The head scores a free sub-threshold peak from its 224-d frozen features and context
(detcap.FEAT_NAMES). At inference its probabilities replace the cache's `low_score` rank for
rank, so each pipeline threshold admits exactly as many peaks as before. The judgement is
therefore precision at the stock count: at each threshold T the stock pipeline admits the k
peaks with score >= T; the head admits its own top k. Reported per held-out set, on labelled
peaks, with AUC for context.

    6bba+crops->44b6   44b6+crops->6bba   comp+crops->zs05

    python train_det_head.py --tables kaggle_out/detcap --report --final heads/dethead_v1.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

import detcap

THRESHOLDS = [0.5, 0.965]   # the 0.953's GAPFILL_MIN_SCORE and READMIT_MIN_SCORE
HOLDOUT_EXTERNAL = "zs05"


def embryo(stem: str) -> str:
    return stem.split("_")[0]


def make_head(n_in: int) -> torch.nn.Sequential:
    return torch.nn.Sequential(torch.nn.Linear(n_in, 64), torch.nn.SiLU(), torch.nn.Linear(64, 1))


def matrix(film: dict) -> np.ndarray:
    return np.concatenate([film["features"].astype(np.float32), film["geo"]], axis=1)


def load_tables(root: Path) -> dict[str, dict]:
    out = {}
    for p in sorted(root.glob("*.npz")):
        with np.load(p) as data:
            out[p.stem] = {k: data[k] for k in data.files}
    return out


def fit(films: dict, stems: list[str], *, epochs=15, lr=1e-3, batch=4096, seed=0) -> dict:
    xs, ys = [], []
    for s in stems:
        lab = films[s]["label"]
        keep = lab >= 0
        if keep.any():
            xs.append(matrix(films[s])[keep])
            ys.append(lab[keep].astype(np.float32))
    x, y = np.concatenate(xs), np.concatenate(ys)
    mean, scale = x.mean(0), x.std(0) + 1e-6
    torch.manual_seed(seed)
    head = make_head(x.shape[1])
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    xt, yt = torch.from_numpy(((x - mean) / scale).astype(np.float32)), torch.from_numpy(y)
    pos_weight = torch.tensor(max(1.0, (len(y) - y.sum()) / max(y.sum(), 1.0)) ** 0.5)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = torch.from_numpy(rng.permutation(len(xt)))
        for start in range(0, len(xt), batch):
            idx = order[start:start + batch]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(head(xt[idx])[:, 0], yt[idx], pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return {"state_dict": head.state_dict(), "mean": torch.from_numpy(mean), "scale": torch.from_numpy(scale),
            "n_in": int(x.shape[1]), "feat_names": detcap.FEAT_NAMES, "rows": int(len(y)), "pos": int(y.sum())}


def predict(saved: dict, film: dict) -> np.ndarray:
    head = make_head(saved["n_in"])
    head.load_state_dict(saved["state_dict"])
    head.eval()
    z = (matrix(film) - saved["mean"].numpy()) / saved["scale"].numpy()
    with torch.no_grad():
        return torch.sigmoid(head(torch.from_numpy(z.astype(np.float32)))[:, 0]).numpy()


def rank_remap(prob: np.ndarray, score: np.ndarray) -> np.ndarray:
    """The k-th most probable peak gets the k-th highest stock score (counts per threshold unchanged)."""
    out = np.empty_like(score)
    out[np.argsort(-prob, kind="stable")] = np.sort(score)[::-1]
    return out


def auc(label: np.ndarray, s: np.ndarray) -> float:
    pos, neg = s[label == 1], s[label == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    ranks = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def evaluate(saved: dict, films: dict, stems: list[str]) -> dict:
    out = {"stock_auc": [], "head_auc": []}
    counts = {t: {"stock_pos": 0, "stock_judged": 0, "head_pos": 0, "head_judged": 0, "admitted": 0} for t in THRESHOLDS}
    labs, raw, prob = [], [], []
    for s in stems:
        film = films[s]
        p = predict(saved, film)
        score = film["geo"][:, 0]
        remapped = rank_remap(p, score)
        lab = film["label"]
        for t in THRESHOLDS:
            stock_sel, head_sel = score >= t, remapped >= t
            c = counts[t]
            c["admitted"] += int(stock_sel.sum())
            c["stock_pos"] += int((lab[stock_sel] == 1).sum())
            c["stock_judged"] += int((lab[stock_sel] >= 0).sum())
            c["head_pos"] += int((lab[head_sel] == 1).sum())
            c["head_judged"] += int((lab[head_sel] >= 0).sum())
        labs.append(lab)
        raw.append(score)
        prob.append(p)
    lab, raw, prob = np.concatenate(labs), np.concatenate(raw), np.concatenate(prob)
    res = {"stock_auc": auc(lab, raw), "head_auc": auc(lab, prob), "labelled": int((lab >= 0).sum()),
           "positives": int((lab == 1).sum())}
    for t, c in counts.items():
        res[f"T{t}"] = {"admitted": c["admitted"],
                        "stock_precision": c["stock_pos"] / max(c["stock_judged"], 1),
                        "head_precision": c["head_pos"] / max(c["head_judged"], 1),
                        "stock_real_cells": c["stock_pos"], "head_real_cells": c["head_pos"]}
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--final", type=Path)
    args = parser.parse_args(argv)
    films = load_tables(args.tables)
    stems = sorted(films)
    by = {e: [s for s in stems if embryo(s) == e] for e in {embryo(s) for s in stems}}
    crops = [s for s in stems if embryo(s).startswith("zs") and embryo(s) != HOLDOUT_EXTERNAL]
    comp = by.get("6bba", []) + by.get("44b6", [])
    results = []
    if args.report:
        for name, train, test in (("6bba+crops->44b6", by.get("6bba", []) + crops, by.get("44b6", [])),
                                  ("44b6+crops->6bba", by.get("44b6", []) + crops, by.get("6bba", [])),
                                  ("comp+crops->zs05", comp + crops, by.get(HOLDOUT_EXTERNAL, []))):
            if train and test:
                r = {"fold": name, **evaluate(fit(films, train, epochs=args.epochs), films, test)}
                results.append(r)
                print(json.dumps(r), flush=True)
    if args.final:
        saved = fit(films, comp + crops, epochs=args.epochs)
        saved["report"] = results
        args.final.parent.mkdir(parents=True, exist_ok=True)
        torch.save(saved, args.final)
        print(f"saved {args.final}: {saved['rows']} rows ({saved['pos']} positive)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
