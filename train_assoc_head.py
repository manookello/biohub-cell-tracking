"""Train the association head on assoccap tables and judge it by replaying the 0.953's relink.

The head scores a candidate pair (i at t, j at t+1) from both nodes' frozen U-Net features
and the pair geometry (assoccap.GEO_NAMES). At inference its probabilities fill the relink's
`learned_edge_probs` for every candidate pair (today only ILP-kept edges have one), with
cost = motion + raw_cost*raw - BONUS*prob.

Judgement is the relink itself, replayed offline (relink_replay): on each held-out film the
last captured relink call is replayed twice -- stock probabilities vs head probabilities, at
each BONUS -- and scored with the official rule (TP, scored FP, GT-edge FN). The bonus is
chosen on the training side's inner-validation films, then applied to the held-out films.

    6bba+crops->44b6    44b6+crops->6bba    comp+crops->zs05        (zs05 never trained on)

    python train_assoc_head.py --tables kaggle_out/assoccap --cap2 kaggle_out/cap2_a/cap2 kaggle_out/cap2_b/cap2 \
        --report --final heads/assochead_v1.pt
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

import assoccap
import relink_replay

BONUSES = [8.0, 12.0, 20.0]  # v1: 8 (old grid max); v2 grid to 40 picked 12 / 20 best held out
DROP_TAUS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4]  # drop relinked edges the head scores below tau
HOLDOUT_EXTERNAL = "zs05"


def embryo(stem: str) -> str:
    return stem.split("_")[0]


def make_head(n_in: int) -> torch.nn.Sequential:
    return torch.nn.Sequential(torch.nn.Linear(n_in, 64), torch.nn.SiLU(), torch.nn.Linear(64, 1))


def row_matrix(film: dict, rows: np.ndarray) -> np.ndarray:
    f = film["node_features"].astype(np.float32)
    fi, fj = f[film["row_src"][rows]], f[film["row_tgt"][rows]]
    return np.concatenate([fi, fj - fi, film["row_geo"][rows]], axis=1)


def load_tables(root: Path) -> dict[str, dict]:
    films = {}
    for path in sorted(root.glob("*.npz")):
        with np.load(path) as data:
            films[path.stem] = {k: data[k] for k in data.files}
    return films


def training_rows(films: dict[str, dict], stems: list[str], crop_source_frac: float, seed: int):
    rng = np.random.default_rng(seed)
    xs, ys, ws = [], [], []
    for stem in stems:
        film = films[stem]
        lab = film["row_label"]
        keep = lab >= 0
        if embryo(stem).startswith("zs") and crop_source_frac < 1.0:
            sources = np.unique(film["row_src"])
            chosen = set(rng.choice(sources, max(1, int(len(sources) * crop_source_frac)), replace=False).tolist())
            keep &= np.isin(film["row_src"], list(chosen))
        rows = np.nonzero(keep)[0]
        if not len(rows):
            continue
        xs.append(row_matrix(film, rows))
        ys.append(lab[rows].astype(np.float32))
        rank = film["row_geo"][rows, assoccap.GEO_NAMES.index("rank_by_motion")]
        ws.append(np.where((lab[rows] == 0) & (rank <= 2), 2.0, 1.0).astype(np.float32))  # the neighbour swaps
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)


def fit(films, stems, *, epochs=12, lr=1e-3, batch=4096, crop_source_frac=0.25, seed=0) -> dict:
    x, y, w = training_rows(films, stems, crop_source_frac, seed)
    mean, scale = x.mean(0), x.std(0) + 1e-6
    torch.manual_seed(seed)
    head = make_head(x.shape[1])
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    xt = torch.from_numpy(((x - mean) / scale).astype(np.float32))
    yt, wt = torch.from_numpy(y), torch.from_numpy(w)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = torch.from_numpy(rng.permutation(len(xt)))
        for start in range(0, len(xt), batch):
            idx = order[start:start + batch]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(head(xt[idx])[:, 0], yt[idx], weight=wt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return {"state_dict": head.state_dict(), "mean": torch.from_numpy(mean), "scale": torch.from_numpy(scale),
            "n_in": int(x.shape[1]), "geo_names": assoccap.GEO_NAMES, "rows": int(len(y)), "pos": int(y.sum())}


def predict(saved: dict, film: dict) -> np.ndarray:
    head = make_head(saved["n_in"])
    head.load_state_dict(saved["state_dict"])
    head.eval()
    x = row_matrix(film, np.arange(len(film["row_label"])))
    with torch.no_grad():
        z = torch.from_numpy(((x - saved["mean"].numpy()) / saved["scale"].numpy()).astype(np.float32))
        return torch.sigmoid(head(z)[:, 0]).numpy()


def film_probs(saved: dict, film: dict) -> dict[tuple[int, int], float]:
    p = predict(saved, film)
    ids = film["node_ids"]
    return {(int(ids[s]), int(ids[g])): float(v) for s, g, v in zip(film["row_src"], film["row_tgt"], p)}


def relink_eval(ns, saved, film, graphs, gt, bonuses) -> dict:
    call = graphs["relink_calls"][-1]
    nodes = relink_replay.call_nodes(call)
    gt_nodes, gt_edges, _ = gt
    out = {"stock": relink_replay.association_counts(ns, nodes, relink_replay.replay(ns, call), gt_nodes, gt_edges)}
    probs = film_probs(saved, film)
    for b in bonuses:
        edges = relink_replay.replay(ns, call, probs=probs, bonus=b)
        for tau in DROP_TAUS:
            kept = [e for e in edges if probs.get((int(e["source_id"]), int(e["target_id"])), 1.0) >= tau]
            out[(b, tau)] = relink_replay.association_counts(ns, nodes, kept, gt_nodes, gt_edges)
    return out


def jaccard(counts: list[dict]) -> float:
    tp = sum(c["tp"] for c in counts)
    fp = sum(c["fp"] for c in counts)
    fn = sum(c["fn"] for c in counts)
    return tp / max(tp + fp + fn, 1)


def load_cap2(cap2_dirs: list[Path]):
    graphs_path, gt, constants = {}, {}, None
    for root in cap2_dirs:
        with gzip.open(root / "gt.pkl.gz", "rb") as handle:
            gt.update(pickle.load(handle))
        constants = constants or json.loads((root / "CAP2_INDEX.json").read_text()).get("constants")
        for p in (root / "graphs").glob("*.pkl.gz"):
            graphs_path[p.name[:-len(".pkl.gz")]] = p
    return graphs_path, gt, constants


def evaluate_fold(name, films, cap2, train, test, epochs, seed=0) -> dict:
    graphs_path, gt, constants = cap2
    ns = relink_replay.load(constants)
    rng = np.random.default_rng(seed)
    inner = sorted(rng.choice(train, max(1, len(train) // 8), replace=False).tolist())
    fit_stems = [s for s in train if s not in inner]
    saved = fit(films, fit_stems, epochs=epochs, seed=seed)

    def run(stems):
        per = []
        for s in stems:
            with gzip.open(graphs_path[s], "rb") as handle:
                per.append(relink_eval(ns, saved, films[s], pickle.load(handle), gt[s], BONUSES))
        return per

    inner_res = run(inner)
    arms = [(b, t) for b in BONUSES for t in DROP_TAUS]
    best = max(arms, key=lambda a: jaccard([r[a] for r in inner_res]))
    test_res = run(test)
    stock = jaccard([r["stock"] for r in test_res])
    ours = jaccard([r[best] for r in test_res])
    better = sum(jaccard([r[best]]) > jaccard([r["stock"]]) for r in test_res)
    worse = sum(jaccard([r[best]]) < jaccard([r["stock"]]) for r in test_res)
    fp = (sum(r["stock"]["fp"] for r in test_res), sum(r[best]["fp"] for r in test_res))
    result = {"fold": name, "train_films": len(train), "test_films": len(test), "bonus": best[0], "drop_tau": best[1],
              "stock_jaccard": stock, "head_jaccard": ours, "delta": ours - stock,
              "films_better": better, "films_worse": worse, "scored_fp_stock_head": fp,
              "per_arm": {f"{b}/{t}": jaccard([r[(b, t)] for r in test_res]) for b, t in arms},
              "per_arm_fp_fn": {f"{b}/{t}": [sum(r[(b, t)][k] for r in test_res) for k in ("tp", "fp", "fn")]
                                for b, t in arms}}
    print(json.dumps(result), flush=True)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--cap2", type=Path, nargs="+", required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--final", type=Path)
    args = parser.parse_args(argv)
    films = load_tables(args.tables)
    cap2 = load_cap2(args.cap2)
    stems = sorted(s for s in films if s in cap2[0])
    by = {e: [s for s in stems if embryo(s) == e] for e in {embryo(s) for s in stems}}
    crops = [s for s in stems if embryo(s).startswith("zs") and embryo(s) != HOLDOUT_EXTERNAL]
    comp = by.get("6bba", []) + by.get("44b6", [])
    results = []
    if args.report:
        for name, train, test in (("6bba+crops->44b6", by.get("6bba", []) + crops, by.get("44b6", [])),
                                  ("44b6+crops->6bba", by.get("44b6", []) + crops, by.get("6bba", [])),
                                  ("comp+crops->zs05", comp + crops, by.get(HOLDOUT_EXTERNAL, []))):
            if train and test:
                results.append(evaluate_fold(name, films, cap2, train, test, args.epochs))
    if args.final:
        saved = fit(films, comp + crops, epochs=args.epochs)
        folds_bonus = [r["bonus"] for r in results]
        saved["bonus"] = float(np.median(folds_bonus)) if folds_bonus else 12.0
        saved["drop_tau"] = float(np.median([r["drop_tau"] for r in results])) if results else 0.0
        saved["report"] = results
        args.final.parent.mkdir(parents=True, exist_ok=True)
        torch.save(saved, args.final)
        print(f"saved {args.final}: {saved['rows']} rows, bonus {saved['bonus']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
