"""Track A, step A3: train the division ranker on one embryo, score it on the other.

    python train_division_ranker.py --dump kaggle_out/divdump
    python train_division_ranker.py --dump kaggle_out/divdump --final   # + fit on both embryos and save
    python train_division_ranker.py --dump kaggle_out/divdump --train-dump kaggle_out/divdump_crops --final
        # external protocol: fit on the Zebrahub crop dump, evaluate on each competition embryo

Protocol (per fold; fold A trains on 6bba and evaluates on 44b6, fold B reverses):

1. Selection, inside the TRAINING embryo only. Films are split into groups; a model
   fit on the other groups scores every candidate of a held-out film. Those
   out-of-fold scores pick the feature set (average precision) and the cutoff
   (best F0.5 -- a false fork costs a division FP and often a stolen true edge).
2. Fit the chosen feature set on every labelled row of the training embryo.
3. Score, end-to-end, on every film of the EVAL embryo, with the pipeline's own
   downstream stages and scorer (eval_division_holdout.replay/score):

       none             the graph with no division stage at all
       stock            the stock stage's recorded additions (the control; exact replay)
       ranker           the learned stage, steals allowed
       ranker_nosteal   the learned stage, orphans only

Scores are WITHIN-FILM PERCENTILES, not probabilities. v1 cut on an absolute
probability chosen on the sparse embryo (0.914 from 21 positives) and took zero
forks on the other embryo: the model's calibration does not travel between
embryos, its ordering does. A percentile cutoff keeps the same share of each
film's best-ranked candidates, and the stock stage's per-frame caps still bound it.

Nothing in step 3 feeds back into steps 1-2. Gate G-A: on both folds the ranker
beats stock on the official aggregate, with div_tp up and div_fp not up.

Memory: candidate tables are loaded one film at a time; only labelled rows are
held for training.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

import division_features as df
import eval_division_holdout as ev

ROOT = Path(__file__).resolve().parent
EMBRYOS = ("44b6", "6bba")
FOLDS = {"A": ("6bba", "44b6"), "B": ("44b6", "6bba")}
FEATURE_SETS = {
    "geometry": df.GEOMETRY_FEATURES,
    "geometry+claim": df.GEOMETRY_FEATURES + df.CLAIM_FEATURES,
    "geometry+claim+image": df.GEOMETRY_FEATURES + df.CLAIM_FEATURES + df.IMAGE_FEATURES,
    "all": df.ALL_FEATURES,
}
SEED = 20260913
THRESHOLD_KIND = "within_film_percentile"


def make_model(seed: int = SEED) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=20,
        l2_regularization=1.0, class_weight="balanced", random_state=seed,
    )


def within_film_percentile(scores: np.ndarray) -> np.ndarray:
    """Rank of each candidate's score among its film's candidates, in (0, 1]."""
    scores = np.asarray(scores, dtype=np.float64)
    if len(scores) == 0:
        return scores
    return rankdata(scores, method="average") / len(scores)


def film_percentiles(model, features: tuple[str, ...], table: dict) -> np.ndarray:
    if len(table["p"]) == 0:
        return np.zeros(0)
    return within_film_percentile(model.predict_proba(df.feature_matrix(table, features))[:, 1])


def ensure_tables(ns: dict, dump: ev.Dump, cache: Path, stems: list[str]) -> dict[str, Path]:
    cache.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    cfg = df.CandidateConfig()
    for stem in stems:
        path = cache / f"{stem}.npz"
        if not path.exists():
            started = time.time()
            ev.save_table(path, ev.film_table(ns, dump, stem, cfg))
            print(f"  table {stem} [{time.time() - started:.1f}s]", flush=True)
        paths[stem] = path
    return paths


def labelled_rows(paths: dict[str, Path], stems: list[str]) -> tuple[dict, np.ndarray, np.ndarray]:
    """Labelled candidate rows of these films: (columns, labels, film index)."""
    columns: dict[str, list[np.ndarray]] = collections.defaultdict(list)
    labels, groups = [], []
    for k, stem in enumerate(stems):
        table, y, _n_edges = ev.load_table(paths[stem])
        keep = y >= 0
        if not keep.any():
            continue
        for name in df.ALL_FEATURES:
            columns[name].append(np.asarray(table[name], dtype=np.float64)[keep])
        labels.append(y[keep].astype(np.int64))
        groups.append(np.full(int(keep.sum()), k))
    if not labels:
        return {name: np.zeros(0) for name in df.ALL_FEATURES}, np.zeros(0, dtype=np.int64), np.zeros(0)
    return ({name: np.concatenate(parts) for name, parts in columns.items()},
            np.concatenate(labels), np.concatenate(groups))


def labelled_percentiles(model, features: tuple[str, ...], paths: dict[str, Path],
                         stems: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(labels, within-film percentiles) of the labelled rows, each film ranked on ALL its candidates."""
    ys, pcts = [], []
    for stem in stems:
        table, labels, _ = ev.load_table(paths[stem])
        keep = labels >= 0
        if not keep.any():
            continue
        ys.append(labels[keep].astype(np.int64))
        pcts.append(film_percentiles(model, features, table)[keep])
    if not ys:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    return np.concatenate(ys), np.concatenate(pcts)


def best_f05_threshold(y: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    best = (0.5, -1.0)
    for threshold in np.unique(np.round(scores, 3)):
        predicted = scores >= threshold
        tp = int((predicted & (y == 1)).sum())
        fp = int((predicted & (y == 0)).sum())
        fn = int((~predicted & (y == 1)).sum())
        if tp == 0:
            continue
        precision, recall = tp / (tp + fp), tp / (tp + fn)
        f05 = 1.25 * precision * recall / (0.25 * precision + recall)
        if f05 > best[1]:
            best = (float(threshold), float(f05))
    return best


def select_inside(paths: dict[str, Path], stems: list[str], n_splits: int = 3) -> dict:
    """Feature set and percentile cutoff from out-of-fold film scores on the training embryo."""
    films = [s for s in stems if (ev.load_table(paths[s])[1] >= 0).any()]
    splits = min(n_splits, len(films))
    if splits < 2:
        raise SystemExit(f"cannot select: only {len(films)} labelled films")
    film_index = np.arange(len(films))
    results = {}
    for name, features in FEATURE_SETS.items():
        ys, pcts = [], []
        for train_idx, val_idx in GroupKFold(n_splits=splits).split(film_index, groups=film_index):
            cols, y, _ = labelled_rows(paths, [films[i] for i in train_idx])
            if len(np.unique(y)) < 2:
                continue
            model = make_model().fit(df.feature_matrix(cols, features), y)
            y_val, p_val = labelled_percentiles(model, features, paths, [films[i] for i in val_idx])
            ys.append(y_val)
            pcts.append(p_val)
        y_all = np.concatenate(ys) if ys else np.zeros(0, dtype=np.int64)
        p_all = np.concatenate(pcts) if pcts else np.zeros(0)
        if len(np.unique(y_all)) < 2:
            results[name] = {"ap": 0.0, "threshold": 1.0, "f05": 0.0}
            continue
        threshold, f05 = best_f05_threshold(y_all, p_all)
        results[name] = {"ap": float(average_precision_score(y_all, p_all)), "threshold": threshold, "f05": f05}
        print(f"    inner {name:<22} AP={results[name]['ap']:.4f} F0.5={f05:.4f} @ pct {threshold:.3f}", flush=True)
    chosen = max(results, key=lambda n: results[n]["ap"])
    return {"chosen": chosen, "threshold": results[chosen]["threshold"], "threshold_kind": THRESHOLD_KIND,
            "inner": results}


def evaluate_end_to_end(ns: dict, dump: ev.Dump, paths: dict[str, Path], stems: list[str],
                        model, features: tuple[str, ...], threshold: float) -> dict:
    rows: dict[str, list[dict]] = collections.defaultdict(list)
    selections = collections.Counter()
    constants = dump.index["constants"]
    base_cfg = dict(threshold=threshold,
                    frame_frac_cap=float(constants["SAFE_DIV_FRAME_FRAC_CAP"]),
                    global_frac_cap=float(constants["SAFE_DIV_GLOBAL_FRAC_CAP"]))
    for stem in stems:
        pre = dump.pre(stem)
        gt = dump.gt[stem]
        table, _labels, n_edges = ev.load_table(paths[stem])
        g = df.graph_arrays(pre["nodes_by_id"], pre["edges"])
        scores = film_percentiles(model, features, table)
        variants = {
            "none": list(pre["edges"]),
            "stock": [*pre["edges"], *dump.added(stem)],
        }
        for label, steal in (("ranker", True), ("ranker_nosteal", False)):
            chosen = df.select_forks(table, scores, g, n_edges, df.SelectionConfig(**base_cfg, allow_steal=steal))
            selections[label] += len(chosen)
            variants[label] = df.apply_forks(pre["edges"], g, chosen)
        selections["stock"] += len(dump.added(stem))
        for label, edges_after in variants.items():
            nodes, edges, _ = ev.replay(ns, pre["nodes_by_id"], edges_after, stem)
            row = ev.score(ns, nodes, edges, gt)
            row["stem"] = stem
            rows[label].append(row)
    summary = {label: ns["aggregate_official"](r) for label, r in rows.items()}
    for label in summary:
        summary[label]["forks_added"] = int(selections.get(label, 0))
        summary[label]["t_pred_over_t_true"] = float(
            sum(r["t_pred"] for r in rows[label]) / max(1.0, sum(float(r["t_true"]) for r in rows[label]))
        )
    return summary


def fit_ranker(paths: dict[str, Path], stems: list[str]) -> dict:
    """Steps 1-2: select a feature set and cutoff inside these films, then fit on all their rows."""
    columns, y, _groups = labelled_rows(paths, stems)
    print(f"  labelled rows: {len(y)} ({int((y == 1).sum())} positive)", flush=True)
    selection = select_inside(paths, stems)
    features = FEATURE_SETS[selection["chosen"]]
    model = make_model().fit(df.feature_matrix(columns, features), y)
    return {"selection": selection, "features": features, "model": model,
            "labelled_rows": int(len(y)), "positives": int((y == 1).sum())}


def evaluate_ranker(ns: dict, dump: ev.Dump, paths: dict[str, Path], stems: list[str], fitted: dict,
                    name: str) -> dict:
    """Step 3: ranking quality and the end-to-end score on films the ranker never saw."""
    model, features, selection = fitted["model"], fitted["features"], fitted["selection"]
    eval_y, eval_pct = labelled_percentiles(model, features, paths, stems)
    ranking = {}
    if len(np.unique(eval_y)) == 2:
        ranking = {"ap": float(average_precision_score(eval_y, eval_pct)),
                   "auc": float(roc_auc_score(eval_y, eval_pct)),
                   "positives": int((eval_y == 1).sum()), "rows": int(len(eval_y))}
    summary = evaluate_end_to_end(ns, dump, paths, stems, model, features, selection["threshold"])
    stock, ranker = summary["stock"], summary["ranker"]
    gate = (ranker["proxy_score"] > stock["proxy_score"] and ranker["div_tp"] > stock["div_tp"]
            and ranker["div_fp"] <= stock["div_fp"])
    print(f"  chosen {selection['chosen']} @ pct {selection['threshold']:.3f}; eval ranking {ranking}")
    for label, s in summary.items():
        print(f"  {label:<15} proxy={s['proxy_score']:.5f} adj={s['adjusted_edge_jaccard']:.5f} "
              f"divJ={s['division_jaccard']:.4f} tp/fp/fn={s['div_tp']}/{s['div_fp']}/{s['div_fn']} "
              f"forks={s['forks_added']} T_pred/T_true={s['t_pred_over_t_true']:.3f}")
    print(f"  G-A {name}: {'PASS' if gate else 'FAIL'}", flush=True)
    return {"selection": selection, "eval_ranking": ranking, "summary": summary, "gate": gate,
            "model": model, "features": features}


def run_fold(ns: dict, dump: ev.Dump, paths: dict[str, Path], fold: str) -> dict:
    train_embryo, eval_embryo = FOLDS[fold]
    train_stems = [s for s in dump.stems if ev.embryo(s) == train_embryo]
    eval_stems = [s for s in dump.stems if ev.embryo(s) == eval_embryo]
    print(f"\nFOLD {fold}: train {train_embryo} ({len(train_stems)} films) -> eval {eval_embryo} "
          f"({len(eval_stems)} films)", flush=True)
    fitted = fit_ranker(paths, train_stems)
    result = evaluate_ranker(ns, dump, paths, eval_stems, fitted, f"fold {fold}")
    return {"train_embryo": train_embryo, "eval_embryo": eval_embryo, **result}


def run_external(ns: dict, train_paths: dict[str, Path], train_stems: list[str],
                 eval_dump: ev.Dump, eval_paths: dict[str, Path]) -> tuple[dict, dict]:
    """Train on an external dump (the Zebrahub crops), evaluate on each competition embryo.

    One model, fitted once; each embryo is scored on its own so the numbers sit next to
    folds A and B, whose eval films are the same."""
    train_embryos = sorted({ev.embryo(s) for s in train_stems})
    print(f"\nEXTERNAL: train {train_embryos} ({len(train_stems)} films)", flush=True)
    fitted = fit_ranker(train_paths, train_stems)
    results = {}
    for eval_embryo in EMBRYOS:
        eval_stems = [s for s in eval_dump.stems if ev.embryo(s) == eval_embryo]
        if not eval_stems:
            continue
        print(f"\nEXTERNAL -> eval {eval_embryo} ({len(eval_stems)} films)", flush=True)
        result = evaluate_ranker(ns, eval_dump, eval_paths, eval_stems, fitted, f"external->{eval_embryo}")
        results[f"X-{eval_embryo}"] = {"train_embryos": train_embryos, "eval_embryo": eval_embryo, **result}
    return results, fitted


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache" / "divtables")
    parser.add_argument("--out", type=Path, default=ROOT / "cache" / "divranker")
    parser.add_argument("--folds", default="A,B")
    parser.add_argument("--train-dump", type=Path, default=None,
                        help="train on this dump (e.g. the Zebrahub crops) and evaluate on every embryo of --dump")
    parser.add_argument("--train-cache", type=Path, default=ROOT / "cache" / "divtables_train")
    parser.add_argument("--final", action="store_true", help="also fit on the training films and save the model")
    args = parser.parse_args()

    dump = ev.Dump.open(args.dump)
    ns = ev.pipeline_namespace(dump.index["constants"])
    paths = ensure_tables(ns, dump, args.cache, dump.stems)
    args.out.mkdir(parents=True, exist_ok=True)

    report = {"dump": str(dump.root), "films": len(dump.stems), "threshold_kind": THRESHOLD_KIND,
              "candidate_config": {"parent_max_um": df.CandidateConfig().parent_max_um},
              "division_features_sha256": hashlib.sha256(Path(df.__file__).read_bytes()).hexdigest(),
              "folds": {}}
    external = None
    if args.train_dump is not None:
        train_dump = ev.Dump.open(args.train_dump)
        shared = {ev.embryo(s) for s in train_dump.stems} & {ev.embryo(s) for s in dump.stems}
        if shared:
            raise SystemExit(f"--train-dump shares embryos with --dump: {sorted(shared)}")
        train_ns = ev.pipeline_namespace(train_dump.index["constants"])
        train_paths = ensure_tables(train_ns, train_dump, args.train_cache, train_dump.stems)
        results, external = run_external(ns, train_paths, train_dump.stems, dump, paths)
        external["paths"], external["stems"] = train_paths, train_dump.stems
        report.update(protocol="external", train_dump=str(train_dump.root), train_films=len(train_dump.stems))
        for key, result in results.items():
            report["folds"][key] = {k: v for k, v in result.items() if k not in ("model", "features")}
    else:
        report["protocol"] = "embryo_folds"
        for fold in [f.strip() for f in args.folds.split(",") if f.strip()]:
            result = run_fold(ns, dump, paths, fold)
            report["folds"][fold] = {k: v for k, v in result.items() if k not in ("model", "features")}
    report["gate_G_A"] = bool(report["folds"]) and all(f["gate"] for f in report["folds"].values())
    (args.out / "report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    print(f"\nGATE G-A (all folds): {'PASS' if report['gate_G_A'] else 'FAIL'} -> {args.out / 'report.json'}")

    if args.final:
        if external is not None:
            columns, y, _ = labelled_rows(external["paths"], external["stems"])
            chosen = external["selection"]["chosen"]
            thresholds = [external["selection"]["threshold"]]
        else:
            columns, y, _ = labelled_rows(paths, dump.stems)
            chosen = collections.Counter(f["selection"]["chosen"] for f in report["folds"].values()).most_common(1)[0][0]
            thresholds = [f["selection"]["threshold"] for f in report["folds"].values()
                          if f["selection"]["chosen"] == chosen]
        features = FEATURE_SETS[chosen]
        model = make_model().fit(df.feature_matrix(columns, features), y)
        with (args.out / "division_ranker.pkl").open("wb") as handle:
            pickle.dump(model, handle, protocol=4)
        manifest = {
            "feature_set": chosen, "features": list(features),
            "threshold": float(np.median(thresholds)), "threshold_kind": THRESHOLD_KIND,
            "parent_max_um": df.CandidateConfig().parent_max_um,
            "labelled_rows": int(len(y)), "positives": int((y == 1).sum()),
            "feature_version": df.FEATURE_VERSION,
            "division_features_sha256": report["division_features_sha256"],
            "model_sha256": hashlib.sha256((args.out / "division_ranker.pkl").read_bytes()).hexdigest(),
            "gate_G_A": report["gate_G_A"],
        }
        (args.out / "RANKER_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"final model: {chosen} @ pct {manifest['threshold']:.3f} on {len(y)} rows -> {args.out}")
    return 0 if report["gate_G_A"] else 2


if __name__ == "__main__":
    sys.exit(main())
