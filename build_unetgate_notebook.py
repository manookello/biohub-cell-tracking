"""Gate G-C: the pinned 0.947 pipeline with each candidate secondary U-Net, scored end to end.

Source: baselines/baseline-0947-harmonic-fusion.ipynb (public LB 0.947), all 12 code
cells verbatim except one line in cell 0, plus one gate cell appended at the end.

Why
---

The fine-tunes (`build_unetft_notebook.py`) were compared by the trainer's own held-out
acc*recall, which cannot separate them: control 0.97512, zebrahub_frozen 0.97541, inside
the control's own +-0.003 epoch-to-epoch swing. What counts is the competition score of
the whole pipeline when the fine-tuned checkpoint replaces the secondary model -- the
0.80-weighted detector in the harmonic fusion. This kernel measures exactly that.

Arms (the secondary checkpoint; the primary, DeepCenter and every knob stay pinned):

    control           biohub-unetft v1 control, edge_predictor_best.pth (6bba films only)
    zebrahub_frozen   biohub-unetft-d2-zebrahub-frozen v1, best (6bba + crops, encoder frozen)
    base              the shipped seed314159 checkpoint -- the 0.947 as it runs today

Eval sets:

    44b6   the 21 fold-A eval films that carry a GT division (every non-twin 44b6 film
           with one). Control and frozen never trained on 44b6, but their base did, so
           only deltas BETWEEN arms are honest here; base's absolute number is not.
    zs05   the held-out Zebrahub embryo's valid crops. Nobody trained on it -- the only
           honest absolute check of any arm, base included.

Gate G-C passes when zebrahub_frozen beats control on BOTH sets. base on zs05 says
whether fine-tuning helps unseen imaging at all. T_pred/T_true is reported per film:
a detector trained on dense labels may over-produce nodes, which the metric penalises.

The stock validator is switched off (BIOHUB_VALIDATOR_ENABLE=0): it would spend GPU
predicting 8 films nobody reads, and with no held-out rows the post-process sweep
cannot select a config, so submission.csv stays the pinned base. Nothing here is
submitted.

A failed arm x set is recorded in gate/GATE_MANIFEST.json, never raised: Kaggle keeps
no output from a notebook that errors. The films are paired across arms, so the local
analysis (`analyze_unetgate.py`) bootstraps over films.

Never hand-edit the generated notebook; re-run this instead.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import build_unetft_notebook as unetft

ROOT = Path(__file__).resolve().parent
BASE = unetft.BASE
BASE_SHA256 = unetft.BASE_SHA256

OWNER = "amosokello451"

CROPS_KERNEL = f"{OWNER}/biohub-zebrahub-crops"
HOLDOUT_EMBRYO = unetft.EXTERNAL_HOLDOUT_EMBRYO

CHECKPOINTS = {
    "control": {"kernel": f"{OWNER}/biohub-unetft",
                "path": "unetft/control/unet_transformer_ft_control/split_0/edge_predictor_best.pth",
                "sha256": "0deb56d44c28740bd34f6eae40a5cf042d7f39ce7271b32d68ae97afb46061fb"},
    "zebrahub_frozen": {"kernel": f"{OWNER}/biohub-unetft-d2-zebrahub-frozen",
                        "path": "unetft/zebrahub_frozen/unet_transformer_ft_zebrahub_frozen/split_0/"
                                "edge_predictor_best.pth",
                        "sha256": "592f3c09b31264d9a9103ceb9e39e768d4e9eb3ede091af6fd12e3f8b9babf12"},
    "base": {"kernel": None, "path": None, "sha256": unetft.INIT_SHA256},
}

# gate (v1, 2026-09-24): G-C FAILED -- frozen - control +0.0053 [-0.008, +0.016] on 44b6 and
# +0.0065 [-0.001, +0.016] on zs05. But on zs05 (honest for every arm) both fine-tunes beat
# the shipped base: control +0.027 [+0.008, +0.046], frozen +0.034 [+0.014, +0.056], with
# more nodes (T_pred/T_true 1.134 -> 1.186 / 1.226) and 4-6k fewer missed ones.
# calib asks whether that is only detection calibration: the base at lower detection
# thresholds on zs05. If some threshold lifts the base to the fine-tunes, fine-tuning bought
# nothing a threshold could not. The 0.965 arm re-runs gate's base as a reproducibility anchor.
CALIB_THRESHOLDS = [0.95, 0.92, 0.88, 0.80]
VARIANTS = {
    # Run order is priority order: the gate needs control and frozen; base is context.
    "gate": {"slug": "biohub-unetgate", "sets": ["44b6", HOLDOUT_EMBRYO],
             "arms": [{"name": n, "checkpoint": n} for n in ("control", "zebrahub_frozen", "base")]},
    "calib": {"slug": "biohub-unetgate-calib", "sets": [HOLDOUT_EMBRYO],
              "arms": [{"name": "base", "checkpoint": "base"},
                       *[{"name": f"base_t{round(t * 1000):03d}", "checkpoint": "base", "det_threshold": t}
                         for t in CALIB_THRESHOLDS]]},
}
VARIANT = "gate"


def paths(variant: str) -> tuple[str, str, Path, Path]:
    """(slug, title, notebook, stage dir) of a variant."""
    slug = VARIANTS[variant]["slug"]
    return (slug, slug.replace("biohub-", "Biohub ").replace("-", " "),
            ROOT / f"{slug}.ipynb", ROOT / "kaggle_push" / slug.removeprefix("biohub-"))


def arms(variant: str) -> list[dict]:
    """Each arm with its checkpoint spec inlined, as the gate cell reads them."""
    out = []
    for arm in VARIANTS[variant]["arms"]:
        out.append({"name": arm["name"], **CHECKPOINTS[arm["checkpoint"]],
                    "det_threshold": arm.get("det_threshold")})
    if len({a["name"] for a in out}) != len(out):
        raise SystemExit(f"{variant}: arm names are not unique")
    return out


SLUG, TITLE, TARGET, STAGE_DIR = paths("gate")
# Both fine-tunes were written by the same trainer config; the shipped one must match it.
CONFIG_SHA256 = "e9b4e396c58081bca08adf8275bd0bd1c2d3fd6eb091a1912a5116cb6de7b50a"
# Stop starting new arm x set runs past this; the kernel limit is 12 h.
BUDGET_MIN = 600.0

C0_OLD = 'os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "4"\n'
C0_NEW = (
    'os.environ["BIOHUB_VALIDATOR_N_PER_TYPE"] = "4"\n'
    "# unetgate: the stock validator is off -- the gate cell at the end predicts and scores\n"
    "# its own films per secondary checkpoint, and with no held-out rows the post-process\n"
    "# sweep cannot select, so submission.csv stays the pinned base.\n"
    'os.environ["BIOHUB_VALIDATOR_ENABLE"] = "0"\n'
)

INTRO_MD = """# Biohub unetgate -- gate G-C for the fine-tuned secondary U-Net

Generated by `build_unetgate_notebook.py`; do not edit by hand.

The pinned 0.947 pipeline runs unchanged (its own validator off). The last cell then
re-runs inference + the full post-process on two eval sets, once per secondary checkpoint:

| arm | secondary checkpoint |
|---|---|
| control | `biohub-unetft` v1 control (6bba films only) |
| zebrahub_frozen | `biohub-unetft-d2-zebrahub-frozen` (6bba + Zebrahub crops, encoder frozen) |
| base | shipped seed314159 (the 0.947 today) |

| set | films | honest for |
|---|---|---|
| 44b6 | 21 fold-A eval films with a GT division | deltas between arms |
| zs05 | held-out Zebrahub embryo crops | every arm, absolute |

Outputs: `gate/rows.csv` (one row per arm x set x film), `gate/summary.csv`,
`gate/GATE_MANIFEST.json`. Nothing is submitted.
"""

CALIB_INTRO_MD = """# Biohub unetgate calib -- is the fine-tune gain only detection calibration?

Generated by `build_unetgate_notebook.py --variant calib`; do not edit by hand.

`biohub-unetgate` v1 found both fine-tuned secondaries beating the shipped one on the
held-out Zebrahub embryo zs05 (+0.027 / +0.034 proxy) while producing more nodes. This
run keeps the shipped secondary and lowers the detection threshold instead:

| arm | detection threshold |
|---|---|
| base | 0.965 (pinned; re-runs unetgate's base as a reproducibility anchor) |
| base_t950 / t920 / t880 / t800 | 0.95 / 0.92 / 0.88 / 0.80 |

Scored on the 16 zs05 crops only -- the one set that is honest for the shipped model.
Outputs: `gate/rows.csv`, `gate/summary.csv`, `gate/GATE_MANIFEST.json`. Nothing is submitted.
"""
INTROS = {"gate": INTRO_MD, "calib": CALIB_INTRO_MD}

CELL_GATE = r'''# ---- G-C gate: the pinned pipeline with each candidate secondary checkpoint ----
# Generated by build_unetgate_notebook.py.
import hashlib as _g_hashlib
import shutil as _g_shutil

GATE_ARMS = json.loads(r"""__ARMS__""")
GATE_SET_NAMES = json.loads(r"""__SETS__""")
GATE_EVAL_44B6 = json.loads(r"""__EVAL_44B6__""")
GATE_HOLDOUT_EMBRYO = "__HOLDOUT__"
GATE_CROPS_KERNEL = "__CROPS_KERNEL__"
GATE_CONFIG_SHA256 = "__CONFIG_SHA256__"
GATE_BUDGET_MIN = __BUDGET_MIN__
GATE_ROOT = WORKING_DIR / "gate"
GATE_ROOT.mkdir(parents=True, exist_ok=True)
GATE_INPUT_ROOT = Path(os.environ.get("BIOHUB_GATE_INPUT_ROOT", "/kaggle/input"))
GATE_FAILED: dict[str, object] = {}
GATE_ROWS: list[dict] = []
GATE_SUMMARY: list[dict] = []
GATE_T0 = time.time()


def _g_sha256(path: Path) -> str:
    digest = _g_hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# >>> resolve
def _g_kernel_root(kernel: str) -> Path:
    """Where Kaggle mounted a kernel's output. Searched by name, never by an rglob
    over /kaggle/input, which would walk every competition zarr chunk."""
    owner, slug = kernel.split("/")
    candidates = [GATE_INPUT_ROOT / slug, GATE_INPUT_ROOT / "notebooks" / owner / slug,
                  *GATE_INPUT_ROOT.glob(f"*/{slug}"), *GATE_INPUT_ROOT.glob(f"*/*/{slug}")]
    found = sorted({p for p in candidates if p.is_dir()})
    if len(found) != 1:
        raise FileNotFoundError(f"{kernel}: expected one mount under {GATE_INPUT_ROOT}, found {found}")
    return found[0]


def _g_resolve_checkpoint(arm: dict, shipped: Path) -> Path:
    path = shipped if arm["kernel"] is None else _g_kernel_root(arm["kernel"]) / arm["path"]
    if not path.exists():
        raise FileNotFoundError(f"{arm['name']}: {path} does not exist")
    actual = _g_sha256(path)
    if actual != arm["sha256"]:
        raise RuntimeError(f"{arm['name']}: {path} has sha256 {actual}, expected {arm['sha256']}")
    config = path.parent / "config.json"
    if not config.exists() or _g_sha256(config) != GATE_CONFIG_SHA256:
        raise RuntimeError(f"{arm['name']}: {config} is missing or is not the pinned trainer config")
    return path
# <<< resolve


# >>> stage
def _g_stage_holdout(target: Path) -> list[str]:
    """Symlink the held-out embryo's valid crops into a competition-layout directory."""
    root = _g_kernel_root(GATE_CROPS_KERNEL)
    manifests = sorted(root.rglob("CROPS_MANIFEST.json"))
    if len(manifests) != 1:
        raise FileNotFoundError(f"expected one CROPS_MANIFEST.json under {root}, found {len(manifests)}")
    crop_root = manifests[0].parent
    if target.exists():
        _g_shutil.rmtree(target)
    target.mkdir(parents=True)
    stems = []
    for stem, crop in sorted(json.loads(manifests[0].read_text())["crops"].items()):
        if crop.get("embryo") != GATE_HOLDOUT_EMBRYO or not (crop.get("validation") or {}).get("ok"):
            continue
        pair = [crop_root / f"{stem}{suffix}" for suffix in (".zarr", ".geff")]
        if not all(p.exists() for p in pair):
            continue
        for source in pair:
            link = target / source.name
            try:
                link.symlink_to(source, target_is_directory=True)
            except OSError:  # no symlink privilege (Windows test runs): copy instead
                _g_shutil.copytree(source, link)
        stems.append(stem)
    if not stems:
        raise RuntimeError(f"no valid {GATE_HOLDOUT_EMBRYO} crops under {crop_root}")
    return stems
# <<< stage


# >>> predict
def _g_predict(set_name: str, data_dir: Path, stems: list[str], arm_name: str, checkpoint: Path,
               det_threshold: float | None = None) -> Path:
    """The stock validator's prediction command, with this arm's secondary checkpoint
    and, when the arm sets one, its own detection threshold."""
    prefix = f"gate_{set_name}_{arm_name}"
    splits_path = REPO_DIR / f"{prefix}_splits.json"
    splits_path.write_text(json.dumps([{"split": 0, "train": [], "test": list(stems)}], indent=2))
    cmd = [
        sys.executable, "scripts/predict_unet_transformer.py",
        "--data-dir", str(data_dir),
        "--splits", splits_path.name,
        "--split", "0",
        "--weights", WEIGHTS_RELATIVE,
        "--unet-batch-size", str(UNET_BATCH_SIZE),
        "--det-threshold", str(DET_THRESHOLD if det_threshold is None else det_threshold),
        "--ilp-edge-weight", str(ILP_EDGE_WEIGHT),
        "--ilp-appearance-weight", str(ILP_APPEARANCE_WEIGHT),
        "--ilp-disappearance-weight", str(ILP_DISAPPEARANCE_WEIGHT),
        "--ilp-division-weight", str(ILP_DIVISION_WEIGHT),
    ]
    if USE_ILP:
        cmd.append("--use-ilp")
    env = {**os.environ, "PYTHONPATH": "src", "BIOHUB_SECONDARY_WEIGHTS": str(checkpoint)}
    workers = min(2, _torch.cuda.device_count(), len(stems))
    if workers >= 2:
        tokens = _visible_cuda_tokens(workers)
        processes: dict[int, subprocess.Popen] = {}
        commands: dict[int, list[str]] = {}
        for shard in range(workers):
            commands[shard] = [*cmd, "--method", f"{prefix}_gpu{shard}", "--slice", f"{shard}::{workers}"]
            processes[shard] = subprocess.Popen(
                commands[shard], cwd=REPO_DIR, env={**env, "CUDA_VISIBLE_DEVICES": tokens[shard]})
        _wait_for_prediction_shards(processes, commands)
        return _merge_validator_shards(workers, list(stems), prefix)
    subprocess.run([*cmd, "--method", prefix], cwd=REPO_DIR, env=env, check=True)
    return _prediction_dir_for_method(prefix)
# <<< predict


# >>> score
def _g_score(set_name: str, data_dir: Path, stems: list[str], pred_dir: Path, arm_name: str) -> list[dict]:
    """The stock validator's scoring loop (score_validator_config), on this arm's graphs."""
    real_test_dir = TEST_DIR
    globals()["TEST_DIR"] = data_dir  # filter_output_graph reads frames through TEST_DIR
    rows = []
    try:
        for stem in stems:
            gt_path = data_dir / f"{stem}.geff"
            gt_nodes_plain, gt_edges_plain = graph_to_plain(graph_from_geff(gt_path))
            t_true = read_estimated_true_node_count(gt_path)
            if t_true is None:
                raise RuntimeError(f"estimated_number_of_nodes missing for {stem}")
            pred_graph = graph_from_geff(pred_dir / f"{stem}.geff")
            raw_nodes_by_id = {}
            for row in pred_graph.node_attrs().iter_rows(named=True):
                node_id = int(row["node_id"])
                raw_nodes_by_id[node_id] = {"node_id": node_id, "t": int(row["t"]),
                                            "z": float(row["z"]), "y": float(row["y"]), "x": float(row["x"])}
            raw_edges = []
            for row in pred_graph.edge_attrs().iter_rows(named=True):
                edge_prob = row.get("edge_prob") if hasattr(row, "get") else None
                raw_edges.append({"source_id": int(row["source_id"]), "target_id": int(row["target_id"]),
                                  "edge_prob": None if edge_prob is None else float(edge_prob)})
            processed_nodes, processed_edges, stage_stats = filter_output_graph(
                raw_nodes_by_id, raw_edges, dataset=stem,
                deepcenter_bundle=globals().get("DEEPCENTER_VETO_DETECTOR"),
            )
            pred_nodes_plain = nodes_by_id_to_plain(processed_nodes)
            pred_edges_plain = [(int(e["source_id"]), int(e["target_id"])) for e in processed_edges]
            row = score_sample(pred_nodes_plain, pred_edges_plain, gt_nodes_plain, gt_edges_plain, t_true)
            row.update({"set": set_name, "arm": arm_name, "stem": stem,
                        "raw_nodes": len(raw_nodes_by_id), "raw_edges": len(raw_edges),
                        "t_ratio": row["t_pred"] / t_true if t_true else float("nan"),
                        "safe_divisions_added": stage_stats.get("safe_divisions_added", 0)})
            rows.append(row)
    finally:
        globals()["TEST_DIR"] = real_test_dir
    return rows
# <<< score


def _g_write() -> None:
    fields = sorted({k for row in GATE_ROWS for k in row})
    with (GATE_ROOT / "rows.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(GATE_ROWS)
    fields = sorted({k for row in GATE_SUMMARY for k in row})
    with (GATE_ROOT / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(GATE_SUMMARY)
    (GATE_ROOT / "GATE_MANIFEST.json").write_text(json.dumps({
        "generator": "build_unetgate_notebook.py",
        "arms": GATE_ARMS, "checkpoints": {k: str(v) for k, v in GATE_CHECKPOINTS.items()},
        "sets": {k: list(v[1]) for k, v in GATE_SETS.items()},
        "failures": GATE_FAILED, "minutes": (time.time() - GATE_T0) / 60.0,
    }, indent=2) + "\n")


GATE_CHECKPOINTS: dict[str, Path] = {}
for _g_arm in GATE_ARMS:
    try:
        GATE_CHECKPOINTS[_g_arm["name"]] = _g_resolve_checkpoint(_g_arm, SECONDARY_WEIGHTS_PATH)
    except Exception as _g_exc:
        GATE_FAILED[f"checkpoint/{_g_arm['name']}"] = repr(_g_exc)
        print(f"GATE: arm {_g_arm['name']} dropped -- {_g_exc!r}", flush=True)

GATE_SETS: dict[str, tuple[Path, list[str]]] = {}
_g_comp_train = COMP_DIR / "train"
_g_missing = [s for s in GATE_EVAL_44B6 if not (_g_comp_train / f"{s}.zarr").exists()]
if "44b6" not in GATE_SET_NAMES:
    pass
elif _g_missing:
    GATE_FAILED["set/44b6"] = f"films absent from {_g_comp_train}: {_g_missing}"
else:
    GATE_SETS["44b6"] = (_g_comp_train, list(GATE_EVAL_44B6))
if GATE_HOLDOUT_EMBRYO in GATE_SET_NAMES:
    try:
        GATE_SETS[GATE_HOLDOUT_EMBRYO] = (WORKING_DIR / "gate_holdout",
                                          _g_stage_holdout(WORKING_DIR / "gate_holdout"))
    except Exception as _g_exc:
        GATE_FAILED[f"set/{GATE_HOLDOUT_EMBRYO}"] = repr(_g_exc)
GATE_THRESHOLDS = {a["name"]: a.get("det_threshold") for a in GATE_ARMS}
print(f"GATE: arms {list(GATE_CHECKPOINTS)}; sets "
      f"{ {k: len(v[1]) for k, v in GATE_SETS.items()} }", flush=True)

for _g_set, (_g_dir, _g_stems) in GATE_SETS.items():
    for _g_arm_name, _g_ckpt in GATE_CHECKPOINTS.items():
        _g_key = f"{_g_set}/{_g_arm_name}"
        _g_elapsed = (time.time() - GATE_T0) / 60.0
        if _g_elapsed > GATE_BUDGET_MIN:
            GATE_FAILED[_g_key] = f"skipped: budget ({_g_elapsed:.0f} of {GATE_BUDGET_MIN:.0f} min used)"
            continue
        try:
            _g_t = time.time()
            _g_threshold = GATE_THRESHOLDS[_g_arm_name]
            _g_pred = _g_predict(_g_set, _g_dir, _g_stems, _g_arm_name, _g_ckpt, _g_threshold)
            _g_rows = _g_score(_g_set, _g_dir, _g_stems, _g_pred, _g_arm_name)
            _g_threshold = DET_THRESHOLD if _g_threshold is None else _g_threshold
            for _g_row in _g_rows:
                _g_row["det_threshold"] = _g_threshold
            GATE_ROWS.extend(_g_rows)
            _g_sum = aggregate_official(_g_rows)
            _g_sum.update({"set": _g_set, "arm": _g_arm_name, "n": len(_g_rows), "det_threshold": _g_threshold,
                           "t_pred": sum(r["t_pred"] for r in _g_rows),
                           "t_true": sum(r["t_true"] for r in _g_rows),
                           "minutes": (time.time() - _g_t) / 60.0})
            GATE_SUMMARY.append(_g_sum)
            print(f"GATE [{_g_key}] proxy={_g_sum['proxy_score']:.5f} adj={_g_sum['adjusted_edge_jaccard']:.5f} "
                  f"divJ={_g_sum['division_jaccard']:.4f} ({_g_sum['div_tp']}/{_g_sum['div_fp']}/{_g_sum['div_fn']}) "
                  f"T_pred/T_true={_g_sum['t_pred'] / max(_g_sum['t_true'], 1):.3f} "
                  f"[{_g_sum['minutes']:.1f} min]", flush=True)
        except Exception as _g_exc:
            import traceback as _g_tb
            GATE_FAILED[_g_key] = _g_tb.format_exc()[-4000:]
            print(f"GATE [{_g_key}] FAILED -- {_g_exc!r}", flush=True)
        _g_write()  # after every run, so a later failure never costs finished rows

_g_write()
print("=" * 78)
_g_ref_arm = GATE_ARMS[0]["name"]
print(f"{'set':<6} {'arm':<16} {'proxy':>8} {'vs ' + _g_ref_arm[:5]:>8} {'adj':>8} {'divJ':>7} {'tp/fp/fn':>10} {'T ratio':>7}")
for _g_sum in GATE_SUMMARY:
    _g_ref = next((s for s in GATE_SUMMARY if s["set"] == _g_sum["set"] and s["arm"] == _g_ref_arm), None)
    _g_delta = _g_sum["proxy_score"] - _g_ref["proxy_score"] if _g_ref else float("nan")
    print(f"{_g_sum['set']:<6} {_g_sum['arm']:<16} {_g_sum['proxy_score']:>8.5f} {_g_delta:>+8.5f} "
          f"{_g_sum['adjusted_edge_jaccard']:>8.5f} {_g_sum['division_jaccard']:>7.4f} "
          f"{_g_sum['div_tp']:>3}/{_g_sum['div_fp']}/{_g_sum['div_fn']:<4} "
          f"{_g_sum['t_pred'] / max(_g_sum['t_true'], 1):>7.3f}")
print(f"GATE failures: {sorted(GATE_FAILED) or 'none'}; {(time.time() - GATE_T0) / 60.0:.1f} min")
'''


def code_cell(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": source.splitlines(keepends=True)}


def gate_cell(variant: str | None = None) -> str:
    variant = variant or VARIANT
    eval_44b6 = unetft.fold_a_splits()[0]["test"]
    if len(eval_44b6) < 15 or not all(s.startswith("44b6_") for s in eval_44b6):
        raise SystemExit(f"implausible 44b6 eval set: {eval_44b6}")
    if variant == "gate" and {a["name"] for a in VARIANTS["gate"]["arms"]} != {"control", "zebrahub_frozen", "base"}:
        raise SystemExit("Guard failed -- the gate needs control, zebrahub_frozen and base")
    for arm in arms(variant):
        threshold = arm["det_threshold"]
        if threshold is not None and not 0.5 <= threshold < 1.0:
            raise SystemExit(f"{arm['name']}: implausible detection threshold {threshold}")
    if not set(VARIANTS[variant]["sets"]) <= {"44b6", HOLDOUT_EMBRYO}:
        raise SystemExit(f"{variant}: unknown eval set in {VARIANTS[variant]['sets']}")
    source = CELL_GATE
    for token, value in {
        "__ARMS__": json.dumps(arms(variant)),
        "__SETS__": json.dumps(VARIANTS[variant]["sets"]),
        "__EVAL_44B6__": json.dumps(eval_44b6),
        "__HOLDOUT__": HOLDOUT_EMBRYO,
        "__CROPS_KERNEL__": CROPS_KERNEL,
        "__CONFIG_SHA256__": CONFIG_SHA256,
        "__BUDGET_MIN__": repr(BUDGET_MIN),
    }.items():
        if source.count(token) != 1:
            raise SystemExit(f"template token {token} expected once, found {source.count(token)}")
        source = source.replace(token, value)
    compile(source, "<unetgate cell>", "exec")
    return source


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="gate")
    variant = parser.parse_args(argv).variant
    slug, title, target, stage_dir = paths(variant)
    variant_arms = arms(variant)
    raw = BASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA256:
        raise SystemExit(f"{BASE.name} changed since it was pinned")
    base = json.loads(raw.decode("utf-8"))
    cells = [copy.deepcopy(c) for c in base["cells"] if c["cell_type"] == "code"]
    for cell in cells:
        cell["outputs"], cell["execution_count"] = [], None
    c0 = "".join(cells[0]["source"])
    if c0.count(C0_OLD) != 1:
        raise SystemExit(f"cell 0 anchor expected once, found {c0.count(C0_OLD)}")
    cells[0]["source"] = c0.replace(C0_OLD, C0_NEW).splitlines(keepends=True)

    whole = "\n".join("".join(c["source"]) for c in cells)
    # Every name the gate cell borrows from the pipeline, defined where it expects.
    for needle in ('VALIDATOR_ENABLE = os.environ.get("BIOHUB_VALIDATOR_ENABLE", "1") != "0"',
                   "def _merge_validator_shards(worker_count: int, stems: list[str], method_prefix: str)",
                   "def _wait_for_prediction_shards(", "def _visible_cuda_tokens(",
                   "def _prediction_dir_for_method(", "def filter_output_graph(",
                   "def score_sample(", "def aggregate_official(", "def read_estimated_true_node_count(",
                   'os.environ["BIOHUB_SECONDARY_WEIGHTS"] = str(SECONDARY_WEIGHTS_PATH)',
                   # the predict patch reads the secondary per process, which is what lets arms differ
                   'secondary_weights_text = os.environ.get("BIOHUB_SECONDARY_WEIGHTS", "").strip()'):
        if needle not in whole:
            raise SystemExit(f"Guard failed -- the pipeline lacks {needle!r}")

    notebook = {
        "cells": [{"cell_type": "markdown", "metadata": {}, "source": INTROS[variant].splitlines(keepends=True)},
                  *cells, code_cell(gate_cell(variant))],
        "metadata": base.get("metadata", {}),
        "nbformat": base.get("nbformat", 4),
        "nbformat_minor": base.get("nbformat_minor", 4),
    }
    text = json.dumps(notebook, indent=1) + "\n"
    kernels = [CROPS_KERNEL] if HOLDOUT_EMBRYO in VARIANTS[variant]["sets"] else []
    for arm in variant_arms:
        if arm["kernel"] and arm["kernel"] not in kernels:
            kernels.append(arm["kernel"])
    metadata = {
        "id": f"{OWNER}/{slug}", "title": title, "code_file": target.name,
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": ["gpu"],
        "dataset_sources": unetft.DATASET_SOURCES, "kernel_sources": kernels,
        "competition_sources": ["biohub-cell-tracking-during-development"], "model_sources": [],
        "docker_image": unetft.DOCKER_IMAGE, "machine_shape": "NvidiaTeslaT4",
    }
    meta_text = json.dumps(metadata, indent=2) + "\n"
    target.write_text(text, encoding="utf-8")
    (target.parent / f"{slug}.kernel-metadata.json").write_text(meta_text, encoding="utf-8")
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / target.name).write_text(text, encoding="utf-8")
    (stage_dir / "kernel-metadata.json").write_text(meta_text, encoding="utf-8")
    print(f"Wrote {target.name} ({len(text)} bytes), staged in {stage_dir.relative_to(ROOT)}; "
          f"arms {[a['name'] for a in variant_arms]}, sets {VARIANTS[variant]['sets']}, mounts {kernels}")

if __name__ == "__main__":
    main()
