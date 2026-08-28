"""Inference-side patches to `predict_unet_transformer.py`, one per mechanism.

Why patches at all
------------------

The support pack is a read-only Kaggle dataset, so the only way to change
inference is to rewrite the script on disk before shelling out to it. Every
public notebook in this competition does the same thing, and they all do it by
exact string replacement.

Why they are runtime-gated rather than conditionally applied
------------------------------------------------------------

The obvious design is "apply the patch only for the variant that wants it". That
makes the baseline and the variant run *different source files*, so any
difference in the result has two possible causes -- the mechanism, or the patch
having landed differently -- and no way to tell them apart from the output.

Instead each patch is applied unconditionally and guarded at runtime by an
environment variable that defaults to off. Baseline and variant then execute
byte-identical code and differ by one `os.environ` read. A patch that fails to
apply is a hard error, not a silent fall back to baseline behaviour -- which is
the failure mode the existing TTA patch has (it prints a warning nobody reads
and quietly runs 4-way instead of 8-way).

    from build_predict_patches import PATCHES, render_patch_cell
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DUAL_SEED_JSON = HERE / "dual_seed_patches.json"

# --------------------------------------------------------------------------
# Bidirectional harmonic edge fusion.
#
# The edge transformer is asymmetric: it scores (parent -> child) by attending
# children against parents. Running it with source and target swapped gives a
# second, independent opinion on the same pair. The 0.913 public notebook
# combines them with a weighted *harmonic* mean in probability space, which is
# dominated by the smaller of the two -- so a link only stays confident if both
# directions agree, and one-sided enthusiasm is damped.
#
# The important engineering detail is the last step. Fusing in probability space
# and then taking logs puts the result on a different scale from the forward
# logits, which would silently invalidate `cfg.threshold` and every ILP weight
# tuned against it. The fused logits are therefore affine-rescaled back onto the
# forward mean and standard deviation, so nothing downstream needs retuning.
#
# dim=1 is the source/parent axis of a (1, n_src, n_tgt) tensor, so every
# softmax and moment here is taken over candidate parents of a fixed child.
# --------------------------------------------------------------------------

_BIDIRECTIONAL_ANCHOR = """            )  # (1, n_src, n_tgt)

            raw = edge_logits_pair[0]"""

_BIDIRECTIONAL_PATCHED = '''            )  # (1, n_src, n_tgt)

            _bidir_w = float(os.environ.get("BIOHUB_BIDIRECTIONAL_WEIGHT", "0") or 0)
            if _bidir_w > 0.0:
                # Second opinion: the same model, source and target swapped.
                _rev_native = model.predict_edges(
                    unet_feat_tgt, unet_feat_src,
                    p_coords_tgt * ds_arr_t, p_coords_src * ds_arr_t,
                    p_pos_tgt, p_pos_src,
                    p_mask_tgt, p_mask_src,
                )  # (1, n_tgt, n_src)
                _rev = _rev_native.transpose(1, 2)  # -> (1, n_src, n_tgt)

                # Put the reverse pass on the forward pass's scale before mixing.
                _f_c = edge_logits_pair.mean(dim=1, keepdim=True)
                _f_s = edge_logits_pair.float().std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
                _r_c = _rev.mean(dim=1, keepdim=True)
                _r_s = _rev.float().std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
                _rev_aligned = (_rev - _r_c) * (_f_s / _r_s).clamp(0.5, 2.0) + _f_c

                # Weighted harmonic mean over parents: dominated by the lower of
                # the two, so both directions have to agree.
                _f_p = torch.softmax(edge_logits_pair.float(), dim=1).clamp_min(1e-8)
                _r_p = torch.softmax(_rev_aligned.float(), dim=1).clamp_min(1e-8)
                _h_p = 1.0 / ((1.0 - _bidir_w) / _f_p + _bidir_w / _r_p)
                _h_p = _h_p / _h_p.sum(dim=1, keepdim=True).clamp_min(1e-8)

                # Back onto the forward logit scale so cfg.threshold and the ILP
                # weights keep meaning what they meant.
                _h_l = torch.log(_h_p.clamp_min(1e-8))
                _h_c = _h_l.mean(dim=1, keepdim=True)
                _h_s = _h_l.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
                edge_logits_pair = (
                    (_h_l - _h_c) * (_f_s / _h_s).clamp(0.5, 2.0) + _f_c
                ).to(edge_logits_pair.dtype)

            raw = edge_logits_pair[0]'''


# --------------------------------------------------------------------------
# Dual-seed logit blend.
#
# Vendored from the public notebook that measured it on the leaderboard rather
# than reimplemented -- see `_provenance` in dual_seed_patches.json. It runs a
# second, independently-seeded checkpoint over the same volumes and blends both
# the detection logits (weight 0.475) and the edge logits (0.15, under a
# `low_margin_consensus` rule that only defers to the second opinion where the
# first is unsure).
#
# Two things make it safe to apply unconditionally, which is what our patch
# discipline requires:
#   * `secondary_model` is None unless BIOHUB_SECONDARY_WEIGHTS names a file,
#     and every secondary code path is behind `if secondary_model is not None`;
#   * the blend weights default to 0 and BIOHUB_DUAL_SEED_EDGE_THRESHOLD
#     defaults to cfg.threshold, so an ungated run is byte-identical baseline.
#
# The anchors assume our 8-view D4 TTA patch has already been applied -- one of
# them matches on `det_logits[f] / _nv`, which does not exist before it.
# --------------------------------------------------------------------------

def _load_dual_seed() -> dict:
    if not DUAL_SEED_JSON.exists():
        raise SystemExit(
            f"{DUAL_SEED_JSON.name} is missing -- it carries the dual-seed "
            "replacements and their provenance, and the mechanism cannot be "
            "rebuilt without it"
        )
    return json.loads(DUAL_SEED_JSON.read_text(encoding="utf-8"))


_DUAL_SEED = _load_dual_seed()


# --------------------------------------------------------------------------
# Top-K association sidecar.
#
# The transformer scores every (t, t+1) node pair, then `cfg.threshold = 0.5`
# throws almost all of it away. Because the activation is `softmax(dim=0)` --
# a distribution over candidate *parents* for each child -- at most one parent
# per target can clear 0.5. So the candidate graph handed to the ILP is already
# in-degree <= 1, and the ILP can only delete edges, never re-assign one. Every
# second- and third-best parent dies inside the predictor and never reaches the
# notebook.
#
# That is the information `motion_relink_edges` was missing: measured
# 2026-08-26, its Hungarian scores every alternative pairing at prob = 0.0 by
# construction, because `learned_edge_probs` only contains pairs the ILP
# already picked. Step 1 (`fill`) recovered +0.0246 tier A just by not throwing
# the chosen edges away; this patch supplies the *rejected* ones so the
# assignment can overrule a bad first choice on evidence instead of geometry.
#
# Written as a sidecar parquet rather than into the .geff on purpose: the graph
# schema is load-bearing for the submission writer, the replay staging cell and
# three test suites. None of them need to know this file exists.
#
# Anchored after the `probs = ...` block, so when `bidirectional` is also on the
# sidecar records the *fused* probabilities -- the ones actually used.
# --------------------------------------------------------------------------

_ASSOC_INIT_ANCHOR = "    all_edges: list[tuple[int, int, float, float]] = []"

_ASSOC_INIT_PATCHED = '''    all_edges: list[tuple[int, int, float, float]] = []
    _assoc_rows: list[tuple[int, int, float]] = []'''

_ASSOC_CAPTURE_ANCHOR = """            candidates = sorted(
                [
                    (probs[i, j], i, j)
                    for i in range(n_src)
                    for j in range(n_tgt)
                    if probs[i, j] > cfg.threshold
                ],
                reverse=True,
            )"""

_ASSOC_CAPTURE_PATCHED = '''            _topk = int(os.environ.get("BIOHUB_ASSOC_TOPK", "0") or 0)
            if _topk > 0 and n_src > 0 and n_tgt > 0:
                # probs is softmax over dim=0, so column j is the distribution
                # over candidate parents of target j. Take the K best parents
                # per target -- the axis the 0.5 cutoff collapses to one.
                _k = min(_topk, n_src)
                _part = np.argpartition(-probs, _k - 1, axis=0)[:_k]
                for _j in range(n_tgt):
                    _gj = int(idx_tgt[_j])
                    for _ii in _part[:, _j]:
                        _i = int(_ii)
                        _assoc_rows.append(
                            (int(idx_src[_i]), _gj, float(probs[_i, _j]))
                        )

            candidates = sorted(
                [
                    (probs[i, j], i, j)
                    for i in range(n_src)
                    for j in range(n_tgt)
                    if probs[i, j] > cfg.threshold
                ],
                reverse=True,
            )'''

# predict_video returns (coords, all_edges) and the caller unpacks exactly two
# values, so the rows are stashed on the module rather than widening the
# signature -- that would break the call site for every unpatched variant too.
_ASSOC_RETURN_ANCHOR = "    return coords, all_edges"

_ASSOC_RETURN_PATCHED = '''    globals()["_ASSOC_ROWS"] = _assoc_rows
    return coords, all_edges'''

_ASSOC_WRITE_ANCHOR = '        save_graph(graph, output_dir / f"{name}.geff")'

_ASSOC_WRITE_PATCHED = '''        save_graph(graph, output_dir / f"{name}.geff")
        _assoc_rows_out = globals().get("_ASSOC_ROWS") or []
        if _assoc_rows_out:
            # Written next to the .geff deliberately, with no directory knob.
            # build_cache_notebook derives its env-only gate list from PATCHES
            # and force-sets every gate to "0" for variants that do not enable
            # it -- and "0" is a truthy string, so a BIOHUB_ASSOC_DIR override
            # would silently land every sidecar in a directory named "0".
            _assoc_path = output_dir / f"{name}.assoc.parquet"
            pl.DataFrame({
                "source_id": [int(r[0]) for r in _assoc_rows_out],
                "target_id": [int(r[1]) for r in _assoc_rows_out],
                "prob": [float(r[2]) for r in _assoc_rows_out],
            }).write_parquet(_assoc_path)
            print(
                f"  assoc sidecar: {len(_assoc_rows_out):,} rows -> {_assoc_path}",
                flush=True,
            )
            # Cleared so the next video cannot inherit this one's rows if the
            # capture is somehow skipped for it.
            globals()["_ASSOC_ROWS"] = []'''


PATCHES: dict[str, dict] = {
    "assoc_topk": {
        "replacements": [
            {"old": _ASSOC_INIT_ANCHOR, "new": _ASSOC_INIT_PATCHED},
            {"old": _ASSOC_CAPTURE_ANCHOR, "new": _ASSOC_CAPTURE_PATCHED},
            {"old": _ASSOC_RETURN_ANCHOR, "new": _ASSOC_RETURN_PATCHED},
            {"old": _ASSOC_WRITE_ANCHOR, "new": _ASSOC_WRITE_PATCHED},
        ],
        "env": "BIOHUB_ASSOC_TOPK",
        "off": "0",
        "note": "top-K candidate parents per target, written as a sidecar parquet",
        # Anchors sit after the `probs = ...` block that bidirectional/dual_seed
        # rewrite, so this composes with either.
        "conflicts": [],
    },
    "bidirectional": {
        "replacements": [
            {"old": _BIDIRECTIONAL_ANCHOR, "new": _BIDIRECTIONAL_PATCHED},
        ],
        "env": "BIOHUB_BIDIRECTIONAL_WEIGHT",
        "off": "0",
        "note": "harmonic forward/reverse edge fusion, rescaled to the forward logit scale",
        # Both mechanisms rewrite the block around `edge_logits_pair =
        # model.predict_edges(...)`, so whichever lands first destroys the
        # other's anchor. Declared rather than discovered: applying both raises
        # at the patch cell, which is safe but costs a GPU session to find out.
        "conflicts": ["dual_seed"],
    },
    "dual_seed": {
        "replacements": _DUAL_SEED["replacements"],
        "setup": _DUAL_SEED["setup"],
        "env": "BIOHUB_SECONDARY_WEIGHTS",
        "off": "",
        "note": "second independently-seeded checkpoint, detection + edge logit blend",
        # Every other environment name this mechanism reads. `env` above is the
        # runtime gate the patched script tests; these are the knobs a variant
        # sets in cell 4. They are declared here so ENV_ONLY_KNOBS can follow the
        # patch definition rather than being maintained by hand -- a knob missing
        # from that set is rejected at build time as naming no constant.
        "extra_env": [
            "BIOHUB_SECONDARY_ENABLE",
            "BIOHUB_SECONDARY_EDGE_WEIGHT",
            "BIOHUB_SECONDARY_DETECTION_WEIGHT",
            "BIOHUB_SECONDARY_LINK_MODE",
            "BIOHUB_SECONDARY_MIX_TEMPERATURE",
            "BIOHUB_SECONDARY_LOW_MARGIN_MAX",
            "BIOHUB_DUAL_SEED_EDGE_THRESHOLD",
        ],
        "conflicts": ["bidirectional"],
    },
}


def patch_knobs(name: str) -> set[str]:
    """Every BIOHUB_* name that selects or configures one mechanism."""
    patch = PATCHES[name]
    return {patch["env"], *patch.get("extra_env", ())}


def patches_for(overrides: dict) -> list[str]:
    """The patches a variant needs, given its cell-4 overrides.

    Patches used to be applied unconditionally so that a baseline run and a
    variant run executed byte-identical code. That stopped being possible once
    two mechanisms wanted the same anchor, so selection is now explicit -- and
    conflicting patches are rejected rather than silently ordered.
    """
    wanted = {f"BIOHUB_{key}" for key in overrides}
    selected = [name for name in PATCHES if patch_knobs(name) & wanted]
    for name in selected:
        clash = [other for other in PATCHES[name].get("conflicts", ()) if other in selected]
        if clash:
            raise SystemExit(
                f"patches {name!r} and {clash!r} rewrite the same region of "
                "predict_unet_transformer.py and cannot both be applied. A "
                "variant has to pick one mechanism."
            )
    return selected


PATCH_CELL = '''
# ==========================================================================
# Inference patches.
#
# The support pack is read-only, so mechanisms are added by rewriting
# predict_unet_transformer.py before shelling out to it. Each patch is applied
# unconditionally and gated at *runtime* by an environment variable that
# defaults to off, so a baseline run and a variant run execute byte-identical
# code and differ only in one os.environ read.
#
# A patch that does not apply is a hard error. Silently falling back to
# unpatched behaviour would produce a baseline-shaped result under a label
# claiming otherwise.
# ==========================================================================
_patch_path = REPO_DIR / "scripts" / "predict_unet_transformer.py"
_patch_src = _patch_path.read_text()

_PREDICT_PATCHES = json.loads(r"""__PATCHES_JSON__""")

for _patch in _PREDICT_PATCHES:
    _applied = _present = 0
    for _rep in _patch["replacements"]:
        _found = _patch_src.count(_rep["old"])
        if _found == 1:
            _patch_src = _patch_src.replace(_rep["old"], _rep["new"], 1)
            _applied += 1
        elif _rep["new"] in _patch_src:
            _present += 1
        else:
            raise RuntimeError(
                f"patch '{_patch['name']}' replacement {_applied + _present + 1} "
                f"expected exactly one anchor match, found {_found}. The support "
                "pack's predict script has changed shape -- re-derive the anchor "
                "rather than letting this run produce an unpatched result."
            )
    print(
        f"patch applied: {_patch['name']:<16} "
        f"{_applied} replacement(s)"
        + (f", {_present} already present" if _present else "")
        + f" ({_patch['note']})"
    )

compile(_patch_src, str(_patch_path), "exec")
_patch_path.write_text(_patch_src)

for _patch in _PREDICT_PATCHES:
    _state = os.environ.get(_patch["env"], _patch["off"])
    _on = _state not in ("", _patch["off"])
    print(f"  {_patch['env']:<34} = {_state or '(unset)':<24} {'ON' if _on else 'off'}")

__DUAL_SEED_SETUP__
'''


_SETUP_GATE = "BIOHUB_SECONDARY_ENABLE"


def render_dual_seed_setup() -> str:
    """The secondary-checkpoint resolver, gated so a baseline run never sees it.

    Two deliberate departures from the vendored text, both asserted rather than
    assumed:

    * it is wrapped in a `BIOHUB_SECONDARY_ENABLE` check, because the resolver
      raises `FileNotFoundError` when the seed dataset is not attached -- which
      is exactly what a baseline run looks like;
    * its hardcoded blend parameters become `setdefault`, so the numbers live in
      cell 4 with every other knob and the vendored values remain the fallback.
      `BIOHUB_SECONDARY_WEIGHTS` stays a hard assignment: that one is a
      discovered path, not a tuning choice.
    """
    setup = PATCHES["dual_seed"]["setup"]

    converted = 0
    for key, value in (
        ("BIOHUB_SECONDARY_EDGE_WEIGHT", "0.15"),
        ("BIOHUB_SECONDARY_DETECTION_WEIGHT", "0.475"),
        ("BIOHUB_SECONDARY_LINK_MODE", "low_margin_consensus"),
        ("BIOHUB_SECONDARY_MIX_TEMPERATURE", "1"),
        ("BIOHUB_SECONDARY_LOW_MARGIN_MAX", "0.35"),
        ("BIOHUB_DUAL_SEED_EDGE_THRESHOLD", "0.48"),
    ):
        old = f'os.environ["{key}"] = "{value}"'
        if old not in setup:
            raise SystemExit(
                f"dual-seed setup no longer assigns {key} as expected; the "
                "vendored block changed shape and the parameter would silently "
                "stop being overridable from cell 4"
            )
        setup = setup.replace(old, f'os.environ.setdefault("{key}", "{value}")')
        converted += 1
    if converted != 6:
        raise SystemExit(f"expected to convert 6 parameters, converted {converted}")

    body = "\n".join(
        ("    " + line) if line.strip() else line for line in setup.splitlines()
    )
    return (
        f'\nif os.environ.get("{_SETUP_GATE}", "0") != "0":\n'
        f"{body}\n"
        'else:\n'
        '    print("dual seed: disabled (BIOHUB_SECONDARY_ENABLE unset)")\n'
    )


def render_patch_cell(names: list[str] | None = None) -> str:
    """Notebook source that applies the named patches (default: all)."""
    selected = list(PATCHES) if names is None else list(names)
    unknown = [n for n in selected if n not in PATCHES]
    if unknown:
        raise SystemExit(f"unknown predict patches {unknown}; available: {sorted(PATCHES)}")
    for name in selected:
        clash = [other for other in PATCHES[name].get("conflicts", ()) if other in selected]
        if clash:
            raise SystemExit(
                f"cannot render {name!r} together with {clash!r}: they rewrite the "
                "same region of predict_unet_transformer.py, so the second anchor "
                "would not match"
            )

    payload = json.dumps(
        [
            {
                "name": n,
                "replacements": PATCHES[n]["replacements"],
                "env": PATCHES[n]["env"],
                "off": PATCHES[n]["off"],
                "note": PATCHES[n]["note"],
            }
            for n in selected
        ],
        indent=1,
    )
    if '"""' in payload:
        raise SystemExit('patch payload would break the r"""...""" literal it sits in')

    out = PATCH_CELL.replace("__PATCHES_JSON__", payload)
    out = out.replace(
        "__DUAL_SEED_SETUP__",
        render_dual_seed_setup() if "dual_seed" in selected else "",
    )
    for token in ("__PATCHES_JSON__", "__DUAL_SEED_SETUP__"):
        if token in out:
            raise SystemExit(f"unsubstituted {token}")
    try:
        compile(out, "<patch-cell>", "exec")
    except SyntaxError as exc:
        raise SystemExit(f"generated patch cell does not compile: {exc}") from exc
    return out


if __name__ == "__main__":
    for name, patch in PATCHES.items():
        print(f"{name}: {patch['note']}")
        print(f"    gate {patch['env']} (off = {patch['off']!r})")
        for i, rep in enumerate(patch["replacements"], 1):
            print(f"    [{i}] anchor {len(rep['old'])} chars -> {len(rep['new'])} chars")
    print(f"\npatch cell renders to {len(render_patch_cell().splitlines())} lines")
