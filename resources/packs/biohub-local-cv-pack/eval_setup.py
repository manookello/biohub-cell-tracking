import json, os, shutil
from pathlib import Path

SLUG = "biohub-cell-tracking-during-development"
roots = [Path(f"/kaggle/input/competitions/{SLUG}"), Path(f"/kaggle/input/{SLUG}")]
root = next((p for p in roots if (p / "train").is_dir()), None)
if root is None:
    for dp, dn, _ in os.walk("/kaggle/input"):
        if "train" in dn and "test" in dn:
            root = Path(dp); break
if root is None:
    raise RuntimeError("competition root not found")
train = root / "train"
deny = {"44b6_0113de3b", "44b6_0b24845f", "6bba_05b6850b", "6bba_05db0fb1"}
eval_dir = Path("/kaggle/working/fork_eval_195")
eval_dir.mkdir(exist_ok=True)
names = sorted(p.stem for p in train.glob("*.zarr") if p.stem not in deny)
if len(names) != 195:
    raise RuntimeError(f"expected 195 clean volumes, found {len(names)}")
for name in names:
    dst = eval_dir / f"{name}.zarr"
    if not dst.exists():
        dst.symlink_to(train / f"{name}.zarr", target_is_directory=True)
os.environ["BIOHUB_TEST_DIR"] = str(eval_dir)
print("FORK_EVAL_ROOT", root)
print("FORK_EVAL_DIR", eval_dir, "N", len(names))
print("PUBLIC_TWINS_EXCLUDED_FROM_EVAL", sorted(deny))
