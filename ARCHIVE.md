# Archive

The competition ended in October 2026 and the local workspace was deleted on 2026-10-08.
Everything in it is either in this git repo or attached to the GitHub Release
[`competition-archive`](https://github.com/manookello/biohub-cell-tracking/releases/tag/competition-archive).
Only `__pycache__/` bytecode was dropped.

## What is in the release, not in git

| Asset | Contents | Why not in git |
|---|---|---|
| `archive.zip` | Biohub Tracking Support Pack V1 (`repo/`, weights, `source_scripts/`, offline wheels) | 333 MB, over GitHub's 100 MB file limit |
| `dumps-headtrain_v3.zip` | `kaggle_out/headtrain_v3/**/*.npz` | bulk feature dumps |
| `dumps-cap2_a.zip` | `kaggle_out/cap2_a/**/*.{npz,gz}` + `kaggle_out/cap2_a/cap2/cache/` | bulk feature dumps |
| `dumps-cap2_b.zip` | `kaggle_out/cap2_b/**/*.{npz,gz}` + `kaggle_out/cap2_b/cap2/cache/` | bulk feature dumps |
| `dumps-coordcap.zip` | `kaggle_out/coordcap_44b6x/**/*.npz`, `kaggle_out/coordcap_6bba/**/*.npz` | bulk feature dumps |
| `checkpoints.zip` | every `kaggle_out/**/*.pth` — secondary-seed weights and the fine-tuned U-Nets (`unetft*/`) | `*.pth` is gitignored |
| `public-and-cache.zip` | `public/` (pulled public kernels) and `cache/` | gitignored |
| `MANIFEST.sha256` | SHA-256 of every file in the zips, by repo-relative path | — |

The unrelated `archive1.zip` (screenshots from other projects) was moved to
`D:\Downloads Archive\`, not archived here.

## Restore

Every zip stores repo-relative paths, so extracting at the repo root puts files back where they were:

```powershell
git clone https://github.com/manookello/biohub-cell-tracking.git
cd biohub-cell-tracking
gh release download competition-archive
Get-ChildItem dumps-*.zip, checkpoints.zip, public-and-cache.zip | ForEach-Object { tar -xf $_.FullName }
```
