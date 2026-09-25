# External 3D+time nuclear-tracking training data for the Biohub Cell Tracking competition (as of 2026-09-25)

Scope: candidate external datasets (content, labels, access, licence) and a verdict on (1) permitted, (2) overlap risk with the private third embryo, (3) similarity to competition imaging. Directory listings and small metadata files (.zattrs/.zarray/.json, <2 MB GT zips) were read directly; no image data was downloaded. Kaggle forum threads were read through the Kaggle API (`forums_topic_show`) on 2026-09-25.

**Headline findings, 2026-09-25**
1. **The public Ultrack `zebrafish_embryo.ome.zarr` has exactly the competition voxel size** (1.625 / 0.40625 / 0.40625 µm), an internal name of `2024_03_22_dorado/stabilized.zarr`, and 522 frames × 505 × 2217 × 2170. It is not Zebrahub, so the host's Zebrahub permission does not clearly cover it. No host has said whether it is one of the competition embryos. It has **no tracks**.
2. **The competition microscope is multi-view SiMView-type with fused views, not DaXi** (host Bragantini, thread 724582). Zebrahub's *multi-view* OpenSiMView films ZMNS001/ZMNS002 may therefore be closer to the competition imaging than the DaXi ZSNS films the team uses now. They have no public track files.
3. **Janelia/linajea (BSD-3, downloadable now)** gives *manual* lineages with divisions for three embryos. One of them is a zebrafish SiMView recording. Counts from the GT files: zebrafish 28.5k nodes / 70 divisions plus 111 full-frame division points; mouse 37k nodes / 148 divisions plus 276 short division tracks plus 438 full-frame division points; Drosophila 75.7k nodes / 299 divisions plus 126 full-frame divisions. This is the largest pool of *manual* division labels available, several times the competition's 151.
4. **Cell Tracking Challenge (CTC) data is not freely licensed.** Its terms require explicit organiser permission for non-CTC use and forbid cloning. One participant got email permission and posted it (thread 729057).

---

## Q1. What does Zebrahub publish beyond ZSNS001–005? Are there manually proofread tracks or division annotations?

### Takeaway
Zebrahub imaging contains 7 single-objective (DaXi) films, 2 multi-view (OpenSiMView) films with 2 channels, a photo-manipulation set, and a `tracks_benchmark/` folder of Ultrack tracks in inTRACKtive format. Every public track file is automatic Ultrack output. The manually reviewed DaXi lineages from the Ultrack paper do not appear anywhere in the public listings. A participant asked for them in thread 741386 and got no host answer.

### Cited Findings
- `zebrahub/` has two top folders, `imaging/` and `sequencing/`. `imaging/` has `single-objective/` and `multi-view/`. — [Zebrahub root listing](https://public.czbiohub.org/royerlab/zebrahub/), [imaging listing](https://public.czbiohub.org/royerlab/zebrahub/imaging/)
- `single-objective/` contains ZSNS001, ZSNS001_tail, ZSNS002, ZSNS003, ZSNS004 and ZSNS005 `.ome.zarr`. It also has track CSVs for all of these except ZSNS002, with sizes 849 MiB (ZSNS001), 464 MiB (tail), 199 MiB (003), 360 MiB (004) and 326 MiB (005). A `tracks_benchmark/` directory is present too. — [single-objective listing](https://public.czbiohub.org/royerlab/zebrahub/imaging/single-objective/)
- `tracks_benchmark/` contents:
  - `2024_03_14_daxi_tracks.zarr/`, with subgroups `points/`, `points_to_tracks/`, `tracks_to_points/` and `tracks_to_tracks/`
  - `tracks_int8_20230719.zarr/` plus a 121 MiB `.zip` of it
  - `ZSNS001_edges.zarr/`, `ZSNS001_nodes.zarr/` and `ZSNS001_tracks.zarr/`

  The `points` array is float32 with shape (600, 48264), i.e. 600 frames × up to 16,088 xyz points. `ZSNS001_nodes` is (791, 106350), i.e. 791 frames × up to 35,450 points. — [tracks_benchmark listing](https://public.czbiohub.org/royerlab/zebrahub/imaging/single-objective/tracks_benchmark/), [daxi_tracks listing](https://public.czbiohub.org/royerlab/zebrahub/imaging/single-objective/tracks_benchmark/2024_03_14_daxi_tracks.zarr/), `.zarray` files fetched from the same paths
- `multi-view/` contains `ZMNS001.ome.zarr`, `ZMNS002.ome.zarr` (both directories last modified 2026-04-27), the JSONs `ZMNS001/002.json`, and `photo-manipulation/`. The last holds `ZMPM001_green`, `ZMPM001_red` and `ZMPM002` `.ome.zarr`. None of these has a track CSV. — [multi-view listing](https://public.czbiohub.org/royerlab/zebrahub/imaging/multi-view/)
- ZMNS001: shape T×C×Z×Y×X = 270×2×396×1624×1552. ZMNS002: 225×2×408×1596×1824. Level-0 voxel is 1.97 / 0.485 / 0.485 µm. The channels are `h2afva` (nuclear) and `mezzo`. — `ZMNS00x.ome.zarr/.zattrs` and `0/.zarray` under [multi-view](https://public.czbiohub.org/royerlab/zebrahub/imaging/multi-view/)
- DaXi films: level-0 voxel is 1.24 / 0.439 / 0.439 µm (ZSNS002/003 neuroglancer JSON). — [ZSNS003.json](https://public.czbiohub.org/royerlab/zebrahub/imaging/single-objective/ZSNS003.json)
- The Zebrahub imaging page lists ZMNS001/002 as taken on the "OpenSiMView light-sheet microscope" and ZSNS001–005 as taken on the "DaXi light-sheet microscope". It says tracking/lineage data is available for all of them but gives no curation status and no licence. — [Zebrahub imaging page](https://zebrahub.sf.czbiohub.org/imaging)
- The Ultrack paper evaluated the DaXi films by manual review. The authors "manually evaluated time-lapses until the first tracking mistake, recording the duration of error-free tracks", with stratified sampling of about 140 lineages per embryo across n=3 embryos. Its data availability statement points only to `public.czbiohub.org/royerlab/ultrack` and to `zebrahub/imaging/single-objective`. — [Ultrack bioRxiv](https://www.biorxiv.org/content/10.1101/2024.09.02.610652v1.full)
- The Ultrack paper also describes a dual-channel zebrafish validation set: ubiquitous H2B-mNeonGreen plus sparse H2B-mCherry, with "152 annotated tracklets spanning from 85 to 521 frames", manually curated. — [Ultrack bioRxiv](https://www.biorxiv.org/content/10.1101/2024.09.02.610652v1.full)
- A participant asked the hosts: "Can I download the curated tracks and reviewed DaXi lineages from Figs. 4–5 of the Ultrack paper? Are they in tracks_benchmark…? If they aren't public yet, could they be shared with everyone?" No host reply had appeared by 2026-09-25. — [Kaggle thread 741386](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/741386)
- The team's own analysis found ZSNS001 main tracks over-divided (1 fork per 34 nodes), while ZSNS001_tail and ZSNS003–005 show 1 fork per 140–256 nodes. — internal memory note `biohub-zebrahub-external-data.md` (team kernel `biohub-forkgeom`, 2026-09-15)

### Inferences
- The subgroup names in `2024_03_14_daxi_tracks.zarr` (`points`, `points_to_tracks`, `tracks_to_points`, `tracks_to_tracks`) look like the inTRACKtive viewer's zarr export. If so, `tracks_benchmark/` is a visualisation or loading benchmark of Ultrack tracks, not curated ground truth. Its 600-frame shape matches ZSNS004/005 (600 frames).
- No public Zebrahub file carries manual division annotations. Division labels from Zebrahub are Ultrack forks, and their quality varies by film (ZSNS001 main is unusable).
- ZMNS001/002 come from an OpenSiMView (multi-view) microscope, and the host says the competition microscope is a SiMView-design multi-view with fused views (see Q5). By optics these two films are probably the closest imaging match in Zebrahub. They lack public tracks, so their only use is as images: self-supervised training, pseudo-labels from our own tracker, or intensity and noise augmentation.

### Gaps
- Whether ZMNS001/002 tracks exist anywhere public. The Zebrahub page says "tracking data available", but no CSV is in the listing; they may be viewable only in the neuroglancer or inTRACKtive viewer.
- The frame interval of the Zebrahub films and of the competition data was not confirmed. Thread 741386 asked "What's the time between competition frames?" and had no host answer.
- What `tracks_int8_20230719.zarr` contains was not inspected.

---

## Q2. Virtual Embryo Zoo: what is it, what are its labels, where do they come from, and does it risk overlap with the test embryo?

### Takeaway
The Virtual Embryo Zoo (embryozoo.org) is a Royer-lab viewer built on inTRACKtive. It holds six organisms' tracking results in inTRACKtive zarr format. The zebrafish entry is Zebrahub data (Lange et al.) tracked by Ultrack. The other entries are published external datasets (Amat 2014 Drosophila, McDole 2018 mouse, Guignard 2020 ascidian, Moyle 2021 C. elegans, Tribolium). The Zoo therefore adds no new zebrafish labels beyond Zebrahub, and its tracks are automatic.

### Cited Findings
- Listed datasets:
  - *Danio rerio*: Lange, "in press (2024)", i.e. Zebrahub
  - *Drosophila*: Amat, Nat Methods 2014
  - *Mus musculus*: McDole, Cell 2018
  - *Phallusia mammillata*: Guignard, Science 2020
  - *C. elegans*: Moyle, Nature 2021
  - *Tribolium*: Akanksha Jain

  — [Virtual Embryo Zoo](https://virtual-embryo-zoo.sf.czbiohub.org/) (embryozoo.org redirects here)
- "The datasets are either sourced from the original authors or tracked by us using the Ultrack algorithm… All data has been converted and normalized to a common format compatible with inTRACKtive and napari." Also: "J.B. performed tracking of the Tribolium and Zebrafish data using Ultrack." — [inTRACKtive bioRxiv](https://www.biorxiv.org/content/10.1101/2024.10.18.618998v1.full)
- Users can "download the complete tracking data, which can be easily imported into napari and Python". — [Biohub news, via search](https://biohub.org/life-science/dynamic-duo-powerful-tools-show-cells-in-action/)
- A participant claims that Zebrahub imaging, Ultrack and Virtual Embryo Zoo exports are "dense track … by ultrack" and that "we do have unlimited external data". — [Kaggle thread 739731](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/739731) (via internal memory note; participant opinion, not host)

### Inferences
- **Overlap risk: low for the zebrafish entry.** It is Zebrahub, and the host said "no overlap with the test set" for Zebrahub (thread 734330). The non-zebrafish entries are different species, so overlap is impossible.
- **Permission.** The zebrafish entry falls under the host's Zebrahub permission. The Drosophila and mouse entries are the same recordings as the linajea/Janelia sets (Q4). The linajea versions are better labelled (manual) and carry an explicit BSD-3 licence, so they are the ones to use.
- The Zoo's tracks are points plus lineage in a viewer format, not images. For training a detector you would still need the raw images from the original sources.

### Gaps
- No licence text appears on the Virtual Embryo Zoo page, and I found no host statement specifically about it.
- Per-dataset cell and frame counts (Table 1 of the inTRACKtive paper) were not retrievable.
- Which Zebrahub film the Zoo's zebrafish entry uses (ZSNS001 or another) is not stated in the retrieved text.

---

## Q3. Cell Tracking Challenge 3D nuclear datasets: ground-truth density, silver truth, licence, and similarity

### Takeaway
The relevant CTC 3D sets are Fluo-N3DH-CE (C. elegans, all nuclei tracked up to about 350 cells, many divisions), Fluo-N3DL-DRO, TRIC and TRIF (light-sheet, but tracking GT only for subsets) and Fluo-N3DH-CHO. The licence is the problem: the CTC conditions require explicit organiser permission for any non-CTC scientific use and forbid "cloning", and commercial use also needs the data providers' consent. One participant obtained email permission and posted it publicly. Imaging similarity to the competition is low for CE (confocal, 1 µm z, 0.09 µm xy) and moderate for DRO and TRIF (light-sheet).

### Cited Findings
- Dataset parameters:
  - Fluo-N3DH-CE: C. elegans embryo, Zeiss LSM 510 Meta (confocal), voxel 0.09 × 0.09 × 1.0 µm, 1 min step.
  - Fluo-N3DH-CHO: voxel 0.202 × 0.202 × 1.0 µm, 9.5 min step, silver reference segmentation available.
  - Fluo-N3DL-DRO: Drosophila embryo, SIMView light-sheet, 0.406 × 0.406 × 2.03 µm, 30 s step. "Only developing nervous system cells are evaluated."
  - Fluo-N3DL-TRIC: Tribolium, cartographic projection, so voxel size is NA.
  - Fluo-N3DL-TRIF: Tribolium, Zeiss Lightsheet Z.1, 0.38 µm isotropic, 1.5 min step, multi-view. Evaluation is restricted to blastoderm cells.

  — [CTC 3D datasets page](https://celltrackingchallenge.net/3d-datasets/)
- Fluo-N3DH-CE has "four 3d+time anisotropic confocal recordings until the 350 cell stage; 2 public ones for training… and all tracks are annotated". — [Malin-Mayor et al., C. elegans linajea arXiv 2208.11467](https://arxiv.org/pdf/2208.11467)
- CE has ground-truth tracks plus silver-standard segmentation made by consensus of top CTC algorithms. — [Ultrametric-contours arXiv 2308.04526](https://arxiv.org/html/2308.04526)
- The CTC conditions of use, verbatim:
  - (2) "Any CTC-related use… does not require explicit consent".
  - (3) "Any public non-CTC-related, scientific use of our datasets requires explicit permission from the challenge organizers."
  - (4) "Any commercial use… requires explicit permission from the challenge organizers and the data providers".
  - (5) "Cloning of our datasets or their parts, including reference annotations, is strictly forbidden."

  The page mentions no Creative Commons licence. — [CTC datasets page](https://celltrackingchallenge.net/datasets/)
- Conflicting claim: a search-engine summary described CTC datasets as "licensed under the Creative Commons license CC-BY". That summary was attributed to a Caltech library record of the CTC 10-year paper and is not supported by the CTC datasets page itself. — [Caltech record](https://authors.library.caltech.edu/records/wve5d-2gn32); contradicted by [CTC datasets page](https://celltrackingchallenge.net/datasets/)
- Participant Mikhail Kotyushev (2026-07-25): "I e-mailed the challenge organizers and they permitted the usage of the datasets, given the proper citation is included in the solution description. So I share the link here". — [Kaggle thread 729057](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/729057)
- HOCT (Bragantini, Theodoro, Royer; arXiv 2607.11754) is evaluated "on the Cell Tracking Challenge and a bacteria division benchmark". — [arXiv 2607.11754](https://arxiv.org/abs/2607.11754)
- The Ultrack paper trained a U-Net for CE on manually curated lineages plus silver-standard annotations. For Drosophila and Tribolium it used classical processing because no training data were available. — [Ultrack bioRxiv](https://www.biorxiv.org/content/10.1101/2024.09.02.610652v1.full)

### Inferences
- **Permission verdict: grey or risky.** Kaggle's external-data clause requires data that is "publicly available and equally accessible to all participants at no cost" (Q5). CTC data is free to download, but its terms need per-use permission. One participant's email permission, posted in the forum, probably makes it "equally accessible", but no host has confirmed this. Anyone relying on CTC should email the organisers too and keep the reply. The "commercial use" clause may matter if the prize requires licensing the winning solution; this is unverified.
- **Value for divisions.** CE is the only CTC 3D set with dense, all-cell lineage GT, and it contains hundreds of divisions per sequence up to the 350-cell stage. The domain gap is large: confocal, very fine xy, 1 µm z, and much larger nuclei relative to the field. It is useful mainly for a division classifier that works on geometric or graph features (like the team's division ranker), not for the image U-Net.
- **Overlap risk: none.** These are other species or other decade-old recordings.

### Gaps
- Exact per-sequence node and division counts for CE, DRO and TRIF GT were not retrieved.
- Whether CTC silver truth exists for DRO, TRIC or TRIF (beyond CE and CHO) was not confirmed.

---

## Q4. Other public light-sheet embryo tracking data with GT (TGMM/Amat, McDole, linajea, Ultrack, HOCT, ELEPHANT, Trackastra)

### Takeaway
**Janelia/linajea (Malin-Mayor et al. 2023) is the standout.** It has three light-sheet embryos (zebrafish 160328, mouse 140521, Drosophila 120828). Each has *manually* annotated, sparse but whole-lineage tracks, full-frame manual division annotations at several time points, trained networks and TGMM/linajea predictions. It is BSD-3 licensed and downloadable now; the GT zips are under 2 MB, the images are Dropbox tarballs, and mouse is also on IDR. The Ultrack public folder adds a zebrafish embryo at the competition's exact voxel size but no tracks, plus a manually curated zebrafish *neuromast* set, which is confocal and off-domain.

### Cited Findings

**linajea zebrafish (160328)**
- The source is Wan et al., Cell 2019, "Single-cell reconstruction of emerging population activity in an entire developing circuit".
- The zarr v3 image has two registered but unmerged camera views, resampled to isotropic from an originally 6:1 anisotropy, with a non-zero offset stored in the OME metadata.
- GT columns: `time z y x cell_id parent_id track_id`. `tracks_side_1/2.txt` are manual whole-lineage tracks. `full_frame_divisions.txt` holds manual division points, "as complete as possible", at t = 50, 100, …, 350.
- Licence BSD 3-Clause. Files: gt_tracks.zip 0.7 MB, predicted_tracks.zip 841 MB, trained_networks.zip 137 MB. The image is a Dropbox `160328_zebrafish_resampled.zarr.zip`.

— [figshare 24968724](https://janelia.figshare.com/articles/dataset/Zebrafish_data_for_whole-embryo_lineage_reconstruction_with_linajea/24968724) (metadata via [figshare API](https://api.figshare.com/v2/articles/24968724))

**linajea zebrafish: counted from the downloaded GT**
- `tracks_side_1`: 14,535 nodes, 22 roots, 35 divisions, t = 0–361, at most 51 annotated cells per frame.
- `tracks_side_2`: 13,996 nodes, 20 roots, 35 divisions.
- `discarded.txt`: 5,999 nodes, 18 divisions.
- `full_frame_divisions.txt`: 111 division points.

— counted from gt_tracks.zip in [figshare 24968724](https://api.figshare.com/v2/articles/24968724)

**linajea mouse (140521)**
- The source is McDole et al., Cell 2018. The images are also on IDR project 502 in .klb format.
- `tracks.txt` holds manual whole-lineage tracks. `division_tracks.txt` is "a different set of manually annotated tracks, where each track is around 5 frames long and centers around a division". `daughter_cells.txt` is its daughters-only subset. `full_frame_divisions.txt` covers t = 120, 240 and 360 as completely as possible.
- BSD-3. gt_tracks.zip is 0.9 MB.
- Counts: tracks.txt has 37,009 nodes, 93 roots and 148 divisions over t = 0–531. division_tracks.txt has 2,940 nodes and 276 divisions. full_frame_divisions has 438 division points.

— [figshare 24768798](https://janelia.figshare.com/articles/dataset/Mouse_data_for_whole-embryo_lineage_reconstruction_with_linajea/24768798), [IDR project 502](https://idr.openmicroscopy.org/webclient/?show=project-502); counts from the downloaded GT

**linajea Drosophila (120828)**
- The source is Amat et al., Nat Methods 2014 (TGMM paper). Manual whole-lineage tracks are split by embryo side. `full_frame_divisions.txt` covers every division at t = 150 and 300 and the adjacent frames.
- BSD-3.
- Counts: tracks.txt has 75,745 nodes, 209 roots and 299 divisions over t = 0–449, at most 313 annotated cells per frame. full_frame_divisions has 1,650 nodes and 126 divisions.

— [figshare 24937092](https://janelia.figshare.com/articles/dataset/Drosophila_data_for_whole-embryo_lineage_reconstruction_with_linajea/24937092); counts from the downloaded GT

**Kaggle question about 160328**
- A participant asked the hosts whether "the public Janelia/linajea zebrafish recording 160328 is independent of every competition training and hidden-test embryo and is permitted for external validation". No host answer by 2026-09-25. — [Kaggle thread 741386](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/741386)

**Ultrack public data folder**
- `zebrafish_embryo.ome.zarr` is described as "Dense nuclear labeled zebrafish embryo". `zebrafish_neuromast.ome.zarr` plus `zebrafish_neuromast_tracks.csv` are "Manually curated tracks". There is also `multi-color-cytoplasm-sparse-tracks.csv` (breast cancer cells, sparse manual) and A549 virtual staining. No tracks file is listed for `zebrafish_embryo`. — [Ultrack datasets page](https://public.czbiohub.org/royerlab/ultrack/)
- `zebrafish_embryo.ome.zarr` metadata:
  - level-0 scale is T, C, Z, Y, X = 1, 1, **1.625, 0.40625, 0.40625 µm**
  - OME name is `2024_03_22_dorado/stabilized.zarr`
  - shape is 522 × 1 × 505 × 2217 × 2170, uint16, zarr v2, blosc-zstd
  - chunks are (1, 1, 128, 2217, 2170), i.e. about 1.2 GB raw per chunk
  - 4 pyramid levels, to 13 / 3.25 / 3.25 µm

  — [`zebrafish_embryo.ome.zarr/.zattrs`](https://public.czbiohub.org/royerlab/ultrack/zebrafish_embryo.ome.zarr/.zattrs), [`0/.zarray`](https://public.czbiohub.org/royerlab/ultrack/zebrafish_embryo.ome.zarr/0/.zarray)
- Rank-1 participant Sergio Alvarez, 2026-09-15, not a host: "they are not the same embryos used in training, but they are very similar and the spacing is the same… it wouldn't make sense for it to be in the test set… As far as I know the hosts never shared how tracks were made… I think it's based on their methods (ultrack?/hoct?) + manual review". — [Kaggle thread 741386](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/741386)
- Neuromast set: 42 h spinning-disk confocal, 500 frames of 73 × 1024 × 1024, 71 cells manually corrected into reference lineages. The level-0 scale in the zarr is 0.25 / 0.075 / 0.075 µm. — [Ultrack bioRxiv](https://www.biorxiv.org/content/10.1101/2024.09.02.610652v1.full); [neuromast .zattrs](https://public.czbiohub.org/royerlab/ultrack/zebrafish_neuromast.ome.zarr/.zattrs)

**HOCT**
- The HOCT abstract mentions only CTC and a bacteria division benchmark. It adds no new embryo training data. — [arXiv 2607.11754](https://arxiv.org/abs/2607.11754)

**ELEPHANT (Sugawara et al., eLife 2022)**
- Parhyale regenerating-leg datasets from confocal or light-sheet microscopy, tracked with ELEPHANT. There are Zenodo demo and subsampled records, plus a 2025 eLife follow-up on long-term Parhyale leg imaging. — [ELEPHANT eLife](https://elifesciences.org/articles/69380), [Zenodo 14003185](https://zenodo.org/records/14003185), [eLife 107534](https://elifesciences.org/articles/107534)

**Synthetic data (thread 732103)**
- A participant published "18.5 GB of fully-labelled synthetic 3D microscopy — 165k labelled divisions" as a Kaggle dataset. Per the team's notes, the rank-1 participant (thread 739731) found synthetic volumes gave "no clear improvement". — [Kaggle thread 732103](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/732103); internal memory note

### Inferences
- **linajea zebrafish (160328) verdict**
  - *Permitted:* likely. It is public, free and BSD-3, which fits Kaggle's general external-data clause; there is no host confirmation (Q5).
  - *Overlap:* essentially nil. It is a 2016 Keller-lab recording, published 2019, of a zebrafish embryo spinal cord / neural tube.
  - *Similarity:* medium. SiMView light-sheet, the same design family the host names for the competition microscope, and zebrafish nuclei. But the stage and region likely differ, and the data is two unfused views resampled isotropic, so it must be resampled to 1.625/0.406 µm.
  - *Labels:* manual. About 70 lineage divisions plus 111 full-frame division points, which matches the competition's 151 divisions in scale. Sparse lineages mimic the competition's sparse GT.
- **linajea mouse and Drosophila verdict**
  - *Permitted:* likely, as above. *Overlap:* none.
  - *Similarity:* lower, since these are different species and nucleus sizes. Mouse is SiMView-type adaptive light-sheet; Drosophila is SiMView.
  - *Labels:* the largest manual division pool, with about 870 manual division events counted across the mouse and Drosophila files. That suits a division classifier or ranker trained on displacement and appearance features; it is weaker for a zebrafish-specific image model.
- **Ultrack `dorado` embryo verdict**
  - *Similarity:* the highest of any source. The voxel size is identical to the competition's, which strongly suggests the same microscope and pipeline. "stabilized" suggests registration or fusion, consistent with the host's "views fused" description.
  - *Permitted:* unclear. It sits under `royerlab/ultrack`, not Zebrahub, so the host's Zebrahub statement does not literally cover it. It is public, free and downloadable, so it meets Kaggle's generic clause.
  - *Overlap:* **untested and must be checked before use.** Sergio's "not the same embryos used in training" is a participant's statement, not the host's. Competition data came from single-embryo sessions (thread 724386, per team notes), with hashed IDs 44b6 and 6bba. A cheap check is to normalised-cross-correlate a few competition train crops against a downsampled `dorado` level-3 volume. A match with 44b6 or 6bba means only more unlabeled train-embryo data. No match does not rule out that it is the third (test) embryo.
  - *Labels:* none. Its use would be self-supervised or pseudo-label training, and pseudo-labelling a possible test embryo is ethically and rule-wise dubious.
- Zebrahub ZSNS films (DaXi single-objective, 1.24/0.439 µm) are therefore **not** the closest optical match. The competition microscope is SiMView-like multi-view (Q5). The ZSNS films remain the only zebrafish source with dense (Ultrack) tracks and explicit host permission.

### Gaps
- Stage, region, voxel size and frame interval of linajea 160328 after resampling: the offset and scale are in its OME metadata, which I did not download (it sits inside the Dropbox zip).
- TGMM/Amat 2014 and McDole 2018 original "manually curated" lineage sets beyond linajea's GT were not separately catalogued. Guignard 2020 (ASTEC ascidian, segmentation-based lineages) and Moyle 2021 were not investigated beyond the Virtual Embryo Zoo listing.
- Trackastra training data: I found no source listing its training corpus in this session.
- Shah et al. / Keller-lab zebrafish multi-view lineage datasets: not searched, for lack of tool budget.

---

## Q5. Competition rules on external data, and which sources give dense division labels

### Takeaway
The rules allow external data that is "publicly available and equally accessible to all participants at no cost" or that meets a reasonableness standard. Hosts explicitly cleared all Zebrahub resources and said Zebrahub does not overlap the test set. No host has answered about the Ultrack `dorado` embryo, about linajea 160328, or about hand-labelling. The only *manual* division labels in quantity are linajea's (about 70 zebrafish lineage divisions plus 111 full-frame points, and about 870 across mouse and Drosophila) and CTC CE, which is permission-gated. Every *dense* division source (Zebrahub Ultrack, Virtual Embryo Zoo) is automatic.

### Cited Findings
- Search-indexed summary of the rules page: external data may be used "provided that the External Data is either publicly available and equally accessible to all participants at no cost, or satisfies" the reasonableness criteria. Also "use of external data and models is acceptable unless specifically prohibited by the Host." — [Kaggle rules page](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/rules) (the page does not render for WebFetch; text via search snippet)
- Host Thibgolds (2026-08-13): "Yes you are free to use the data and all resources in Zebrahub for this competition! There is no overlap with the test set." — [Kaggle thread 734330](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/734330) (quote recorded in the team's memory, verified 2026-09-13)
- Host Jordão Bragantini (2026-07-13): "The microscope acquired multiple views of each volume, which were then fused… linearly scaled to match a reference view… the microscope is custom-built and based on this design [Tomer 2012, SiMView]". — [Kaggle thread 724582](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/724582)
- On hand-labelling external data (thread 737103):
  - Participant Joseph Adamski: the rules only mention "prohibiting hand-labeling the competition's validation and test records (section 3.4)".
  - Theo Viel: "Hand labeling data has usually been allowed in previous competition… unless the hosts state otherwise I think you can go ahead."
  - No host answer as of 2026-09-25.

  — [Kaggle thread 737103](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/737103)
- Section 2.8 of the rules requires winners to deliver training code. An open question (2026-09-25) asks whether third-party pretrained weights need redistributable training source; no answer yet. — [Kaggle thread 743146](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/743146)
- Thread 741386 (2026-09-14/17) asks the hosts about: the `dorado` embryo; linajea 160328; the reviewed DaXi lineages; the frame interval; and "how were the annotations made". No host replies are recorded. — [Kaggle thread 741386](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/741386)

### Inferences

**Candidate verdict table**

| Source | Labels (divisions) | Label type | Permitted | Test-overlap risk | Imaging similarity |
|---|---|---|---|---|---|
| Zebrahub ZSNS003/004/005, ZSNS001_tail (in use) | dense tracks, ~1 fork / 140–256 nodes | Ultrack (automatic) | **Yes**, host-confirmed | **None**, host-confirmed | Medium (DaXi single-objective, 1.24/0.439 µm) |
| Zebrahub ZSNS001 main | dense but over-divided | Ultrack | Yes | None | Medium; **exclude as division labels** |
| Zebrahub ZMNS001/002 (OpenSiMView, 2 channels) | no public tracks | — | Yes | None | **High optics match** (multi-view SiMView-type; 1.97/0.485 µm) |
| Zebrahub `tracks_benchmark/` | Ultrack tracks in inTRACKtive format (inferred) | automatic | Yes | None | n/a (points only) |
| Ultrack `zebrafish_embryo` (`2024_03_22_dorado`) | none | — | Unclear (not Zebrahub; public and free) | **Unknown: must check** | **Highest** (identical 1.625/0.40625 µm) |
| Ultrack zebrafish neuromast | 71 manually corrected lineages | manual | Likely (public) | None | Low (confocal organ, 0.25/0.075 µm) |
| linajea zebrafish 160328 (Wan 2019) | 70 lineage divisions + 111 full-frame | **manual** | Likely (BSD-3); host asked, unanswered | ~None | Medium (SiMView; resample needed) |
| linajea mouse 140521 (McDole 2018) | 148 + 276 short division tracks + 438 full-frame | **manual** | Likely (BSD-3; IDR) | None | Low–medium |
| linajea Drosophila 120828 (Amat 2014) | 299 + 126 full-frame | **manual** | Likely (BSD-3) | None | Low–medium |
| Virtual Embryo Zoo | dense, 6 species | Ultrack / original authors | Zebrafish = Zebrahub (yes); others via original sources | None | Points only |
| CTC Fluo-N3DH-CE | all cells to ~350-cell stage | manual GT + silver truth | **Permission required** (email; one participant obtained it) | None | Low (confocal) |
| CTC Fluo-N3DL-DRO / TRIF / TRIC | subset lineages only | manual (subset) | Permission required | None | Low–medium (light-sheet) |
| Kaggle synthetic set (thread 732103) | 165k divisions | synthetic | Yes (public Kaggle dataset) | None | Low; rank 1 found no gain |

**Recommendations for division labels**
1. Use linajea's three manual sets to train or calibrate a division ranker on scale-normalised geometric features (µm displacement, sister separation, intensity drop). That adds roughly 6× the competition's 151 events.
2. Keep Zebrahub ZSNS003–005 and the tail as the dense-label zebrafish source.
3. Treat the `dorado` embryo as validation images only, after an overlap check, and ideally after asking the hosts in thread 741386.

### Gaps
- The exact rules text: the Kaggle rules page did not render, and the "reasonableness" wording, the competition-data licence and the section 2.8 and 3.4 text were not quoted from the primary source.
- No host statement on any non-Zebrahub source, the Ultrack `dorado` embryo included.
- How the competition GT was made is not publicly stated by hosts; the participant guess is "ultrack/hoct + manual review".
