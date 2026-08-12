# Lung Cancer Detection from CT Scans

Educational/research project for detecting and classifying lung nodules from CT
scans, built end-to-end on real [LUNA16](https://luna16.grand-challenge.org/)
data: download → preprocessing → candidate detection → 3D CNN classification →
FROC evaluation. **Not a diagnostic tool** — no clinical/regulatory validation.

**[Walk through the pipeline in the demo notebook →](notebooks/demo.ipynb)**
(pre-executed, with real outputs — no need to run anything to see it work)

## Results

| Stage | Metric | Result |
|---|---|---|
| Phase 2 baseline — `SimpleNoduleCNN` (72K params, from scratch) | Test AUC | 0.83 |
| Phase 3 — MONAI `DenseNet121` (3D, 11M params) | Test AUC | **0.96** |
| Phase 3 — MONAI `DenseNet121` | Precision @ ~80% recall | 73% (vs. 37% baseline) |
| Phase 4 — full detector (self-found candidates + classifier + NMS) | CPM score, 28 held-out scans / 43 nodules | 0.073 |

The classifier is strong in isolation (0.96 AUC classifying pre-cropped
candidate patches); the bottleneck is upstream — an unlearned candidate
generator and only 194 real training positives from 2 of LUNA16's 10
subsets. See [Phase 3](#monai-classifier--detection-pipeline-phase-3) and
[Phase 4](#froc-evaluation-phase-4) below for the full breakdown and honest
discussion of why, plus concrete next steps.

## Project structure

```
lung-cancer-ct-detection/
├── data/
│   ├── raw/            # untouched downloaded data (LUNA16 subsets, CSVs)
│   └── processed/       # resampled/normalized volumes, cached numpy arrays
├── src/                 # reusable pipeline code (preprocessing, detection, datasets, models)
├── scripts/             # CLI scripts (download, preprocess, train, detect, evaluate)
├── notebooks/           # demo.ipynb (pre-executed walkthrough) + exploration notebooks
├── models/              # saved model checkpoints
├── configs/             # training/experiment config files
└── requirements.txt
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To re-run `notebooks/demo.ipynb` yourself (it's already pre-executed with
saved outputs, so this is only needed if you want to reproduce it):

```bash
python -m ipykernel install --user --name lung-cancer-venv --display-name "Python (lung-cancer-ct-detection)"
jupyter notebook notebooks/demo.ipynb
```

## Getting the data (LUNA16)

```bash
python scripts/download_luna16.py --out data/raw
```

This pulls the 10 CT subsets (subset0.zip ... subset9.zip) plus
annotations.csv/candidates.csv directly from the official Zenodo records
listed on the [LUNA16 data page](https://luna16.grand-challenge.org/Data/).
Total size is roughly 60GB — the script supports `--subsets` to fetch a
partial range first (e.g. `--subsets 0 1` for a ~12GB quick start).

Unzip the downloaded `subset*.zip` files under `data/raw/` (so you get
`data/raw/subset0/*.mhd`, etc.) before preprocessing. On macOS, use `ditto`
rather than `unzip` — these archives are >4GB (ZIP64), and the `unzip`
version bundled with macOS reliably fails on them with a "central directory
not found" error even though the files are fine:

```bash
cd data/raw
mkdir subset0 && ditto -xk subset0.zip subset0 && mv subset0/subset0/* subset0/ && rmdir subset0/subset0
```

(the zip already contains a top-level `subset0/` folder, hence the extra
`mv`/`rmdir` to avoid ending up with `subset0/subset0/`.)

## Preprocessing

```bash
python scripts/preprocess_luna16.py --subset 0 --limit 5   # quick test run
python scripts/preprocess_luna16.py --segment-lungs         # full run, with lung masking
```

For each `.mhd` scan this resamples to isotropic 1mm spacing, applies HU
windowing/normalization (clipped to [-1000, 400] HU, scaled to [0, 1]),
optionally segments out non-lung tissue, and saves a compressed `.npz` to
`data/processed/`. Nodule annotations are converted from world (mm)
coordinates to voxel coordinates in the resampled volume and written to
`data/processed/nodules_voxel.csv`. Core functions live in
[src/preprocessing.py](src/preprocessing.py) for reuse in notebooks/training code.

## Baseline model (Phase 2)

LUNA16's `candidates.csv` gives candidate nodule locations already labeled
true-nodule vs. false-positive (the "false positive reduction" track) — a
natural classification baseline without needing to build a detector first.

```bash
python scripts/build_candidate_dataset.py   # extract labeled 32mm patches, ~5min
python scripts/train_baseline.py            # train a small 3D CNN
```

`build_candidate_dataset.py` keeps all positive candidates, subsamples
negatives to a configurable ratio (default 5:1, since raw candidates are
~400:1 negative-skewed), extracts a fixed-size mm cube per candidate
directly from the source scan (see `extract_patch` in
[src/preprocessing.py](src/preprocessing.py)), and splits train/val/test by
scan so patches from the same scan never leak across splits. Consolidated
output goes to `data/processed/candidate_patches.npz` +
`candidate_manifest.csv`.

`train_baseline.py` trains [src/model.py](src/model.py)'s `SimpleNoduleCNN`
(a 3-block 3D CNN) with class-weighted loss, tracks validation AUC each
epoch, and reports a final test-set classification report + confusion
matrix. On subsets 0-1 (178 scans, 1662 patches) this reaches ~0.83 test
AUC — a reasonable first baseline, with recall on real nodules (~80%)
prioritized over precision, which is the right tradeoff direction for a
screening tool even though this specific model isn't one.

## MONAI classifier + detection pipeline (Phase 3)

Two upgrades over the Phase 2 baseline:

**1. A proper MONAI 3D network.** `train_baseline.py --arch densenet121`
trains MONAI's `DenseNet121(spatial_dims=3)` (11M params, vs. the baseline's
72K) on the same patch data. On the same held-out test set this reaches
**0.96 AUC** (vs. 0.83), with nodule-class precision jumping from 37% to
73% at matched ~80% recall:

```bash
python scripts/train_baseline.py --arch densenet121 --weight-decay 1e-4
```

**2. Actual candidate detection**, not just classification of pre-given
candidates. [src/detection.py](src/detection.py)'s `detect_candidates`
finds local intensity maxima inside the lung mask on a full resampled scan
— no dependence on LUNA16's own `candidates.csv`. `run_scan_detection` then
classifies each candidate and applies non-max suppression:

```bash
python scripts/detect_and_classify.py --seriesuid <uid> --model models/densenet121.pt --arch densenet121
python scripts/evaluate_detector.py --n-scans 15 --model models/densenet121.pt --arch densenet121
```

Honest current numbers from `evaluate_detector.py` on 15 real scans (32
annotated nodules), at the default 0.5 probability threshold: **37.5%
sensitivity, ~121 false positives/scan**. That's a real, expected limitation
at this stage, not a bug — verified by hand-checking that the raw candidate
generator does land within 1-8mm of true nodules, and that patches fed to
the classifier are pixel-identical whether extracted via `extract_patch`
(training path) or `crop_array_patch` (detection path). The gap comes from:
training on only 194 real positive examples (2 of 10 LUNA16 subsets),
an unlearned local-maxima candidate generator, no threshold/NMS tuning yet,
and naive air-threshold lung segmentation missing some pleural-attached
nodules. All expected targets for Phase 4 (FROC-based threshold tuning) and
Phase 5 (more data, better segmentation).

(Note: `evaluate_detector.py`'s 15-scan sample above isn't filtered by
classifier train/val/test split, so its number carries some optimism bias —
`compute_froc.py` below is the methodologically correct evaluation.)

## FROC evaluation (Phase 4)

```bash
python scripts/compute_froc.py --model models/densenet121.pt --arch densenet121
```

Runs detection once per scan (unfiltered, all classified+NMS'd candidates
kept) on the classifier's held-out **test-split** scans specifically (28
scans, 43 true nodules — zero overlap with scans used to train or validate
the classifier), then sweeps the probability threshold to trace the full
sensitivity-vs-false-positives/scan curve. Matching is one-to-one (a
detection can only claim one true nodule, greedily, by probability) so
sensitivity isn't inflated by double-counting. Reports the LUNA16 CPM score
— mean sensitivity at 7 standard FP/scan points (0.125 to 8).

Current result: **CPM = 0.073**, with sensitivity climbing from ~5% at
0.125 FP/scan to ~19% at 8 FP/scan, and a maximum achievable ~74% sensitivity
if the FP budget is allowed to grow unbounded (i.e. ~26% of nodules never
get a nearby candidate from the detector at all, regardless of
classification threshold — a detection-stage ceiling, not fixable by
threshold tuning alone). This is low relative to competitive LUNA16
solutions (~0.8-0.9 CPM) but expected for a baseline trained on 194 real
positives from 2 of 10 subsets with an unlearned candidate generator — see
[models/froc_curve.png](models/froc_curve.png) for the full curve. The
script also suggests an operating threshold balancing sensitivity against
FP growth.

Two concrete next steps for the biggest CPM gains, both Phase 5 items:
(1) more training data — downloading and preprocessing the remaining 8
LUNA16 subsets would give the classifier ~5x more real positives; (2) the
detection-stage ceiling — dilating the lung mask before candidate search
would likely recover some of the pleural-attached nodules currently missed
before classification ever sees them.

## Roadmap

- [ ] Phase 0 — CT imaging fundamentals (Hounsfield units, DICOM/NIfTI, windowing)
- [x] Phase 1 — Data pipeline: load, resample, lung-segment, normalize
- [x] Phase 2 — Baseline: candidate patch classification with a small 3D CNN
- [x] Phase 3 — MONAI 3D classifier + self-contained candidate detection
- [x] Phase 4 — Evaluation: FROC curve + CPM score on held-out test scans
- [ ] Phase 5 — Iterate: augmentation, ensembling, architecture search
- [x] Phase 6 — Demo notebook ([notebooks/demo.ipynb](notebooks/demo.ipynb))

## Key references

- LIDC-IDRI dataset: https://www.cancerimagingarchive.net/collection/lidc-idri/
- LUNA16 challenge: https://luna16.grand-challenge.org/
- MONAI (medical imaging DL framework): https://monai.io/
