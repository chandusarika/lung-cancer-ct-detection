"""
Build a patch classification dataset from LUNA16 candidates.csv.

candidates.csv gives (seriesuid, coordX, coordY, coordZ, class) for every
candidate nodule location a CAD system flagged, where class=1 means it's a
real annotated nodule and class=0 means it's a false positive. This is
LUNA16's "false positive reduction" track, and makes a natural baseline:
classify each candidate location as nodule vs not, from a small 3D patch.

Candidates are heavily imbalanced (~400:1 negative:positive here). This
script keeps all positives and randomly subsamples negatives to a fixed
ratio, extracts a fixed-size mm patch around each kept candidate directly
from the source .mhd (no need to preprocess whole volumes first), and
writes everything to a single consolidated .npz plus a manifest CSV.

Scans are split train/val/test by seriesuid (not by candidate) so patches
from the same scan never leak across splits.

Usage:
    python scripts/build_candidate_dataset.py
    python scripts/build_candidate_dataset.py --neg-ratio 3 --patch-size-mm 32
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.preprocessing import extract_patch, load_itk_image, normalize_hu


def find_available_scans(raw_dir: Path) -> dict[str, Path]:
    return {p.stem: p for p in raw_dir.glob("subset*/*.mhd")}


def assign_splits(seriesuids: list[str], seed: int, ratios=(0.7, 0.15, 0.15)) -> dict[str, str]:
    rng = np.random.default_rng(seed)
    shuffled = list(seriesuids)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    split = {}
    for uid in shuffled[:n_train]:
        split[uid] = "train"
    for uid in shuffled[n_train : n_train + n_val]:
        split[uid] = "val"
    for uid in shuffled[n_train + n_val :]:
        split[uid] = "test"
    return split


def main():
    parser = argparse.ArgumentParser(description="Build LUNA16 candidate patch dataset")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--patch-size-mm", type=float, default=32.0)
    parser.add_argument("--out-voxels", type=int, default=32)
    parser.add_argument("--neg-ratio", type=float, default=5.0, help="negatives per positive")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    candidates_path = args.raw_dir / "candidates.csv"
    if not candidates_path.exists():
        print(f"Missing {candidates_path}. Run scripts/download_luna16.py first.", file=sys.stderr)
        sys.exit(1)

    scans = find_available_scans(args.raw_dir)
    if not scans:
        print(f"No .mhd files found under {args.raw_dir}. Did you unzip the subset*.zip files?", file=sys.stderr)
        sys.exit(1)
    print(f"Found {len(scans)} available scans")

    candidates = pd.read_csv(candidates_path)
    candidates = candidates[candidates.seriesuid.isin(scans.keys())].reset_index(drop=True)
    positives = candidates[candidates["class"] == 1]
    negatives = candidates[candidates["class"] == 0]
    print(f"Candidates in available scans: {len(candidates)} ({len(positives)} positive, {len(negatives)} negative)")

    rng = np.random.default_rng(args.seed)
    n_neg_keep = min(len(negatives), int(len(positives) * args.neg_ratio))
    negatives_sampled = negatives.sample(n=n_neg_keep, random_state=args.seed)
    selected = pd.concat([positives, negatives_sampled]).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    print(f"Selected {len(selected)} candidates ({len(positives)} positive, {len(negatives_sampled)} negative)")

    split_by_scan = assign_splits(sorted(selected.seriesuid.unique()), seed=args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    patches = np.empty((len(selected), args.out_voxels, args.out_voxels, args.out_voxels), dtype=np.float32)
    labels = np.empty(len(selected), dtype=np.int64)
    splits = []
    manifest_rows = []

    for seriesuid, group in selected.groupby("seriesuid"):
        itk_img, _ = load_itk_image(scans[seriesuid])
        for idx, row in group.iterrows():
            world = (row.coordX, row.coordY, row.coordZ)
            hu_patch = extract_patch(itk_img, world, size_mm=args.patch_size_mm, out_voxels=args.out_voxels)
            patches[idx] = normalize_hu(hu_patch)
            labels[idx] = int(row["class"])
            manifest_rows.append(
                {
                    "index": idx,
                    "seriesuid": seriesuid,
                    "coordX": row.coordX,
                    "coordY": row.coordY,
                    "coordZ": row.coordZ,
                    "label": int(row["class"]),
                    "split": split_by_scan[seriesuid],
                }
            )
        print(f"  {seriesuid}: {len(group)} patches extracted")

    manifest = pd.DataFrame(manifest_rows).sort_values("index").reset_index(drop=True)
    splits_array = manifest["split"].to_numpy()

    np.savez_compressed(
        args.out_dir / "candidate_patches.npz",
        patches=patches,
        labels=labels,
        splits=splits_array,
    )
    manifest.to_csv(args.out_dir / "candidate_manifest.csv", index=False)

    print(f"\nWrote {len(selected)} patches -> {args.out_dir / 'candidate_patches.npz'}")
    print(manifest.groupby(["split", "label"]).size())


if __name__ == "__main__":
    main()
