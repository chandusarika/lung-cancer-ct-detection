"""
Preprocess downloaded LUNA16 CT scans: load each .mhd/.raw volume, resample
to isotropic spacing, apply HU windowing/normalization, optionally segment
lung tissue, and save the result as a compressed .npz. Also converts
annotations.csv nodule locations (world mm coords) into voxel coordinates
in the resampled volume, saved to data/processed/nodules_voxel.csv.

Usage:
    python scripts/preprocess_luna16.py
    python scripts/preprocess_luna16.py --subset 0 --limit 5   # quick test
    python scripts/preprocess_luna16.py --segment-lungs
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.preprocessing import load_itk_image, normalize_hu, resample_itk_image, segment_lung_mask


def find_mhd_files(raw_dir: Path, subset: int | None) -> list[Path]:
    pattern = f"subset{subset}/*.mhd" if subset is not None else "subset*/*.mhd"
    return sorted(raw_dir.glob(pattern))


def main():
    parser = argparse.ArgumentParser(description="Preprocess LUNA16 CT scans")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--subset", type=int, default=None, help="only process subsetN")
    parser.add_argument("--spacing", type=float, nargs=3, default=[1.0, 1.0, 1.0], metavar=("SX", "SY", "SZ"))
    parser.add_argument("--segment-lungs", action="store_true", help="mask out non-lung tissue")
    parser.add_argument("--limit", type=int, default=None, help="only process the first N scans")
    args = parser.parse_args()

    mhd_files = find_mhd_files(args.raw_dir, args.subset)
    if args.limit:
        mhd_files = mhd_files[: args.limit]
    if not mhd_files:
        print(
            f"No .mhd files found under {args.raw_dir}. "
            "Did you download and unzip the subset*.zip files?",
            file=sys.stderr,
        )
        sys.exit(1)

    annotations_path = args.raw_dir / "annotations.csv"
    annotations = pd.read_csv(annotations_path) if annotations_path.exists() else None
    if annotations is None:
        print(f"Warning: {annotations_path} not found, skipping nodule coordinate conversion", file=sys.stderr)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    voxel_rows = []

    for mhd_path in mhd_files:
        seriesuid = mhd_path.stem
        print(f"Processing {seriesuid} ...")

        itk_img, _ = load_itk_image(mhd_path)
        resampled = resample_itk_image(itk_img, tuple(args.spacing))
        hu_array = sitk.GetArrayFromImage(resampled)  # [z, y, x], HU
        normalized = normalize_hu(hu_array)

        if args.segment_lungs:
            mask = segment_lung_mask(hu_array)
            normalized = normalized * mask

        out_path = args.out_dir / f"{seriesuid}.npz"
        np.savez_compressed(
            out_path,
            volume=normalized,
            origin=np.array(resampled.GetOrigin()),
            spacing=np.array(resampled.GetSpacing()),
            direction=np.array(resampled.GetDirection()),
        )

        if annotations is not None:
            for _, row in annotations[annotations.seriesuid == seriesuid].iterrows():
                vx, vy, vz = resampled.TransformPhysicalPointToContinuousIndex(
                    (float(row.coordX), float(row.coordY), float(row.coordZ))
                )
                voxel_rows.append(
                    {
                        "seriesuid": seriesuid,
                        "voxel_x": vx,
                        "voxel_y": vy,
                        "voxel_z": vz,
                        "diameter_mm": row.diameter_mm,
                    }
                )

    if voxel_rows:
        voxel_csv = args.out_dir / "nodules_voxel.csv"
        pd.DataFrame(voxel_rows).to_csv(voxel_csv, index=False)
        print(f"Wrote {len(voxel_rows)} nodule voxel coordinates -> {voxel_csv}")
        print("Note: voxel_x/y/z are in SimpleITK (x,y,z) order; index numpy arrays as volume[z, y, x].")

    print(f"Done. Processed {len(mhd_files)} scan(s) -> {args.out_dir}")


if __name__ == "__main__":
    main()
