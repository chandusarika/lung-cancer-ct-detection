"""
End-to-end nodule detection for one scan: given a raw .mhd, resample +
lung-segment it, generate candidate locations ourselves (src/detection.py
— no reliance on LUNA16's precomputed candidates.csv), classify each
candidate with a trained model, and report the final (NMS-deduplicated)
detections.

If annotations.csv has ground-truth nodules for the scan, also reports
which were recovered (within a distance tolerance) and how many detections
were false positives. For an aggregate view across many scans, see
scripts/evaluate_detector.py.

Usage:
    python scripts/detect_and_classify.py --seriesuid 1.3.6.1...
    python scripts/detect_and_classify.py --seriesuid 1.3.6.1... --model models/densenet121.pt --arch densenet121
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.detection import run_scan_detection
from src.model import build_model


def main():
    parser = argparse.ArgumentParser(description="Detect and classify nodule candidates in one scan")
    parser.add_argument("--seriesuid", required=True)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--model", type=Path, default=Path("models/simple.pt"))
    parser.add_argument("--arch", choices=["simple", "densenet121"], default="simple")
    parser.add_argument("--patch-voxels", type=int, default=32)
    parser.add_argument("--prob-threshold", type=float, default=0.5)
    parser.add_argument("--nms-distance-mm", type=float, default=10.0)
    parser.add_argument("--match-tolerance-mm", type=float, default=10.0)
    args = parser.parse_args()

    mhd_candidates = list(args.raw_dir.glob(f"subset*/{args.seriesuid}.mhd"))
    if not mhd_candidates:
        print(f"Scan {args.seriesuid} not found under {args.raw_dir}", file=sys.stderr)
        sys.exit(1)

    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    model = build_model(args.arch).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))

    print(f"Loading {mhd_candidates[0]} ...")
    detections = run_scan_detection(
        mhd_candidates[0], model, device,
        patch_voxels=args.patch_voxels,
        prob_threshold=args.prob_threshold,
        nms_distance_mm=args.nms_distance_mm,
    )
    print(f"{len(detections)} detections after threshold + NMS\n")
    for d in detections:
        print(f"  p={d['probability']:.3f}  world=({d['worldX']:.1f}, {d['worldY']:.1f}, {d['worldZ']:.1f})")

    annotations_path = args.raw_dir / "annotations.csv"
    if annotations_path.exists():
        ann = pd.read_csv(annotations_path)
        true_nodules = ann[ann.seriesuid == args.seriesuid]
        if len(true_nodules):
            print(f"\nGround truth: {len(true_nodules)} annotated nodule(s)")
            n_found = 0
            for _, row in true_nodules.iterrows():
                true_world = np.array([row.coordX, row.coordY, row.coordZ])
                dists = [np.linalg.norm(true_world - np.array([d["worldX"], d["worldY"], d["worldZ"]])) for d in detections]
                best = min(dists) if dists else float("inf")
                found = best <= max(args.match_tolerance_mm, row.diameter_mm / 2)
                n_found += found
                status = "FOUND" if found else "MISSED"
                print(f"  {status}: diameter={row.diameter_mm:.1f}mm, nearest detection={best:.1f}mm away")
            print(f"\nSensitivity: {n_found}/{len(true_nodules)} true nodules recovered")
            print(f"False positives: {len(detections) - n_found} (approx, by unmatched-detection count)")
        else:
            print(f"\nNo annotated nodules for this scan ({len(detections)} detections are all candidate false positives)")


if __name__ == "__main__":
    main()
