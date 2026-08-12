"""
Aggregate evaluation of the detect+classify pipeline across many scans:
overall sensitivity (fraction of real nodules recovered) and average false
positives per scan. A lightweight preview of Phase 4 — this is NOT a proper
FROC curve (that needs sweeping the probability threshold and plotting
sensitivity vs FPs/scan), just a single-operating-point sanity check.

Usage:
    python scripts/evaluate_detector.py --n-scans 10 --model models/densenet121.pt --arch densenet121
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
    parser = argparse.ArgumentParser(description="Aggregate detector evaluation over multiple scans")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--model", type=Path, default=Path("models/densenet121.pt"))
    parser.add_argument("--arch", choices=["simple", "densenet121"], default="densenet121")
    parser.add_argument("--n-scans", type=int, default=10)
    parser.add_argument("--prob-threshold", type=float, default=0.5)
    parser.add_argument("--match-tolerance-mm", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ann = pd.read_csv(args.raw_dir / "annotations.csv")
    available = {p.stem: p for p in args.raw_dir.glob("subset*/*.mhd")}
    scans_with_nodules = sorted(set(ann.seriesuid) & set(available.keys()))

    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(scans_with_nodules, size=min(args.n_scans, len(scans_with_nodules)), replace=False)

    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    model = build_model(args.arch).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))
    print(f"Evaluating {args.arch} on {len(chosen)} scans (device={device})\n")

    total_nodules, total_found, total_detections, total_fps = 0, 0, 0, 0

    for seriesuid in chosen:
        detections = run_scan_detection(available[seriesuid], model, device, prob_threshold=args.prob_threshold)
        true_nodules = ann[ann.seriesuid == seriesuid]

        n_found = 0
        for _, row in true_nodules.iterrows():
            true_world = np.array([row.coordX, row.coordY, row.coordZ])
            dists = [np.linalg.norm(true_world - np.array([d["worldX"], d["worldY"], d["worldZ"]])) for d in detections]
            best = min(dists) if dists else float("inf")
            n_found += best <= max(args.match_tolerance_mm, row.diameter_mm / 2)

        fps = len(detections) - n_found
        total_nodules += len(true_nodules)
        total_found += n_found
        total_detections += len(detections)
        total_fps += fps
        print(f"{seriesuid}: {n_found}/{len(true_nodules)} nodules found, {len(detections)} detections, ~{fps} FP")

    print(f"\nOverall sensitivity: {total_found}/{total_nodules} ({100*total_found/max(total_nodules,1):.1f}%)")
    print(f"Average false positives/scan: {total_fps/len(chosen):.1f}")
    print(f"(at probability threshold {args.prob_threshold}, {args.match_tolerance_mm}mm match tolerance)")


if __name__ == "__main__":
    main()
