"""
Proper FROC (Free-response Receiver Operating Characteristic) evaluation of
the detect+classify pipeline, following the LUNA16 methodology: sweep the
classification threshold and plot sensitivity vs. average false positives
per scan, then report the CPM score (mean sensitivity at 7 standard FP/scan
operating points: 0.125, 0.25, 0.5, 1, 2, 4, 8).

Evaluated on the classifier's held-out TEST-split scans specifically (from
candidate_manifest.csv) — not an arbitrary sample, since scans used to
train/validate the classifier would give an optimistic bias.

Detection runs once per scan (at probability threshold 0, i.e. NMS'd but
unfiltered), then truth-matching happens once per scan in probability-
descending order: each detection greedily matches the nearest unmatched
true nodule within tolerance (so a true nodule can't be double-counted,
and matching decisions don't need to be redone for every threshold — a
detection's TP/FP identity, once decided against a fixed detection order,
holds for every threshold at or below its own probability). This makes
sweeping thousands of threshold values just a cumulative sum over a
precomputed sequence, not thousands of re-runs of the expensive detection
pipeline.

Usage:
    python scripts/compute_froc.py --model models/densenet121.pt --arch densenet121
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.detection import run_scan_detection
from src.model import build_model

FROC_FP_POINTS = [0.125, 0.25, 0.5, 1, 2, 4, 8]


def match_scan(detections: list[dict], true_nodules: pd.DataFrame, tolerance_mm: float) -> list[tuple[float, bool]]:
    """Greedily match NMS'd detections (already probability-descending) to
    true nodules, one-to-one. Returns [(probability, is_true_positive), ...]
    in the same order — a detection's TP/FP label is fixed regardless of
    threshold, since it only depends on higher-probability detections
    already having (or not having) claimed a given true nodule first."""
    unmatched = [
        (np.array([row.coordX, row.coordY, row.coordZ]), row.diameter_mm) for _, row in true_nodules.iterrows()
    ]
    results = []
    for det in detections:
        det_world = np.array([det["worldX"], det["worldY"], det["worldZ"]])
        best_i, best_dist = None, float("inf")
        for i, (true_world, diameter) in enumerate(unmatched):
            dist = np.linalg.norm(det_world - true_world)
            if dist <= max(tolerance_mm, diameter / 2) and dist < best_dist:
                best_i, best_dist = i, dist
        if best_i is not None:
            unmatched.pop(best_i)
            results.append((det["probability"], True))
        else:
            results.append((det["probability"], False))
    return results


def main():
    parser = argparse.ArgumentParser(description="Compute FROC curve on held-out test scans")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/candidate_manifest.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/densenet121.pt"))
    parser.add_argument("--arch", choices=["simple", "densenet121"], default="densenet121")
    parser.add_argument("--match-tolerance-mm", type=float, default=10.0)
    parser.add_argument("--nms-distance-mm", type=float, default=10.0)
    parser.add_argument("--out-plot", type=Path, default=Path("models/froc_curve.png"))
    parser.add_argument("--limit", type=int, default=None, help="only evaluate the first N test scans (for quick smoke tests)")
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    test_scans = sorted(manifest[manifest.split == "test"].seriesuid.unique())
    if args.limit:
        test_scans = test_scans[: args.limit]
    ann = pd.read_csv(args.raw_dir / "annotations.csv")
    available = {p.stem: p for p in args.raw_dir.glob("subset*/*.mhd")}
    n_total_nodules = len(ann[ann.seriesuid.isin(test_scans)])
    print(f"Evaluating on {len(test_scans)} held-out test scans, {n_total_nodules} true nodules")

    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    model = build_model(args.arch).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))
    print(f"Model: {args.arch} (device={device})")

    all_labeled_detections = []  # (probability, is_tp) across all scans
    for seriesuid in test_scans:
        detections = run_scan_detection(
            available[seriesuid], model, device, prob_threshold=0.0, nms_distance_mm=args.nms_distance_mm
        )
        true_nodules = ann[ann.seriesuid == seriesuid]
        labeled = match_scan(detections, true_nodules, args.match_tolerance_mm)
        all_labeled_detections.extend(labeled)
        n_tp = sum(is_tp for _, is_tp in labeled)
        print(f"  {seriesuid}: {len(detections)} candidates, {n_tp}/{len(true_nodules)} nodules matched")

    all_labeled_detections.sort(key=lambda t: t[0], reverse=True)
    n_scans = len(test_scans)

    # cumulative sensitivity / avg-FP-per-scan as threshold sweeps down through
    # every observed probability value
    thresholds, sensitivities, fps_per_scan = [], [], []
    cum_tp, cum_fp = 0, 0
    for prob, is_tp in all_labeled_detections:
        cum_tp += is_tp
        cum_fp += not is_tp
        thresholds.append(prob)
        sensitivities.append(cum_tp / n_total_nodules)
        fps_per_scan.append(cum_fp / n_scans)

    fps_arr, sens_arr = np.array(fps_per_scan), np.array(sensitivities)

    # CPM: mean sensitivity at 7 standard FP/scan operating points (step-function
    # interpolation — sensitivity achieved once avg FP/scan reaches that point)
    cpm_values = []
    print("\nFROC operating points:")
    for fp_point in FROC_FP_POINTS:
        idx = np.searchsorted(fps_arr, fp_point, side="right") - 1
        sens = sens_arr[idx] if idx >= 0 else 0.0
        cpm_values.append(sens)
        print(f"  {fp_point:>6.3f} FP/scan -> sensitivity {sens:.3f}")
    cpm = float(np.mean(cpm_values))
    print(f"\nCPM score (mean of the 7 points above): {cpm:.4f}")

    best_idx = int(np.argmax(sens_arr - 0.02 * fps_arr))  # mild penalty for FP growth
    print(
        f"\nSuggested operating threshold: p >= {thresholds[best_idx]:.3f} "
        f"(sensitivity={sens_arr[best_idx]:.3f}, {fps_arr[best_idx]:.2f} FP/scan)"
    )

    plt.figure(figsize=(7, 5))
    plt.plot(fps_arr, sens_arr, drawstyle="steps-post")
    plt.scatter(FROC_FP_POINTS, cpm_values, color="red", zorder=5, label="LUNA16 operating points")
    plt.xscale("log")
    plt.xlabel("Average false positives per scan")
    plt.ylabel("Sensitivity")
    plt.title(f"FROC curve — {args.arch} (CPM={cpm:.3f})")
    plt.xlim(0.1, max(10, fps_arr.max()))
    plt.ylim(0, 1.02)
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    args.out_plot.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out_plot, dpi=150)
    print(f"\nFROC curve saved to {args.out_plot}")


if __name__ == "__main__":
    main()
