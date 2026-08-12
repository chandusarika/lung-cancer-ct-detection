"""Candidate nodule generation from a full preprocessed CT volume.

Unlike scripts/build_candidate_dataset.py (which trains on LUNA16's
pre-supplied candidates.csv locations), this module finds candidate
locations itself — the "detection" half of the pipeline, needed so the
end-to-end system doesn't depend on someone else's CAD system having
already flagged the right spots.

Approach: nodules are locally denser than surrounding lung parenchyma, so
after HU-windowed normalization + lung segmentation they show up as local
intensity maxima inside the lung mask. This is a simple, fast local-maxima
detector — not competitive with a trained region-proposal network, but a
reasonable, inspectable Phase 3 starting point per the roadmap (Phase 4
adds proper FROC evaluation once there's a detector to evaluate).
"""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk
import torch
from scipy import ndimage
from skimage.feature import peak_local_max

from src.preprocessing import (
    crop_array_patch,
    load_itk_image,
    normalize_hu,
    resample_itk_image,
    segment_lung_mask,
)


def detect_candidates(
    normalized_volume: np.ndarray,
    lung_mask: np.ndarray,
    spacing_mm: float = 1.0,
    min_distance_mm: float = 8.0,
    smooth_sigma_mm: float = 1.5,
    threshold_rel: float = 0.4,
) -> list[tuple[int, int, int]]:
    """Return candidate voxel coordinates (z, y, x) inside the lung mask.

    normalized_volume: HU-windowed, scaled to [0, 1] (see normalize_hu),
        NOT lung-masked itself — masking is applied here via `labels` so
        the smoothing filter isn't distorted by a hard-zeroed background.
    lung_mask: boolean/uint8 mask, same shape, from segment_lung_mask.
    """
    smoothed = ndimage.gaussian_filter(normalized_volume, sigma=smooth_sigma_mm / spacing_mm)
    min_distance_vox = max(1, int(round(min_distance_mm / spacing_mm)))

    coords = peak_local_max(
        smoothed,
        min_distance=min_distance_vox,
        threshold_rel=threshold_rel,
        labels=lung_mask.astype(np.int32),
        exclude_border=False,
    )
    return [tuple(c) for c in coords]


def greedy_nms(detections: list[dict], min_distance_mm: float) -> list[dict]:
    """Keep highest-probability detections first, drop any later one within
    min_distance_mm of an already-kept detection. Assumes 1mm/voxel spacing
    (true throughout this pipeline), so voxel distance == mm distance."""
    kept = []
    for det in sorted(detections, key=lambda d: d["probability"], reverse=True):
        pos = np.array([det["voxel_z"], det["voxel_y"], det["voxel_x"]])
        if all(
            np.linalg.norm(pos - np.array([k["voxel_z"], k["voxel_y"], k["voxel_x"]])) >= min_distance_mm
            for k in kept
        ):
            kept.append(det)
    return kept


def run_scan_detection(
    mhd_path,
    model: torch.nn.Module,
    device: torch.device,
    patch_voxels: int = 32,
    prob_threshold: float = 0.5,
    nms_distance_mm: float = 10.0,
) -> list[dict]:
    """Full single-scan pipeline: load -> resample -> segment -> detect
    candidates -> classify -> threshold -> NMS. Returns a list of dicts with
    voxel/world coordinates and probability, sorted by probability desc.
    """
    itk_img, _ = load_itk_image(mhd_path)
    resampled = resample_itk_image(itk_img, (1.0, 1.0, 1.0))
    hu_array = sitk.GetArrayFromImage(resampled)
    normalized = normalize_hu(hu_array)
    lung_mask = segment_lung_mask(hu_array)

    candidate_voxels = detect_candidates(normalized, lung_mask, spacing_mm=1.0)
    if not candidate_voxels:
        return []

    patches = np.stack([crop_array_patch(normalized, c, out_voxels=patch_voxels) for c in candidate_voxels])
    patches_t = torch.from_numpy(patches).unsqueeze(1).float().to(device)

    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(patches_t), dim=1)[:, 1].cpu().numpy()

    origin, spacing = np.array(resampled.GetOrigin()), np.array(resampled.GetSpacing())
    detections = []
    for (zi, yi, xi), p in zip(candidate_voxels, probs):
        if p < prob_threshold:
            continue
        world = origin + np.array([xi, yi, zi]) * spacing
        detections.append(
            {
                "voxel_z": zi, "voxel_y": yi, "voxel_x": xi,
                "worldX": world[0], "worldY": world[1], "worldZ": world[2],
                "probability": float(p),
            }
        )

    detections = greedy_nms(detections, nms_distance_mm)
    detections.sort(key=lambda d: d["probability"], reverse=True)
    return detections
