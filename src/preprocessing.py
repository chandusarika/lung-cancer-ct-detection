"""Core preprocessing functions for LUNA16 CT volumes.

Coordinate convention: SimpleITK indexes images/points as (x, y, z), while
sitk.GetArrayFromImage returns a numpy array indexed as [z, y, x]. Functions
here that return voxel/world coordinates use the SimpleITK (x, y, z) order
unless noted otherwise — flip to (z, y, x) before indexing a numpy array.
"""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from skimage import measure, segmentation

AIR_HU = -1000.0
LUNG_THRESHOLD_HU = -320.0


def load_itk_image(path) -> tuple[sitk.Image, np.ndarray]:
    """Load a .mhd/.raw (or any SimpleITK-readable) volume.

    Returns (itk_image, array) where array is indexed [z, y, x] in HU.
    """
    itk_img = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(itk_img)
    return itk_img, array


def world_to_voxel(itk_img: sitk.Image, world_coord: tuple[float, float, float]) -> np.ndarray:
    """Convert a world (mm) coordinate to a continuous voxel index, in (x, y, z) order.

    Uses the image's full direction/spacing/origin transform (not just
    origin+spacing), which matters because some LUNA16 scans have
    non-identity direction cosines (flipped axes).
    """
    return np.array(itk_img.TransformPhysicalPointToContinuousIndex(tuple(world_coord)))


def resample_itk_image(
    itk_img: sitk.Image,
    new_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    interpolator=sitk.sitkLinear,
) -> sitk.Image:
    """Resample a volume to isotropic (or otherwise specified) voxel spacing."""
    original_spacing = itk_img.GetSpacing()
    original_size = itk_img.GetSize()
    new_size = [
        max(1, int(round(osz * ospc / nspc)))
        for osz, ospc, nspc in zip(original_size, original_spacing, new_spacing)
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(itk_img.GetDirection())
    resampler.SetOutputOrigin(itk_img.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(AIR_HU)
    resampler.SetInterpolator(interpolator)
    return resampler.Execute(itk_img)


def extract_patch(
    itk_img: sitk.Image,
    world_coord: tuple[float, float, float],
    size_mm: float = 32.0,
    out_voxels: int = 32,
) -> np.ndarray:
    """Crop a fixed-size isotropic cube (in mm) centered on a world coordinate.

    Resamples only the local neighborhood rather than the whole volume, so
    this is cheap enough to call per-candidate over tens of thousands of
    points. Uses the image's direction matrix (not a naive per-axis offset)
    to center the box, so it stays correct on LUNA16 scans with flipped
    axes — this assumes an axis-aligned direction (no rotation), which holds
    for all LUNA16 scans but not CT data in general.
    """
    spacing = size_mm / out_voxels
    half = size_mm / 2.0
    direction = np.array(itk_img.GetDirection()).reshape(3, 3)
    origin = np.array(world_coord) - direction @ np.array([half, half, half])

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing([spacing] * 3)
    resampler.SetSize([out_voxels] * 3)
    resampler.SetOutputDirection(itk_img.GetDirection())
    resampler.SetOutputOrigin(tuple(origin))
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(AIR_HU)
    resampler.SetInterpolator(sitk.sitkLinear)
    patch_itk = resampler.Execute(itk_img)
    return sitk.GetArrayFromImage(patch_itk)  # [z, y, x], shape (out_voxels,)*3, in HU


def crop_array_patch(volume: np.ndarray, center_zyx: tuple[int, int, int], out_voxels: int, pad_value: float = 0.0) -> np.ndarray:
    """Crop a fixed-size cube centered on a voxel index from an already-resampled array.

    Zero-pads (or `pad_value`-pads) if the requested cube runs past the
    volume's edge. Cheaper than extract_patch() when the source array is
    already at the target spacing/orientation — used for candidates found
    directly in a resampled volume (see detect_candidates), where reloading
    and re-resampling the original .mhd per candidate would be wasteful.
    """
    half = out_voxels // 2
    patch = np.full((out_voxels, out_voxels, out_voxels), pad_value, dtype=volume.dtype)

    starts = [c - half for c in center_zyx]
    ends = [s + out_voxels for s in starts]

    src_slices, dst_slices = [], []
    for s, e, dim in zip(starts, ends, volume.shape):
        src_start, dst_start = max(s, 0), max(-s, 0)
        src_end, dst_end = min(e, dim), out_voxels - max(e - dim, 0)
        src_slices.append(slice(src_start, src_end))
        dst_slices.append(slice(dst_start, dst_end))

    patch[tuple(dst_slices)] = volume[tuple(src_slices)]
    return patch


def normalize_hu(image_array: np.ndarray, min_bound: float = -1000.0, max_bound: float = 400.0) -> np.ndarray:
    """Clip to a lung/soft-tissue HU window and rescale to [0, 1]."""
    image = (image_array - min_bound) / (max_bound - min_bound)
    return np.clip(image, 0.0, 1.0).astype(np.float32)


def segment_lung_mask(
    image_array: np.ndarray, threshold_hu: float = LUNG_THRESHOLD_HU, erosion_iterations: int = 1
) -> np.ndarray:
    """Rough lung segmentation via per-slice thresholding + region selection.

    For each axial slice: threshold air-density voxels, erode briefly (this
    breaks the thin diagonal single-voxel bridges that partial-volume /
    interpolation artifacts can leave along the body wall — without it,
    clear_border can end up treating the whole slice, background included,
    as one connected region and wiping out the lungs entirely), drop the
    border-connected component (the air outside the body), keep the two
    largest remaining regions (the two lungs), dilate back to restore the
    boundary the erosion ate into, and fill holes so nodules attached to the
    lung wall aren't excluded.
    """
    binary = image_array < threshold_hu
    mask = np.zeros_like(binary, dtype=np.uint8)

    for i in range(binary.shape[0]):
        # border_value=1 treats space outside the image as foreground (air), so
        # erosion doesn't also eat into genuinely border-touching regions —
        # that would stop clear_border from recognizing them as border-touching.
        eroded = ndimage.binary_erosion(binary[i], iterations=erosion_iterations, border_value=1)
        cleared = segmentation.clear_border(eroded)
        labels = measure.label(cleared)
        if labels.max() == 0:
            continue
        regions = sorted(measure.regionprops(labels), key=lambda r: r.area, reverse=True)
        slice_mask = np.zeros_like(binary[i], dtype=bool)
        for region in regions[:2]:
            slice_mask |= labels == region.label
        slice_mask = ndimage.binary_dilation(slice_mask, iterations=erosion_iterations)
        mask[i] = ndimage.binary_fill_holes(slice_mask)

    return mask
