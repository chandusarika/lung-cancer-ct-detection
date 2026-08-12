"""PyTorch Dataset for the LUNA16 candidate patch classification baseline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class CandidatePatchDataset(Dataset):
    """Wraps the consolidated .npz written by scripts/build_candidate_dataset.py.

    Patches are pre-normalized to [0, 1] (see src.preprocessing.normalize_hu).
    Optionally applies random axis flips as augmentation (cheap, and a sound
    prior here — a nodule's malignancy label doesn't depend on orientation).
    """

    def __init__(self, npz_path: str | Path, split: str, augment: bool = False):
        data = np.load(npz_path, allow_pickle=True)
        splits = data["splits"]
        mask = splits == split
        if not mask.any():
            raise ValueError(f"No patches found for split={split!r} in {npz_path}")

        self.patches = data["patches"][mask]
        self.labels = data["labels"][mask]
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        patch = self.patches[idx]
        if self.augment:
            for axis in range(3):
                if np.random.rand() < 0.5:
                    patch = np.flip(patch, axis=axis)
        patch = np.ascontiguousarray(patch)
        tensor = torch.from_numpy(patch).unsqueeze(0).float()  # add channel dim -> [1, D, H, W]
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return tensor, label
