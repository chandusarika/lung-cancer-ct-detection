"""A small 3D CNN baseline for nodule-candidate patch classification.

Deliberately simple (a handful of conv blocks, no residual/dense tricks) —
this is a Phase 2 baseline to get a working end-to-end pipeline and a first
number, not the final architecture. Phase 3 of the roadmap upgrades to a
proper 3D detector/classifier (e.g. via MONAI's pretrained nets).
"""

from __future__ import annotations

import torch
from torch import nn


def build_model(arch: str = "simple", dropout: float = 0.3) -> nn.Module:
    """Model factory. 'simple' is the from-scratch Phase 2 baseline;
    'densenet121' is MONAI's 3D DenseNet121 (much larger — 11M vs 72K
    params — so it needs the training script's early-stopping-by-val-AUC
    and benefits from stronger regularization on a dataset this small)."""
    if arch == "simple":
        return SimpleNoduleCNN(dropout=dropout)
    if arch == "densenet121":
        from monai.networks.nets import DenseNet121

        return DenseNet121(spatial_dims=3, in_channels=1, out_channels=2, dropout_prob=dropout)
    raise ValueError(f"Unknown arch: {arch!r}, expected 'simple' or 'densenet121'")


class SimpleNoduleCNN(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),  # 32 -> 16
            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),  # 16 -> 8
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),  # 8 -> 4
            nn.AdaptiveAvgPool3d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)
