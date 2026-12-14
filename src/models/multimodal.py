"""Small multimodal 3D CNN baseline for smoke testing."""
from __future__ import annotations

import torch
from torch import nn


class MultimodalCNN(nn.Module):
    """Fuse a single-channel MRI volume with tabular features into class logits."""

    def __init__(self, n_tabular_features: int = 4, n_classes: int = 3) -> None:
        super().__init__()
        if n_tabular_features < 1:
            raise ValueError("n_tabular_features must be positive")
        if n_classes < 2:
            raise ValueError("n_classes must be at least 2")
        self.n_tabular_features = n_tabular_features
        self.mri_encoder = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(8),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            nn.Conv3d(8, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            nn.Conv3d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
        )
        self.tabular_encoder = nn.Sequential(
            nn.Linear(n_tabular_features, 16),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(32 + 16, n_classes)

    def forward(self, mri: torch.Tensor, tabular: torch.Tensor) -> torch.Tensor:
        if mri.ndim != 5 or mri.shape[1] != 1:
            raise ValueError("mri must have shape (batch, 1, depth, height, width)")
        if tabular.ndim != 2 or tabular.shape[1] != self.n_tabular_features:
            raise ValueError(
                f"tabular must have shape (batch, {self.n_tabular_features})"
            )
        if mri.shape[0] != tabular.shape[0]:
            raise ValueError("mri and tabular batch sizes must match")

        image_features = self.mri_encoder(mri)
        tabular_features = self.tabular_encoder(tabular)
        return self.classifier(torch.cat((image_features, tabular_features), dim=1))
