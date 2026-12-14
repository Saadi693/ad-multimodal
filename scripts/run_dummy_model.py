#!/usr/bin/env python
"""Run one training step of the multimodal model on random dummy tensors."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.multimodal import MultimodalCNN


def main() -> int:
    torch.manual_seed(42)
    batch_size = 2
    model = MultimodalCNN(n_tabular_features=4, n_classes=3)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    mri = torch.randn(batch_size, 1, 32, 32, 32)
    tabular = torch.randn(batch_size, 4)
    labels = torch.randint(0, 3, (batch_size,))

    model.train()
    optimizer.zero_grad()
    logits = model(mri, tabular)
    loss = criterion(logits, labels)
    loss.backward()
    optimizer.step()

    print(f"device: CPU")
    print(f"logits shape: {tuple(logits.shape)}")
    print(f"dummy labels: {labels.tolist()}")
    print(f"loss: {loss.item():.4f}")
    print("backward + optimizer step: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
