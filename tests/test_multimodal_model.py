import pytest
import torch

from src.models.multimodal import MultimodalCNN


def test_multimodal_cnn_forward_and_backward():
    model = MultimodalCNN(n_tabular_features=4, n_classes=3)
    mri = torch.randn(2, 1, 32, 32, 32)
    tabular = torch.randn(2, 4)

    logits = model(mri, tabular)
    assert logits.shape == (2, 3)
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 2])).backward()  # pyright: ignore[reportUnknownMemberType]
    assert model.classifier.weight.grad is not None


def test_multimodal_cnn_rejects_mismatched_batches():
    model = MultimodalCNN(n_tabular_features=4, n_classes=3)
    with pytest.raises(ValueError, match="batch sizes must match"):
        model(torch.randn(2, 1, 32, 32, 32), torch.randn(1, 4))
