"""The two architectures under comparison.

SmallCNN is written layer by layer (no torchvision architecture, no framework wrapper).
The ResNet-18 arm loads ImageNet weights and retrains only the final layer, so the
difference between the two is the thing being measured: learned-from-scratch features
on ~10k underwater crops vs. transferred ImageNet features.
"""
import torch
import torch.nn as nn
from torchvision import models


def conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    """Conv -> BN -> ReLU -> Conv -> BN -> ReLU -> MaxPool (halves spatial size)."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """4-stage convolutional classifier: 224 -> 112 -> 56 -> 28 -> 14, then global pool + FC."""

    def __init__(self, num_classes: int, width: int = 32, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, width),
            conv_block(width, width * 2),
            conv_block(width * 2, width * 4),
            conv_block(width * 4, width * 8),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(width * 8, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


def resnet18_transfer(num_classes: int, freeze: bool = True, *, pretrained: bool = True) -> nn.Module:
    """ImageNet ResNet-18 with a fresh final layer; backbone frozen unless freeze=False."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    if freeze:
        for p in model.parameters():
            p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)  # new layer: always trainable
    return model


def build_model(name: str, num_classes: int, freeze: bool = True, *, pretrained: bool = True) -> nn.Module:
    if name == "cnn":
        return SmallCNN(num_classes)
    if name == "resnet18":
        return resnet18_transfer(num_classes, freeze=freeze, pretrained=pretrained)
    raise ValueError(f"unknown model {name!r} (expected 'cnn' or 'resnet18')")


def trainable_parameters(model: nn.Module) -> tuple[int, int]:
    """(trainable, total) parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    return sum(p.numel() for p in model.parameters() if p.requires_grad), total
