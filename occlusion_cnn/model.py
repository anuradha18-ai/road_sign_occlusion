"""Dual-head CNN: shared convolutional trunk, one head for sign class and one
for binary occlusion."""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn


class ModelOutput(NamedTuple):
    class_logits: torch.Tensor  # (B, num_classes)
    occlusion_logit: torch.Tensor  # (B,)  -> sigmoid gives P(occluded)


def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class OcclusionAwareCNN(nn.Module):
    def __init__(self, num_classes: int, width_mult: float = 1.0, dropout: float = 0.3):
        super().__init__()
        widths = [max(8, int(w * width_mult)) for w in (32, 64, 128, 256)]
        channels = [3, *widths]
        self.trunk = nn.Sequential(
            *[_conv_block(channels[i], channels[i + 1]) for i in range(len(widths))],
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        feat = widths[-1]
        self.class_head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(feat, feat // 2), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(feat // 2, num_classes),
        )
        self.occlusion_head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(feat, feat // 4), nn.ReLU(inplace=True), nn.Linear(feat // 4, 1),
        )

    def forward(self, x: torch.Tensor) -> ModelOutput:
        features = self.trunk(x)
        return ModelOutput(self.class_head(features), self.occlusion_head(features).squeeze(1))
