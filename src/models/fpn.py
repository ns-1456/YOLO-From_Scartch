"""
FPN neck: top-down + lateral. Reduces backbone multi-scale features to same channels.
Implemented so the model runs; you will implement how the head uses these in the detector forward.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class FPN(nn.Module):
    """
    Feature Pyramid Network: lateral 1x1 convs + top-down 3x3 convs.
    Input: list of feature maps [C3, C4, C5] from backbone.
    Output: list of same-length feature maps with fpn_channels.
    """

    def __init__(self, in_channels: list[int], out_channels: int = 256):
        super().__init__()
        self.out_channels = out_channels
        self.lateral = nn.ModuleList([
            nn.Conv2d(c, out_channels, 1) for c in in_channels
        ])
        self.output = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, 3, padding=1) for _ in in_channels
        ])

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        assert len(features) == len(self.lateral)
        laterals = [l(f) for l, f in zip(self.lateral, features)]
        # Top-down
        out = []
        for i in range(len(laterals) - 1, -1, -1):
            if i == len(laterals) - 1:
                x = laterals[i]
            else:
                up = torch.nn.functional.interpolate(x, size=laterals[i].shape[2:], mode="nearest")
                x = laterals[i] + up
            out.append(self.output[i](x))
        return list(reversed(out))
