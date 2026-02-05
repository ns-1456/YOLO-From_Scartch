"""
Backbone: multi-scale feature extraction. Uses torchvision ResNet; you can replace with your own.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import resnet18, resnet34, ResNet
from torchvision.models.resnet import BasicBlock


def _resnet_backbone(name: str = "resnet18", pretrained: bool = False) -> nn.Module:
    if name == "resnet18":
        m = resnet18(weights="DEFAULT" if pretrained else None)
    elif name == "resnet34":
        m = resnet34(weights="DEFAULT" if pretrained else None)
    else:
        m = resnet18(weights=None)
    # Remove avgpool and fc
    m.avgpool = nn.Identity()
    m.fc = nn.Identity()
    return m


class Backbone(nn.Module):
    """
    ResNet backbone that returns multi-scale features (C3, C4, C5).
    Strides: 8, 16, 32. You will feed these into FPN and then the detection head.
    """

    def __init__(self, name: str = "resnet18", pretrained: bool = False):
        super().__init__()
        self.body = _resnet_backbone(name, pretrained)
        self.out_channels = [128, 256, 512] if "18" in name or "34" in name else [512, 1024, 2048]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        # ResNet: stem -> layer1 (C2) -> layer2 (C3) -> layer3 (C4) -> layer4 (C5)
        x = self.body.conv1(x)
        x = self.body.bn1(x)
        x = self.body.relu(x)
        x = self.body.maxpool(x)
        c2 = self.body.layer1(x)   # 1/4
        c3 = self.body.layer2(c2)  # 1/8
        c4 = self.body.layer3(c3)   # 1/16
        c5 = self.body.layer4(c4)   # 1/32
        return [c3, c4, c5]
