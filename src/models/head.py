"""
Detection head: per-scale convolutions for cls logits, objectness, and bbox regression.
The forward pass here is a minimal placeholder; you implement the full head logic in the Detector.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DetectionHead(nn.Module):
    """
    Single-scale detection head: input feature map -> cls (num_classes), objectness (1), bbox (4).
    You will use this (or your own head) inside Detector.forward to produce raw predictions
    that the loss and NMS expect.
    """

    def __init__(self, in_channels: int, num_classes: int, num_anchors: int = 3):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        # One conv per scale in practice; here one shared for simplicity
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )
        self.cls = nn.Conv2d(in_channels, num_anchors * num_classes, 1)
        self.obj = nn.Conv2d(in_channels, num_anchors * 1, 1)
        self.reg = nn.Conv2d(in_channels, num_anchors * 4, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x: (B, C, H, W) -> cls_logits (B, A*num_classes, H, W), obj_logits (B, A, H, W), bbox (B, A*4, H, W).
        """
        x = self.conv(x)
        cls_logits = self.cls(x)
        obj_logits = self.obj(x)
        bbox = self.reg(x)
        return cls_logits, obj_logits, bbox
