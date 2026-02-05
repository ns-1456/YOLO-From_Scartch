"""
Full detector: backbone -> FPN -> head(s). The forward pass is left for you to implement.
This is the core learning part: how features become predictions (cls, objectness, bbox).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .backbone import Backbone
from .fpn import FPN
from .head import DetectionHead


class Detector(nn.Module):
    """
    YOLO-style detector: backbone -> FPN -> detection head(s).
    Forward is a stub: you implement how to produce raw predictions from images.
    """

    def __init__(
        self,
        num_classes: int = 80,
        backbone_name: str = "resnet18",
        fpn_channels: int = 256,
        num_anchors_per_scale: int = 3,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = Backbone(backbone_name, pretrained=False)
        in_ch = self.backbone.out_channels
        self.fpn = FPN(in_ch, fpn_channels)
        # One head per FPN scale (or one shared head; your choice in forward)
        self.heads = nn.ModuleList([
            DetectionHead(fpn_channels, num_classes, num_anchors_per_scale)
            for _ in range(len(in_ch))
        ])

    def forward(self, images: torch.Tensor) -> dict[str, list[torch.Tensor]]:
        # backbone gives 3 feature maps (stride 8, 16, 32)
        features = self.backbone(images)
        # FPN merges them to same channel size
        fpn_out = self.fpn(features)
        # each head predicts cls, objectness, bbox for one scale
        cls_list, obj_list, bbox_list = [], [], []
        for i, feat in enumerate(fpn_out):
            cls_i, obj_i, bbox_i = self.heads[i](feat)
            cls_list.append(cls_i)
            obj_list.append(obj_i)
            bbox_list.append(bbox_i)
        return {"cls": cls_list, "obj": obj_list, "bbox": bbox_list}
