"""
Box utilities: IoU, GIoU, NMS, and anchor encode/decode.
Use these in the loss and in inference; implement the model forward and loss computation yourself.
"""
from __future__ import annotations

import torch


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """
    IoU between two sets of boxes. Format xyxy (x1, y1, x2, y2).
    boxes1: (N, 4), boxes2: (M, 4) -> (N, M).
    """
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter
    return inter / (union + eps)


def box_giou(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """
    GIoU between two sets of boxes (xyxy). (N, 4) vs (M, 4) -> (N, M).
    Returns GIoU in [-1, 1]; loss = 1 - giou for minimization.
    """
    iou = box_iou(boxes1, boxes2)
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    lt = torch.min(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.max(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    enclosing = wh[:, :, 0] * wh[:, :, 1] + eps
    inter_lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    inter_rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    inter_wh = (inter_rb - inter_lt).clamp(min=0)
    inter = inter_wh[:, :, 0] * inter_wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter + eps
    giou = iou - (enclosing - union) / enclosing
    return giou.clamp(-1, 1)


def _xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """(N, 4) xywh -> xyxy."""
    x, y, w, h = boxes.unbind(-1)
    return torch.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], dim=-1)


def _xyxy_to_xywh(boxes: torch.Tensor) -> torch.Tensor:
    """(N, 4) xyxy -> xywh (center x, y, w, h)."""
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack([(x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1).clamp(min=1e-4), (y2 - y1).clamp(min=1e-4)], dim=-1)


def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float, max_det: int | None = None) -> torch.Tensor:
    """
    Per-class NMS. boxes (N, 4) xyxy, scores (N,) -> kept indices (LongTensor).
    """
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)
    keep = torch.ops.torchvision.nms(boxes.float(), scores.float(), iou_threshold)
    if max_det is not None and len(keep) > max_det:
        keep = keep[:max_det]
    return keep


def nms_per_class(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    class_ids: torch.Tensor,
    iou_threshold: float,
    max_det_per_class: int | None = None,
) -> torch.Tensor:
    """
    NMS per class. boxes (N, 4), scores (N,), class_ids (N,) -> kept indices.
    """
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)
    out = []
    for c in class_ids.unique():
        mask = class_ids == c
        idx = torch.where(mask)[0]
        b, s = boxes[idx], scores[idx]
        k = nms(b, s, iou_threshold, max_det_per_class)
        out.append(idx[k])
    return torch.cat(out, dim=0) if out else torch.zeros(0, dtype=torch.long, device=boxes.device)


def encode_boxes_relative(
    gt_xywh: torch.Tensor,
    anchor_xywh: torch.Tensor,
    eps: float = 1e-4,
) -> torch.Tensor:
    """
    Encode GT boxes (center xy, wh) as offsets relative to anchors.
    gt_xywh (N, 4), anchor_xywh (N, 4) -> (N, 4) dx, dy, dw, dh.
    """
    gx, gy, gw, gh = gt_xywh.unbind(-1)
    ax, ay, aw, ah = anchor_xywh.unbind(-1)
    dx = (gx - ax) / (aw + eps)
    dy = (gy - ay) / (ah + eps)
    dw = torch.log((gw / (aw + eps)).clamp(min=1e-4))
    dh = torch.log((gh / (ah + eps)).clamp(min=1e-4))
    return torch.stack([dx, dy, dw, dh], dim=-1)


def decode_boxes_relative(
    offsets: torch.Tensor,
    anchor_xywh: torch.Tensor,
    eps: float = 1e-4,
) -> torch.Tensor:
    """
    Decode predicted offsets (dx, dy, dw, dh) to center xywh using anchors.
    offsets (N, 4), anchor_xywh (N, 4) -> (N, 4) xywh.
    """
    dx, dy, dw, dh = offsets.unbind(-1)
    ax, ay, aw, ah = anchor_xywh.unbind(-1)
    pw = (aw + eps) * dw.exp()
    ph = (ah + eps) * dh.exp()
    px = ax + (aw + eps) * dx
    py = ay + (ah + eps) * dy
    return torch.stack([px, py, pw, ph], dim=-1)


def xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """(..., 4) xywh -> xyxy."""
    return _xywh_to_xyxy(boxes)


def xyxy_to_xywh(boxes: torch.Tensor) -> torch.Tensor:
    """(..., 4) xyxy -> xywh."""
    return _xyxy_to_xywh(boxes)
