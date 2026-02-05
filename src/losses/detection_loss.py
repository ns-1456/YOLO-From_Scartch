"""
Detection loss: anchor assignment, GIoU for bbox, CE for class, BCE for objectness.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..utils.boxes import (
    box_giou,
    encode_boxes_relative,
    decode_boxes_relative,
    xyxy_to_xywh,
    xywh_to_xyxy,
)


# strides for our 3 scales (C3, C4, C5 from backbone)
STRIDES = [8, 16, 32]


def detection_loss(
    predictions: dict[str, list[torch.Tensor]],
    targets: list[dict],
    num_classes: int,
    anchors: list[tuple[float, float]],
    img_size: int,
    cls_weight: float = 1.0,
    obj_weight: float = 1.0,
    reg_weight: float = 5.0,
    bbox_loss: str = "giou",
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    predictions: "cls", "obj", "bbox" each list of 3 tensors (one per scale).
    targets: list of dicts with "boxes" (N, 4) xyxy and "labels" (N,) per image.
    anchors: list of (w, h) for each scale - we use same 3 anchors per scale.
    """
    device = predictions["bbox"][0].device
    num_anchors = len(anchors)
    # anchors e.g. [(32,32), (64,64), (128,128)] - same 3 at each scale
    anchor_wh = [tuple(a) if isinstance(a, (list, tuple)) else (a, a) for a in anchors]

    total_cls = 0.0
    total_obj = 0.0
    total_bbox = 0.0
    n_pos = 0

    for scale_idx in range(3):
        pred_cls = predictions["cls"][scale_idx]   # (B, A*C, H, W)
        pred_obj = predictions["obj"][scale_idx]   # (B, A, H, W)
        pred_bbox = predictions["bbox"][scale_idx]   # (B, A*4, H, W)
        B, _, H, W = pred_cls.shape
        stride = STRIDES[scale_idx]

        # build target tensors (all zeros = no object)
        target_cls = torch.full((B, num_anchors, H, W), -1, device=device, dtype=torch.long)
        target_obj = torch.zeros(B, num_anchors, H, W, device=device)
        target_bbox = torch.zeros(B, num_anchors, 4, H, W, device=device)
        target_bbox_xywh = torch.zeros(B, num_anchors, 4, H, W, device=device)  # for GIoU

        # assign each GT to an anchor in this scale
        for b in range(B):
            boxes_xyxy = targets[b]["boxes"]  # (N, 4)
            labels = targets[b]["labels"]     # (N,)
            if boxes_xyxy.numel() == 0:
                continue
            boxes_xyxy = boxes_xyxy.to(device)
            labels = labels.to(device)
            boxes_xywh = xyxy_to_xywh(boxes_xyxy)
            N = boxes_xyxy.size(0)
            cx = boxes_xywh[:, 0]
            cy = boxes_xywh[:, 1]
            # cell index
            cell_ix = (cx / stride).long().clamp(0, W - 1)
            cell_iy = (cy / stride).long().clamp(0, H - 1)
            # anchor center at that cell
            anchor_cx = (cell_ix.float() + 0.5) * stride
            anchor_cy = (cell_iy.float() + 0.5) * stride
            for n in range(N):
                gt_xywh = boxes_xywh[n : n + 1]  # (1, 4)
                gt_xyxy = boxes_xyxy[n : n + 1]
                iy, ix = cell_iy[n].item(), cell_ix[n].item()
                # best anchor at this cell by IoU (simplified: by area overlap)
                best_a = 0
                best_iou = -1.0
                for a in range(num_anchors):
                    aw, ah = anchor_wh[a]
                    anc_xywh = torch.tensor(
                        [[anchor_cx[n].item(), anchor_cy[n].item(), aw, ah]],
                        device=device, dtype=torch.float32
                    )
                    anc_xyxy = xywh_to_xyxy(anc_xywh)
                    iou = box_giou(gt_xyxy, anc_xyxy).item()
                    if iou > best_iou:
                        best_iou = iou
                        best_a = a
                target_cls[b, best_a, iy, ix] = labels[n]
                target_obj[b, best_a, iy, ix] = 1.0
                anc_xywh = torch.tensor(
                    [[anchor_cx[n].item(), anchor_cy[n].item(), anchor_wh[best_a][0], anchor_wh[best_a][1]]],
                    device=device, dtype=torch.float32
                )
                off = encode_boxes_relative(gt_xywh, anc_xywh)
                target_bbox[b, best_a, :, iy, ix] = off.squeeze(0)
                target_bbox_xywh[b, best_a, :, iy, ix] = gt_xywh.squeeze(0)
                n_pos += 1

        # reshape predictions to (B, A, ..., H, W)
        pred_cls = pred_cls.view(B, num_anchors, num_classes, H, W)
        pred_bbox = pred_bbox.view(B, num_anchors, 4, H, W)

        # classification: CE only on positive cells
        pos_mask = target_obj == 1
        if pos_mask.any():
            pred_cls_flat = pred_cls.permute(0, 1, 3, 4, 2).reshape(-1, num_classes)
            target_cls_flat = target_cls.reshape(-1)
            keep = target_cls_flat >= 0
            if keep.any():
                total_cls += F.cross_entropy(pred_cls_flat[keep], target_cls_flat[keep])

        # objectness: BCE everywhere (positive=1, negative=0)
        total_obj += F.binary_cross_entropy_with_logits(pred_obj, target_obj, reduction="mean")

        # bbox: GIoU only on positive cells (decode pred using anchor at each cell)
        if pos_mask.any():
            anc_per_cell = torch.zeros(B, num_anchors, 4, H, W, device=device)
            for a in range(num_anchors):
                ys = (torch.arange(H, device=device).float() + 0.5) * stride
                xs = (torch.arange(W, device=device).float() + 0.5) * stride
                yy, xx = torch.meshgrid(ys, xs, indexing="ij")
                anc_per_cell[:, a, 0] = xx.unsqueeze(0)
                anc_per_cell[:, a, 1] = yy.unsqueeze(0)
                anc_per_cell[:, a, 2] = anchor_wh[a][0]
                anc_per_cell[:, a, 3] = anchor_wh[a][1]
            anc_flat = anc_per_cell.permute(0, 1, 3, 4, 2).reshape(-1, 4)
            pred_offsets = pred_bbox.permute(0, 1, 3, 4, 2).reshape(-1, 4)
            pred_xywh = decode_boxes_relative(pred_offsets, anc_flat)
            pred_xyxy = xywh_to_xyxy(pred_xywh)
            tgt_xyxy = xywh_to_xyxy(target_bbox_xywh.permute(0, 1, 3, 4, 2).reshape(-1, 4))
            pos_flat = pos_mask.reshape(-1)
            if pos_flat.sum() > 0:
                pred_pos = pred_xyxy[pos_flat]
                tgt_pos = tgt_xyxy[pos_flat]
                giou = box_giou(pred_pos, tgt_pos).diag()
                total_bbox += (1 - giou).mean()

    n_scales = 3
    loss_cls = total_cls / n_scales if total_cls != 0 else pred_cls.new_tensor(0.0)
    loss_obj = total_obj / n_scales
    loss_bbox = total_bbox / n_scales if total_bbox != 0 else pred_cls.new_tensor(0.0)
    total_loss = cls_weight * loss_cls + obj_weight * loss_obj + reg_weight * loss_bbox
    return total_loss, {"loss_cls": loss_cls.item(), "loss_obj": loss_obj.item(), "loss_bbox": loss_bbox.item()}
