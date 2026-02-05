# Plan: End-to-End Object Detection with YOLO From Scratch

Build a YOLO-style object detector from scratch in PyTorch: anchor-based detection, FPN-style multi-scale features, NMS, and IoU-based losses. Train on COCO and target mAP 0.45. Include data augmentation and bounding-box visualization.

## Requirements

- Anchor-based detection (predefined anchors, offset regression per scale).
- Multi-scale feature maps (FPN-style) for small, medium, and large objects.
- Non-maximum suppression (NMS) for post-processing.
- IoU-based loss functions (e.g. IoU/GIoU for bbox; classification + objectness).
- COCO dataset integration (train/val).
- Data augmentation pipeline (flip, color jitter, mosaic, etc.).
- Bounding-box visualization tools for images and predictions.
- Target: **mAP 0.45** on COCO.

## Scope

- **In:** Single-stage detector, PyTorch, COCO only, standard metrics (mAP, IoU).
- **Out:** Video tracking, other datasets, deployment/export (can be added later).

## Files and Entry Points

- `config/default.yaml` — model, data, train, loss, inference settings.
- `src/models/` — backbone (e.g. ResNet/Darknet), FPN neck, detection head, full detector.
- `src/data/` — COCO dataset class, augmentation pipeline, dataloaders.
- `src/losses/` — IoU/GIoU bbox loss, classification loss, objectness loss, combined loss.
- `src/utils/` — IoU/NMS helpers, COCO mAP evaluation, bounding-box visualization.
- `src/train.py` — training loop, validation, checkpointing.
- `scripts/train.sh` (or `scripts/run_train.py`) — entry to run training.
- `scripts/eval.py` — run evaluation and report mAP.
- `scripts/visualize.py` — demo script for bounding-box visualization.

## Data Model / API

- **Anchors:** List of (width, height) per scale; config-driven.
- **Labels:** COCO format (image_id, category_id, bbox [x,y,w,h], area, etc.).
- **Model output:** Per-scale tensors: (B, num_anchors, H, W) for cls logits, objectness, bbox offsets (dx, dy, dw, dh); decode to (x1, y1, x2, y2) for NMS and evaluation.
- **Config:** YAML; override via env or CLI for `coco_root`, batch size, etc.

## Action Items

- [ ] **Backbone** — Implement or wrap ResNet (or Darknet-style) feature extractor; output multi-scale feature maps (e.g. C3, C4, C5).
- [ ] **FPN neck** — Build FPN: top-down + lateral connections, output 3 scales with same channel dim (e.g. 256).
- [ ] **Detection head** — Per-scale conv layers: cls logits (num_classes), objectness (1), bbox regression (4). Anchor assignment per cell.
- [ ] **Anchors** — Define anchor sizes per scale; implement anchor assignment and encoding/decoding (center xy, wh) for targets and predictions.
- [ ] **Data pipeline** — COCO dataset loader (train/val), resize to fixed size, augmentation (horizontal flip, color jitter, optional mosaic), bbox format handling.
- [ ] **IoU-based loss** — Implement IoU and GIoU for boxes; combine with classification CE and objectness BCE; weight by config (cls_weight, obj_weight, reg_weight).
- [ ] **NMS** — Per-class NMS: input (boxes, scores), IoU threshold from config; return kept indices and capped max_detections.
- [ ] **Training loop** — Load config, build model/data/optimizer/scheduler; train with combined loss; validation every N epochs; save best by mAP.
- [ ] **Evaluation** — Run model on COCO val; decode boxes, NMS; use pycocotools for mAP @0.5:0.95 and @0.5; log mAP 0.45 target.
- [ ] **Visualization** — Draw GT and predicted boxes on images (class labels, colors); script to run on a few val images or folder.

## Testing and Validation

- Unit tests: IoU/GIoU for known boxes; NMS on synthetic boxes; anchor encode/decode round-trip.
- Overfit a small subset (e.g. 100 images) to verify loss decreases and predictions align with labels.
- Run full val evaluation and compare mAP with target 0.45; tune hyperparameters (lr, augmentation, anchor sizes) as needed.

## Risks and Edge Cases

- COCO size: ensure sufficient disk and RAM; use workers and prefetch to avoid I/O bottleneck.
- Anchor design: poor aspect ratios or scales can hurt mAP; consider clustering on COCO or standard presets.
- NMS threshold: too low removes valid boxes; too high keeps duplicates; 0.45 is a common default.
- mAP 0.45 may require many epochs and careful augmentation; consider learning-rate warmup and cosine schedule.

## Open Questions

- Backbone choice: ResNet50 vs custom Darknet-style for resume narrative (e.g. “building representations for robotic systems”).
- Whether to include DIOU/CIOU in addition to GIoU in the first version.
