"""
Training loop for YOLO-from-scratch. Config, data, optimizer, and loop are implemented.
You implement: model forward and loss computation (see Detector.forward and detection_loss).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import yaml

from .models import Detector
from .data.dataset import get_dataloaders
from .losses.detection_loss import detection_loss


def load_config(path: str | None = None) -> dict:
    path = path or (Path(__file__).resolve().parent.parent / "config" / "default.yaml")
    with open(path) as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--voc_root", type=str, default=None, help="Pascal VOC root (default from config); data downloads here")
    parser.add_argument("--coco_root", type=str, default=None, help="COCO root; if unset and no voc_root, use synthetic")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = load_config(args.config)
    # Overrides
    if args.voc_root is not None:
        cfg["data"]["voc_root"] = args.voc_root
    if args.coco_root is not None:
        cfg["data"]["coco_root"] = args.coco_root
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["train"]["lr"] = args.lr

    device = torch.device(args.device)
    img_size = cfg["data"].get("img_size", 416)
    batch_size = cfg["data"].get("batch_size", 16)
    num_workers = cfg["data"].get("num_workers", 4)
    voc_root = cfg["data"].get("voc_root")
    coco_root = cfg["data"].get("coco_root")
    train_ann = cfg["data"].get("train_ann", "annotations/instances_train2017.json")
    val_ann = cfg["data"].get("val_ann", "annotations/instances_val2017.json")
    use_voc_2012 = cfg["data"].get("use_voc_2012", True)
    download = cfg["data"].get("download", True)

    train_loader, val_loader = get_dataloaders(
        voc_root=voc_root,
        coco_root=coco_root,
        train_ann=train_ann,
        val_ann=val_ann,
        img_size=img_size,
        batch_size=batch_size,
        num_workers=num_workers,
        max_train=500,
        max_val=100,
        use_voc_2012=use_voc_2012,
        download=download,
    )

    num_classes = cfg["model"].get("num_classes", 20)
    backbone = cfg["model"].get("backbone", "resnet18")
    fpn_channels = cfg["model"].get("fpn_channels", 256)
    model = Detector(
        num_classes=num_classes,
        backbone_name="resnet18" if "resnet" in str(backbone).lower() else "resnet18",
        fpn_channels=fpn_channels,
        num_anchors_per_scale=3,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["train"].get("lr", 1e-3),
        weight_decay=cfg["train"].get("weight_decay", 5e-4),
    )
    epochs = cfg["train"].get("epochs", 30)
    log_interval = cfg["train"].get("log_interval", 20)
    checkpoint_dir = Path(cfg["train"].get("checkpoint_dir", "checkpoints"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Anchors for loss (per scale) — match your model's scales
    anchors = [(32, 32), (64, 64), (128, 128)]  # example; use cfg["model"]["anchor_scales"] if needed
    loss_cfg = cfg.get("loss", {})

    global_step = 0
    for epoch in range(epochs):
        model.train()
        for batch_idx, (images, targets) in enumerate(train_loader):
            images = images.to(device)
            optimizer.zero_grad()

            predictions = model(images)
            loss, loss_dict = detection_loss(
                predictions, targets, num_classes, anchors, img_size,
                cls_weight=loss_cfg.get("cls_weight", 1.0),
                obj_weight=loss_cfg.get("obj_weight", 1.0),
                reg_weight=loss_cfg.get("reg_weight", 5.0),
                bbox_loss=loss_cfg.get("bbox_loss", "giou"),
            )
            loss.backward()
            optimizer.step()

            global_step += 1
            if batch_idx % log_interval == 0:
                print(f"epoch {epoch} step {global_step} loss {loss.item():.4f} {loss_dict}")

        # Optional: save checkpoint every epoch
        ckpt_path = checkpoint_dir / f"epoch_{epoch}.pt"
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict()}, ckpt_path)

    print("Training finished.")


if __name__ == "__main__":
    main()
