#!/usr/bin/env python3
"""
Run evaluation: load checkpoint, run on val set, compute mAP (when you implement forward + NMS).
Until then, runs a quick sanity check on the dataloader and model scaffold.
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import Detector
from src.data.dataset import get_dataloaders


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--voc_root", type=str, default="./data/voc", help="Pascal VOC root (default)")
    parser.add_argument("--coco_root", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_val", type=int, default=100)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    _, val_loader = get_dataloaders(
        voc_root=args.voc_root,
        coco_root=args.coco_root,
        img_size=416,
        batch_size=args.batch_size,
        max_val=args.max_val,
    )
    model = Detector(num_classes=20, backbone_name="resnet18", fpn_channels=256).to(args.device)
    if args.checkpoint and Path(args.checkpoint).exists():
        ckpt = torch.load(args.checkpoint, map_location=args.device)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
    model.eval()

    num_batches = 0
    with torch.no_grad():
        for images, targets in val_loader:
            images = images.to(args.device)
            try:
                out = model(images)
                print("Model forward returned keys:", list(out.keys()) if isinstance(out, dict) else type(out))
            except NotImplementedError as e:
                print("Model.forward not implemented yet:", e)
            num_batches += 1
            if num_batches >= 2:
                break
    print("Eval scaffold done. Implement Detector.forward and NMS/decoding to compute mAP.")


if __name__ == "__main__":
    main()
