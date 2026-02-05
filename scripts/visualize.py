#!/usr/bin/env python3
"""
Run the detector on a few images and save visualizations. Uses synthetic images if no paths given.
Once you implement Detector.forward, this will draw predicted boxes (or GT for demo).
"""
import argparse
import sys
from pathlib import Path

import torch

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import Detector
from src.data.dataset import SyntheticDetectionDataset
from src.utils.visualize import save_visualization


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint")
    parser.add_argument("--out_dir", type=str, default="vis_out", help="Output directory")
    parser.add_argument("--num_images", type=int, default=5)
    parser.add_argument("--img_size", type=int, default=416)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = Detector(num_classes=3, backbone_name="resnet18", fpn_channels=256, num_anchors_per_scale=3)
    if args.checkpoint and Path(args.checkpoint).exists():
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        if "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
        else:
            model.load_state_dict(ckpt, strict=False)
    model = model.to(args.device)
    model.eval()

    dataset = SyntheticDetectionDataset(args.num_images, args.img_size, max_boxes_per_image=5, num_classes=3)
    for i in range(min(args.num_images, len(dataset))):
        img, targets = dataset[i]
        img_np = img.permute(1, 2, 0).mul(255).byte().numpy()
        boxes = targets["boxes"]
        labels = targets["labels"]
        # Draw GT boxes (model forward not implemented yet, so we visualize GT)
        save_visualization(
            img_np,
            boxes,
            labels=labels,
            scores=None,
            class_names=["0", "1", "2"],
            out_path=out_dir / f"sample_{i}.jpg",
        )
    print(f"Saved {args.num_images} images to {out_dir}. Implement Detector.forward to draw predictions.")


if __name__ == "__main__":
    main()
