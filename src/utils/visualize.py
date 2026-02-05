"""
Draw bounding boxes on images. Used by scripts/visualize.py.
"""
from __future__ import annotations

import colorsys
from pathlib import Path

import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def get_colors(n: int) -> list[tuple[int, int, int]]:
    h = np.linspace(0, 1, n, endpoint=False)
    return [tuple(int(x * 255) for x in colorsys.hsv_to_rgb(h[i], 0.8, 1.0)) for i in range(n)]


def draw_boxes(
    image: np.ndarray | torch.Tensor,
    boxes: np.ndarray | torch.Tensor,
    labels: np.ndarray | torch.Tensor | None = None,
    scores: np.ndarray | torch.Tensor | None = None,
    class_names: list[str] | None = None,
    thickness: int = 2,
) -> np.ndarray:
    """
    image: (H, W, 3) uint8 or (3, H, W) float [0,1].
    boxes: (N, 4) xyxy.
    labels: (N,) int. scores: (N,) float. class_names: list of str.
    Returns (H, W, 3) uint8.
    """
    if isinstance(image, torch.Tensor):
        image = image.permute(1, 2, 0).mul(255).byte().numpy()
    if isinstance(boxes, torch.Tensor):
        boxes = boxes.cpu().numpy()
    if labels is not None and isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    if scores is not None and isinstance(scores, torch.Tensor):
        scores = scores.cpu().numpy()
    pil = Image.fromarray(image)
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    except Exception:
        font = ImageFont.load_default()
    n = len(boxes)
    colors = get_colors(max(n, 1))
    for i in range(n):
        x1, y1, x2, y2 = boxes[i]
        c = colors[i % len(colors)]
        draw.rectangle([x1, y1, x2, y2], outline=c, width=thickness)
        parts = []
        if labels is not None:
            lbl = int(labels[i])
            parts.append(class_names[lbl] if class_names and lbl < len(class_names) else str(lbl))
        if scores is not None:
            parts.append(f"{scores[i]:.2f}")
        if parts:
            draw.text((x1, max(0, y1 - 14)), " ".join(parts), fill=c, font=font)
    return np.array(pil)


def save_visualization(
    image: np.ndarray | torch.Tensor,
    boxes: np.ndarray | torch.Tensor,
    labels: np.ndarray | torch.Tensor | None = None,
    scores: np.ndarray | torch.Tensor | None = None,
    class_names: list[str] | None = None,
    out_path: str | Path = "out.jpg",
) -> None:
    out = draw_boxes(image, boxes, labels, scores, class_names)
    Image.fromarray(out).save(out_path)
