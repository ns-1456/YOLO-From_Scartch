"""
Pascal VOC detection dataset using torchvision. Full train/val; use with A100/Colab.
"""
from __future__ import annotations

from pathlib import Path

import torch
import numpy as np
from torch.utils.data import Dataset, ConcatDataset
from torchvision.datasets import VOCDetection
from PIL import Image


# Pascal VOC 20 classes (alphabetical, 0-indexed)
VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]
VOC_NUM_CLASSES = 20


def _parse_voc_annotation(ann: dict) -> tuple[list[list[float]], list[int]]:
    """Parse VOC annotation dict (torchvision returns annotation -> object list/dict) into boxes (xyxy) and labels (0-19)."""
    boxes = []
    labels = []
    annotation = ann.get("annotation", ann)
    objs = annotation.get("object", [])
    if not isinstance(objs, list):
        objs = [objs] if objs else []
    for obj in objs:
        name = obj.get("name", "")
        if name not in VOC_CLASSES:
            continue
        bnd = obj.get("bndbox", {})
        try:
            xmin = float(bnd.get("xmin", 0))
            ymin = float(bnd.get("ymin", 0))
            xmax = float(bnd.get("xmax", 0))
            ymax = float(bnd.get("ymax", 0))
        except (TypeError, ValueError):
            continue
        if xmax <= xmin or ymax <= ymin:
            continue
        boxes.append([xmin, ymin, xmax, ymax])
        labels.append(VOC_CLASSES.index(name))
    return boxes, labels


class PascalVOCDataset(Dataset):
    """
    Pascal VOC detection: wraps torchvision VOCDetection, returns (image_tensor, target_dict).
    target_dict: boxes (N, 4) xyxy, labels (N,), num_boxes.
    Supports download=True for Colab (downloads to root).
    """

    def __init__(
        self,
        root: str,
        year: str = "2007",
        image_set: str = "train",
        img_size: int = 416,
        download: bool = True,
    ):
        self.root = Path(root)
        self.img_size = img_size
        self.voc = VOCDetection(
            str(self.root),
            year=year,
            image_set=image_set,
            download=download,
        )

    def __len__(self) -> int:
        return len(self.voc)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict]:
        pil_img, ann = self.voc[idx]
        img = np.array(pil_img)
        h, w = img.shape[:2]
        boxes_list, labels_list = _parse_voc_annotation(ann)
        # Resize image and scale boxes
        img_t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        img_t = torch.nn.functional.interpolate(
            img_t.unsqueeze(0),
            size=(self.img_size, self.img_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        sx = self.img_size / w
        sy = self.img_size / h
        boxes = []
        for (x1, y1, x2, y2) in boxes_list:
            boxes.append([x1 * sx, y1 * sy, x2 * sx, y2 * sy])
        boxes_t = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros(0, 4)
        labels_t = torch.tensor(labels_list, dtype=torch.long) if labels_list else torch.zeros(0, dtype=torch.long)
        targets = {"boxes": boxes_t, "labels": labels_t, "num_boxes": len(boxes)}
        return img_t, targets


def get_voc_train_val(
    root: str,
    img_size: int = 416,
    batch_size: int = 16,
    num_workers: int = 4,
    download: bool = True,
    use_2012: bool = True,
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Full Pascal VOC train and val loaders.
    Train: VOC2007 trainval + VOC2012 trainval (if use_2012), else VOC2007 trainval only.
    Val: VOC2007 test.
    """
    from .dataset import _collate_fn

    train_2007 = PascalVOCDataset(root, year="2007", image_set="trainval", img_size=img_size, download=download)
    val_ds = PascalVOCDataset(root, year="2007", image_set="test", img_size=img_size, download=download)
    if use_2012:
        train_2012 = PascalVOCDataset(root, year="2012", image_set="trainval", img_size=img_size, download=download)
        train_ds = ConcatDataset([train_2007, train_2012])
    else:
        train_ds = train_2007

    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=_collate_fn,
        pin_memory=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_collate_fn,
        pin_memory=True,
    )
    return train_loader, val_loader
