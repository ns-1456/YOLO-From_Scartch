"""
Dataset and dataloader for detection. Supports COCO (when coco_root is set) or a tiny synthetic set for testing.
You focus on the model and loss; this is here so training runs without manual data setup.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np


def _collate_fn(batch: list) -> tuple[torch.Tensor, list[dict]]:
    """Collate (image, targets) list into batched image tensor and list of target dicts."""
    images = torch.stack([b[0] for b in batch])
    targets = [b[1] for b in batch]
    return images, targets


class SyntheticDetectionDataset(Dataset):
    """
    Tiny synthetic dataset: random images and random boxes. Use when you don't have COCO.
    Returns (image_tensor, target_dict) with keys: boxes (N, 4) xyxy, labels (N,), num_boxes.
    """

    def __init__(
        self,
        num_images: int = 200,
        img_size: int = 416,
        max_boxes_per_image: int = 10,
        num_classes: int = 3,
    ):
        self.num_images = num_images
        self.img_size = img_size
        self.max_boxes = max_boxes_per_image
        self.num_classes = num_classes

    def __len__(self) -> int:
        return self.num_images

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict]:
        rng = random.Random(idx)
        # Random RGB image
        img = torch.from_numpy(
            np.random.randint(0, 255, (self.img_size, self.img_size, 3), dtype=np.uint8)
        ).permute(2, 0, 1).float() / 255.0
        n = rng.randint(1, self.max_boxes)
        w = self.img_size
        h = self.img_size
        boxes = []
        labels = []
        for _ in range(n):
            x1 = rng.randint(0, w - 32)
            y1 = rng.randint(0, h - 32)
            x2 = min(x1 + rng.randint(16, 128), w)
            y2 = min(y1 + rng.randint(16, 128), h)
            boxes.append([x1, y1, x2, y2])
            labels.append(rng.randint(0, self.num_classes - 1))
        boxes_t = torch.tensor(boxes, dtype=torch.float32)
        labels_t = torch.tensor(labels, dtype=torch.long)
        targets = {"boxes": boxes_t, "labels": labels_t, "num_boxes": n}
        return img, targets


class COCODetectionDataset(Dataset):
    """
    COCO detection dataset. Expects coco_root with images and annotations.
    If coco_root is missing or annotation file not found, use SyntheticDetectionDataset instead.
    """

    def __init__(
        self,
        coco_root: str,
        ann_file: str,
        img_size: int = 416,
        max_images: int | None = None,
        split: str = "train",
    ):
        self.coco_root = Path(coco_root)
        self.ann_file = ann_file
        self.img_size = img_size
        self.max_images = max_images
        self.split = split
        self._load_annotations()

    def _load_annotations(self) -> None:
        ann_path = self.coco_root / self.ann_file
        if not ann_path.exists():
            self.coco = None
            self.ids = []
            return
        try:
            from pycocotools.coco import COCO
            self.coco = COCO(str(ann_path))
            self.ids = list(self.coco.imgs.keys())
            if self.max_images is not None:
                self.ids = self.ids[: self.max_images]
        except Exception:
            self.coco = None
            self.ids = []

    def __len__(self) -> int:
        return len(self.ids) if self.ids else 0

    def _get_image_path(self, img_id: int) -> Path:
        info = self.coco.loadImgs(img_id)[0]
        return self.coco_root / info["file_name"]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict]:
        img_id = self.ids[idx]
        path = self._get_image_path(img_id)
        img = Image.open(path).convert("RGB")
        img = np.array(img)
        h, w = img.shape[:2]
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        # Resize to img_size (simple letterbox or resize)
        img = torch.nn.functional.interpolate(
            img.unsqueeze(0),
            size=(self.img_size, self.img_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)
        boxes = []
        labels = []
        for a in anns:
            if a.get("iscrowd", 0):
                continue
            x, y, bw, bh = a["bbox"]
            x1 = x
            y1 = y
            x2 = x + bw
            y2 = y + bh
            # Scale to resized image
            sx = self.img_size / w
            sy = self.img_size / h
            x1, x2 = x1 * sx, x2 * sx
            y1, y2 = y1 * sy, y2 * sy
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(a["category_id"] - 1)  # COCO 1-indexed
        boxes_t = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros(0, 4)
        labels_t = torch.tensor(labels, dtype=torch.long) if labels else torch.zeros(0, dtype=torch.long)
        targets = {"boxes": boxes_t, "labels": labels_t, "num_boxes": len(boxes)}
        return img, targets


def get_dataloaders(
    coco_root: str | None = None,
    voc_root: str | None = None,
    train_ann: str = "annotations/instances_train2017.json",
    val_ann: str = "annotations/instances_val2017.json",
    img_size: int = 416,
    batch_size: int = 8,
    num_workers: int = 0,
    max_train: int | None = 500,
    max_val: int | None = 100,
    use_voc_2012: bool = True,
    download: bool = True,
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Return (train_loader, val_loader).
    If voc_root is set: full Pascal VOC (2007 trainval + 2012 trainval for train, 2007 test for val); download if needed.
    Else if coco_root exists: COCO. Else: synthetic.
    """
    if voc_root is not None:
        from .voc import get_voc_train_val
        return get_voc_train_val(
            root=voc_root,
            img_size=img_size,
            batch_size=batch_size,
            num_workers=num_workers,
            download=download,
            use_2012=use_voc_2012,
        )
    if coco_root and os.path.isdir(coco_root):
        train_ds = COCODetectionDataset(coco_root, train_ann, img_size, max_train, "train")
        val_ds = COCODetectionDataset(coco_root, val_ann, img_size, max_val, "val")
        if len(train_ds) == 0:
            train_ds = SyntheticDetectionDataset(500, img_size, 10, 80)
            val_ds = SyntheticDetectionDataset(100, img_size, 10, 80)
    else:
        train_ds = SyntheticDetectionDataset(500, img_size, 10, 3)
        val_ds = SyntheticDetectionDataset(100, img_size, 10, 3)

    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=_collate_fn,
        pin_memory=False,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_collate_fn,
        pin_memory=False,
    )
    return train_loader, val_loader
