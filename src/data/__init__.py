# Data: Pascal VOC, COCO, synthetic; dataloaders
from .dataset import get_dataloaders
from .voc import VOC_CLASSES, VOC_NUM_CLASSES

__all__ = ["get_dataloaders", "VOC_CLASSES", "VOC_NUM_CLASSES"]
