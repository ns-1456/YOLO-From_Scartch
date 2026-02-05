# Losses: IoU-based bbox loss, classification, objectness
from .detection_loss import detection_loss

__all__ = ["detection_loss"]
