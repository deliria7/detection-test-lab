"""Small, dependency-free helpers for detection evaluation."""

from .matching import box_iou, compare_detections

__all__ = ["box_iou", "compare_detections"]
