"""Detector wrappers. A detector is any callable list[np.ndarray] -> list[Detections]."""
from __future__ import annotations


def make_detector(cfg):
    """Build the detector named in cfg.detector.name ("yolov8" or "mock")."""
    name = cfg.detector.name.lower()
    if name == "mock":
        from .mock import MockDetector
        return MockDetector(s0=cfg.detector.s0)
    if name == "yolov8":
        from .yolov8 import YOLOv8Detector
        d = cfg.detector
        return YOLOv8Detector(d.weights, s0=d.s0, nms_iou=d.nms_iou, imgsz=d.imgsz,
                              device=d.device, batch_size=d.batch_size)
    raise KeyError(f"unknown detector {cfg.detector.name}")
