"""A tiny CPU-only "detector" and synthetic world for testing the full pipeline.

It is NOT a model of YOLOv8. Objects are coloured squares; the detector finds
connected regions whose pixels are close to one of four class colours. The
synthetic attacks in `secondsight.mock_world` use high-frequency patterns that
fool this detector and that blurring or occlusion can undo, so every part of
SecondSight (views, signals, calibration, diagnosis, report, evaluation,
tables, figures) can be exercised end to end without a GPU or PyTorch.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..types import Detections

PROTOTYPES = np.array([
    [0.85, 0.15, 0.15],   # class 0 (red)
    [0.15, 0.75, 0.20],   # class 1 (green)
    [0.15, 0.25, 0.85],   # class 2 (blue)
    [0.90, 0.85, 0.15],   # class 3 (yellow)
], dtype=np.float32)
CLASS_NAMES = ["red", "green", "blue", "yellow"]


class MockDetector:
    def __init__(self, s0: float = 0.25, thr: float = 0.18, min_area: int = 100,
                 fill_min: float = 0.5):
        self.s0, self.thr, self.min_area, self.fill_min = s0, thr, min_area, fill_min
        self.num_classes = len(PROTOTYPES)

    def _detect_one(self, x: np.ndarray) -> Detections:
        boxes, classes, scores = [], [], []
        kernel = np.ones((3, 3), np.uint8)
        for c, p in enumerate(PROTOTYPES):
            mask = (np.abs(x - p).max(axis=2) < self.thr).astype(np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for k in range(1, n):
                x0, y0, w, h, area = stats[k]
                if area < self.min_area:
                    continue
                fill = area / float(w * h)
                if fill < self.fill_min:
                    continue
                score = float(np.clip(0.2 + 0.8 * fill, 0, 1))
                if score >= self.s0:
                    boxes.append([x0, y0, x0 + w, y0 + h])
                    classes.append(c)
                    scores.append(score)
        return Detections(np.array(boxes, np.float32).reshape(-1, 4), classes, scores)

    def __call__(self, images: list[np.ndarray]) -> list[Detections]:
        return [self._detect_one(np.asarray(x, np.float32)) for x in images]
