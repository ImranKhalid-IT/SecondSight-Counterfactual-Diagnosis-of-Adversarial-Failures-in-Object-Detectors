"""Basic data structures (Eq. 1 of the paper)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Detections:
    """Detector output D = {(b_i, c_i, s_i)}_{i=1..N}  (Eq. 1).

    boxes   : (N, 4) float array, [x1, y1, x2, y2] in pixels
    classes : (N,)   int array, class index c_i in {0, ..., C-1}
    scores  : (N,)   float array, confidence s_i in [s_0, 1]
    probs   : optional (N, C) class-probability vectors (used by D-RISE)
    """

    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    classes: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.int64))
    scores: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))
    probs: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.boxes = np.asarray(self.boxes, dtype=np.float32).reshape(-1, 4)
        self.classes = np.asarray(self.classes, dtype=np.int64).reshape(-1)
        self.scores = np.asarray(self.scores, dtype=np.float32).reshape(-1)
        if not (len(self.boxes) == len(self.classes) == len(self.scores)):
            raise ValueError("boxes, classes and scores must have the same length")

    def __len__(self) -> int:
        return len(self.scores)

    def subset(self, idx) -> "Detections":
        idx = np.asarray(idx, dtype=np.int64).reshape(-1)
        probs = None if self.probs is None else self.probs[idx]
        return Detections(self.boxes[idx], self.classes[idx], self.scores[idx], probs)

    def to_dict(self) -> dict:
        return {
            "boxes": self.boxes.round(2).tolist(),
            "classes": self.classes.tolist(),
            "scores": self.scores.round(4).tolist(),
        }

    @staticmethod
    def from_dict(d: dict) -> "Detections":
        return Detections(d["boxes"], d["classes"], d["scores"])

    @staticmethod
    def concat(items: list["Detections"]) -> "Detections":
        if not items:
            return Detections()
        return Detections(
            np.concatenate([d.boxes for d in items]),
            np.concatenate([d.classes for d in items]),
            np.concatenate([d.scores for d in items]),
        )
