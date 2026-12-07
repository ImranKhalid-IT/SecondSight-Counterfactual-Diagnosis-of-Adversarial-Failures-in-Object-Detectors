"""Box geometry: IoU (Eq. 2), class-agnostic matching (Eq. 3) and NMS."""
from __future__ import annotations

import numpy as np

from .types import Detections


def box_area(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU(b, b') = |b ∩ b'| / |b ∪ b'| for every pair (Eq. 2). Returns (len(a), len(b))."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def match(src: Detections, dst: Detections, tau_iou: float) -> np.ndarray:
    """Class-agnostic matching mu(d, D') of every d in src to dst (Eq. 3).

    Returns an int array of length len(src): index of the matched detection in
    dst, or -1 when the best IoU is below tau_iou (mu = empty set).
    """
    if len(src) == 0:
        return np.zeros((0,), dtype=np.int64)
    if len(dst) == 0:
        return -np.ones(len(src), dtype=np.int64)
    iou = iou_matrix(src.boxes, dst.boxes)
    best = iou.argmax(axis=1)
    ok = iou[np.arange(len(src)), best] >= tau_iou
    return np.where(ok, best, -1).astype(np.int64)


def nms(dets: Detections, iou_thr: float = 0.5, class_aware: bool = True) -> Detections:
    """Greedy non-maximum suppression (used to merge recovered candidates, Eq. 31)."""
    if len(dets) == 0:
        return dets
    order = np.argsort(-dets.scores)
    keep: list[int] = []
    iou = iou_matrix(dets.boxes, dets.boxes)
    suppressed = np.zeros(len(dets), dtype=bool)
    for i in order:
        if suppressed[i]:
            continue
        keep.append(i)
        same = (dets.classes == dets.classes[i]) if class_aware else np.ones(len(dets), bool)
        suppressed |= (iou[i] >= iou_thr) & same
    return dets.subset(np.array(keep))
