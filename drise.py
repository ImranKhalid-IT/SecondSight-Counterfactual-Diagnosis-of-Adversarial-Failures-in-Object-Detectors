"""D-RISE (Petsiuk et al., 2021): black-box saliency for detections.

Random binary grids are upsampled with a random shift into soft masks m_j; the
detector is run on x * m_j, and each mask is weighted by its best similarity
to the target detection: IoU(b, b') * cos(p, p') * s'. With no class
probability vectors, p is one-hot, so cos(p, p') = 1[c = c'].
"""
from __future__ import annotations

import cv2
import numpy as np

from ..geometry import iou_matrix
from ..types import Detections


def make_masks(n: int, h: int, w: int, grid: int, p: float, rng: np.random.Generator) -> np.ndarray:
    cell_h, cell_w = int(np.ceil(h / grid)), int(np.ceil(w / grid))
    up_h, up_w = (grid + 1) * cell_h, (grid + 1) * cell_w
    masks = np.empty((n, h, w), dtype=np.float32)
    for j in range(n):
        g = (rng.random((grid, grid)) < p).astype(np.float32)
        up = cv2.resize(g, (up_w, up_h), interpolation=cv2.INTER_LINEAR)
        dx, dy = rng.integers(0, cell_w), rng.integers(0, cell_h)
        masks[j] = up[dy:dy + h, dx:dx + w]
    return masks


def drise(x: np.ndarray, targets: Detections, detector, n_masks: int = 96, grid: int = 16,
          p: float = 0.5, rng: np.random.Generator | None = None, batch: int = 32) -> np.ndarray:
    """Saliency maps for every target detection. Returns (len(targets), H, W)."""
    rng = rng or np.random.default_rng(0)
    h, w = x.shape[:2]
    masks = make_masks(n_masks, h, w, grid, p, rng)
    sal = np.zeros((len(targets), h, w), dtype=np.float64)
    if len(targets) == 0:
        return sal
    for s in range(0, n_masks, batch):
        mb = masks[s:s + batch]
        dets = detector([x * m[..., None] for m in mb])
        for m, Dm in zip(mb, dets):
            if len(Dm) == 0:
                continue
            iou = iou_matrix(targets.boxes, Dm.boxes)                       # (T, M)
            same = (targets.classes[:, None] == Dm.classes[None, :]).astype(float)
            wgt = (iou * same * Dm.scores[None, :]).max(axis=1)             # (T,)
            sal += wgt[:, None, None] * m[None]
    return (sal / (n_masks * p)).astype(np.float32)
