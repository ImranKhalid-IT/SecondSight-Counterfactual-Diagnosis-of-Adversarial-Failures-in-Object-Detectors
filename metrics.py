"""Outside-box ratio (Eq. 34) and deletion AUC (Eq. 35)."""
from __future__ import annotations

import numpy as np

from ..geometry import iou_matrix
from ..types import Detections


def outside_box_ratio(saliency: np.ndarray, box) -> float:
    """O(d) = sum_{p not in b} [M(p)]_+ / sum_p [M(p)]_+   (Eq. 34)."""
    m = np.clip(np.asarray(saliency, dtype=np.float64), 0, None)
    total = m.sum()
    if total <= 0:
        return float("nan")
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    h, w = m.shape
    inside = m[max(0, y1):min(h, y2), max(0, x1):min(w, x2)].sum()
    return float((total - inside) / total)


def _score_of(d_box, d_cls, D: Detections, tau_iou: float) -> float:
    if len(D) == 0:
        return 0.0
    iou = iou_matrix(np.array([d_box]), D.boxes)[0]
    ok = (iou >= tau_iou) & (D.classes == d_cls)
    return float(D.scores[ok].max()) if ok.any() else 0.0     # s(empty) = 0


def deletion_auc(x: np.ndarray, saliency: np.ndarray, d_box, d_cls: int, detector,
                 steps: int = 20, tau_iou: float = 0.5, fill: float = 0.0,
                 normalize: bool = True) -> float:
    """AUC_del(d) = 1/T sum_t y_d(t/T): remove the top-beta most salient pixels and
    track the score of the matched detection (Eq. 35). Lower is better."""
    order = np.argsort(-saliency.reshape(-1), kind="stable")
    n = order.size
    imgs = []
    for t in range(1, steps + 1):
        keep = np.ones(n, dtype=np.float32)
        keep[order[: int(round(n * t / steps))]] = 0.0
        k = keep.reshape(saliency.shape)[..., None]
        imgs.append(x * k + fill * (1 - k))
    dets = detector(imgs)
    ys = np.array([_score_of(d_box, d_cls, D, tau_iou) for D in dets])
    if normalize:
        s0 = _score_of(d_box, d_cls, detector([x])[0], tau_iou)
        ys = ys / s0 if s0 > 0 else ys
    return float(ys.mean())


def random_saliency(shape, rng: np.random.Generator) -> np.ndarray:
    return rng.random(shape).astype(np.float32)
