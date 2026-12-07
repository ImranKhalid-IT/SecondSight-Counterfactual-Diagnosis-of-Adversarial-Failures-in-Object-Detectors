"""Input-transformation baselines: blur, median, bit-depth, JPEG (Guo et al., 2018)
and local gradient smoothing (LGS; Naseer et al., 2019).

Each baseline re-runs the detector on T(x). Its image-level detection score is
the disagreement between f(x) and f(T(x)) (lost + new + flipped detections,
normalised by the number of original detections); its recovery is read from
f(T(x)). This scoring rule is our reading of the paper and is marked
TODO-confirm in configs/default.yaml.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import BaselineConfig
from .geometry import iou_matrix, match
from .types import Detections
from .views import bit_depth, gaussian_blur, median_filter

BASELINES = ("blur", "median", "bitdepth", "jpeg", "lgs")
BASELINE_NAMES = {"blur": "Blur", "median": "Median", "bitdepth": "Bit-depth",
                  "jpeg": "JPEG", "lgs": "LGS"}


def jpeg(x: np.ndarray, quality: int) -> np.ndarray:
    u8 = np.clip(np.rint(x * 255), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(u8, cv2.COLOR_RGB2BGR),
                           [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    assert ok
    out = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return out.astype(np.float32) / 255.0


def local_gradient_smoothing(x: np.ndarray, window: int = 15, overlap: int = 5,
                             threshold: float = 0.1, smoothing: float = 2.3) -> np.ndarray:
    """LGS (Naseer et al., 2019): suppress regions of high, dense image gradient."""
    gray = cv2.cvtColor(x.astype(np.float32), cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=1)
    g = np.sqrt(gx ** 2 + gy ** 2)
    g = (g - g.min()) / max(1e-8, g.max() - g.min())
    mask = np.zeros_like(g)
    step = max(1, window - overlap)
    h, w = g.shape
    for y in range(0, h, step):
        for xx in range(0, w, step):
            blk = g[y:y + window, xx:xx + window]
            if blk.size and blk.mean() > threshold:
                mask[y:y + window, xx:xx + window] = blk
    factor = np.clip(1.0 - smoothing * mask, 0.0, 1.0)[..., None]
    return (x * factor).astype(np.float32)


def transform(name: str, x: np.ndarray, cfg: BaselineConfig) -> np.ndarray:
    if name == "blur":
        return gaussian_blur(x, cfg.blur_sigma)
    if name == "median":
        return median_filter(x, cfg.median_k)
    if name == "bitdepth":
        return bit_depth(x, cfg.bits)
    if name == "jpeg":
        return jpeg(x, cfg.jpeg_quality)
    if name == "lgs":
        return local_gradient_smoothing(x, cfg.lgs_window, cfg.lgs_overlap,
                                        cfg.lgs_threshold, cfg.lgs_smoothing)
    raise KeyError(name)


def disagreement_score(D: Detections, DT: Detections, tau_iou: float) -> float:
    """Lost + new + flipped detections between f(x) and f(T(x)), normalised."""
    idx = match(D, DT, tau_iou)
    lost = int((idx < 0).sum())
    flipped = int(sum(DT.classes[j] != D.classes[i] for i, j in enumerate(idx) if j >= 0))
    new = 0
    if len(DT):
        new = int((iou_matrix(DT.boxes, D.boxes).max(axis=1) < tau_iou).sum()) if len(D) else len(DT)
    return (lost + new + flipped) / max(1, len(D))


def lost_fraction(D: Detections, DT: Detections, tau_iou: float) -> float:
    """Fraction of detections of D that are not found (same class, IoU >= tau) in DT."""
    if len(D) == 0:
        return 0.0
    idx = match(D, DT, tau_iou)
    kept = sum(1 for i, j in enumerate(idx) if j >= 0 and DT.classes[j] == D.classes[i])
    return 1.0 - kept / len(D)
