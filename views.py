"""Counterfactual views (Section 3.2, Eqs. 8-15, Algorithm 1).

Images are float32 arrays in [0, 1] with shape (H, W, 3), RGB.
"""
from __future__ import annotations

from typing import Iterator

import cv2
import numpy as np

from .config import ViewConfig

DENOISING_VIEWS = ("blur1", "blur2", "mean", "median", "bitdepth", "downup", "noise")


def _u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def _f32(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float32) / 255.0


def gaussian_blur(x: np.ndarray, sigma: float) -> np.ndarray:
    """T_sigma(x) = G_sigma * x  (Eq. 9)."""
    if sigma <= 0:
        return x.copy()
    return cv2.GaussianBlur(x, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma),
                            borderType=cv2.BORDER_REFLECT)


def mean_filter(x: np.ndarray, k: int) -> np.ndarray:
    """T_mean (Eq. 10, left)."""
    return cv2.blur(x, (int(k), int(k)), borderType=cv2.BORDER_REFLECT)


def median_filter(x: np.ndarray, k: int) -> np.ndarray:
    """T_med (Eq. 10, right). OpenCV needs uint8 for k > 5."""
    return _f32(cv2.medianBlur(_u8(x), int(k)))


def bit_depth(x: np.ndarray, bits: int) -> np.ndarray:
    """Q_b(x) = floor((2^b - 1) x + 1/2) / (2^b - 1)  (Eq. 11)."""
    levels = float(2 ** int(bits) - 1)
    return (np.floor(levels * x + 0.5) / levels).astype(np.float32)


def down_up(x: np.ndarray, gamma: float) -> np.ndarray:
    """U_gamma(x) = Up_{1/gamma}(Down_gamma(x)), bilinear (Eq. 12)."""
    h, w = x.shape[:2]
    small = cv2.resize(x, (max(1, int(round(w * gamma))), max(1, int(round(h * gamma)))),
                       interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def add_noise(x: np.ndarray, sigma_n: float, rng: np.random.Generator) -> np.ndarray:
    """T_noise(x) = clip(x + eta), eta ~ N(0, sigma_n^2 I)  (Eq. 13)."""
    return np.clip(x + rng.normal(0.0, sigma_n, size=x.shape), 0.0, 1.0).astype(np.float32)


def denoising_views(x: np.ndarray, cfg: ViewConfig, rng: np.random.Generator) -> list[np.ndarray]:
    """The seven denoising views V_den(x), in the order of DENOISING_VIEWS."""
    x = x.astype(np.float32)
    return [
        gaussian_blur(x, cfg.sigma1),
        gaussian_blur(x, cfg.sigma2),
        mean_filter(x, cfg.k),
        median_filter(x, cfg.k),
        bit_depth(x, cfg.bits),
        down_up(x, cfg.gamma),
        add_noise(x, cfg.sigma_n, rng),
    ]


def occlusion_windows(h: int, w: int, cfg: ViewConfig, rng: np.random.Generator) -> np.ndarray:
    """Window origins P(o) with random offset o ~ U{0..t-1}^2 (Eq. 14).

    Returns an (J, 4) int array of clipped windows [x1, y1, x2, y2]. The grid
    is shifted by the offset; every window that intersects the image is kept.
    """
    t, win = int(cfg.stride), int(cfg.window)
    ox, oy = rng.integers(0, t, size=2)
    # smallest grid index whose window still reaches into the image (start > -win)
    jx = int(np.ceil((-win - ox + 1) / t))
    jy = int(np.ceil((-win - oy + 1) / t))
    xs = np.arange(ox + t * jx, w, t)
    ys = np.arange(oy + t * jy, h, t)
    out = []
    for y in ys:
        for x in xs:
            x1, y1, x2, y2 = max(0, x), max(0, y), min(w, x + win), min(h, y + win)
            if x2 > x1 and y2 > y1:
                out.append((x1, y1, x2, y2))
    return np.array(out, dtype=np.int64).reshape(-1, 4)


def occlusion_views(x: np.ndarray, cfg: ViewConfig, windows: np.ndarray,
                    batch: int = 32) -> Iterator[list[np.ndarray]]:
    """x^(j) = (1 - M_j) * x + M_j * (G_sigma_o * x)  (Eq. 15), yielded in batches."""
    x = x.astype(np.float32)
    blurred = gaussian_blur(x, cfg.sigma_o)
    for s in range(0, len(windows), batch):
        views = []
        for x1, y1, x2, y2 in windows[s:s + batch]:
            v = x.copy()
            v[y1:y2, x1:x2] = blurred[y1:y2, x1:x2]
            views.append(v)
        yield views


def generate_views(x: np.ndarray, cfg: ViewConfig, rng: np.random.Generator):
    """Algorithm 1: returns (V_den list, occlusion windows). Occlusion views are
    produced lazily by `occlusion_views` to keep memory low (~100 views)."""
    den = denoising_views(x, cfg, rng)
    windows = occlusion_windows(x.shape[0], x.shape[1], cfg, rng)
    return den, windows
