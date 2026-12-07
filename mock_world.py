"""Synthetic images and attacks for the mock detector (testing only).

The ten mock attacks mirror the names and failure families of the paper's
attacks. Standard variants use a 1-pixel checkerboard, which every blur view
removes; "EOT" variants use 3-pixel blocks, which survive light smoothing but
not the strong blur of the occlusion windows. They exist to exercise the code,
not to reproduce the paper's numbers.
"""
from __future__ import annotations

import numpy as np

from .detectors.mock import PROTOTYPES


def make_image(rng: np.random.Generator, size: int = 256, n_min: int = 3, n_max: int = 5):
    """Smooth grey background with 3-5 non-overlapping coloured squares."""
    small = rng.uniform(0.4, 0.6, size=(8, 8, 3)).astype(np.float32)
    import cv2
    bg = cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)
    x = np.clip(bg, 0, 1)
    placed = []
    for _ in range(rng.integers(n_min, n_max + 1)):
        for _try in range(50):
            s = int(rng.integers(36, 80))
            x0, y0 = int(rng.integers(4, size - s - 4)), int(rng.integers(4, size - s - 4))
            box = (x0, y0, x0 + s, y0 + s)
            if all(box[2] + 6 < b[0] or b[2] + 6 < box[0] or box[3] + 6 < b[1] or b[3] + 6 < box[1]
                   for b in placed):
                placed.append(box)
                c = int(rng.integers(0, len(PROTOTYPES)))
                x[y0:y0 + s, x0:x0 + s] = PROTOTYPES[c] + rng.normal(0, 0.02, size=3)
                break
    return np.clip(x, 0, 1).astype(np.float32)


def _checker(h: int, w: int, block: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    return np.where(((yy // block) + (xx // block)) % 2 == 0, 1.0, -1.0)[..., None].astype(np.float32)


def _region(x, box):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    return slice(max(0, y1), y2), slice(max(0, x1), x2)


def hide_region(x, box, block=1, amp=0.3):
    out = x.copy()
    sy, sx = _region(x, box)
    reg = out[sy, sx]
    out[sy, sx] = np.clip(reg + amp * _checker(*reg.shape[:2], block), 0, 1)
    return out


def recolor_region(x, box, new_color, block=1):
    """Checkerboard of new_color and (2*old - new_color): looks like the new
    class pixel-wise, but averages back to the old colour."""
    out = x.copy()
    sy, sx = _region(x, box)
    reg = out[sy, sx]
    mean = reg.reshape(-1, 3).mean(axis=0)
    cb = _checker(*reg.shape[:2], block)
    a = np.broadcast_to(new_color, reg.shape)
    b = np.clip(2 * mean - new_color, 0, 1)
    out[sy, sx] = np.where(cb > 0, a, b)
    return out


def patch_box(box, frac):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    s = frac * np.sqrt((x2 - x1) * (y2 - y1)) / 2
    return [cx - s, cy - s, cx + s, cy + s]


def mock_attack(name: str, x: np.ndarray, D, target_idx: int, rng: np.random.Generator,
                fab_size: int = 40):
    """Returns (x_adv, meta) for the mock world. meta holds the attack targets."""
    t_box = D.boxes[target_idx].tolist()
    t_cls = int(D.classes[target_idx])
    meta = {"target_idx": int(target_idx), "target_box": t_box, "target_cls": t_cls}
    eot = name.endswith("_eot")
    block = 3 if eot else 1
    if name in ("hide", "hide_eot"):
        return hide_region(x, t_box, block), meta
    if name == "global_hide":
        out = x
        for b in D.boxes:
            out = hide_region(out, b.tolist(), 1)
        return out, meta
    if name in ("patch", "patch_eot"):
        return hide_region(x, patch_box(t_box, 0.8), block, amp=0.35), meta
    if name in ("mislabel", "mislabel_eot", "patch_mislabel"):
        new = int((t_cls + 1 + rng.integers(0, len(PROTOTYPES) - 1)) % len(PROTOTYPES))
        meta["new_cls"] = new
        box = patch_box(t_box, 0.8) if name == "patch_mislabel" else t_box
        return recolor_region(x, box, PROTOTYPES[new], block), meta
    if name in ("fab", "fab_eot"):
        h, w = x.shape[:2]
        for _ in range(200):
            x0, y0 = int(rng.integers(0, w - fab_size)), int(rng.integers(0, h - fab_size))
            fb = [x0, y0, x0 + fab_size, y0 + fab_size]
            if len(D) == 0 or all(fb[2] < b[0] - 4 or b[2] + 4 < fb[0] or fb[3] < b[1] - 4 or b[3] + 4 < fb[1]
                                  for b in D.boxes):
                break
        f_cls = int(rng.integers(0, len(PROTOTYPES)))
        meta.update({"fab_box": fb, "fab_cls": f_cls})
        return recolor_region(x, fb, PROTOTYPES[f_cls], block), meta
    raise KeyError(name)
