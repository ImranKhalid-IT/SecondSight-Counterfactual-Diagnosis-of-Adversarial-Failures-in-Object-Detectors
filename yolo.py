"""The ten attacks of the paper on YOLOv8 (Section 4.1).

    omission     : hide, hide_eot, global_hide, patch, patch_eot
    substitution : mislabel, mislabel_eot, patch_mislabel
    fabrication  : fab, fab_eot

Image-wide attacks use L_inf PGD with budget eps; patch attacks optimise an
unconstrained square patch with Adam. EOT variants average the loss over
random differentiable transformations that resemble input-transformation
defenses (Gaussian blur, down-up resampling, Gaussian noise and straight-
through bit-depth reduction), following Athalye et al. (2018b). They are
aware of input transformations but not of the full SecondSight pipeline.

All budgets, step counts and patch sizes come from cfg.attacks and are marked
TODO-confirm in configs/default.yaml: set them to the original values to
reproduce the paper's attack statistics (Table 3).
"""
from __future__ import annotations

import math

import numpy as np

from ..config import AttackConfig

OMISSION = ("hide", "hide_eot", "global_hide", "patch", "patch_eot")


def _torch():
    import torch
    import torch.nn.functional as F
    return torch, F


# ----------------------------------------------------------- differentiable EOT
def gaussian_kernel(sigma: float, device):
    torch, _ = _torch()
    r = max(1, int(math.ceil(3 * sigma)))
    ax = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return g


def blur_t(x, sigma: float):
    torch, F = _torch()
    g = gaussian_kernel(sigma, x.device)
    k = g.numel()
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k).repeat(c, 1, 1, 1), groups=c)
    x = F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1).repeat(c, 1, 1, 1), groups=c)
    return x


def random_transform(x, rng: np.random.Generator):
    """One random transformation T ~ EOT distribution (differentiable)."""
    torch, F = _torch()
    kind = rng.integers(0, 5)
    if kind == 0:
        return blur_t(x, float(rng.uniform(0.5, 2.5)))
    if kind == 1:
        g = float(rng.uniform(0.4, 0.8))
        h, w = x.shape[-2:]
        small = F.interpolate(x, size=(max(1, int(h * g)), max(1, int(w * g))), mode="bilinear", align_corners=False)
        return F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)
    if kind == 2:
        return (x + torch.randn_like(x) * float(rng.uniform(0.01, 0.05))).clamp(0, 1)
    if kind == 3:
        levels = 2 ** int(rng.integers(3, 6)) - 1
        q = torch.floor(x * levels + 0.5) / levels
        return x + (q - x).detach()                     # straight-through estimator
    return x                                            # identity


# ------------------------------------------------------------------- losses
def _iou_t(boxes, box):
    torch, _ = _torch()
    b = torch.as_tensor(box, dtype=boxes.dtype, device=boxes.device)
    x1 = torch.maximum(boxes[..., 0], b[0]); y1 = torch.maximum(boxes[..., 1], b[1])
    x2 = torch.minimum(boxes[..., 2], b[2]); y2 = torch.minimum(boxes[..., 3], b[3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    a1 = (boxes[..., 2] - boxes[..., 0]).clamp(min=0) * (boxes[..., 3] - boxes[..., 1]).clamp(min=0)
    a2 = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (a1 + a2 - inter + 1e-9)


def attack_loss(name: str, boxes, scores, meta: dict, overlap: float = 0.3):
    """Loss to MINIMISE for each attack. boxes (A,4), scores (A,C) of one image."""
    torch, _ = _torch()
    fam = "om" if name in OMISSION else ("fab" if name.startswith("fab") else "sub")
    if name == "global_hide":
        top = scores.max(dim=1).values
        return top.topk(min(200, top.numel())).values.sum()
    if fam in ("om", "sub"):
        near = _iou_t(boxes, meta["target_box"]) > overlap
        if not near.any():
            near = _iou_t(boxes, meta["target_box"]) >= _iou_t(boxes, meta["target_box"]).max()
        s_old = scores[near, meta["target_cls"]]
        if fam == "om":
            return s_old.topk(min(20, s_old.numel())).values.sum()
        s_new = scores[near, meta["new_cls"]]
        return s_old.max() - s_new.max() + 0.1 * s_old.mean()
    # fabrication: raise the fabricated class inside fab_box and regress the box onto it
    fb = torch.as_tensor(meta["fab_box"], dtype=boxes.dtype, device=boxes.device)
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    inside = (cx > fb[0]) & (cx < fb[2]) & (cy > fb[1]) & (cy < fb[3])
    if not inside.any():                       # fall back to the anchors that overlap fab_box most
        iou = _iou_t(boxes, meta["fab_box"])
        inside = iou >= iou.max()
    s = scores[inside, meta["fab_cls"]]
    i = s.argmax()
    l1 = (boxes[inside][i] - fb).abs().sum() / (fb[2] - fb[0])
    return -s.max() - 0.1 * s.topk(min(10, s.numel())).values.mean() + 0.1 * l1


# ------------------------------------------------------------------ attacks
def run_attack(name: str, det, x: np.ndarray, meta: dict, cfg: AttackConfig,
               rng: np.random.Generator) -> np.ndarray:
    """Returns the adversarial image (H,W,3 float in [0,1], quantised to uint8 levels)."""
    torch, _ = _torch()
    torch.manual_seed(int(rng.integers(0, 2 ** 31 - 1)))
    h, w = x.shape[:2]
    x0 = det.to_tensor(x)
    eot = name.endswith("_eot")
    n_t = cfg.eot_samples if eot else 1

    def loss_of(xi):
        total = 0.0
        for _ in range(n_t):
            xt = random_transform(xi, rng) if eot else xi
            boxes, scores = det.raw(xt)
            total = total + attack_loss(name, boxes[0], scores[0], meta)
        return total / n_t

    if name.startswith("patch"):
        x1, y1, x2, y2 = meta["target_box"]
        side = max(8, int(round(cfg.patch_frac * math.sqrt(max(1.0, (x2 - x1) * (y2 - y1))))))
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        px1, py1 = max(0, cx - side // 2), max(0, cy - side // 2)
        px2, py2 = min(w, px1 + side), min(h, py1 + side)
        meta["patch_box"] = [px1, py1, px2, py2]
        mask = torch.zeros_like(x0)
        mask[..., py1:py2, px1:px2] = 1
        patch = torch.rand_like(x0).requires_grad_(True)
        opt = torch.optim.Adam([patch], lr=cfg.patch_lr)
        for _ in range(cfg.patch_steps):
            xi = x0 * (1 - mask) + patch.clamp(0, 1) * mask
            loss = loss_of(xi)
            opt.zero_grad(); loss.backward(); opt.step()
        xa = x0 * (1 - mask) + patch.detach().clamp(0, 1) * mask
    else:
        delta = torch.zeros_like(x0).uniform_(-cfg.eps, cfg.eps).requires_grad_(True)
        for _ in range(cfg.steps):
            loss = loss_of((x0 + delta).clamp(0, 1))
            g, = torch.autograd.grad(loss, delta)
            with torch.no_grad():
                delta -= cfg.step * g.sign()
                delta.clamp_(-cfg.eps, cfg.eps)
        xa = (x0 + delta.detach()).clamp(0, 1)
    out = xa[0, :, :h, :w].permute(1, 2, 0).cpu().numpy()
    return (np.rint(out * 255) / 255).astype(np.float32)   # what is saved as PNG
