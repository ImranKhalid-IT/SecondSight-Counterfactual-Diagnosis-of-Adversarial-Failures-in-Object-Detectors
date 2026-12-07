"""Grad-CAM++ (Chattopadhay et al., 2018) and ODAM (Zhao and Chan, 2023) for YOLOv8.

For a detection d, we find the anchor of the raw prediction that best matches
d (same class, highest IoU x score), back-propagate its class score to the
feature map of the Detect head at the anchor's pyramid level, and build:

    Grad-CAM++ : channel weights from the alpha-weighted positive gradients,
                 cam = ReLU(sum_k w_k A_k)
    ODAM       : element-wise, instance-specific weighting,
                 cam = ReLU(sum_k G_k * A_k)

Both maps are upsampled to the image size.
"""
from __future__ import annotations

import numpy as np


def _anchor_for(boxes, scores, box, cls):
    import torch
    from ..attacks.yolo import _iou_t
    iou = _iou_t(boxes, box)
    return int(torch.argmax(iou * scores[:, cls]).item())


def gradient_saliency(det, x: np.ndarray, box, cls: int, method: str = "odam") -> np.ndarray:
    import torch
    import torch.nn.functional as F

    feats = {}
    head = det.detect_head()

    def hook(_m, inputs):
        fs = list(inputs[0])
        for f in fs:
            f.retain_grad()
        feats["maps"] = fs

    handle = head.register_forward_pre_hook(hook)
    try:
        t = det.to_tensor(x).requires_grad_(True)       # gradients must flow through the backbone
        boxes, scores = det.raw(t)
        a = _anchor_for(boxes[0].detach(), scores[0].detach(), box, cls)
        det.net.zero_grad(set_to_none=True)
        scores[0, a, cls].backward()
    finally:
        handle.remove()

    maps = feats["maps"]
    sizes = [m.shape[-2] * m.shape[-1] for m in maps]
    level = int(np.searchsorted(np.cumsum(sizes), a, side="right"))
    A, G = maps[level].detach()[0], maps[level].grad.detach()[0]          # (K, h, w)
    if method == "gradcampp":
        g2, g3 = G ** 2, G ** 3
        denom = 2 * g2 + (A * g3).sum(dim=(1, 2), keepdim=True)
        alpha = g2 / torch.where(denom != 0, denom, torch.ones_like(denom))
        w = (alpha * F.relu(G)).sum(dim=(1, 2))
        cam = F.relu((w[:, None, None] * A).sum(0))
    elif method == "odam":
        cam = F.relu((G * A).sum(0))
    else:
        raise KeyError(method)
    H, W = t.shape[-2:]
    cam = F.interpolate(cam[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    h, w = x.shape[:2]
    cam = cam[:h, :w].cpu().numpy()
    return cam / cam.max() if cam.max() > 0 else cam
