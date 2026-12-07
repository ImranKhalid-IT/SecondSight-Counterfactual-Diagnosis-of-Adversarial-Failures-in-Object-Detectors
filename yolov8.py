"""YOLOv8 wrapper (ultralytics) with black-box and differentiable access.

Black-box calls go through `ultralytics.YOLO.predict`, so the outputs match the
standard deployment of the detector. Attacks and gradient-based saliency use
`raw()`, the differentiable forward pass of the underlying DetectionModel on an
image padded (not resized) to a multiple of the stride, so that box coordinates
stay in the pixel frame of the original image. COCO images have a longest side
of at most 640 px, so `predict(imgsz=640)` does not rescale them either.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..types import Detections


class YOLOv8Detector:
    def __init__(self, weights: str = "yolov8s.pt", s0: float = 0.25, nms_iou: float = 0.7,
                 imgsz: int = 640, device: str = "cuda:0", batch_size: int = 32):
        import torch
        from ultralytics import YOLO

        self.torch = torch
        self.yolo = YOLO(weights)
        self.s0, self.nms_iou, self.imgsz = s0, nms_iou, imgsz
        self.device = device if torch.cuda.is_available() or device == "cpu" else "cpu"
        self.batch_size = batch_size
        self.net = self.yolo.model.to(self.device).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.stride = int(max(self.net.stride))
        self.num_classes = len(self.yolo.names)

    # ------------------------------------------------------------ black box
    def __call__(self, images: list[np.ndarray]) -> list[Detections]:
        out: list[Detections] = []
        for s in range(0, len(images), self.batch_size):
            batch = [cv2.cvtColor(np.clip(np.rint(im * 255), 0, 255).astype(np.uint8),
                                  cv2.COLOR_RGB2BGR) for im in images[s:s + self.batch_size]]
            res = self.yolo.predict(batch, conf=self.s0, iou=self.nms_iou, imgsz=self.imgsz,
                                    device=self.device, verbose=False)
            for r in res:
                b = r.boxes
                out.append(Detections(b.xyxy.cpu().numpy(), b.cls.cpu().numpy().astype(int),
                                      b.conf.cpu().numpy()))
        return out

    # ------------------------------------------------------- differentiable
    def to_tensor(self, x: np.ndarray):
        """HWC float [0,1] RGB -> (1,3,H',W') tensor padded to a multiple of the stride."""
        torch = self.torch
        h, w = x.shape[:2]
        H = int(np.ceil(h / self.stride) * self.stride)
        W = int(np.ceil(w / self.stride) * self.stride)
        t = torch.full((1, 3, H, W), 114 / 255.0, device=self.device)
        t[0, :, :h, :w] = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).to(self.device)
        return t

    def raw(self, t):
        """Differentiable forward. Returns (boxes_xyxy (B,A,4), class_scores (B,A,C))."""
        y = self.net(t)
        y = y[0] if isinstance(y, (list, tuple)) else y          # (B, 4 + C, A)
        y = y.transpose(1, 2)                                     # (B, A, 4 + C)
        cx, cy, w, h = y[..., 0], y[..., 1], y[..., 2], y[..., 3]
        boxes = self.torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)
        return boxes, y[..., 4:]

    def detect_head(self):
        """The Detect module, whose inputs are the three feature maps used for saliency."""
        return self.net.model[-1]
