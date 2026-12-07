"""Hyperparameters (Table 2 of the paper) and experiment settings.

Every value is read from a YAML file (configs/default.yaml). Values marked
"TODO-confirm" in that file are the ones the paper still lists as [?]; they
are set to reasonable defaults here and must be replaced by the values of
the original implementation to reproduce the reported numbers exactly.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ViewConfig:
    sigma1: float = 1.0          # Gaussian blur level 1 (Eq. 9)
    sigma2: float = 2.0          # Gaussian blur level 2 (Eq. 9)
    k: int = 3                   # mean / median filter size (Eq. 10)
    bits: int = 4                # bit depth (Eq. 11)
    gamma: float = 0.5           # down-up resize factor (Eq. 12)
    sigma_n: float = 0.03        # noise std (Eq. 13)
    window: int = 96             # occlusion window side w in px (Eq. 14)
    stride: int = 68             # occlusion stride t in px (Eq. 14)
    sigma_o: float = 8.0         # blur inside the occlusion window (Eq. 15)


@dataclass
class SignalConfig:
    tau_iou: float = 0.5         # matching threshold (Eq. 3)
    s_new: float = 0.25          # minimum score of a new detection (Eq. 19)
    m: int = 2                   # minimum support for re-appearance (Eq. 22)


@dataclass
class CalibrationConfig:
    n_calib: int = 300           # |C| clean calibration images
    alpha: float = 0.10          # target clean false-alarm rate
    eps: float = 1e-3            # stabilizer of the robust z-score (Eq. 25)
    seed: int = 0                # split of C into C1 / C2


@dataclass
class ReportConfig:
    rho_flip: float = 0.5        # relabel threshold (Eq. 32)
    rho_lost: float = 0.5        # fabrication-flag threshold (Eq. 33)
    nms_iou: float = 0.5         # merging of recovered candidates (Eq. 31)


@dataclass
class DetectorConfig:
    name: str = "yolov8"         # "yolov8" or "mock"
    weights: str = "yolov8s.pt"
    s0: float = 0.25             # confidence cut-off (Eq. 1)
    nms_iou: float = 0.7
    imgsz: int = 640
    device: str = "cuda:0"
    batch_size: int = 32


@dataclass
class AttackConfig:
    eps: float = 8 / 255         # L_inf budget of image-wide attacks
    step: float = 1 / 255
    steps: int = 100
    patch_frac: float = 0.35     # patch side as a fraction of sqrt(target box area)
    patch_steps: int = 300
    patch_lr: float = 0.01
    eot_samples: int = 8         # transformations sampled per EOT step
    min_target_area: float = 0.01   # targets must cover >= 1 % of the image
    min_patch_target_area: float = 0.03  # larger targets for patch attacks
    global_hide_frac: float = 0.9   # global_hide succeeds if >= 90 % of clean detections vanish
    fab_size: int = 96           # side of the fabricated box in px
    seed: int = 0


@dataclass
class BaselineConfig:
    blur_sigma: float = 1.5
    median_k: int = 3
    bits: int = 4
    jpeg_quality: int = 75
    lgs_window: int = 15
    lgs_overlap: int = 5
    lgs_threshold: float = 0.1
    lgs_smoothing: float = 2.3


@dataclass
class XAIConfig:
    drise_masks: int = 96
    drise_grid: int = 16
    drise_p: float = 0.5
    deletion_steps: int = 20
    max_detections: int = 800


@dataclass
class DataConfig:
    coco_images: str = "data/coco/val2017"
    n_test: int = 296
    out_dir: str = "outputs"
    seed: int = 0


@dataclass
class Config:
    views: ViewConfig = field(default_factory=ViewConfig)
    signals: SignalConfig = field(default_factory=SignalConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    report: ReportConfig = field(default_factory=ReportConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    attacks: AttackConfig = field(default_factory=AttackConfig)
    baselines: BaselineConfig = field(default_factory=BaselineConfig)
    xai: XAIConfig = field(default_factory=XAIConfig)
    data: DataConfig = field(default_factory=DataConfig)


def _update(dc: Any, values: dict) -> Any:
    for f in fields(dc):
        if f.name not in values:
            continue
        cur = getattr(dc, f.name)
        if is_dataclass(cur):
            _update(cur, values[f.name] or {})
        else:
            setattr(dc, f.name, type(cur)(values[f.name]) if cur is not None else values[f.name])
    unknown = set(values) - {f.name for f in fields(dc)}
    if unknown:
        raise KeyError(f"unknown config keys in {type(dc).__name__}: {sorted(unknown)}")
    return dc


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    cfg = Config()
    if path is not None:
        with open(path) as fh:
            _update(cfg, yaml.safe_load(fh) or {})
    if overrides:
        _update(cfg, overrides)
    return cfg


def to_dict(cfg: Any) -> dict:
    if is_dataclass(cfg):
        return {f.name: to_dict(getattr(cfg, f.name)) for f in fields(cfg)}
    return copy.deepcopy(cfg)
