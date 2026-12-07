"""Counterfactual signals (Section 3.3, Eqs. 16-23, Algorithm 2)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import SignalConfig, ViewConfig
from .geometry import iou_matrix, match
from .types import Detections
from .views import generate_views, occlusion_views

SIGNALS = ("stable_new", "new_den", "new_occ", "lost_max", "flip_max", "occ_flip")
FAMILIES = {
    "om": ("stable_new", "new_den", "new_occ"),
    "sub": ("flip_max", "occ_flip"),
    "fab": ("lost_max",),
}
FAMILY_NAMES = {"om": "Omission", "sub": "Substitution", "fab": "Fabrication"}


@dataclass
class SignalResult:
    """Everything Algorithm 2 returns: the signal vector r(x) and the
    per-detection statistics Gamma needed for the diagnosis report."""

    r: dict
    D: Detections
    den_dets: list
    occ_dets: list
    windows: np.ndarray
    lost: np.ndarray            # l_i  (Eq. 16)
    flip: np.ndarray            # phi_i (Eq. 17)
    occ_flip: np.ndarray        # phi_i^occ (Eq. 18)
    candidates: Detections      # union of new detections N_v over all views
    support: np.ndarray         # kappa(d) for every candidate (Eq. 21)
    mean_score: np.ndarray      # s_bar(d) for every candidate (Eq. 22)
    extra: dict = field(default_factory=dict)

    def vector(self) -> np.ndarray:
        return np.array([self.r[k] for k in SIGNALS], dtype=np.float64)


def flip_and_vanish_rates(D: Detections, views: list, tau_iou: float):
    """Per-detection vanishing (Eq. 16) and flip rates (Eqs. 17-18) over a view set."""
    n = len(D)
    if n == 0:
        z = np.zeros(0)
        return z, z, z.astype(int)
    unmatched = np.zeros(n)
    flipped = np.zeros(n)
    matched = np.zeros(n)
    for Dv in views:
        idx = match(D, Dv, tau_iou)
        has = idx >= 0
        unmatched += ~has
        matched += has
        if has.any():
            flipped[has] += Dv.classes[idx[has]] != D.classes[has]
    lost = unmatched / max(1, len(views))
    flip = flipped / np.maximum(1, matched)
    return lost, flip, matched.astype(int)


def new_detections(D: Detections, Dv: Detections, s_new: float, tau_iou: float) -> Detections:
    """N_v: detections of view v with score >= s_new and no IoU >= tau with D (Eq. 19)."""
    if len(Dv) == 0:
        return Dv
    keep = Dv.scores >= s_new
    if len(D):
        keep &= iou_matrix(Dv.boxes, D.boxes).max(axis=1) < tau_iou
    return Dv.subset(np.flatnonzero(keep))


def support_counts(new_sets: list, tau_iou: float):
    """kappa(d) (Eq. 21) and mean supporting score s_bar(d) (Eq. 22) for every
    candidate in the union of the new sets. A view supports d if it contains a
    new detection of the same class with IoU >= tau (d's own view included)."""
    cands = Detections.concat(new_sets)
    if len(cands) == 0:
        return cands, np.zeros(0, int), np.zeros(0)
    kappa = np.zeros(len(cands), dtype=int)
    score_sum = np.zeros(len(cands))
    for Nv in new_sets:
        if len(Nv) == 0:
            continue
        iou = iou_matrix(cands.boxes, Nv.boxes)
        same = cands.classes[:, None] == Nv.classes[None, :]
        ok = (iou >= tau_iou) & same
        any_ok = ok.any(axis=1)
        kappa += any_ok
        best = np.where(ok, Nv.scores[None, :], -1.0).max(axis=1)
        score_sum += np.where(any_ok, best, 0.0)
    mean_score = score_sum / np.maximum(1, kappa)
    return cands, kappa, mean_score


def _max_or_zero(a) -> float:
    a = np.asarray(a, dtype=np.float64)
    return float(a.max()) if a.size else 0.0


def signals_from_detections(D: Detections, den_dets: list, occ_dets: list,
                            cfg: SignalConfig, windows=None) -> SignalResult:
    """Pure part of Algorithm 2 (lines 4-10): computes r(x) from detections."""
    lost, flip, _ = flip_and_vanish_rates(D, den_dets, cfg.tau_iou)
    _, occflip, _ = flip_and_vanish_rates(D, occ_dets, cfg.tau_iou)

    new_den = [new_detections(D, Dv, cfg.s_new, cfg.tau_iou) for Dv in den_dets]
    new_occ = [new_detections(D, Dv, cfg.s_new, cfg.tau_iou) for Dv in occ_dets]
    r_new_den = _max_or_zero([s for Nv in new_den for s in Nv.scores])     # Eq. 20
    r_new_occ = _max_or_zero([s for Nv in new_occ for s in Nv.scores])     # Eq. 20

    cands, kappa, mean_score = support_counts(new_den + new_occ, cfg.tau_iou)
    stable = kappa >= cfg.m
    r_stable = _max_or_zero(mean_score[stable])                            # Eq. 22

    r = {
        "stable_new": r_stable,
        "new_den": r_new_den,
        "new_occ": r_new_occ,
        "lost_max": _max_or_zero(lost),                                    # Eq. 23
        "flip_max": _max_or_zero(flip),
        "occ_flip": _max_or_zero(occflip),
    }
    return SignalResult(r=r, D=D, den_dets=den_dets, occ_dets=occ_dets,
                        windows=np.zeros((0, 4), int) if windows is None else windows,
                        lost=lost, flip=flip, occ_flip=occflip, candidates=cands,
                        support=kappa, mean_score=mean_score)


def extract_signals(x: np.ndarray, detector, vcfg: ViewConfig, scfg: SignalConfig,
                    rng: np.random.Generator, batch_size: int = 32,
                    D: Detections | None = None) -> SignalResult:
    """Algorithm 2: counterfactual signal extraction for one image.

    `detector(list_of_images) -> list[Detections]` must be the frozen detector f.
    """
    if D is None:
        D = detector([x])[0]                                               # line 1
    den, windows = generate_views(x, vcfg, rng)                            # line 2
    den_dets = detector(den)                                               # line 3
    occ_dets: list = []
    for chunk in occlusion_views(x, vcfg, windows, batch=batch_size):
        occ_dets.extend(detector(chunk))
    return signals_from_detections(D, den_dets, occ_dets, scfg, windows)
