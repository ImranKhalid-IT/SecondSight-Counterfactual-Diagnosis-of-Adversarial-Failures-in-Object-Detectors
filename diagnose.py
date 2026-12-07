"""Alert, failure type and diagnosis report (Sections 3.5-3.6, Eqs. 28-33, Algorithm 4)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calibration import Calibration, family_scores, zscores
from .config import ReportConfig, SignalConfig, ViewConfig
from .geometry import match, nms
from .signals import FAMILIES, SignalResult, extract_signals
from .types import Detections


@dataclass
class Diagnosis:
    D: Detections                 # original detections, never modified
    alert: bool                   # a(x)            (Eq. 28)
    yhat: str | None              # predicted family (Eq. 30)
    S: dict                       # family scores   (Eq. 26)
    margins: dict                 # S_f - tau_f
    z: dict                       # robust z-scores (Eq. 25)
    r: dict                       # raw signals
    recovered: Detections         # R_om            (Eq. 31)
    relabels: list                # [(i, c_hat_i)]  (Eq. 32)
    fab_flags: np.ndarray         # indices in D    (Eq. 33)

    @property
    def score(self) -> float:
        """Image-level anomaly score used for AUROC: the largest margin."""
        return max(self.margins.values())

    def summary(self) -> dict:
        return {
            "alert": bool(self.alert), "yhat": self.yhat, "score": self.score,
            "S": self.S, "margins": self.margins, "z": self.z, "r": self.r,
            "recovered": self.recovered.to_dict(),
            "relabels": [[int(i), int(c)] for i, c in self.relabels],
            "fab_flags": [int(i) for i in self.fab_flags],
            "D": self.D.to_dict(),
        }


def restore_labels(sres: SignalResult, scfg: SignalConfig, rho_flip: float) -> list:
    """c_hat_i = majority class over matched denoising views, for phi_i >= rho (Eq. 32)."""
    out = []
    D = sres.D
    if len(D) == 0:
        return out
    votes = [dict() for _ in range(len(D))]
    for Dv in sres.den_dets:
        idx = match(D, Dv, scfg.tau_iou)
        for i in np.flatnonzero(idx >= 0):
            c = int(Dv.classes[idx[i]])
            votes[i][c] = votes[i].get(c, 0) + 1
    for i in np.flatnonzero(sres.flip >= rho_flip):
        if votes[i]:
            c_hat = max(votes[i].items(), key=lambda kv: (kv[1], -kv[0]))[0]
            out.append((int(i), int(c_hat)))
    return out


def diagnose_from_signals(sres: SignalResult, cal: Calibration, scfg: SignalConfig,
                          rcfg: ReportConfig) -> Diagnosis:
    """Algorithm 4, lines 2-12."""
    z = zscores(sres.r, cal)                                               # line 2
    S = family_scores(z)
    margins = {f: S[f] - cal.tau[f] for f in FAMILIES}
    alert = max(margins.values()) > 0                                      # line 3 (Eq. 28)
    yhat = max(margins, key=margins.get) if alert else None                # line 6 (Eq. 30)

    stable = sres.support >= scfg.m                                        # line 7 (Eq. 31)
    recovered = Detections()
    if stable.any():
        cand = sres.candidates.subset(np.flatnonzero(stable))
        cand.scores = sres.mean_score[stable].astype(np.float32)  # report s_bar(d)
        recovered = nms(cand, rcfg.nms_iou)
    relabels = restore_labels(sres, scfg, rcfg.rho_flip)                   # lines 8-9 (Eq. 32)
    fab_flags = np.flatnonzero(sres.lost >= rcfg.rho_lost)                 # line 10 (Eq. 33)
    return Diagnosis(D=sres.D, alert=bool(alert), yhat=yhat, S=S, margins=margins, z=z,
                     r=sres.r, recovered=recovered, relabels=relabels, fab_flags=fab_flags)


def diagnose(x: np.ndarray, detector, cal: Calibration, vcfg: ViewConfig, scfg: SignalConfig,
             rcfg: ReportConfig, rng: np.random.Generator, batch_size: int = 32) -> tuple:
    """Algorithm 4: online diagnosis of one test image. Returns (Diagnosis, SignalResult)."""
    sres = extract_signals(x, detector, vcfg, scfg, rng, batch_size)       # line 1
    return diagnose_from_signals(sres, cal, scfg, rcfg), sres
