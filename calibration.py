"""Robust standardization, family scores and clean-only conformal calibration
(Sections 3.4-3.5, Eqs. 24-29, Algorithm 3)."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass

import numpy as np

from .signals import FAMILIES, SIGNALS

MAD_SCALE = 1.4826


@dataclass
class Calibration:
    mu: dict          # robust location  mu~_k  (Eq. 24)
    sigma: dict       # robust spread    sigma~_k (Eq. 24)
    tau: dict         # family thresholds tau_f (Eq. 27)
    alpha: float
    eps: float
    n1: int
    n2: int

    def save(self, path) -> None:
        with open(path, "w") as fh:
            json.dump(asdict(self), fh, indent=2)

    @staticmethod
    def load(path) -> "Calibration":
        with open(path) as fh:
            return Calibration(**json.load(fh))


def robust_stats(R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """mu~_k = med r_k,  sigma~_k = 1.4826 * med |r_k - mu~_k|  over C1 (Eq. 24)."""
    R = np.asarray(R, dtype=np.float64)
    mu = np.median(R, axis=0)
    sigma = MAD_SCALE * np.median(np.abs(R - mu), axis=0)
    return mu, sigma


def zscores(r: dict | np.ndarray, cal: Calibration) -> dict:
    """z_k(x) = (r_k(x) - mu~_k) / (sigma~_k + eps)  (Eq. 25)."""
    if not isinstance(r, dict):
        r = dict(zip(SIGNALS, np.asarray(r, dtype=np.float64)))
    return {k: (float(r[k]) - cal.mu[k]) / (cal.sigma[k] + cal.eps) for k in SIGNALS}


def family_scores(z: dict) -> dict:
    """S_f(x) = max_{k in K_f} z_k(x)  (Eq. 26)."""
    return {f: max(z[k] for k in ks) for f, ks in FAMILIES.items()}


def conformal_threshold(scores: np.ndarray, level: float) -> float:
    """tau = S^(ceil((n+1)(1-level))) with tau = +inf if the index exceeds n (Eq. 27)."""
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s)
    k = math.ceil((n + 1) * (1.0 - level))
    if k > n:
        return float("inf")
    return float(s[k - 1])


def split_indices(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Random split of C into two disjoint halves C1 (scale) and C2 (thresholds)."""
    perm = np.random.default_rng(seed).permutation(n)
    return np.sort(perm[: n // 2]), np.sort(perm[n // 2:])


def calibrate_from_signals(R: np.ndarray, alpha: float, eps: float, seed: int) -> Calibration:
    """Algorithm 3 given the signal matrix R (n x 6) of the clean images in C."""
    R = np.asarray(R, dtype=np.float64)
    i1, i2 = split_indices(len(R), seed)
    mu, sigma = robust_stats(R[i1])                                        # line 3
    cal = Calibration(mu=dict(zip(SIGNALS, mu.tolist())), sigma=dict(zip(SIGNALS, sigma.tolist())),
                      tau={}, alpha=alpha, eps=eps, n1=len(i1), n2=len(i2))
    S2 = {f: [] for f in FAMILIES}
    for row in R[i2]:                                                      # lines 4-5
        S = family_scores(zscores(row, cal))
        for f in FAMILIES:
            S2[f].append(S[f])
    level = alpha / len(FAMILIES)                                          # alpha / 3
    cal.tau = {f: conformal_threshold(np.array(S2[f]), level) for f in FAMILIES}  # lines 6-7
    return cal


def calibrate_scalar(scores: np.ndarray, alpha: float, seed: int) -> float:
    """Same split-conformal rule for a single scalar score (used for baselines):
    the threshold is fitted on the C2 half at level alpha."""
    _, i2 = split_indices(len(scores), seed)
    return conformal_threshold(np.asarray(scores)[i2], alpha)
