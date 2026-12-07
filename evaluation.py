"""Evaluation metrics (Section 4.1): AUROC, AUPRC, TPR at a fixed FPR, Wilson
intervals, bootstrap intervals, confusion matrices."""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95 % Wilson score interval for a proportion k/n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    s = np.r_[neg, pos]
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    return float(roc_auc_score(y, s))


def auprc(neg: np.ndarray, pos: np.ndarray) -> float:
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    return float(average_precision_score(y, np.r_[neg, pos]))


def tpr_at_fpr(neg: np.ndarray, pos: np.ndarray, fpr: float = 0.05) -> float:
    """TPR at the threshold that lets a fraction `fpr` of clean images through."""
    thr = np.quantile(np.asarray(neg, float), 1 - fpr, method="higher")
    return float((np.asarray(pos, float) > thr).mean())


def bootstrap_auroc_ci(neg, pos, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """Stratified percentile bootstrap 95 % CI of the AUROC."""
    rng = np.random.default_rng(seed)
    neg, pos = np.asarray(neg, float), np.asarray(pos, float)
    vals = []
    for _ in range(n_boot):
        a = neg[rng.integers(0, len(neg), len(neg))]
        b = pos[rng.integers(0, len(pos), len(pos))]
        vals.append(auroc(a, b))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def mean_ci(values, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Mean with a percentile bootstrap 95 % CI."""
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)]
    return float(v.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def confusion(true: list, pred: list, labels: list) -> np.ndarray:
    m = np.zeros((len(labels), len(labels)), dtype=int)
    idx = {l: i for i, l in enumerate(labels)}
    for t, p in zip(true, pred):
        m[idx[t], idx[p]] += 1
    return m


def classification_report(m: np.ndarray, labels: list) -> list[dict]:
    rows = []
    support = m.sum(axis=1)
    pred_tot = m.sum(axis=0)
    precs, recs, f1s = [], [], []
    for i, l in enumerate(labels):
        p = m[i, i] / pred_tot[i] if pred_tot[i] else 0.0
        r = m[i, i] / support[i] if support[i] else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        precs.append(p); recs.append(r); f1s.append(f)
        rows.append({"class": l, "support": int(support[i]), "precision": p, "recall": r, "f1": f})
    n = int(support.sum())
    w = support / max(1, n)
    rows.append({"class": "macro", "support": n, "precision": float(np.mean(precs)),
                 "recall": float(np.mean(recs)), "f1": float(np.mean(f1s))})
    rows.append({"class": "weighted", "support": n, "precision": float(np.dot(w, precs)),
                 "recall": float(np.dot(w, recs)), "f1": float(np.dot(w, f1s))})
    rows.append({"class": "accuracy", "support": n, "precision": float("nan"),
                 "recall": float(np.trace(m) / max(1, n)), "f1": float("nan")})
    rows.append({"class": "balanced_accuracy", "support": n, "precision": float("nan"),
                 "recall": float(np.mean(recs)), "f1": float("nan")})
    return rows
