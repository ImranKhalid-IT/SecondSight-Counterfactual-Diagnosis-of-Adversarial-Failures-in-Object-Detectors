"""Unit tests for the method (run: pytest -q)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from secondsight.calibration import (Calibration, calibrate_from_signals, conformal_threshold,  # noqa: E402
                                     family_scores, robust_stats, zscores)
from secondsight.config import SignalConfig, ViewConfig, load_config  # noqa: E402
from secondsight.diagnose import diagnose_from_signals  # noqa: E402
from secondsight.geometry import iou_matrix, match, nms  # noqa: E402
from secondsight.signals import SIGNALS, extract_signals, signals_from_detections  # noqa: E402
from secondsight.types import Detections  # noqa: E402
from secondsight.views import bit_depth, denoising_views, occlusion_windows  # noqa: E402


def D(boxes, classes, scores=None):
    return Detections(boxes, classes, scores if scores is not None else [0.9] * len(classes))


# ------------------------------------------------------------- Eqs. 2-3
def test_iou_and_match():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert np.allclose(iou_matrix(a, b)[0], [1.0, 50 / 150, 0.0])
    assert match(D(a, [0]), D(b, [1, 1, 1]), 0.5).tolist() == [0]          # class-agnostic
    assert match(D([[20, 0, 30, 10]], [0]), D(b, [0, 0, 0]), 0.5).tolist() == [-1]


def test_nms_merges_duplicates():
    d = D([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], [0, 0, 0], [0.9, 0.8, 0.7])
    assert len(nms(d, 0.5)) == 2


# ------------------------------------------------------------- Eqs. 9-15
def test_views():
    rng = np.random.default_rng(0)
    x = rng.random((64, 80, 3)).astype(np.float32)
    v = denoising_views(x, ViewConfig(), rng)
    assert len(v) == 7 and all(u.shape == x.shape for u in v)
    q = bit_depth(np.array([0.0, 0.04, 0.5, 1.0]), 4)
    assert np.allclose(q * 15, np.round(q * 15))                              # Eq. 11 levels
    w = occlusion_windows(480, 640, ViewConfig(), rng)
    cover = np.zeros((480, 640), bool)
    for x1, y1, x2, y2 in w:
        cover[y1:y2, x1:x2] = True
    assert cover.all()                                                         # grid covers the image
    assert 70 <= len(w) <= 130                                                 # "about one hundred"


# ------------------------------------------------------------- Eqs. 16-23
def test_signals_vanish_flip_new():
    cfg = SignalConfig(tau_iou=0.5, s_new=0.25, m=2)
    D0 = D([[0, 0, 10, 10], [20, 20, 30, 30]], [0, 1])
    den = [D([[0, 0, 10, 10]], [2]) for _ in range(7)]                         # box 0 flips, box 1 vanishes
    occ = [D([[0, 0, 10, 10], [40, 40, 50, 50]], [0, 3])] * 3                  # a new object in 3 views
    s = signals_from_detections(D0, den, occ, cfg)
    assert s.lost.tolist() == [0.0, 1.0] and s.flip.tolist() == [1.0, 0.0]
    assert s.r["lost_max"] == 1.0 and s.r["flip_max"] == 1.0
    assert s.r["new_occ"] == pytest.approx(0.9) and s.r["new_den"] == 0.0
    assert s.r["stable_new"] == pytest.approx(0.9)                             # support 3 >= m


# ------------------------------------------------------------- Eqs. 24-29
def test_robust_stats_and_threshold():
    # with too few calibration images the conformal threshold is +inf (no alert ever)
    mu, sig = robust_stats(np.array([[1.0], [2.0], [3.0], [100.0]]))
    assert mu[0] == 2.5 and sig[0] == pytest.approx(1.4826 * 1.0)
    s = np.arange(1, 101, dtype=float)
    assert conformal_threshold(s, 0.1) == s[int(np.ceil(101 * 0.9)) - 1]
    assert conformal_threshold(s[:5], 0.01) == float("inf")


def test_conformal_false_alarm_bound():
    """Proposition 1: the clean false-alarm rate stays below alpha."""
    rng = np.random.default_rng(1)
    alpha, alarms, total = 0.10, 0, 0
    for trial in range(300):
        R = rng.gamma(2.0, 1.0, size=(300 + 200, 6))
        cal = calibrate_from_signals(R[:300], alpha, 1e-3, seed=trial)
        for row in R[300:]:
            S = family_scores(zscores(row, cal))
            alarms += any(S[f] > cal.tau[f] for f in S)
            total += 1
    assert alarms / total <= alpha + 0.01


# ------------------------------------------------------------- Eqs. 28-33 end to end
def test_diagnosis_on_mock_world():
    from secondsight.detectors.mock import MockDetector
    from secondsight.mock_world import make_image, mock_attack
    cfg = load_config(ROOT / "configs" / "mock.yaml")
    det = MockDetector()
    rng = np.random.default_rng(0)
    clean = [make_image(rng) for _ in range(80)]   # n2 = 40 >= 3/alpha - 1, so tau is finite
    R = np.array([extract_signals(x, det, cfg.views, cfg.signals, rng).vector() for x in clean])
    cal = calibrate_from_signals(R, 0.1, 1e-3, 0)
    hits = {"hide": 0, "fab": 0}
    for i in range(10):
        x = make_image(rng)
        D0 = det([x])[0]
        for a in hits:
            xa, meta = mock_attack(a, x, D0, 0, rng)
            s = extract_signals(xa, det, cfg.views, cfg.signals, rng)
            d = diagnose_from_signals(s, cal, cfg.signals, cfg.report)
            hits[a] += d.alert and (a == "fab" or d.yhat == "om")
    assert hits["hide"] >= 8 and hits["fab"] >= 8


def test_calibration_roundtrip(tmp_path):
    cal = Calibration(mu=dict.fromkeys(SIGNALS, 0.0), sigma=dict.fromkeys(SIGNALS, 1.0),
                      tau={"om": 1, "sub": 2, "fab": 3}, alpha=0.1, eps=1e-3, n1=1, n2=1)
    cal.save(tmp_path / "c.json")
    assert Calibration.load(tmp_path / "c.json") == cal
