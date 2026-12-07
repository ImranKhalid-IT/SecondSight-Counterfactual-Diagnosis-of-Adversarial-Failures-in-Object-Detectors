"""Step 1 (Algorithm 3): clean-only calibration of SecondSight and of the
baselines on the calibration set C. No attacked image is used."""
from common import load_splits, parse, progress, write_json

import numpy as np

from secondsight.baselines import BASELINES, disagreement_score, transform
from secondsight.calibration import calibrate_from_signals, calibrate_scalar
from secondsight.detectors import make_detector
from secondsight.io import image_rng, load_image
from secondsight.signals import SIGNALS, extract_signals


def main():
    args, cfg, out = parse(__doc__)
    det = make_detector(cfg)
    paths = load_splits(out)["calib"][: args.limit]
    R, base = [], {b: [] for b in BASELINES}
    for p in progress(paths, desc="calibration"):
        x = load_image(p)
        rng = image_rng(cfg.data.seed, p, "calib")
        D = det([x])[0]
        sres = extract_signals(x, det, cfg.views, cfg.signals, rng, cfg.detector.batch_size, D=D)
        R.append(sres.vector())
        DT = det([transform(b, x, cfg.baselines) for b in BASELINES])
        for b, Db in zip(BASELINES, DT):
            base[b].append(disagreement_score(D, Db, cfg.signals.tau_iou))
    R = np.array(R)
    np.savez(out / "calib_signals.npz", R=R, signals=np.array(SIGNALS), paths=np.array(paths))
    cal = calibrate_from_signals(R, cfg.calibration.alpha, cfg.calibration.eps, cfg.calibration.seed)
    cal.save(out / "calibration.json")
    thr = {b: calibrate_scalar(np.array(v), cfg.calibration.alpha, cfg.calibration.seed)
           for b, v in base.items()}
    write_json(out / "baseline_thresholds.json", thr)
    write_json(out / "calib_baseline_scores.json", base)
    print("family thresholds:", {k: round(v, 3) for k, v in cal.tau.items()})
    print("baseline thresholds:", {k: round(v, 3) for k, v in thr.items()})


if __name__ == "__main__":
    main()
