"""Step 3 (Algorithm 4): run SecondSight on the clean test images and on every
successful attack; store scores, alert, failure type, report and recovery."""
from common import parse, progress

import numpy as np

from secondsight.calibration import Calibration
from secondsight.detectors import make_detector
from secondsight.diagnose import diagnose_from_signals
from secondsight.io import image_rng, load_image, read_jsonl, write_jsonl
from secondsight.outcomes import recovered_by_secondsight
from secondsight.signals import extract_signals
from secondsight.types import Detections


def run(det, cfg, cal, x, D, key):
    rng = image_rng(cfg.data.seed, key, "secondsight")
    sres = extract_signals(x, det, cfg.views, cfg.signals, rng, cfg.detector.batch_size, D=D)
    diag = diagnose_from_signals(sres, cal, cfg.signals, cfg.report)
    s = diag.summary()
    s["lost"] = np.round(sres.lost, 4).tolist()
    s["flip"] = np.round(sres.flip, 4).tolist()
    s["n_views"] = 7 + len(sres.windows)
    return s


def main():
    args, cfg, out = parse(__doc__)
    det = make_detector(cfg)
    cal = Calibration.load(out / "calibration.json")
    rows = []
    for r in progress(read_jsonl(out / "clean_test.jsonl")[: args.limit], desc="clean"):
        s = run(det, cfg, cal, load_image(r["image"]), Detections.from_dict(r["D"]), r["image"])
        rows.append({"image": r["image"], "attack": "clean", **s})
    attacks = [r for r in read_jsonl(out / "attacks.jsonl") if r.get("success")]
    for r in progress(attacks, desc="attacked"):
        Da = Detections.from_dict(r["D_adv"])
        s = run(det, cfg, cal, load_image(r["adv_path"]), Da, r["adv_path"])
        s["recovered_ok"] = recovered_by_secondsight(r["attack"], s, Da, r["meta"], cfg.signals.tau_iou)
        rows.append({"image": r["image"], "attack": r["attack"], "family": r["family"], **s})
    write_jsonl(out / "secondsight.jsonl", rows)
    clean = [r for r in rows if r["attack"] == "clean"]
    print(f"clean false-alarm rate: {np.mean([r['alert'] for r in clean]):.3f} "
          f"(target alpha = {cal.alpha})")


if __name__ == "__main__":
    main()
