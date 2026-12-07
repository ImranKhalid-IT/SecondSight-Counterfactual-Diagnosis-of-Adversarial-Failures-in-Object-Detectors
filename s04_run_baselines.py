"""Step 4: run the five input-transformation baselines on the clean test images
and on every successful attack."""
from common import parse, progress

from secondsight.baselines import BASELINES, disagreement_score, lost_fraction, transform
from secondsight.detectors import make_detector
from secondsight.io import load_image, read_json, read_jsonl, write_jsonl
from secondsight.outcomes import recovered_by_baseline
from secondsight.types import Detections


def main():
    args, cfg, out = parse(__doc__)
    det = make_detector(cfg)
    thr = read_json(out / "baseline_thresholds.json")
    tau = cfg.signals.tau_iou
    rows = []
    for r in progress(read_jsonl(out / "clean_test.jsonl")[: args.limit], desc="clean"):
        x, D = load_image(r["image"]), Detections.from_dict(r["D"])
        DT = det([transform(b, x, cfg.baselines) for b in BASELINES])
        for b, Db in zip(BASELINES, DT):
            sc = disagreement_score(D, Db, tau)
            rows.append({"image": r["image"], "attack": "clean", "method": b, "score": sc,
                         "alert": sc > thr[b], "lost_frac": lost_fraction(D, Db, tau)})
    for r in progress([r for r in read_jsonl(out / "attacks.jsonl") if r.get("success")], desc="attacked"):
        x, Da = load_image(r["adv_path"]), Detections.from_dict(r["D_adv"])
        DT = det([transform(b, x, cfg.baselines) for b in BASELINES])
        for b, Db in zip(BASELINES, DT):
            sc = disagreement_score(Da, Db, tau)
            rows.append({"image": r["image"], "attack": r["attack"], "method": b, "score": sc,
                         "alert": sc > thr[b],
                         "recovered_ok": recovered_by_baseline(r["attack"], Db, r["meta"], tau)})
    write_jsonl(out / "baselines.jsonl", rows)


if __name__ == "__main__":
    main()
