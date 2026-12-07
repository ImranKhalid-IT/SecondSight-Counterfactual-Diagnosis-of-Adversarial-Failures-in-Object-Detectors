"""Step 2: run the ten attacks on every held-out test image and record success
and side effects (Table 3). Adversarial images are saved as PNG so that every
later step sees exactly the quantised image."""
from common import load_splits, parse, progress

import numpy as np

from secondsight.detectors import make_detector
from secondsight.geometry import box_area, iou_matrix
from secondsight.io import image_rng, load_image, save_image, write_jsonl
from secondsight.outcomes import ATTACK_FAMILY, ATTACKS, attack_success, side_effects


def choose_target(D, h, w, min_frac):
    """Highest-scoring detection covering at least min_frac of the image."""
    if len(D) == 0:
        return -1
    ok = box_area(D.boxes) / float(h * w) >= min_frac
    if not ok.any():
        return -1
    return int(np.flatnonzero(ok)[np.argmax(D.scores[ok])])


def fab_box(D, h, w, size, rng):
    for _ in range(500):
        x0, y0 = int(rng.integers(0, max(1, w - size))), int(rng.integers(0, max(1, h - size)))
        b = [x0, y0, min(w, x0 + size), min(h, y0 + size)]
        if len(D) == 0 or iou_matrix(np.array([b]), D.boxes).max() < 0.05:
            return b
    return b


def main():
    def extra(ap):
        ap.add_argument("--attacks", nargs="*", default=list(ATTACKS))
    args, cfg, out = parse(__doc__, extra)
    det = make_detector(cfg)
    mock = cfg.detector.name == "mock"
    if not mock:
        from secondsight.attacks.yolo import run_attack
    else:
        from secondsight.mock_world import mock_attack
    num_classes = det.num_classes
    rows, clean_rows = [], []
    for p in progress(load_splits(out)["test"][: args.limit], desc="attacks"):
        x = load_image(p)
        h, w = x.shape[:2]
        D = det([x])[0]
        clean_rows.append({"image": p, "D": D.to_dict()})
        for a in args.attacks:
            rng = image_rng(cfg.attacks.seed, p, a)
            is_patch = a.startswith("patch")
            t = choose_target(D, h, w, cfg.attacks.min_patch_target_area if is_patch
                              else cfg.attacks.min_target_area)
            row = {"image": p, "attack": a, "family": ATTACK_FAMILY[a], "attempted": t >= 0}
            if t < 0:
                rows.append(row)
                continue
            if mock:
                xa, meta = mock_attack(a, x, D, t, rng)
            else:
                meta = {"target_idx": t, "target_box": D.boxes[t].tolist(),
                        "target_cls": int(D.classes[t])}
                if ATTACK_FAMILY[a] == "sub":
                    meta["new_cls"] = int((meta["target_cls"] + 1 + rng.integers(0, num_classes - 1)) % num_classes)
                if ATTACK_FAMILY[a] == "fab":
                    meta["fab_box"] = fab_box(D, h, w, cfg.attacks.fab_size, rng)
                    meta["fab_cls"] = int(rng.integers(0, num_classes))
                xa = run_attack(a, det, x, meta, cfg.attacks, rng)
            adv_path = out / "attacks" / a / (p.split("/")[-1].rsplit(".", 1)[0] + ".png")
            save_image(adv_path, xa)
            Da = det([xa])[0]
            ok = attack_success(a, D, Da, meta, cfg.signals.tau_iou, cfg.attacks.global_hide_frac)
            row.update({"success": bool(ok), "meta": meta, "adv_path": str(adv_path),
                        "D_clean": D.to_dict(), "D_adv": Da.to_dict(),
                        "side_effects": side_effects(D, Da, meta, cfg.signals.tau_iou)})
            rows.append(row)
    write_jsonl(out / "attacks.jsonl", rows)
    write_jsonl(out / "clean_test.jsonl", clean_rows)
    for a in args.attacks:
        att = [r for r in rows if r["attack"] == a and r["attempted"]]
        print(f"{a:15s} attempted {len(att):4d}  successful {sum(r['success'] for r in att):4d}")


if __name__ == "__main__":
    main()
