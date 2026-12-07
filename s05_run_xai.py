"""Step 5 (Section 3.7): explanation analysis.

(a) Detection-level evidence (Table 9): for every fabricated and every
    substituted detection, compare counterfactual signals (vanish / flip rate
    from step 3) with saliency mass outside the box (Eq. 34) for Grad-CAM++,
    ODAM and D-RISE, plus two controls (confidence, relative box area).
(b) Faithfulness (Table 10): deletion AUC (Eq. 35) of each saliency method and
    of a random map on detections of clean test images, with time and memory.

Grad-CAM++ and ODAM need the PyTorch YOLOv8 wrapper; with the mock detector
only D-RISE and the random map are computed.
"""
from common import parse, progress

import time
import tracemalloc

import numpy as np

from secondsight.detectors import make_detector
from secondsight.geometry import box_area, match
from secondsight.io import load_image, read_jsonl, write_jsonl
from secondsight.outcomes import fabricated_index
from secondsight.types import Detections
from secondsight.xai.drise import drise
from secondsight.xai.metrics import deletion_auc, outside_box_ratio, random_saliency


def saliency_methods(det, cfg, mock):
    methods = {}
    if not mock:
        from secondsight.xai.gradient import gradient_saliency
        methods["gradcampp"] = lambda x, d, rng: gradient_saliency(det, x, d.boxes[0], int(d.classes[0]), "gradcampp")
        methods["odam"] = lambda x, d, rng: gradient_saliency(det, x, d.boxes[0], int(d.classes[0]), "odam")
    methods["drise"] = lambda x, d, rng: drise(x, d, det, cfg.xai.drise_masks, cfg.xai.drise_grid,
                                               cfg.xai.drise_p, rng)[0]
    return methods


def main():
    args, cfg, out = parse(__doc__)
    det = make_detector(cfg)
    mock = cfg.detector.name == "mock"
    methods = saliency_methods(det, cfg, mock)
    tau = cfg.signals.tau_iou
    ss = {(r["image"], r["attack"]): r for r in read_jsonl(out / "secondsight.jsonl")}

    # (a) detection-level evidence
    ev_rows = []
    attacks = [r for r in read_jsonl(out / "attacks.jsonl")
               if r.get("success") and r["family"] in ("fab", "sub")][: args.limit]
    for r in progress(attacks, desc="evidence"):
        Da = Detections.from_dict(r["D_adv"])
        if r["family"] == "fab":
            i = fabricated_index(Da, r["meta"], tau)
        else:
            i = int(match(Detections([r["meta"]["target_box"]], [0], [1.0]), Da, tau)[0])
        if i < 0:
            continue
        s = ss[(r["image"], r["attack"])]
        x = load_image(r["adv_path"])
        d = Da.subset([i])
        row = {"image": r["image"], "attack": r["attack"],
               "group": "fabricated" if r["family"] == "fab" else "substituted",
               "vanish": s["lost"][i], "flip": s["flip"][i], "confidence": float(d.scores[0]),
               "box_area": float(box_area(d.boxes)[0] / (x.shape[0] * x.shape[1]))}
        rng = np.random.default_rng(0)
        for m, fn in methods.items():
            row[f"out_{m}"] = outside_box_ratio(fn(x, d, rng), d.boxes[0])
        ev_rows.append(row)
    write_jsonl(out / "xai_evidence.jsonl", ev_rows)

    # (b) faithfulness on clean detections
    fa_rows = []
    budget = cfg.xai.max_detections
    for r in progress(read_jsonl(out / "clean_test.jsonl"), desc="faithfulness"):
        if budget <= 0:
            break
        D = Detections.from_dict(r["D"])
        if len(D) == 0:
            continue
        x = load_image(r["image"])
        for i in range(len(D)):
            if budget <= 0:
                break
            d = D.subset([i])
            rng = np.random.default_rng(i)
            row = {"image": r["image"], "det": i}
            for m, fn in list(methods.items()) + [("random", lambda x, d, rng: random_saliency(x.shape[:2], rng))]:
                tracemalloc.start()
                if not mock:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                sal = fn(x, d, rng)
                row[f"time_{m}"] = time.perf_counter() - t0
                mem = tracemalloc.get_traced_memory()[1] / 1e9
                tracemalloc.stop()
                if not mock and torch.cuda.is_available():
                    mem = max(mem, torch.cuda.max_memory_allocated() / 1e9)
                row[f"mem_{m}"] = mem
                row[f"del_{m}"] = deletion_auc(x, sal, d.boxes[0], int(d.classes[0]), det,
                                               cfg.xai.deletion_steps, tau)
            fa_rows.append(row)
            budget -= 1
    write_jsonl(out / "xai_faithfulness.jsonl", fa_rows)


if __name__ == "__main__":
    main()
