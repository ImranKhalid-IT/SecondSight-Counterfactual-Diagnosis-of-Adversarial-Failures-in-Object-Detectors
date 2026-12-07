"""Step 0: choose the clean calibration set C (n_calib images) and the disjoint
held-out test set (n_test images). For the mock detector, synthetic images are
generated instead of reading COCO."""
from common import parse, write_json

from pathlib import Path

import numpy as np

from secondsight.io import save_image


def main():
    args, cfg, out = parse(__doc__)
    rng = np.random.default_rng(cfg.data.seed)
    n_cal, n_test = cfg.calibration.n_calib, cfg.data.n_test
    if cfg.detector.name == "mock":
        from secondsight.mock_world import make_image
        paths = []
        for i in range(n_cal + n_test):
            p = out / "data" / f"mock_{i:05d}.png"
            save_image(p, make_image(rng))
            paths.append(str(p))
    else:
        root = Path(cfg.data.coco_images)
        paths = sorted(str(p) for p in root.glob("*.jpg"))
        if len(paths) < n_cal + n_test:
            raise SystemExit(f"found {len(paths)} images in {root}, need {n_cal + n_test}")
        paths = [paths[i] for i in rng.permutation(len(paths))]
    splits = {"calib": paths[:n_cal], "test": paths[n_cal:n_cal + n_test]}
    write_json(out / "splits.json", splits)
    print(f"calibration: {len(splits['calib'])} images, test: {len(splits['test'])} images")


if __name__ == "__main__":
    main()
