# SecondSight: Counterfactual Diagnosis of Adversarial Failures in Object Detectors

Reproducible code for the paper. SecondSight re-runs a frozen detector on
counterfactual views of an image (7 denoising views and about 100 occlusion
views), turns the changes into six signals and three failure-family scores
(omission, substitution, fabrication), and raises a typed alert using
thresholds fitted on clean images only, with a conformal bound on the clean
false-alarm rate.

## Important: what this code is

* The method (Section 3, Eqs. 1–35, Algorithms 1–4) is implemented exactly
  as written in the paper. Every function cites the equation it implements.
* **This code was written from the paper, not taken from the original
  experiment code.** Where the paper leaves a choice open (values marked
  `[?]` in Table 2, the attack settings, the baseline scoring rule), the
  choice is listed as `TODO-confirm` in `configs/default.yaml`. With
  different values the numbers will differ from the paper. Fill in the
  original values before claiming exact reproduction.
* The CPU parts (method, baselines, D-RISE, evaluation, tables, figures) are
  tested end to end with a synthetic mock detector. The PyTorch parts
  (YOLOv8 wrapper, attacks, Grad-CAM++, ODAM) need a GPU environment with
  `ultralytics` and have not been run in the environment where this
  repository was written; test them on a few images first (`--limit 5`).

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

COCO val2017 images go in `data/coco/val2017/`
(http://images.cocodataset.org/zips/val2017.zip). YOLOv8s weights
(`yolov8s.pt`) are downloaded automatically by `ultralytics`.

## Quick check (CPU, about 5 minutes, no PyTorch)

```bash
pytest -q                              # 11 unit tests (Eqs. 2-33, Proposition 1)
bash run_all.sh configs/mock.yaml      # full pipeline on the mock detector
```

## Regenerate the paper's figures and tables from its reported numbers

`results_reported/` holds every number of Tables 3–10 as CSV.

```bash
python scripts/s08_make_figures.py --results results_reported --out-fig figures_reported
python scripts/s07_make_tables.py  --results results_reported --out-tex tables_reported
```

## Full experiment (YOLOv8s, COCO val2017, GPU)

```bash
bash run_all.sh                        # = configs/default.yaml
```

| Step | Script | Paper |
|---|---|---|
| 0 | `scripts/s00_prepare_data.py` | 300 calibration + 296 test images, disjoint, seeded |
| 1 | `scripts/s01_calibrate.py` | Algorithm 3; baseline thresholds on the same images |
| 2 | `scripts/s02_run_attacks.py` | ten attacks, success and side effects (Table 3) |
| 3 | `scripts/s03_run_secondsight.py` | Algorithm 4 on clean and attacked images |
| 4 | `scripts/s04_run_baselines.py` | Blur, Median, Bit-depth, JPEG, LGS |
| 5 | `scripts/s05_run_xai.py` | Grad-CAM++, ODAM, D-RISE; Eqs. 34–35 |
| 6 | `scripts/s06_evaluate.py` | all result CSVs (Tables 3–10) |
| 7 | `scripts/s07_make_tables.py` | LaTeX tables |
| 8 | `scripts/s08_make_figures.py` | Figures 2–11 |

Each step writes to `data.out_dir` (default `outputs/yolov8s_coco/`) and
records the configuration it used in `config_used.json`. Every random
choice (data split, occlusion offsets, attack targets, noise) is seeded per
image, so a rerun gives the same result.

## Where each part of the paper lives

| Paper | Code |
|---|---|
| Eq. 1 detections, Eqs. 2–3 IoU and matching | `secondsight/types.py`, `secondsight/geometry.py` |
| Eqs. 4–6 failure sets, attack success | `secondsight/outcomes.py` |
| Eqs. 8–15, Algorithm 1 (views) | `secondsight/views.py` |
| Eqs. 16–23, Algorithm 2 (signals) | `secondsight/signals.py` |
| Eqs. 24–27, Algorithm 3 (calibration) | `secondsight/calibration.py` |
| Eqs. 28–33, Algorithm 4 (alert, type, report) | `secondsight/diagnose.py` |
| Eq. 34 outside-box ratio, Eq. 35 deletion AUC | `secondsight/xai/metrics.py` |
| Grad-CAM++, ODAM / D-RISE | `secondsight/xai/gradient.py` / `secondsight/xai/drise.py` |
| Ten attacks with EOT | `secondsight/attacks/yolo.py` |
| Five baselines | `secondsight/baselines.py` |
| Metrics (AUROC, Wilson, bootstrap) | `secondsight/evaluation.py` |
| Table 2 hyperparameters | `configs/default.yaml` |

## Notes

* The conformal threshold (Eq. 27) is finite only if the threshold half of
  the calibration set has at least 3/α − 1 images (29 for α = 0.10). With
  fewer images the method never raises an alert.
* Recovery for SecondSight is read from its report; recovery for a baseline
  is read from the detector output on the transformed image (Section 4.5).
* The mock detector and mock attacks (`secondsight/detectors/mock.py`,
  `secondsight/mock_world.py`) exist only to test the code. Their numbers
  say nothing about YOLOv8.

