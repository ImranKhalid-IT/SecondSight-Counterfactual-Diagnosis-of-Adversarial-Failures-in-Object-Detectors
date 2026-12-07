#!/usr/bin/env bash
# Full SecondSight pipeline.
#   bash run_all.sh                       # paper setting (YOLOv8s, COCO val2017, GPU)
#   bash run_all.sh configs/mock.yaml     # CPU smoke test with the mock detector
set -euo pipefail
CFG=${1:-configs/default.yaml}
OUT=$(python -c "import yaml,sys; print(yaml.safe_load(open('$CFG'))['data']['out_dir'])")

python scripts/s00_prepare_data.py   --config "$CFG"   # calibration / test split
python scripts/s01_calibrate.py      --config "$CFG"   # Algorithm 3 (clean images only)
python scripts/s02_run_attacks.py    --config "$CFG"   # ten attacks, Table 3
python scripts/s03_run_secondsight.py --config "$CFG"  # Algorithm 4
python scripts/s04_run_baselines.py  --config "$CFG"   # five baselines
python scripts/s05_run_xai.py        --config "$CFG"   # Section 3.7 / Tables 9-10
python scripts/s06_evaluate.py       --config "$CFG"   # all result tables as CSV
python scripts/s07_make_tables.py    --results "$OUT/results"
python scripts/s08_make_figures.py   --results "$OUT/results"
echo "done: $OUT"
