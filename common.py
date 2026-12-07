"""Shared helpers for the pipeline scripts."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from secondsight.config import load_config, to_dict  # noqa: E402
from secondsight.io import read_json, seed_everything, write_json  # noqa: E402


def parse(description: str, extra=None):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--out", default=None, help="output directory (overrides data.out_dir)")
    ap.add_argument("--limit", type=int, default=None, help="process at most N images (debugging)")
    if extra:
        extra(ap)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.out:
        cfg.data.out_dir = args.out
    out = Path(cfg.data.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config_used.json", to_dict(cfg))
    seed_everything(cfg.data.seed)
    return args, cfg, out


def load_splits(out: Path) -> dict:
    return read_json(out / "splits.json")


def progress(it, total=None, desc=""):
    try:
        from tqdm import tqdm
        return tqdm(it, total=total, desc=desc)
    except ImportError:
        return it
