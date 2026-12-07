"""Step 8: draw every result figure from <results>/*.csv (PDF + PNG).

    python scripts/s08_make_figures.py --results outputs/results
    python scripts/s08_make_figures.py --results results_reported --out-fig figures_reported
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from secondsight.plots import ALL_FIGURES, load  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs/results")
    ap.add_argument("--out-fig", default=None)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    R = load(a.results)
    out = Path(a.out_fig or Path(a.results).parent / "figures")
    for name, fn in ALL_FIGURES.items():
        if a.only and name not in a.only:
            continue
        try:
            fn(R, out)
            print("ok  ", name)
        except Exception as e:  # keep going: some figures need optional results (e.g. XAI)
            print("skip", name, "->", type(e).__name__, e)
    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
