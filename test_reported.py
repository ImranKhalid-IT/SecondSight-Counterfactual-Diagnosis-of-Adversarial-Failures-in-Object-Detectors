"""The paper's own numbers (results_reported/) must regenerate every figure and
table, and the derived statistics quoted in the text must match."""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secondsight.plots import ALL_FIGURES, BASES, load, _auroc_table, _rec_table  # noqa: E402


@pytest.fixture(scope="module")
def R():
    return load(ROOT / "results_reported")


def test_headline_numbers(R):
    T = _auroc_table(R)
    assert round(T["OURS"].mean(), 3) == 0.762
    assert round(T[BASES].max(axis=1).mean(), 3) == 0.704
    assert int((T["OURS"] > T[BASES].max(axis=1)).sum()) == 7          # first on seven attacks
    ranks = T.round(2).rank(axis=1, ascending=False)
    assert ranks["OURS"].mean() == pytest.approx(1.50)
    assert round(_rec_table(R).mean()["OURS"], 3) == 0.577
    c = R["confusion"]
    assert c["count"].sum() == 597


def test_all_figures(R, tmp_path):
    for name, fn in ALL_FIGURES.items():
        fn(R, tmp_path)
        assert (tmp_path / f"{name}.pdf").exists()


def test_tables(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "scripts" / "s07_make_tables.py"),
                    "--results", str(ROOT / "results_reported"), "--out-tex", str(tmp_path)], check=True)
    assert (tmp_path / "detection.tex").read_text().count(r"\textbf{0.762}") == 1
