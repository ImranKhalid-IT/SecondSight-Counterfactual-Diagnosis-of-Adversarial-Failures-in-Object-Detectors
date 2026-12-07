"""Step 7: LaTeX (booktabs) versions of the result tables from <results>/*.csv.

    python scripts/s07_make_tables.py --results outputs/results --out-tex outputs/tables
    python scripts/s07_make_tables.py --results results_reported   # the paper's numbers
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from secondsight.plots import ATTACKS, BASES, METHODS, NAME, load  # noqa: E402


def esc(s: str) -> str:
    return str(s).replace("_", r"\_")


def fmt(v, d=2):
    return "--" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"


def mark(vals: dict, higher=True, d=2) -> dict:
    """Bold the best and underline the second best (ties share the mark)."""
    r = {k: round(v, d) for k, v in vals.items() if np.isfinite(v)}
    uniq = sorted(set(r.values()), reverse=higher)
    out = {}
    for k, v in vals.items():
        s = fmt(v, d)
        if k in r and uniq and r[k] == uniq[0]:
            s = rf"\textbf{{{s}}}"
        elif k in r and len(uniq) > 1 and r[k] == uniq[1]:
            s = rf"\underline{{{s}}}"
        out[k] = s
    return out


def table(caption, label, header, rows, spec):
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    return (f"\\begin{{table}}[!htbp]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\small\n"
            f"\\resizebox{{\\textwidth}}{{!}}{{%\n\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header} \\\\\n\\midrule\n"
            f"{body}\n\\bottomrule\n\\end{{tabular}}}}\n\\end{{table}}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs/results")
    ap.add_argument("--out-tex", default=None)
    a = ap.parse_args()
    R = load(a.results)
    out = Path(a.out_tex or Path(a.results).parent / "tables")
    out.mkdir(parents=True, exist_ok=True)

    aq = R["attack_quality"]
    rows = [[esc(r.attack), r.family, str(r.attempted), str(r.successful), fmt(r.success_rate),
             f"[{r.ci_lo:.3f}, {r.ci_hi:.3f}]", fmt(r.side_mean), f"{r.side_median:g} [{r.side_q1:g}, {r.side_q3:g}]"]
            for r in aq.itertuples()]
    (out / "attack_quality.tex").write_text(table(
        "Attack quality on the held-out test set.", "tab:attacks",
        r"Attack & Failure type & Attempted & Successful & Success rate & 95\% CI & Side effects (mean) $\downarrow$ & Median [Q1, Q3]",
        rows, "@{}llrrcccc@{}"))

    D = R["detection"]
    T = D.pivot(index="attack", columns="method", values="auroc")
    ours = D[D.method == "OURS"].set_index("attack")
    rows = []
    for at in [x for x in ATTACKS if x in T.index]:
        m = mark({k: T.loc[at, k] for k in METHODS})
        best = T.loc[at, BASES].max()
        o = ours.loc[at]
        rows.append([esc(at), str(int(o.n)), f"{m['OURS']} [{o.ci_lo:.2f}, {o.ci_hi:.2f}]"] +
                    [m[b] for b in BASES] + [fmt(best), f"{T.loc[at, 'OURS'] - best:+.2f}",
                                             fmt(o.auprc), fmt(o.tpr5), fmt(o.tpr_star)])
    mm = mark({k: T[k].mean() for k in METHODS}, d=3)
    rows.append(["Macro mean", "--", mm["OURS"]] + [mm[b] for b in BASES] +
                [fmt(T[BASES].max(axis=1).mean(), 3), f"{(T['OURS'] - T[BASES].max(axis=1)).mean():+.3f}",
                 fmt(ours.auprc.mean(), 3), fmt(ours.tpr5.mean(), 3), fmt(ours.tpr_star.mean(), 3)])
    (out / "detection.tex").write_text(table(
        "Image-level attack detection (AUROC).", "tab:auroc",
        "Attack & $n$ & OURS [95\\% CI] & " + " & ".join(NAME[b] for b in BASES) +
        r" & Best baseline & $\Delta$AUROC & AUPRC & TPR@5\% & TPR$^\ast$", rows, "@{}lrlcccccccccc@{}"))

    S = R["signals"].pivot(index="signal", columns="attack", values="auroc")
    cols = [x for x in ATTACKS if x in S.columns]
    rows = [[esc(s)] + [fmt(S.loc[s, c]) for c in cols] for s in S.index]
    (out / "signals.tex").write_text(table("AUROC of each signal and family score.", "tab:signals",
                                           "Signal & " + " & ".join(esc(c) for c in cols), rows,
                                           "@{}l" + "c" * len(cols) + "@{}"))

    C = R["confusion"].pivot(index="true", columns="pred", values="count")
    labs = ["Omission", "Substitution", "Fabrication"]
    rows = [[t] + [str(int(C.loc[t, p])) for p in labs] + [str(int(C.loc[t].sum()))] for t in labs]
    rep = R["diagnosis_metrics"]
    rows += [[r["class"], fmt(r.precision, 3), fmt(r.recall, 3), fmt(r.f1, 3), str(int(r.support))]
             for _, r in rep.iterrows()]
    (out / "confusion.tex").write_text(table("Failure-type classification of alerted attacks.", "tab:confusion",
                                             "True class / metric & Omission / P & Substitution / R & Fabrication / F1 & Support",
                                             rows, "@{}lcccc@{}"))

    Rc = R["recovery"]
    P = Rc.pivot(index="attack", columns="method", values="rate")
    o = Rc[Rc.method == "OURS"].set_index("attack")
    rows = []
    for at in [x for x in ATTACKS if x in P.index]:
        m = mark({k: P.loc[at, k] for k in METHODS})
        rows.append([esc(at), str(int(o.loc[at, "n"]))] + [m[k] for k in METHODS] +
                    [f"[{o.loc[at, 'ci_lo']:.2f}, {o.loc[at, 'ci_hi']:.2f}]"])
    mm = mark({k: P[k].mean() for k in METHODS}, d=3)
    rows.append(["Macro mean", "--"] + [mm[k] for k in METHODS] + ["--"])
    (out / "recovery.tex").write_text(table("Recovery rate on successful attacks.", "tab:recovery",
                                            "Attack & $n$ & " + " & ".join(NAME[k] for k in METHODS) + r" & OURS 95\% CI",
                                            rows, "@{}lrccccccc@{}"))

    cc = R["clean_cost"].set_index("method").loc[METHODS]
    rows = [["Clean detections lost $\\downarrow$"] + list(mark(dict(cc.lost_frac), higher=False).values()),
            ["Spurious recovered objects / image"] + [fmt(v) if np.isfinite(v) else "n/a" for v in cc.spurious_per_image],
            ["Clean false-alarm rate $\\downarrow$"] + list(mark(dict(cc.false_alarm), higher=False, d=3).values())]
    (out / "clean_cost.tex").write_text(table("Cost on clean test images.", "tab:cleancost",
                                              "Measure & " + " & ".join(NAME[k] for k in METHODS), rows, "@{}lcccccc@{}"))

    ev = R["evidence"]
    if len(ev):
        E = ev.set_index(["measure", "group"])
        rows = []
        for m in dict.fromkeys(ev.measure):
            cells = []
            for g in ("fabricated", "substituted"):
                r = E.loc[(m, g)] if (m, g) in E.index else None
                cells.append("--" if r is None else f"{r['mean']:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]")
            diff = E.loc[(m, "fabricated"), "mean"] - E.loc[(m, "substituted"), "mean"]
            rows.append([esc(m)] + cells + [f"{diff:+.2f}"])
        (out / "evidence.tex").write_text(table("Detection-level evidence.", "tab:evidence",
                                                "Measure & Fabricated & Substituted & Difference", rows, "@{}lccc@{}"))
    fa = R["faithfulness"]
    if len(fa):
        rows = [[r.method, f"{r.del_mean:.3f} $\\pm$ {r.del_sd:.3f}", f"[{r.ci_lo:.3f}, {r.ci_hi:.3f}]",
                 str(int(r.n)), f"{r.time_s:.3f}", f"{r.mem_gb:.1f}"] for r in fa.itertuples()]
        (out / "faithfulness.tex").write_text(table("Faithfulness and cost of saliency methods.", "tab:faithfulness",
                                                    r"Method & Deletion AUC $\downarrow$ & 95\% CI & Detections & Time (s) & Memory (GB)",
                                                    rows, "@{}lccccc@{}"))
    print(f"tables written to {out}")


if __name__ == "__main__":
    main()
