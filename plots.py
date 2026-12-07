"""All result figures of the paper, drawn from the CSV files written by
scripts/s06_evaluate.py (or from results_reported/, the paper's own numbers)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ATTACKS = ["hide", "hide_eot", "global_hide", "patch", "patch_eot",
           "mislabel", "mislabel_eot", "patch_mislabel", "fab", "fab_eot"]
FAMILY = {"hide": "Omission", "hide_eot": "Omission", "global_hide": "Omission", "patch": "Omission",
          "patch_eot": "Omission", "mislabel": "Substitution", "mislabel_eot": "Substitution",
          "patch_mislabel": "Substitution", "fab": "Fabrication", "fab_eot": "Fabrication"}
FAM_COLOR = {"Omission": "#6a4ce0", "Substitution": "#e84545", "Fabrication": "#1a9a2a"}
FAM_MARKER = {"Omission": "o", "Substitution": "s", "Fabrication": "^"}
METHODS = ["OURS", "blur", "median", "bitdepth", "jpeg", "lgs"]
BASES = METHODS[1:]
NAME = {"OURS": "OURS", "blur": "Blur", "median": "Median", "bitdepth": "Bit-depth", "jpeg": "JPEG", "lgs": "LGS"}
COLOR = {"OURS": "#2878d6", "blur": "#f07431", "median": "#00b894", "bitdepth": "#f0a500",
         "jpeg": "#e77fab", "lgs": "#188a20"}
PAIRS = [("hide", "hide_eot"), ("mislabel", "mislabel_eot"), ("fab", "fab_eot"), ("patch", "patch_eot")]
SIGNALS = ["stable_new", "new_den", "new_occ", "lost_max", "flip_max", "occ_flip"]
FAM_SIGNALS = {"Omission": ["stable_new", "new_den", "new_occ"], "Substitution": ["flip_max", "occ_flip"],
               "Fabrication": ["lost_max"]}
FAM_SCORE = {"Omission": "S_om", "Substitution": "S_sub", "Fabrication": "S_fab"}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "savefig.bbox": "tight", "savefig.dpi": 200})


def load(results: Path) -> dict:
    results = Path(results)
    return {p.stem: pd.read_csv(p) for p in results.glob("*.csv")}


def _auroc_table(R) -> pd.DataFrame:
    return R["detection"].pivot(index="attack", columns="method", values="auroc").loc[ATTACKS, METHODS]


def _rec_table(R) -> pd.DataFrame:
    return R["recovery"].pivot(index="attack", columns="method", values="rate").loc[ATTACKS, METHODS]


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)


# ---------------------------------------------------------------- figure 2
def fig_ours_vs_strongest(R, out):
    T = _auroc_table(R)
    ours = R["detection"].query("method == 'OURS'").set_index("attack").loc[ATTACKS]
    best = T[BASES].max(axis=1)
    delta = T["OURS"] - best
    order = delta.sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for y, a in enumerate(order):
        names = [NAME[b] for b in BASES if abs(T.loc[a, b] - best[a]) < 1e-9]
        ax.plot([best[a], T.loc[a, "OURS"]], [y, y], color="#9cc3ee", lw=5, alpha=0.7, zorder=1)
        ax.errorbar(T.loc[a, "OURS"], y, xerr=[[T.loc[a, "OURS"] - ours.loc[a, "ci_lo"]],
                                                 [ours.loc[a, "ci_hi"] - T.loc[a, "OURS"]]],
                    fmt="o", color=COLOR["OURS"], ms=7, capsize=3, zorder=3)
        ax.plot(best[a], y, "o", mfc="white", mec="#555", mew=2, ms=9, zorder=2)
        ax.text(min(best[a], T.loc[a, "OURS"]) - 0.012, y, "/".join(names), ha="right", va="center",
                color="#555", fontsize=8)
        col = COLOR["OURS"] if delta[a] > 0 else "#555"
        ax.text(1.005, y, f"{delta[a]:+.2f}", transform=ax.get_yaxis_transform(), va="center",
                color=col, fontweight="bold")
    ax.axvline(0.5, ls=":", color="#888")
    ax.set_yticks(range(len(order)), order)
    ax.set_xlim(0.3, 1.0)
    ax.set_xlabel("AUROC (successful attacks)")
    ax.plot([], [], "o", color=COLOR["OURS"], label="OURS (95% CI)")
    ax.plot([], [], "o", mfc="white", mec="#555", mew=2, label="Strongest of five baselines")
    ax.legend(loc="lower right", frameon=True)
    ax.set_title("$\\Delta$AUROC", loc="right", fontsize=9, fontweight="bold")
    _save(fig, out, "ours_vs_strongest")


# ---------------------------------------------------------------- figure 10
def fig_attack_strength(R, out):
    aq = R["attack_quality"].set_index("attack")
    d = R["detection"].query("method == 'OURS'").set_index("attack")
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for a in ATTACKS:
        if a not in aq.index:
            continue
        f = FAMILY[a]
        x, y = aq.loc[a, "success_rate"], d.loc[a, "auroc"]
        ax.errorbar(x, y, yerr=[[y - d.loc[a, "ci_lo"]], [d.loc[a, "ci_hi"] - y]], fmt="none",
                    ecolor=FAM_COLOR[f], alpha=0.5)
        ax.scatter(x, y, s=60 + 60 * aq.loc[a, "side_mean"], color=FAM_COLOR[f], marker=FAM_MARKER[f],
                   edgecolor="white", zorder=3)
        ax.annotate(a, (x, y), xytext=(6, 6), textcoords="offset points", fontweight="bold", fontsize=8)
    for s, e in PAIRS:
        if s in aq.index and e in aq.index:
            ax.annotate("", xy=(aq.loc[e, "success_rate"], d.loc[e, "auroc"]),
                        xytext=(aq.loc[s, "success_rate"], d.loc[s, "auroc"]),
                        arrowprops=dict(arrowstyle="-|>", ls="--", color="#888", lw=1.3))
    ax.axhline(0.5, ls=":", color="#888")
    ax.set_xlabel("Attack success rate")
    ax.set_ylabel("OURS detection AUROC")
    for f in FAM_COLOR:
        ax.scatter([], [], color=FAM_COLOR[f], marker=FAM_MARKER[f], label=f)
    ax.plot([], [], ls="--", color="#888", label="standard $\\rightarrow$ EOT (adaptive)")
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, out, "attack_strength")


# ---------------------------------------------------------------- figure 4
def fig_signal_specialisation(R, out):
    S = R["signals"].pivot(index="signal", columns="attack", values="auroc")
    cols = [a for a in ATTACKS if a in S.columns]
    fig, axs = plt.subplots(2, 2, figsize=(11, 8), gridspec_kw={"width_ratios": [1.7, 1]})
    M = S.loc[SIGNALS, cols].values
    ax = axs[0, 0]
    im = ax.imshow(M, cmap="RdBu", vmin=0.25, vmax=1.0, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(M[i, j] - 0.6) > 0.25 else "black")
    ax.set_xticks(range(len(cols)), cols, rotation=40, ha="right")
    ax.set_yticks(range(len(SIGNALS)), SIGNALS)
    ax.grid(False)
    ax.set_title("(a) Single-signal AUROC by attack", loc="left", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.03, label="AUROC (0.5 = chance)")
    # (b) mean per failure type
    ax = axs[0, 1]
    fams = list(FAM_COLOR)
    B = np.array([[S.loc[s, [a for a in cols if FAMILY[a] == f]].mean() for f in fams] for s in SIGNALS])
    ax.imshow(B, cmap="RdBu", vmin=0.25, vmax=1.0, aspect="auto")
    for i in range(B.shape[0]):
        for j in range(B.shape[1]):
            ax.text(j, i, f"{B[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    fontweight="bold" if B[:, j].argmax() == i else "normal")
    ax.set_xticks(range(3), fams, rotation=20)
    ax.set_yticks(range(len(SIGNALS)), SIGNALS)
    ax.grid(False)
    ax.set_title("(b) Mean AUROC per failure type", loc="left", fontweight="bold")
    # (c) family score vs oracle best single signal
    ax = axs[1, 0]
    for j, a in enumerate(cols):
        f = FAMILY[a]
        fam_v = S.loc[FAM_SCORE[f], a]
        orc = S.loc[SIGNALS, a].max()
        ax.plot([j, j], [fam_v, orc], color="#bbb", lw=2)
        ax.plot(j, orc, "o", mfc="white", mec="#555", mew=2, ms=9)
        ax.plot(j, fam_v, FAM_MARKER[f], color=FAM_COLOR[f], ms=7)
        ax.text(j, max(fam_v, orc) + 0.02, f"{fam_v - orc:+.2f}", ha="center", fontsize=7.5)
    ax.axhline(0.5, ls=":", color="#888")
    ax.set_xticks(range(len(cols)), cols, rotation=40, ha="right")
    ax.set_ylabel("AUROC")
    ax.set_title("(c) Family score vs. post-hoc best single signal", loc="left", fontweight="bold")
    # (d) family score on each true failure type
    ax = axs[1, 1]
    Dm = np.array([[S.loc[FAM_SCORE[r], [a for a in cols if FAMILY[a] == c]].mean() for c in fams] for r in fams])
    ax.imshow(Dm, cmap="Blues", vmin=0.3, vmax=1.0)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{Dm[i, j]:.2f}", ha="center", va="center", fontsize=10,
                    fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(3), fams, rotation=20)
    ax.set_yticks(range(3), [f"{f} score" for f in fams])
    ax.set_xlabel("True failure type of attack")
    ax.grid(False)
    ax.set_title("(d) Mean family-score AUROC per failure type", loc="left", fontweight="bold")
    fig.tight_layout()
    _save(fig, out, "signal_specialisation")


# ---------------------------------------------------------------- figure 3
def fig_baseline_comparison(R, out):
    T = _auroc_table(R).round(2)
    ranks = T.rank(axis=1, ascending=False, method="average")
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    ax = axs[0, 0]
    ax.imshow(ranks.T.values, cmap="Blues_r", vmin=1, vmax=6, aspect="auto")
    for i, m in enumerate(METHODS):
        for j, a in enumerate(ATTACKS):
            v = ranks.loc[a, m]
            ax.text(j, i, f"{v:g}", ha="center", va="center", color="white" if v <= 2 else "black")
    ax.set_xticks(range(len(ATTACKS)), ATTACKS, rotation=40, ha="right")
    ax.set_yticks(range(len(METHODS)), [NAME[m] for m in METHODS])
    ax.grid(False)
    ax.set_title("(a) Rank of each method per attack (1 = best)", loc="left", fontweight="bold")
    ax = axs[0, 1]
    mr = ranks.mean().sort_values()
    for y, (m, v) in enumerate(mr.items()):
        ax.plot([0, v], [y, y], color=COLOR[m], lw=4)
        ax.plot(v, y, "o", color=COLOR[m], ms=9)
        ax.text(v + 0.08, y, f"{v:.2f}", va="center", fontweight="bold")
    ax.set_yticks(range(len(mr)), [NAME[m] for m in mr.index])
    ax.invert_yaxis()
    ax.set_xlim(0, 6.3)
    ax.set_xlabel("Mean rank across attacks (lower = better)")
    ax.set_title("(b) Average rank", loc="left", fontweight="bold")
    ax = axs[1, 0]
    data = [T["OURS"] - T[b] for b in BASES]
    ax.boxplot(data, widths=0.5, showfliers=False)
    rng = np.random.default_rng(0)
    for i, (b, dlt) in enumerate(zip(BASES, data), 1):
        for a, v in dlt.items():
            f = FAMILY[a]
            ax.plot(i + rng.uniform(-0.12, 0.12), v, FAM_MARKER[f], color=FAM_COLOR[f], ms=5)
        ax.text(i, dlt.max() + 0.03, f"mean {dlt.mean():+.2f}", ha="center", fontweight="bold", fontsize=8)
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(range(1, 6), [NAME[b] for b in BASES])
    ax.set_ylabel("AUROC(OURS) − AUROC(baseline)")
    ax.set_title("(c) AUROC margin over each baseline", loc="left", fontweight="bold")
    ax = axs[1, 1]
    for y, b in enumerate(BASES):
        dlt = T["OURS"] - T[b]
        win, tie = int((dlt > 0.005).sum()), int((dlt.abs() <= 0.005).sum())
        lose = len(dlt) - win - tie
        ax.barh(y, win, color=COLOR["OURS"])
        ax.barh(y, tie, left=win, color="#ccc")
        ax.barh(y, lose, left=win + tie, color="#e84545")
        ax.text(win / 2, y, str(win), ha="center", va="center", color="white", fontweight="bold")
        if lose:
            ax.text(win + tie + lose / 2, y, str(lose), ha="center", va="center", color="white", fontweight="bold")
    ax.set_yticks(range(5), [NAME[b] for b in BASES])
    ax.invert_yaxis()
    ax.set_xlabel(f"Number of attacks (of {len(T)})")
    ax.set_title("(d) Head-to-head: OURS vs each baseline", loc="left", fontweight="bold")
    fig.tight_layout()
    _save(fig, out, "baseline_comparison")


# ---------------------------------------------------------------- figure 9
def fig_adaptive(R, out):
    T, Rc = _auroc_table(R), _rec_table(R)
    aq = R["attack_quality"].set_index("attack")
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    ax = axs[0, 0]
    for y, (s, e) in enumerate(PAIRS):
        for off, col, vals in ((-0.15, COLOR["OURS"], (T.loc[s, "OURS"], T.loc[e, "OURS"])),
                               (0.15, "#777", (T.loc[s, BASES].max(), T.loc[e, BASES].max()))):
            ax.annotate("", xy=(vals[1], y + off), xytext=(vals[0], y + off),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=2))
            ax.plot(vals[0], y + off, "o", mfc="white", mec=col, mew=2, ms=8)
            ax.plot(vals[1], y + off, "o", color=col, ms=7)
    ax.axvline(0.5, ls=":", color="#888")
    ax.set_yticks(range(4), [f"{s} → {e}" for s, e in PAIRS])
    ax.invert_yaxis()
    ax.set_xlabel("AUROC")
    ax.plot([], [], color=COLOR["OURS"], lw=2, label="OURS")
    ax.plot([], [], color="#777", lw=2, label="Strongest baseline")
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title("(a) Detection under adaptive (EOT) attacks", loc="left", fontweight="bold")
    ax = axs[0, 1]
    x = np.arange(4)
    std = [T.loc[s, "OURS"] - T.loc[s, BASES].max() for s, _ in PAIRS]
    eot = [T.loc[e, "OURS"] - T.loc[e, BASES].max() for _, e in PAIRS]
    ax.bar(x - 0.2, std, 0.4, color="#9cc3ee", label="standard")
    ax.bar(x + 0.2, eot, 0.4, color="#1f63b8", label="EOT")
    for i in range(4):
        ax.text(i - 0.2, std[i] + (0.004 if std[i] >= 0 else -0.012), f"{std[i]:+.2f}", ha="center", fontsize=8)
        ax.text(i + 0.2, eot[i] + (0.004 if eot[i] >= 0 else -0.012), f"{eot[i]:+.2f}", ha="center", fontsize=8)
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(x, [s for s, _ in PAIRS])
    ax.set_ylabel("AUROC(OURS) − strongest baseline")
    ax.legend(fontsize=8)
    ax.set_title("(b) Margin over strongest baseline", loc="left", fontweight="bold")
    ax = axs[1, 0]
    for i, (s, e) in enumerate(PAIRS):
        for off, a, col in ((-0.2, s, "#b5d3f7"), (0.2, e, "#1f63b8")):
            r = aq.loc[a]
            ax.bar(i + off, r.success_rate, 0.4, color=col,
                   yerr=[[r.success_rate - r.ci_lo], [r.ci_hi - r.success_rate]], capsize=4)
    ax.set_ylim(0.5, 0.92)
    ax.set_xticks(range(4), [s for s, _ in PAIRS])
    ax.set_ylabel("Attack success rate (95% Wilson CI)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#b5d3f7", label="standard"), Patch(color="#1f63b8", label="EOT")], fontsize=8)
    ax.set_title("(c) Attack success: standard vs EOT", loc="left", fontweight="bold")
    ax = axs[1, 1]
    rows = []
    for m in METHODS:
        st = np.mean([Rc.loc[s, m] for s, _ in PAIRS])
        ev = np.mean([Rc.loc[e, m] for _, e in PAIRS])
        rows.append((m, st, ev))
    rows.sort(key=lambda r: -r[1])
    for y, (m, st, ev) in enumerate(rows):
        ax.annotate("", xy=(ev, y), xytext=(st, y), arrowprops=dict(arrowstyle="-|>", color=COLOR[m], lw=2.5))
        ax.plot(st, y, "o", mfc="white", mec=COLOR[m], mew=2, ms=9)
        ax.plot(ev, y, "o", color=COLOR[m], ms=7)
        ax.text(max(st, ev) + 0.02, y, f"{100 * ev / st:.0f}% kept" if st > 0 else "", va="center", fontweight="bold")
    ax.set_yticks(range(len(rows)), [NAME[r[0]] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean recovery rate (4 attack pairs): ○ standard → ● EOT")
    ax.set_title("(d) Recovery retained under EOT", loc="left", fontweight="bold")
    fig.tight_layout()
    _save(fig, out, "adaptive")


# ---------------------------------------------------------------- figure 7
def fig_clean_cost(R, out, alpha: float = 0.10):
    T, Rc = _auroc_table(R), _rec_table(R)
    cc = R["clean_cost"].set_index("method").loc[METHODS]
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    for ax, yv, xv, xl, yl, title in (
            (axs[0, 0], T.mean(), cc.false_alarm, "Clean-image false-alarm rate", "Macro AUROC", "(a) Detection quality vs false alarms"),
            (axs[0, 1], Rc.mean(), cc.lost_frac, "Clean detections lost (fraction)", "Macro recovery rate", "(b) Recovery vs damage to clean images")):
        for m in METHODS:
            ax.scatter(xv[m], yv[m], s=250 if m == "OURS" else 120, marker="*" if m == "OURS" else "o", color=COLOR[m], zorder=3)
            ax.annotate(NAME[m], (xv[m], yv[m]), xytext=(8, 4), textcoords="offset points", fontweight="bold")
        ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.set_title(title, loc="left", fontweight="bold")
    ax = axs[1, 0]
    ax.bar(range(6), cc.false_alarm, color=[COLOR[m] for m in METHODS])
    for i, v in enumerate(cc.false_alarm):
        ax.text(i, v + 0.002, f"{v:.3f}", ha="center", fontweight="bold")
    ax.axhline(alpha, ls="--", color="#c0392b")
    ax.text(5.4, alpha + 0.003, f"target α = {alpha:.2f}", ha="right", color="#c0392b", fontweight="bold")
    ax.set_xticks(range(6), [NAME[m] for m in METHODS])
    ax.set_ylabel("Observed clean-test false-alarm rate")
    ax.set_title("(c) Clean false-alarm rate", loc="left", fontweight="bold")
    ax = axs[1, 1]
    rec = R["recovery"].set_index(["attack", "method"])
    pa = ["patch", "patch_eot", "patch_mislabel"]
    for i, a in enumerate(pa):
        for j, m in enumerate(METHODS):
            v = rec.loc[(a, m), "rate"]
            kw = {}
            if m == "OURS" and np.isfinite(rec.loc[(a, m), "ci_lo"]):
                kw = dict(yerr=[[v - rec.loc[(a, m), "ci_lo"]], [rec.loc[(a, m), "ci_hi"] - v]], capsize=3)
            ax.bar(i + (j - 2.5) * 0.13, v, 0.12, color=COLOR[m], label=NAME[m] if i == 0 else None, **kw)
    ax.set_xticks(range(3), pa)
    ax.set_ylabel("Recovery rate")
    ax.legend(ncol=3, fontsize=8)
    ax.set_title("(d) Patch attacks: recovery (OURS with 95% CI)", loc="left", fontweight="bold")
    fig.tight_layout()
    _save(fig, out, "clean_cost")


# ---------------------------------------------------------------- figure 5
def fig_failure_type(R, out):
    labels = ["Omission", "Substitution", "Fabrication"]
    C = R["confusion"].pivot(index="true", columns="pred", values="count").loc[labels, labels].values.astype(float)
    rep = R["diagnosis_metrics"].set_index("class")
    fig, axs = plt.subplots(2, 2, figsize=(11, 8.5))
    for ax, M, title in ((axs[0, 0], C / np.maximum(1, C.sum(1, keepdims=True)), "(a) Row-normalised (recall view)"),
                         (axs[0, 1], C / np.maximum(1, C.sum(0, keepdims=True)), "(b) Column-normalised (precision view)")):
        ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                txt = f"{100 * M[i, j]:.1f}%"
                if "Row" in title:
                    txt += f"\n(n={int(C[i, j])})"
                if "Column" in title and C[:, j].sum() == 0:
                    txt = "never\npredicted" if i == 1 else ""
                ax.text(j, i, txt, ha="center", va="center", color="white" if M[i, j] > 0.55 else "black",
                        fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(3), labels, rotation=15); ax.set_yticks(range(3), labels)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.grid(False)
        ax.set_title(title, loc="left", fontweight="bold")
    ax = axs[1, 0]
    rr = np.linspace(0.01, 1, 200)
    for f1 in (0.2, 0.4, 0.6, 0.8):
        pp = f1 * rr / (2 * rr - f1)
        ok = (pp > 0) & (pp <= 1.05)
        ax.plot(rr[ok], pp[ok], color="#bbb", lw=1)
        ax.text(1.0, f1 * 1 / (2 - f1), f"F1={f1}", fontsize=7, color="#999")
    for l in labels:
        ax.scatter(rep.loc[l, "recall"], rep.loc[l, "precision"], color=FAM_COLOR[l], marker=FAM_MARKER[l], s=120)
        ax.annotate(f"{l}\nF1={rep.loc[l, 'f1']:.2f}", (rep.loc[l, "recall"], rep.loc[l, "precision"]),
                    xytext=(8, -4), textcoords="offset points", fontweight="bold", fontsize=8)
    for l, mk in (("macro", "D"), ("weighted", "P")):
        ax.scatter(rep.loc[l, "recall"], rep.loc[l, "precision"], color="#555", marker=mk, s=110)
        ax.annotate(f"{l} avg", (rep.loc[l, "recall"], rep.loc[l, "precision"]), xytext=(-60, 4),
                    textcoords="offset points", fontweight="bold", fontsize=8)
    ax.set_xlim(-0.03, 1.05); ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("(c) Precision–recall plane", loc="left", fontweight="bold")
    ax = axs[1, 1]
    n = int(C.sum())
    majority = C.sum(1).max() / max(1, n)
    vals = [("Accuracy", rep.loc["accuracy", "recall"]), ("Weighted F1", rep.loc["weighted", "f1"]),
            ("Weighted precision", rep.loc["weighted", "precision"]),
            ("Balanced accuracy", rep.loc["balanced_accuracy", "recall"]), ("Macro F1", rep.loc["macro", "f1"])]
    for y, (k, v) in enumerate(vals):
        ax.barh(y, v, color="#2470c8" if y < 3 else "#86b9ee")
        ax.text(v + 0.01, y, f"{v:.3f}", va="center", fontweight="bold")
    ax.axvline(1 / 3, ls="--", color="#c0392b"); ax.text(1 / 3 + 0.01, -0.7, "chance (3 classes)", color="#c0392b", fontsize=8)
    ax.axvline(majority, ls=":", color="#333"); ax.text(majority + 0.01, 4.6, f"majority class ({majority:.3f})", fontsize=8)
    ax.set_yticks(range(len(vals)), [k for k, _ in vals]); ax.invert_yaxis(); ax.set_xlim(0, 1)
    ax.set_xlabel("Score")
    ax.set_title(f"(d) Overall diagnosis metrics (N = {n})", loc="left", fontweight="bold")
    fig.tight_layout()
    _save(fig, out, "failure_type")


# ---------------------------------------------------------------- figure 11
def fig_xai_evidence(R, out):
    ev = R["evidence"]
    names = {"vanish": "Vanishes in\ndenoising views", "flip": "Class flips in\ndenoising views",
             "out_gradcampp": "Grad-CAM++\noutside box", "out_odam": "ODAM\noutside box",
             "out_drise": "D-RISE\noutside box", "confidence": "Confidence\n(control)", "box_area": "Box area\n(control)"}
    ms = [m for m in names if m in set(ev.measure)]
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    ax = axs[0, 0]
    for y, m in enumerate(ms):
        r = ev[ev.measure == m].set_index("group")
        ax.plot(r["mean"].values, [y, y], color="#ccc", lw=3)
        for g, col, mk in (("fabricated", FAM_COLOR["Fabrication"], "^"), ("substituted", FAM_COLOR["Substitution"], "s")):
            if g in r.index:
                ax.errorbar(r.loc[g, "mean"], y, xerr=[[r.loc[g, "mean"] - r.loc[g, "ci_lo"]], [r.loc[g, "ci_hi"] - r.loc[g, "mean"]]],
                            fmt=mk, color=col, ms=8, capsize=3)
    ax.set_yticks(range(len(ms)), [names[m] for m in ms]); ax.invert_yaxis()
    ax.set_xlabel("Value [95% CI]")
    ax.set_title("(a) Detection-level evidence by failure type", loc="left", fontweight="bold")
    ax = axs[0, 1]
    diffs = []
    for m in ms:
        r = ev[ev.measure == m].set_index("group")["mean"]
        diffs.append(r.get("fabricated", np.nan) - r.get("substituted", np.nan))
    for y, dlt in enumerate(diffs):
        ax.barh(y, dlt, color=FAM_COLOR["Fabrication"] if dlt > 0 else FAM_COLOR["Substitution"])
        ax.text(dlt + (0.01 if dlt > 0 else -0.01), y, f"{dlt:+.2f}", va="center", ha="left" if dlt > 0 else "right",
                fontweight="bold")
    ax.axvline(0, color="k", lw=1)
    ax.set_yticks(range(len(ms)), [names[m] for m in ms]); ax.invert_yaxis()
    ax.set_xlabel("Fabricated − Substituted")
    ax.set_title("(b) Which evidence separates the two types", loc="left", fontweight="bold")
    fa = R["faithfulness"].set_index("method")
    cm = {"gradcampp": "#00b894", "odam": "#2878d6", "drise": "#f07431"}
    nm = {"gradcampp": "Grad-CAM++", "odam": "ODAM", "drise": "D-RISE"}
    ax = axs[1, 0]
    for m in [m for m in cm if m in fa.index]:
        ax.errorbar(max(fa.loc[m, "time_s"], 1e-3), fa.loc[m, "del_mean"],
                    yerr=[[fa.loc[m, "del_mean"] - fa.loc[m, "ci_lo"]], [fa.loc[m, "ci_hi"] - fa.loc[m, "del_mean"]]],
                    fmt="o", color=cm[m], ms=10 + 12 * fa.loc[m, "mem_gb"])
        ax.annotate(f"{nm[m]}\n{fa.loc[m, 'mem_gb']:.1f} GB", (max(fa.loc[m, 'time_s'], 1e-3), fa.loc[m, "del_mean"]),
                    xytext=(14, -4), textcoords="offset points", fontweight="bold")
    if "random" in fa.index:
        ax.axhline(fa.loc["random", "del_mean"], ls="--", color="#999")
        ax.text(0.02, fa.loc["random", "del_mean"] + 0.01, "random map", transform=ax.get_yaxis_transform(), color="#777")
    ax.set_xscale("log")
    ax.set_xlabel("Time per image (s, log scale)"); ax.set_ylabel("Deletion AUC ↓ (95% CI)")
    ax.set_title("(c) Faithfulness vs cost (bubble = peak memory)", loc="left", fontweight="bold")
    ax = axs[1, 1]
    if "random" in fa.index:
        red = {m: 100 * (fa.loc["random", "del_mean"] - fa.loc[m, "del_mean"]) / fa.loc["random", "del_mean"]
               for m in cm if m in fa.index}
        red = dict(sorted(red.items(), key=lambda kv: -kv[1]))
        for y, (m, v) in enumerate(red.items()):
            ax.barh(y, v, color=cm[m]); ax.text(v + 1, y, f"{v:.1f}%", va="center", fontweight="bold")
        ax.set_yticks(range(len(red)), [nm[m] for m in red]); ax.invert_yaxis()
    ax.set_xlabel("Deletion-AUC reduction vs random map (%)")
    ax.set_title("(d) Faithfulness gain over a random map", loc="left", fontweight="bold")
    fig.tight_layout()
    _save(fig, out, "xai_evidence")


# ---------------------------------------------------------------- figure 8
def fig_radar(R, out):
    T, Rc = _auroc_table(R), _rec_table(R)
    order = ["hide", "hide_eot", "global_hide", "patch", "patch_eot", "mislabel",
             "mislabel_eot", "patch_mislabel", "fab", "fab_eot"]
    ang = np.linspace(0, 2 * np.pi, len(order), endpoint=False)
    fig, axs = plt.subplots(2, 3, figsize=(13, 9), subplot_kw={"projection": "polar"})
    for ax, m in zip(axs.ravel(), METHODS):
        ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
        a_ = np.r_[ang, ang[0]]
        ax.plot(a_, np.r_[T.loc[order, "OURS"], T.loc[order[0], "OURS"]], ":", color="#888")
        ax.plot(a_, np.r_[T.loc[order, m], T.loc[order[0], m]], color=COLOR[m], lw=2)
        ax.fill(a_, np.r_[T.loc[order, m], T.loc[order[0], m]], color=COLOR[m], alpha=0.2)
        ax.plot(a_, np.r_[Rc.loc[order, m], Rc.loc[order[0], m]], "--o", color=COLOR[m], ms=3)
        ax.plot(np.linspace(0, 2 * np.pi, 100), [0.5] * 100, ":", color="#c0392b", lw=0.8)
        for k, a in enumerate(order):
            ax.bar(ang[k], 0.06, width=2 * np.pi / len(order), bottom=1.08, color=FAM_COLOR[FAMILY[a]])
        ax.set_ylim(0, 1.14); ax.set_yticks([0.5, 1.0], ["0.5", "1.0"], fontsize=7)
        ax.set_xticks(ang, order, fontsize=7)
        ax.set_title(f"{NAME[m]}\nAUROC {T[m].mean():.3f} · recovery {Rc[m].mean():.3f}", fontweight="bold")
    fig.tight_layout()
    _save(fig, out, "radar")


# ---------------------------------------------------------------- figure 6
def fig_dashboard(R, out):
    T, Rc = _auroc_table(R), _rec_table(R)
    markers = ["o", "s", "^", "D", "v"]
    fig, axs = plt.subplots(2, 3, figsize=(13, 8), sharey="row")
    for c, f in enumerate(FAM_COLOR):
        atk = [a for a in ATTACKS if FAMILY[a] == f]
        for r, (tab, yl) in enumerate(((T, "Detection AUROC"), (Rc, "Recovery rate"))):
            ax = axs[r, c]
            means = tab.loc[atk].mean()
            best = means.idxmax()
            for i, m in enumerate(METHODS):
                ax.bar(i, means[m], color=COLOR[m], alpha=0.9)
                for k, a in enumerate(atk):
                    ax.plot(i + 0.1 * (k - len(atk) / 2), tab.loc[a, m], markers[k], color="#333", ms=4,
                            label=a if (i == 0 and r == 0) else None)
                ax.text(i, means[m] + 0.03, ("★" if m == best else "") + f"{means[m]:.2f}", ha="center",
                        fontweight="bold", fontsize=8)
            if r == 0:
                ax.axhline(0.5, ls=":", color="#c0392b")
                ax.set_title(f, color=FAM_COLOR[f], fontweight="bold")
                ax.legend(fontsize=6, loc="lower right")
            ax.set_xticks(range(6), [NAME[m] for m in METHODS], rotation=30)
            ax.set_ylim(0, 1.08)
            if c == 0:
                ax.set_ylabel(yl)
    fig.tight_layout()
    _save(fig, out, "dashboard")


ALL_FIGURES = {
    "ours_vs_strongest": fig_ours_vs_strongest, "baseline_comparison": fig_baseline_comparison,
    "signal_specialisation": fig_signal_specialisation, "failure_type": fig_failure_type,
    "dashboard": fig_dashboard, "clean_cost": fig_clean_cost, "radar": fig_radar,
    "adaptive": fig_adaptive, "attack_strength": fig_attack_strength, "xai_evidence": fig_xai_evidence,
}
