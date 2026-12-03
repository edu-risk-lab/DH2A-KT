"""Figures 1-3 of manuscript version 3, drawn from existing result files.

  Figure 1  decomposition of the XES3G5M package gain (RQ1)
  Figure 2  contrasts credited under each decision rule (RQ2)
  Figure 3  outcome intervals of available versus unavailable inputs (RQ3)

Usage (from the repository root):
    python scripts/v3_figures.py [output_dir]

Reads results/tables/credit_primary_test.json and the one-row-per-attempt
ladder files; the leak-simulation interval is taken from
scripts/58_leak_simulation_audit.py output (Table 7).
"""
from __future__ import annotations

import sys
import statistics as st
from math import sqrt
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent))
from v2_decomposition_agreement import TABLES, TAU, T975_DF9  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("paper/figures")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False, "font.size": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,
})
C_BRANCH, C_ZERO, C_CONTENT = "#bdbdbd", "#6baed6", "#08519c"
C_PKG, C_GAP, C_INC = "#08519c", "#6baed6", "#c6dbef"
C_LEAK = "#cb181d"
K = 1e3


def ci(v):
    m = st.mean(v)
    h = T975_DF9 * st.stdev(v) / sqrt(len(v))
    return m, m - h, m + h


def load():
    return json.loads((TABLES / "credit_primary_test.json").read_text())["rows"]


def attempt_arms():
    import glob, re
    def arm(name):
        out = {}
        for f in glob.glob(str(TABLES / f"dh2_kt_ladder_xes-attempt_{name}_s*_vs_p0.csv")):
            seed = int(re.search(r"_s(\d+)_vs", f).group(1))
            header, first = Path(f).read_text().splitlines()[:2]
            out[seed] = float(first.split(",")[header.split(",").index("dh2_kt_auc")])
        return out
    nt, tb, rg = arm("no-time"), arm("t-boundary"), arm("time-package")
    s = sorted(nt)
    return ([tb[i] - nt[i] for i in s], [rg[i] - tb[i] for i in s],
            [rg[i] - nt[i] for i in s])


def fig_decomposition(rows):
    x = {r["contrast"]: r["deltas"] for r in rows
         if r["setting"] == "XES3G5M" and r["fold"] == 0}
    pkg, gap = x["Package, zero incidence"], x["Aligned gap vs.\\ T-zero"]
    tbz, gtb = x["T-boundary vs.\\ T-zero"], x["Aligned gap vs.\\ T-boundary"]
    cap = [p - g for p, g in zip(pkg, gap)]
    a_tb, a_c, a_p = attempt_arms()

    fig, ax = plt.subplots(figsize=(6.3, 2.35))
    bars = [
        (1, [(cap, C_BRANCH, None), (tbz, C_ZERO, None), (gtb, C_CONTENT, None)], pkg),
        (0, [(a_tb, C_ZERO, C_BRANCH), (a_c, C_CONTENT, None)], a_p),
    ]
    for y, segs, total in bars:
        left = 0.0
        for v, col, hatchcol in segs:
            m = st.mean(v) * K
            share = st.mean([a / p for a, p in zip(v, total)])
            ax.barh(y, m, left=left, height=0.5, color=col, edgecolor="white",
                    hatch="////" if hatchcol else None, linewidth=0.6)
            ax.text(left + m / 2, y, f"+{m:.2f}\n({100*share:.0f}%)", ha="center",
                    va="center", fontsize=7.5,
                    color="white" if col == C_CONTENT else "black")
            left += m
        m, lo, hi = (u * K for u in ci(total))
        ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="none", ecolor="black",
                    capsize=3, lw=0.9)
        ax.text(hi + 0.06, y, f"package +{m:.2f}\n[{lo:.2f}, {hi:.2f}]",
                va="center", fontsize=7.5)
    ax.axvline(TAU * K, color="black", ls="--", lw=0.8)
    ax.text(TAU * K, 1.42, r"$\tau = 2.0$", ha="center", fontsize=7.5)
    ax.set_yticks([0, 1], ["One row\nper attempt", "KC-expanded\nrows"])
    ax.set_ylim(-0.45, 1.55)
    ax.set_xlim(0, 3.45)
    ax.set_xlabel(r"Gain over the no-time arm ($10^{-3}$ pooled held-out AUC)")
    ax.legend(handles=[
        Patch(color=C_BRANCH, label="Added branch, zero input"),
        Patch(color=C_ZERO, label="Zero-gap indicator"),
        Patch(facecolor=C_ZERO, edgecolor="white", hatch="////",
              label="Branch and zero-gap ind. (not separated)"),
        Patch(color=C_CONTENT, label="Elapsed-time content")],
        loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=False,
        fontsize=7.5)
    fig.savefig(OUT / "fig_v3_decomposition.pdf", bbox_inches="tight")
    plt.close(fig)


def kind(c):
    return "package" if "Package" in c else ("incidence" if "incidence" in c else "gap")


def fig_rules(rows):
    prim = [r for r in rows if r["family"] == "C"]
    rules = [
        ("Single run\n$\\Delta>0$", lambda r: sum(d > 0 for d in r["deltas"]) / 10),
        ("Single run\n$\\Delta\\geq\\tau$", lambda r: sum(d >= TAU for d in r["deltas"]) / 10),
        ("Ten seeds,\nevery seed $\\geq\\tau$", lambda r: float(all(d >= TAU for d in r["deltas"]))),
        ("Ten seeds,\ninterval rule", lambda r: float(r["lcb95_two_sided"] >= TAU)),
        ("Ten seeds,\nprimary (Holm)", lambda r: float(r["outcome"] == "Credited")),
    ]
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    for i, (name, f) in enumerate(rules):
        bottom = 0.0
        for k, col in (("package", C_PKG), ("gap", C_GAP), ("incidence", C_INC)):
            v = sum(f(r) for r in prim if kind(r["contrast"]) == k)
            ax.bar(i, v, bottom=bottom, color=col, edgecolor="white", width=0.62)
            bottom += v
        lab = f"{bottom:.1f}" if bottom % 1 else f"{bottom:.0f}"
        yl = bottom - 1.6 if bottom > 26 else bottom + 0.5
        ax.text(i, yl, lab, ha="center", fontsize=8)
    pos = sum(r["outcome"] != "Unsupported" for r in prim)
    ax.axhline(29, color="black", lw=0.7)
    ax.text(4.45, 29.4, "29 primary contrasts", ha="right", fontsize=7.5)
    ax.axhline(pos, color="black", lw=0.7, ls=":")
    ax.text(4.45, pos - 1.9, f"{pos} positive after Holm", ha="right", fontsize=7.5)
    ax.set_xticks(range(len(rules)), [n for n, _ in rules], fontsize=7.5)
    ax.set_ylabel("Contrasts credited")
    ax.set_ylim(0, 32)
    ax.legend(handles=[Patch(color=C_PKG, label="Packages (12)"),
                       Patch(color=C_GAP, label="Aligned gaps (12)"),
                       Patch(color=C_INC, label="Incidence (5)")],
              loc="center right", bbox_to_anchor=(1.0, 0.6), frameon=False, fontsize=7.5)
    fig.savefig(OUT / "fig_v3_rules.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_availability(rows):
    prim = sorted([r for r in rows if r["family"] == "C"], key=lambda r: r["mean"])
    seen, diag = set(), []
    for r in sorted([r for r in rows if r["family"] == "D"], key=lambda r: r["mean"]):
        key = tuple(round(d, 12) for d in r["deltas"])
        if key not in seen:  # query-and-history rows repeat the Junyi (50k) fold-0 arms
            seen.add(key)
            diag.append(r)
    fig, ax = plt.subplots(figsize=(6.3, 3.4))
    y = 0
    ticks = []
    groups = [("Primary inputs\n(available at\nprediction time)", prim, None),
              ("Junyi completion-\ntime gaps\n(diagnostic)", diag, C_LEAK)]
    for label, rs, col in groups:
        start = y
        for r in rs:
            m, lo, hi = (u * K for u in ci(r["deltas"]))
            credited = r["outcome"] == "Credited"
            c = col or {"package": C_PKG, "gap": C_GAP, "incidence": "#9e9e9e"}[kind(r["contrast"])]
            ax.plot([lo, hi], [y, y], color=c, lw=1.0)
            ax.plot(m, y, "o", ms=3.6, color=c,
                    mfc=c if (credited or col) else "white")
            y += 1
        ticks.append(((start + y - 1) / 2, label))
        y += 1.5
    # simulated leaked hint (Table 7): +5.25 [5.08, 5.42]
    ax.plot([5.08, 5.42], [y, y], color=C_LEAK, lw=1.0)
    ax.plot(5.25, y, "D", ms=4, color=C_LEAK)
    ticks.append((y, "Simulated leaked\nhint (diagnostic)"))
    ax.axhspan(len(prim) + 0.75, y + 1, color=C_LEAK, alpha=0.06, lw=0)
    ax.text(-0.4, len(prim) + 1.5 + len(diag) / 2, "Excluded at the availability\ncheck; would meet the\nearlier outcome criterion",
            fontsize=7.2, color=C_LEAK, va="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.axvline(TAU * K, color="black", ls="--", lw=0.8)
    ax.axvline(0, color="black", lw=0.5)
    ax.text(TAU * K + 0.05, -1.6, r"$\tau$", fontsize=8)
    ax.set_yticks([t for t, _ in ticks], [l for _, l in ticks], fontsize=7.5)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-2, y + 1.2)
    ax.set_xlabel(r"Paired gain $\Delta$, mean and 95% interval ($10^{-3}$ pooled held-out AUC)")
    ax.legend(handles=[
        Line2D([], [], marker="o", color=C_PKG, mfc=C_PKG, ms=4, label="Package, credited"),
        Line2D([], [], marker="o", color=C_PKG, mfc="white", ms=4, label="Package, not credited"),
        Line2D([], [], marker="o", color=C_GAP, mfc="white", ms=4, label="Aligned gap"),
        Line2D([], [], marker="o", color="#9e9e9e", mfc="white", ms=4, label="Q$\\leftarrow$KC incidence")],
        loc="lower right", frameon=False, fontsize=7.2)
    fig.savefig(OUT / "fig_v3_availability.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    rows = load()
    fig_decomposition(rows)
    fig_rules(rows)
    fig_availability(rows)
    print("written to", OUT)
