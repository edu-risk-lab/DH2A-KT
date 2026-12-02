"""Recompute the new analyses of manuscript version 2.

Table "decomposition" (RQ1), Table "agreement" (RQ2), and the paired
LSTM-versus-attention test of Section 6.2 are computed only from files
that already exist in the repository:

  results/tables/credit_primary_test.json          per-seed paired deltas
  results/tables/dh2_kt_ladder_xes-attempt_*_vs_p0.csv  one-row-per-attempt arms

Usage (from the repository root):
    python scripts/v2_decomposition_agreement.py

No scipy is needed: the t quantile for df = 9 is hard-coded, and
p-values use the regularised incomplete beta function.
"""
from __future__ import annotations

import glob
import json
import math
import re
import statistics as st
from math import sqrt
from pathlib import Path

TABLES = Path("results/tables")
T975_DF9 = 2.262157  # two-sided 95% t quantile, df = 9
TAU = 0.002


def _betacf(a, b, x):
    """Continued fraction for the regularised incomplete beta function."""
    tiny, eps = 1e-300, 3e-16
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c if abs(c) > tiny else 1.0 + aa / tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c if abs(c) > tiny else 1.0 + aa / tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _ibeta(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
           + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t, df):
    """Two-sided p-value of Student's t with df degrees of freedom."""
    return _ibeta(df / 2.0, 0.5, df / (df + t * t))


def ci(values):
    m = st.mean(values)
    h = T975_DF9 * st.stdev(values) / sqrt(len(values))
    return m, m - h, m + h


def fmt(values, scale=1e3, pct=False):
    m, lo, hi = ci(values)
    if pct:
        return f"{100*m:.0f}% [{100*lo:.0f}, {100*hi:.0f}]"
    return f"{m*scale:+.2f} [{lo*scale:+.2f}, {hi*scale:+.2f}]"


def decomposition(rows):
    xes = {r["contrast"]: r["deltas"] for r in rows
           if r["setting"] == "XES3G5M" and r["fold"] == 0}
    pkg = xes["Package, zero incidence"]
    gap = xes["Aligned gap vs.\\ T-zero"]
    tbz = xes["T-boundary vs.\\ T-zero"]
    gtb = xes["Aligned gap vs.\\ T-boundary"]
    assert max(abs(g - a - b) for g, a, b in zip(gap, tbz, gtb)) < 1e-12
    cap = [p - g for p, g in zip(pkg, gap)]
    print("KC-expanded rows (XES3G5M fold 0)")
    for name, v in [("added branch (T0-NT)", cap), ("boundary (TB-T0)", tbz),
                    ("content (RG-TB)", gtb), ("package (RG-NT)", pkg)]:
        share = [a / p for a, p in zip(v, pkg)]
        print(f"  {name:24s} {fmt(v)}  share {fmt(share, pct=True)}")

    def arm(name):
        out = {}
        for f in glob.glob(str(TABLES / f"dh2_kt_ladder_xes-attempt_{name}_s*_vs_p0.csv")):
            seed = int(re.search(r"_s(\d+)_vs", f).group(1))
            header, first = Path(f).read_text().splitlines()[:2]
            col = header.split(",").index("dh2_kt_auc")
            out[seed] = float(first.split(",")[col])
        return out

    nt, tb, rg = arm("no-time"), arm("t-boundary"), arm("time-package")
    seeds = sorted(nt)
    p = [rg[s] - nt[s] for s in seeds]
    b = [tb[s] - nt[s] for s in seeds]
    c = [rg[s] - tb[s] for s in seeds]
    print("One row per attempt (XES3G5M fold 0)")
    for name, v in [("branch+boundary (TB-NT)", b), ("content (RG-TB)", c),
                    ("package (RG-NT)", p)]:
        share = [x / y for x, y in zip(v, p)]
        print(f"  {name:24s} {fmt(v)}  share {fmt(share, pct=True)}")


def agreement(rows):
    prim = [r for r in rows if r["family"] == "C"]

    def kind(r):
        c = r["contrast"]
        if "Package" in c:
            return "package"
        return "incidence" if "incidence" in c else "gap"

    groups = {"package": [], "gap": [], "incidence": [], "all": prim}
    for r in prim:
        groups[kind(r)].append(r)
    print("Decision agreement over the primary set")
    for g, rs in groups.items():
        pos = sum(sum(d > 0 for d in r["deltas"]) / len(r["deltas"]) for r in rs)
        tau = sum(sum(d >= TAU for d in r["deltas"]) / len(r["deltas"]) for r in rs)
        every = sum(all(d >= TAU for d in r["deltas"]) for r in rs)
        interval = sum(r["lcb95_two_sided"] >= TAU for r in rs)
        credited = sum(r["outcome"] == "Credited" for r in rs)
        positive = sum(r["outcome"] != "Unsupported" for r in rs)
        print(f"  {g:9s} n={len(rs):2d} single>0 {pos:4.1f} single>=tau {tau:4.1f} "
              f"every-seed {every} interval {interval} primary {credited} "
              f"positive-after-Holm {positive}")


def encoder_test(rows):
    """LSTM versus attention package effect on XES3G5M, folds 0-2.

    Both encoders are trained on the same ten seeds, and
    credit_primary_test.json lists every row's deltas in the same seed
    order (scripts/51_transfer_credit_tables.py iterates one SEEDS tuple),
    so the per-seed differences are paired.
    """
    def deltas(setting, fold):
        hits = [r["deltas"] for r in rows
                if r["setting"] == setting and r["fold"] == fold
                and r["contrast"] == "Package, zero incidence"]
        assert len(hits) == 1, (setting, fold, len(hits))
        return hits[0]

    print("LSTM minus attention package effect, XES3G5M (10^-3 AUC)")
    for fold in (0, 1, 2):
        lstm = deltas("XES3G5M", fold)
        attn = deltas("XES3G5M attn.", fold)
        n = len(lstm)
        assert n == len(attn) == 10
        diff = [a - b for a, b in zip(lstm, attn)]
        md, sd = st.mean(diff), st.stdev(diff)
        t_pair = md / (sd / sqrt(n))
        p_pair = t_two_sided_p(t_pair, n - 1)
        vl, va = st.variance(lstm) / n, st.variance(attn) / n
        t_welch = (st.mean(lstm) - st.mean(attn)) / sqrt(vl + va)
        df_welch = (vl + va) ** 2 / (vl ** 2 / (n - 1) + va ** 2 / (n - 1))
        p_welch = t_two_sided_p(t_welch, df_welch)
        print(f"  fold {fold}: diff {fmt(diff)}  paired t({n-1}) = {t_pair:.2f}, "
              f"p = {p_pair:.1e}  |  Welch t({df_welch:.1f}) = {t_welch:.2f}, "
              f"p = {p_welch:.1e}  |  seed corr = {st.correlation(lstm, attn):+.2f}")


if __name__ == "__main__":
    data = json.loads((TABLES / "credit_primary_test.json").read_text())
    decomposition(data["rows"])
    agreement(data["rows"])
    encoder_test(data["rows"])
