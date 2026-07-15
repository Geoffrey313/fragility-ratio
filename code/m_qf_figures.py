#!/usr/bin/env python3
"""
m_qf_figures.py — figures for the QF (Lambda-only) paper. No Reynolds series anywhere.

  qf_benchmark_mechanism.png :
    A) held-out collapse-prediction AUC by predictor (from benchmark_block1_auc.csv; Re row dropped)
    B) mechanism: imbalance failure rate by |I| decile (one pass over the QSE L1 data,
       per-instrument profiles averaged) — the signal fails in BALANCED books.
  qf_robustness.png :
    A) AUC(Lambda)-AUC(vol) across horizon H (from m5_horizon_sweep.csv; Lambda series only)
    B) the same advantage within trailing-move-rate terciles (from m9_move_rate_terciles.csv)

Style: plot_style (mathtext labels, no titles; descriptions live in the LaTeX captions).
Run: python3 m_qf_figures.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
TAB = HERE / "output" / "tables"
OUT = HERE.parents[1] / "output" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
H_FWD = 20


def fail_profile():
    """Per-instrument failure rate by |I| decile, averaged across instruments (all QSE sessions)."""
    cfg = yaml.safe_load(open(HERE / "config.yaml"))
    clean = Path(cfg["data"]["out_dir"]) / "clean"
    prof_sum = np.zeros(10); prof_n = np.zeros(10)
    by_sym: dict[str, list] = {}
    for p in clean.glob("*/*_l1.parquet"):
        by_sym.setdefault(p.name.replace("_l1.parquet", ""), []).append(p)
    profs = []
    for sym, paths in by_sym.items():
        num = np.zeros(10); den = np.zeros(10)
        for p in paths:
            df = pd.read_parquet(p)
            mid = df["mid"].to_numpy(float)
            bsz = df["bid_sz"].to_numpy(float); asz = df["ask_sz"].to_numpy(float)
            ok = np.isfinite(mid) & (mid > 0) & np.isfinite(bsz) & np.isfinite(asz)
            if ok.sum() < 200:
                continue
            imb = np.divide(bsz - asz, bsz + asz, out=np.full_like(bsz, np.nan), where=(bsz + asz) > 0)
            midfwd = pd.Series(mid).shift(-H_FWD).to_numpy()
            moved = np.isfinite(imb) & np.isfinite(midfwd) & (midfwd != mid)
            fail = (np.sign(imb) != np.sign(midfwd - mid)).astype(float)
            ib = np.clip((np.abs(imb) * 10).astype(int), 0, 9)
            for k in range(10):
                m = moved & (ib == k)
                num[k] += fail[m].sum(); den[k] += m.sum()
        if den.min() >= 100:
            profs.append(num / den)
    P = np.vstack(profs)
    return P.mean(axis=0), P.shape[0]


def main():
    from plot_style import setup_mpl, despine, finish, ACCENT, ACCENT_DARK, WARN, MUTED, ZERO, POS, FIG_W
    plt = setup_mpl()

    # ---------- Figure 1: benchmark + mechanism ----------
    b1 = pd.read_csv(TAB / "benchmark_block1_auc.csv")
    order = ["absI", "Lambda", "depth", "spread", "vol", "absOFI", "VPIN"]   # no Re
    lab = {"absI": r"$|I|$", "Lambda": r"$\Lambda$", "depth": r"$1/\mathrm{depth}$",
           "spread": r"$S$", "vol": r"$\sigma$", "absOFI": r"$|\mathrm{OFI}|$", "VPIN": r"$\mathrm{VPIN}$"}
    b = b1.set_index("predictor").reindex(order)
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(FIG_W, 4.2))
    x = np.arange(len(order))
    cols = [ACCENT_DARK if k in ("Lambda",) else (ACCENT if k in ("absI", "depth", "spread") else MUTED)
            for k in order]
    axA.bar(x, b["auc"], 0.62, color=cols,
            yerr=[b["auc"] - b["lo"], b["hi"] - b["auc"]], capsize=3,
            error_kw={"ecolor": "#555", "elinewidth": 1})
    axA.axhline(0.5, color=ZERO, lw=0.9, ls=":")
    axA.set_xticks(x); axA.set_xticklabels([lab[k] for k in order])
    axA.set_ylabel(r"held-out $\mathrm{AUC}$ at the failure event")
    axA.set_ylim(0.49, 0.585)
    from matplotlib.patches import Patch
    axA.legend(handles=[Patch(color=ACCENT_DARK, label=r"$\Lambda=S/\mathrm{depth}$"),
                        Patch(color=ACCENT, label=r"book geometry"),
                        Patch(color=MUTED, label=r"volatility / order flow")], loc="upper right")
    despine(axA)

    prof, nsym = fail_profile()
    d = np.arange(10) / 10 + 0.05
    axB.plot(d, prof, "-o", color=ACCENT_DARK, label=r"$\Pr(\mathrm{fail})$ by $|I|$ decile")
    axB.axhline(0.5, color=ZERO, lw=0.9, ls=":")
    axB.set_xlabel(r"imbalance magnitude $|I|$ (decile midpoint)")
    axB.set_ylabel(r"imbalance failure rate, $H=20$")
    axB.legend(loc="upper right")
    despine(axB)
    finish(fig, OUT / "qf_benchmark_mechanism.png")
    print(f"[fig] qf_benchmark_mechanism.png  (mechanism averaged over {nsym} instruments)")

    # ---------- Figure 3: Lambda-only robustness ----------
    m5 = pd.read_csv(TAB / "m5_horizon_sweep.csv")
    m9 = pd.read_csv(TAB / "m9_move_rate_terciles.csv")
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(FIG_W, 4.2), gridspec_kw={"width_ratios": [1.7, 1]})
    axA.axhline(0, color=ZERO, lw=0.8, ls=":")
    axA.plot(m5["H"], m5["lambda_minus_vol_auc"], "-o", color=ACCENT_DARK,
             label=r"$\mathrm{AUC}(\Lambda)-\mathrm{AUC}(\sigma)$")
    axA.fill_between(m5["H"], m5["lambda_minus_vol_lo"], m5["lambda_minus_vol_hi"],
                     color=ACCENT_DARK, alpha=0.15)
    axA.set_xlabel(r"forecast horizon $H$ (events)")
    axA.set_ylabel(r"$\mathrm{AUC}(\Lambda)-\mathrm{AUC}(\sigma)$")
    axA.legend(loc="upper right"); despine(axA)
    xb = np.arange(len(m9))
    m = m9["lambda_minus_vol_auc"].to_numpy()
    err = [m - m9["lambda_minus_vol_lo"].to_numpy(), m9["lambda_minus_vol_hi"].to_numpy() - m]
    axB.axhline(0, color=ZERO, lw=0.8, ls=":")
    axB.bar(xb, m, 0.6, color=POS, yerr=err, capsize=3, error_kw={"ecolor": "#555", "elinewidth": 1})
    axB.set_xticks(xb); axB.set_xticklabels([r"low", r"mid", r"high"])
    axB.set_xlabel(r"trailing move-rate tercile")
    axB.set_ylabel(r"$\mathrm{AUC}(\Lambda)-\mathrm{AUC}(\sigma)$, $H=20$")
    despine(axB)
    finish(fig, OUT / "qf_robustness.png")
    print("[fig] qf_robustness.png")

    # ---------- Figure 2: gating P&L (already Lambda-only) ----------
    src = HERE / "output" / "figures" / "m3_gating_pnl.png"
    import shutil
    shutil.copy(src, OUT / "qf_gating_pnl.png")
    print("[fig] qf_gating_pnl.png (copied)")


if __name__ == "__main__":
    main()
