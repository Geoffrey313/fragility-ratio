#!/usr/bin/env python3
"""
m_qf_novel_figs.py — two extra figures for the QF (Lambda-only) paper, one data pass over QSE L1.

  qf_reliability_law.png : the reliability law in the data. Reliability (1 - failure) vs |I| decile,
      one band per within-instrument Lambda tercile (low/mid/high), instrument-clustered 95% bands,
      with the fitted linear law p = 1/2 + (|I|/2) gamma overlaid per tercile. Shows Proposition 1
      AND Lambda's incremental content: at every |I|, a higher-Lambda book is less reliable.

  qf_fragility_timeseries.png : a standardized book-fragility index over the sample. Per session,
      the cross-instrument median of the per-instrument z-scored log Lambda, with the 25-75%
      inter-instrument band (fill_between); the 2026 Iran-war window shaded; cross-instrument mean
      imbalance reliability on a twin axis.

Style: plot_style (mathtext labels, no titles; descriptions live in the LaTeX captions).
Run: python3 m_qf_novel_figs.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "output" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
H = 20
RNG = np.random.default_rng(0)
MONTH0 = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]  # cum days, non-leap


def day_index(sess):
    mm, dd, yy = (int(v) for v in sess.split("-"))
    return (yy - 25) * 365 + MONTH0[mm - 1] + (dd - 1)


def load():
    cfg = yaml.safe_load(open(HERE / "config.yaml"))
    clean = Path(cfg["data"]["out_dir"]) / "clean"
    by_sym: dict[str, list] = {}
    for p in clean.glob("*/*_l1.parquet"):
        by_sym.setdefault(p.name.replace("_l1.parquet", ""), []).append((p.parent.name, p))
    per_event, per_session = {}, []
    for sym, lst in by_sym.items():
        aI, aL, aF = [], [], []
        for sess, p in lst:
            df = pd.read_parquet(p)
            mid = df["mid"].to_numpy(float)
            bsz = df["bid_sz"].to_numpy(float); asz = df["ask_sz"].to_numpy(float)
            bid = df["bid"].to_numpy(float); ask = df["ask"].to_numpy(float)
            ok = np.isfinite(mid) & (mid > 0) & np.isfinite(bsz) & np.isfinite(asz)
            if ok.sum() < 200:
                continue
            s = np.divide(ask - bid, mid, out=np.full_like(mid, np.nan), where=mid > 0)
            depth = bsz + asz
            Lam = np.divide(s, depth, out=np.full_like(s, np.nan), where=depth > 0)
            imb = np.divide(bsz - asz, bsz + asz, out=np.full_like(bsz, np.nan), where=(bsz + asz) > 0)
            midfwd = pd.Series(mid).shift(-H).to_numpy()
            moved = np.isfinite(imb) & np.isfinite(midfwd) & (midfwd != mid) & np.isfinite(Lam)
            fail = np.where(moved, (np.sign(imb) != np.sign(midfwd - mid)).astype(float), np.nan)
            aI.append(np.abs(imb[moved])); aL.append(Lam[moved]); aF.append(fail[moved])
            mv = moved.sum()
            if mv >= 200:
                per_session.append({"sym": sym, "day": day_index(sess),
                                    "med_lam": float(np.nanmedian(Lam[moved])),
                                    "rel": float(1.0 - np.nanmean(fail[moved])), "n": int(mv)})
        if aI:
            per_event[sym] = (np.concatenate(aI), np.concatenate(aL), np.concatenate(aF))
    return per_event, pd.DataFrame(per_session)


def main():
    from plot_style import setup_mpl, despine, finish, ACCENT_LIGHT, ACCENT, ACCENT_DARK, WARN, INK, MUTED, ZERO, FIG_W
    plt = setup_mpl()
    per_event, ps = load()

    # ---------------- Figure A: reliability law fan chart ----------------
    ncell = np.zeros((10, 3))
    grids = []  # per-instrument reliability grid [decile, tercile]
    for sym, (I, L, F) in per_event.items():
        if len(I) < 3000:
            continue
        ib = np.clip((I * 10).astype(int), 0, 9)
        edges = np.nanquantile(L, [1/3, 2/3])
        lt = np.clip(np.searchsorted(edges, L, side="right"), 0, 2)
        g = np.full((10, 3), np.nan)
        for d in range(10):
            for t in range(3):
                m = (ib == d) & (lt == t)
                if m.sum() >= 40:
                    g[d, t] = 1.0 - F[m].mean()
        grids.append(g)
    G = np.array(grids)                                   # [n_sym, 10, 3]
    mean = np.nanmean(G, axis=0)
    lo = np.nanpercentile([np.nanmean(G[RNG.integers(0, len(G), len(G))], axis=0) for _ in range(1500)], 2.5, axis=0)
    hi = np.nanpercentile([np.nanmean(G[RNG.integers(0, len(G), len(G))], axis=0) for _ in range(1500)], 97.5, axis=0)
    x = np.arange(10) / 10 + 0.05
    cols = [ACCENT_LIGHT, ACCENT, ACCENT_DARK]
    labs = [r"low $\Lambda$ (deep, tight)", r"mid $\Lambda$", r"high $\Lambda$ (thin, wide)"]
    fig, ax = plt.subplots(figsize=(0.62 * FIG_W, 4.6))
    ax.axhline(0.5, color=ZERO, lw=0.9, ls=":")
    for t in range(3):
        ax.fill_between(x, lo[:, t], hi[:, t], color=cols[t], alpha=0.16)
        ax.plot(x, mean[:, t], "-o", color=cols[t], ms=4, lw=1.6, label=labs[t])
        # fitted law p = 1/2 + (|I|/2) gamma, gamma from OLS through the tercile means
        ok = np.isfinite(mean[:, t])
        gam = np.sum((mean[ok, t] - 0.5) * (x[ok] / 2)) / np.sum((x[ok] / 2) ** 2)
        ax.plot(x, 0.5 + (x / 2) * gam, ls="--", lw=1.1, color=cols[t], alpha=0.9)
    ax.set_xlabel(r"imbalance magnitude $|I|$"); ax.set_ylabel(r"signal reliability $\;1-\Pr(\mathrm{fail})$")
    ax.set_ylim(0.44, 0.72)
    ax.plot([], [], ls="--", color=MUTED, label=r"fitted law $\frac{1}{2}+\frac{|I|}{2}\gamma$")
    ax.legend(loc="upper left", ncol=1)
    despine(ax); finish(fig, OUT / "qf_reliability_law.png")
    print(f"[fig] qf_reliability_law.png ({len(G)} instruments)")

    # ---------------- Figure B: fragility index time series ----------------
    ps = ps.copy()
    ps["z"] = ps.groupby("sym")["med_lam"].transform(lambda v: (np.log(v) - np.log(v).mean()) / (np.log(v).std() + 1e-12))
    g = ps.groupby("day")
    ts = pd.DataFrame({"z_med": g["z"].median(), "z_lo": g["z"].quantile(0.25),
                       "z_hi": g["z"].quantile(0.75), "rel": g["rel"].mean(),
                       "nsym": g["sym"].nunique()}).reset_index().sort_values("day")
    ts = ts[ts["nsym"] >= 5].reset_index(drop=True)
    ts["i"] = np.arange(len(ts))                                   # even session order (no calendar gaps)
    W = 7                                                          # rolling smooth (sessions)
    for c in ["z_med", "z_lo", "z_hi", "rel"]:
        ts[c + "s"] = ts[c].rolling(W, center=True, min_periods=3).mean()
    onset, ceasefire = day_index("02-28-26"), day_index("04-07-26")
    wi = ts.loc[(ts["day"] >= onset) & (ts["day"] <= ceasefire), "i"]
    xo, xc = (wi.min(), wi.max()) if len(wi) else (None, None)

    fig, ax = plt.subplots(figsize=(FIG_W, 4.2))
    if xo is not None:
        ax.axvspan(xo, xc, color=WARN, alpha=0.12, zorder=0)
        ax.axvline(xo, color=WARN, lw=1.0, ls="--", zorder=1)
        ax.text(xo + 1.5, 1.02, r"Iran war", color=WARN, fontsize=8, style="italic")
    ax.fill_between(ts["i"], ts["z_los"], ts["z_his"], color=ACCENT, alpha=0.18, zorder=2)
    ax.plot(ts["i"], ts["z_meds"], "-", color=ACCENT_DARK, lw=1.9, zorder=4,
            label=r"book-fragility index $\tilde\Lambda$ (cross-section median $\pm$ IQR)")
    ax.axhline(0.0, color=ZERO, lw=0.7, ls=":")
    ax.set_xlabel(r"trading session (5 Jan 2025 $\to$ 30 Apr 2026, $7$-session smooth)")
    ax.set_ylabel(r"standardized fragility $\tilde\Lambda$", color=ACCENT_DARK)
    ax.set_ylim(-1.25, 1.25)
    a2 = ax.twinx()
    a2.plot(ts["i"], ts["rels"], "-", color=INK, lw=1.5, alpha=0.8, zorder=3,
            label=r"imbalance reliability (right axis)")
    a2.set_ylabel(r"imbalance reliability", color=INK)
    a2.grid(False); a2.spines["top"].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.5)
    despine(ax); finish(fig, OUT / "qf_fragility_timeseries.png")
    print(f"[fig] qf_fragility_timeseries.png ({len(ts)} sessions)")


if __name__ == "__main__":
    main()
