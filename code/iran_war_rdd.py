#!/usr/bin/env python3
"""
iran_war_rdd.py — sharp event-time regression-discontinuity at the 2026 Iran-war onset.

Window averages conflate the whole war period; this isolates the ONSET. QSE trades Sun-Thu; the
war began Sat 28 Feb 2026, so the first affected session is Sun 1 Mar 2026. We set the RDD cutoff
at 1 Mar 2026 and ask whether the per-session outcome JUMPS discontinuously there, against a smooth
local-linear trend on each side.

Running variable : r = (calendar day of session) - (1 Mar 2026).  pre-war r<0, war r>=0.
Outcomes (per instrument-session): imbalance reliability (directional accuracy) and book-side
illiquidity Lambda = spread/depth.
Window           : pre_war (Jan-Feb 2026) on the left, war (1 Mar-7 Apr) on the right, so the post
                   side is the active-conflict window only (not contaminated by post-ceasefire).
Model            : y ~ 1 + post + r + post*r  (local linear, both sides). Discontinuity = coef[post].
Inference        : instrument-clustered bootstrap (resample instruments). NOTE: serial dependence
                   across sessions is not fully modelled; this is an exploratory discontinuity check.

Outputs: tables/iran_war_rdd.csv, figures/iran_war_rdd.png
Run: python3 iran_war_rdd.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
WU, L, H = 10, 20, 20
N_BOOT = 2000
RNG = np.random.default_rng(0)


def parse_date(s):
    mm, dd, yy = (int(v) for v in s.split("-"))
    return (yy, mm, dd)


def day_index(sess):
    yy, mm, dd = parse_date(sess)
    base = {1: 0, 2: 31, 3: 59, 4: 90, 5: 120, 6: 151, 7: 181, 8: 212, 9: 243, 10: 273, 11: 304, 12: 334}
    return (yy - 26) * 365 + base[mm] + (dd - 1)


CUTOFF = day_index("03-01-26")        # first war session (1 Mar 2026)
CEASE = day_index("04-07-26")         # ceasefire (7 Apr 2026, US time)


def window(sess):
    yy, mm, dd = parse_date(sess)
    if yy <= 25:
        return "calm_2025"
    if mm < 3:
        return "pre_war"
    if mm == 3 or (mm == 4 and dd <= 7):
        return "war"
    return "post"


def session_outcomes(path, sym, sess):
    df = pd.read_parquet(path)
    mid = df["mid"].to_numpy(float)
    bid = df["bid"].to_numpy(float); ask = df["ask"].to_numpy(float)
    bsz = df["bid_sz"].to_numpy(float); asz = df["ask_sz"].to_numpy(float)
    good = np.isfinite(mid) & (mid > 0) & np.isfinite(bsz) & np.isfinite(asz)
    if good.sum() < 200:
        return None
    s = np.divide(ask - bid, mid, out=np.full_like(mid, np.nan), where=mid > 0)
    depth = bsz + asz
    Lam = np.divide(s, depth, out=np.full_like(s, np.nan), where=depth > 0)
    imb = np.divide(bsz - asz, bsz + asz, out=np.full_like(bsz, np.nan), where=(bsz + asz) > 0)
    midfwd = pd.Series(mid).shift(-H).to_numpy()
    moved = np.isfinite(imb) & np.isfinite(midfwd) & (midfwd != mid)
    correct = (np.sign(imb[moved]) == np.sign(midfwd[moved] - mid[moved])).astype(float)
    if correct.size < 50:
        return None
    return {"symbol": sym, "session": sess, "reliability": float(correct.mean()),
            "Lam": float(np.nanmedian(Lam)), "n": int(correct.size)}


def fit_rdd(d, ycol):
    """OLS y ~ 1 + post + r + post*r; return discontinuity = coef[post]."""
    r = d["r"].to_numpy(float)
    post = (r >= 0).astype(float)
    X = np.column_stack([np.ones_like(r), post, r, post * r])
    y = d[ycol].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta[1]


def cluster_boot(d, ycol):
    syms = d["symbol"].unique()
    groups = {s: d[d.symbol == s] for s in syms}
    G = len(syms)
    est = fit_rdd(d, ycol)
    bs = []
    for _ in range(N_BOOT):
        pick = RNG.integers(0, G, G)
        dd = pd.concat([groups[syms[j]] for j in pick], ignore_index=True)
        try:
            bs.append(fit_rdd(dd, ycol))
        except Exception:
            pass
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return est, float(lo), float(hi)


def main():
    cfg = yaml.safe_load(open(HERE / "config.yaml"))
    clean = Path(cfg["data"]["out_dir"]) / "clean"
    tab = HERE / "output" / "tables"; figs = HERE / "output" / "figures"
    tab.mkdir(parents=True, exist_ok=True); figs.mkdir(parents=True, exist_ok=True)

    rows = []
    for p in clean.glob("*/*_l1.parquet"):
        sym = p.name.replace("_l1.parquet", ""); sess = p.parent.name
        w = window(sess)
        if w not in ("pre_war", "war"):       # bandwidth = pre-war (left) and active war (right)
            continue
        try:
            o = session_outcomes(p, sym, sess)
        except Exception:
            o = None
        if o:
            o["win"] = w
            o["r"] = day_index(sess) - CUTOFF
            rows.append(o)
    d = pd.DataFrame(rows)
    # keep instruments present on BOTH sides so the discontinuity is within-instrument identified
    both = [s for s, g in d.groupby("symbol") if (g.r < 0).any() and (g.r >= 0).any()]
    d = d[d.symbol.isin(both)].copy()
    print(f"[rdd] cutoff = 1 Mar 2026; {d.symbol.nunique()} instruments on both sides; "
          f"{(d.r<0).sum()} pre-war + {(d.r>=0).sum()} war instrument-sessions; "
          f"r in [{d.r.min()}, {d.r.max()}] days")

    out = []
    for yc, lbl in [("reliability", "imbalance reliability"), ("Lam", "book-side illiquidity Lambda")]:
        est, lo, hi = cluster_boot(d, yc)
        sig = "discontinuity" if (lo > 0 or hi < 0) else "no significant jump"
        out.append({"outcome": lbl, "discontinuity_at_onset": est, "clust_lo": lo, "clust_hi": hi,
                    "verdict": sig})
        print(f"  {lbl:30s}: jump at onset = {est:+.4g} [{lo:+.4g}, {hi:+.4g}]  -> {sig}")
    R = pd.DataFrame(out)
    R.to_csv(tab / "iran_war_rdd.csv", index=False)
    make_figure(d, R, figs)


def make_figure(d, R, figs):
    from plot_style import setup_mpl, despine, finish, INK, ACCENT, ACCENT_DARK, MUTED
    plt = setup_mpl()
    fig, ax = plt.subplots(figsize=(8.2, 4.4))

    # per-session reliability scatter (size ~ n events)
    pre = d[d.r < 0]; war = d[d.r >= 0]
    ax.scatter(pre["r"], pre["reliability"], s=8, color=ACCENT, alpha=0.35, label="pre-war session")
    ax.scatter(war["r"], war["reliability"], s=8, color="#9c2f2a", alpha=0.40, label="war session")

    # session-mean line (cross-instrument) for readability
    sm = d.groupby("r")["reliability"].mean().reset_index()
    ax.plot(sm[sm.r < 0]["r"], sm[sm.r < 0]["reliability"], color=ACCENT_DARK, lw=0.8, alpha=0.6)
    ax.plot(sm[sm.r >= 0]["r"], sm[sm.r >= 0]["reliability"], color="#7d2a25", lw=0.8, alpha=0.6)

    # fitted local-linear lines each side
    r = d["r"].to_numpy(float); post = (r >= 0).astype(float)
    X = np.column_stack([np.ones_like(r), post, r, post * r])
    beta, *_ = np.linalg.lstsq(X, d["reliability"].to_numpy(float), rcond=None)
    rl = np.linspace(r.min(), -0.01, 50); rr = np.linspace(0, r.max(), 50)
    ax.plot(rl, beta[0] + beta[2] * rl, color=ACCENT_DARK, lw=2.2)
    ax.plot(rr, beta[0] + beta[1] + (beta[2] + beta[3]) * rr, color="#9c2f2a", lw=2.2)

    ax.axvline(0, color="#9c2f2a", ls="--", lw=1.1)
    ax.axhline(0.5, color=MUTED, ls=":", lw=0.8)
    row = R[R.outcome.str.contains("reliability")].iloc[0]
    jump = row["discontinuity_at_onset"]
    ax.annotate(f"jump at onset\n{jump:+.3f}  [{row['clust_lo']:+.3f}, {row['clust_hi']:+.3f}]",
                xy=(0, beta[0]), xytext=(0.30, 0.86), textcoords="axes fraction",
                fontsize=8, color=INK, ha="left",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=MUTED, alpha=0.85))
    ax.text(0.6, 0.06, "onset 1 Mar 2026\n(war began 28 Feb)", transform=ax.transAxes,
            fontsize=7.5, color="#9c2f2a", style="italic", ha="left")
    ax.set_xlabel("trading days relative to war onset (1 Mar 2026)")
    ax.set_ylabel("imbalance-signal reliability (per session)")
    ax.set_title("Event-time discontinuity at the Iran-war onset")
    ax.legend(loc="lower left", fontsize=7.5)
    despine(ax)
    out = figs / "iran_war_rdd.png"
    finish(fig, out)
    dest = HERE.parents[1] / "paper2" / "figures" / "iran_war_rdd.png"
    if dest.parent.exists():
        import shutil; shutil.copy(out, dest)
    print(f"[fig] wrote {out}")


if __name__ == "__main__":
    main()
