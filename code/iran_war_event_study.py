#!/usr/bin/env python3
"""
iran_war_event_study.py — does the market-Reynolds fragility diagnostic respond to an exogenous
geopolitical shock? (Exploratory case study, 2026 Iran war.)

Event timeline (QSE trades Sun-Thu; war began Sat 28 Feb 2026, first session Sun 1 Mar 2026):
  onset      = 28 Feb 2026   (US/Israel strikes on Iran)
  ceasefire  =  7 Apr 2026   (temporary two-week ceasefire)
Our QSE sample runs 5 Jan 2025 - 30 Apr 2026, so onset + active phase + ceasefire are all in-sample
(45 sessions in 1 Mar - 30 Apr). Windows:
  calm_2025  : all 2025 sessions (baseline)
  pre_war    : Jan-Feb 2026 (before onset)
  war        : 1 Mar - 7 Apr 2026 (active)
  post       : 8 - 30 Apr 2026 (post-ceasefire)

TWO tests:
  APPLIED    : per session/window, cross-instrument Re, book-side illiquidity Lambda=S/depth, depth,
               spread, realized vol, and imbalance-signal RELIABILITY (directional accuracy). Does
               reliability collapse in the war window, and does the vol-free book-side Lambda rise
               (so it is liquidity fragility, not just higher volatility)?
  STRUCTURAL : does the diffusion surface a_xx(I,S) still transfer pre_war -> war (cross-cell Spearman,
               per-instrument), vs a non-war calm_2025 -> pre_war baseline? (Does the structural object
               survive the shock?)

HONEST: single event, one venue, associational not causal. Verify direction; do not assume it.
Outputs: tables/iran_war_{windows,session_ts,surface_transfer}.csv, figures/iran_war_event_study.png
Run: python3 iran_war_event_study.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
WU, L, H = 10, 20, 20
N_I, M_S = 10, 3
MIN_CELL = 20
N_BOOT = 1000
RNG = np.random.default_rng(0)


def parse_date(s):
    mm, dd, yy = (int(v) for v in s.split("-"))
    return (yy, mm, dd)


def window(sess):
    yy, mm, dd = parse_date(sess)
    if yy <= 25:
        return "calm_2025"
    if mm < 3:
        return "pre_war"               # Jan-Feb 2026
    if mm == 3 or (mm == 4 and dd <= 7):
        return "war"                   # 1 Mar - 7 Apr 2026
    return "post"                      # 8 - 30 Apr 2026


def day_index(sess):
    """Calendar day index relative to 2026-01-01 for the time-series x-axis."""
    yy, mm, dd = parse_date(sess)
    base = {1: 0, 2: 31, 3: 59, 4: 90, 5: 120, 6: 151, 7: 181,
            8: 212, 9: 243, 10: 273, 11: 304, 12: 334}
    return (yy - 26) * 365 + base[mm] + (dd - 1)


def session_frame(path, sym, sess):
    df = pd.read_parquet(path)
    mid = df["mid"].to_numpy(float)
    bid = df["bid"].to_numpy(float); ask = df["ask"].to_numpy(float)
    bsz = df["bid_sz"].to_numpy(float); asz = df["ask_sz"].to_numpy(float)
    good = np.isfinite(mid) & (mid > 0) & np.isfinite(bsz) & np.isfinite(asz)
    if good.sum() < 200:
        return None
    x = np.log(mid)
    dx = np.diff(x, prepend=x[0])
    U = pd.Series(dx).pow(2).rolling(WU, min_periods=max(3, WU // 2)).mean().pow(0.5).to_numpy()
    vol = pd.Series(dx).rolling(L, min_periods=max(5, L // 2)).std().to_numpy()
    s = np.divide(ask - bid, mid, out=np.full_like(mid, np.nan), where=mid > 0)
    depth = bsz + asz
    Re = U * np.divide(s, depth, out=np.full_like(s, np.nan), where=depth > 0)
    Lam = np.divide(s, depth, out=np.full_like(s, np.nan), where=depth > 0)
    imb = np.divide(bsz - asz, bsz + asz, out=np.full_like(bsz, np.nan), where=(bsz + asz) > 0)
    midfwd = pd.Series(mid).shift(-H).to_numpy()
    moved = np.isfinite(imb) & np.isfinite(midfwd) & (midfwd != mid)
    correct = np.where(moved, (np.sign(imb) == np.sign(midfwd - mid)).astype(float), np.nan)
    dx2 = dx ** 2
    return pd.DataFrame({"symbol": sym, "session": sess, "win": window(sess),
                         "Re": Re, "Lam": Lam, "depth": depth, "spread": s, "vol": vol,
                         "imb": imb, "correct": correct, "dx2": dx2})


def boot_cluster(vals_by_sym):
    groups = [np.asarray(v)[np.isfinite(v)] for v in vals_by_sym]
    groups = [g for g in groups if len(g)]
    if len(groups) < 3:
        return (np.nan, np.nan, np.nan)
    G = len(groups)
    means = []
    for _ in range(N_BOOT):
        idx = RNG.integers(0, G, G)
        means.append(np.concatenate([groups[j] for j in idx]).mean())
    return (float(np.concatenate(groups).mean()),
            float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def cell_surface(g):
    """Per-cell mean dx2 over I-bin x spread-tercile (within-instrument spread edges)."""
    s = g["spread"].to_numpy()
    fin = np.isfinite(s) & np.isfinite(g["imb"].to_numpy()) & np.isfinite(g["dx2"].to_numpy())
    if fin.sum() < 100:
        return None
    edges = np.quantile(s[fin], [1 / 3, 2 / 3])
    ib = np.clip(((g["imb"].to_numpy() + 1) / 2 * N_I).astype(int), 0, N_I - 1)
    sb = np.clip(np.searchsorted(edges, s, side="right"), 0, M_S - 1)
    cell = ib * M_S + sb
    d = pd.DataFrame({"c": cell[fin], "y": g["dx2"].to_numpy()[fin]})
    grp = d.groupby("c")["y"]
    return grp.mean(), grp.size()


def main():
    cfg = yaml.safe_load(open(HERE / "config.yaml"))
    clean = Path(cfg["data"]["out_dir"]) / "clean"
    tab = HERE / "output" / "tables"; figs = HERE / "output" / "figures"
    tab.mkdir(parents=True, exist_ok=True); figs.mkdir(parents=True, exist_ok=True)

    files = {}
    for p in clean.glob("*/*_l1.parquet"):
        files[(p.name.replace("_l1.parquet", ""), p.parent.name)] = p

    frames = []
    for (sym, sess), p in files.items():
        try:
            f = session_frame(p, sym, sess)
        except Exception:
            f = None
        if f is not None:
            frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    wins = ["calm_2025", "pre_war", "war", "post"]
    print(f"[iran-war] {df['symbol'].nunique()} instruments; sessions by window:")
    for w in wins:
        ss = df[df.win == w]["session"].nunique()
        print(f"    {w:10s}: {ss} sessions")

    # ---- APPLIED: per-(symbol,window) medians, then clustered window means ----
    rows = []
    metrics = ["Re", "Lam", "depth", "spread", "vol", "correct"]
    persym = (df.groupby(["symbol", "win"])
                .agg({**{m: "median" for m in ["Re", "Lam", "depth", "spread", "vol"]},
                      "correct": "mean"}).reset_index())
    for w in wins:
        sub = persym[persym.win == w]
        for m in metrics:
            by = [sub[sub.symbol == s][m].to_numpy() for s in sub.symbol.unique()]
            mean, lo, hi = boot_cluster(by)
            rows.append({"window": w, "metric": m, "mean": mean, "clust_lo": lo, "clust_hi": hi,
                         "n_sym": sub.symbol.nunique()})
    W = pd.DataFrame(rows)
    W.to_csv(tab / "iran_war_windows.csv", index=False)

    # reliability & Lambda war-vs-prewar contrast (paired across instruments)
    piv = persym.pivot_table(index="symbol", columns="win", values=["correct", "Lam", "vol"])
    def contrast(metric):
        a = piv[(metric, "war")]; b = piv[(metric, "pre_war")]
        d = (a - b).dropna()
        m, lo, hi = boot_cluster([np.array([v]) for v in d.to_numpy()])
        return d.mean(), lo, hi, int(d.shape[0])
    rel_d = contrast("correct"); lam_d = contrast("Lam"); vol_d = contrast("vol")

    # ---- per-session time series (cross-instrument) for 2026 ----
    ts = (df[df.win != "calm_2025"].groupby("session")
            .agg(Re=("Re", "median"), Lam=("Lam", "median"),
                 reliability=("correct", "mean"), vol=("vol", "median")).reset_index())
    ts["day"] = ts["session"].apply(day_index)
    ts["win"] = ts["session"].apply(window)
    ts = ts.sort_values("day")
    ts.to_csv(tab / "iran_war_session_ts.csv", index=False)

    # ---- STRUCTURAL: surface transfer pre_war->war vs calm_2025->pre_war ----
    def transfer(train_win, test_win):
        out = []
        for sym, g in df.groupby("symbol"):
            gtr = g[g.win == train_win]; gte = g[g.win == test_win]
            if len(gtr) < 300 or len(gte) < 300:
                continue
            rtr = cell_surface(gtr); rte = cell_surface(gte)
            if rtr is None or rte is None:
                continue
            (atr, ntr), (ate, nte) = rtr, rte
            common = [c for c in ate.index if c in atr.index and nte[c] >= MIN_CELL and ntr[c] >= MIN_CELL]
            if len(common) >= 4:
                rho = float(pd.Series([atr[c] for c in common]).corr(
                    pd.Series([ate[c] for c in common]), method="spearman"))
                out.append(rho)
        m, lo, hi = boot_cluster([np.array([v]) for v in out])
        return {"pair": f"{train_win}->{test_win}", "mean_transfer": m,
                "clust_lo": lo, "clust_hi": hi, "n_sym": len(out)}
    st = pd.DataFrame([transfer("pre_war", "war"), transfer("calm_2025", "pre_war"),
                       transfer("war", "post")])
    st.to_csv(tab / "iran_war_surface_transfer.csv", index=False)

    # ---- report ----
    def show(metric, label, fmt="{:.4f}"):
        r = {w: W[(W.window == w) & (W.metric == metric)]["mean"].iloc[0] for w in wins}
        print(f"  {label:26s}: " + "  ".join(f"{w}={fmt.format(r[w])}" for w in wins))
    print("\nAPPLIED — cross-instrument window means:")
    show("correct", "imbalance reliability")
    show("Re", "market Reynolds Re")
    show("Lam", "book-side illiquidity Lam", "{:.3e}")
    show("vol", "realized vol")
    show("depth", "depth", "{:.1f}")
    print(f"\n  war - pre_war (paired across {rel_d[3]} instruments):")
    print(f"    reliability: {rel_d[0]:+.4f} [{rel_d[1]:+.4f},{rel_d[2]:+.4f}]  "
          f"(negative = signal got WORSE in the war)")
    print(f"    Lambda:      {lam_d[0]:+.3e} [{lam_d[1]:+.3e},{lam_d[2]:+.3e}]  "
          f"(positive = book-side illiquidity ROSE)")
    print(f"    vol:         {vol_d[0]:+.3e} [{vol_d[1]:+.3e},{vol_d[2]:+.3e}]")
    print("\nSTRUCTURAL — surface transfer (cross-cell Spearman, per-instrument):")
    print(st.round(4).to_string(index=False))

    make_figure(ts, W, st, figs)


def make_figure(ts, W, st, figs):
    from plot_style import setup_mpl, despine, finish, INK, ACCENT, ACCENT_DARK, WARN, MUTED
    plt = setup_mpl()
    onset = 59 - 1            # 28 Feb 2026 (day index, 0-based 1 Jan=0)
    ceasefire = 90 + 7 - 1    # 7 Apr 2026

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [2.1, 1]})

    # Panel A: event-time series
    axA.axvspan(onset, ceasefire, color="#b34a3f", alpha=0.10, zorder=0)
    axA.axvline(onset, color="#9c2f2a", lw=1.2, ls="--", zorder=1)
    axA.axvline(ceasefire, color="#4a6b4a", lw=1.2, ls="--", zorder=1)
    axA.plot(ts["day"], ts["reliability"], "-o", color=INK, ms=4, lw=1.6, zorder=4,
             label="imbalance reliability")
    axA.axhline(0.5, color=MUTED, lw=0.8, ls=":")
    axA.set_ylabel("imbalance-signal reliability", color=INK)
    axA.set_ylim(0.46, max(0.62, ts["reliability"].max() + 0.02))
    a2 = axA.twinx()
    a2.plot(ts["day"], ts["Lam"], "-s", color=WARN, ms=3.5, lw=1.3, alpha=0.85, zorder=3,
            label=r"book-side illiquidity $\Lambda=S/\nu$")
    a2.set_ylabel(r"book-side illiquidity $\Lambda$", color=WARN)
    a2.tick_params(axis="y", colors=WARN); a2.grid(False); a2.spines["top"].set_visible(False)
    axA.set_xlabel("2026 (day of year)")
    axA.set_title("Event time: QSE through the 2026 Iran war")
    axA.text(onset + 0.5, axA.get_ylim()[1] - 0.006, "  onset\n  28 Feb", color="#9c2f2a",
             fontsize=7, va="top", ha="left", style="italic")
    axA.text(ceasefire + 0.5, 0.475, "ceasefire\n7 Apr", color="#4a6b4a",
             fontsize=7, va="bottom", ha="left", style="italic")
    despine(axA)
    h1, l1 = axA.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    axA.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.5)

    # Panel B: window means (reliability) with clustered CIs
    wins = ["calm_2025", "pre_war", "war", "post"]
    lbl = ["calm\n2025", "pre-war\nFeb '26", "war\nMar-Apr", "post\ncease."]
    rel = W[W.metric == "correct"].set_index("window").reindex(wins)
    cols = [MUTED, ACCENT, "#9c2f2a", ACCENT_DARK]
    x = np.arange(len(wins))
    axB.bar(x, rel["mean"], 0.6, color=cols,
            yerr=[rel["mean"] - rel["clust_lo"], rel["clust_hi"] - rel["mean"]],
            capsize=3, error_kw={"ecolor": "#555", "elinewidth": 1})
    axB.axhline(0.5, color=MUTED, lw=0.8, ls=":")
    axB.set_xticks(x); axB.set_xticklabels(lbl)
    axB.set_ylim(0.49, max(0.56, rel["clust_hi"].max() + 0.005))
    axB.set_ylabel("imbalance reliability")
    axB.set_title("Reliability by window")
    despine(axB)

    out = figs / "iran_war_event_study.png"
    finish(fig, out)
    dest = HERE.parents[1] / "paper2" / "figures" / "iran_war_event_study.png"
    if dest.parent.exists():
        import shutil; shutil.copy(out, dest)
    print(f"\n[fig] wrote {out}")


if __name__ == "__main__":
    main()
