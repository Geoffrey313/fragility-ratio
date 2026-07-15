#!/usr/bin/env python3
"""
signal_gating_decision.py — decision value of the fragility index (Paper 2 referee item P4).

The signal-collapse AUC (18/19) shows Re/Lambda RANK imbalance-signal reliability. A referee
wants the DECISION-value version: does conditioning the imbalance signal on the fragility index
actually improve a probabilistic forecast (log-loss, Brier) and support a useful abstention
rule out-of-sample -- and does it add over conditioning on volatility?

Setup (strict temporal hold-out, identical split to 19_collapse_oos):
  event target  y_t = 1{ sign(imbalance_t) = sign(mid_{t+H} - mid_t) }  (correct call | moved)
  early 60% of sessions = TRAIN ; late 40% = TEST (held out).

(A) Probabilistic forecasts of y, per symbol, no lookahead: a nonparametric reliability map
    p(correct | feature-decile) is fit on TRAIN and applied to TEST for each of
      base (constant train rate), vol, Re, Lambda=illiq.
    OOS log-loss, Brier and AUC on TEST, pooled with a SYMBOL-CLUSTERED bootstrap.
    Skill = Brier/log-loss reduction vs base, and vs vol (does the index add over volatility?).

(B) Selective prediction / gating: on TEST, rank events by the index and ABSTAIN on the least
    reliable fraction; realised directional accuracy on the ACTED events vs coverage. Compared
    with vol-gating and random abstention. Headline: accuracy at 70% coverage (abstain worst 30%).

Outputs:
  output/tables/gating_decision_scores.csv, output/tables/gating_coverage_curve.csv
  output/figures/signal_gating_decision.png  (+ copy into paper2/figures if present)
Run: python3 signal_gating_decision.py
"""
from __future__ import annotations
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
WU, L, H = 10, 20, 20
TRAIN_FRAC = 0.60
NB = 10                         # reliability-map deciles
EPS = 1e-3                      # prob clip for log-loss
N_BOOT = 1000
RNG = np.random.default_rng(0)
COV_GRID = np.round(np.arange(0.30, 1.001, 0.05), 2)
HEAD_COV = 0.70                 # headline coverage (abstain worst 30%)


def parse_date(sess):
    mm, dd, yy = sess.split("-"); return (int(yy), int(mm), int(dd))


def session_frame(l1, sym, sess):
    mid = l1["mid"].to_numpy(float)
    bid = l1["bid"].to_numpy(float); ask = l1["ask"].to_numpy(float)
    bsz = l1["bid_sz"].to_numpy(float); asz = l1["ask_sz"].to_numpy(float)
    if (np.isfinite(mid) & (mid > 0) & np.isfinite(bsz) & np.isfinite(asz)).sum() < 200:
        return None
    x = np.log(np.where(mid > 0, mid, np.nan))
    dx = np.diff(x, prepend=x[0])
    U = pd.Series(dx).pow(2).rolling(WU, min_periods=max(3, WU // 2)).mean().pow(0.5).to_numpy()
    stress = pd.Series(dx).rolling(L, min_periods=max(5, L // 2)).std().to_numpy()
    s = np.divide(ask - bid, mid, out=np.full_like(mid, np.nan), where=mid > 0)
    depth = bsz + asz
    Re = U * np.divide(s, depth, out=np.full_like(s, np.nan), where=depth > 0)
    illiq = np.divide(s, depth, out=np.full_like(s, np.nan), where=depth > 0)
    imb = np.divide(bsz - asz, bsz + asz, out=np.full_like(bsz, np.nan), where=(bsz + asz) > 0)
    midfwd = pd.Series(mid).shift(-H).to_numpy()
    moved = np.isfinite(imb) & np.isfinite(midfwd) & (midfwd != mid)
    correct = np.where(moved, (np.sign(imb) == np.sign(midfwd - mid)).astype(float), np.nan)
    out = pd.DataFrame({"symbol": sym, "session": sess, "Re": Re, "vol": stress,
                        "illiq": illiq, "correct": correct})
    m = np.isfinite(out["Re"]) & np.isfinite(out["vol"]) & np.isfinite(out["illiq"]) & np.isfinite(out["correct"])
    out = out[m].copy()
    return out if len(out) else None


def reliability_predict(tr_feat, tr_y, te_feat, nb=NB):
    """Nonparametric p(correct|feature): decile edges + per-bin mean from TRAIN, applied to TEST.
    Higher feature (Re/vol/illiq) is expected to LOWER reliability, but we impose no monotonicity."""
    edges = np.unique(np.nanquantile(tr_feat, np.linspace(0, 1, nb + 1)))
    if len(edges) < 3:
        return np.full(len(te_feat), np.nanmean(tr_y))
    tr_bin = np.clip(np.digitize(tr_feat, edges[1:-1]), 0, len(edges) - 2)
    te_bin = np.clip(np.digitize(te_feat, edges[1:-1]), 0, len(edges) - 2)
    glob = np.nanmean(tr_y)
    means = np.array([tr_y[tr_bin == b].mean() if np.any(tr_bin == b) else glob
                      for b in range(len(edges) - 1)])
    return means[te_bin]


def scores(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    br = np.mean((p - y) ** 2)
    return ll, br


def auc(score, y):
    m = np.isfinite(score) & np.isfinite(y)
    sc = np.asarray(score)[m]; yy = np.asarray(y)[m].astype(int)
    n1 = int(yy.sum()); n0 = len(yy) - n1
    if n1 < 20 or n0 < 20:
        return np.nan
    r = pd.Series(sc).rank().to_numpy()
    return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def clustered(vals):
    v = np.asarray([a for a in vals if np.isfinite(a)])
    if len(v) < 3:
        return np.nan, np.nan, np.nan
    bs = [RNG.choice(v, len(v), replace=True).mean() for _ in range(N_BOOT)]
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    cfg = yaml.safe_load(open(HERE / "config.yaml"))
    clean = Path(cfg["data"]["out_dir"]) / "clean"
    tab = HERE / "output" / "tables"; fig = HERE / "output" / "figures"
    tab.mkdir(parents=True, exist_ok=True); fig.mkdir(parents=True, exist_ok=True)

    files = {}
    for p in clean.glob("*/*_l1.parquet"):
        files[(p.name.replace("_l1.parquet", ""), p.parent.name)] = p
    sessions = sorted({s for _, s in files}, key=parse_date)
    n_tr = int(round(TRAIN_FRAC * len(sessions)))
    late = set(sessions[n_tr:])
    print(f"[gating] {len(sessions)} sessions -> train {n_tr}, held-out {len(late)}")

    frames = []
    for (sym, sess), p in files.items():
        try:
            f = session_frame(pd.read_parquet(p), sym, sess)
        except Exception:
            continue
        if f is not None:
            frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df["late"] = df["session"].isin(late)
    print(f"[gating] pooled {len(df):,} events, {df['symbol'].nunique()} instruments")

    FEATS = [("base", None), ("vol", "vol"), ("Re", "Re"), ("Lambda", "illiq")]
    per_sym_scores = {k: {"ll": [], "br": [], "auc": []} for k, _ in FEATS}
    base_rate = []
    cov_acc = {"Re": {c: [] for c in COV_GRID}, "vol": {c: [] for c in COV_GRID},
               "random": {c: [] for c in COV_GRID}}

    for sym, g in df.groupby("symbol"):
        tr = g[~g.late]; te = g[g.late]
        if len(tr) < 500 or len(te) < 500:
            continue
        y = te["correct"].to_numpy(float)
        base_rate.append(te["correct"].mean())
        for name, col in FEATS:
            if col is None:
                p = np.full(len(te), tr["correct"].mean())
                a = np.nan
            else:
                p = reliability_predict(tr[col].to_numpy(float), tr["correct"].to_numpy(float),
                                        te[col].to_numpy(float))
                a = auc(-te[col].to_numpy(float), y)   # higher feature -> lower reliability
            ll, br = scores(y, p)
            per_sym_scores[name]["ll"].append(ll)
            per_sym_scores[name]["br"].append(br)
            per_sym_scores[name]["auc"].append(a)
        # selective prediction: abstain on the WORST (highest index) events, keep coverage c
        for gate in ("Re", "vol", "random"):
            if gate == "random":
                order = RNG.permutation(len(te))
            else:
                order = np.argsort(te[gate].to_numpy(float))   # ascending: keep lowest index
            yk = y[order]
            for c in COV_GRID:
                k = max(1, int(round(c * len(yk))))
                cov_acc[gate][c].append(float(np.mean(yk[:k])))

    # ---- (A) probabilistic scores table ----
    rows = []
    base_ll = np.array(per_sym_scores["base"]["ll"])
    base_br = np.array(per_sym_scores["base"]["br"])
    vol_ll = np.array(per_sym_scores["vol"]["ll"])
    vol_br = np.array(per_sym_scores["vol"]["br"])
    for name, _ in FEATS:
        ll = np.array(per_sym_scores[name]["ll"]); br = np.array(per_sym_scores[name]["br"])
        m_ll, *_ = clustered(ll); m_br, *_ = clustered(br)
        m_auc, alo, ahi = clustered(per_sym_scores[name]["auc"])
        dll_b, blo, bhi = clustered(base_ll - ll)     # >0 = better than base
        dbr_b, *_ = clustered(base_br - br)
        dll_v, vlo, vhi = clustered(vol_ll - ll)       # >0 = better than vol
        dbr_v, *_ = clustered(vol_br - br)
        rows.append({"model": name, "logloss": m_ll, "brier": m_br, "auc": m_auc,
                     "dLogloss_vs_base": dll_b, "base_lo": blo, "base_hi": bhi,
                     "dBrier_vs_base": dbr_b,
                     "dLogloss_vs_vol": dll_v, "vol_lo": vlo, "vol_hi": vhi,
                     "dBrier_vs_vol": dbr_v, "n_sym": len(ll)})
    SC = pd.DataFrame(rows)
    SC.to_csv(tab / "gating_decision_scores.csv", index=False)

    # ---- (B) coverage curve ----
    cov_rows = []
    for gate in ("Re", "vol", "random"):
        for c in COV_GRID:
            m, lo, hi = clustered(cov_acc[gate][c])
            cov_rows.append({"gate": gate, "coverage": c, "acc": m, "lo": lo, "hi": hi})
    CV = pd.DataFrame(cov_rows)
    CV.to_csv(tab / "gating_coverage_curve.csv", index=False)

    # ---- (B') PAIRED per-symbol gating comparison (same symbol, Re vs vol vs random) ----
    pair_rows = []
    for c in COV_GRID:
        re_a = np.array(cov_acc["Re"][c]); vo_a = np.array(cov_acc["vol"][c]); rn_a = np.array(cov_acc["random"][c])
        for lbl, diff in [("Re_minus_vol", re_a - vo_a), ("Re_minus_random", re_a - rn_a)]:
            m, lo, hi = clustered(diff)
            pair_rows.append({"coverage": c, "contrast": lbl, "mean_diff": m,
                              "lo": lo, "hi": hi, "frac_pos": float(np.mean(diff > 0)), "n_sym": len(diff)})
    PR = pd.DataFrame(pair_rows)
    PR.to_csv(tab / "gating_paired_contrasts.csv", index=False)

    # ---- report ----
    br_full = float(np.mean(base_rate))
    print(f"\nTEST base directional accuracy (full coverage): {br_full:.4f}")
    print("\n(A) OOS probabilistic decision scores (per-symbol, symbol-clustered):")
    print(f"  {'model':7s} {'logloss':>8s} {'brier':>8s} {'AUC':>7s}  {'dLL vs base':>18s}  {'dLL vs vol':>18s}")
    for _, r in SC.iterrows():
        b = f"[{r['base_lo']:+.4f},{r['base_hi']:+.4f}]" if np.isfinite(r['base_lo']) else " " * 17
        v = f"[{r['vol_lo']:+.4f},{r['vol_hi']:+.4f}]" if np.isfinite(r['vol_lo']) else " " * 17
        print(f"  {r['model']:7s} {r['logloss']:8.4f} {r['brier']:8.4f} {r['auc']:7.3f}  "
              f"{r['dLogloss_vs_base']:+.4f} {b}  {r['dLogloss_vs_vol']:+.4f} {v}")

    print(f"\n(B) Selective prediction — acted accuracy at {HEAD_COV:.0%} coverage (abstain worst 30%):")
    for gate in ("Re", "vol", "random"):
        r = CV[(CV.gate == gate) & (CV.coverage == HEAD_COV)].iloc[0]
        print(f"  {gate:7s}: {r['acc']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}]  "
              f"(lift vs full-coverage {br_full:.4f}: {r['acc']-br_full:+.4f})")
    print("\n(B') PAIRED per-symbol contrasts (same symbol; clustered CI):")
    for c in (0.30, 0.50, 0.70):
        rv = PR[(PR.coverage == c) & (PR.contrast == "Re_minus_vol")].iloc[0]
        rr = PR[(PR.coverage == c) & (PR.contrast == "Re_minus_random")].iloc[0]
        print(f"  cov {c:.0%}:  Re-vol = {rv['mean_diff']:+.4f} [{rv['lo']:+.4f},{rv['hi']:+.4f}] "
              f"(pos {rv['frac_pos']:.0%})   Re-random = {rr['mean_diff']:+.4f} "
              f"[{rr['lo']:+.4f},{rr['hi']:+.4f}] (pos {rr['frac_pos']:.0%})")

    reL = SC[SC.model == "Re"].iloc[0]; laL = SC[SC.model == "Lambda"].iloc[0]
    print("\nVERDICT:")
    for nm, r in [("Re", reL), ("Lambda", laL)]:
        beats_base = r["base_lo"] > 0
        beats_vol = r["vol_lo"] > 0
        print(f"  {nm}: improves log-loss vs base = {r['dLogloss_vs_base']:+.4f} "
              f"({'sig' if beats_base else 'ns'}); vs vol = {r['dLogloss_vs_vol']:+.4f} "
              f"({'adds over vol' if beats_vol else 'not beyond vol'}).")

    make_figure(SC, CV, br_full, fig)


def make_figure(SC, CV, br_full, fig_dir):
    try:
        from plot_style import setup_mpl, despine, finish, ACCENT, ACCENT_LIGHT, MUTED, POS
        plt = setup_mpl()
    except Exception:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ACCENT, ACCENT_LIGHT, MUTED, POS = "#1f77b4", "#7fb3d5", "#888888", "#2ca02c"
        despine = lambda ax: None
        def finish(f, p): f.tight_layout(); f.savefig(p, dpi=150); plt.close(f)

    colr = {"Re": ACCENT, "vol": ACCENT_LIGHT, "random": MUTED}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.1))

    # left: coverage curve
    for gate in ("Re", "vol", "random"):
        d = CV[CV.gate == gate]
        lab = {"Re": r"$\mathrm{Re}$-gated", "vol": "volatility-gated", "random": "random abstention"}[gate]
        ax1.plot(d["coverage"], d["acc"], "-o", ms=3, color=colr[gate], label=lab)
        ax1.fill_between(d["coverage"], d["lo"], d["hi"], color=colr[gate], alpha=0.15)
    ax1.axhline(br_full, color="#2f2f2f", lw=0.8, ls="--", label="full-coverage accuracy")
    ax1.set_xlabel(r"coverage (fraction of events acted upon)")
    ax1.set_ylabel(r"realised directional accuracy")
    ax1.set_title(r"Abstaining on high-$\mathrm{Re}$ events raises accuracy")
    ax1.legend(loc="upper right", fontsize=8); despine(ax1)

    # right: log-loss improvement vs base
    order = ["vol", "Re", "Lambda"]
    d = SC.set_index("model").reindex(order)
    x = np.arange(len(order))
    lo = d["dLogloss_vs_base"] - d["base_lo"]; hi = d["base_hi"] - d["dLogloss_vs_base"]
    ax2.bar(x, d["dLogloss_vs_base"], 0.6, yerr=np.vstack([lo, hi]), capsize=3,
            color=[ACCENT_LIGHT, ACCENT, POS], error_kw={"ecolor": MUTED, "elinewidth": 1.0})
    ax2.axhline(0.0, color="#2f2f2f", lw=0.9)
    ax2.set_xticks(x); ax2.set_xticklabels([r"$\mathrm{vol}$", r"$\mathrm{Re}$", r"$\Lambda$"])
    ax2.set_ylabel(r"OOS log-loss reduction vs base rate")
    ax2.set_title(r"Decision-value: conditioning the signal")
    despine(ax2)

    figpath = fig_dir / "signal_gating_decision.png"
    finish(fig, figpath)
    dest = HERE.parents[1] / "paper2" / "figures" / "signal_gating_decision.png"
    if dest.parent.exists():
        shutil.copy(figpath, dest)
    print(f"\n[fig] wrote {figpath}" + (f" + copied to {dest}" if dest.parent.exists() else ""))


if __name__ == "__main__":
    main()
