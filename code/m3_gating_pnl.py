#!/usr/bin/env python3
"""
m3_gating_pnl.py — M3 (referee): one stylized ECONOMIC exhibit for the Lambda-gate.

Not a strategy backtest. It translates the selective-action result into money terms: if one must act
on the imbalance signal, acting only on the least-fragile fraction (lowest Lambda) should keep more of
the signal's payoff net of trading cost. Per acted event we book a directional bet on the imbalance
sign, held H events, and net a round-trip half-spread (= one quoted spread):

  gross_bps = 1e4 * sign(imb) * (mid_{t+H} - mid_t)/mid_t
  net_bps   = gross_bps - 1e4 * spread_rel                       (round-trip half-spread each side)

Gates keep the least-collapse-prone coverage c (abstain highest score). We report, symbol-clustered:
  - mean net_bps PER ACTED trade at coverage c (decision quality), and
  - total captured net value (coverage-weighted), the coverage/value trade-off,
for the Lambda-gate vs the volatility-gate vs no gate, and the Lambda-minus-vol advantage per coverage.

Reuses benchmark_horserace (clustered, parse_date, TRAIN_FRAC, H). Reproducible; mutates nothing.
Run: python3 m3_gating_pnl.py
"""
from __future__ import annotations
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("bh", HERE / "benchmark_horserace.py")
bh = importlib.util.module_from_spec(spec); spec.loader.exec_module(bh)
H, TRAIN_FRAC = bh.H, bh.TRAIN_FRAC
RNG = np.random.default_rng(0)
COV = [0.30, 0.50, 0.70, 1.00]
N_BOOT = 2000


def session_frame(l1_path, sym, sess):
    df = pd.read_parquet(l1_path)
    mid = df["mid"].to_numpy(float)
    bid = df["bid"].to_numpy(float); ask = df["ask"].to_numpy(float)
    bsz = df["bid_sz"].to_numpy(float); asz = df["ask_sz"].to_numpy(float)
    if (np.isfinite(mid) & (mid > 0) & np.isfinite(bsz) & np.isfinite(asz)).sum() < 200:
        return None
    x = np.log(np.where(mid > 0, mid, np.nan)); dx = np.diff(x, prepend=x[0])
    s = np.divide(ask - bid, mid, out=np.full_like(mid, np.nan), where=mid > 0)
    depth = bsz + asz
    Lam = np.divide(s, depth, out=np.full_like(s, np.nan), where=depth > 0)
    vol = pd.Series(dx).rolling(20, min_periods=10).std().to_numpy()
    imb = np.divide(bsz - asz, bsz + asz, out=np.full_like(bsz, np.nan), where=(bsz + asz) > 0)
    midfwd = pd.Series(mid).shift(-H).to_numpy()
    ret = np.divide(midfwd - mid, mid, out=np.full_like(mid, np.nan), where=mid > 0)
    gross = np.sign(imb) * ret * 1e4                       # directional bet, bps
    net = gross - 0.5 * s * 1e4                            # net of a half-spread crossing
    out = pd.DataFrame({"symbol": sym, "session": sess, "Lambda": Lam, "vol": vol,
                        "gross_bps": gross, "net_bps": net})
    return out.replace([np.inf, -np.inf], np.nan).dropna()


def gated_stats(g, score, cov, orient):
    """Mean net & gross bps per acted trade, and captured net value, at coverage cov (keep least-risky)."""
    order = np.argsort(orient * g[score].to_numpy(float))     # ascending risk
    net = g["net_bps"].to_numpy(float)[order]; gross = g["gross_bps"].to_numpy(float)[order]
    k = max(1, int(round(cov * len(net))))
    return float(net[:k].mean()), float(gross[:k].mean()), float(net[:k].sum() / len(net))


def main():
    cfg = yaml.safe_load(open(HERE / "config.yaml"))
    clean = Path(cfg["data"]["out_dir"]) / "clean"
    files = {}
    for p in clean.glob("*/*_l1.parquet"):
        files[(p.name.replace("_l1.parquet", ""), p.parent.name)] = p
    sessions = sorted({s for _, s in files}, key=bh.parse_date)
    late = set(sessions[int(round(TRAIN_FRAC * len(sessions))):])
    frames = []
    for (sym, sess), p in files.items():
        try:
            f = session_frame(p, sym, sess)
        except Exception:
            f = None
        if f is not None:
            frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    tr = df[~df["session"].isin(late)]; te = df[df["session"].isin(late)]
    # orient gates on train (higher score = more collapse-prone -> negative net)
    orient = {}
    for c in ["Lambda", "vol"]:
        cor = tr.groupby("symbol").apply(
            lambda g: pd.Series(g[c].to_numpy()).corr(pd.Series(-g["net_bps"].to_numpy()), method="spearman")).mean()
        orient[c] = 1.0 if cor >= 0 else -1.0

    groups = [g for _, g in te.groupby("symbol") if len(g) >= 300]
    print(f"[m3] held-out {len(te):,} events, {len(groups)} instruments; H={H}, cost=half-spread")
    print(f"     unconditional acted: gross {te['gross_bps'].mean():+.2f} bps, net {te['net_bps'].mean():+.2f} bps/trade")
    print("\nPer acted trade (symbol-clustered), net [gross] bps by gate and coverage; adv = Lambda-gate minus vol-gate:")
    print(f"  {'cov':>5}  {'Lambda net[gross]':>20}  {'vol net[gross]':>18}  {'NET adv':>20}  {'GROSS adv':>20}")
    rows = []
    for c in COV:
        L = [gated_stats(g, "Lambda", c, orient["Lambda"]) for g in groups]
        V = [gated_stats(g, "vol", c, orient["vol"]) for g in groups]
        nL = np.array([a[0] for a in L]); gL = np.array([a[1] for a in L])
        nV = np.array([a[0] for a in V]); gV = np.array([a[1] for a in V])
        advN, advG = nL - nV, gL - gV

        def band(a):
            bs = [np.mean(RNG.choice(a, len(a), replace=True)) for _ in range(N_BOOT)]
            return np.mean(a), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
        mN, loN, hiN = band(advN); mG, loG, hiG = band(advG)
        print(f"  {int(c*100):>4}%  {f'{nL.mean():+.1f} [{gL.mean():+.1f}]':>20}  {f'{nV.mean():+.1f} [{gV.mean():+.1f}]':>18}  "
              f"{f'{mN:+.2f} [{loN:+.2f},{hiN:+.2f}]':>20}  {f'{mG:+.2f} [{loG:+.2f},{hiG:+.2f}]':>20}")
        rows.append({
            "coverage": c,
            "lambda_net_bps": nL.mean(),
            "lambda_gross_bps": gL.mean(),
            "vol_net_bps": nV.mean(),
            "vol_gross_bps": gV.mean(),
            "net_adv_bps": mN,
            "net_adv_lo": loN,
            "net_adv_hi": hiN,
            "gross_adv_bps": mG,
            "gross_adv_lo": loG,
            "gross_adv_hi": hiG,
            "n_instruments": len(groups),
            "n_events": len(te),
        })

    print("\nCaptured net value per instrument (coverage-weighted; total value acted on, not per-trade):")
    print(f"  {'cov':>5}  {'Lambda-gate':>12}  {'vol-gate':>12}")
    cap_rows = []
    for c in COV:
        capL = np.mean([gated_stats(g, "Lambda", c, orient["Lambda"])[2] for g in groups])
        capV = np.mean([gated_stats(g, "vol", c, orient["vol"])[2] for g in groups])
        print(f"  {int(c*100):>4}%  {capL:>12.3f}  {capV:>12.3f}")
        cap_rows.append({"coverage": c, "lambda_captured_net": capL, "vol_captured_net": capV})

    outdir = HERE / "output" / "tables"
    outdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(outdir / "m3_gating_pnl.csv", index=False)
    pd.DataFrame(cap_rows).to_csv(outdir / "m3_gating_captured_value.csv", index=False)
    print(f"[csv] wrote {outdir / 'm3_gating_pnl.csv'}")
    print(f"[csv] wrote {outdir / 'm3_gating_captured_value.csv'}")
    make_fig(groups, orient)


def make_fig(groups, orient):
    from plot_style import setup_mpl, despine, finish, ACCENT, ACCENT_DARK, WARN, MUTED, ZERO, POS, FIG_W
    plt = setup_mpl()
    covs = [0.30, 0.50, 0.70, 1.00]
    nLm, nVm, nNm, adNm, adNlo, adNhi, adGm, adGlo, adGhi = ([] for _ in range(9))
    nN = np.array([g["net_bps"].mean() for g in groups])
    for c in covs:
        L = [gated_stats(g, "Lambda", c, orient["Lambda"]) for g in groups]
        V = [gated_stats(g, "vol", c, orient["vol"]) for g in groups]
        nL = np.array([a[0] for a in L]); gL = np.array([a[1] for a in L])
        nV = np.array([a[0] for a in V]); gV = np.array([a[1] for a in V])
        advN, advG = nL - nV, gL - gV

        def band(a):
            bs = [np.mean(RNG.choice(a, len(a), replace=True)) for _ in range(N_BOOT)]
            return float(a.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        mN, loN, hiN = band(advN); mG, loG, hiG = band(advG)
        nLm.append(nL.mean()); nVm.append(nV.mean()); nNm.append(nN.mean())
        adNm.append(mN); adNlo.append(loN); adNhi.append(hiN)
        adGm.append(mG); adGlo.append(loG); adGhi.append(hiG)
    x = np.array([c * 100 for c in covs])
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(FIG_W, 4.2))
    # Panel A: net P&L per acted trade, by gate
    axA.axhline(0, color=ZERO, lw=0.8, ls=":")
    axA.plot(x, nLm, "-o", color=ACCENT_DARK, label=r"$\Lambda$-gate")
    axA.plot(x, nVm, "-s", color=WARN, label=r"volatility gate")
    axA.plot(x, nNm, "--D", color=MUTED, label=r"no gate")
    axA.set_xlabel(r"coverage $c$ (%)"); axA.set_ylabel(r"net P&L (bps per acted trade)")
    axA.legend(loc="lower left"); despine(axA)
    # Panel B: Lambda-gate minus vol-gate advantage, net and gross, with clustered bands
    axB.axhline(0, color=ZERO, lw=0.8, ls=":")
    axB.plot(x, adNm, "-o", color=POS, label=r"net: $\Lambda$-gate $-$ vol-gate")
    axB.fill_between(x, adNlo, adNhi, color=POS, alpha=0.16)
    axB.plot(x, adGm, "-^", color=ACCENT, label=r"gross: $\Lambda$-gate $-$ vol-gate")
    axB.fill_between(x, adGlo, adGhi, color=ACCENT, alpha=0.12)
    axB.set_xlabel(r"coverage $c$ (%)"); axB.set_ylabel(r"advantage (bps per acted trade)")
    axB.legend(loc="upper right"); despine(axB)
    out = HERE / "output" / "figures" / "m3_gating_pnl.png"; out.parent.mkdir(parents=True, exist_ok=True)
    finish(fig, out); print(f"[fig] wrote {out}")


if __name__ == "__main__":
    main()
