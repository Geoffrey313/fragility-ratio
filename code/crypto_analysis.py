#!/usr/bin/env python3
"""
crypto_analysis.py — run the QSE RANS tests on 1-second crypto (BTC/ETH/ADA, ~12 days each) and answer the
question the LOBSTER result raised: is "Re beats volatility for signal-collapse" REGIME-SPECIFIC to wider-spread /
less-liquid markets? Crypto is the clean test because (a) it is calendar-time (no event-clock mismatch), (b) the 3
assets span a ~2600x relative-spread range (BTC ultra-liquid -> ADA QSE-like), and (c) ~12 days allow a real OOS
split.

Tests, per asset, pooled across its day-sessions (rolling windows never cross a day boundary):
  (11) viscosity sign  Spearman(depth, stress) < 0
  (12) Reynolds        Spearman(Re, stress) > 0 ; Spearman(s/nu, stress) > 0 ; s/nu vs stress_{t+H}
  (14) regime          high-Re vs low-Re: forward vol, forward tail, imbalance directional predictability collapse
  (18) signal-collapse AUC(predictor, fail) ; headline AUC(Re) - AUC(vol) ; horizon sweep H in {10,30,60} s
  (19) OOS             train first 60% of days -> evaluate headline + predictability on held-out late days
  Path C order-flow    does signed (buys - sells) predict the next move? directional hit-rate & corr
Outputs: output_crypto/tables/crypto_{by_asset,oos,vs_venues}.csv ; figures/crypto_{headline,structure}.png
Run: python3 crypto_analysis.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
COUT = HERE / "output_crypto"
QTAB = HERE / "output" / "tables"
LTAB = HERE / "output_lobster" / "tables"
WU, L = 10, 20             # seconds (= 1-s bars), matching the QSE event-window numbers
H = 30                     # primary forward horizon (s); QSE H=20 events ~= 50 s, so same order of magnitude
H_SWEEP = [10, 30, 60]
P_LO, P_HI = 0.50, 0.90
TRAIN_FRAC = 0.60


def spearman(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(pd.Series(a[m]).corr(pd.Series(b[m]), method="spearman")) if m.sum() > 200 else np.nan


def auc(score, y):
    m = np.isfinite(score) & np.isfinite(y)
    sc = np.asarray(score)[m]; yy = np.asarray(y)[m].astype(int)
    n1 = int(yy.sum()); n0 = len(yy) - n1
    if n1 < 50 or n0 < 50:
        return np.nan
    r = pd.Series(sc).rank().to_numpy()
    return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def session_frame(l1, H_):
    mid = l1["mid"].to_numpy(float); bid = l1["bid"].to_numpy(float); ask = l1["ask"].to_numpy(float)
    bsz = l1["bid_sz"].to_numpy(float); asz = l1["ask_sz"].to_numpy(float)
    flow = l1["flow"].to_numpy(float) if "flow" in l1 else np.full_like(mid, np.nan)
    x = np.log(mid); dx = np.diff(x, prepend=x[0])
    U = pd.Series(dx).pow(2).rolling(WU, min_periods=max(3, WU // 2)).mean().pow(0.5).to_numpy()
    stress = pd.Series(dx).rolling(L, min_periods=max(5, L // 2)).std().to_numpy()
    s = (ask - bid) / (ask + bid)                                       # QSE relative-spread definition
    depth = bsz + asz
    illiq = np.divide(s, depth, out=np.full_like(s, np.nan), where=depth > 0)
    Re = U * illiq
    imb = np.divide(bsz - asz, bsz + asz, out=np.full_like(bsz, np.nan), where=(bsz + asz) > 0)
    midfwd = pd.Series(mid).shift(-H_).to_numpy()
    moved = np.isfinite(imb) & np.isfinite(midfwd) & (midfwd != mid)
    fail = np.where(moved, (np.sign(imb) != np.sign(midfwd - mid)).astype(float), np.nan)
    fwd_ret = np.log(midfwd / mid)
    fwd_stress = pd.Series(stress).shift(-H_).to_numpy()
    return pd.DataFrame({"mid": mid, "Re": Re, "vol": stress, "spread": s, "depth": depth, "illiq": illiq,
                         "inv_depth": -depth, "imb": imb, "fail": fail, "flow": flow,
                         "fwd_ret": fwd_ret, "fwd_stress": fwd_stress})


def load_asset(sym, H_):
    fs = []
    for p in sorted((COUT / "clean").glob(f"*/{sym}_l1.parquet")):
        f = session_frame(pd.read_parquet(p), H_)
        f["session"] = p.parent.name
        fs.append(f)
    return pd.concat(fs, ignore_index=True) if fs else None


def regime_block(g):
    """high-Re vs low-Re forward associations on a pooled (within-asset) frame with a Re percentile already set."""
    hi = g[g.Re_pct >= P_HI]; lo = g[g.Re_pct < P_LO]
    p95 = np.nanpercentile(np.abs(g["fwd_ret"]), 95)
    acc = lambda d: float((np.sign(d["imb"]) == np.sign(d["fwd_ret"]))[np.isfinite(d["fwd_ret"]) & (d["fwd_ret"] != 0)].mean())
    return {"fwd_vol_hi_lo": float(hi["fwd_stress"].mean() - lo["fwd_stress"].mean()),
            "fwd_tail_hi_lo": float((np.abs(hi["fwd_ret"]) > p95).mean() - (np.abs(lo["fwd_ret"]) > p95).mean()),
            "pred_lo": acc(lo), "pred_hi": acc(hi), "pred_drop": acc(lo) - acc(hi)}


def main():
    syms = sorted({p.name.replace("_l1.parquet", "") for p in (COUT / "clean").glob("*/*_l1.parquet")})
    by_asset, oos_rows, sweep_rows = [], [], []
    for sym in syms:
        g = load_asset(sym, H)
        g["Re_pct"] = g["Re"].rank(pct=True)
        rec = {"symbol": sym, "n": len(g), "rel_spread_bps": float(g["spread"].median() * 1e4),
               "fail_rate": float(np.nanmean(g["fail"]))}
        for pc in ["Re", "vol", "illiq", "spread", "inv_depth"]:
            rec[f"auc_{pc}"] = auc(g[pc].to_numpy(), g["fail"].to_numpy())
        rec["dRe_vol"] = rec["auc_Re"] - rec["auc_vol"]
        rec["corr_depth_stress"] = spearman(g["depth"].to_numpy(), g["vol"].to_numpy())
        rec["corr_Re_stress"] = spearman(g["Re"].to_numpy(), g["vol"].to_numpy())
        rec["corr_illiq_stress"] = spearman(g["illiq"].to_numpy(), g["vol"].to_numpy())
        rec.update(regime_block(g))
        # order-flow (Path C): does signed net taker flow predict the next move?
        fl = g["flow"].to_numpy(); fr = g["fwd_ret"].to_numpy()
        mok = np.isfinite(fl) & np.isfinite(fr) & (fr != 0)
        rec["flow_dir_hit"] = float((np.sign(fl[mok]) == np.sign(fr[mok])).mean())
        rec["flow_ret_corr"] = spearman(fl, fr)
        by_asset.append(rec)

        # horizon sweep of the headline
        for h in H_SWEEP:
            gh = load_asset(sym, h)
            sweep_rows.append({"symbol": sym, "H_sec": h,
                               "dRe_vol": auc(gh["Re"].to_numpy(), gh["fail"].to_numpy()) -
                                          auc(gh["vol"].to_numpy(), gh["fail"].to_numpy())})

        # OOS: train first 60% of day-sessions -> evaluate on held-out late days
        sess = sorted(g["session"].unique())
        ntr = max(1, int(round(TRAIN_FRAC * len(sess))))
        late = set(sess[ntr:])
        gl = g[g["session"].isin(late)]
        thr_lo = g[~g["session"].isin(late)]["Re"].quantile(P_LO)   # train Re thresholds (abs), applied to test
        thr_hi = g[~g["session"].isin(late)]["Re"].quantile(P_HI)
        gl = gl.assign(Re_pct=np.where(gl["Re"] >= thr_hi, 0.95, np.where(gl["Re"] >= thr_lo, 0.7, 0.2)))
        rb = regime_block(gl)
        oos_rows.append({"symbol": sym, "n_late": len(gl), "train_days": ntr, "test_days": len(sess) - ntr,
                         "dRe_vol_late": auc(gl["Re"].to_numpy(), gl["fail"].to_numpy()) -
                                         auc(gl["vol"].to_numpy(), gl["fail"].to_numpy()),
                         "pred_drop_late": rb["pred_drop"], "fwd_vol_hi_lo_late": rb["fwd_vol_hi_lo"]})
        print(f"[crypto] {sym}: spread {rec['rel_spread_bps']:.3f}bps fail {rec['fail_rate']:.3f} | "
              f"Re-vol {rec['dRe_vol']:+.4f} (OOS {oos_rows[-1]['dRe_vol_late']:+.4f}) | "
              f"depth-stress {rec['corr_depth_stress']:+.3f} Re-stress {rec['corr_Re_stress']:+.3f} | "
              f"pred {rec['pred_lo']:.3f}->{rec['pred_hi']:.3f} drop {rec['pred_drop']:+.3f}")

    A = pd.DataFrame(by_asset).sort_values("rel_spread_bps")
    A.to_csv(COUT / "tables" / "crypto_by_asset.csv", index=False)
    pd.DataFrame(oos_rows).to_csv(COUT / "tables" / "crypto_oos.csv", index=False)
    SW = pd.DataFrame(sweep_rows)
    SW.to_csv(COUT / "tables" / "crypto_horizon_sweep.csv", index=False)

    # ---- 3-venue comparison (QSE universe / LOBSTER 5 / crypto 3) ----
    q18 = pd.read_csv(QTAB / "18_collapse_auc.csv"); q11 = pd.read_csv(QTAB / "11_viscosity_sign_by_symbol.csv")
    q12 = pd.read_csv(QTAB / "12_market_reynolds_by_symbol.csv"); lob = pd.read_csv(LTAB / "lobster_by_symbol.csv")
    cmp = pd.DataFrame({
        "metric": ["AUC(Re)-AUC(vol) [HEADLINE]", "Spearman(depth,stress)<0", "Spearman(Re,stress)>0",
                   "imbalance pred. drop (lo-hi)"],
        "QSE_universe": [(q18["auc_Re"] - q18["auc_vol"]).mean(), q11["corr_depth"].mean(),
                         q12["corr_Re_stress"].mean(), np.nan],
        "LOBSTER_5": [lob["dRe_vol_match"].mean() if "dRe_vol_match" in lob else lob["dRe_vol"].mean(),
                      lob["corr_depth_stress"].mean(), lob["corr_Re_stress"].mean(), np.nan],
        "crypto_3": [A["dRe_vol"].mean(), A["corr_depth_stress"].mean(), A["corr_Re_stress"].mean(),
                     A["pred_drop"].mean()],
    })
    cmp.to_csv(COUT / "tables" / "crypto_vs_venues.csv", index=False)

    print("\n=== 3-venue comparison (means) ===")
    print(cmp.round(4).to_string(index=False))
    print("\n=== crypto per asset (ordered by spread = liquidity) ===")
    print(A[["symbol", "rel_spread_bps", "auc_Re", "auc_vol", "dRe_vol", "corr_depth_stress",
             "corr_Re_stress", "pred_drop", "flow_dir_hit"]].round(4).to_string(index=False))
    # the regime test: does Re-vol track liquidity (BTC tight -> ADA wide)?
    btc = A[A.symbol == "BTC"]["dRe_vol"].iloc[0]; ada = A[A.symbol == "ADA"]["dRe_vol"].iloc[0]
    print(f"\nREGIME TEST (LOBSTER hypothesis): Re-vol  BTC(tight {A[A.symbol=='BTC']['rel_spread_bps'].iloc[0]:.3f}bps)"
          f"={btc:+.4f}  vs  ADA(wide {A[A.symbol=='ADA']['rel_spread_bps'].iloc[0]:.2f}bps)={ada:+.4f}  "
          f"-> {'SUPPORTS regime-specificity (wider spread -> larger Re-vol)' if ada > btc else 'does NOT track liquidity as predicted'}")

    # ---- figures ----
    from plot_style import ACCENT, ACCENT_DARK, WARN, POS, INK, MUTED, finish, setup_mpl, despine
    plt = setup_mpl()
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13, 4.8))
    order = A.sort_values("rel_spread_bps")
    xi = np.arange(len(order)); labs = [f"{s}\n{b:.2g} bps" for s, b in zip(order.symbol, order.rel_spread_bps)]
    axA.axhline(0, color=INK, lw=1)
    axA.bar(xi, order["dRe_vol"], color=[POS if v > 0 else MUTED for v in order["dRe_vol"]], width=0.6)
    qv = (q18["auc_Re"] - q18["auc_vol"]).mean()
    lv = lob["dRe_vol_match"].mean() if "dRe_vol_match" in lob else lob["dRe_vol"].mean()
    axA.axhline(qv, color=WARN, ls="--", lw=1.2, label=r"QSE universe")
    axA.axhline(lv, color="0.45", ls=":", lw=1.2, label=r"LOBSTER (US)")
    axA.set_xticks(xi); axA.set_xticklabels(labs)
    axA.set_ylabel(r"$\mathrm{AUC}(\mathrm{Re})-\mathrm{AUC}(\sigma)$")
    axA.set_title(r"Signal-collapse vs liquidity (tight $\to$ wide spread)")
    axA.legend(loc="best"); despine(axA)

    axB.axhline(0, color=INK, lw=1)
    w = 0.27
    axB.bar(xi - w, order["corr_depth_stress"], width=w, color=ACCENT_DARK, label=r"$\rho(\nu,\sigma)$")
    axB.bar(xi, order["corr_Re_stress"], width=w, color=ACCENT, label=r"$\rho(\mathrm{Re},\sigma)$")
    axB.bar(xi + w, order["pred_drop"], width=w, color=WARN, label=r"pred. drop (lo$-$hi)")
    axB.set_xticks(xi); axB.set_xticklabels(order.symbol)
    axB.set_ylabel(r"value")
    axB.set_title(r"Structural diagnostics replicate on crypto")
    axB.legend(loc="best"); despine(axB)
    fig.suptitle(r"Crypto (1-s, 2021-04, $\sim$12 d): regime test of the QSE signal-collapse headline", y=1.02)
    finish(fig, COUT / "figures" / "crypto_headline.png")
    print(f"\n[crypto] wrote figures/crypto_headline.png and tables/crypto_{{by_asset,oos,vs_venues,horizon_sweep}}.csv")


if __name__ == "__main__":
    main()
