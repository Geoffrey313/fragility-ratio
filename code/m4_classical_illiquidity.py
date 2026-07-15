#!/usr/bin/env python3
"""
m4_classical_illiquidity.py — M4 (referee): show the book-side ratio Lambda=spread/depth is
NOT a relabelling of a standard illiquidity measure. We add three classical measures as
predictors of the same imbalance-signal failure event used in the benchmark horse-race, on the
same strict hold-out, and report (a) their held-out AUC, (b) Lambda's rank correlation with each,
and (c) Lambda's INCREMENTAL out-of-sample AUC over the classical set (nested logistic).

Classical measures (trailing WIN_S seconds, aligned to each L1 event; no look-ahead):
  Amihud (2002)  : sum|dlog mid| / sum(volume)              -- return per unit volume
  Kyle lambda    : sum|dlog mid| / |sum(signed volume)|     -- impact per unit NET order flow
  EffSpread (GHT): volume-weighted mean 2|P_trade - mid|/mid -- realised effective half-spread*2

Reuses benchmark_horserace (auc, clustered, orientation, hold-out) so numbers are comparable.
Reproducible; mutates nothing. Run: python3 m4_classical_illiquidity.py
"""
from __future__ import annotations
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("bh", HERE / "benchmark_horserace.py")
bh = importlib.util.module_from_spec(spec); spec.loader.exec_module(bh)
vb = bh.vb
WIN_S, H = bh.WIN_S, bh.H
RNG = np.random.default_rng(0)
CLASSIC = ["Amihud", "Kyle", "EffSpread"]


def trailing_trade_sums(trades, l1_tt, mid, win_s):
    """Trailing sums over win_s aligned to each L1 event: volume V, net signed NET,
    and volume-weighted effective-spread numerator ESQ (sum es*q). Returns (V, NET, ESQ)."""
    n = len(l1_tt)
    z = np.zeros(n)
    if trades is None or trades.empty:
        return z, z, z
    tr = trades.copy()
    agg = tr["aggressor"].astype(str)
    sign = np.where(agg == "B", 1.0, np.where(agg == "S", -1.0, 0.0))
    q = pd.to_numeric(tr["qty"], errors="coerce").fillna(0.0).to_numpy()
    price = pd.to_numeric(tr["price"], errors="coerce").to_numpy()
    tr = tr.assign(q=q, sq=sign * q, price=price, tt=vb.full_ts(tr))
    tr = tr[(sign != 0) & np.isfinite(price)].sort_values("tt")
    if tr.empty:
        return z, z, z
    # mid at each trade (backward from L1 stream)
    l1 = pd.DataFrame({"tt": pd.to_datetime(l1_tt), "mid": mid}).sort_values("tt")
    tr = pd.merge_asof(tr.sort_values("tt"), l1, on="tt", direction="backward")
    es = np.where(tr["mid"].to_numpy() > 0,
                  2.0 * np.abs(tr["price"].to_numpy() - tr["mid"].to_numpy()) / tr["mid"].to_numpy(), np.nan)
    tr["esq"] = np.where(np.isfinite(es), es * tr["q"].to_numpy(), 0.0)
    tr["cum_q"] = tr["q"].cumsum(); tr["cum_sq"] = tr["sq"].cumsum(); tr["cum_esq"] = tr["esq"].cumsum()
    cum = tr[["tt", "cum_q", "cum_sq", "cum_esq"]].reset_index(drop=True)
    now = pd.DataFrame({"t": pd.to_datetime(l1_tt)}).reset_index().sort_values("t")
    mn = pd.merge_asof(now, cum, left_on="t", right_on="tt", direction="backward")
    now2 = now.copy(); now2["t"] = now2["t"] - pd.Timedelta(seconds=win_s)
    ml = pd.merge_asof(now2.sort_values("t"), cum, left_on="t", right_on="tt", direction="backward")

    def diff(col):
        return (mn.set_index("index")[col].fillna(0.0) - ml.set_index("index")[col].fillna(0.0)).sort_index().to_numpy()
    return diff("cum_q"), diff("cum_sq"), diff("cum_esq")


def session_frame(l1_path, trades_path, sym, sess):
    df = pd.read_parquet(l1_path)
    mid = df["mid"].to_numpy(float)
    bid = df["bid"].to_numpy(float); ask = df["ask"].to_numpy(float)
    bsz = df["bid_sz"].to_numpy(float); asz = df["ask_sz"].to_numpy(float)
    if (np.isfinite(mid) & (mid > 0) & np.isfinite(bsz) & np.isfinite(asz)).sum() < 200:
        return None
    x = np.log(np.where(mid > 0, mid, np.nan)); dx = np.diff(x, prepend=x[0])
    s = np.divide(ask - bid, mid, out=np.full_like(mid, np.nan), where=mid > 0)
    depth = bsz + asz
    illiq = np.divide(s, depth, out=np.full_like(s, np.nan), where=depth > 0)   # Lambda
    imb = np.divide(bsz - asz, bsz + asz, out=np.full_like(bsz, np.nan), where=(bsz + asz) > 0)
    midfwd = pd.Series(mid).shift(-H).to_numpy()
    moved = np.isfinite(imb) & np.isfinite(midfwd) & (midfwd != mid)
    fail = np.where(moved, (np.sign(imb) != np.sign(midfwd - mid)).astype(float), np.nan)
    trades = pd.read_parquet(trades_path) if Path(trades_path).exists() else None
    l1_tt = vb.full_ts(df)
    absdx_roll = pd.Series(np.abs(dx), index=pd.to_datetime(l1_tt)).rolling(f"{int(WIN_S)}s").sum().to_numpy()
    V, NET, ESQ = trailing_trade_sums(trades, l1_tt, mid, WIN_S)
    Amihud = np.divide(absdx_roll, V, out=np.full_like(absdx_roll, np.nan), where=V > 0)
    Kyle = np.divide(absdx_roll, np.abs(NET), out=np.full_like(absdx_roll, np.nan), where=np.abs(NET) > 0)
    EffSpread = np.divide(ESQ, V, out=np.full_like(V, np.nan), where=V > 0)
    out = pd.DataFrame({"symbol": sym, "session": sess, "Lambda": illiq,
                        "Amihud": Amihud, "Kyle": Kyle, "EffSpread": EffSpread, "fail": fail})
    need = ["Lambda", "Amihud", "Kyle", "EffSpread", "fail"]
    out = out[np.all([np.isfinite(out[c]) for c in need], axis=0)].copy()
    return out if len(out) > 100 else None


def fit_predict(tr, te, cols):
    Xtr = tr[cols].to_numpy(float); ytr = tr["fail"].to_numpy(int); Xte = te[cols].to_numpy(float)
    sc = StandardScaler().fit(Xtr)
    lg = LogisticRegression(max_iter=200, C=1.0).fit(sc.transform(Xtr), ytr)
    return lg.predict_proba(sc.transform(Xte))[:, 1]


def main():
    cfg = yaml.safe_load(open(HERE / "config.yaml"))
    clean = Path(cfg["data"]["out_dir"]) / "clean"
    files = {}
    for p in clean.glob("*/*_l1.parquet"):
        files[(p.name.replace("_l1.parquet", ""), p.parent.name)] = p
    sessions = sorted({s for _, s in files}, key=bh.parse_date)
    late = set(sessions[int(round(bh.TRAIN_FRAC * len(sessions))):])

    frames = []
    for (sym, sess), p in files.items():
        try:
            f = session_frame(p, p.parent / f"{sym}_trades.parquet", sym, sess)
        except Exception:
            f = None
        if f is not None:
            frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df["late"] = df["session"].isin(late)
    tr_all, te_all = df[~df.late], df[df.late]
    print(f"[m4] pooled {len(df):,} events ({df['symbol'].nunique()} instruments); "
          f"train {len(tr_all):,} / test {len(te_all):,}")

    # orientation on train (higher score = more collapse-prone)
    orient = {f: (1.0 if (np.isfinite(bh.auc(tr_all[f], tr_all['fail'])) and
                          bh.auc(tr_all[f], tr_all['fail']) >= 0.5) else -1.0)
              for f in CLASSIC + ["Lambda"]}

    # per-symbol held-out AUC, clustered CI
    per = {f: [] for f in CLASSIC + ["Lambda"]}
    for sym, g in te_all.groupby("symbol"):
        if len(g) < 500:
            continue
        for f in CLASSIC + ["Lambda"]:
            per[f].append(bh.auc(orient[f] * g[f].to_numpy(float), g["fail"].to_numpy(float)))
    print("\nHeld-out AUC at the imbalance-failure event (symbol-clustered):")
    for f in ["Lambda"] + CLASSIC:
        m, lo, hi = bh.clustered(per[f])
        print(f"  {f:10s} AUC={m:.4f} [{lo:.4f},{hi:.4f}]  (n_sym={len(per[f])})")

    # Lambda's rank correlation with each classical measure (per-symbol median, then Spearman)
    med = df.groupby("symbol")[["Lambda"] + CLASSIC].median()
    print("\nCross-instrument Spearman(Lambda, classical) on per-symbol medians:")
    for f in CLASSIC:
        rho = med["Lambda"].corr(med[f], method="spearman")
        print(f"  Lambda vs {f:10s}: rho={rho:+.3f}")

    # incremental OOS AUC of Lambda over the classical set (nested logistic, per symbol)
    d_incr = []
    for sym in te_all["symbol"].unique():
        tr = tr_all[tr_all.symbol == sym]; te = te_all[te_all.symbol == sym]
        if len(tr) < 500 or len(te) < 500:
            continue
        y = te["fail"].to_numpy(float)
        pC = fit_predict(tr, te, CLASSIC)
        pCL = fit_predict(tr, te, CLASSIC + ["Lambda"])
        aC, aCL = bh.auc(pC, y), bh.auc(pCL, y)
        if np.isfinite(aC) and np.isfinite(aCL):
            d_incr.append(aCL - aC)
    m, lo, hi = bh.clustered(d_incr)
    print(f"\nIncremental OOS AUC of Lambda OVER the classical set (Amihud+Kyle+EffSpread), nested logistic:")
    print(f"  dAUC = {m:+.4f} [{lo:+.4f},{hi:+.4f}]  (n_sym={len(d_incr)})  "
          f"{'-> Lambda adds signal beyond classical illiquidity' if lo > 0 else '-> not distinguishable'}")


if __name__ == "__main__":
    main()
