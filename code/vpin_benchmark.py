#!/usr/bin/env python3
"""
vpin_benchmark.py — is the Reynolds-style fragility index just VPIN in disguise?
(Paper 2 referee item: benchmark Re against the established order-flow toxicity metric.)

Referee concern: the signal-collapse result (high Re precedes imbalance-signal failure) may
be redundant with VPIN (Easley, Lopez de Prado, O'Hara 2012), the standard flow-toxicity
gauge. This script builds VPIN from the QSE trade tape and races it against Re, volatility,
and the book-side ratio Lambda = s/nu in the SAME signal-collapse horse-race as 18/19.

VPIN construction (exact-classification variant):
  QSE trades carry an exact aggressor label (audit: 98.3% B/S, 1.7% blank), so we use signed
  volume directly rather than the bulk-volume-classification (BVC) approximation of the
  original VPIN. Over a trailing bucket of the last K classified trades ending at each L1
  event t,
        VPIN_t = | sum signed_qty | / sum |qty|   in (0, 1],
  i.e. absolute order-flow imbalance normalised by traded volume — the toxicity core of VPIN
  with better sign information than BVC. Aligned to each L1 timestamp by full-precision
  (ts + ns) merge_asof (backward), matching 08_microprice_oos_orderflow.

label: fail_t = 1 if sign(imbalance_t) != sign(mid_{t+H} - mid_t)  (imbalance wrong-footed)

The money comparison for the referee is per-symbol, symbol-clustered:
  - AUC(VPIN) vs 0.5           : does toxicity alone predict signal failure?
  - AUC(Re) - AUC(VPIN)        : does the fragility index add over / beat VPIN?
  - AUC(Re) - AUC(vol)         : the headline, repeated for context.

Outputs:
  - output/tables/vpin_benchmark_by_symbol.csv
  - output/tables/vpin_benchmark_summary.csv
Run: python3 vpin_benchmark.py           (K defaults to 50; --K N to override, --exclude-thin)
"""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
WU, L, H = 10, 20, 20          # speed window, vol window, horizon — identical to 18/19
N_BOOT = 1000
RNG = np.random.default_rng(0)
THIN_NAMES = {"QATI", "AHCS", "MHAR", "QIGD", "MKDM"}
EXCLUDE_THIN = "--exclude-thin" in sys.argv


def _arg_int(flag, default):
    if flag in sys.argv:
        return int(sys.argv[sys.argv.index(flag) + 1])
    return default


K = _arg_int("--K", 50)        # trailing bucket size (classified trades)


def full_ts(frame):
    """Full-precision timestamp = ts + ns nanoseconds."""
    return pd.to_datetime(frame["ts"]) + pd.to_timedelta(
        pd.to_numeric(frame.get("ns", 0)).fillna(0).astype("int64"), unit="ns")


def vpin_series(trades, l1_tt, k):
    """Trailing K-trade order-flow toxicity aligned to each L1 timestamp (backward).

    Returns an array of length len(l1_tt); NaN until the first full K-trade window.
    """
    n = len(l1_tt)
    if trades is None or trades.empty:
        return np.full(n, np.nan)
    tr = trades.copy()
    agg = tr["aggressor"].astype(str)
    sign = np.where(agg == "B", 1.0, np.where(agg == "S", -1.0, 0.0))
    qty = pd.to_numeric(tr["qty"], errors="coerce").fillna(0.0).to_numpy()
    tr = tr.assign(signed=sign * qty, absq=np.abs(qty), tt=full_ts(tr))
    tr = tr[(sign != 0) & (tr["absq"] > 0)].sort_values("tt").reset_index(drop=True)
    if len(tr) <= k:
        return np.full(n, np.nan)
    cs = tr["signed"].cumsum()
    ca = tr["absq"].cumsum()
    signed_win = cs - cs.shift(k)              # sum over the last k trades ending at row j
    abs_win = ca - ca.shift(k)
    tox = (signed_win.abs() / abs_win).to_numpy()
    tox_df = pd.DataFrame({"tt": tr["tt"].to_numpy(), "vpin": tox}).dropna()
    if tox_df.empty:
        return np.full(n, np.nan)
    now = pd.DataFrame({"t": pd.to_datetime(l1_tt)}).reset_index().sort_values("t")
    m = pd.merge_asof(now, tox_df.sort_values("tt"), left_on="t", right_on="tt",
                      direction="backward")
    return m.set_index("index")["vpin"].sort_index().to_numpy()


def session_frame(l1_path, trades_path, sym, sess, k):
    """Per-session collapse features + VPIN, one row per usable L1 event."""
    df = pd.read_parquet(l1_path)
    mid = df["mid"].to_numpy(dtype=float)
    bid = df["bid"].to_numpy(dtype=float)
    ask = df["ask"].to_numpy(dtype=float)
    bsz = df["bid_sz"].to_numpy(dtype=float)
    asz = df["ask_sz"].to_numpy(dtype=float)
    good = np.isfinite(mid) & (mid > 0) & np.isfinite(bsz) & np.isfinite(asz)
    if good.sum() < 200:
        return None
    x = np.log(mid)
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
    fail = np.where(moved, (np.sign(imb) != np.sign(midfwd - mid)).astype(float), np.nan)

    trades = pd.read_parquet(trades_path) if Path(trades_path).exists() else None
    vpin = vpin_series(trades, full_ts(df), k)

    out = pd.DataFrame({"symbol": sym, "session": sess, "Re": Re, "vol": stress,
                        "illiq": illiq, "vpin": vpin, "fail": fail})
    # common support: every score finite on the SAME rows -> fair horse-race
    m = (np.isfinite(out["Re"]) & np.isfinite(out["vol"]) & np.isfinite(out["illiq"])
         & np.isfinite(out["vpin"]) & np.isfinite(out["fail"]))
    out = out[m].copy()
    return out if len(out) else None


def auc(score, y):
    m = np.isfinite(score) & np.isfinite(y)
    sc = np.asarray(score)[m]
    yy = np.asarray(y)[m].astype(int)
    n1 = int(yy.sum())
    n0 = len(yy) - n1
    if n1 < 20 or n0 < 20:
        return np.nan
    r = pd.Series(sc).rank().to_numpy()
    return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot_mean(vals):
    v = np.asarray([a for a in vals if np.isfinite(a)])
    if len(v) < 3:
        return (np.nan, np.nan, np.nan, 0)
    bs = [RNG.choice(v, len(v), replace=True).mean() for _ in range(N_BOOT)]
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(v)


def main():
    cfg = yaml.safe_load(open(HERE / "config.yaml"))
    clean = Path(cfg["data"]["out_dir"]) / "clean"
    tab_dir = HERE / "output" / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)

    files = {}
    for p in clean.glob("*/*_l1.parquet"):
        files[(p.name.replace("_l1.parquet", ""), p.parent.name)] = p
    # K in the filename so a K-sweep never silently overwrites a prior run (audit trail)
    suffix = f"_K{K}"
    if EXCLUDE_THIN:
        dropped = sorted({s for s, _ in files} & THIN_NAMES)
        files = {(s, d): p for (s, d), p in files.items() if s not in THIN_NAMES}
        suffix += "_thin_excluded"
        print(f"[vpin] EXCLUDE_THIN: dropped {dropped}")
    print(f"[vpin] {len(files)} instrument-sessions; trailing bucket K={K} classified trades")

    frames = []
    for (sym, sess), p in files.items():
        tp = p.parent / f"{sym}_trades.parquet"
        try:
            fr = session_frame(p, tp, sym, sess, K)
        except Exception as e:
            print(f"  [skip] {sym} {sess}: {e}")
            continue
        if fr is not None:
            frames.append(fr)
    if not frames:
        raise RuntimeError("no usable sessions — check clean/ path and trades parquet")
    df = pd.concat(frames, ignore_index=True)
    print(f"[vpin] pooled {len(df):,} events across {df['symbol'].nunique()} instruments")

    rows = []
    for sym, g in df.groupby("symbol"):
        if len(g) < 500:
            continue
        a_re = auc(g["Re"], g["fail"])
        a_vol = auc(g["vol"], g["fail"])
        a_il = auc(g["illiq"], g["fail"])
        a_vp = auc(g["vpin"], g["fail"])
        if not all(np.isfinite([a_re, a_vol, a_il, a_vp])):
            continue
        rows.append({"symbol": sym, "n": len(g), "auc_Re": a_re, "auc_vol": a_vol,
                     "auc_Lambda": a_il, "auc_VPIN": a_vp,
                     "dRe_VPIN": a_re - a_vp, "dRe_vol": a_re - a_vol,
                     "dLambda_VPIN": a_il - a_vp})
    BS = pd.DataFrame(rows)
    BS.to_csv(tab_dir / f"vpin_benchmark_by_symbol{suffix}.csv", index=False)

    summ = []
    metrics = [("auc_VPIN", "AUC(VPIN)"), ("auc_Re", "AUC(Re)"), ("auc_vol", "AUC(vol)"),
               ("auc_Lambda", "AUC(Lambda)"), ("dRe_VPIN", "Re-VPIN"),
               ("dRe_vol", "Re-vol"), ("dLambda_VPIN", "Lambda-VPIN")]
    for col, nice in metrics:
        m, lo, hi, n = boot_mean(BS[col].to_numpy())
        fp = float(np.mean(BS[col] > (0.5 if col.startswith("auc") else 0.0))) if len(BS) else np.nan
        summ.append({"metric": nice, "mean": m, "clust_lo": lo, "clust_hi": hi,
                     "frac_beat": fp, "n_sym": n})
    SM = pd.DataFrame(summ)
    SM.to_csv(tab_dir / f"vpin_benchmark_summary{suffix}.csv", index=False)
    # the headline (K=50, full sample) is ALSO written to the canonical unsuffixed name,
    # so downstream references resolve deterministically regardless of K-sweep run order
    if K == 50 and not EXCLUDE_THIN:
        BS.to_csv(tab_dir / "vpin_benchmark_by_symbol.csv", index=False)
        SM.to_csv(tab_dir / "vpin_benchmark_summary.csv", index=False)

    print("\nSignal-collapse horse-race incl. VPIN (per-symbol AUC, symbol-clustered 95% CI):")
    for col, nice in metrics:
        r = SM[SM.metric == nice].iloc[0]
        base = "> .5" if col.startswith("auc") else "> 0"
        print(f"  {nice:14s} = {r['mean']:+.4f} [{r['clust_lo']:+.4f}, {r['clust_hi']:+.4f}]   "
              f"{base} in {r['frac_beat']:.0%} of {int(r['n_sym'])} symbols")

    vp = SM[SM.metric == "AUC(VPIN)"].iloc[0]
    rv = SM[SM.metric == "Re-VPIN"].iloc[0]
    print("\nVERDICT:")
    print(f"  VPIN predicts signal failure: AUC(VPIN) = {vp['mean']:.4f} "
          f"[{vp['clust_lo']:.4f}, {vp['clust_hi']:.4f}] "
          f"({'above 0.5' if vp['clust_lo'] > 0.5 else 'not distinguishable from 0.5'}).")
    verdict = ("Re adds over VPIN" if rv['clust_lo'] > 0 else
               "VPIN dominates Re" if rv['clust_hi'] < 0 else
               "Re and VPIN are statistically comparable")
    print(f"  Re vs VPIN: Re-VPIN = {rv['mean']:+.4f} [{rv['clust_lo']:+.4f}, {rv['clust_hi']:+.4f}] "
          f"-> {verdict}.")


if __name__ == "__main__":
    main()
