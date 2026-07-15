#!/usr/bin/env python3
"""
m_quoting_microprice.py — a fair-value / adverse-selection test of Lambda as a quoting throttle.
(QF paper; NOT a market-making backtest -- no fills, queue, or inventory.)

Fair-value estimators at each L1 event t (mid M, imbalance I, spread S, depth nu):
  FV_mid     : M
  FV_micro   : M*(1 + delta[cell(I,S)]) with delta = per-instrument mean forward return
               E[(M_{t+H}-M)/M | I,S], FITTED ON THE TRAIN SPLIT ONLY (not recursive Stoikov)
  FV_Lgated  : M*(1 + g(Lambda)*delta) -- shade zeroed (fall back to mid) where Lambda is high;
               binary gate at a Lambda percentile chosen on TRAIN under BOTH objectives (min RMSE
               = Lgated_rmse, max markout = Lgated_mk), each evaluated once on the hold-out
  FV_volgated: same gate on realized volatility (control)

Also reports the FALSE micro-price shade rate (sign(shade) != sign(future move)) split by Lambda
tercile, to quantify whether abstention removes wrong-direction quotes.

Metrics on the held-out moving set (M_{t+H} != M_t), instrument-clustered:
  RMSE(FV, M_{t+H})  in bps            (lower = better fair value = less adverse selection)
  stylized quote markout to M_{t+H}    = half_spread - sign(dM)*(M_{t+H}-FV), in bps (higher = better)

Reuses benchmark_horserace (parse_date, clustered, TRAIN_FRAC, H). Reproducible; mutates nothing.
Run: python3 m_quoting_microprice.py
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
N_I, M_S = 10, 3
MIN_CELL = 50
PCTS = np.arange(0.30, 1.001, 0.05)   # candidate Lambda/vol keep-fractions (gate trained on train)
COV = np.round(np.arange(0.10, 1.0001, 0.05), 2)   # coverage grid for the filtration-curve figure
RNG = np.random.default_rng(0)


def session_frame(l1, sym, sess):
    df = pd.read_parquet(l1)
    mid = df["mid"].to_numpy(float)
    bid = df["bid"].to_numpy(float); ask = df["ask"].to_numpy(float)
    bsz = df["bid_sz"].to_numpy(float); asz = df["ask_sz"].to_numpy(float)
    if (np.isfinite(mid) & (mid > 0) & np.isfinite(bsz) & np.isfinite(asz)).sum() < 200:
        return None
    dx = np.diff(np.log(np.where(mid > 0, mid, np.nan)), prepend=np.log(mid[0]) if mid[0] > 0 else 0.0)
    s = np.divide(ask - bid, mid, out=np.full_like(mid, np.nan), where=mid > 0)
    depth = bsz + asz
    Lam = np.divide(s, depth, out=np.full_like(s, np.nan), where=depth > 0)
    vol = pd.Series(dx).rolling(20, min_periods=10).std().to_numpy()
    imb = np.divide(bsz - asz, bsz + asz, out=np.full_like(bsz, np.nan), where=(bsz + asz) > 0)
    midfwd = pd.Series(mid).shift(-H).to_numpy()
    ret = np.divide(midfwd - mid, mid, out=np.full_like(mid, np.nan), where=mid > 0)      # forward return
    hs = (ask - bid) / 2.0 / mid                                                          # half-spread, relative
    out = pd.DataFrame({"symbol": sym, "session": sess, "M": mid, "Mfwd": midfwd, "ret": ret,
                        "I": imb, "S": s, "Lam": Lam, "vol": vol, "hs": hs})
    return out.replace([np.inf, -np.inf], np.nan).dropna()


def cell(I, S, s_edges):
    ib = np.clip(((I + 1) / 2 * N_I).astype(int), 0, N_I - 1)
    sb = np.clip(np.searchsorted(s_edges, S, side="right"), 0, M_S - 1)
    return ib * M_S + sb


def metrics(fv_ret, g):
    """RMSE (bps) and stylized markout (bps) of a fair value M(1+fv_ret) vs M_{t+H}, on moving set."""
    M, Mfwd, dM, hs = g["M"].to_numpy(), g["Mfwd"].to_numpy(), (g["Mfwd"] - g["M"]).to_numpy(), g["hs"].to_numpy()
    FV = M * (1.0 + fv_ret)
    err_bps = (FV - Mfwd) / M * 1e4
    rmse = float(np.sqrt(np.mean(err_bps ** 2)))
    markout = (hs - np.sign(dM) * (Mfwd - FV) / M) * 1e4                                  # higher = less adverse
    return rmse, float(np.mean(markout))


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
    df["late"] = df["session"].isin(late)

    rows = {k: [] for k in ("mid", "micro", "Lgated_mk", "Lgated_rmse", "volgated")}
    fs = {k: [] for k in ("all", "Lkeep", "Lrej", "vkeep", "vrej", "mag_keep", "mag_rej")}
    curveL, curveV, base_false = [], [], []   # filtration curves (wrong-rate vs coverage)
    for sym, g in df.groupby("symbol"):
        tr, te = g[~g.late], g[g.late]
        if len(tr) < 3000 or len(te) < 1000:
            continue
        s_edges = np.quantile(tr["S"], [1/3, 2/3])
        # fitted micro-price shade: per-cell mean forward return on TRAIN
        ctr = cell(tr["I"].to_numpy(), tr["S"].to_numpy(), s_edges)
        delta = np.zeros(N_I * M_S)
        d = pd.DataFrame({"c": ctr, "r": tr["ret"].to_numpy()}).groupby("c")["r"].agg(["mean", "size"])
        for c, r in d.iterrows():
            if r["size"] >= MIN_CELL:
                delta[int(c)] = r["mean"]
        cte = cell(te["I"].to_numpy(), te["S"].to_numpy(), s_edges)
        shade_te = delta[cte]
        # train shade (for choosing gate thresholds on TRAIN only)
        shade_tr = delta[ctr]

        # false micro-price shade: shade points the wrong way vs the realised move (moving set, shade != 0)
        mv = te["ret"].to_numpy(); lam = te["Lam"].to_numpy(); vv = te["vol"].to_numpy()
        okf = (shade_te != 0) & np.isfinite(mv) & (mv != 0)
        if okf.sum() >= 300:
            wrong = (np.sign(shade_te[okf]) != np.sign(mv[okf])).astype(float)
            L, V, mag = lam[okf], vv[okf], np.abs(mv[okf]) * 1e4
            lq30, lq70 = np.quantile(L, [0.3, 0.7]); vq30, vq70 = np.quantile(V, [0.3, 0.7])
            fs["all"].append(wrong.mean())
            fs["Lkeep"].append(wrong[L <= lq30].mean()); fs["Lrej"].append(wrong[L >= lq70].mean())
            fs["vkeep"].append(wrong[V <= vq30].mean()); fs["vrej"].append(wrong[V >= vq70].mean())
            fs["mag_keep"].append(mag[L <= lq30].mean()); fs["mag_rej"].append(mag[L >= lq70].mean())
            # filtration curves: keep the most-reliable coverage-fraction first, then wrong-rate
            nn = len(wrong); wL = wrong[np.argsort(L)]; wV = wrong[np.argsort(V)]
            curveL.append([wL[:max(1, int(c * nn))].mean() for c in COV])
            curveV.append([wV[:max(1, int(c * nn))].mean() for c in COV])
            base_false.append(wrong.mean())

        def gated_ret(shade, keepmask):
            r = shade.copy(); r[~keepmask] = 0.0; return r

        # choose keep-thresholds on TRAIN under BOTH objectives (min RMSE and max markout), so the
        # gate is not tuned to one target; both are evaluated once on the hold-out.
        def best_thr(col, obj):
            best_p, best_v = 1.0, (np.inf if obj == "rmse" else -np.inf)
            for pkeep in PCTS:
                keep = tr[col].to_numpy() <= np.quantile(tr[col], pkeep)
                rmse, mk = metrics(gated_ret(shade_tr, keep), tr)
                v = rmse if obj == "rmse" else mk
                if (obj == "rmse" and v < best_v) or (obj == "markout" and v > best_v):
                    best_v, best_p = v, pkeep
            return np.quantile(tr[col], best_p)

        keepL_mk = te["Lam"].to_numpy() <= best_thr("Lam", "markout")
        keepL_rm = te["Lam"].to_numpy() <= best_thr("Lam", "rmse")
        keepV = te["vol"].to_numpy() <= best_thr("vol", "markout")

        for key, ret_te in [("mid", np.zeros(len(te))), ("micro", shade_te),
                            ("Lgated_mk", gated_ret(shade_te, keepL_mk)),
                            ("Lgated_rmse", gated_ret(shade_te, keepL_rm)),
                            ("volgated", gated_ret(shade_te, keepV))]:
            rmse, mk = metrics(ret_te, te)
            rows[key].append((rmse, mk))

    n = len(rows["mid"])
    print(f"[quoting] {n} instruments (held-out fair-value / adverse-selection test; H={H})\n")
    print(f"  {'estimator':12}  {'RMSE (bps)':>22}  {'stylized markout (bps)':>26}")
    base_rmse = np.array([r for r, _ in rows["mid"]])
    base_mk = np.array([m for _, m in rows["mid"]])
    for key in ["mid", "micro", "Lgated_mk", "Lgated_rmse", "volgated"]:
        R = np.array([r for r, _ in rows[key]]); Mk = np.array([m for _, m in rows[key]])
        rm, rl, rh = bh.clustered(R); mm, ml, mh = bh.clustered(Mk)
        print(f"  {key:12}  {f'{rm:.2f} [{rl:.2f},{rh:.2f}]':>22}  {f'{mm:+.2f} [{ml:+.2f},{mh:+.2f}]':>26}")

    def contrast(a, b, idx):
        d = np.array([x[idx] for x in rows[a]]) - np.array([x[idx] for x in rows[b]])
        return bh.clustered(d)
    print("\n  Key contrasts (paired, instrument-clustered):")
    out = []
    for key in ["mid", "micro", "Lgated_mk", "Lgated_rmse", "volgated"]:
        R = np.array([r for r, _ in rows[key]]); Mk = np.array([m for _, m in rows[key]])
        rm, rl, rh = bh.clustered(R); mm, ml, mh = bh.clustered(Mk)
        out.append(dict(row=key, rmse_bps=round(rm, 3), rmse_lo=round(rl, 3), rmse_hi=round(rh, 3),
                        markout_bps=round(mm, 3), markout_lo=round(ml, 3), markout_hi=round(mh, 3)))
    for lab, a, b in [("micro - mid", "micro", "mid"),
                      ("Lgated(mk) - micro", "Lgated_mk", "micro"),
                      ("Lgated(rmse) - micro", "Lgated_rmse", "micro"),
                      ("Lgated(mk) - volgated", "Lgated_mk", "volgated")]:
        r = contrast(a, b, 0); m = contrast(a, b, 1)
        print(f"    {lab:20}  dRMSE={r[0]:+.2f} [{r[1]:+.2f},{r[2]:+.2f}]   "
              f"dMarkout={m[0]:+.2f} [{m[1]:+.2f},{m[2]:+.2f}]")
        out.append(dict(row=lab, rmse_bps=round(r[0], 3), rmse_lo=round(r[1], 3), rmse_hi=round(r[2], 3),
                        markout_bps=round(m[0], 3), markout_lo=round(m[1], 3), markout_hi=round(m[2], 3)))
    # ---- false micro-price shade: does Lambda abstention remove wrong-direction quotes? ----
    print("\n  False micro-price shade (wrong-direction rate; instrument-clustered):")
    for key, lab in [("all", "all micro quotes"), ("Lkeep", "kept by Lambda (best 30%)"),
                     ("Lrej", "rejected by Lambda (worst 30%)"), ("vkeep", "kept by vol (best 30%)"),
                     ("vrej", "rejected by vol (worst 30%)")]:
        m, lo, hi = bh.clustered(np.array(fs[key]))
        print(f"    {lab:32}  {m*100:5.1f}%  [{lo*100:.1f},{hi*100:.1f}]")
        out.append(dict(row=f"false_shade_{key}", rmse_bps="", rmse_lo="", rmse_hi="",
                        markout_bps=round(m*100, 2), markout_lo=round(lo*100, 2), markout_hi=round(hi*100, 2)))
    sep = bh.clustered(np.array(fs["Lrej"]) - np.array(fs["Lkeep"]))
    magd = bh.clustered(np.array(fs["mag_rej"]) - np.array(fs["mag_keep"]))
    print(f"    Lambda separation (rejected - kept) = {sep[0]*100:+.1f} pp [{sep[1]*100:+.1f},{sep[2]*100:+.1f}]")
    print(f"    move magnitude (rejected - kept)    = {magd[0]:+.2f} bps [{magd[1]:+.2f},{magd[2]:+.2f}]  "
          f"({'removed quotes are SMALLER' if magd[0] < 0 else 'removed quotes are LARGER'})")

    tab = HERE / "output" / "tables"; tab.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(tab / "m_quoting_microprice.csv", index=False)
    print(f"\n[csv] wrote {tab / 'm_quoting_microprice.csv'}")
    make_fig(curveL, curveV, base_false)


def make_fig(curveL, curveV, base_false):
    from plot_style import setup_mpl, despine, finish, ACCENT_DARK, WARN, MUTED, ZERO, FIG_W
    plt = setup_mpl()
    CL = np.array(curveL) * 100.0; CV = np.array(curveV) * 100.0

    def band(A):
        m = np.nanmean(A, 0)
        bs = np.array([np.nanmean(A[RNG.integers(0, len(A), len(A))], 0) for _ in range(1500)])
        return m, np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
    mL, lL, hL = band(CL); mV, lV, hV = band(CV)
    x = COV * 100.0

    # Single-panel filtration curve: Lambda classifies wrong micro-price shades, beating a vol filter.
    fig, ax = plt.subplots(figsize=(0.66 * FIG_W, 4.3))
    ax.axhline(np.mean(base_false) * 100.0, color=MUTED, lw=1.1, ls="--", label=r"no filter (all shades)")
    ax.axhline(50.0, color=ZERO, lw=0.8, ls=":")
    ax.fill_between(x, lL, hL, color=ACCENT_DARK, alpha=0.15)
    ax.plot(x, mL, "-o", color=ACCENT_DARK, ms=4, lw=1.7, label=r"filter by $\Lambda$")
    ax.fill_between(x, lV, hV, color=WARN, alpha=0.12)
    ax.plot(x, mV, "-s", color=WARN, ms=3.5, lw=1.4, label=r"filter by $\sigma$ (control)")
    ax.set_xlabel(r"coverage: % of micro-price shades kept (most reliable first)")
    ax.set_ylabel(r"wrong-direction rate among kept shades (%)")
    ax.legend(loc="lower right"); despine(ax)

    out = HERE.parents[1] / "output" / "figures" / "qf_quote_filtration.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    finish(fig, out); print(f"[fig] wrote {out}")


if __name__ == "__main__":
    main()
