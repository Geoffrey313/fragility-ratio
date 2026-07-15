#!/usr/bin/env python3
"""
20_threshold_estimation.py  —  the laminar->turbulent question, settled by the RIGHT method: a dependence-robust
SMOOTH-vs-THRESHOLD falsification test (NOT a "find the critical Reynolds number" engine).

Question (per threshold-estimation-plan.md / rdd-theory-and-feasibility.md):
  Is the imbalance-signal-collapse relationship better described by a DISCRETE threshold (a regime switch at some
  Re=gamma), or by SMOOTH continuous erosion of reliability as liquidity stress rises?

Why a falsification test and not threshold discovery: the threshold/RDD asymptotics (Hansen 2000; Yu 2014/2015;
Porter-Yu 2015) that would license a precise per-asset Re_c with valid CIs assume i.i.d. data; our high-frequency
events are heavily serially dependent (overlapping forward windows, intraday clustering), the effect is in the
small-jump / binary-outcome regime where those estimators break down, and the observed curve looks smooth. So we
do the one thing that IS robust to dependence: compare nested models by blocked OUT-OF-SAMPLE log-loss.

Models (nested; the threshold model = the monotone-smooth trend PLUS a discrete jump):
  smooth : logit Pr(fail) = a0 + b*z                              (linear-in-z logit = a monotone smooth; the
                                                                    conservative, fair benchmark)
  thr1   : logit Pr(fail) = a0 + b*z + a1*1{z>g}                  (one estimated threshold g on top of the trend)
  thr2   : logit Pr(fail) = a0 + b*z + a1*1{z>g1} + a2*1{z>g2}    (two thresholds)
z = within-symbol standardized log(predictor) (train mean/std). gamma grids searched on TRAIN only (max train
log-likelihood); the smooth is nested in thr1/thr2, so "does adding a jump help?" is a clean falsification.

Outcome (as in 18/19):  fail_t = 1 if sign(imbalance_t) != sign(mid_{t+H}-mid_t)   (imbalance called wrong way).
Horse-race predictors:  Re, illiq (s/nu), spread, vol, depth.

Evaluation: strict chronological split (early sessions = fit, late = held-out). PRIMARY metric = OOS log-loss
(a proper scoring rule, sensitive to a genuine probability break); AUC secondary. CIs:
  - per-symbol path: symbol-clustered bootstrap of mean (thr - smooth) OOS log-loss.
  - pooled-with-FE path: percentile-rank within symbol (comparable across assets), symbol fixed effects, one
    common gamma; SESSION-block bootstrap of the pooled OOS log-loss delta.
A threshold is reported ONLY if it beats the smooth model OOS (delta log-loss < 0, CI excludes 0). Otherwise the
honest, strengthening result is "continuous reliability erosion, no discrete Re transition on QSE." gamma is
reported in z, percentile, and physical log-units, and flagged market-calibrated, not a universal Reynolds number.

Outputs: tables/20_threshold_{persymbol,summary,pooled,gamma}.csv
Run: python3 20_threshold_estimation.py
"""
from __future__ import annotations
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression

warnings.simplefilter("ignore")
HERE = Path(__file__).resolve().parent
WU, L, H = 10, 20, 20
TRAIN_FRAC = 0.60
N_BOOT = 1000
EPS = 1e-6                      # prob clip for log-loss
MIN_SIDE = 60                  # min events on each side of a candidate gamma (train)
GRID_Q = np.arange(0.15, 0.86, 0.05)     # candidate gamma quantiles (avoid sparse tails)
PREDICTORS = ["Re", "illiq", "spread", "vol", "depth"]
RNG = np.random.default_rng(0)


def parse_date(sess):
    mm, dd, yy = sess.split("-"); return (int(yy), int(mm), int(dd))


def session_frame(l1, sym, sess):
    df = l1.copy()
    mid = df["mid"].to_numpy(dtype=float)
    bid = df["bid"].to_numpy(dtype=float); ask = df["ask"].to_numpy(dtype=float)
    bsz = df["bid_sz"].to_numpy(dtype=float); asz = df["ask_sz"].to_numpy(dtype=float)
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
    out = pd.DataFrame({"symbol": sym, "session": sess, "Re": Re, "illiq": illiq, "spread": s,
                        "vol": stress, "depth": depth, "fail": fail})
    out = out[np.isfinite(out["fail"])].copy()
    for c in PREDICTORS:                                     # need positive values for log-transform
        out = out[np.isfinite(out[c]) & (out[c] > 0)]
    return out if len(out) else None


# ---- logistic + log-loss helpers ---------------------------------------------------------------------------
def fit_logit(Xtr, ytr):
    """Near-unpenalized logistic (large C); robust to separation via lbfgs."""
    clf = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
    clf.fit(Xtr, ytr)
    return clf


def logloss(clf, X, y):
    p = np.clip(clf.predict_proba(X)[:, 1], EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc(score, y):
    m = np.isfinite(score) & np.isfinite(y)
    sc = np.asarray(score)[m]; yy = np.asarray(y)[m].astype(int)
    n1 = int(yy.sum()); n0 = len(yy) - n1
    if n1 < 20 or n0 < 20:
        return np.nan
    r = pd.Series(sc).rank().to_numpy()
    return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def best_gamma1(z, y, grid):
    """One-threshold: choose gamma (in z-units) maximizing TRAIN log-likelihood of [z, 1{z>g}]."""
    best = (np.inf, None, None)
    for g in grid:
        if (z > g).sum() < MIN_SIDE or (z <= g).sum() < MIN_SIDE:
            continue
        X = np.column_stack([z, (z > g).astype(float)])
        clf = fit_logit(X, y)
        ll = logloss(clf, X, y)                              # train deviance (lower = better fit)
        if ll < best[0]:
            best = (ll, g, clf)
    return best[1], best[2]


def best_gamma2(z, y, grid):
    """Two-threshold: coarse grid over (g1<g2) maximizing TRAIN log-likelihood."""
    best = (np.inf, None)
    cand = [g for g in grid if (z > g).sum() >= MIN_SIDE and (z <= g).sum() >= MIN_SIDE]
    for i in range(len(cand)):
        for j in range(i + 1, len(cand)):
            g1, g2 = cand[i], cand[j]
            if (z > g2).sum() < MIN_SIDE or ((z > g1) & (z <= g2)).sum() < MIN_SIDE:
                continue
            X = np.column_stack([z, (z > g1).astype(float), (z > g2).astype(float)])
            clf = fit_logit(X, y)
            ll = logloss(clf, X, y)
            if ll < best[0]:
                best = (ll, (g1, g2))
    return best[1]


def boot_mean(vals, n=N_BOOT):
    v = np.asarray([a for a in vals if np.isfinite(a)])
    if len(v) < 3:
        return (np.nan, np.nan, np.nan, np.nan)
    bs = [RNG.choice(v, len(v), replace=True).mean() for _ in range(n)]
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(np.mean(v < 0))


# ---- main --------------------------------------------------------------------------------------------------
def main():
    cfg = yaml.safe_load(open(HERE / "config.yaml"))
    out_root = Path(cfg["data"]["out_dir"]); clean = out_root / "clean"
    files = {}
    for p in clean.glob("*/*_l1.parquet"):
        files[(p.name.replace("_l1.parquet", ""), p.parent.name)] = p
    sessions = sorted({s for _, s in files}, key=parse_date)
    n_tr = int(round(TRAIN_FRAC * len(sessions)))
    early = set(sessions[:n_tr]); late = set(sessions[n_tr:])
    print(f"[20] {len(sessions)} sessions -> train(early) {len(early)} ({sessions[0]}..{sessions[n_tr-1]}), "
          f"held-out(late) {len(late)} ({sessions[n_tr]}..{sessions[-1]})")

    frames = []
    for (sym, sess), p in files.items():
        try:
            f = session_frame(pd.read_parquet(p), sym, sess)
            if f is not None:
                frames.append(f)
        except Exception:
            continue
    df = pd.concat(frames, ignore_index=True)
    df["period"] = np.where(df["session"].isin(late), "late", "early")
    print(f"     {df['symbol'].nunique()} symbols, {len(df)} events; fail rate {df['fail'].mean():.3f}")

    # =========================================================================================================
    # PATH 1 — per-symbol: fit smooth/thr1/thr2 on early, evaluate OOS log-loss on late. delta = thr - smooth.
    # =========================================================================================================
    persym, gamma_rows = [], []
    for pcol in PREDICTORS:
        for sym, g in df.groupby("symbol"):
            tr = g[g.period == "early"]; te = g[g.period == "late"]
            if len(tr) < 800 or len(te) < 400 or tr["fail"].nunique() < 2 or te["fail"].nunique() < 2:
                continue
            mu, sd = np.log(tr[pcol]).mean(), np.log(tr[pcol]).std()
            if not np.isfinite(sd) or sd == 0:
                continue
            ztr = ((np.log(tr[pcol]) - mu) / sd).to_numpy()
            zte = ((np.log(te[pcol]) - mu) / sd).to_numpy()
            ytr = tr["fail"].to_numpy().astype(int); yte = te["fail"].to_numpy().astype(int)

            cl_s = fit_logit(ztr.reshape(-1, 1), ytr)
            ll_s = logloss(cl_s, zte.reshape(-1, 1), yte)

            g1, cl1 = best_gamma1(ztr, ytr, np.quantile(ztr, GRID_Q))
            if g1 is None:
                continue
            X1tr = np.column_stack([ztr, (ztr > g1).astype(float)])
            X1te = np.column_stack([zte, (zte > g1).astype(float)])
            cl1 = fit_logit(X1tr, ytr); ll1 = logloss(cl1, X1te, yte)

            gg = best_gamma2(ztr, ytr, np.quantile(ztr, GRID_Q))
            ll2 = np.nan
            if gg is not None:
                g2a, g2b = gg
                X2tr = np.column_stack([ztr, (ztr > g2a).astype(float), (ztr > g2b).astype(float)])
                X2te = np.column_stack([zte, (zte > g2a).astype(float), (zte > g2b).astype(float)])
                ll2 = logloss(fit_logit(X2tr, ytr), X2te, yte)

            persym.append({"predictor": pcol, "symbol": sym,
                           "ll_smooth": ll_s, "ll_thr1": ll1, "ll_thr2": ll2,
                           "d_thr1": ll1 - ll_s, "d_thr2": ll2 - ll_s,
                           "auc_smooth": auc(cl_s.predict_proba(zte.reshape(-1, 1))[:, 1], yte),
                           "auc_thr1": auc(cl1.predict_proba(X1te)[:, 1], yte)})
            # report gamma in z, train-percentile, and physical log-units
            gamma_rows.append({"predictor": pcol, "symbol": sym, "gamma_z": g1,
                               "gamma_pct": float((ztr <= g1).mean()),
                               "gamma_log": mu + g1 * sd, "improves_oos": (ll1 - ll_s) < 0})
    P = pd.DataFrame(persym)
    G = pd.DataFrame(gamma_rows)
    P.to_csv(out_root / "tables" / "20_threshold_persymbol.csv", index=False)
    G.to_csv(out_root / "tables" / "20_threshold_gamma.csv", index=False)

    sum_rows = []
    for pcol in PREDICTORS:
        sub = P[P.predictor == pcol]
        if not len(sub):
            continue
        m1, lo1, hi1, f1 = boot_mean(sub["d_thr1"].to_numpy())
        m2, lo2, hi2, f2 = boot_mean(sub["d_thr2"].to_numpy())
        sum_rows.append({"predictor": pcol, "n_sym": len(sub),
                         "d_thr1_ll": m1, "ci_lo1": lo1, "ci_hi1": hi1, "frac_thr1_better": f1,
                         "d_thr2_ll": m2, "ci_lo2": lo2, "ci_hi2": hi2, "frac_thr2_better": f2})
    S = pd.DataFrame(sum_rows)
    S.to_csv(out_root / "tables" / "20_threshold_summary.csv", index=False)

    # =========================================================================================================
    # PATH 2 — pooled with symbol FE, percentile units (pools power for ONE common operational gamma).
    #   percentile-rank computed from TRAIN per symbol, applied to LATE via train empirical CDF (no lookahead).
    #   session-block bootstrap of the pooled OOS log-loss delta.
    # =========================================================================================================
    pooled_rows = []
    syms = sorted(df["symbol"].unique())
    sym_idx = {s: i for i, s in enumerate(syms)}

    def fe_design(frame, pcol, train_cdf, extra=None):
        D = np.zeros((len(frame), len(syms)))
        D[np.arange(len(frame)), frame["symbol"].map(sym_idx).to_numpy()] = 1.0
        pct = np.array([np.interp(np.log(v), train_cdf[s][0], train_cdf[s][1])
                        for v, s in zip(frame[pcol].to_numpy(), frame["symbol"])])
        cols = [D, pct.reshape(-1, 1)]
        if extra is not None:
            cols.append(extra(pct))
        return np.column_stack(cols), pct

    for pcol in PREDICTORS:
        tr = df[df.period == "early"]; te = df[df.period == "late"]
        # train empirical CDF per symbol (sorted log values -> uniform ranks) for percentile mapping
        train_cdf = {}
        for s in syms:
            v = np.sort(np.log(tr[tr.symbol == s][pcol].to_numpy()))
            if len(v) < 50:
                v = np.sort(np.log(df[df.symbol == s][pcol].to_numpy()))
            train_cdf[s] = (v, np.linspace(0, 1, len(v)))
        ytr = tr["fail"].to_numpy().astype(int); yte = te["fail"].to_numpy().astype(int)

        Xs_tr, ptr = fe_design(tr, pcol, train_cdf)
        Xs_te, pte = fe_design(te, pcol, train_cdf)
        cl_s = fit_logit(Xs_tr, ytr); ll_s = logloss(cl_s, Xs_te, yte)

        # common gamma in percentile units, grid search on train
        best = (np.inf, None)
        for g in GRID_Q:
            if (ptr > g).sum() < MIN_SIDE or (ptr <= g).sum() < MIN_SIDE:
                continue
            Xg = np.column_stack([Xs_tr, (ptr > g).astype(float)])
            ll = logloss(fit_logit(Xg, ytr), Xg, ytr)
            if ll < best[0]:
                best = (ll, g)
        gstar = best[1]
        if gstar is None:
            continue
        X1_tr = np.column_stack([Xs_tr, (ptr > gstar).astype(float)])
        X1_te = np.column_stack([Xs_te, (pte > gstar).astype(float)])
        cl1 = fit_logit(X1_tr, ytr); ll1 = logloss(cl1, X1_te, yte)

        # session-block bootstrap of the pooled OOS log-loss delta (resample held-out sessions)
        te_sess = sorted(te["session"].unique())
        p_s_te = np.clip(cl_s.predict_proba(Xs_te)[:, 1], EPS, 1 - EPS)
        p_1_te = np.clip(cl1.predict_proba(X1_te)[:, 1], EPS, 1 - EPS)
        loss_s = -(yte * np.log(p_s_te) + (1 - yte) * np.log(1 - p_s_te))
        loss_1 = -(yte * np.log(p_1_te) + (1 - yte) * np.log(1 - p_1_te))
        te_period = te["session"].to_numpy()
        per_sess_delta = {ss: float((loss_1 - loss_s)[te_period == ss].mean()) for ss in te_sess}
        sess_arr = np.array([per_sess_delta[ss] for ss in te_sess])
        bs = [RNG.choice(sess_arr, len(sess_arr), replace=True).mean() for _ in range(N_BOOT)]
        pooled_rows.append({"predictor": pcol, "gamma_pct": gstar,
                            "ll_smooth": ll_s, "ll_thr1": ll1, "d_thr1_ll": ll1 - ll_s,
                            "sess_lo": float(np.percentile(bs, 2.5)),
                            "sess_hi": float(np.percentile(bs, 97.5)),
                            "frac_sess_better": float((sess_arr < 0).mean()),
                            "auc_smooth": auc(p_s_te, yte), "auc_thr1": auc(p_1_te, yte)})
    PL = pd.DataFrame(pooled_rows)
    PL.to_csv(out_root / "tables" / "20_threshold_pooled.csv", index=False)

    # ---- report --------------------------------------------------------------------------------------------
    print("\nPATH 1 — per-symbol OOS log-loss: threshold MINUS monotone-smooth (negative = threshold helps):")
    print(S[["predictor", "n_sym", "d_thr1_ll", "ci_lo1", "ci_hi1", "frac_thr1_better",
             "d_thr2_ll", "ci_lo2", "ci_hi2"]].round(4).to_string(index=False))
    print("\nPATH 2 — pooled w/ symbol FE, common gamma (percentile), session-block CI on OOS delta log-loss:")
    print(PL[["predictor", "gamma_pct", "d_thr1_ll", "sess_lo", "sess_hi", "frac_sess_better",
              "auc_smooth", "auc_thr1"]].round(4).to_string(index=False))

    def verdict(row1, rowp):
        wins_sym = (row1["ci_hi1"] < 0)
        wins_pool = (rowp["sess_hi"] < 0) if rowp is not None else False
        if wins_sym and wins_pool:
            return "THRESHOLD beats smooth OOS (both paths) -> report indicative gamma (caveated)"
        if wins_sym or wins_pool:
            return "threshold helps in ONE path only -> weak/mixed; lean continuous"
        return "smooth >= threshold OOS -> CONTINUOUS reliability erosion, no discrete transition"

    print("\nVERDICT per predictor (laminar->turbulent falsification):")
    for pcol in PREDICTORS:
        r1 = S[S.predictor == pcol]
        rp = PL[PL.predictor == pcol]
        if not len(r1):
            continue
        r1 = r1.iloc[0]; rp = rp.iloc[0] if len(rp) else None
        print(f"  {pcol:7s}: per-symbol d_ll={r1['d_thr1_ll']:+.4f} [{r1['ci_lo1']:+.4f},{r1['ci_hi1']:+.4f}], "
              f"pooled d_ll={(rp['d_thr1_ll'] if rp is not None else float('nan')):+.4f} "
              f"[{(rp['sess_lo'] if rp is not None else float('nan')):+.4f},"
              f"{(rp['sess_hi'] if rp is not None else float('nan')):+.4f}] -> {verdict(r1, rp)}")
    print("\nNote: gamma reported in z / train-percentile / physical log-units in 20_threshold_gamma.csv; "
          "thresholds are market-calibrated, NOT a universal Reynolds number. i.i.d.-based NPI CIs are NOT "
          "used (invalid under our serial dependence); inference is via dependence-robust block bootstrap.")


if __name__ == "__main__":
    main()
