#!/usr/bin/env python3
"""
re_vs_lambda_incremental.py — does Re add anything OUT OF SAMPLE once Lambda is known?
(Paper 2 referee item P2: decide whether Re is headline or a supporting physics analogy.)

Re = U * Lambda exactly (Re = U s / depth, Lambda = s / depth; U = local speed / realized vol).
So "Re over Lambda" is precisely "does modulating Lambda by the speed factor U help predict the
imbalance-signal collapse out of sample?" Two complementary, strict-OOS tests (early 60% train,
late 40% held out; symbol-clustered):

(A) Nested logistic, per symbol: fit on train  fail ~ Lambda,  fail ~ Re,  fail ~ Lambda + Re;
    score OOS AUC + log-loss on late. Report incremental
        dAUC(Lambda+Re  -  Lambda)   = does Re add over Lambda?
        dAUC(Lambda+Re  -  Re)       = does Lambda add over Re?  (symmetry check)

(B) Within-stratum discrimination (nonparametric, no model): Lambda deciles (edges from train);
    within each late Lambda-decile, AUC(Re -> fail). If ~0.5, Re carries no information beyond
    Lambda. Symmetric: within Re-deciles, AUC(Lambda -> fail).

Outputs: output/tables/re_vs_lambda_incremental.csv
Run: python3 re_vs_lambda_incremental.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
WU, L, H = 10, 20, 20
TRAIN_FRAC = 0.60
NB = 10
EPS = 1e-3
N_BOOT = 1000
RNG = np.random.default_rng(0)


def parse_date(sess):
    mm, dd, yy = sess.split("-"); return (int(yy), int(mm), int(dd))


def session_frame(l1, sym, sess):
    to_f = lambda c: pd.to_numeric(l1[c], errors="coerce").to_numpy(dtype=float)
    mid, bid, ask = to_f("mid"), to_f("bid"), to_f("ask")
    bsz, asz = to_f("bid_sz"), to_f("ask_sz")
    if (np.isfinite(mid) & (mid > 0) & np.isfinite(bsz) & np.isfinite(asz)).sum() < 200:
        return None
    x = np.log(np.where(mid > 0, mid, np.nan))
    dx = np.diff(x, prepend=x[0])
    U = pd.Series(dx).pow(2).rolling(WU, min_periods=max(3, WU // 2)).mean().pow(0.5).to_numpy()
    s = np.divide(ask - bid, mid, out=np.full_like(mid, np.nan), where=mid > 0)
    depth = bsz + asz
    Lam = np.divide(s, depth, out=np.full_like(s, np.nan), where=depth > 0)
    Re = U * Lam
    imb = np.divide(bsz - asz, bsz + asz, out=np.full_like(bsz, np.nan), where=(bsz + asz) > 0)
    midfwd = pd.Series(mid).shift(-H).to_numpy()
    moved = np.isfinite(imb) & np.isfinite(midfwd) & (midfwd != mid)
    fail = np.where(moved, (np.sign(imb) != np.sign(midfwd - mid)).astype(float), np.nan)
    out = pd.DataFrame({"symbol": sym, "session": sess, "Re": Re, "Lam": Lam, "fail": fail})
    out = out[np.isfinite(out["Re"]) & np.isfinite(out["Lam"]) & np.isfinite(out["fail"])].copy()
    return out if len(out) else None


def auc(score, y):
    m = np.isfinite(score) & np.isfinite(y)
    sc = np.asarray(score)[m]; yy = np.asarray(y)[m].astype(int)
    n1 = int(yy.sum()); n0 = len(yy) - n1
    if n1 < 20 or n0 < 20:
        return np.nan
    r = pd.Series(sc).rank().to_numpy()
    return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def logloss(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def clustered(vals):
    v = np.asarray([a for a in vals if np.isfinite(a)])
    if len(v) < 3:
        return np.nan, np.nan, np.nan, 0
    bs = [RNG.choice(v, len(v), replace=True).mean() for _ in range(N_BOOT)]
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(v)


def fit_predict(tr, te, cols):
    Xtr = tr[cols].to_numpy(float); Xte = te[cols].to_numpy(float)
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(max_iter=200).fit(sc.transform(Xtr), tr["fail"].to_numpy(int))
    return m.predict_proba(sc.transform(Xte))[:, 1]


def main():
    cfg = yaml.safe_load(open(HERE / "config.yaml"))
    clean = Path(cfg["data"]["out_dir"]) / "clean"
    tab = HERE / "output" / "tables"; tab.mkdir(parents=True, exist_ok=True)
    files = {}
    for p in clean.glob("*/*_l1.parquet"):
        files[(p.name.replace("_l1.parquet", ""), p.parent.name)] = p
    sessions = sorted({s for _, s in files}, key=parse_date)
    n_tr = int(round(TRAIN_FRAC * len(sessions)))
    late = set(sessions[n_tr:])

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
    print(f"[P2] {len(sessions)} sessions -> held-out {len(late)}; pooled {len(df):,} events, "
          f"{df['symbol'].nunique()} instruments")

    # ---- (A) per-symbol nested logistic, OOS on late ----
    dA_re_over_lam, dA_lam_over_re, auc_L, auc_R, auc_LR = [], [], [], [], []
    for sym, g in df.groupby("symbol"):
        tr = g[~g.late]; te = g[g.late]
        if len(tr) < 500 or len(te) < 500 or tr["fail"].nunique() < 2:
            continue
        y = te["fail"].to_numpy(float)
        pL = fit_predict(tr, te, ["Lam"]); pR = fit_predict(tr, te, ["Re"]); pLR = fit_predict(tr, te, ["Lam", "Re"])
        aL, aR, aLR = auc(pL, y), auc(pR, y), auc(pLR, y)
        auc_L.append(aL); auc_R.append(aR); auc_LR.append(aLR)
        dA_re_over_lam.append(aLR - aL)
        dA_lam_over_re.append(aLR - aR)

    # ---- (B) within-stratum discrimination (pooled late, train-defined deciles) ----
    tr_all = df[~df.late]; te_all = df[df.late]
    def within(strat_col, test_col):
        edges = np.unique(np.nanquantile(tr_all[strat_col], np.linspace(0, 1, NB + 1)))
        b = np.clip(np.digitize(te_all[strat_col].to_numpy(float), edges[1:-1]), 0, len(edges) - 2)
        aucs, wts = [], []
        for k in range(len(edges) - 1):
            sub = te_all[b == k]
            a = auc(sub[test_col], sub["fail"])
            if np.isfinite(a):
                aucs.append(a); wts.append(len(sub))
        wts = np.array(wts, float)
        return float(np.average(aucs, weights=wts)) if aucs else np.nan
    re_within_lam = within("Lam", "Re")     # does Re discriminate WITHIN Lambda strata?
    lam_within_re = within("Re", "Lam")     # does Lambda discriminate WITHIN Re strata?

    # ---- summarize ----
    mL, lL, hL, n = clustered(auc_L)
    mR, *_ = clustered(auc_R)
    mLR, *_ = clustered(auc_LR)
    d1, d1lo, d1hi, _ = clustered(dA_re_over_lam)
    d2, d2lo, d2hi, _ = clustered(dA_lam_over_re)
    rows = [
        {"quantity": "OOS AUC(Lambda)", "value": mL, "lo": lL, "hi": hL, "n_sym": n},
        {"quantity": "OOS AUC(Re)", "value": mR, "lo": np.nan, "hi": np.nan, "n_sym": n},
        {"quantity": "OOS AUC(Lambda+Re)", "value": mLR, "lo": np.nan, "hi": np.nan, "n_sym": n},
        {"quantity": "dAUC Re over Lambda", "value": d1, "lo": d1lo, "hi": d1hi, "n_sym": n},
        {"quantity": "dAUC Lambda over Re", "value": d2, "lo": d2lo, "hi": d2hi, "n_sym": n},
        {"quantity": "within-Lambda AUC(Re)", "value": re_within_lam, "lo": np.nan, "hi": np.nan, "n_sym": n},
        {"quantity": "within-Re AUC(Lambda)", "value": lam_within_re, "lo": np.nan, "hi": np.nan, "n_sym": n},
    ]
    pd.DataFrame(rows).to_csv(tab / "re_vs_lambda_incremental.csv", index=False)

    print("\n(A) Per-symbol nested logistic, strict OOS on late (symbol-clustered):")
    print(f"  OOS AUC:  Lambda = {mL:.4f} [{lL:.4f},{hL:.4f}]   Re = {mR:.4f}   Lambda+Re = {mLR:.4f}")
    print(f"  dAUC(Re over Lambda) = {d1:+.4f} [{d1lo:+.4f},{d1hi:+.4f}]  "
          f"({'Re ADDS over Lambda' if d1lo > 0 else 'Re adds nothing beyond Lambda'})")
    print(f"  dAUC(Lambda over Re) = {d2:+.4f} [{d2lo:+.4f},{d2hi:+.4f}]  "
          f"({'Lambda ADDS over Re' if d2lo > 0 else 'Lambda adds nothing beyond Re'})")
    print("\n(B) Within-stratum discrimination (pooled late; train-defined deciles):")
    print(f"  AUC(Re -> fail) WITHIN Lambda deciles     = {re_within_lam:.4f}  "
          f"({'~chance -> Re redundant with Lambda' if abs(re_within_lam-0.5) < 0.01 else 'some residual Re signal'})")
    print(f"  AUC(Lambda -> fail) WITHIN Re deciles     = {lam_within_re:.4f}")

    print("\nVERDICT:")
    lead = ("Re adds real OOS signal over Lambda -> Re can stay central"
            if d1lo > 0 and (d1 >= 0.005) else
            "Re adds ~nothing OOS once Lambda is known -> LEAD WITH LAMBDA; keep Re as the "
            "physics-motivated composite/analogy (Re = U*Lambda)")
    print(f"  {lead}.")
    print(f"  (Re-over-Lambda dAUC {d1:+.4f}; within-Lambda Re AUC {re_within_lam:.3f}.)")


if __name__ == "__main__":
    main()
