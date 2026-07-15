#!/usr/bin/env python3
"""
benchmark_horserace.py — the full benchmark + decision-gating table (Paper 2 referee item P5).

Ties P3 (VPIN), P4 (gating) and the collapse horse-race (18/19) into ONE two-block table so the
paper can say: the fragility index is *not VPIN*, *not just volatility*, and *useful for
abstention decisions* — and a flexible model does not materially beat the simple book-side ratio.

Strict temporal hold-out (early 60% sessions = train, late 40% = test), symbol-clustered.

BLOCK 1 — collapse-prediction AUC (predict fail_t = imbalance wrong-footed):
  univariate: VPIN, vol, spread s, depth, Lambda=s/depth, Re, |OFI|, |I|
    (each oriented on TRAIN so higher = more collapse-prone; no test lookahead)
  multivariate OOS: logistic and HistGBM on all features (pooled), OOS AUC + log-loss
    -> ceiling check: does a flexible model beat the single best interpretable index?

BLOCK 2 — decision gating at fixed coverage (acted directional accuracy; abstain worst events):
  gates: random, vol, Lambda, Re, logistic, GBM  at coverage in {30%, 50%, 70%}
    -> does the simple index capture most of the achievable selective-action value?

Features per event reuse 19_collapse_oos (Re, vol, s, depth, illiq, imb, fail), plus trades:
  OFI = trailing signed order-flow over WIN_S s (as 08); VPIN = trailing K-trade toxicity (vpin_benchmark).

Outputs: output/tables/benchmark_block1_auc.csv, benchmark_block2_gating.csv
Run: python3 benchmark_horserace.py
"""
from __future__ import annotations
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier

HERE = Path(__file__).resolve().parent
WU, L, H = 10, 20, 20
TRAIN_FRAC = 0.60
WIN_S = 180.0                  # OFI trailing window (seconds), matches 08
K_VPIN = 50
N_BOOT = 1000
RNG = np.random.default_rng(0)
COV = [0.30, 0.50, 0.70]
FEATURES = ["VPIN", "vol", "spread", "depth", "Lambda", "Re", "absOFI", "absI"]
MODEL_FEATS = ["spread", "depth", "Lambda", "absI", "Re", "vol", "OFI", "VPIN"]  # signed OFI for models

spec = importlib.util.spec_from_file_location("vb", HERE / "vpin_benchmark.py")
vb = importlib.util.module_from_spec(spec); spec.loader.exec_module(vb)


def parse_date(sess):
    mm, dd, yy = sess.split("-"); return (int(yy), int(mm), int(dd))


def ofi_series(trades, l1_tt, win_s=WIN_S):
    """Trailing signed order-flow (level) over win_s seconds, aligned to each L1 timestamp."""
    n = len(l1_tt)
    if trades is None or trades.empty:
        return np.zeros(n)
    tr = trades.copy()
    agg = tr["aggressor"].astype(str)
    sign = np.where(agg == "B", 1.0, np.where(agg == "S", -1.0, 0.0))
    q = pd.to_numeric(tr["qty"], errors="coerce").fillna(0.0).to_numpy()
    tr = tr.assign(signed=sign * q, tt=vb.full_ts(tr))
    tr = tr[sign != 0].sort_values("tt")
    if tr.empty:
        return np.zeros(n)
    tr["cum"] = tr["signed"].cumsum()
    cum = tr[["tt", "cum"]].reset_index(drop=True)
    now = pd.DataFrame({"t": pd.to_datetime(l1_tt)}).reset_index().sort_values("t")
    m_now = pd.merge_asof(now, cum, left_on="t", right_on="tt", direction="backward")
    now2 = now.copy(); now2["t"] = now2["t"] - pd.Timedelta(seconds=win_s)
    m_lag = pd.merge_asof(now2.sort_values("t"), cum, left_on="t", right_on="tt", direction="backward")
    ofi = (m_now.set_index("index")["cum"].fillna(0.0) - m_lag.set_index("index")["cum"].fillna(0.0))
    return ofi.sort_index().to_numpy()


def session_frame(l1_path, trades_path, sym, sess):
    df = pd.read_parquet(l1_path)
    mid = df["mid"].to_numpy(float)
    bid = df["bid"].to_numpy(float); ask = df["ask"].to_numpy(float)
    bsz = df["bid_sz"].to_numpy(float); asz = df["ask_sz"].to_numpy(float)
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
    fail = np.where(moved, (np.sign(imb) != np.sign(midfwd - mid)).astype(float), np.nan)
    trades = pd.read_parquet(trades_path) if Path(trades_path).exists() else None
    ofi = ofi_series(trades, vb.full_ts(df))
    vpin = vb.vpin_series(trades, vb.full_ts(df), K_VPIN)
    out = pd.DataFrame({"symbol": sym, "session": sess, "Re": Re, "vol": stress,
                        "spread": s, "depth": depth, "Lambda": illiq,
                        "absI": np.abs(imb), "OFI": ofi, "absOFI": np.abs(ofi),
                        "VPIN": vpin, "fail": fail})
    need = ["Re", "vol", "spread", "depth", "Lambda", "absI", "OFI", "absOFI", "VPIN", "fail"]
    out = out[np.all([np.isfinite(out[c]) for c in need], axis=0)].copy()
    return out if len(out) else None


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
    tab = HERE / "output" / "tables"; tab.mkdir(parents=True, exist_ok=True)
    files = {}
    for p in clean.glob("*/*_l1.parquet"):
        files[(p.name.replace("_l1.parquet", ""), p.parent.name)] = p
    sessions = sorted({s for _, s in files}, key=parse_date)
    n_tr = int(round(TRAIN_FRAC * len(sessions)))
    late = set(sessions[n_tr:])
    print(f"[bench] {len(sessions)} sessions -> train {n_tr}, held-out {len(late)}")

    frames = []
    for (sym, sess), p in files.items():
        tp = p.parent / f"{sym}_trades.parquet"
        try:
            f = session_frame(p, tp, sym, sess)
        except Exception as e:
            print(f"  [skip] {sym} {sess}: {e}"); continue
        if f is not None:
            frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df["late"] = df["session"].isin(late)
    tr_all = df[~df.late]; te_all = df[df.late]
    print(f"[bench] pooled {len(df):,} events ({len(tr_all):,} train / {len(te_all):,} test), "
          f"{df['symbol'].nunique()} instruments")

    # ---- train-learned orientation for univariate discrimination (no test lookahead) ----
    orient = {}
    for feat in FEATURES:
        a = auc(tr_all[feat].to_numpy(float), tr_all["fail"].to_numpy(float))
        orient[feat] = 1.0 if (np.isfinite(a) and a >= 0.5) else -1.0

    # ---- pooled multivariate models: fit on train, predict p(fail) on test ----
    Xtr = tr_all[MODEL_FEATS].to_numpy(float); ytr = tr_all["fail"].to_numpy(int)
    Xte = te_all[MODEL_FEATS].to_numpy(float)
    scaler = StandardScaler().fit(Xtr)
    logit = LogisticRegression(max_iter=200, C=1.0).fit(scaler.transform(Xtr), ytr)
    gbm = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05,
                                         l2_regularization=1.0, random_state=0).fit(Xtr, ytr)
    p_logit = logit.predict_proba(scaler.transform(Xte))[:, 1]
    p_gbm = gbm.predict_proba(Xte)[:, 1]
    te = te_all.copy()
    te["p_logit"] = p_logit; te["p_gbm"] = p_gbm

    # ---- BLOCK 1: per-symbol AUC on late (univariate oriented + models) ----
    b1 = {f: [] for f in FEATURES}; b1["logit"] = []; b1["gbm"] = []
    for sym, g in te.groupby("symbol"):
        if len(g) < 500:
            continue
        for feat in FEATURES:
            b1[feat].append(auc(orient[feat] * g[feat].to_numpy(float), g["fail"].to_numpy(float)))
        b1["logit"].append(auc(g["p_logit"].to_numpy(float), g["fail"].to_numpy(float)))
        b1["gbm"].append(auc(g["p_gbm"].to_numpy(float), g["fail"].to_numpy(float)))
    rows1 = []
    for name in FEATURES + ["logit", "gbm"]:
        m, lo, hi = clustered(b1[name])
        rows1.append({"predictor": name, "auc": m, "lo": lo, "hi": hi, "n_sym": len(b1[name])})
    B1 = pd.DataFrame(rows1).sort_values("auc", ascending=False)
    B1.to_csv(tab / "benchmark_block1_auc.csv", index=False)

    # ---- BLOCK 2: gating at fixed coverage (acted directional accuracy) ----
    # gate score: higher = more collapse-prone => abstain first. correct = 1 - fail.
    gates = {"random": None, "vol": ("vol", orient["vol"]), "Lambda": ("Lambda", orient["Lambda"]),
             "Re": ("Re", orient["Re"]), "logit": ("p_logit", 1.0), "gbm": ("p_gbm", 1.0)}
    per = {gk: {c: [] for c in COV} for gk in gates}
    base_rate = []
    for sym, g in te.groupby("symbol"):
        if len(g) < 500:
            continue
        correct = 1.0 - g["fail"].to_numpy(float)
        base_rate.append(correct.mean())
        for gk, spec_ in gates.items():
            if spec_ is None:
                order = RNG.permutation(len(g))              # keep a random subset
            else:
                col, sgn = spec_
                order = np.argsort(sgn * g[col].to_numpy(float))  # ascending risk: keep least collapse-prone
            ck = correct[order]
            for c in COV:
                k = max(1, int(round(c * len(ck))))
                per[gk][c].append(float(np.mean(ck[:k])))
    rows2 = []
    for gk in gates:
        for c in COV:
            m, lo, hi = clustered(per[gk][c])
            rows2.append({"gate": gk, "coverage": c, "acc": m, "lo": lo, "hi": hi})
    B2 = pd.DataFrame(rows2)
    B2.to_csv(tab / "benchmark_block2_gating.csv", index=False)

    # ---- report ----
    br = float(np.mean(base_rate))
    print("\nBLOCK 1 — collapse-prediction AUC (held-out, symbol-clustered, oriented on train):")
    for _, r in B1.iterrows():
        print(f"  {r['predictor']:8s} {r['auc']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}]")
    print(f"\nBLOCK 2 — acted directional accuracy by gate (full-coverage base = {br:.4f}):")
    print(f"  {'gate':8s} " + "  ".join(f"cov{int(c*100)}" for c in COV))
    for gk in gates:
        cells = "  ".join(f"{B2[(B2.gate==gk)&(B2.coverage==c)].iloc[0]['acc']:.4f}" for c in COV)
        print(f"  {gk:8s} {cells}")

    best_uni = B1[~B1.predictor.isin(['logit', 'gbm'])].iloc[0]
    gbm_auc = B1[B1.predictor == 'gbm'].iloc[0]; log_auc = B1[B1.predictor == 'logit'].iloc[0]
    print("\nVERDICT:")
    print(f"  Best single interpretable predictor: {best_uni['predictor']} "
          f"AUC={best_uni['auc']:.4f}. Logistic={log_auc['auc']:.4f}, GBM={gbm_auc['auc']:.4f} "
          f"-> flexible models {'add little over' if gbm_auc['auc'] - best_uni['auc'] < 0.01 else 'beat'} "
          f"the simple index (Δ={gbm_auc['auc']-best_uni['auc']:+.4f}).")
    reg = B2[(B2.gate == 'Re') & (B2.coverage == 0.30)].iloc[0]
    gbg = B2[(B2.gate == 'gbm') & (B2.coverage == 0.30)].iloc[0]
    vog = B2[(B2.gate == 'vol') & (B2.coverage == 0.30)].iloc[0]
    print(f"  Gating @30% cov: Re={reg['acc']:.4f} vs vol={vog['acc']:.4f} vs GBM-ceiling={gbg['acc']:.4f} "
          f"(base {br:.4f}). Simple Re-gate captures {'most of' if reg['acc'] >= gbg['acc'] - 0.01 else 'part of'} "
          f"the flexible-model ceiling.")


if __name__ == "__main__":
    main()
