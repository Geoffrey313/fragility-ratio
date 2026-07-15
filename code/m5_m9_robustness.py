#!/usr/bin/env python3
"""
m5_m9_robustness.py — M5 (horizon robustness) + M9 (selection control) for the applied headline.

M5: sweep the collapse-prediction advantage AUC(Lambda)-AUC(vol) and AUC(Re)-AUC(vol) over the
    forecast horizon H (events), on QSE. Show a plateau rather than a single fragile point.
M9: fail_t is defined only on events where the price moves; Lambda/depth correlate with move
    frequency, so the advantage could be a selection artefact. Re-check the ordering WITHIN
    trailing-move-rate terciles: if Lambda still beats vol in each stratum, it is not the artefact.

Held-out (late 40% of sessions), symbol-clustered. Reuses benchmark_horserace (auc, clustered,
parse_date, TRAIN_FRAC). Reproducible; mutates nothing. Run: python3 m5_m9_robustness.py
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
TRAIN_FRAC = bh.TRAIN_FRAC
HORIZONS = [5, 10, 20, 40, 60]
L_MOVE = 50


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
    U = pd.Series(dx).pow(2).rolling(10, min_periods=5).mean().pow(0.5).to_numpy()
    Re = U * Lam
    vol = pd.Series(dx).rolling(20, min_periods=10).std().to_numpy()
    imb = np.divide(bsz - asz, bsz + asz, out=np.full_like(bsz, np.nan), where=(bsz + asz) > 0)
    d = {"symbol": sym, "session": sess, "Lambda": Lam, "Re": Re, "vol": vol, "imb": imb}
    for Hh in HORIZONS:
        midfwd = pd.Series(mid).shift(-Hh).to_numpy()
        moved = np.isfinite(imb) & np.isfinite(midfwd) & (midfwd != mid)
        d[f"fail{Hh}"] = np.where(moved, (np.sign(imb) != np.sign(midfwd - mid)).astype(float), np.nan)
    d["moverate"] = pd.Series((dx != 0).astype(float)).rolling(L_MOVE, min_periods=10).mean().to_numpy()
    return pd.DataFrame(d)


def adv(te, feat, failcol, orient):
    """Per-symbol AUC(feat)-AUC(vol) at failcol, clustered."""
    diffs = []
    for _, g in te.groupby("symbol"):
        if np.isfinite(g[failcol]).sum() < 500:
            continue
        af = bh.auc(orient[feat] * g[feat].to_numpy(float), g[failcol].to_numpy(float))
        av = bh.auc(orient["vol"] * g["vol"].to_numpy(float), g[failcol].to_numpy(float))
        if np.isfinite(af) and np.isfinite(av):
            diffs.append(af - av)
    return bh.clustered(diffs)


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
    tr, te = df[~df["session"].isin(late)], df[df["session"].isin(late)]
    orient = {}
    for c in ["Lambda", "Re", "vol"]:
        a = bh.auc(tr[c].to_numpy(float), tr["fail20"].to_numpy(float))
        orient[c] = 1.0 if (np.isfinite(a) and a >= 0.5) else -1.0

    print("M5 — horizon sweep of AUC(index) - AUC(vol) at the imbalance-failure event (held-out):")
    print(f"  {'H':>4}  {'Lambda - vol':>22}  {'Re - vol':>22}")
    m5 = {k: [] for k in ("H", "Lm", "Llo", "Lhi", "Rm", "Rlo", "Rhi")}
    for Hh in HORIZONS:
        mL, loL, hiL = adv(te, "Lambda", f"fail{Hh}", orient)
        mR, loR, hiR = adv(te, "Re", f"fail{Hh}", orient)
        for k, v in zip(("H", "Lm", "Llo", "Lhi", "Rm", "Rlo", "Rhi"), (Hh, mL, loL, hiL, mR, loR, hiR)):
            m5[k].append(v)
        print(f"  {Hh:>4}  {f'{mL:+.3f} [{loL:+.3f},{hiL:+.3f}]':>22}  {f'{mR:+.3f} [{loR:+.3f},{hiR:+.3f}]':>22}")

    print("\nM9 — AUC(Lambda) - AUC(vol) at H=20 WITHIN trailing-move-rate terciles (selection control):")
    q1, q2 = te["moverate"].quantile([1/3, 2/3])
    te = te.assign(mvt=np.where(te["moverate"] <= q1, "low", np.where(te["moverate"] <= q2, "mid", "high")))
    print(f"  {'move-rate stratum':>18}  {'Lambda - vol':>22}")
    m9 = {k: [] for k in ("lab", "m", "lo", "hi")}
    for lab in ["low", "mid", "high"]:
        m, lo, hi = adv(te[te.mvt == lab], "Lambda", "fail20", orient)
        for k, v in zip(("lab", "m", "lo", "hi"), (lab, m, lo, hi)):
            m9[k].append(v)
        print(f"  {lab:>18}  {f'{m:+.3f} [{lo:+.3f},{hi:+.3f}]':>22}")

    outdir = HERE / "output" / "tables"
    outdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "H": m5["H"],
        "lambda_minus_vol_auc": m5["Lm"],
        "lambda_minus_vol_lo": m5["Llo"],
        "lambda_minus_vol_hi": m5["Lhi"],
        "re_minus_vol_auc": m5["Rm"],
        "re_minus_vol_lo": m5["Rlo"],
        "re_minus_vol_hi": m5["Rhi"],
    }).to_csv(outdir / "m5_horizon_sweep.csv", index=False)
    pd.DataFrame({
        "move_rate_stratum": m9["lab"],
        "lambda_minus_vol_auc": m9["m"],
        "lambda_minus_vol_lo": m9["lo"],
        "lambda_minus_vol_hi": m9["hi"],
    }).to_csv(outdir / "m9_move_rate_terciles.csv", index=False)
    print(f"\n[csv] wrote {outdir / 'm5_horizon_sweep.csv'}")
    print(f"[csv] wrote {outdir / 'm9_move_rate_terciles.csv'}")
    make_fig(m5, m9)


def make_fig(m5, m9):
    from plot_style import setup_mpl, despine, finish, ACCENT_DARK, WARN, POS, ZERO, FIG_W
    plt = setup_mpl()
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(FIG_W, 4.2), gridspec_kw={"width_ratios": [1.7, 1]})
    H = np.array(m5["H"])
    axA.axhline(0, color=ZERO, lw=0.8, ls=":")
    axA.plot(H, m5["Lm"], "-o", color=ACCENT_DARK, label=r"$\mathrm{AUC}(\Lambda)-\mathrm{AUC}(\mathrm{vol})$")
    axA.fill_between(H, m5["Llo"], m5["Lhi"], color=ACCENT_DARK, alpha=0.15)
    axA.plot(H, m5["Rm"], "-^", color=WARN, label=r"$\mathrm{AUC}(\Re)-\mathrm{AUC}(\mathrm{vol})$")
    axA.fill_between(H, m5["Rlo"], m5["Rhi"], color=WARN, alpha=0.12)
    axA.set_xlabel(r"forecast horizon $H$ (events)")
    axA.set_ylabel(r"$\mathrm{AUC}(\cdot)-\mathrm{AUC}(\mathrm{vol})$")
    axA.legend(loc="upper right"); despine(axA)
    xb = np.arange(len(m9["lab"]))
    m = np.array(m9["m"])
    err = [m - np.array(m9["lo"]), np.array(m9["hi"]) - m]
    axB.axhline(0, color=ZERO, lw=0.8, ls=":")
    axB.bar(xb, m, 0.6, color=POS, yerr=err, capsize=3, error_kw={"ecolor": "#555", "elinewidth": 1})
    axB.set_xticks(xb); axB.set_xticklabels([r"low", r"mid", r"high"])
    axB.set_xlabel(r"trailing move-rate tercile")
    axB.set_ylabel(r"$\mathrm{AUC}(\Lambda)-\mathrm{AUC}(\mathrm{vol}),\ H=20$")
    despine(axB)
    out = HERE / "output" / "figures" / "m5_m9_robustness.png"; out.parent.mkdir(parents=True, exist_ok=True)
    finish(fig, out); print(f"[fig] wrote {out}")


if __name__ == "__main__":
    main()
