#!/usr/bin/env python3
"""
02_clean_crypto.py — clock-time (1-second) crypto L1 adapter.

Converts CRYPTO/{BTC,ETH,ADA}_1sec.csv into the same clean parquet shape used by the QSE/LOBSTER pipeline, split
by UTC calendar day (crypto is 24/7, so 'session' = UTC date). This is 1-second AGGREGATED data, NOT event-level
order book -> a clock-time replication, not an event-level one.

Mapping (per the data audit):
  mid    = midpoint
  bid    = mid - spread/2 ;  ask = mid + spread/2
  bid_sz = bids_notional_0 ; ask_sz = asks_notional_0   (top-level NOTIONAL $, not shares — fine, all our tests
                                                          are within-asset rank/percentile based)
  flow   = buys - sells                                  (continuous order-flow closure)

Output: output_crypto/clean/<session>/<symbol>_l1.parquet ; output_crypto/tables/02_crypto_support.csv
Run: python3 02_clean_crypto.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CDIR = REPO / "CRYPTO"
OUT = HERE / "output_crypto"
USECOLS = ["system_time", "midpoint", "spread", "buys", "sells", "bids_notional_0", "asks_notional_0"]
MIN_ROWS = 5000            # min 1-s rows to keep a (symbol, UTC-day) session


def process(sym: str, path: Path) -> list[dict]:
    d = pd.read_csv(path, usecols=USECOLS)
    ts = pd.to_datetime(d["system_time"], utc=True)
    mid = d["midpoint"].astype(float); spread = d["spread"].astype(float)
    bsz = d["bids_notional_0"].astype(float); asz = d["asks_notional_0"].astype(float)
    flow = d["buys"].astype(float) - d["sells"].astype(float)
    valid = (mid > 0) & (spread > 0) & (bsz > 0) & (asz > 0) & mid.notna() & spread.notna()
    df = pd.DataFrame({
        "ts": ts, "ns": 0,
        "bid": mid - spread / 2.0, "bid_sz": bsz,
        "ask": mid + spread / 2.0, "ask_sz": asz,
        "mid": mid, "flow": flow,
        "session": ts.dt.strftime("%m-%d-%y"),
    })[valid.to_numpy()].reset_index(drop=True)

    rows = []
    for sess, g in df.groupby("session"):
        if len(g) < MIN_ROWS:
            continue
        odir = OUT / "clean" / sess
        odir.mkdir(parents=True, exist_ok=True)
        g.drop(columns="session").to_parquet(odir / f"{sym}_l1.parquet")
        sp = (g["ask"] - g["bid"])
        rows.append({"session": sess, "symbol": sym, "n": int(len(g)),
                     "mid_lo": float(g["mid"].min()), "mid_hi": float(g["mid"].max()),
                     "rel_spread_bps_med": float((sp / g["mid"]).median() * 1e4),
                     "depth_med": float((g["bid_sz"] + g["ask_sz"]).median()),
                     "crossed": int((g["ask"] <= g["bid"]).sum())})
    return rows


def main():
    if not CDIR.exists():
        raise SystemExit(f"[crypto-clean] missing {CDIR}")
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    files = {p.name.split("_")[0]: p for p in sorted(CDIR.glob("*_1sec.csv"))}
    allrows = []
    for sym, path in files.items():
        print(f"[crypto-clean] {sym}: reading {path.name} ({path.stat().st_size/1e9:.1f} GB) ...")
        rows = process(sym, path)
        allrows += rows
        print(f"[crypto-clean] {sym}: {len(rows)} day-sessions, {sum(r['n'] for r in rows):,} rows; "
              f"crossed={sum(r['crossed'] for r in rows)}")
    sup = pd.DataFrame(allrows).sort_values(["symbol", "session"])
    sup.to_csv(OUT / "tables" / "02_crypto_support.csv", index=False)
    print(f"[crypto-clean] {sup['symbol'].nunique()} assets, {len(sup)} symbol-sessions -> "
          f"{OUT/'tables'/'02_crypto_support.csv'}")


if __name__ == "__main__":
    main()
