#!/usr/bin/env python3
"""
02_clean_lobster.py — LOBSTER L1 adapter.

Converts standard LOBSTER message/orderbook CSV pairs into the same clean parquet
shape used by the QSE empirical pipeline, without touching QSE outputs.

Input:  repo-root/LOBSTER/*_{message,orderbook}_10.csv
Output: output_lobster/clean/<date>/<symbol>_{l1,trades,halts}.parquet
        output_lobster/tables/02_lobster_support.csv

LOBSTER prices are integer dollars * 10000. The orderbook file is already the
authoritative reconstructed book, so no hybrid reconstruction is needed.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LOBSTER_DIR = REPO / "LOBSTER"
OUT = HERE / "output_lobster"
PRICE_SCALE = 10000.0

MSG_COLS = ["sec", "type", "order_id", "size", "price", "direction"]
L1_COLS = ["ask", "ask_sz", "bid", "bid_sz"]
NAME_RE = re.compile(
    r"^(?P<symbol>[^_]+)_(?P<date>\d{4}-\d{2}-\d{2})_"
    r"(?P<start>\d+)_(?P<end>\d+)_message_(?P<level>\d+)\.csv$"
)


def parse_name(path: Path) -> dict[str, str] | None:
    m = NAME_RE.match(path.name)
    return m.groupdict() if m else None


def sec_to_ts(date: str, sec: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return whole-second timestamp plus nanosecond remainder.

    Existing state code builds `ts_event = ts + ns`, so `ts` must not already
    include the fractional part.
    """
    sec_f = pd.to_numeric(sec, errors="coerce")
    whole = np.floor(sec_f).astype("Int64")
    ns = np.rint((sec_f - whole.astype(float)) * 1_000_000_000).astype("Int64")
    day0 = pd.Timestamp(date)
    ts = day0 + pd.to_timedelta(whole.astype("int64"), unit="s")
    return ts, ns.astype("int64")


def process_pair(msg_path: Path, ob_path: Path, symbol: str, date: str) -> dict:
    msg = pd.read_csv(msg_path, header=None, names=MSG_COLS)
    ob = pd.read_csv(ob_path, header=None, usecols=[0, 1, 2, 3], names=L1_COLS)
    n = min(len(msg), len(ob))
    if n == 0:
        raise ValueError(f"empty LOBSTER pair for {symbol} {date}")
    if len(msg) != len(ob):
        print(f"[lobster-clean] warning: row mismatch {symbol} {date}: msg={len(msg)} ob={len(ob)}; truncating to {n}")
    msg = msg.iloc[:n].reset_index(drop=True)
    ob = ob.iloc[:n].reset_index(drop=True)

    ts, ns = sec_to_ts(date, msg["sec"])
    ask = pd.to_numeric(ob["ask"], errors="coerce") / PRICE_SCALE
    bid = pd.to_numeric(ob["bid"], errors="coerce") / PRICE_SCALE
    ask_sz = pd.to_numeric(ob["ask_sz"], errors="coerce").fillna(0).astype("int64")
    bid_sz = pd.to_numeric(ob["bid_sz"], errors="coerce").fillna(0).astype("int64")
    mid = (ask + bid) / 2.0

    valid = (
        ask.notna() & bid.notna()
        & (ask < 9999999999 / PRICE_SCALE)
        & (bid > -9999999999 / PRICE_SCALE)
        & (ask > bid)
        & (ask_sz > 0)
        & (bid_sz > 0)
    )
    l1 = pd.DataFrame({
        "ts": ts[valid].to_numpy(),
        "ns": ns[valid].to_numpy(),
        "bid": bid[valid].to_numpy(),
        "bid_sz": bid_sz[valid].to_numpy(),
        "ask": ask[valid].to_numpy(),
        "ask_sz": ask_sz[valid].to_numpy(),
        "mid": mid[valid].to_numpy(),
    })

    trade_mask = msg["type"].isin([4, 5])
    trades = pd.DataFrame({
        "ts": ts[trade_mask].to_numpy(),
        "ns": ns[trade_mask].to_numpy(),
        "price": (pd.to_numeric(msg.loc[trade_mask, "price"], errors="coerce") / PRICE_SCALE).to_numpy(),
        "qty": pd.to_numeric(msg.loc[trade_mask, "size"], errors="coerce").fillna(0).astype("int64").to_numpy(),
        # LOBSTER direction is the resting limit order side. Execution of sell
        # limit order means buyer-initiated trade, and vice versa.
        "aggressor": np.where(msg.loc[trade_mask, "direction"].to_numpy() == -1, "B", "S"),
        "src": np.where(msg.loc[trade_mask, "type"].to_numpy() == 4, "E_visible", "E_hidden"),
        "in_session": True,
    })

    halt_mask = msg["type"].eq(7)
    halts = pd.DataFrame({
        "tod": pd.to_numeric(msg.loc[halt_mask, "sec"], errors="coerce").to_numpy(),
        "phase": "in_session",
        "in_session": True,
        "reason": pd.to_numeric(msg.loc[halt_mask, "price"], errors="coerce").to_numpy(),
    })

    sess = pd.Timestamp(date).strftime("%m-%d-%y")
    odir = OUT / "clean" / sess
    odir.mkdir(parents=True, exist_ok=True)
    l1.to_parquet(odir / f"{symbol}_l1.parquet")
    trades.to_parquet(odir / f"{symbol}_trades.parquet")
    halts.to_parquet(odir / f"{symbol}_halts.parquet")

    crossed = int((ask <= bid).sum())
    mid_outside = int(((mid < bid) | (mid > ask)).sum())
    spread = ask[valid] - bid[valid]
    rel_spread = spread / mid[valid]
    p_ref = float(l1["mid"].iloc[0])
    return {
        "session": sess,
        "date": date,
        "symbol": symbol,
        "level": int(parse_name(msg_path)["level"]),
        "rows": int(n),
        "l1": int(len(l1)),
        "trades": int(len(trades)),
        "halts": int(len(halts)),
        "crossed": crossed,
        "mid_outside": mid_outside,
        "median_spread": float(spread.median()),
        "median_rel_spread_bps": float(rel_spread.median() * 1e4),
        "frac_1tick": float((np.isclose(spread, 0.01)).mean()),
        "p_ref": p_ref,
    }


def main() -> None:
    if not LOBSTER_DIR.exists():
        print(f"[lobster-clean] missing {LOBSTER_DIR}", file=sys.stderr)
        sys.exit(1)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    rows = []
    for msg_path in sorted(LOBSTER_DIR.glob("*_message_*.csv")):
        meta = parse_name(msg_path)
        if not meta:
            continue
        ob_path = msg_path.with_name(msg_path.name.replace("_message_", "_orderbook_"))
        if not ob_path.exists():
            print(f"[lobster-clean] missing orderbook for {msg_path.name}", file=sys.stderr)
            continue
        row = process_pair(msg_path, ob_path, meta["symbol"], meta["date"])
        rows.append(row)
        print(
            f"[lobster-clean] {row['session']} {row['symbol']}: "
            f"l1={row['l1']:,} trades={row['trades']:,} "
            f"spread_med={row['median_spread']:.4f} crossed={row['crossed']}"
        )

    if not rows:
        print("[lobster-clean] no LOBSTER message/orderbook pairs found", file=sys.stderr)
        sys.exit(1)
    out = OUT / "tables" / "02_lobster_support.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[lobster-clean] wrote {out}")


if __name__ == "__main__":
    main()
