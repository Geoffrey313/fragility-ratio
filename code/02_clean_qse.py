#!/usr/bin/env python3
"""
02_clean_qse.py  —  Gate-1 HYBRID L1 construction (single pass).

Decision (validated by hybrid_l1_feasibility.py, confirmed by codex):
  L1 PRICES  <- authoritative BESTBID/BESTOFFER (type-128 STATS): clean, uncrossed.
  L1 SIZES   <- reconstructed order book read AT those authoritative touch prices
                (~97-100% coverage incl. the worst-crossed liquid names).
This sidesteps the persistent crossing of naive order-book best (stale orders at other
levels) while still recovering imbalance I = (Vb - Va)/(Vb + Va).

Why a custom pass (not StreamReplayer): the reference replayer hard-filters to A/U/D/E and
routes by ORDERID, so it cannot surface the type-128 authoritative L1; the hybrid needs the
book STATE at each authoritative L1 event, i.e. one time-ordered pass. We still reuse the
unmodified OrderbookBuilder for the book itself. One pass handles ALL symbols (fast).

Outputs: output/clean/<session>/<symbol>_{l1,trades,halts}.parquet
         output/tables/02_reconstruction_support.csv, 02_failed_symbols.csv
Reads source read-only; writes only inside our repo.  Run: python3 02_clean_qse.py
"""
from __future__ import annotations
import os, sys, datetime as dt
from pathlib import Path
from decimal import Decimal, InvalidOperation, getcontext
import yaml
import pandas as pd

getcontext().prec = 28
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "reference_mm_system"))
from data.orderbook_builder import OrderbookBuilder            # unmodified reference

MSG = " MESSAGE: "; SEP = ";;"
SENT = ("-92233", "-214747")
CODE2TYPE = {65: "A", 85: "U", 68: "D", 69: "E", 80: "P", 73: "I", 72: "H"}


def load_cfg():
    return yaml.safe_load(open(HERE / "config.yaml"))


def session_to_date(sess: str) -> dt.date:
    mm, dd, yy = sess.split("-")
    return dt.date(2000 + int(yy), int(mm), int(dd))


def parse_line(line: str):
    left, payload = line.split(MSG, 1)
    head = left.strip()
    tod = head.split(" ", 1)[1][:8] if " " in head else ""
    d = {}
    parts = payload.split(SEP)
    if parts and parts[0].strip().isdigit():
        d["_CODE"] = int(parts[0].strip()); parts = parts[1:]
    for p in parts:
        if "=" in p:
            k, v = p.split("=", 1); d[k.strip()] = v.strip()
    return tod, d


def mtype(d):
    t = d.get("MESSAGETYPE", "")
    if len(t) == 1 and t.isascii() and t.isalpha():
        return t
    return CODE2TYPE.get(d.get("_CODE"), "?")


def is_sentinel(v):
    return v is None or any(s in str(v) for s in SENT)


def phase_of(tod, lo, hi):
    if not tod:
        return "unknown"
    return "pre_open" if tod < lo else ("post_close" if tod > hi else "in_session")


def process_session(log_path, symbols, day, cfg):
    s = cfg["session"]; lo, hi = s["continuous_start"], s["continuous_end"]
    books = {y: OrderbookBuilder() for y in symbols}
    oid2sym = {}
    l1 = {y: [] for y in symbols}; trades = {y: [] for y in symbols}
    halts = {y: [] for y in symbols}; imb = {y: [] for y in symbols}
    p_ref = {y: None for y in symbols}
    c = {y: dict(A=0, U=0, D=0, E=0, P=0, H=0, I=0, auth=0, both=0, l1=0) for y in symbols}

    with open(log_path, "r", errors="replace") as fh:
        for line in fh:
            if MSG not in line:
                continue
            tod, d = parse_line(line)
            win = (lo <= tod <= hi) if tod else False
            sym_f = d.get("SYMBOL", "").strip()

            # --- authoritative L1 (type-128 carries BESTBID/BESTOFFER + SYMBOL) ---
            if sym_f in symbols and "BESTBID" in d and "BESTOFFER" in d:
                if win and not is_sentinel(d["BESTBID"]) and not is_sentinel(d["BESTOFFER"]):
                    try:
                        pbid, pask = Decimal(d["BESTBID"]), Decimal(d["BESTOFFER"])
                    except InvalidOperation:
                        pbid = pask = None
                    if pbid is not None and pask > pbid:
                        bk = books[sym_f]
                        vb = bk.bids.get(pbid, 0); va = bk.asks.get(pask, 0)   # size AT touch
                        c[sym_f]["auth"] += 1
                        if vb > 0 and va > 0:
                            c[sym_f]["both"] += 1
                            mid = (pbid + pask) / 2
                            ns = int(d["NANOSECOND"]) if str(d.get("NANOSECOND", "")).isdigit() else 0
                            ts = dt.datetime.combine(day, dt.time.fromisoformat(tod))
                            if p_ref[sym_f] is None:
                                p_ref[sym_f] = mid
                            l1[sym_f].append({"ts": ts, "ns": ns, "bid": str(pbid), "bid_sz": vb,
                                              "ask": str(pask), "ask_sz": va, "mid": str(mid)})
                            c[sym_f]["l1"] += 1
                continue

            t = mtype(d)
            oid = str(d.get("ORDERID", "")) if d.get("ORDERID") else ""

            # --- order-book events (A registers symbol; U/D/E routed by ORDERID) ---
            if t == "A" and sym_f in symbols:
                if oid:
                    oid2sym[oid] = sym_f
                sym = sym_f
            elif t in ("U", "D", "E"):
                sym = oid2sym.get(oid)
                if sym is None:
                    continue
            elif t in ("H", "I", "P"):
                sym = sym_f if sym_f in symbols else None
                if sym is None:
                    continue
            else:
                continue

            if t in ("A", "U", "D", "E"):
                if t == "E" and win:                       # trade w/ inferred aggressor (pre-apply)
                    rest = books[sym].orders.get(oid)
                    eq = d.get("EXECUTEDQUANTITY")
                    if rest is not None and eq and not is_sentinel(eq):
                        ts = dt.datetime.combine(day, dt.time.fromisoformat(tod)) if tod else None
                        ns = int(d["NANOSECOND"]) if str(d.get("NANOSECOND", "")).isdigit() else 0
                        trades[sym].append({"ts": ts, "ns": ns, "price": str(rest["price"]),
                                            "qty": int(eq),
                                            "aggressor": "S" if rest["side"] == "B" else "B",
                                            "src": "E", "in_session": True})
                for raw, nm in (("PRICE", "_PRICE"), ("QUANTITY", "_QUANTITY"),
                                ("NEWPRICE", "_NEWPRICE"), ("NEWQUANTITY", "_NEWQUANTITY"),
                                ("EXECUTEDQUANTITY", "_EXECUTEDQUANTITY")):
                    if raw in d and not is_sentinel(d[raw]):
                        d[nm] = d[raw]
                d["MESSAGETYPE"] = t
                books[sym].apply(d)
                c[sym][t] += 1
            elif t == "P" and win:
                px, q = d.get("PRICE"), d.get("EXECUTEDQUANTITY")
                if px and q and not is_sentinel(px):
                    ts = dt.datetime.combine(day, dt.time.fromisoformat(tod))
                    ns = int(d["NANOSECOND"]) if str(d.get("NANOSECOND", "")).isdigit() else 0
                    trades[sym].append({"ts": ts, "ns": ns, "price": px, "qty": int(q),
                                        "aggressor": "", "src": "P", "in_session": True})
                    c[sym]["P"] += 1
            elif t == "H":
                c[sym]["H"] += 1
                halts[sym].append({"tod": tod, "phase": phase_of(tod, lo, hi),
                                   "in_session": lo <= tod <= hi, "reason": d.get("HALTREASON", "")})
            elif t == "I":
                c[sym]["I"] += 1
                imb[sym].append({"tod": tod, "phase": phase_of(tod, lo, hi),
                                 "dir": d.get("IMBALANCEDIRECTION", ""),
                                 "qty": d.get("IMBALANCEQUANTITY", "")})
    return dict(l1=l1, trades=trades, halts=halts, imb=imb, p_ref=p_ref, counts=c)


def main():
    cfg = load_cfg()
    src = cfg["data"]["mitch_log_dir"]
    out = Path(cfg["data"]["out_dir"]) / "clean"
    tdir = Path(cfg["data"]["out_dir"]) / "tables"; tdir.mkdir(parents=True, exist_ok=True)
    symbols = list(cfg["mvp"]["symbols"] or [])
    sessions = list(cfg["mvp"]["sessions"] or [])
    min_ev = int(cfg["mvp"].get("min_events_per_symbol_session", 2000))
    if not symbols or not sessions:
        print("[clean] set mvp.symbols and mvp.sessions (from 01 audit)", file=sys.stderr); sys.exit(1)

    summary, failed = [], []
    for sess in sessions:
        log_path = os.path.join(src, f"MIServerLog_{sess}.log")
        if not os.path.exists(log_path):
            print(f"[clean] missing {log_path}", file=sys.stderr); continue
        day = session_to_date(sess)
        print(f"[clean] session {sess} ({os.path.getsize(log_path)/1e6:.0f} MB), one pass for {len(symbols)} symbols")
        res = process_session(log_path, set(symbols), day, cfg)
        odir = out / sess; odir.mkdir(parents=True, exist_ok=True)
        for sym in symbols:
            c = res["counts"][sym]
            cov = (c["both"] / c["auth"]) if c["auth"] else 0.0
            if c["l1"] < min_ev:
                reason = ("no_auth_L1" if c["auth"] == 0 else
                          "low_touch_coverage" if cov < 0.5 else "below_min_events")
                failed.append({"session": sess, "symbol": sym, "auth": c["auth"],
                               "both": c["both"], "l1": c["l1"], "coverage": round(cov, 3),
                               "reason": reason})
                print(f"[clean]   {sym}: hybrid L1={c['l1']} auth={c['auth']} cov={cov:.0%} -> {reason}")
                continue
            pd.DataFrame(res["l1"][sym]).to_parquet(odir / f"{sym}_l1.parquet")
            pd.DataFrame(res["trades"][sym]).to_parquet(odir / f"{sym}_trades.parquet")
            pd.DataFrame(res["halts"][sym]).to_parquet(odir / f"{sym}_halts.parquet")
            print(f"[clean]   {sym}: hybrid L1={c['l1']:,} (auth={c['auth']:,} cov={cov:.0%}) "
                  f"trades(E)={sum(1 for t in res['trades'][sym] if t['src']=='E'):,} "
                  f"A/U/D/E={c['A']}/{c['U']}/{c['D']}/{c['E']} H={c['H']} I={c['I']} p_ref={res['p_ref'][sym]}")
            summary.append({"session": sess, "symbol": sym, **c, "coverage": round(cov, 3),
                            "trades": len(res["trades"][sym]), "p_ref": str(res["p_ref"][sym])})

    if summary:
        pd.DataFrame(summary).to_csv(tdir / "02_reconstruction_support.csv", index=False)
        print(f"\n[clean] wrote {tdir/'02_reconstruction_support.csv'}")
    if failed:
        pd.DataFrame(failed).to_csv(tdir / "02_failed_symbols.csv", index=False)
        print(f"[clean] {len(failed)} excluded (see 02_failed_symbols.csv)")
    valid = {(r["session"], r["symbol"]) for r in summary}
    nsym = len({s for _, s in valid})
    print(f"[clean] MVP coverage: {len(valid)} valid symbol-sessions, {nsym} distinct symbols "
          f"({'PASS' if nsym >= 3 else 'NEED >=3'})")


if __name__ == "__main__":
    main()
