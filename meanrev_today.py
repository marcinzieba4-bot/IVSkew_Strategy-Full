"""Today's basket for mean-reversion rule C (meanrev_test.py / meanrev_nohedge.py), unhedged longs:

  universe  the 100 largest SPY holdings in the latest SEC snapshot (output/pit_universe.csv; rerun
            pit_universe.py after each quarter's N-PORT filing to roll it forward)
  signal    AlphaQuery 90-day IV skew >= 5 vol points and close at least 12% below the 60-day high
  basket    up to 10 names, deepest pullback first, bought at the next close, held 30 trading days
  sizing    each weekly basket gets 1/6 of lev x equity, split equally over the names found, but no
            stock gets more than 1/5 of the basket (with fewer than 5 names the rest stays in cash)

Same weekly calendar as alphaquery_today.py (signal every backtest.STEP trading days from
backtest.START). Skew is read the same way: the public AlphaQuery page, then its chart when the page
is empty and the chart's last value is at most 3 trading days old.

  python meanrev_today.py --check                     # TRANCHE DAY / ENTRY DAY / not
  python meanrev_today.py --equity 90000 --lev 1 --record
        # scan -> output/meanrev_today.csv; sizes (printed only); on a tranche day append the basket to
        # output/c_baskets_traded.csv and list what to close at the same close: the rule C basket
        # bought 30 trading days ago, and the old 18-slot basket (output/baskets_traded.csv) that
        # leaves that day while the old book winds down.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

import backtest as bt
import alphaquery_today as aqt
from alphaquery_fill_gap import chart
from fetch_data import fetch_yahoo

THR, PB, N, HOLD = 5.0, -0.12, 10, 30
CAP = 5        # no stock gets more than 1/CAP of its basket (meanrev_sizing.py)
SECTORS = list(bt.SECTORS) + ["XLF", "XLRE"]


def snapshot(fund):
    u = pd.read_csv(os.path.join(bt.OUT, "pit_universe.csv"))
    s = u[u.fund == fund]
    last = s[s.date == s.date.max()].sort_values("rank")
    return last.date.iloc[0], list(last.ticker)


def sector_of(tickers):
    out = {}
    for s in SECTORS:
        for t in snapshot(s)[1]:
            out.setdefault(t, s)
    return {t: out.get(t, "-") for t in tickers}


def scan(tickers, holidays):
    rows = []
    for i, t in enumerate(tickers):
        try:
            val, dt, status = aqt.read_skew(t)
        except Exception as e:  # noqa: BLE001
            val, dt, status = None, None, str(e)[:60]
        rows.append({"ticker": t, "iv_skew_90": None if val is None else round(val * 100, 2), "date": dt, "status": status})
        if i % 20 == 0:
            print(f"{i}/{len(tickers)} {t} {val} {dt} {status}", flush=True)
        time.sleep(aqt.PAUSE)
    aq = pd.DataFrame(rows)
    asof = aq.date.mode().iloc[0]
    oldest = pd.Timestamp(asof) - 3 * pd.offsets.CustomBusinessDay(holidays=holidays)
    for i in aq.index[aq.status != "ok"]:
        try:
            c = chart(aq.at[i, "ticker"]).dropna()
        except Exception:  # noqa: BLE001
            continue
        if len(c) and c.date.max() >= oldest:
            last = c.loc[c.date.idxmax()]
            aq.loc[i, ["iv_skew_90", "date", "status"]] = [last.iv_skew_90, asof, f"chart {last.date.date()}"]
        time.sleep(aqt.PAUSE)
    return aq, asof


def record(L, entry, cbd):
    path = os.path.join(bt.OUT, "c_baskets_traded.csv")
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["entry_date", "exit_date", "ticker"])
    new = L.copy()
    new["entry_date"] = str(entry)
    new["exit_date"] = str((pd.Timestamp(entry) + HOLD * cbd).date())
    if (old.entry_date == str(entry)).any():
        print("c_baskets_traded.csv already has a basket entered", entry, "- not appended")
        allb = old
    else:
        allb = pd.concat([old, new], ignore_index=True) if len(old) else new
        allb.to_csv(path, index=False)
    closing_c = allb[allb.exit_date == str(entry)]
    legacy_p = os.path.join(bt.OUT, "baskets_traded.csv")
    legacy = pd.read_csv(legacy_p) if os.path.exists(legacy_p) else pd.DataFrame(columns=["exit_date", "ticker"])
    closing_old = legacy[legacy.exit_date == str(entry)]
    held_old = legacy[(legacy.entry_date < str(entry)) & (legacy.exit_date > str(entry))]
    held_c = allb[(allb.entry_date < str(entry)) & (allb.exit_date > str(entry))]
    print(f"\nCLOSE at the {entry} close:")
    print(f"  rule C basket entered {closing_c.entry_date.min() if len(closing_c) else '-'}:",
          sorted(closing_c.ticker) or "nothing (rule C started less than 30 trading days ago)")
    if len(closing_old):
        etf = closing_old.groupby("sector").ticker.apply(lambda s: ", ".join(sorted(s))).to_dict()
        print(f"  old 18-slot basket entered {closing_old.entry_date.min()} (winding down): stocks",
              sorted(closing_old.ticker))
        print("    and the sector-ETF shorts opened with it:", "; ".join(f"{k} (for {v})" for k, v in etf.items()))
    else:
        print("  old 18-slot book: nothing leaves today", "(fully wound down)" if not len(held_old) else "")
    leaving = set(closing_c.ticker) | set(closing_old.ticker)
    both = sorted(leaving & set(L.ticker))
    if both:
        print("  in a closing basket and in the new one (net the trade, keep the position):", both)
    still = sorted(leaving & (set(held_c.ticker) | set(held_old.ticker)))
    if still:
        print("  also held by other open baskets (close only that basket's units):", still)
    print(f"  open after today: {len(held_c) + len(L)} rule C positions"
          f"{'' if not len(held_old) else f', {len(held_old)} old-book stock positions still winding down'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--equity", type=float)
    ap.add_argument("--lev", type=float, default=1.0)
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    from pnl_daily import HOLIDAYS
    cbd = pd.offsets.CustomBusinessDay(holidays=HOLIDAYS)
    if a.check:
        d, k, nxt = aqt.tranche_check()
        if k == 0:
            print(f"TRANCHE DAY {d.date()}")
        elif k == 1:
            print(f"ENTRY DAY {d.date()}: a new basket was bought at this close; next signal {nxt.date()}")
        else:
            print(f"NOT A TRANCHE DAY: last close {d.date()}, next signal {nxt.date()}")
        return

    snap, uni = snapshot("SPY")
    print(f"universe: SPY top {len(uni)} as of the {snap} SEC snapshot")
    aq, asof = scan(uni, HOLIDAYS)
    aq.to_csv(os.path.join(bt.OUT, f"alphaquery_skew90_spx100_{asof}.csv"), index=False)
    used = aq.status.str.startswith("ok") | aq.status.str.startswith("chart")
    print("skew date", asof, "| ok", int((aq.status == "ok").sum()), "| chart", int(aq.status.str.startswith("chart").sum()),
          "of", len(aq))

    px = pd.concat([fetch_yahoo(t.replace(".", "-")).rename(t) for t in uni + ["SPY"]], axis=1).sort_index()
    px = px[~px.index.duplicated()]
    px = px[px["SPY"].notna()].ffill()
    d = pd.Timestamp(asof)
    if d not in px.index:
        sys.exit(f"price history has no bar for {asof}; last bar {px.index[-1].date()}")
    i = px.index.get_loc(d)
    win = px.iloc[i - bt.HIGH_LB + 1:i + 1]
    tab = aq.set_index("ticker")
    tab["used"] = used.values & (tab.date == asof).values
    tab["close"] = [px.at[d, t] if t in px else np.nan for t in tab.index]
    tab["dd60"] = [px.at[d, t] / win[t].max() - 1 if t in px and win[t].notna().sum() >= bt.HIGH_LB else np.nan
                   for t in tab.index]
    tab["sector"] = pd.Series(sector_of(list(tab.index)))
    tab["passes"] = tab.used & (tab.iv_skew_90 >= THR) & (tab.dd60 <= PB)
    tab = tab.sort_values("dd60")
    tab.reset_index().to_csv(os.path.join(bt.OUT, "meanrev_today.csv"), index=False)
    L = tab[tab.passes].head(N).reset_index()[["ticker", "sector", "iv_skew_90", "dd60", "close"]]
    L.insert(0, "signal_date", asof)

    start = int(np.searchsorted(px.index, pd.Timestamp(bt.START)))
    k = (i - start) % bt.STEP
    entry = (d + cbd).date()
    pd.set_option("display.width", 200)
    if k:
        print(f"NOTE: {asof} is not a tranche day; the next signal is {(d + (bt.STEP - k) * cbd).date()} (reference only)")
    else:
        print(f"{asof} is a tranche day: buy this basket at the {entry} close, hold {HOLD} trading days")
    print(f"\nRULE C basket ({len(L)} of max {N}; skew >= {THR:g}, >= {-PB:.0%} below the 60-day high, deepest first):")
    print(L.round({"dd60": 3, "close": 2}).to_string(index=False) if len(L) else "  no name qualifies: this week's share stays in cash")
    near = tab[tab.used & ~tab.passes & ((tab.iv_skew_90 >= THR - 1) & (tab.dd60 <= PB + 0.03))].head(8)
    print("near misses:", [(t, r.iv_skew_90, round(r.dd60, 3)) for t, r in near.iterrows()])
    print("from chart:", aq[aq.status.str.startswith("chart")].ticker.tolist(), "| not read or stale:",
          tab[~tab.used].index.tolist())
    if a.equity:
        m = HOLD // bt.STEP
        from simulate_today import live_price
        fx = live_price("USDPLN=X")
        basket_pln = a.lev * a.equity / m
        if len(L):
            k_div = max(len(L), CAP)
            per = basket_pln / k_div / fx
            L["price"] = [live_price(t.replace(".", "-")) for t in L.ticker]
            L["usd"] = round(per)
            L["units"] = (per / L.price).round(1)
            print(f"\nSIZES at {a.lev:g}x of {a.equity:,.0f} PLN: this basket {basket_pln:,.0f} PLN (1/{m}), "
                  f"{len(L)} names at 1/{k_div} of it = {basket_pln / k_div:,.0f} PLN = ${per:,.0f} each | "
                  f"USD/PLN {fx:.4f} | no hedge")
            if len(L) < CAP:
                print(f"  cap 1/{CAP} per stock: {basket_pln * (1 - len(L) / CAP):,.0f} PLN of this basket stays in cash")
            print(L[["ticker", "sector", "price", "units"]].to_string(index=False))
    if a.record and not k:
        record(L.drop(columns=[c for c in ("price", "usd") if c in L]), entry, cbd)


if __name__ == "__main__":
    main()
