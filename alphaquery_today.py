"""Today's basket from AlphaQuery's public pages (no API, no login).

For each stock, reads the 90-day implied volatility skew that the public page
https://www.alphaquery.com/stock/<T>/volatility-option-statistics/90-day/iv-mean-skew
displays, with the date it shows. Values are decimals (0.0316) and are converted
to VolVue vol points (3.16) so the backtest thresholds (4.0 / 5.0) apply unchanged.
Prices come from Yahoo. Requests are spaced out politely.

Only the CURRENT value is read, so this produces today's picks; it cannot extend
the skew history used by the backtest.

The book adds a new basket (tranche) every backtest.STEP trading days and holds each
backtest.HOLD days. The script says whether the signal date is a tranche day (if not, when the
next one is) and, from output/tranches.csv (written by pnl_daily.py), which basket leaves at the
same close the new one is bought: output/todays_exits.csv.

  python alphaquery_today.py --check             # last close: TRANCHE DAY / ENTRY DAY / not (one Yahoo call)
  python alphaquery_today.py                     # full scan -> todays_list.csv
  python alphaquery_today.py --equity 90000 --lev 4 --record
        # also: CFD sizes for the new basket (1/(HOLD/STEP) of lev x equity, equity in PLN, printed
        # only), and output/baskets_traded.csv: append the new basket, list the one to close
A stock whose page shows no value falls back to its 3-month chart, if the chart's last value is at
most 3 trading days old (the backtest carries skew forward 3 days).
"""
import os
import argparse
import re
import sys
import time

import pandas as pd
import numpy as np
import requests

import backtest as bt
from fetch_data import DATA, fetch_yahoo
from universe import ALL_TICKERS, BENCHMARKS

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/130.0 Safari/537.36"}
URL = "https://www.alphaquery.com/stock/{}/volatility-option-statistics/90-day/iv-mean-skew"
VALUE = re.compile(r'indicator-figure selected-indicator"><div class="indicator-figure-inner">(-?[0-9.]+)<')
DATE = re.compile(r"(20\d\d-\d\d-\d\d)")
PAUSE = 2.0


def read_skew(t):
    r = requests.get(URL.format(t.replace("-", ".")), headers=UA, timeout=30)
    if r.status_code != 200:
        return None, None, f"HTTP {r.status_code}"
    m = VALUE.search(r.text)
    dates = DATE.findall(r.text)
    if not m:
        return None, None, "no value on page"
    return float(m.group(1)), (max(dates) if dates else None), "ok"


def tranche_check():
    """(last close, k, next signal date) from SPY's trading days; k = closes since the last signal
    day on the weekly grid (0: tranche day, 1: entry day, the basket was bought at this close)."""
    from pnl_daily import HOLIDAYS
    idx = fetch_yahoo("SPY").dropna().index
    start = int(np.searchsorted(idx, pd.Timestamp(bt.START)))
    d = idx[-1]
    k = (len(idx) - 1 - start) % bt.STEP
    cbd = pd.offsets.CustomBusinessDay(holidays=HOLIDAYS)
    return d, k, (d + (bt.STEP - k) * cbd) if k else d


def sizes(res, equity, lev):
    """Units for one weekly basket: lev x equity / M per basket, 18 slots, equal-$ sector-ETF shorts."""
    from simulate_today import live_price
    fx = live_price("USDPLN=X")
    m = bt.HOLD // bt.STEP
    slot_pln = lev * equity / m / 18
    slot_usd = slot_pln / fx
    L = res[res.group.isin(["G1", "G3"])][["group", "sector", "ticker"]].copy()
    L["price"] = [live_price(t) for t in L.ticker]
    L["usd"] = slot_usd
    L["units"] = (slot_usd / L.price).round(1)
    etf = L.groupby("sector").size().rename("n").to_frame()
    etf["price"] = [live_price(e) for e in etf.index]
    etf["usd"] = etf.n * slot_usd
    etf["units_short"] = (etf.usd / etf.price).round(1)
    print(f"\nSIZES at {lev}x of {equity:,.0f} PLN, 1/{m} per basket | USD/PLN {fx:.4f} | per stock {slot_pln:,.0f} PLN"
          f" = ${slot_usd:,.0f} | long total ${len(L) * slot_usd:,.0f}, same short in sector ETFs")
    print(L[["group", "sector", "ticker", "price", "units"]].to_string(index=False))
    print(etf[["n", "price", "usd", "units_short"]].round(2).to_string())


def record(res, entry):
    """Append the new basket to output/baskets_traded.csv; return the rows of the basket to close."""
    from pnl_daily import HOLIDAYS
    cbd = pd.offsets.CustomBusinessDay(holidays=HOLIDAYS)
    path = os.path.join(bt.OUT, "baskets_traded.csv")
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    L = res[res.group.isin(["G1", "G3"])][["signal_date", "group", "sector", "ticker"]].copy()
    L["entry_date"] = str(entry)
    L["exit_date"] = str((pd.Timestamp(entry) + bt.HOLD * cbd).date())
    if len(old) and (old.entry_date == str(entry)).any():
        print("baskets_traded.csv already has a basket entered", entry, "- not appended")
        new = old
    else:
        new = pd.concat([old, L], ignore_index=True)
        new.to_csv(path, index=False)
    closing = new[new.exit_date == str(entry)]
    staying = set(new[(new.entry_date < str(entry)) & (new.exit_date > str(entry))].ticker)
    print(f"\nCLOSE at the {entry} close (basket entered {closing.entry_date.min() if len(closing) else '-'}):",
          sorted(closing.ticker) or "nothing yet")
    both = sorted(set(closing.ticker) & set(L.ticker))
    if both:
        print("  in both the closing and the new basket (net the trade, keep the position):", both)
    print("  stocks still held by other open baskets:", sorted(staying & set(closing.ticker)) or "none")
    return closing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--equity", type=float)
    ap.add_argument("--lev", type=float, default=4.0)
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    if a.check:
        d, k, nxt = tranche_check()
        if k == 0:
            print(f"TRANCHE DAY {d.date()}")
        elif k == 1:
            print(f"ENTRY DAY {d.date()}: a new basket was bought at this close (refresh the site); next signal {nxt.date()}")
        else:
            print(f"NOT A TRANCHE DAY: last close {d.date()}, next signal {nxt.date()}")
        return
    rows = []
    for i, t in enumerate(ALL_TICKERS):
        try:
            val, dt, status = read_skew(t)
        except Exception as e:  # noqa: BLE001
            val, dt, status = None, None, str(e)[:60]
        rows.append({"ticker": t, "aq_skew90": val, "iv_skew_90": None if val is None else round(val * 100, 2),
                     "date": dt, "status": status})
        if i % 20 == 0:
            print(f"{i}/{len(ALL_TICKERS)} {t} {val} {dt} {status}", flush=True)
        time.sleep(PAUSE)
    aq = pd.DataFrame(rows)
    asof = aq.date.mode().iloc[0]
    from alphaquery_fill_gap import chart
    from pnl_daily import HOLIDAYS
    oldest = pd.Timestamp(asof) - 3 * pd.offsets.CustomBusinessDay(holidays=HOLIDAYS)
    for i in aq.index[aq.status != "ok"]:
        try:
            c = chart(aq.at[i, "ticker"]).dropna()
        except Exception:  # noqa: BLE001
            continue
        if len(c) and c.date.max() >= oldest:
            last = c.loc[c.date.idxmax()]
            aq.loc[i, ["iv_skew_90", "aq_skew90", "date", "status"]] = [
                last.iv_skew_90, last.iv_skew_90 / 100, asof, f"chart {last.date.date()}"]
        time.sleep(PAUSE)
    aq.to_csv(os.path.join(bt.OUT, f"alphaquery_skew90_{asof}.csv"), index=False)
    print("skew date", asof, "| ok", int((aq.status == "ok").sum()), "of", len(aq))

    # refresh prices (Yahoo) without touching VolVue
    closes = [fetch_yahoo(t).rename(t) for t in ALL_TICKERS + BENCHMARKS if t not in ("CTRA", "IPG")]
    px = pd.concat(closes, axis=1).sort_index()
    px = px[~px.index.duplicated()]
    px.to_csv(os.path.join(DATA, "prices.csv"))

    px = px[px.notna().mean(axis=1) > 0.5].ffill()   # same cleaning as backtest.load()
    d = pd.Timestamp(asof)
    if d not in px.index:
        sys.exit(f"price history has no bar for {asof}; last bar {px.index[-1].date()}")
    skew = pd.DataFrame(index=px.index, columns=px.columns, dtype=float)
    used = aq.status.str.startswith("ok") | aq.status.str.startswith("chart")
    stale = aq[used & (aq.date != asof)].ticker.tolist()
    for _, r in aq[used & (aq.date == asof)].iterrows():
        if r.ticker in skew.columns:
            skew.at[d, r.ticker] = r.iv_skew_90
    f = bt.features(px, skew)
    picks = bt.pick(f, d)
    from pnl_daily import HOLIDAYS
    cbd = pd.offsets.CustomBusinessDay(holidays=HOLIDAYS)
    start = int(np.searchsorted(px.index, pd.Timestamp(bt.START)))
    k = (px.index.get_loc(d) - start) % bt.STEP
    entry = (d + cbd).date()
    if k:
        print(f"NOTE: {asof} is not a tranche day; the next signal is {(d + (bt.STEP - k) * cbd).date()} "
              f"(list below is for reference only)")
    else:
        print(f"{asof} is a tranche day: buy this basket at the {entry} close, hold {bt.HOLD} trading days")
        tp = os.path.join(bt.OUT, "tranches.csv")
        if os.path.exists(tp):
            tr = pd.read_csv(tp, parse_dates=["entry", "exit"])
            ex = tr[(tr.exit == pd.Timestamp(entry)) & (tr.ticker.fillna("") != "")]
            ex[["entry", "exit", "group", "sector", "hedge", "ticker"]].to_csv(
                os.path.join(bt.OUT, "todays_exits.csv"), index=False)
            print(f"leaving at the same close (basket entered {ex.entry.min().date() if len(ex) else '?'}):",
                  sorted(ex.ticker), "" if len(ex) else "- none found: rerun pnl_daily.py with current data")
    out = []
    for sec, gp in picks.items():
        for g in ("G1", "G3", "G2", "G4"):
            if g in gp:
                t, st = gp[g]
                out.append({"signal_date": asof, "entry_date": str(entry) if not k else None, "group": g,
                            "side": "long" if g in ("G1", "G3") else "short (reference only)",
                            "sector": sec, "ticker": t, "close": round(px.at[d, t], 2), "skew90": st["skew"],
                            "mom20": round(st["mom"], 4), "dd60": round(st["dd"], 4)})
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(bt.OUT, "todays_list.csv"), index=False)
    pd.set_option("display.width", 200)
    for g in ("G1", "G3"):
        sub = res[res.group == g]
        print(f"\n{g}:"); print(sub.drop(columns=["signal_date", "side"]).to_string(index=False))
        print("  empty:", [s for s in bt.SECTORS if s not in set(sub.sector)])
    print("\nfrom chart (page empty):", aq[aq.status.str.startswith("chart")][["ticker", "status"]].values.tolist())
    print("not read:", aq[~used][["ticker", "status"]].values.tolist())
    print("stale date:", stale)
    if a.equity:
        sizes(res, a.equity, a.lev)
    if a.record and not k:
        record(res, entry)


if __name__ == "__main__":
    main()
