"""Bring the point-in-time data for rule C up to the latest close (for the live site):

  1. data/pit_skew.csv and data/pit_prices.csv are rebuilt from the S3 archive and Yahoo if missing
     (a fresh container; pit_universe.fetch_data, needs AWS_Key / AWS_Pass)
  2. AlphaQuery's public 3-month skew chart for every SPY top-100 name in the snapshots in force since the
     VolVue archive ended, appended to output/pit_skew_aq.csv (kept in git: the chart only reaches back
     about 3 months, so the file is the record of the dates after the archive)
  3. fresh Yahoo closes for those names in data/pit_prices.csv (names not already in data/prices.csv,
     which restore_from_s3.py refreshes)

  python pit_refresh.py
"""
import os
import time

import pandas as pd

import backtest as bt
from alphaquery_fill_gap import PAUSE, chart
from fetch_data import fetch_yahoo

AQ = os.path.join(bt.OUT, "pit_skew_aq.csv")


def main():
    u = pd.read_csv(os.path.join(bt.OUT, "pit_universe.csv"), parse_dates=["date"]).dropna(subset=["ticker"])
    sk_path, px_path = os.path.join(bt.DATA, "pit_skew.csv"), os.path.join(bt.DATA, "pit_prices.csv")
    if not (os.path.exists(sk_path) and os.path.exists(px_path)):
        import pit_universe
        print("rebuilding data/pit_skew.csv and data/pit_prices.csv from S3 and Yahoo")
        pit_universe.fetch_data(u)
    end = pd.read_csv(sk_path, index_col=0, parse_dates=True, usecols=[0]).index.max()
    spy = u[u.fund == "SPY"]
    dates = sorted(spy.date.unique())
    live = [d for d in dates if d >= max([d for d in dates if d <= end] or dates[:1])]
    tick = sorted(set(spy[spy.date.isin(live)].ticker))
    print(f"archive ends {end.date()} | {len(tick)} names from the SPY snapshots {[str(pd.Timestamp(d).date()) for d in live]}")

    frames, failed = [], []
    for i, t in enumerate(tick):
        try:
            frames.append(chart(t))
        except Exception as e:  # noqa: BLE001
            failed.append((t, str(e)[:40]))
        if i % 25 == 0:
            print(f"{i}/{len(tick)} {t}", flush=True)
        time.sleep(PAUSE)
    new = pd.concat(frames, ignore_index=True).dropna()
    new = new[new.date > end]
    old = pd.read_csv(AQ, parse_dates=["date"]) if os.path.exists(AQ) else new.iloc[:0]
    allq = pd.concat([old, new]).drop_duplicates(["ticker", "date"], keep="last").sort_values(["date", "ticker"])
    allq.to_csv(AQ, index=False, date_format="%Y-%m-%d")
    print(f"AlphaQuery skew: {len(allq)} rows, {allq.date.min().date()}..{allq.date.max().date()}, "
          f"{allq.ticker.nunique()} names | failed {failed}")

    have = set(pd.read_csv(os.path.join(bt.DATA, "prices.csv"), nrows=1).columns)
    px = pd.read_csv(px_path, index_col=0, parse_dates=True)
    fresh, bad = {}, []
    for t in tick:
        if t in have:
            continue
        try:
            fresh[t] = fetch_yahoo(t.replace(".", "-"))
        except Exception as e:  # noqa: BLE001
            bad.append((t, str(e)[:40]))
    f = pd.DataFrame(fresh)
    px = px.reindex(px.index.union(f.index))
    for t in f:
        px[t] = f[t]
    px.sort_index().to_csv(px_path)
    print(f"Yahoo: refreshed {len(f.columns)} names through {f.index.max().date()} | failed {bad}")


if __name__ == "__main__":
    main()
