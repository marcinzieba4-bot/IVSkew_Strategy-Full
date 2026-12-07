"""Fill the VolVue archive gap from AlphaQuery's public 3-month skew chart.

The public page for each stock draws its 90-day IV skew chart from
/data/option-statistic-chart (about the last 3 months, decimals). This script reads
that series for every stock, checks it against the VolVue archive where they overlap,
converts to VolVue vol points (x100) and appends the dates after the archive ends to
data/volvue_skew90.csv. The raw series is saved to output/alphaquery_skew90_chart_<last>.csv.
Requests are spaced out (PAUSE seconds).
"""
import os
import time

import pandas as pd
import requests

from fetch_data import DATA
from universe import ALL_TICKERS

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"}
PAGE = "https://www.alphaquery.com/stock/{}/volatility-option-statistics/90-day/iv-mean-skew"
CHART = "https://www.alphaquery.com/data/option-statistic-chart"
PAUSE = 2.0
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def chart(t):
    r = requests.get(CHART, params={"ticker": t, "perType": "90-Day", "identifier": "iv-mean-skew"},
                     headers={**UA, "Referer": PAGE.format(t)}, timeout=30)
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["x"]).dt.tz_localize(None).dt.normalize()
    return pd.DataFrame({"ticker": t, "date": df["date"], "iv_skew_90": (df["value"] * 100).round(2)})


def main():
    frames, failed = [], []
    for i, t in enumerate(ALL_TICKERS + ["SPY"]):
        try:
            frames.append(chart(t))
        except Exception as e:  # noqa: BLE001
            failed.append((t, str(e)[:50]))
        if i % 30 == 0:
            print(f"{i}/{len(ALL_TICKERS) + 1} {t}", flush=True)
        time.sleep(PAUSE)
    aq = pd.concat(frames, ignore_index=True).dropna()
    last = aq.date.max().date()
    aq.to_csv(os.path.join(OUT, f"alphaquery_skew90_chart_{last}.csv"), index=False)

    path = os.path.join(DATA, "volvue_skew90.csv")
    vv = pd.read_csv(path, parse_dates=["date"])
    m = aq.merge(vv[["ticker", "date", "iv_skew_90"]], on=["ticker", "date"], suffixes=("_aq", "_vv")).dropna()
    diff = (m.iv_skew_90_aq - m.iv_skew_90_vv).abs()
    print(f"overlap rows {len(m)} | median |diff| {diff.median():.4f} | 99th pct {diff.quantile(.99):.4f} | max {diff.max():.3f}")

    end = vv.date.max()
    new = aq[aq.date > end]
    out = pd.concat([vv, new], ignore_index=True).sort_values(["ticker", "date"])
    out.to_csv(path, index=False)
    print(f"archive ended {end.date()} | appended {len(new)} rows, {new.date.nunique()} dates, "
          f"{new.ticker.nunique()} tickers, through {last}")
    print("failed:", failed)


if __name__ == "__main__":
    main()
