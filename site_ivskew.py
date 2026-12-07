"""Build the public site pages for Long/Short IV Skew (no rules disclosed).

Outputs (under output/site/, mirroring the site root):
  Strategies/LongShortIVSkew/index.html          tear sheet: returns, risk, P&L, monthly table
  Strategies/LongShortIVSkew/signals/index.html  article: current basket, since-entry, YTD
  desk_entry.json                                feed entry for /data/strategy_desk.json
Run pnl_daily.py first (uses output/pnl.json and output/pnl_daily.csv).
"""
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import backtest as bt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output", "site")
SECTOR_NAMES = {"XLK": "Technology", "XLY": "Consumer Discr.", "XLV": "Health Care", "XLI": "Industrials",
                "XLC": "Communication", "XLB": "Materials", "XLE": "Energy", "XLP": "Consumer Staples",
                "XLU": "Utilities"}
SLEEVE = {"G1": "Momentum", "G3": "Reversal"}
# NYSE full-day closures used to project the next rebalance date
HOLIDAYS = ["2026-11-26", "2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15"]


def risk_stats(r, cash, spy):
    nav = (1 + r).cumprod()
    dd = nav / nav.cummax() - 1
    uw = longest = 0
    for x in dd:
        uw = uw + 1 if x < 0 else 0
        longest = max(longest, uw)
    yrs = len(r) / 252
    cagr = nav.iloc[-1] ** (1 / yrs) - 1
    ex = r - cash
    vol = r.std() * np.sqrt(252)
    dvol = np.sqrt((np.minimum(ex, 0) ** 2).mean()) * np.sqrt(252)
    m = (1 + r).groupby([r.index.year, r.index.month]).prod() - 1
    q = m.quantile(0.05)
    beta = np.cov(r, spy)[0, 1] / spy.var()
    return {"CAGR": cagr, "Volatility": vol, "Sharpe": ex.mean() * 252 / vol, "Sortino": ex.mean() * 252 / dvol,
            "Max drawdown": dd.min(), "Calmar": cagr / -dd.min(), "Longest drawdown (days)": longest,
            "Positive months": (m > 0).mean(), "Best month": m.max(), "Worst month": m.min(),
            "Monthly VaR 95%": q, "Monthly CVaR 95%": m[m <= q].mean(), "Beta to SPY": beta,
            "Correlation to SPY": np.corrcoef(r, spy)[0, 1], "Total return": nav.iloc[-1] - 1}


def current_basket():
    px, skew = bt.load()
    f = bt.features(px, skew)
    dates = px.index[px.index >= bt.START]
    baskets = []
    for i in range(0, len(dates) - 1, bt.REBAL):
        baskets.append((dates[i], dates[i + 1], dates[min(i + 1 + bt.REBAL, len(dates) - 1)], i + 1 + bt.REBAL < len(dates)))
    d, e, last, _ = baskets[-1]
    picks = bt.pick(f, d)
    rows = []
    for sec, gp in picks.items():
        for g in ("G3", "G1"):
            if g in gp:
                t = gp[g][0]
                r = px.at[last, t] / px.at[e, t] - 1
                rs = px.at[last, sec] / px.at[e, sec] - 1
                rows.append({"ticker": t, "sector": sec, "sector_name": SECTOR_NAMES[sec], "sleeve": SLEEVE[g],
                             "entry_px": round(float(px.at[e, t]), 2), "last_px": round(float(px.at[last, t]), 2),
                             "ret": float(r), "sector_ret": float(rs), "rel": float(r - rs)})
    cbd = pd.offsets.CustomBusinessDay(holidays=HOLIDAYS)
    next_rebal = (e + bt.REBAL * cbd).date()
    return rows, baskets, d, e, last, next_rebal, px


def main():
    os.makedirs(os.path.join(OUT, "Strategies", "LongShortIVSkew", "signals"), exist_ok=True)
    P = json.load(open(os.path.join(HERE, "output", "pnl.json")))
    daily = pd.read_csv(os.path.join(HERE, "output", "pnl_daily.csv"), index_col=0, parse_dates=True)
    rf = pd.read_csv(os.path.join(bt.DATA, "tbill.csv"), index_col=0, parse_dates=True)["IRX"] / 100
    cash = ((1 + rf.reindex(daily.index).ffill().bfill()) ** (1 / 252) - 1)
    risk = {k: risk_stats(daily[k], cash, daily["SPY"]) for k in ("A", "B", "SPY")}

    rows, baskets, d, e, last, next_rebal, px = current_basket()
    nav = pd.Series(P["nav"]["A"], index=pd.to_datetime(P["dates"]))
    spy_nav = pd.Series(P["nav"]["SPY"], index=nav.index)
    y0 = nav[nav.index < f"{last.year}-01-01"].iloc[-1]
    m0 = nav[nav.index < f"{last.year}-{last.month:02d}-01"].iloc[-1]
    since_entry = nav.loc[last] / nav.loc[e] - 1
    perf = {"basket": since_entry, "basket_spy": spy_nav.loc[last] / spy_nav.loc[e] - 1,
            "mtd": nav.loc[last] / m0 - 1, "ytd": nav.loc[last] / y0 - 1,
            "ytd_spy": spy_nav.loc[last] / spy_nav[spy_nav.index < f"{last.year}-01-01"].iloc[-1] - 1,
            "inception": nav.loc[last] - 1, "inception_spy": spy_nav.loc[last] - 1,
            "l12m": nav.loc[last] / nav[nav.index <= last - pd.DateOffset(years=1)].iloc[-1] - 1}
    hist = []
    for (sd, se, sx, done) in baskets[-7:-1]:
        hist.append({"entry": str(se.date()), "exit": str(sx.date()), "ret": float(nav.loc[sx] / nav.loc[se] - 1),
                     "spy": float(spy_nav.loc[sx] / spy_nav.loc[se] - 1)})
    data = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "asof": str(last.date()),
            "signal_date": str(d.date()), "entry_date": str(e.date()), "next_rebalance": str(next_rebal),
            "positions": rows, "perf": perf, "history": hist[::-1], "risk": risk,
            "inception": P["start"], "pnl": P}
    blob = json.dumps(data, default=float).replace("NaN", "null").replace("</", "<\\/")
    for tpl, dest in (("site_tearsheet.html", ("Strategies", "LongShortIVSkew", "index.html")),
                      ("site_signals.html", ("Strategies", "LongShortIVSkew", "signals", "index.html"))):
        page = open(os.path.join(HERE, tpl)).read().replace("__DATA__", blob)
        open(os.path.join(OUT, *dest), "w").write(page)
    n_m = sum(r["sleeve"] == "Momentum" for r in rows)
    entry = {"status": "awaiting", "signal": {
        "text": f"{len(rows)} longs vs sector ETFs · {n_m} momentum / {len(rows) - n_m} reversal",
        "as_of": f"{last.date()}T21:00:00+00:00"}}
    json.dump(entry, open(os.path.join(OUT, "desk_entry.json"), "w"), indent=1)
    # the two headline lines on the home-page card (deploy_site.py writes them into the page)
    json.dump({"entry": e.strftime("%d %b").lstrip("0"), "since": perf["basket"], "ytd": perf["ytd"],
               "year": last.year}, open(os.path.join(OUT, "desk_card.json"), "w"), indent=1)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in perf.items()}))
    print("basket", d.date(), e.date(), "->", last.date(), "next", next_rebal, "| positions", len(rows))
    print(entry["signal"]["text"])


if __name__ == "__main__":
    main()
