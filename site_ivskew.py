"""Build the public site pages for Long/Short IV Skew (no rules disclosed).

Outputs (under output/site/, mirroring the site root):
  Strategies/LongShortIVSkew/index.html          tear sheet: returns, risk, P&L, monthly table
  Strategies/LongShortIVSkew/signals/index.html  article: current book (open weekly baskets), MTD, YTD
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
from pnl_daily import HOLIDAYS  # noqa: E402  NYSE closures, to project the next entry date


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


def current_book(px):
    """Open tranches at the last close, aggregated by ticker (book A: each long vs its sector ETF)."""
    tr = pd.read_csv(os.path.join(HERE, "output", "tranches.csv"), parse_dates=["signal", "entry", "exit"])
    last = px.index[-1]
    P = json.load(open(os.path.join(HERE, "output", "pnl.json")))
    nav = pd.Series(P["nav"]["A"], index=pd.to_datetime(P["dates"]))
    m = bt.HOLD // bt.STEP
    open_ = tr[(tr.entry <= last) & (tr.exit > last) & (tr.ticker.fillna("") != "")].copy()
    open_["usd"] = [nav.loc[e] / (18 * m) for e in open_.entry]            # $ per slot at entry (NAV 1 at start)
    open_["val"] = open_.usd * [px.at[last, t] / p for t, p in zip(open_.ticker, open_.entry_px)]
    open_["hval"] = open_.usd * [px.at[last, h] / p for h, p in zip(open_.hedge, open_.hedge_entry_px)]
    rows = []
    for t, g in open_.groupby("ticker"):
        g = g.sort_values("entry")
        rows.append({"ticker": t, "sector": g.sector.iloc[-1], "sector_name": SECTOR_NAMES[g.sector.iloc[-1]],
                     "sleeve": SLEEVE[g.group.iloc[-1]], "baskets": len(g), "first_entry": str(g.entry.iloc[0].date()),
                     "last_entry": str(g.entry.iloc[-1].date()), "weight": float(g.val.sum() / nav.loc[last]),
                     "entry_px": round(float((g.usd.sum()) / (g.usd / g.entry_px).sum()), 2),
                     "last_px": round(float(px.at[last, t]), 2),
                     "ret": float(g.val.sum() / g.usd.sum() - 1), "sector_ret": float(g.hval.sum() / g.usd.sum() - 1),
                     "rel": float((g.val.sum() - g.hval.sum()) / g.usd.sum())})
    entries = sorted(open_.entry.unique())
    newest, oldest = pd.Timestamp(entries[-1]), pd.Timestamp(entries[0])
    added = sorted(open_[open_.entry == newest].ticker)
    leaving = sorted(open_[open_.entry == oldest].ticker)
    cbd = pd.offsets.CustomBusinessDay(holidays=HOLIDAYS)
    next_entry = (tr.signal.max() + (bt.STEP + 1) * cbd).date()    # the signal after the last formed one, +1 day
    done = tr[tr.closed].drop_duplicates("signal").sort_values("entry")
    hist = [{"entry": str(r.entry.date()), "exit": str(r.exit.date()), "ret": float(r.tranche_ret),
             "n": int((tr.signal == r.signal).sum())} for r in done.tail(8).itertuples()][::-1]
    return rows, newest, last, next_entry, added, leaving, len(entries), hist, nav


def main():
    os.makedirs(os.path.join(OUT, "Strategies", "LongShortIVSkew", "signals"), exist_ok=True)
    P = json.load(open(os.path.join(HERE, "output", "pnl.json")))
    daily = pd.read_csv(os.path.join(HERE, "output", "pnl_daily.csv"), index_col=0, parse_dates=True)
    rf = pd.read_csv(os.path.join(bt.DATA, "tbill.csv"), index_col=0, parse_dates=True)["IRX"] / 100
    cash = ((1 + rf.reindex(daily.index).ffill().bfill()) ** (1 / 252) - 1)
    risk = {k: risk_stats(daily[k], cash, daily["SPY"]) for k in ("A", "B", "SPY")}

    px, _ = bt.load()
    rows, e, last, next_rebal, added, leaving, n_tr, hist, nav = current_book(px)
    spy_nav = pd.Series(P["nav"]["SPY"], index=nav.index)
    y0 = nav[nav.index < f"{last.year}-01-01"].iloc[-1]
    m0 = nav[nav.index < f"{last.year}-{last.month:02d}-01"].iloc[-1]
    since_entry = nav.loc[last] / nav.loc[e] - 1
    perf = {"basket": since_entry, "basket_spy": spy_nav.loc[last] / spy_nav.loc[e] - 1,
            "mtd": nav.loc[last] / m0 - 1, "ytd": nav.loc[last] / y0 - 1,
            "ytd_spy": spy_nav.loc[last] / spy_nav[spy_nav.index < f"{last.year}-01-01"].iloc[-1] - 1,
            "inception": nav.loc[last] - 1, "inception_spy": spy_nav.loc[last] - 1,
            "l12m": nav.loc[last] / nav[nav.index <= last - pd.DateOffset(years=1)].iloc[-1] - 1}
    data = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "asof": str(last.date()),
            "entry_date": str(e.date()), "next_rebalance": str(next_rebal), "baskets": n_tr,
            "hold": bt.HOLD, "step": bt.STEP, "added": added, "leaving": leaving,
            "positions": rows, "perf": perf, "history": hist, "risk": risk,
            "inception": P["start"], "pnl": P}
    blob = json.dumps(data, default=float).replace("NaN", "null").replace("</", "<\\/")
    for tpl, dest in (("site_tearsheet.html", ("Strategies", "LongShortIVSkew", "index.html")),
                      ("site_signals.html", ("Strategies", "LongShortIVSkew", "signals", "index.html"))):
        page = open(os.path.join(HERE, tpl)).read().replace("__DATA__", blob)
        open(os.path.join(OUT, *dest), "w").write(page)
    n_m = sum(r["sleeve"] == "Momentum" for r in rows)
    entry = {"status": "awaiting", "signal": {
        "text": f"{len(rows)} longs in {n_tr} weekly baskets vs sector ETFs · {n_m} momentum / {len(rows) - n_m} reversal",
        "as_of": f"{last.date()}T21:00:00+00:00"}}
    json.dump(entry, open(os.path.join(OUT, "desk_entry.json"), "w"), indent=1)
    # the two headline lines on the home-page card (deploy_site.py writes them into the page)
    json.dump({"lines": [[f"Month to date · {last.strftime('%b')}", perf["mtd"]], [f"Year to date · {last.year}", perf["ytd"]]]},
              open(os.path.join(OUT, "desk_card.json"), "w"), indent=1)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in perf.items()}))
    print("book at", last.date(), "|", n_tr, "baskets, newest entered", e.date(), "| next entry", next_rebal,
          "| positions", len(rows), "| added", added, "| leaving next", leaving)
    print(entry["signal"]["text"])


if __name__ == "__main__":
    main()
