# IV Skew Sector Strategy

This project backtests 3-week sector baskets built from VolVue 90-day IV skew (`iv_skew_90`) and price action. The universe is the top 20 holdings of XLK, XLY, XLV, XLI, XLC, XLB, XLE, XLP and XLU. Each basket holds at most one name per group per sector: up to 18 longs (G1+G3) and 18 shorts (G2+G4). The book gives each of the 36 slots 1/36 of capital, and empty slots sit in cash.

| Group | Side | Rule (skew in vol pts; 4.0 = 0.04) | Pick per sector |
|---|---|---|---|
| G1 | Long | skew ≤ 4, 20d return > 0, above 50d SMA | strongest 20d return |
| G2 | Short | skew ≤ 4, 20d return < 0, below 50d SMA | weakest 20d return |
| G3 | Long | skew ≥ 5, ≥ 8% below 60d high (pullback advanced) | deepest drawdown |
| G4 | Short | skew ≥ 5, 20d return > 0, within 3% of 60d high | highest skew |

A position is entered at the close after the signal, with 10 bp cost per side. `backtest.py` studies the four groups on a 15-day grid.

**Traded book (since 2026-12-15).** A new basket of the G1+G3 longs starts every 5 trading days and is held 30 (`backtest.HOLD, STEP`), so six baskets overlap, each with 1/6 of capital (18 slots of 1/108). Each long is hedged with an equal-dollar short in its sector ETF. Holdings that leave and enter on the same close are netted. This replaced the single 3-week basket because results on one 15-day calendar depended on the start date (Sharpe 0.43 to 1.08 across the 15 possible calendars). Weekly 6-week baskets give 1.04 to 1.18 across the 5 weekly calendars (`stagger_test.py`, `timing_test.py`).

**Bias checks (`bias_test.py`, output/bias_test.json).** In the site's own model (funded, sector-ETF hedge):
- The traded weekly calendar is the best of the 5 (Sharpe 1.35 vs a median of 1.28). Fixed entry weekdays give 1.17 (Fri) to 1.31 (Tue), the same spread as the calendars, so there is no weekday effect.
- The skew/pullback thresholds are flat: 27 combinations give Sharpe 1.32 to 1.42.
- Every year is positive.
- The big bias is survivorship. The universe is today's top-20 holdings, and the top 5 names make up 38% of P&L. Without the 20 biggest 2018-26 winners, CAGR falls from 12.5% to 7.2% (Sharpe 0.74). It still beats every random book drawn from the same reduced universe (median 2.9%, Sharpe 0.07).
- Read the backtest as an upper bound.

**Point-in-time universes (`pit_universe.py`, `pit_test.py`, output/pit_test.json).** The universe is rebuilt every quarter from the funds' own SEC filings: N-PORT from 2019-09, HTML schedules for 2018-06 to 2019-06, tickers via OpenFIGI. It covers the 40 largest holdings of each sector SPDR at the time (with rank; the book uses the top 20), and the 100 largest SPY holdings. Yahoo prices are checked against the quarter-end prices implied by N-PORT.

Same engine and costs as the traded book, to 2026-10-22:

| Book | CAGR | Sharpe | MaxDD |
|---|---|---|---|
| Sector book, today's lists | 13.1% | 1.43 | |
| Sector book, the real top 20 at the time | 5.2% | 0.49 | -8.1% |
| Random picks from the same universe | 1.0% | -0.64 | |

- Applying the actual Sep-2026 holdings to all history gives 16.2%. Most of the backtest edge is survivorship.
- By leg, point-in-time: G1 (momentum) 2.1%, Sharpe -0.05; G3 (pullbacks) 8.0%, Sharpe 0.58.
- SPX top-100 at the time, hedged with SPY, N names per group: Sharpe 0.31 to 0.37 for N = 2 to 15. With today's top 100 it shows 19-22%.
- **The site book's own picks, split by where each name really ranked in its sector ETF at the time.** 74% were top 20 then; they earn +1.0% vs the ETF per 6-week hold and make 41% of P&L. 13% ranked 21-40 then (+3.5%, 25% of P&L). 13% were not in the ETF's top 40 at all (+4.8%, 34% of P&L): TSLA before its 2020 index entry, TRGP, PLTR, AMD and others. Keeping only the picks that were top 20 at the time gives 6.3% CAGR, Sharpe 0.83.
- **Top 40 per sector at the time.**

  | Variant | CAGR | Sharpe | Random, same pools |
  |---|---|---|---|
  | G1 from ranks 21-40, G3 from top 20 | 5.9% | 0.58 | 2.0% |
  | Both groups from the top 40 | 4.9% | 0.34 | |
  | G1 only, ranks 21-40 | 3.6% | 0.17 | 2.8% |

  The same 40-name rules on the Sep-2026 lists show 11.4%.
- 19 delisted names have no Yahoo prices (XLC 26% and XLE 16% of membership) and are left out. PARA's Yahoo series is another security and is excluded too.

**Mean-reversion leg only (`meanrev_test.py`, output/meanrev_grid.csv, output/meanrev_test.json).** Buy high-skew large caps that have pulled back from their 60-day high, on the point-in-time universes. The grid has 1,440 settings:
- universe: sector top 20 / top 40 with one name per sector, or the SPY top 100 with the 10 best names, hedged with SPY or the stock's own sector ETF;
- skew 4 / 5 / 6;
- pullback -5 / -8 / -12%;
- ranking by deepest pullback or by highest skew;
- hold 10 / 20 / 30 / 60 days;
- exit: none, stop -10% or -20% vs the hedge, exit at recovery to the high, or recovery + stop.

Settings are chosen on 2018-06..2022-06 and judged on 2022-07..2026-10.

| Candidate | CAGR | Sharpe | MaxDD | Sharpe 2018-22 → 2022-26 | Random |
|---|---|---|---|---|---|
| A: best single first-half setting (SPY top 100 with own-sector hedge, skew>=5, -12%, ranked by skew, 30d, exit at recovery) | 5.6% | 0.76 | -7.3% | 1.05 → 0.50 | 1.9% |
| B: best value of each setting on the first half (sector top 20, skew>=6, -12%, deepest first, 60d, exit at recovery) | 7.0% | 0.78 | -7.6% | 0.94 → 0.63 | 2.8% |
| C: region good in both halves, chosen after seeing them (SPY top 100 with own-sector hedge, skew>=5, -12%, deepest first, 30d, no exit) | 7.5% | 0.73 | -10.2% | 0.53 → 1.04 | 2.4% |

What holds in both halves: deeper pullbacks, ranking by deepest pullback, holds of 20-60 days, and the S&P top 100 with own-sector hedges. Stops change little; recovery + stop -10% mainly cuts drawdowns. Only 3-5 names qualify per weekly basket, so on average 26-46% of capital is invested.

**Rule C without the hedge (`meanrev_nohedge.py`, output/meanrev_nohedge.json).** The same longs with no short. "Fixed" keeps 1/10 of a weekly basket per name (cash for the rest). "Full" splits each basket's money over the names found; no name qualifies in 18% of weeks. The random books buy random names from the same top 100, in the same weeks and the same numbers.

| Book | CAGR | Vol | Sharpe | MaxDD | Beta | Alpha vs SPY (t) |
|---|---|---|---|---|---|---|
| Hedged C (own sector ETF) | 7.5% | 6.5% | 0.73 | -10.2% | 0.09 | 3.6% (1.7) |
| Unhedged, fixed 1/10 | 15.9% | 19.3% | 0.72 | -26.7% | 0.77 | 4.1% (0.9) |
| Unhedged, full basket | 19.4% | 23.9% | 0.75 | -30.4% | 1.00 | 5.0% (1.0) |
| Unhedged, full, stop -20% | 19.2% | 21.5% | 0.80 | -26.3% | 0.85 | 6.2% (1.3) |
| SPY buy & hold | 14.8% | 19.0% | 0.68 | -33.7% | 1.00 | 0 |
| Random, fixed (median of 30) | 9.4% | 13.2% | 0.54 | -21.1% | 0.61 | -0.7% |
| Random, full (median of 30) | 10.4% | 18.1% | 0.50 | -29.3% | 0.86 | -2.2% |

The rule beat all 30 random books on CAGR and alpha. Without the hedge the stock-picking alpha stays about the same, 4-6% a year, but it now rides on market-sized swings, so the alpha's t-stat falls to about 1. The Sharpe is only a little above SPY's, and 2024 was -1% against SPY +25%. Rough CFD cost (5% a year on the long notional, no interest on account cash): full basket 1x 14.0% / -31%, 2x 22.9% / -55%. Long-only at 1x is cheaper in real shares than in CFDs.

**Two variants of unhedged C (`meanrev_variants.py`, output/meanrev_variants.json), 2018-06..2026-10-02.**

*1. Trend gate: buy a basket only if SPY closed above its 100-day average.* This hurts. The rule makes its best trades after market sell-offs, and the gate skips exactly those weeks (27% of weeks with names).

| Book | CAGR | Vol | Sharpe | MaxDD | Beta | Alpha (t) | Sharpe 2018-22 → 2022-26 |
|---|---|---|---|---|---|---|---|
| Always | 19.1% | 23.9% | 0.74 | -30.4% | 1.00 | 4.5% (0.9) | 0.58 → 0.97 |
| SPY > SMA100 | 8.7% | 13.0% | 0.50 | -21.0% | 0.38 | 1.6% (0.4) | 0.82 → 0.15 |
| SPY > SMA100, also sell when SPY closes below | 7.5% | 10.7% | 0.48 | -14.4% | 0.18 | 2.8% (0.8) | 0.62 → 0.33 |
| Only weeks with SPY < SMA100 | 12.8% | 16.8% | 0.64 | -26.1% | 0.61 | 2.8% (0.7) | 0.21 → 1.32 |

Gating with SMA 50 / 150 / 200 gives 8.9-10.5% at Sharpe 0.51-0.60. Random top-100 names lose the same way under the gate (11.0% → 5.8%). The gate cuts market exposure in the weeks that pay best.

*2. The DispersionForRetail no-sector DefensiveBook as the hedge* (`defensive_sleeve.py` rebuilds it from that repo's committed daily leg P&L and matches its published 9.8% / 10.6% / 0.93 / -19.2%; output/defensive_nosector_daily.csv). The book is the correlation-gated SPY option book 3.75x, TLT 200-day trend 38% and the TLT straddle 75%. Correlation with C is -0.12 daily and -0.08 monthly.

| Book | CAGR | Vol | Sharpe | MaxDD | Beta | Alpha (t) |
|---|---|---|---|---|---|---|
| Defensive sleeve alone (k=1) | 11.3% | 11.8% | 0.75 | -15.1% | -0.06 | 9.5% (2.3) |
| 50% C / 50% defensive, rebalanced monthly | 15.9% | 12.5% | 1.03 | -18.6% | 0.46 | 6.9% (2.2) |
| 70% C / 30% defensive | 17.4% | 16.5% | 0.89 | -21.6% | 0.67 | 5.9% (1.6) |
| C 100% + defensive stacked at k=1 | 29.5% | 25.4% | 1.04 | -33.9% | 0.95 | 14.0% (2.3) |
| C 100% + defensive stacked at k=0.5 | 24.4% | 23.9% | 0.92 | -30.1% | 0.97 | 9.2% (1.8) |
| SPY | 15.0% | 19.1% | 0.69 | -33.7% | 1.00 | 0 |

The sleeve diversifies C but does not hedge fast crashes. Over Covid (Feb 19 - Mar 23 2020) the sleeve made +0.6% while C lost 30%. In the 2025 tariff drop it lost 2.3% while C lost 15%. It helped in slow declines: Q4 2018 +4.8%, 2022 +5.2%. Stacked, the combined book's worst drawdown is deeper than C's alone. The 50/50 capital split has the best risk-adjusted result. Caveats:
- The sleeve's own numbers come from a long search, and its README expects about two-thirds of them live.
- It needs options and /ZB futures on a portfolio-margin account (about $150k+). A CFD broker cannot hold it.


Weekly routine: `python alphaquery_today.py --check` says whether the last close is a tranche day; if so, `python alphaquery_today.py --equity <PLN> --lev <x> --record` the morning after. `--record` appends the basket to `output/baskets_traded.csv` and prints the basket to close at the same close. It prints whether the signal day is a tranche day and writes the new basket (`output/todays_list.csv`) and the basket that leaves at the same close (`output/todays_exits.csv`, which needs `output/tranches.csv` from a recent `pnl_daily.py` run). Site refresh: `restore_from_s3.py`, `alphaquery_fill_gap.py`, `pnl_daily.py`, `build_pnl.py`, `site_ivskew.py`, `deploy_site.py --dry-run`, then `deploy_site.py`.

```bash
# VolVue API lapsed? rebuild data/ from the S3 archive (AWS_Key / AWS_PASS env vars):
python restore_from_s3.py          # VolVue history 2018 -> 2026-10-22 + Yahoo prices
python alphaquery_today.py         # today's skew from AlphaQuery public pages -> today's G1/G3 list
python alphaquery_fill_gap.py      # fill skew after the archive end from AlphaQuery 3-month charts (exact match to VolVue)
export VOLVUE_API_KEY=...          # GET https://api.volvue.com/query?apiKey=..&format=json&data=<SQL on table `data`>
python fetch_data.py               # VolVue skew + Yahoo adjusted closes -> data/
python backtest.py                 # stats, trades, current basket -> output/
python control_test.py             # dip-buying control by skew bucket
python fetch_options_data.py       # VolVue ATM call IVs (20d/30d) + T-bill yield
python variants.py                 # hedges (sector ETF / SPY), ATM & 30-delta calls, 3-week vs 1-month
python build_report.py             # output/report.html
```

Caveat: the universe is today's list of holdings applied back to 2018, so the results carry survivorship bias. The fairer read is the sector-relative and control tables.

## Implementation variants (`variants.py`)

Keeps the 18 long slots (G1+G3) and tests a sector-ETF or SPY short hedge instead of single-stock shorts. It also tests ATM or 30-delta calls instead of stock (notional-matched and delta-matched sizing), each with a 3-week or 1-month hold. Calls are priced with Black-Scholes on VolVue `iv_call_20` / `iv_call_30`, include a 3% premium spread, and are held to expiry.
