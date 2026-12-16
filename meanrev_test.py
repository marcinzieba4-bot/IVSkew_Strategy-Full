"""Mean-reversion leg only: buy large caps whose 90-day IV skew is high and whose price has pulled
back from its recent high; hedge each long with an equal-dollar short. Point-in-time universes only
(pit_universe.py), same costs and funding as the traded book (pit_test.run conventions).

Search grid:
  universe  S20  the 20 largest holdings of each of the 9 sector SPDRs at the time, 1 name per
                 sector, hedged with that sector ETF
            S40  the same with the 40 largest holdings
            X10  the 100 largest SPY holdings at the time, the 10 best names, hedged with SPY
            X10s the same, each hedged with its own sector ETF (XLF / XLRE included)
  skew >= 4 / 5 / 6, pullback from the 60-day high <= -5% / -8% / -12%
  ranking   deepest pullback first, or highest skew first
  hold      10 / 20 / 30 / 60 trading days, a new basket every 5 days (hold/5 overlapping baskets)
  exit      none; stop when the position is -10% or -20% vs its hedge; exit once the stock is back
            within 1% of its 60-day high ("recover"); recover + stop -10%. A rule is checked at the
            close and executed at the next close.

Overfitting guard: settings are ranked on the first half only (2018-06 .. 2022-06); the second half
(2022-07 .. end) is out of sample. The chosen settings are then compared with random picks from the
same universe (same counts, hedge, hold and exit rule) and checked with 20 / 120-day highs.
Writes output/meanrev_grid.csv and output/meanrev_test.json.
"""
import itertools
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

import backtest as bt
import pnl_daily as pdl
import pit_test as pt
from universe import SECTORS

SPLIT = pd.Timestamp("2022-07-01")
ALL_SECTORS = list(SECTORS) + ["XLF", "XLRE"]
UNIS, SKEWS, PBS, KEYS = ("S20", "S40", "X10", "X10s"), (4.0, 5.0, 6.0), (-0.05, -0.08, -0.12), ("dd", "skew")
HOLDS, EXITS = (10, 20, 30, 60), ("none", "stop10", "stop20", "recover", "recover+stop10")


def features(px, skew, high_lb):
    tick = [c for c in px if c not in pdl.ETFS and c not in ("XLF", "XLRE")]
    p = px[tick]
    return {"skew": skew.reindex(columns=tick), "dd": p / p.rolling(high_lb).max() - 1,
            "valid": skew.reindex(columns=tick).notna() & p.rolling(high_lb).count().ge(high_lb)}


def candidates(px, f, u, sig):
    """One row per (signal, universe member) with skew and pullback on the signal date."""
    fc = {c: k for k, c in enumerate(f["skew"].columns)}
    rows = []
    for i in sig:
        d = px.index[i]
        sec_of = {}
        for s in ALL_SECTORS:
            for r, t in pt.snapshot(u, s, d):
                sec_of.setdefault(t, s)
        for s in SECTORS:
            rows += [(i, "sector", s, r, t, s) for r, t in pt.snapshot(u, s, d) if t in fc]
        rows += [(i, "spx", "SPY", r, t, sec_of.get(t, "SPY")) for r, t in pt.snapshot(u, "SPY", d) if t in fc]
    L = pd.DataFrame(rows, columns=["i", "uni", "grp", "rank", "ticker", "sector"])
    ii, jj = L.i.values, L.ticker.map(fc).values
    L["skew"], L["dd"], L["valid"] = f["skew"].values[ii, jj], f["dd"].values[ii, jj], f["valid"].values[ii, jj]
    return L[L["valid"]].drop(columns="valid")


def pool(L, uni):
    if uni == "S20":
        return L[(L.uni == "sector") & (L["rank"] <= 20)]
    if uni == "S40":
        return L[L.uni == "sector"]
    return L[L.uni == "spx"]


def picks(L, uni, thr, pb, key):
    c = pool(L, uni)
    c = c[(c["skew"] >= thr) & (c["dd"] <= pb)].sort_values(["i", key], ascending=[True, key == "dd"])
    c = c.groupby(["i", "grp"]).head(1) if uni.startswith("S") else c.groupby("i").head(10)
    hedge = c.grp if uni.startswith("S") else (c.sector if uni == "X10s" else pd.Series("SPY", index=c.index))
    out = defaultdict(list)
    for i, t, h in zip(c.i, c.ticker, hedge):
        out[i].append((t, h))
    return out


def slots(uni):
    return 9 if uni.startswith("S") else 10


def items(pk, sig, hold, rule, P, cols, DD, fc, n_slots, full=False, cap=1):
    """(entry, exit, stock col, hedge col, weight) for every position, exits moved up by the rule.
    A hedge of None means an unhedged long (hedge col -1). full=True splits each basket's 1/(hold/5)
    of capital over the names found instead of a fixed 1/n_slots per name; cap=k keeps any one name at
    most 1/k of the basket (fewer than k names leave the rest of the basket in cash)."""
    T = P.shape[0]
    m = hold // bt.STEP
    stop = float(rule.split("stop")[1]) / 100 if "stop" in rule else None
    out = []
    for i in sig:
        e = i + 1
        lst = pk.get(i, ())
        w = 1 / (m * max(len(lst), cap)) if full and lst else 1 / (n_slots * m)
        for t, h in lst:
            sc = cols[t]
            hc = -1 if h is None else (cols[h] if np.isfinite(P[e, cols[h]]) else cols["SPY"])
            x = e + hold
            end = min(x, T)
            if rule != "none" and end > e + 1:
                cond = np.zeros(end - e - 1, bool)
                if stop:
                    hr = P[e + 1:end, hc] / P[e, hc] - 1 if hc >= 0 else 0.0
                    cond |= (P[e + 1:end, sc] / P[e, sc] - 1 - hr) <= -stop
                if "recover" in rule:
                    cond |= DD[e + 1:end, fc[t]] >= -0.01
                if cond.any():
                    x = e + 2 + int(np.argmax(cond))
            out.append((e, x, sc, hc, w))
    return out


def run(P, its, dc, t0, rate):
    T, N = P.shape
    Pz = np.nan_to_num(P)
    enter, leave = defaultdict(list), defaultdict(list)
    for k, (e, x, *_rest) in enumerate(its):
        enter[e].append(k)
        if x < T:
            leave[x].append(k)
    H, held, nav, out = np.zeros(N), {}, 1.0, []
    for t in range(t0, T):
        if t > t0:
            nav += H @ (Pz[t] - Pz[t - 1]) + (nav - H @ Pz[t - 1]) * dc[t]
        delta = defaultdict(float)
        for k in leave.get(t, ()):
            sc, qs, hc, qh = held.pop(k)
            H[sc] -= qs
            delta[sc] -= qs
            if hc >= 0:
                H[hc] += qh
                delta[hc] += qh
        for k in enter.get(t, ()):
            _, _, sc, hc, w = its[k]
            qs = nav * w / P[t, sc]
            qh = nav * w / P[t, hc] if hc >= 0 else 0.0
            H[sc] += qs
            delta[sc] += qs
            if hc >= 0:
                H[hc] -= qh
                delta[hc] -= qh
            held[k] = (sc, qs, hc, qh)
        nav -= sum(abs(q) * Pz[t, c] * rate[c] for c, q in delta.items())
        out.append(nav)
    return np.array(out)


def stats(r, rf):
    if len(r) < 20 or r.std() == 0:
        return {"CAGR": np.nan, "Sharpe": np.nan, "MaxDD": np.nan}
    eq = (1 + r).cumprod()
    return {"CAGR": eq.iloc[-1] ** (252 / len(r)) - 1, "Sharpe": (r - rf.reindex(r.index)).mean() / r.std() * np.sqrt(252),
            "MaxDD": (eq / eq.cummax() - 1).min()}


def evaluate(nav, idx, rf):
    r = pd.Series(nav, index=idx).pct_change().fillna(0.0)
    out = {}
    for lab, part in (("all", r), ("IS", r[r.index < SPLIT]), ("OOS", r[r.index >= SPLIT])):
        out.update({f"{lab} {k}": v for k, v in stats(part, rf).items()})
    out["Vol"] = r.std() * np.sqrt(252)
    return out, r


def main():
    rng = np.random.default_rng(5)
    px, skew, u, dcs = pt.load()
    cols = {c: k for k, c in enumerate(px.columns)}
    P, dc = px.values.astype(float), dcs.values
    rate = np.array([pdl.ETF_COST if c in pdl.ETFS or c in ("XLF", "XLRE") else pdl.STOCK_COST for c in px.columns])
    start = int(np.searchsorted(px.index, pd.Timestamp(bt.START)))
    sig = list(range(start, len(px.index) - 1, bt.STEP))
    t0 = sig[0] + 1
    idx = px.index[t0:]

    f = features(px, skew, bt.HIGH_LB)
    fc = {c: k for k, c in enumerate(f["skew"].columns)}
    DD = f["dd"].values
    L = candidates(px, f, u, sig)

    rows = []
    for uni, thr, pb, key in itertools.product(UNIS, SKEWS, PBS, KEYS):
        pk = picks(L, uni, thr, pb, key)
        filled = np.mean([len(pk.get(i, ())) for i in sig]) / slots(uni)
        for hold, rule in itertools.product(HOLDS, EXITS):
            m, _ = evaluate(run(P, items(pk, sig, hold, rule, P, cols, DD, fc, slots(uni)), dc, t0, rate), idx, dcs)
            rows.append({"universe": uni, "skew_min": thr, "pullback": pb, "rank_by": key, "hold": hold,
                         "exit": rule, "slots_filled": filled, **m})
    grid = pd.DataFrame(rows)
    grid.to_csv(os.path.join(bt.OUT, "meanrev_grid.csv"), index=False)

    # choose on the first half only
    best = grid.sort_values("IS Sharpe", ascending=False)
    top = best.head(10)
    pick_cfg = best.iloc[0]
    rho = grid[["IS Sharpe", "OOS Sharpe"]].corr(method="spearman").iloc[0, 1]
    oos_pct = float((grid["OOS Sharpe"] < pick_cfg["OOS Sharpe"]).mean())

    # per dimension: median OOS Sharpe across all other settings (what tends to work out of sample)
    dims = {d: grid.groupby(d)[["IS Sharpe", "OOS Sharpe", "all CAGR"]].median().round(3).reset_index().to_dict("records")
            for d in ("universe", "skew_min", "pullback", "rank_by", "hold", "exit")}

    # candidates: A = best single setting on the first half; B = best value of each setting on the
    # first half (median over the rest of the grid); C = the region that holds in both halves, chosen
    # after seeing the second half (not a clean out-of-sample test)
    ism = {d: grid.groupby(d)["IS Sharpe"].median().idxmax() for d in ("universe", "skew_min", "pullback", "rank_by", "hold", "exit")}
    cands = {
        "A first-half best": dict(uni=pick_cfg.universe, thr=pick_cfg.skew_min, pb=pick_cfg.pullback, key=pick_cfg.rank_by,
                                  hold=int(pick_cfg.hold), rule=pick_cfg.exit),
        "B first-half best per setting": dict(uni=ism["universe"], thr=ism["skew_min"], pb=ism["pullback"], key=ism["rank_by"],
                                              hold=int(ism["hold"]), rule=ism["exit"]),
        "C robust region (seen both halves)": dict(uni="X10s", thr=5.0, pb=-0.12, key="dd", hold=30, rule="none"),
    }
    detail = {}
    for name, cfg in cands.items():
        pk = picks(L, cfg["uni"], cfg["thr"], cfg["pb"], cfg["key"])
        its = items(pk, sig, cfg["hold"], cfg["rule"], P, cols, DD, fc, slots(cfg["uni"]))
        m, r = evaluate(run(P, its, dc, t0, rate), idx, dcs)
        # gross long exposure per day (share of NAV in open longs, at entry weights)
        expo = np.zeros(len(px.index))
        for e, x, _, _, w in its:
            expo[e:min(x, len(expo))] += w
        expo = pd.Series(expo, index=px.index).reindex(r.index)
        cfd = {}
        for lev in (1, 2, 3, 4):   # rough: daily relevered; longs pay 5%, short ETFs earn 3.5%, no interest on equity
            rl = lev * (r - dcs.reindex(r.index)) - lev * expo * (0.05 - 0.035) / 252
            eq = (1 + rl).cumprod()
            cfd[f"{lev}x"] = {"CAGR": eq.iloc[-1] ** (252 / len(rl)) - 1, "MaxDD": (eq / eq.cummax() - 1).min()}
        pl = pool(L, cfg["uni"])
        rnd = []
        for _ in range(10):
            rp = defaultdict(list)
            for i in sig:
                have = pk.get(i, [])
                if not have:
                    continue
                c = pl[pl.i == i]
                if cfg["uni"].startswith("S"):
                    for t, h in have:
                        cc = c[c.grp == h]
                        rp[i].append((cc.ticker.iloc[rng.integers(len(cc))], h))
                else:
                    cc = c.iloc[rng.choice(len(c), size=min(len(have), len(c)), replace=False)]
                    rp[i] = [(t, s if cfg["uni"] == "X10s" else "SPY") for t, s in zip(cc.ticker, cc.sector)]
            rnd.append(evaluate(run(P, items(rp, sig, cfg["hold"], cfg["rule"], P, cols, DD, fc, slots(cfg["uni"])),
                                    dc, t0, rate), idx, dcs)[0])
        detail[name] = {"settings": cfg, **m, "avg long exposure": float(expo.mean()),
                        "avg names per basket": float(np.mean([len(pk.get(i, ())) for i in sig])),
                        "yearly": ((1 + r).groupby(r.index.year).prod() - 1).round(4).to_dict(),
                        "random median of 10": pd.DataFrame(rnd).median().to_dict(), "cfd rough": cfd}
    cfg = cands["C robust region (seen both halves)"]
    lookback = {}
    for lb in (20, 120):
        f2 = features(px, skew, lb)
        L2 = candidates(px, f2, u, sig)
        pk2 = picks(L2, cfg["uni"], cfg["thr"], cfg["pb"], cfg["key"])
        lookback[f"C with {lb}-day high"] = evaluate(run(P, items(pk2, sig, cfg["hold"], cfg["rule"], P, cols, f2["dd"].values,
                                                                  fc, slots(cfg["uni"])), dc, t0, rate), idx, dcs)[0]
    # neighbourhood of C: every hold / exit / skew with the same universe, pullback and ranking
    nb = grid[(grid.universe == "X10s") & (grid.pullback == -0.12) & (grid.rank_by == "dd")]
    out = {"asof": str(px.index[-1].date()), "split": str(SPLIT.date()), "n_configs": len(grid),
           "candidates": detail, "C_other_highs": lookback,
           "C_neighbourhood": nb[["skew_min", "hold", "exit", "all CAGR", "all Sharpe", "IS Sharpe", "OOS Sharpe", "all MaxDD"]].round(3).to_dict("records"),
           "top10_by_first_half": top.round(4).to_dict("records"),
           "spearman_IS_vs_OOS": rho, "chosen_OOS_percentile_in_grid": oos_pct, "by_dimension": dims,
           "grid_median": grid[["all CAGR", "all Sharpe", "IS Sharpe", "OOS Sharpe"]].median().round(3).to_dict()}
    json.dump(out, open(os.path.join(bt.OUT, "meanrev_test.json"), "w"), default=float, indent=1)
    pd.set_option("display.width", 250)
    print(top.round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in out.items() if k != "top10_by_first_half"}, indent=1, default=float))


if __name__ == "__main__":
    main()
