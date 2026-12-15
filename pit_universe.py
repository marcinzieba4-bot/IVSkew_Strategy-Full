"""Point-in-time universes from the funds' own quarterly holdings filed with the SEC.

  sector top 40: the 40 largest holdings (by value, share classes merged) of each of the 9 sector
                 SPDRs the strategy trades, at each quarter end (rank kept: the book uses the top 20)
  SPX top 100:   the 100 largest holdings of SPY at each quarter end

Sources (cached in data/edgar/):
  N-PORT XML, 2019-09-30 onward, every quarter (CUSIP / ISIN -> ticker via OpenFIGI + MANUAL)
  HTML schedules of investments before that: sector funds 2018-06-30 .. 2019-06-30 (N-Q, N-CSR,
  N-CSRS, NPORT-EX), SPY 2018-03-31, 2018-09-30, 2019-03-31, 2019-06-30 (N-30D, NPORT-EX);
  security names -> tickers by matching names seen in N-PORT, + MANUAL_NAMES

A snapshot applies from its quarter end to the next one (the funds publish holdings daily, so the
quarter-end list was public on that date). The first sector snapshot (2018-06-30) also covers June 2018.

Tickers: `ticker` is the Yahoo / current symbol. VolVue stores the symbol valid on each date, so
renamed companies get a dated splice (VV_SPLICE) for their skew history.

Writes output/pit_universe.csv: date, fund, rank, ticker, name, value.
"""
import json
import os
import re
import time

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.join(HERE, "data", "edgar")
OUT = os.path.join(HERE, "output", "pit_universe.csv")
UA = {"User-Agent": "ivskew-research-script research@example.com"}
TRUST, SPY_CIK = 1064641, 884394
SERIES = {"S000062095": "XLC", "S000006408": "XLY", "S000006409": "XLP", "S000006410": "XLE", "S000006411": "XLF",
          "S000006412": "XLV", "S000006413": "XLI", "S000006414": "XLB", "S000051152": "XLRE", "S000006415": "XLK",
          "S000006416": "XLU"}
TRADED = ["XLK", "XLY", "XLV", "XLI", "XLC", "XLB", "XLE", "XLP", "XLU"]
ALL_SECTORS = TRADED + ["XLF", "XLRE"]   # XLF / XLRE lists only give S&P names their sector (for hedging)
FUNDS = {"COMMUNICATION SERVICES": "XLC", "CONSUMER DISCRETIONARY": "XLY", "CONSUMER STAPLES": "XLP", "ENERGY": "XLE",
         "FINANCIAL": "XLF", "HEALTH CARE": "XLV", "INDUSTRIAL": "XLI", "MATERIALS": "XLB", "REAL ESTATE": "XLRE",
         "TECHNOLOGY": "XLK", "UTILITIES": "XLU"}

# CUSIPs / ISINs OpenFIGI does not resolve (delisted, renamed, or simply missing there)
MANUAL = {
    "00130H105": "AES", "00507V109": "ATVI", "037411105": "APA", "040413106": "ANET", "053484101": "AVB",
    "054937107": "TFC", "09247X101": "BLK", "124857202": "PARA", "127097103": "CTRA", "143658300": "CCL",
    "151020104": "CELG", "156700106": "LUMN", "20605P101": "CXO", "25470F104": "WBD", "25470F302": "WBD",
    "25470M109": "DISH", "264411505": "DRE", "26614N102": "DD", "285512109": "EA", "30231G102": "XOM",
    "369604103": "GE", "40414L109": "DOC", "42809H107": "HES", "436106108": "DINO", "438516106": "HON",
    "460690100": "IPG", "487836108": "K", "49177J102": "KVUE", "512807108": "LRCX", "565849106": "MRO",
    "637071101": "NOV", "655044105": "NBL", "682680103": "OKE", "723787107": "PXD", "755111507": "RTN",
    "81211K100": "SEE", "886547108": "TIF", "90184L102": "TWTR", "913017109": "RTX", "92553P201": "VIAB",
    "92556H206": "PARA", "931427108": "WBA", "934423104": "WBD", "96145D105": "WRK",
}
MANUAL_ISIN_BY_NAME = {"Bunge Ltd": "BG", "IHS Markit Ltd": "INFO", "TE Connectivity Ltd": "TEL", "Aon PLC": "AON",
                       "Nielsen Holdings PLC": "NLSN", "Seagate Technology PLC": "STX", "Ingersoll-Rand PLC": "TT",
                       "Allergan PLC": "AGN", "Linde PLC": "LIN", "Aptiv PLC": "APTV", "Amcor PLC": "AMCR",
                       "Mylan NV": "MYL", "Carnival Corp": "CCL", "AMCOR PLC": "AMCR"}
# names in the 2018-19 HTML schedules that never appear in N-PORT (gone before 2019-09-30)
MANUAL_NAMES = {"AMCOR PLC": "AMCR", "Adobe Systems, Inc.": "ADBE", "Aetna, Inc.": "AET", "American Tower Corp. REIT": "AMT",
                "Anadarko Petroleum Corp.": "APC", "Andeavor": "ANDV", "Celanese Corp. Series A": "CE",
                "Crown Castle International Corp. REIT": "CCI", "DowDuPont, Inc.": "DD", "Facebook, Inc. Class": "META",
                "Marriott International, Inc. Class A": "MAR", "Newmont Mining Corp.": "NEM", "Praxair, Inc.": "LIN",
                "Simon Property Group, Inc. REIT": "SPG", "Time Warner, Inc.": "TWX",
                "Twenty-First Century Fox, Inc. Class A": "FOXA",
                # ranks 21-40 (both the HTML and the N-PORT spellings)
                "ANSYS Inc": "ANSS", "Alexion Pharmaceuticals Inc": "ALXN", "Alexion Pharmaceuticals, Inc.": "ALXN",
                "Cerner Corp": "CERN", "Cerner Corp.": "CERN", "Cimarex Energy Co": "XEC", "Cimarex Energy Co.": "XEC",
                "D.R. Horton, Inc.": "DHI", "DXC Technology Co.": "DXC", "Express Scripts Holding Co.": "ESRX",
                "FleetCor Technologies Inc": "CPAY", "FleetCor Technologies, Inc.": "CPAY", "Harris Corp.": "LHX",
                "KLA-Tencor Corp.": "KLAC", "Kansas City Southern": "KSU", "L3 Technologies, Inc.": "LLL",
                "McCormick & Co., Inc.": "MKC", "Newfield Exploration Co.": "NFX", "Red Hat, Inc.": "RHT",
                "Rockwell Collins, Inc.": "COL", "SCANA Corp.": "SCG", "Super Micro Computer Inc": "SMCI",
                "United Continental Holdings, Inc.": "UAL", "Xilinx Inc": "XLNX", "Xilinx, Inc.": "XLNX"}
NOT_STOCK = r"SPDR|Securities Lending|Money Market|Liquidity"
# Yahoo serves another (reused) security under these symbols; checked against the quarter-end
# prices implied by N-PORT (value / shares), which every other series matches up to splits and spin-offs
BAD_YAHOO = {"PARA"}
PREFER = {"GOOGL", "FOXA", "NWSA", "UAA", "BRK.B", "BF.B"}
# VolVue symbol by date for renamed companies: [(symbol, valid until (exclusive)), ..., (symbol, None)]
VV_SPLICE = {
    "RTX": [("UTX", "2020-04-03"), ("RTX", None)], "ELV": [("ANTM", "2022-06-28"), ("ELV", None)],
    "LIN": [("PX", "2018-10-31"), ("LIN", None)], "DD": [("DWDP", "2019-06-03"), ("DD", None)],
    "PARA": [("CBS", "2019-12-05"), ("VIAC", "2022-02-16"), ("PARA", "2025-08-07"), ("PSKY", None)],
    "WBD": [("DISCA", "2022-04-11"), ("WBD", None)], "CTRA": [("COG", "2021-10-01"), ("CTRA", None)],
    "FISV": [("FISV", "2023-06-07"), ("FI", "2025-11-11"), ("FISV", None)],
    "DINO": [("HFC", "2022-03-14"), ("DINO", None)], "LUMN": [("CTL", "2020-09-18"), ("LUMN", None)],
    "TFC": [("BBT", "2019-12-09"), ("TFC", None)], "DOC": [("HCP", "2019-11-05"), ("PEAK", "2024-03-01"), ("DOC", None)],
    "COR": [("ABC", "2023-08-30"), ("COR", None)], "BALL": [("BLL", "2022-05-17"), ("BALL", None)],
    "XYZ": [("SQ", "2025-01-21"), ("XYZ", None)], "TT": [("IR", "2020-03-02"), ("TT", None)],
    "CPAY": [("FLT", "2024-03-25"), ("CPAY", None)], "LHX": [("HRS", "2019-07-01"), ("LHX", None)],
    "BKR": [("BHGE", "2019-10-18"), ("BKR", None)], "MRSH": [("MMC", "2026-01-15"), ("MRSH", None)],
}


def get(url):
    for k in range(5):
        r = requests.get(url, headers=UA, timeout=120)
        if r.status_code == 200:
            time.sleep(0.25)
            return r.text
        time.sleep(2 * (k + 1))
    r.raise_for_status()


def download():
    os.makedirs(C, exist_ok=True)
    for cik in (TRUST, SPY_CIK):
        r = json.loads(get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))["filings"]["recent"]
        for i, form in enumerate(r["form"]):
            acc, rep = r["accessionNumber"][i].replace("-", ""), r["reportDate"][i]
            if form == "NPORT-P":
                p, url = f"{C}/nport_{cik}_{acc}.xml", f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/primary_doc.xml"
            elif form in ("N-Q", "N-CSR", "N-CSRS", "N-30D", "NPORT-EX") and "2018-03-31" <= rep <= "2019-06-30":
                p, url = f"{C}/html_{cik}_{rep}_{form}_{acc}.htm", f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{r['primaryDocument'][i]}"
            else:
                continue
            if not os.path.exists(p):
                open(p, "w").write(get(url))


def parse_nport():
    tag = lambda b, t: (re.search(rf"<{t}>(.*?)</{t}>", b, re.S) or [None, None])[1]
    rows = []
    for f in sorted(os.listdir(C)):
        if not f.startswith("nport_"):
            continue
        x = open(f"{C}/{f}").read()
        fund = "SPY" if f.startswith(f"nport_{SPY_CIK}_") else SERIES.get(tag(x, "seriesId"))
        if fund is None:
            continue
        date = tag(x, "repPdDate")
        for b in re.findall(r"<invstOrSec>(.*?)</invstOrSec>", x, re.S):
            if tag(b, "assetCat") != "EC":
                continue
            isin = re.search(r'<isin value="(.*?)"', b)
            rows.append({"date": date, "fund": fund, "name": tag(b, "name").replace("&amp;", "&"), "cusip": tag(b, "cusip"),
                         "isin": isin.group(1) if isin else None, "value": float(tag(b, "valUSD") or 0)})
    return pd.DataFrame(rows)


def parse_html():
    from lxml import html as LH
    num = lambda s: float(s.replace(",", "").replace("$", "")) if re.fullmatch(r"\$?\s*\d{1,3}(,\d{3})*", s.strip()) else None
    junk = r"TOTAL|Total|COMMON STOCK|—|%|NET ASSETS|Proceeds|Net realized|Net change|Units|Distributions|Dividend|Income|NET REALIZED"
    rows, seen = [], set()
    for f in sorted(os.listdir(C)):
        if not (f.startswith("html_") and f.endswith(".htm")):
            continue
        _, cik, date, form, acc = f[:-4].split("_")
        if (cik, date) in seen or (int(cik) == TRUST and date == "2018-03-31"):
            continue   # one combined document per date; the 2018-03-31 sector report layout does not parse
        seen.add((cik, date))
        doc = LH.fromstring(open(f"{C}/{f}", "rb").read())
        spy = int(cik) == SPY_CIK
        fund, sched = ("SPY", True) if spy else (None, False)
        for el in doc.iter():
            if el.tag in ("p", "div", "font", "b", "span", "u", "td"):
                t = " ".join((el.text or "").split()).upper()
                if "SCHEDULE OF INVESTMENTS" in t:
                    sched = True
                if re.search(r"STATEMENTS? OF ASSETS AND LIABILITIES|STATEMENTS? OF OPERATIONS|FINANCIAL HIGHLIGHTS|"
                             r"CHANGES IN NET ASSETS|NOTES TO FINANCIAL STATEMENTS", t):
                    sched = False
                m = re.match(r"THE (.+?) SELECT SECTOR SPDR FUND$", t)
                if m and m.group(1) in FUNDS and el.tag != "td" and not spy:
                    fund = FUNDS[m.group(1)]
            if el.tag != "tr":
                continue
            if " ".join(el.text_content().split()).upper().startswith("TOTAL INVESTMENTS"):
                sched = False
            if not (fund and sched):
                continue
            cells = [c for c in (" ".join(td.text_content().split()) for td in el.findall("td")) if c and c != "$"]
            if len(cells) >= 3 and num(cells[-1]) and num(cells[-2]) and num(cells[0]) is None:
                name = re.sub(r"(\s*\([a-z]\))+$", "", cells[0]).strip()
                if not re.search(junk, name):
                    rows.append({"date": date, "fund": fund, "name": name, "value": num(cells[-1])})
    h = pd.DataFrame(rows).sort_values("value").drop_duplicates(["date", "fund", "name"], keep="last")
    return h[(h.date < "2019-09-30") & ~h.name.str.contains(NOT_STOCK)]


def figi(ids, kind):
    path = f"{C}/figi_{kind}.json"
    m = json.load(open(path)) if os.path.exists(path) else {}
    todo = [c for c in ids if c not in m]
    for i in range(0, len(todo), 10):
        b = todo[i:i + 10]
        for k in range(6):
            r = requests.post("https://api.openfigi.com/v3/mapping", timeout=60,
                              json=[{"idType": f"ID_{kind.upper()}", "idValue": c, "exchCode": "US"} for c in b])
            if r.status_code == 200:
                break
            time.sleep(15 * (k + 1))
        r.raise_for_status()
        for c, res in zip(b, r.json()):
            m[c] = (res.get("data") or [{}])[0].get("ticker")
        json.dump(m, open(path, "w"))
        time.sleep(2.5)
    return m


def norm(s):
    s = s.lower().replace("&amp;", "&")
    s = re.sub(r"\bclass [a-z]\b|\(the\)|/the\b|\bthe\b", " ", s)
    s = re.sub(r"[^a-z0-9& ]", " ", s)
    s = re.sub(r"\b(inc|corp|corporation|co|company|ltd|plc|nv|incorporated|holdings?|group|cos|sa|ag|lp)\b", " ", s)
    return " ".join(s.split())


def build():
    n = parse_nport()
    foreign = n.cusip.isna() | (n.cusip == "000000000")
    n["key"] = n["cusip"].where(~foreign, n["isin"])
    n["issuer"] = n["cusip"].str[:6].where(~foreign, n["isin"])
    rk = n.groupby(["date", "fund", "issuer"]).value.sum().groupby(["date", "fund"]).rank(ascending=False).rename("rk")
    n = n.join(rk, on=["date", "fund", "issuer"])
    near = ((n.fund == "SPY") & (n.rk <= 150)) | ((n.fund != "SPY") & (n.rk <= 55))
    n = n[near & ((n.fund == "SPY") | n.fund.isin(ALL_SECTORS))]
    foreign = n.cusip.isna() | (n.cusip == "000000000")
    cus = figi(sorted(set(n.loc[~foreign, "cusip"])), "cusip")
    isn = figi(sorted(set(n.loc[foreign, "isin"].dropna())), "isin")
    n = n[~n.name.str.contains(NOT_STOCK)]
    n["ticker"] = [MANUAL.get(k) or (isn.get(k) if f else cus.get(k)) or (MANUAL_ISIN_BY_NAME.get(nm) if f else None)
                   for k, f, nm in zip(n.key, foreign, n.name)]
    n["ticker"] = n.ticker.fillna(n["name"].map(MANUAL_NAMES)).str.replace("/", ".", regex=False)

    h = parse_html()
    by_name = n.dropna(subset=["ticker"]).assign(nn=lambda d: d.name.map(norm)).groupby("nn").ticker.agg(lambda s: s.mode()[0])
    h["nn"] = h.name.map(norm)
    h["ticker"] = [MANUAL_NAMES.get(nm) or by_name.get(nn) for nm, nn in zip(h.name, h.nn)]
    h["issuer"] = h.nn
    allh = pd.concat([n[["date", "fund", "issuer", "ticker", "name", "value"]],
                      h[["date", "fund", "issuer", "ticker", "name", "value"]]], ignore_index=True)

    def top(df, k):
        g = df.groupby("issuer")
        v = g.value.sum()
        best = df.assign(pref=df.ticker.isin(PREFER)).sort_values(["pref", "value"]).groupby("issuer").tail(1).set_index("issuer")
        out = pd.DataFrame({"value": v, "ticker": best.ticker, "name": best.name}).sort_values("value", ascending=False).head(k)
        return out.assign(rank=range(1, len(out) + 1))

    rows = []
    for (d, f), df in allh.groupby(["date", "fund"]):
        if f in ALL_SECTORS or f == "SPY":
            t = top(df, 100 if f == "SPY" else 40)
            rows.append(t.assign(date=d, fund=f))
    u = pd.concat(rows).reset_index(drop=True)[["date", "fund", "rank", "ticker", "name", "value"]]
    return u


def fetch_data(u):
    """Skew (VolVue archive, spliced to current tickers) and Yahoo closes for every universe name.
    Writes data/pit_skew.csv (date x ticker) and data/pit_prices.csv (names not in data/prices.csv)."""
    import restore_from_s3 as rs
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.fs as pafs
    import pyarrow.parquet as pq
    import boto3
    from fetch_data import fetch_yahoo
    tick = sorted(set(u.ticker.dropna()) | {"XLF", "XLRE"})
    syms = sorted({s for t in tick for s, _ in VV_SPLICE.get(t, [(t, None)])})
    key, secret = os.environ["AWS_Key"], os.environ["AWS_Pass"]
    s3 = boto3.session.Session(aws_access_key_id=key, aws_secret_access_key=secret).client("s3")
    fs = pafs.S3FileSystem(access_key=key, secret_key=secret,
                           region=s3.get_bucket_location(Bucket=rs.BUCKET)["LocationConstraint"] or "us-east-1")
    keys = sorted(o["Key"] for p in s3.get_paginator("list_objects_v2").paginate(Bucket=rs.BUCKET, Prefix=rs.PREFIX)
                  for o in p.get("Contents", []) if o["Key"].endswith(".parquet") and o["Key"].split("volvue_")[-1][:7] >= rs.START)
    frames = []
    for k in keys:
        t = pq.read_table(fs.open_input_file(f"{rs.BUCKET}/{k}"), columns=["ticker", "date", "iv_skew_90"])
        frames.append(t.filter(pc.is_in(t["ticker"], value_set=pa.array(syms))).to_pandas())
    v = pd.concat(frames)
    v["date"] = pd.to_datetime(v["date"])
    raw = v.pivot_table(index="date", columns="ticker", values="iv_skew_90")
    out = {}
    for t in tick:
        segs, lo, parts = VV_SPLICE.get(t, [(t, None)]), None, []
        for sym, until in segs:
            if sym in raw:
                s = raw[sym]
                s = s[(s.index >= lo) if lo else s.index == s.index]
                s = s[s.index < until] if until else s
                parts.append(s)
            lo = pd.Timestamp(until) if until else lo
        if parts:
            out[t] = pd.concat(parts)
    pd.DataFrame(out).sort_index().to_csv(os.path.join(HERE, "data", "pit_skew.csv"))
    have = set(pd.read_csv(os.path.join(HERE, "data", "prices.csv"), nrows=1).columns)
    closes, missing = [], []
    for t in tick:
        if t in have or t in BAD_YAHOO:
            continue
        try:
            closes.append(fetch_yahoo(t.replace(".", "-")).rename(t))
        except Exception:  # noqa: BLE001
            missing.append(t)
        time.sleep(0.3)
    px = pd.concat(closes, axis=1).sort_index()
    px[~px.index.duplicated()].to_csv(os.path.join(HERE, "data", "pit_prices.csv"))
    print("skew", len(out), "of", len(tick), "| prices fetched", len(closes), "| no Yahoo data:", " ".join(missing))


def vv_symbol(ticker, date):
    """The VolVue symbol of a (current) ticker on a date."""
    for sym, until in VV_SPLICE.get(ticker, [(ticker, None)]):
        if until is None or str(date)[:10] < until:
            return sym
    return ticker


if __name__ == "__main__":
    download()
    u = build()
    miss = u[u.ticker.isna()]
    if len(miss):
        print("unmapped:\n", miss.groupby(["name"]).agg(first=("date", "min"), funds=("fund", lambda s: ",".join(sorted(set(s))))).to_string())
    u.to_csv(OUT, index=False)
    fetch_data(u)
    print(u.groupby(["date", "fund"]).size().unstack().fillna(0).astype(int).to_string())
