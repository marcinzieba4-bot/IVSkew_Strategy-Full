"""Rebuild data/ from the VolVue archive in S3 (no VolVue API needed).

Bucket volvue-archive-905418356298 holds monthly Parquet files of every VolVue field
(volvue/parquet/year=YYYY/month=MM/volvue_YYYY-MM.parquet). Only the columns and tickers
this project uses are read (column projection), from START onward. Credentials come from
the AWS_Key / AWS_Pass environment variables. Prices and the T-bill rate come from Yahoo.

Writes the same files fetch_data.py / fetch_options_data.py wrote:
  data/volvue_skew90.csv, data/volvue_call_iv.csv, data/volvue_spy.csv,
  data/prices.csv, data/tbill.csv
"""
import os

import boto3
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs as pafs
import pyarrow.parquet as pq

from fetch_data import DATA, fetch_yahoo
from universe import ALL_TICKERS, BENCHMARKS

BUCKET = "volvue-archive-905418356298"
PREFIX = "volvue/parquet/"
START = "2018-01"
COLS = ["ticker", "date", "iv_skew_90", "iv_skew_90_perc", "iv_mean_90", "iv_call_20", "iv_call_30",
        "iv_put_20", "iv_put_30", "iv_skew_30", "iv_mean_30"]


def read_archive():
    key, secret = os.environ["AWS_Key"], os.environ["AWS_Pass"]
    s3 = boto3.session.Session(aws_access_key_id=key, aws_secret_access_key=secret).client("s3")
    region = s3.get_bucket_location(Bucket=BUCKET)["LocationConstraint"] or "us-east-1"
    fs = pafs.S3FileSystem(access_key=key, secret_key=secret, region=region)
    keys = sorted(o["Key"] for p in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=PREFIX)
                  for o in p.get("Contents", []) if o["Key"].endswith(".parquet"))
    keys = [k for k in keys if k.split("volvue_")[-1][:7] >= START]
    want = pd.Series(ALL_TICKERS + ["SPY"]).unique().tolist()
    frames = []
    for i, k in enumerate(keys):
        t = pq.read_table(fs.open_input_file(f"{BUCKET}/{k}"), columns=COLS)
        t = t.filter(pc.is_in(t["ticker"], value_set=pa.array(want)))
        frames.append(t.to_pandas())
        if i % 12 == 0:
            print(f"{k.split('volvue_')[-1]}: {len(frames[-1])} rows", flush=True)
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["ticker", "date"])


def main():
    os.makedirs(DATA, exist_ok=True)
    df = read_archive()
    df[["ticker", "date", "iv_skew_90", "iv_skew_90_perc", "iv_mean_90"]].to_csv(
        os.path.join(DATA, "volvue_skew90.csv"), index=False)
    df[["ticker", "date", "iv_call_20", "iv_call_30", "iv_put_20", "iv_put_30"]].to_csv(
        os.path.join(DATA, "volvue_call_iv.csv"), index=False)
    df[df.ticker == "SPY"][["ticker", "date", "iv_skew_30", "iv_skew_90", "iv_mean_30", "iv_put_20", "iv_put_30"]].to_csv(
        os.path.join(DATA, "volvue_spy.csv"), index=False)
    print("VolVue rows", len(df), "| last date", df.date.max().date(), "| tickers", df.ticker.nunique())

    closes = []
    for t in ALL_TICKERS + BENCHMARKS:
        try:
            closes.append(fetch_yahoo(t).rename(t))
        except Exception as e:  # noqa: BLE001
            print("yahoo", t, e)
    px = pd.concat(closes, axis=1).sort_index()
    px[~px.index.duplicated()].to_csv(os.path.join(DATA, "prices.csv"))
    fetch_yahoo("^IRX").rename("IRX").to_csv(os.path.join(DATA, "tbill.csv"))
    print("prices", px.shape, "| last", px.index[-1].date())


if __name__ == "__main__":
    main()
