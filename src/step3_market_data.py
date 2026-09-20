import datetime as dt
import os
import pathlib
import sys

import pandas as pd
import yfinance as yf
from fredapi import Fred


T = sys.argv[1] if len(sys.argv) > 1 else "UBER"
raw = pathlib.Path("data/raw")
raw.mkdir(parents=True, exist_ok=True)
today = dt.date.today().isoformat()

# Equity: preserve unadjusted prices for the pricer.
prices = yf.download(T, start="2023-11-01", auto_adjust=False, progress=False)
if isinstance(prices.columns, pd.MultiIndex):
    prices.columns = prices.columns.get_level_values(0)
prices.to_parquet(raw / f"{T}_px_{today}.parquet")

dividends = yf.Ticker(T).dividends
dividends.to_frame("dividend").to_parquet(raw / f"{T}_divs_{today}.parquet")

# Rates and credit proxies from FRED.
fred = Fred(api_key=os.environ["FRED_API_KEY"])
series = [
    "DGS1MO",
    "DGS3MO",
    "DGS6MO",
    "DGS1",
    "DGS2",
    "DGS3",
    "DGS5",
    "DGS7",
    "DGS10",
    "DGS30",
    "SOFR",
    "BAMLC0A4CBBB",
    "BAMLH0A1HYBB",
]
fred_data = pd.concat(
    {
        series_id: fred.get_series(series_id, observation_start="2023-11-01")
        for series_id in series
    },
    axis=1,
)
fred_data.to_parquet(raw / f"fred_{today}.parquet")

print(
    "price rows:",
    len(prices),
    "| first:",
    prices.index[0].date(),
    "| last:",
    prices.index[-1].date(),
)
print(
    "last close:",
    round(float(prices["Close"].iloc[-1]), 2),
    "| dividends on record:",
    len(dividends),
)
print(
    "missing business days in prices:",
    len(pd.bdate_range(prices.index[0], prices.index[-1]).difference(prices.index)),
)
print(fred_data.tail(3).round(2).to_string())
