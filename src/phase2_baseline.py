import glob

import numpy as np
import pandas as pd
from scipy.stats import norm


PAR, CR, CPN = 1000.0, 13.7848, 0.00875
K = PAR / CR
MAT = pd.Timestamp("2028-12-01")
PRINCIPAL = 1.725e9

px = pd.read_parquet(sorted(glob.glob("data/raw/UBER_px_*.parquet"))[-1])["Close"]
fr = pd.read_parquet(sorted(glob.glob("data/raw/fred_*.parquet"))[-1]).ffill()
TEN = {
    "DGS1MO": 1 / 12,
    "DGS3MO": 0.25,
    "DGS6MO": 0.5,
    "DGS1": 1,
    "DGS2": 2,
    "DGS3": 3,
    "DGS5": 5,
}


def zero(row, time_to_maturity):
    return np.interp(
        time_to_maturity,
        list(TEN.values()),
        [row[key] / 100 for key in TEN],
    )


def bs_call(spot, strike, time_to_maturity, rate, volatility):
    if time_to_maturity <= 0:
        return max(spot - strike, 0.0)
    d1 = (
        np.log(spot / strike)
        + (rate + volatility**2 / 2) * time_to_maturity
    ) / (volatility * np.sqrt(time_to_maturity))
    d2 = d1 - volatility * np.sqrt(time_to_maturity)
    return spot * norm.cdf(d1) - strike * np.exp(-rate * time_to_maturity) * norm.cdf(d2)


def coupon_dates(asof):
    return [
        pd.Timestamp(year, month, 1)
        for year in range(asof.year, 2029)
        for month in (6, 12)
        if asof < pd.Timestamp(year, month, 1) <= MAT
    ]


def accrued(asof):
    previous_coupon = max(
        pd.Timestamp(year, month, 1)
        for year in (asof.year - 1, asof.year)
        for month in (6, 12)
        if pd.Timestamp(year, month, 1) <= asof
    )
    days = (
        (asof.year - previous_coupon.year) * 360
        + (asof.month - previous_coupon.month) * 30
        + min(asof.day, 30)
        - 1
    )
    return PAR * CPN / 2 * days / 180


def price(asof, volatility=None, spread=None):
    asof = pd.Timestamp(asof)
    spot = float(px.loc[:asof].iloc[-1])
    row = fr.loc[:asof].iloc[-1]
    if volatility is None:
        volatility = np.log(px.loc[:asof]).diff().dropna().iloc[-60:].std() * np.sqrt(252)
    if spread is None:
        spread = float(row["BAMLC0A4CBBB"]) / 100

    cashflows = [(date, PAR * CPN / 2) for date in coupon_dates(asof)]
    cashflows[-1] = (cashflows[-1][0], cashflows[-1][1] + PAR)
    floor = sum(
        cashflow
        * np.exp(
            -(zero(row, (date - asof).days / 365) + spread)
            * (date - asof).days
            / 365
        )
        for date, cashflow in cashflows
    )
    time_to_maturity = (MAT - asof).days / 365
    option = CR * bs_call(
        spot,
        K,
        time_to_maturity,
        zero(row, time_to_maturity),
        volatility,
    )
    dirty = floor + option
    return {
        "asof": asof.date(),
        "S": round(spot, 2),
        "vol": round(float(volatility), 3),
        "spread": round(float(spread), 4),
        "floor": round(floor, 1),
        "option": round(option, 1),
        "dirty_pct": round(dirty / 10, 1),
        "clean_pct": round((dirty - accrued(asof)) / 10, 1),
    }


FAIR_VALUES = {
    "2023-12-31": 1.9,
    "2024-03-31": 2.1,
    "2024-06-30": 2.1,
    "2024-09-30": 2.2,
    "2024-12-31": 1.9,
    "2025-12-31": 2.2,
    "2026-03-31": 2.1,
    "2026-06-30": 2.1,
}


if __name__ == "__main__":
    rows = []
    for valuation_date, fair_value in FAIR_VALUES.items():
        result = price(valuation_date)
        result["disclosed_pct"] = round(fair_value * 1e9 / PRINCIPAL * 100, 1)
        result["gap_pts"] = round(result["dirty_pct"] - result["disclosed_pct"], 1)
        rows.append(result)
    print(pd.DataFrame(rows).to_string(index=False))

    print("\nSensitivity at latest close (dirty % of par):")
    latest = px.index[-1]
    sensitivity = {
        f"vol {volatility:.0%}": [
            price(latest, volatility, spread)["dirty_pct"]
            for spread in (0.005, 0.0095, 0.02, 0.03)
        ]
        for volatility in (0.25, 0.30, 0.35, 0.40, 0.50)
    }
    print(
        pd.DataFrame(
            sensitivity,
            index=["spread 0.5%", "0.95%", "2%", "3%"],
        ).to_string()
    )
