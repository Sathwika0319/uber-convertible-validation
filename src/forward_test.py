import glob
import pathlib

import pandas as pd

from phase2_baseline import fr, price, px


OUTPUT = pathlib.Path("data/processed/uber_forward_test.csv")
OPTION_SNAPSHOT = sorted(glob.glob("data/raw/options/UBER_options_*.parquet"))[-1]
LATEST_PRICE_DATE = px.index[-1]
SPOT = float(px.loc[LATEST_PRICE_DATE])

options = pd.read_parquet(OPTION_SNAPSHOT)
options = options[
    (options["expiration"] == "2028-12-15")
    & options["impliedVolatility"].notna()
]
nearest_strike = float(
    options.loc[(options["strike"] - SPOT).abs().idxmin(), "strike"]
)
atm = options[options["strike"] == nearest_strike]
call_iv = float(atm.loc[atm["option_type"] == "call", "impliedVolatility"].iloc[0])
put_iv = float(atm.loc[atm["option_type"] == "put", "impliedVolatility"].iloc[0])
atm_iv = (call_iv + put_iv) / 2

latest_model = price(LATEST_PRICE_DATE, volatility=atm_iv)
result = pd.DataFrame(
    [
        {
            "valuation_date": LATEST_PRICE_DATE.date(),
            "option_snapshot": OPTION_SNAPSHOT,
            "option_expiry": "2028-12-15",
            "spot": round(SPOT, 2),
            "atm_strike": nearest_strike,
            "call_iv": round(call_iv, 4),
            "put_iv": round(put_iv, 4),
            "atm_iv_used": round(atm_iv, 4),
            "model_dirty_pct": latest_model["dirty_pct"],
            "model_clean_pct": latest_model["clean_pct"],
            "next_10q_fair_value_pct": None,
            "next_10q_accession": None,
        }
    ]
)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(OUTPUT, index=False)
print(result.to_string(index=False))
