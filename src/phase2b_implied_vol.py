import numpy as np
import pandas as pd
from scipy.optimize import brentq

from phase2_baseline import FAIR_VALUES, PRINCIPAL, price


ROUNDING_BAND_POINTS = 2.9


rows = []
for valuation_date, fair_value in FAIR_VALUES.items():
    target = fair_value * 1e9 / PRINCIPAL * 100
    output = {"asof": valuation_date, "disclosed_pct": round(target, 1)}
    for name, target_with_band in (
        ("lo", target - ROUNDING_BAND_POINTS),
        ("mid", target),
        ("hi", target + ROUNDING_BAND_POINTS),
    ):
        try:
            output[f"iv_{name}"] = round(
                brentq(
                    lambda volatility: price(
                        valuation_date,
                        volatility=volatility,
                    )["dirty_pct"]
                    - target_with_band,
                    0.05,
                    1.0,
                ),
                3,
            )
        except ValueError:
            output[f"iv_{name}"] = np.nan
    output["realized60"] = price(valuation_date)["vol"]
    rows.append(output)

result = pd.DataFrame(rows)
result.to_csv("data/processed/uber_convert_implied_vol.csv", index=False)
print(result.to_string(index=False))
