import pandas as pd

from phase2_baseline import FAIR_VALUES, PRINCIPAL
from phase3_tf_tree import fr, tf


iv = pd.read_csv("data/processed/uber_convert_implied_vol.csv").set_index("asof")
rows = []
for date, fair_value in FAIR_VALUES.items():
    disclosed = fair_value * 1e9 / PRINCIPAL * 100
    spread = fr.loc[:date].iloc[-1]["BAMLC0A4CBBB"] / 100
    for premium in (0.0, 0.04):
        volatility = iv.loc[date, "realized60"] + premium
        no_call = tf(date, volatility, spread, N=300, call=False)
        full = tf(date, volatility, spread, N=300, restricted=True)
        rows.append(
            {
                "asof": date,
                "vol_assumption": "realized" if premium == 0 else "realized_plus_4pt",
                "vol": round(volatility, 3),
                "disclosed": round(disclosed, 1),
                "no_call": round(no_call, 1),
                "full": round(full, 1),
                "gap_no_call": round(no_call - disclosed, 1),
                "gap_full": round(full - disclosed, 1),
                "in_band_no_call": abs(no_call - disclosed) <= 2.9,
                "in_band_full": abs(full - disclosed) <= 2.9,
            }
        )

out = pd.DataFrame(rows)
print(out.to_string(index=False))
print("\nshare of dates inside +/-2.9-point band:")
print(out.groupby("vol_assumption")[["in_band_no_call", "in_band_full"]].mean())
out.to_csv("data/processed/uber_external_vol_check.csv", index=False)