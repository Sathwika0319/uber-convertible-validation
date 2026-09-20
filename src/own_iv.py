import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase2_baseline import K, fr, px, zero
from phase3_tf_tree import tf

asof = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2026-09-18")
option_files = sorted(Path("data/raw/options").glob("UBER_options_*.parquet"))
snap = sys.argv[2] if len(sys.argv) > 2 else str(option_files[-1])
if not option_files and len(sys.argv) <= 2:
    raise FileNotFoundError("No UBER option snapshot found under data/raw/options/")

d = pd.read_parquet(snap)
EXP = "2028-12-15"
T = (pd.Timestamp(EXP) - asof).days / 365
row = fr.ffill().loc[:asof].iloc[-1]
r = zero(row, T)
S = float(px.loc[asof])


def bs_call(S, k, T, r, s):
    d1 = (np.log(S / k) + (r + s * s / 2) * T) / (s * np.sqrt(T))
    return S * norm.cdf(d1) - k * np.exp(-r * T) * norm.cdf(d1 - s * np.sqrt(T))


e = d[(d.expiration == EXP) & (d.option_type == "call")].copy()
e["mid"] = (e.bid + e.ask) / 2
e = e[(e.bid > 0) & (e.ask > e.bid) & ((e.ask - e.bid) / e.mid < 0.15)]
rows = []
for _, x in e.iterrows():
    try:
        rows.append(
            (
                x.strike,
                x.mid,
                brentq(lambda s: bs_call(S, x.strike, T, r, s) - x.mid, 0.05, 2.0),
            )
        )
    except ValueError:
        pass

t = pd.DataFrame(rows, columns=["strike", "mid", "iv"]).sort_values("strike")
print(t.to_string(index=False))

k_iv = float(np.interp(K, t.strike, t.iv))
print(f"\nS={S:.2f}  T={T:.2f}y  r={r:.3%}  IV interpolated at K={K:.2f}: {k_iv:.1%}")

spr = row["BAMLC0A4CBBB"] / 100
with_call = tf(asof, k_iv, spr, restricted=True)
no_call = tf(asof, k_iv, spr, call=False, restricted=True)
print(f"forward-test model range (dirty % of par): {with_call:.1f} (call at trigger) to {no_call:.1f} (no call)")
