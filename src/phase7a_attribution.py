import numpy as np
import pandas as pd

from phase2_baseline import CPN, PAR, PRINCIPAL, FAIR_VALUES, zero
from phase3_tf_tree import MAT, fr, px, tf

SIG = 0.428


def state(d):
    d = pd.Timestamp(d)
    row = fr.loc[:d].iloc[-1]
    return {
        "d": d,
        "S": float(px.loc[:d].iloc[-1]),
        "spr": float(row["BAMLC0A4CBBB"]) / 100,
        "row": row,
    }


def V(d, S, spr, r_shift=0.0):
    return tf(d, SIG, spr, N=200, restricted=True, S0=S, r_shift=r_shift)


def coupons(d0, d1):
    n = 0
    for year in range(d0.year, d1.year + 1):
        for month in (6, 12):
            dt = pd.Timestamp(year, month, 1)
            if d0 < dt <= d1:
                n += 1
    return n * PAR * CPN / 2 / 10


dates = list(FAIR_VALUES) + [str(px.index[-1].date())]

rows = []
for a, b in zip(dates[:-1], dates[1:]):
    s0, s1 = state(a), state(b)
    T1 = (MAT - s1["d"]).days / 365
    old_rates = zero(s0["row"], T1) - zero(s1["row"], T1)

    v0 = V(s0["d"], s0["S"], s0["spr"])
    v_time = V(s1["d"], s0["S"], s0["spr"], old_rates)
    v_stk = V(s1["d"], s1["S"], s0["spr"], old_rates)
    v_spr = V(s1["d"], s1["S"], s1["spr"], old_rates)
    v_all = V(s1["d"], s1["S"], s1["spr"])
    cp = coupons(s0["d"], s1["d"])
    total = v_all - v0 + cp

    disc = (
        (FAIR_VALUES[b] - FAIR_VALUES[a]) * 1e9 / PRINCIPAL * 100
        if a in FAIR_VALUES and b in FAIR_VALUES
        else np.nan
    )

    rows.append(
        {
            "start": a,
            "end": b,
            "dS": round(s1["S"] - s0["S"], 2),
            "carry_time": round(v_time - v0 + cp, 2),
            "stock": round(v_stk - v_time, 2),
            "spread": round(v_spr - v_stk, 2),
            "rates": round(v_all - v_spr, 2),
            "model_total": round(total, 2),
            "disclosed": round(disc, 1) if pd.notna(disc) else np.nan,
            "unexplained": round(disc - total, 1) if pd.notna(disc) else np.nan,
        }
    )

out = pd.DataFrame(rows)
print(out.to_string(index=False))

ok = out.dropna(subset=["disclosed"])
if len(ok):
    corr = round(ok["model_total"].corr(ok["disclosed"]), 2)
    stock_corr = round(ok["dS"].corr(ok["disclosed"]), 2)
    print(
        "\ncorr(model_total, disclosed):",
        corr,
        f"(n={len(ok)}, disclosure rounding = +/-5.8 pts on a change)",
    )
    print("corr(dS, disclosed):", stock_corr, "(stock-only benchmark)")
    print("Volatility is held at 42.8% on every date; any vol move is in unexplained.")

out.to_csv("data/processed/uber_pnl_attribution.csv", index=False)
