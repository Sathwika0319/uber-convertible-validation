import numpy as np
import pandas as pd

from phase3_tf_tree import fr, px, tf


SIG, REC = 0.428, 0.40
DELTA = 7.49
last = px.index[-1]
S0 = float(px.iloc[-1])
spr0 = fr.loc[:last].iloc[-1]["BAMLC0A4CBBB"] / 100


def V(S, spr):
    return tf(last, SIG, spr, N=300, restricted=True, S0=S)


v0 = V(S0, spr0)
rows = []
for shock in (-0.10, -0.20, -0.30, -0.40, 0.20):
    S1 = S0 * (1 + shock)
    hedged = {}
    for beta in (0.0, 1.0, 2.0):
        spr1 = min(spr0 * (S0 / S1) ** beta, 0.15)
        hedged[beta] = V(S1, spr1) - v0 - DELTA * (S1 - S0) / 10
    rows.append(
        {
            "stock_move": f"{shock:+.0%}",
            "hedged_beta0": round(hedged[0.0], 2),
            "hedged_beta1": round(hedged[1.0], 2),
            "hedged_beta2": round(hedged[2.0], 2),
            "credit_cost_b1": round(hedged[1.0] - hedged[0.0], 2),
            "credit_cost_b2": round(hedged[2.0] - hedged[0.0], 2),
        }
    )

stress = pd.DataFrame(rows)
print(stress.to_string(index=False))
stress.to_csv("data/processed/uber_credit_equity_stress.csv", index=False)

jump = REC * 100 - v0 + DELTA * S0 / 10
print(f"\njump-to-default, delta-hedged: {jump:.1f} pts of par (unhedged {REC * 100 - v0:.1f})")
pd.DataFrame(
    [{
        "spot": S0,
        "value_before_default": v0,
        "recovery_pct": REC * 100,
        "unhedged_jump": REC * 100 - v0,
        "delta_hedged_jump": jump,
    }]
).to_csv("data/processed/uber_default_jump.csv", index=False)
print("Assumptions: BBB index spread proxy, beta is uncalibrated, and sub-0.3-point differences are tree noise.")