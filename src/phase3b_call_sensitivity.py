import pandas as pd

from phase3_tf_tree import tf, px, fr

last = px.index[-1]
spr = fr.loc[:last].iloc[-1]["BAMLC0A4CBBB"] / 100
rows = []
for sig in (0.30, 0.40, 0.50):
    base = tf(last, sig, spr, N=400, call=False)
    row = {"vol": sig, "no_call_price": round(base, 1)}
    for m in (1.30, 1.50, 1.70):
        row[f"cost@{m:.0%}"] = round(base - tf(last, sig, spr, N=400, trig_mult=m), 2)
    rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))
