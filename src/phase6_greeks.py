from phase3_tf_tree import tf, px, fr
from phase2_baseline import CR

last = px.index[-1]
S = float(px.iloc[-1])
SIG = 0.428
SPR = fr.loc[:last].iloc[-1]["BAMLC0A4CBBB"] / 100


def V(sig=SIG, spr=SPR, S0=S, r_shift=0.0):
    return 10 * tf(last, sig, spr, N=400, restricted=True, S0=S0, r_shift=r_shift)


h = 0.05
v0, vu, vd = V(), V(S0=S * (1 + h)), V(S0=S * (1 - h))
delta = (vu - vd) / (2 * h * S)
gamma = (vu - 2 * v0 + vd) / (h * S) ** 2
print(f"price        {v0/10:.2f}% of par")
print(f"delta        {delta:.2f} shares/bond  (ratio {delta/CR:.2f} of {CR:.2f} conversion shares)")
print(f"gamma        {gamma:.4f} shares per $1 move")
print(f"vega         {(V(sig=SIG + .01) - V(sig=SIG - .01)) / 2 / 10:.3f} pts of par per vol point")
print(f"CS01         {(V(spr=SPR + 1e-4) - v0) / 10:.4f} pts of par per +1bp spread")
print(f"rho          {(V(r_shift=1e-4) - v0) / 10:.4f} pts of par per +1bp rates")
