import numpy as np
from scipy.stats import norm

from phase2_baseline import CR, K, MAT, zero
from phase3_tf_tree import tf, px, fr

last = px.index[-1]
S = float(px.iloc[-1])
SIG = 0.428
spr = fr.loc[:last].iloc[-1]["BAMLC0A4CBBB"] / 100
T = (MAT - last).days / 365
r = zero(fr.loc[:last].iloc[-1], T)

d1 = (np.log(S / K) + (r + SIG**2 / 2) * T) / (SIG * np.sqrt(T))
print(
    f"closed form (no call): delta {CR*norm.cdf(d1):.2f}  "
    f"gamma {CR*norm.pdf(d1)/(S*SIG*np.sqrt(T)):.3f}  "
    f"vega {CR*S*norm.pdf(d1)*np.sqrt(T)*0.01/10:.3f}"
)


def V(call, S0=S, sig=SIG):
    return 10 * tf(last, sig, spr, N=400, call=call, restricted=True, S0=S0)


h = 0.05
for call in (False, True):
    vu, v0, vd = V(call, S * (1 + h)), V(call), V(call, S * (1 - h))
    print(
        f"tree call={str(call):5}:  delta {(vu - vd)/(2*h*S):.2f}  gamma {(vu - 2*v0 + vd)/(h*S)**2:.3f}  "
        f"vega {(V(call, sig=SIG + .01) - V(call, sig=SIG - .01))/20:.3f}"
    )
