import numpy as np
from numpy.polynomial import Polynomial

from phase3_tf_tree import tf, px, fr

last = px.index[-1]
SIG = 0.428
spr = fr.loc[:last].iloc[-1]["BAMLC0A4CBBB"] / 100
grid = np.linspace(45, 105, 61)
x = np.log(grid)

for call in (False, True):
    V = np.array([10 * tf(last, SIG, spr, N=400, call=call, restricted=True, S0=s) for s in grid])
    p = Polynomial.fit(x, V, 7)
    res = V - p(x)
    print(f"\ncall={call}: fit residual std {res.std():.3f}, max {abs(res).max():.3f}  ($ per $1000 par)")
    print("    S   delta   gamma")
    for s in (55, 60, 65, 70.5, 75, 80, 85, 90):
        v1, v2 = p.deriv(1)(np.log(s)), p.deriv(2)(np.log(s))
        print(f"{s:5.1f} {v1 / s:7.2f} {(v2 - v1) / s**2:7.3f}")
