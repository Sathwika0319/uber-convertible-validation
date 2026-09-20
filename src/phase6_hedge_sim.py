import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from numpy.polynomial import Polynomial

from phase2_baseline import zero
from phase3_tf_tree import tf, px, fr

SIG_M = 0.428
S0 = float(px.iloc[-1])
SPR = fr.iloc[-1]["BAMLC0A4CBBB"] / 100
R = zero(fr.iloc[-1], 0.25)
dates = pd.bdate_range("2026-09-18", periods=41)
grid = S0 * np.exp(np.linspace(-0.8, 0.8, 121))

print("pricing grid (a minute or two)...")
V = np.array(
    [[10 * tf(d, SIG_M, SPR, N=300, restricted=True, S0=s) for s in grid] for d in dates]
)
lg = np.log(grid)
Vs, D = np.empty_like(V), np.empty_like(V)
for k in range(len(dates)):
    p = Polynomial.fit(lg, V[k], 10)
    Vs[k] = p(lg)
    D[k] = p.deriv(1)(lg) / grid
V = Vs


def simulate(sig_true, freq=1, n_paths=3000, seed=1):
    rng = np.random.default_rng(seed)
    n = len(dates) - 1
    dt = 1 / 252
    lr = (R - 0.5 * sig_true**2) * dt + sig_true * np.sqrt(dt) * rng.standard_normal((n_paths, n))
    S = S0 * np.exp(np.hstack([np.zeros((n_paths, 1)), np.cumsum(lr, axis=1)]))
    inside = (S.min(axis=1) >= grid[0]) & (S.max(axis=1) <= grid[-1])
    print(f"vol {sig_true:.0%}, rebalance {freq}: {1 - inside.mean():.2%} of paths left the value grid")
    S = S[inside]
    n_paths = S.shape[0]
    Vp = np.array([np.interp(S[:, k], grid, V[k]) for k in range(n + 1)]).T
    Dp = np.array([np.interp(S[:, k], grid, D[k]) for k in range(n + 1)]).T
    delta, hedged = Dp[:, 0].copy(), np.zeros(n_paths)
    for k in range(n):
        hedged += (
            Vp[:, k + 1]
            - Vp[:, k]
            - delta * (S[:, k + 1] - S[:, k])
            - R * dt * (Vp[:, k] - delta * S[:, k])
        )
        if (k + 1) % freq == 0:
            delta = Dp[:, k + 1].copy()
    return (Vp[:, -1] - Vp[:, 0]) / 10, hedged / 10


rows = []
for sig in (0.30, SIG_M, 0.55):
    for freq in (1, 5, 40):
        unh, hed = simulate(sig, freq)
        rows.append(
            dict(
                true_vol=sig,
                rebalance_days=freq,
                unhedged_std=unh.std(),
                hedged_mean=hed.mean(),
                hedged_std=hed.std(),
                hedged_p05=np.percentile(hed, 5),
                var_reduction=1 - hed.var() / unh.var(),
            )
        )
out = pd.DataFrame(rows).round(3)
print(out.to_string(index=False))
out.to_csv("data/processed/uber_hedge_sim.csv", index=False)

_, hed = simulate(SIG_M, 1)
plt.hist(hed, bins=60)
plt.xlabel("hedged P&L over 40 days (% of par)")
plt.title("Daily delta hedge, model vol = true vol")
plt.savefig("reports/hedge_pnl_hist.png", dpi=150)
