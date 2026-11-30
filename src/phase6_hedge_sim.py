import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from numpy.polynomial import Polynomial

from phase2_baseline import K, zero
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


def simulate(
    sig_true,
    freq=1,
    n_paths=3000,
    seed=1,
    value_surface=V,
    delta_surface=D,
    return_spots=False,
):
    rng = np.random.default_rng(seed)
    n = len(dates) - 1
    dt = 1 / 252
    lr = (R - 0.5 * sig_true**2) * dt + sig_true * np.sqrt(dt) * rng.standard_normal((n_paths, n))
    S = S0 * np.exp(np.hstack([np.zeros((n_paths, 1)), np.cumsum(lr, axis=1)]))
    inside = (S.min(axis=1) >= grid[0]) & (S.max(axis=1) <= grid[-1])
    print(f"vol {sig_true:.0%}, rebalance {freq}: {1 - inside.mean():.2%} of paths left the value grid")
    S = S[inside]
    n_paths = S.shape[0]
    Vp = np.array([np.interp(S[:, k], grid, value_surface[k]) for k in range(n + 1)]).T
    Dp = np.array([np.interp(S[:, k], grid, delta_surface[k]) for k in range(n + 1)]).T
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
    result = (Vp[:, -1] - Vp[:, 0]) / 10, hedged / 10
    if return_spots:
        return result + (S,)
    return result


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

_, hed, matched_spots = simulate(SIG_M, 1, return_spots=True)
mean, std = hed.mean(), hed.std()


def build_surface(call):
    values = np.array(
        [[10 * tf(d, SIG_M, SPR, N=300, call=call, restricted=True, S0=s) for s in grid] for d in dates]
    )
    deltas = np.empty_like(values)
    for k in range(len(dates)):
        p = Polynomial.fit(lg, values[k], 10)
        values[k] = p(lg)
        deltas[k] = p.deriv(1)(lg) / grid
    return values, deltas


V_no_call, D_no_call = build_surface(call=False)
_, hed_no_call = simulate(SIG_M, 1, value_surface=V_no_call, delta_surface=D_no_call)
hist_min = min(hed.min(), hed_no_call.min())
hist_max = max(hed.max(), hed_no_call.max())
hist_bins = np.linspace(hist_min, hist_max, 61)
plt.figure(figsize=(7, 4.5))
plt.hist(hed, bins=hist_bins, color="#176b87", alpha=0.85, edgecolor="white")
plt.xlabel("hedged P&L over 40 days (% of par)")
plt.ylabel("Number of paths")
plt.title("Daily delta hedge, with call, 40 days")
plt.axvline(mean, color="#d1495b", linestyle="--", linewidth=1.5, label=f"mean = {mean:.3f}")
plt.text(
    0.98,
    0.96,
    f"mean = {mean:.3f}\nstd = {std:.3f}",
    transform=plt.gca().transAxes,
    ha="right",
    va="top",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9),
)
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig("reports/hedge_pnl_hist.png", dpi=150)


print(
    "matched-vol histogram p05:"
    f" with_call={np.percentile(hed, 5):.3f},"
    f" no_call={np.percentile(hed_no_call, 5):.3f}"
)
tail = hed <= np.percentile(hed, 5)
path_band = matched_spots.max(axis=1) / K > 1.25
print(
    "call-band exposure among matched-vol paths:"
    f" full_sample={path_band.mean():.2%},"
    f" worst_5pct={path_band[tail].mean():.2%}"
)
plt.figure(figsize=(7, 4.5))
plt.hist(hed_no_call, bins=hist_bins, color="#6c757d", alpha=0.85, edgecolor="white")
plt.xlabel("hedged P&L over 40 days (% of par)")
plt.ylabel("Number of paths")
plt.title("Daily delta hedge, no call, 40 days")
plt.axvline(hed_no_call.mean(), color="#d1495b", linestyle="--", linewidth=1.5)
plt.text(
    0.98,
    0.96,
    f"mean = {hed_no_call.mean():.3f}\nstd = {hed_no_call.std():.3f}",
    transform=plt.gca().transAxes,
    ha="right",
    va="top",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9),
)
plt.tight_layout()
plt.savefig("reports/hedge_pnl_hist_no_call.png", dpi=150)
