from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


DATA = Path("data/processed")
REPORTS = Path("reports")
REPORTS.mkdir(parents=True, exist_ok=True)
plt.style.use("seaborn-v0_8-whitegrid")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(REPORTS / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


lsm = pd.read_csv(DATA / "uber_lsm_results.csv")
fig, ax = plt.subplots(figsize=(7, 4.5))
case_offsets = {"no_call_free": -0.08, "call_free": 0.0, "call_restricted": 0.08}
for case, group in lsm.groupby("case"):
    x = group["vol"] * 100 + case_offsets[case]
    ax.errorbar(x, group["diff"], yerr=2 * group["se"], fmt="o", label=case)
ax.axhline(0, color="black", linestyle="--", linewidth=1)
ax.set(
    xlabel="Volatility (%)",
    ylabel="LSM - tree (% of par), +/- 2 SE",
    title="Tree versus LSM cross-check",
)
ax.legend(frameon=False)
save(fig, "fig1_tree_vs_lsm.png")

iv = pd.read_csv(DATA / "uber_convert_implied_vol.csv")
iv["asof"] = pd.to_datetime(iv["asof"])
fig, ax = plt.subplots(figsize=(7, 4.5))
iv["group"] = iv["asof"].diff().dt.days.gt(150).cumsum()
for index, (_, group) in enumerate(iv.groupby("group")):
    ax.fill_between(
        group["asof"],
        group["iv_lo"] * 100,
        group["iv_hi"] * 100,
        alpha=0.2,
        label="disclosure rounding range" if index == 0 else None,
    )
ax.plot(iv["asof"], iv["iv_mid"] * 100, marker="o", linestyle="none", label="baseline (no-call) model")
ax.plot(iv["asof"], iv["realized60"] * 100, marker="o", linestyle="none", label="60-day realized vol")
ax.set(xlabel="Valuation date", ylabel="Volatility (%)", title="Implied versus realized volatility")
ax.legend(frameon=False)
fig.autofmt_xdate()
save(fig, "fig2_volatility.png")

hedge = pd.read_csv(DATA / "uber_hedge_sim.csv")
fig, ax = plt.subplots(figsize=(7, 4.5))
for freq, group in hedge.groupby("rebalance_days"):
    ax.plot(group["true_vol"] * 100, group["hedged_std"], marker="o", label=f"every {freq} day")
unhedged = hedge.groupby("true_vol")["unhedged_std"].first()
ax.plot(unhedged.index * 100, unhedged.values, color="black", linestyle="--", label="unhedged")
ax.set(xlabel="True volatility (%)", ylabel="P&L standard deviation (% of par)", title="Delta-hedging risk reduction")
ax.set_yscale("log")
ax.legend(frameon=False)
save(fig, "fig3_hedging_risk.png")

pnl = pd.read_csv(DATA / "uber_pnl_attribution.csv")
pnl["period"] = pnl["start"] + " to " + pnl["end"]
pnl.loc[pnl["period"] == "2024-12-31 to 2025-12-31", "period"] = "2024-12-31 to 2025-12-31\n(4 quarters)"
fig, ax = plt.subplots(figsize=(10, 5))
components = ["carry_time", "stock", "spread", "rates"]
pnl.set_index("period")[components].plot(
    kind="bar",
    stacked=True,
    ax=ax,
    color=["#6c757d", "#176b87", "#d1495b", "#f0a202"],
)
disclosed = pnl.dropna(subset=["disclosed"])
ax.scatter(
    disclosed["period"],
    disclosed["disclosed"],
    color="black",
    marker="D",
    s=28,
    label="disclosed change",
    zorder=5,
)
ax.set(xlabel="Observation period", ylabel="Change in value (% of par)", title="Model P&L attribution")
ax.tick_params(axis="x", rotation=45)
ax.legend(title="Component", frameon=False)
save(fig, "fig4_pnl_attribution.png")

print("saved: fig1_tree_vs_lsm.png, fig2_volatility.png, fig3_hedging_risk.png, fig4_pnl_attribution.png")
