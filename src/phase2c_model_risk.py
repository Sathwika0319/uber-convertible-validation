import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase3_tf_tree import tf


ASOF = pd.Timestamp("2026-09-18")
VOLATILITY = 0.428
SPREAD = 0.0095
BASE_RECOVERY = 0.40
N = 800


def price(
    *,
    volatility=VOLATILITY,
    spread=SPREAD,
    recovery=BASE_RECOVERY,
    trigger=1.30,
    rate_shift=0.0,
):
    return tf(
        ASOF,
        volatility,
        spread,
        N=N,
        restricted=True,
        trig_mult=trigger,
        r_shift=rate_shift,
        recovery=recovery,
    )


def main():
    base = price()
    scenarios = [
        ("Volatility", "37.8%", "47.8%", price(volatility=0.378), price(volatility=0.478)),
        ("Credit spread", "0.45%", "1.45%", price(spread=0.0045), price(spread=0.0145)),
        ("Call trigger", "130%", "170%", price(trigger=1.30), price(trigger=1.70)),
        ("Recovery", "0%", "60%", price(recovery=0.0), price(recovery=0.60)),
        ("Risk-free curve", "-100 bp", "+100 bp", price(rate_shift=-0.01), price(rate_shift=0.01)),
    ]
    output = pd.DataFrame(
        [
            {
                "factor": factor,
                "low_assumption": low_assumption,
                "high_assumption": high_assumption,
                "low_value": low_value,
                "base_value": base,
                "high_value": high_value,
                "low_change": low_value - base,
                "high_change": high_value - base,
                "max_abs_change": max(abs(low_value - base), abs(high_value - base)),
            }
            for (
                factor,
                low_assumption,
                high_assumption,
                low_value,
                high_value,
            ) in scenarios
        ]
    ).sort_values("max_abs_change", ascending=False)
    output.to_csv("data/processed/uber_model_risk_budget.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for y, row in enumerate(output.itertuples()):
        ax.barh(y, row.low_change, color="#d1495b")
        ax.barh(y, row.high_change, color="#176b87")
    ax.set_yticks(range(len(output)), output["factor"])
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(
        xlabel="Change from base value (points of par)",
        title="UBER convertible model-risk budget",
    )
    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color="#d1495b"),
            plt.Rectangle((0, 0), 1, 1, color="#176b87"),
        ],
        labels=["Low assumption", "High assumption"],
        frameon=False,
    )
    fig.text(
        0.01,
        0.01,
        "Fixed 2026-09-18 inputs; one-factor-at-a-time. Call threshold stress is not a change to indenture terms.",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig("reports/fig5_model_risk_tornado.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"Base value: {base:.2f} points of par")
    print(output.to_string(index=False, float_format=lambda value: f"{value:.2f}"))


if __name__ == "__main__":
    main()
