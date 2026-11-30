import numpy as np
import pandas as pd
from scipy.optimize import brentq

from phase2_baseline import (
    CPN,
    CR,
    FAIR_VALUES,
    K,
    MAT,
    PAR,
    PRINCIPAL,
    coupon_dates,
    fr,
    price as baseline_price,
    px,
    zero,
)


CALL_FIRST = pd.Timestamp("2026-12-05")
FREE_CONV = pd.Timestamp("2028-09-01")
TRIG = 1.30 * K


def tf_price(
    asof,
    volatility,
    spread,
    N=800,
    call=True,
    restricted=False,
    trig_mult=1.30,
    r_shift=0.0,
    S0=None,
    recovery=None,
):
    asof = pd.Timestamp(asof)
    S0 = float(px.loc[:asof].iloc[-1]) if S0 is None else S0
    row = fr.loc[:asof].iloc[-1]
    time_to_maturity = (MAT - asof).days / 365
    time_step = time_to_maturity / N
    rate = zero(row, time_to_maturity) + r_shift
    up = np.exp(volatility * np.sqrt(time_step))
    down = 1 / up
    probability = (np.exp(rate * time_step) - down) / (up - down)
    discount_equity = np.exp(-rate * time_step)
    if recovery is None:
        discount_cash = np.exp(-(rate + spread) * time_step)
        survival_probability = None
        default_probability = None
    else:
        if not 0.0 <= recovery < 1.0:
            raise ValueError("recovery must be between 0 (inclusive) and 1 (exclusive)")
        if spread < 0.0:
            raise ValueError("spread must be non-negative when recovery is specified")
        hazard_rate = spread / (1.0 - recovery)
        survival_probability = np.exp(-hazard_rate * time_step)
        default_probability = 1.0 - survival_probability
        discount_cash = np.exp(-rate * time_step)
    coupon_steps = {
        int(round((coupon_date - asof).days / 365 / time_step)): PAR * CPN / 2
        for coupon_date in coupon_dates(asof)
    }

    stock = S0 * up ** (N - 2 * np.arange(N + 1))
    cash = np.full(N + 1, PAR) + coupon_steps.get(N, 0.0)
    equity = np.maximum(CR * stock - PAR, 0.0)

    for step in range(N - 1, -1, -1):
        stock = S0 * up ** (step - 2 * np.arange(step + 1))
        expected_cash = probability * cash[:-1] + (1 - probability) * cash[1:]
        if survival_probability is None:
            cash_continuation = discount_cash * expected_cash
        else:
            cash_continuation = discount_cash * (
                survival_probability * expected_cash
                + default_probability * recovery * PAR
            )
        cash_continuation += coupon_steps.get(step, 0.0)
        equity_continuation = discount_equity * (
            probability * equity[:-1] + (1 - probability) * equity[1:]
        )
        if survival_probability is not None:
            equity_continuation *= survival_probability
        date = asof + pd.Timedelta(days=step * time_step * 365)
        conversion_value = CR * stock

        if call and date >= CALL_FIRST:
            Cc = cash_continuation
            Ec = equity_continuation
            conv = conversion_value
            w = np.clip((stock / K - (trig_mult - 0.05)) / 0.10, 0.0, 1.0) * (
                Cc + Ec > np.maximum(PAR, conv)
            )
            Cc = (1 - w) * Cc + w * PAR
            Ec = (1 - w) * Ec + w * np.maximum(conv - PAR, 0.0)
            cash_continuation = Cc
            equity_continuation = Ec

        allowed = (
            np.ones_like(stock, dtype=bool)
            if not restricted
            else (stock >= TRIG) | (date >= FREE_CONV)
        )
        convert = allowed & (
            conversion_value > cash_continuation + equity_continuation
        )
        cash_continuation = np.where(
            convert,
            np.minimum(PAR, conversion_value),
            cash_continuation,
        )
        equity_continuation = np.where(
            convert,
            np.maximum(conversion_value - PAR, 0.0),
            equity_continuation,
        )
        cash, equity = cash_continuation, equity_continuation

    return (cash[0] + equity[0]) / 10


def tf(asof, volatility, spread, N=800, **kwargs):
    return 0.5 * (
        tf_price(asof, volatility, spread, N, **kwargs)
        + tf_price(asof, volatility, spread, N + 1, **kwargs)
    )


if __name__ == "__main__":
    last = px.index[-1]
    volatility = 0.40
    spread = fr.loc[:last].iloc[-1]["BAMLC0A4CBBB"] / 100
    baseline = baseline_price(last, volatility=volatility, spread=spread)["dirty_pct"]
    print(
        "Test 1: no call, free conversion should converge to baseline",
        f"({baseline})",
    )
    for steps in (200, 400, 800, 1600):
        print("  N =", steps, round(tf(last, volatility, spread, steps, call=False), 2))

    print("Test 2 (latest close, 40% vol):")
    print("  no call, free conversion   :", round(tf(last, volatility, spread, call=False), 2))
    print("  call, free conversion      :", round(tf(last, volatility, spread), 2))
    print(
        "  call, restricted conversion:",
        round(tf(last, volatility, spread, restricted=True), 2),
    )

    implied_vol = pd.read_csv("data/processed/uber_convert_implied_vol.csv").set_index("asof")
    rows = []
    for valuation_date, fair_value in FAIR_VALUES.items():
        target = fair_value * 1e9 / PRINCIPAL * 100
        sigma = implied_vol.loc[valuation_date, "iv_mid"]
        date_spread = fr.loc[:valuation_date].iloc[-1]["BAMLC0A4CBBB"] / 100
        no_call = tf(valuation_date, sigma, date_spread, call=False)
        full = tf(valuation_date, sigma, date_spread, restricted=True)
        try:
            features_vol = brentq(
                lambda candidate: tf(
                    valuation_date,
                    candidate,
                    date_spread,
                    N=400,
                    restricted=True,
                )
                - target,
                0.05,
                1.0,
            )
        except ValueError:
            features_vol = np.nan
        rows.append(
            {
                "asof": valuation_date,
                "iv_baseline": sigma,
                "tree_no_call": round(no_call, 1),
                "tree_full": round(full, 1),
                "disclosed": round(target, 1),
                "gap": round(full - target, 1),
                "feature_cost": round(no_call - full, 2),
                "iv_with_features": round(features_vol, 3),
            }
        )
    output = pd.DataFrame(rows)
    print("\n", output.to_string(index=False))
    output.to_csv("data/processed/uber_tree_vs_baseline.csv", index=False)
