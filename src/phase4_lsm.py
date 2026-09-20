import numpy as np
import pandas as pd

from phase3_tf_tree import (
    CALL_FIRST,
    FREE_CONV,
    TRIG,
    CPN,
    CR,
    K,
    MAT,
    PAR,
    coupon_dates,
    fr,
    px,
    tf,
    zero,
)


def lsm(asof, sigma, spread, n_paths=40_000, N=150, call=True, restricted=True,
        trig_mult=1.30, seed=0, S0=None):
    asof = pd.Timestamp(asof)
    S0 = float(px[:asof].iloc[-1]) if S0 is None else S0
    row = fr.loc[:asof].iloc[-1]
    T = (MAT - asof).days / 365
    dt = T / N
    r = zero(row, T)
    cpn = {int(round((c - asof).days / 365 / dt)): PAR * CPN / 2 for c in coupon_dates(asof)}
    dr, dc = np.exp(-r * dt), np.exp(-(r + spread) * dt)

    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_paths // 2, N))
    z = np.vstack([z, -z]) * sigma * np.sqrt(dt) + (r - 0.5 * sigma**2) * dt
    S = np.empty((n_paths, N + 1))
    S[:, 0] = S0
    S[:, 1:] = S0 * np.exp(np.cumsum(z, axis=1))

    C = np.full(n_paths, PAR) + cpn.get(N, 0.0)
    E = np.maximum(CR * S[:, N] - PAR, 0.0)
    for i in range(N - 1, 0, -1):
        C = dc * C + cpn.get(i, 0.0)
        E = dr * E
        Si = S[:, i]
        x = Si / K
        date = asof + pd.Timedelta(days=i * dt * 365)
        conv = CR * Si
        A = np.column_stack([np.ones_like(x), x, x**2, x**3, np.maximum(x - 1, 0)])
        cont = A @ np.linalg.lstsq(A, C + E, rcond=None)[0]
        if call and date >= CALL_FIRST:
            w = np.clip((x - (trig_mult - 0.05)) / 0.10, 0, 1) * (cont > np.maximum(PAR, conv))
            C = (1 - w) * C + w * PAR
            E = (1 - w) * E + w * np.maximum(conv - PAR, 0)
            cont = (1 - w) * cont + w * np.maximum(PAR, conv)
        allowed = ((Si >= TRIG) | (date >= FREE_CONV)) if restricted else np.ones(n_paths, bool)
        m = allowed & (conv > cont)
        C = np.where(m, np.minimum(PAR, conv), C)
        E = np.where(m, np.maximum(conv - PAR, 0), E)
    X = dc * C + dr * E
    pair = 0.5 * (X[: n_paths // 2] + X[n_paths // 2:])
    return X.mean() / 10, pair.std() / np.sqrt(n_paths // 2) / 10


if __name__ == "__main__":
    last = px.index[-1]
    spr = fr.loc[:last].iloc[-1]["BAMLC0A4CBBB"] / 100
    cases = {
        "no_call_free": dict(call=False, restricted=False),
        "call_free": dict(call=True, restricted=False),
        "call_restricted": dict(call=True, restricted=True),
    }
    rows = []
    cost = []
    for sig in (0.30, 0.428, 0.55):
        res = {}
        for name, kw in cases.items():
            t = tf(last, sig, spr, N=150, **kw)
            m, se = lsm(last, sig, spr, **kw)
            res[name] = (t, m)
            rows.append(
                dict(
                    vol=sig,
                    case=name,
                    tree=round(t, 2),
                    lsm=round(m, 2),
                    se=round(se, 3),
                    diff=round(m - t, 2),
                )
            )
        cost.append(
            dict(
                vol=sig,
                call_cost_tree=round(res["no_call_free"][0] - res["call_free"][0], 2),
                call_cost_lsm=round(res["no_call_free"][1] - res["call_free"][1], 2),
            )
        )
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv("data/processed/uber_lsm_results.csv", index=False)
    print()
    print(pd.DataFrame(cost).to_string(index=False))
    pd.DataFrame(cost).to_csv("data/processed/uber_lsm_call_cost.csv", index=False)

    convergence = []
    for steps in (75, 150, 300):
        tree_value = tf(last, 0.428, spr, N=steps, call=True, restricted=True)
        lsm_value, lsm_se = lsm(
            last,
            0.428,
            spr,
            N=steps,
            call=True,
            restricted=True,
        )
        convergence.append(
            dict(
                N=steps,
                tree=round(tree_value, 3),
                lsm=round(lsm_value, 3),
                se=round(lsm_se, 3),
                diff=round(lsm_value - tree_value, 3),
            )
        )
    convergence = pd.DataFrame(convergence)
    print("\nconvergence (42.8% vol, call restricted):")
    print(convergence.to_string(index=False))
    convergence.to_csv("data/processed/uber_lsm_convergence.csv", index=False)
