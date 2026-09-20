import datetime as dt
import pathlib
import sys

import pandas as pd
import yfinance as yf


TICKER = sys.argv[1] if len(sys.argv) > 1 else "UBER"
output_dir = pathlib.Path("data/raw/options")
output_dir.mkdir(parents=True, exist_ok=True)

captured_at = dt.datetime.now(dt.timezone.utc).isoformat()
ticker = yf.Ticker(TICKER)
expiries = ticker.options
rows = []

for expiration in expiries:
    chain = ticker.option_chain(expiration)
    for option_type, data in (("call", chain.calls), ("put", chain.puts)):
        if data.empty:
            continue
        snapshot = data.copy()
        snapshot.insert(0, "ticker", TICKER)
        snapshot.insert(1, "captured_at", captured_at)
        snapshot.insert(2, "expiration", expiration)
        snapshot.insert(3, "option_type", option_type)
        rows.append(snapshot)

if not rows:
    raise RuntimeError(f"No option-chain rows returned for {TICKER}")

result = pd.concat(rows, ignore_index=True)
output = output_dir / f"{TICKER}_options_{dt.date.today().isoformat()}.parquet"
result.to_parquet(output, index=False)
print("ticker:", TICKER)
print("captured_at:", captured_at)
print("expiries:", len(expiries))
print("last_expiry:", expiries[-1] if expiries else None)
print("rows:", len(result))
print("saved:", output)
