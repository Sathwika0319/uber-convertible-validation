import time

import pandas as pd
import requests
import yfinance as yf


UA = {"User-Agent": "Sathwika sathwika0319@gmail.com"}  # EDGAR requires this
FTS = "https://efts.sec.gov/LATEST/search-index"


def sec_get(url, **params):
    time.sleep(0.15)  # Stay under 10 requests per second.
    response = requests.get(url, headers=UA, params=params, timeout=30)
    response.raise_for_status()
    return response


def search_converts(
    query,
    forms="424B5,424B3,8-K",
    start="2022-01-01",
    end="2026-09-19",
    max_pages=5,
):
    rows = []
    for page in range(max_pages):
        payload = sec_get(
            FTS,
            q=query,
            forms=forms,
            dateRange="custom",
            startdt=start,
            enddt=end,
            **{"from": page * 100},
        ).json()
        hits = payload["hits"]["hits"]
        if not hits:
            break

        for hit in hits:
            source = hit["_source"]
            rows.append(
                {
                    "company": (
                        source["display_names"][0]
                        if source.get("display_names")
                        else None
                    ),
                    "cik": int(source["ciks"][0]) if source.get("ciks") else None,
                    "form": source.get("form"),
                    "filed": source.get("file_date"),
                    "accession": source.get("adsh"),
                    "doc_id": hit["_id"],
                }
            )
    return pd.DataFrame(rows)


def screen(ticker):
    output = {"ticker": ticker}
    try:
        ticker_data = yf.Ticker(ticker)
        info = ticker_data.info
        expiries = ticker_data.options
        output["mkt_cap_bn"] = (info.get("marketCap") or 0) / 1e9
        output["avg_vol"] = info.get("averageVolume")
        output["div_yield"] = info.get("dividendYield") or 0
        output["n_expiries"] = len(expiries)
        output["max_expiry"] = expiries[-1] if expiries else None
        output["has_options"] = bool(expiries)
    except Exception as error:
        output["error"] = str(error)
    return output


def main():
    queries = [
        '"convertible senior notes due"',
        '"conversion rate" "convertible notes" "capped call"',
    ]
    frames = [search_converts(query) for query in queries]
    raw = pd.concat(frames, ignore_index=True).dropna(subset=["cik"])
    raw.to_parquet("data/raw/edgar_fts_converts.parquet")

    ticker_data = pd.DataFrame(
        sec_get("https://www.sec.gov/files/company_tickers.json").json()
    ).T
    ticker_data["cik"] = ticker_data["cik_str"].astype(int)
    candidates = (
        raw.groupby("cik")
        .agg(
            company=("company", "first"),
            n_filings=("accession", "nunique"),
            last_filed=("filed", "max"),
        )
        .reset_index()
        .merge(ticker_data[["cik", "ticker"]], on="cik", how="inner")
    )
    print(f"{len(candidates)} candidate issuers with tickers")

    screened = pd.DataFrame([screen(ticker) for ticker in candidates["ticker"]])
    data = candidates.merge(screened, on="ticker")

    eligible = data[
        (data["has_options"])
        & (data["n_expiries"] >= 8)
        & (data["mkt_cap_bn"] >= 2)
        & (data["avg_vol"] >= 1_000_000)
    ].sort_values("n_filings", ascending=False)
    eligible.to_csv("data/processed/candidate_issuers.csv", index=False)
    print(
        eligible[
            [
                "ticker",
                "company",
                "mkt_cap_bn",
                "n_expiries",
                "max_expiry",
                "div_yield",
                "last_filed",
            ]
        ].to_string()
    )


if __name__ == "__main__":
    main()