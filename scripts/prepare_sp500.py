#!/usr/bin/env python3
"""Prepare the S&P 500 universe for a Reverse-DCF run.

Sources:
- Wikipedia: List of S&P 500 companies (503 constituents, GICS sector, CIK, etc.)
- Slickcharts: S&P 500 weights, prices, market caps

Outputs (kept separate from the Nasdaq 100 run):
- sp500_constituents.csv
- data/market/sp500_weights.csv
- data/sp500/pplx_urls.txt (one Perplexity Finance URL per ticker)
- data/sp500/pplx_financials/ (empty, filled by pplx_finance_scraper.py)
- data/sp500/yfinance_ohlc/ (empty, filled by yfinance_ohlc_downloader.py)
"""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
HEADERS = {"User-Agent": UA}
CONSTITUENTS = ROOT / "sp500_constituents.csv"
WEIGHTS = ROOT / "data/market/sp500_weights.csv"
PPLX_URLS = ROOT / "data/sp500/pplx_urls.txt"
PPLX_DIR = ROOT / "data/sp500/pplx_financials"
OHLC_DIR = ROOT / "data/sp500/yfinance_ohlc"


def fetch_wikipedia() -> pd.DataFrame:
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    response = requests.get(url, headers=HEADERS, timeout=30)
    response.raise_for_status()
    tables = pd.read_html(io.StringIO(response.text))
    if not tables:
        raise RuntimeError("Wikipedia returned no tables")
    df = tables[0].copy()
    required = {"Symbol", "Security", "GICS Sector", "GICS Sub-Industry"}
    if not required.issubset(df.columns):
        raise RuntimeError(f"Wikipedia columns changed: {list(df.columns)}")
    df["ticker"] = df["Symbol"].astype(str).str.strip().str.replace(".", "-", regex=False)
    df["name"] = df["Security"].astype(str).str.strip()
    df["sector"] = df["GICS Sector"].astype(str).str.strip()
    df["sub_industry"] = df["GICS Sub-Industry"].astype(str).str.strip()
    df["headquarters"] = df.get("Headquarters Location", "").astype(str).str.strip()
    df["date_added"] = df.get("Date added", "").astype(str).str.strip()
    df["cik"] = df.get("CIK", "").astype(str).str.strip()
    df["founded"] = df.get("Founded", "").astype(str).str.strip()
    df = df.drop_duplicates("ticker")
    assert len(df) == 503, f"Wikipedia rows: {len(df)}"
    assert df["ticker"].is_unique
    return df


def extract_js_array(html: str, marker: str = "sp500List:[") -> list[dict]:
    start = html.find(marker)
    if start < 0:
        raise RuntimeError("Slickcharts marker sp500List not found")
    start = start + len(marker) - 1
    depth = 0
    in_string = False
    escaped = False
    end = None
    for i in range(start, len(html)):
        ch = html[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
    if end is None:
        raise RuntimeError("Could not find end of sp500List array")
    raw = html[start:end]
    raw = re.sub(r"([{,])(\w+):", r'\1"\2":', raw)
    raw = re.sub(r":\.", ":0.", raw)
    raw = re.sub(r":-\.", ":-0.", raw)
    return json.loads(raw)


def fetch_slickcharts() -> pd.DataFrame:
    url = "https://www.slickcharts.com/sp500"
    response = requests.get(url, headers=HEADERS, timeout=30)
    response.raise_for_status()
    data = extract_js_array(response.text)
    df = pd.DataFrame(data)
    df["ticker"] = df["symbol"].astype(str).str.strip().str.replace(".", "-", regex=False)
    for col in ["lastPrice", "marketCap", "weight", "rank"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if len(df) != 503 or df["ticker"].nunique() != 503:
        raise RuntimeError(f"Slickcharts rows: {len(df)}, unique: {df['ticker'].nunique()}")
    if df["weight"].isna().any():
        raise RuntimeError("Missing Slickcharts weights")
    df["weight_pct"] = df["weight"].astype(float) / df["weight"].sum() * 100.0
    return df


def main() -> None:
    wiki = fetch_wikipedia()
    slick = fetch_slickcharts()

    wiki_set = set(wiki["ticker"])
    slick_set = set(slick["ticker"])
    if wiki_set != slick_set:
        raise RuntimeError(
            f"Ticker mismatch: wikipeda-only={sorted(wiki_set - slick_set)}, "
            f"slickcharts-only={sorted(slick_set - wiki_set)}"
        )

    merged = wiki.merge(
        slick[["ticker", "rank", "name", "lastPrice", "marketCap", "weight", "weight_pct"]],
        on="ticker", how="inner", suffixes=("", "_slick"), validate="one_to_one",
    )
    merged = merged.rename(columns={
        "lastPrice": "price_usd",
        "marketCap": "market_cap_usd",
        "weight": "weight_raw_pct",
    })
    merged = merged.sort_values("weight_raw_pct", ascending=False).reset_index(drop=True)
    merged["weight_rank"] = range(1, len(merged) + 1)

    constituents = merged[[
        "ticker", "name", "cik", "sector", "sub_industry", "headquarters",
        "date_added", "founded", "price_usd", "market_cap_usd",
        "weight_raw_pct", "weight_pct",
    ]].copy()
    constituents.insert(2, "isin", "")
    constituents.to_csv(CONSTITUENTS, index=False, encoding="utf-8")
    print(f"Wrote {CONSTITUENTS} ({len(constituents)} rows)")

    weights = merged[[
        "weight_rank", "ticker", "name", "weight_pct", "weight_raw_pct",
        "price_usd", "market_cap_usd", "sector", "sub_industry",
    ]].rename(columns={"weight_rank": "rank", "ticker": "symbol", "name": "company"})
    weights.to_csv(WEIGHTS, index=False, encoding="utf-8")
    print(f"Wrote {WEIGHTS} ({len(weights)} rows, weight sum {weights['weight_pct'].sum():.6f}%)")

    PPLX_DIR.mkdir(parents=True, exist_ok=True)
    OHLC_DIR.mkdir(parents=True, exist_ok=True)
    # Wider quarter window covers all fiscal calendars (20+ available quarters).
    urls = [
        "https://www.perplexity.ai/finance/"
        f"{t.replace('-', '.')}/financials?period=quarter&fromYear=2021&fromQuarter=4&toYear=2027&toQuarter=3"
        for t in constituents["ticker"]
    ]
    PPLX_URLS.write_text("\n".join(urls) + "\n", encoding="utf-8")
    print(f"Wrote {PPLX_URLS} ({len(urls)} URLs)")

    print("Top 10 weights:")
    print(weights.head(10)[["symbol", "company", "weight_pct"]].to_string(index=False))
    print("Sector counts:")
    print(constituents["sector"].value_counts().to_string())
    print(f"Ticker check: {len(constituents)} unique = {constituents['ticker'].nunique()}")
    print("Special tickers:", constituents.loc[constituents["ticker"].str.contains("-"), "ticker"].tolist())


if __name__ == "__main__":
    main()
