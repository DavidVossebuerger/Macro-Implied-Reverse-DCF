#!/usr/bin/env python3
"""Russell 2000 universe from iShares IWM holdings.

Downloads the public iShares holdings CSV, keeps equity holdings, normalizes
Yahoo Finance tickers and writes:
- data/russell2000/iwm_holdings_raw.csv
- russell2000_constituents.csv
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/russell2000/iwm_holdings_raw.csv"
OUT = ROOT / "russell2000_constituents.csv"
URL = "https://www.ishares.com/us/products/239710/ishares-russell-2000-etf/latest-holdings.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36"}


def yahoo_ticker(raw: str) -> str:
    t = str(raw).strip().upper()
    t = re.sub(r"[\s.]+", "-", t)
    t = re.sub(r"-+", "-", t)
    return t


def num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.replace(",", "", regex=False), errors="coerce")


def main() -> None:
    r = requests.get(URL, headers=HEADERS, timeout=60)
    r.raise_for_status()
    RAW.parent.mkdir(parents=True, exist_ok=True)
    RAW.write_text(r.text, encoding="utf-8")
    lines = r.text.splitlines()
    hdr = next(i for i, line in enumerate(lines) if line.startswith("Ticker,"))
    as_of = next((line.split(",", 1)[1].strip('"') for line in lines if line.startswith("Fund Holdings as of")), "")
    df = pd.read_csv(io.StringIO("\n".join(lines[hdr:])), dtype=str)
    df = df[df["Asset Class"].astype(str).str.strip().eq("Equity")].copy()
    df["raw_ticker"] = df["Ticker"].astype(str).str.strip()
    df["ticker"] = df["raw_ticker"].map(yahoo_ticker)
    df["name"] = df["Name"].astype(str).str.strip()
    df["sector"] = df["Sector"].astype(str).str.strip()
    df["location"] = df["Location"].astype(str).str.strip()
    df["exchange"] = df.get("Exchange", "").astype(str).str.strip()
    df["price_usd"] = num(df["Price"])
    df["market_value_usd"] = num(df["Market Value"])
    df["weight_pct"] = num(df["Weight (%)"])
    df["shares"] = num(df.get("Shares", df.get("Quantity", pd.Series(dtype=float))))

    # Doppelklassen / doppelte Zeilen je normalisiertem Yahoo-Ticker zusammenfassen
    agg = df.sort_values("weight_pct", ascending=False).groupby("ticker", as_index=False).agg(
        iwm_ticker=("raw_ticker", "first"),
        name=("name", "first"),
        sector=("sector", "first"),
        location=("location", "first"),
        exchange=("exchange", "first"),
        price_usd=("price_usd", "first"),
        market_value_usd=("market_value_usd", "sum"),
        weight_pct=("weight_pct", "sum"),
        shares=("shares", "sum"),
    )
    agg["rank"] = agg["weight_pct"].rank(ascending=False, method="min").astype(int)
    agg = agg.sort_values("weight_pct", ascending=False).reset_index(drop=True)
    agg["as_of"] = as_of
    cols = ["rank", "ticker", "iwm_ticker", "name", "sector", "location", "exchange",
            "price_usd", "market_value_usd", "weight_pct", "shares", "as_of"]
    agg[cols].to_csv(OUT, index=False, encoding="utf-8")
    print(f"IWM holdings as of {as_of}: {len(df)} equity rows -> {len(agg)} unique tickers")
    print(f"Wrote {OUT}")
    print("Sectors:")
    print(agg.groupby("sector").agg(n=("ticker", "size"), weight=("weight_pct", "sum")).sort_values("weight", ascending=False).to_string())
    print("Normalized special tickers:", agg.loc[agg["iwm_ticker"].str.contains(r"[\s.]", regex=True), ["iwm_ticker", "ticker"]].to_dict("records"))


if __name__ == "__main__":
    main()
