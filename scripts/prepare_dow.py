#!/usr/bin/env python3
"""Prepare the Dow Jones Industrial Average universe for the Reverse-DCF pipeline.

Price-weighted index: weight_pct = price / sum(prices) * 100.
Downloads long daily OHLC via yfinance and the DJIA index history.
Outputs:
- dow_constituents.csv
- data/market/dow_weights.csv
- data/market/DJI.csv
- data/dow/yfinance_ohlc/*.csv
"""
from __future__ import annotations

import io
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

ROOT = Path(__file__).resolve().parent
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120.0 Safari/537.36"}
CONSTITUENTS = ROOT / "dow_constituents.csv"
WEIGHTS = ROOT / "data/market/dow_weights.csv"
DJI_FILE = ROOT / "data/market/DJI.csv"
OHLC_DIR = ROOT / "data/dow/yfinance_ohlc"
START = date(2009, 1, 1)


def fetch_components() -> pd.DataFrame:
    url = "https://en.wikipedia.org/wiki/List_of_Dow_Jones_Industrial_Average_companies"
    r = requests.get(url, headers=UA, timeout=30)
    r.raise_for_status()
    t = pd.read_html(io.StringIO(r.text))[0]
    t = t.rename(columns={"Company": "name", "Symbol": "ticker", "ISIN": "isin", "Sector": "sector",
                          "Date added": "date_added"})
    t["ticker"] = t["ticker"].astype(str).str.strip()
    t["name"] = t["name"].astype(str).str.strip()
    t["sector"] = t["sector"].astype(str).str.strip()
    t = t[["ticker", "name", "isin", "sector", "date_added"]].drop_duplicates("ticker")
    if len(t) != 30:
        raise RuntimeError(f"Expected 30 DJIA components, got {len(t)}")
    return t


def download_ohlc(tickers: list[str]) -> dict[str, pd.DataFrame]:
    end = date.today() + timedelta(days=1)
    raw = yf.download(tickers, start=START.isoformat(), end=end.isoformat(), interval="1d",
                      group_by="ticker", auto_adjust=False, actions=False, threads=True, progress=False)
    OHLC_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for t in tickers:
        if isinstance(raw.columns, pd.MultiIndex):
            if t not in raw.columns.get_level_values(0):
                print("MISSING", t)
                continue
            df = raw[t].copy()
        else:
            df = raw.copy()
        cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
        df = df[[c for c in cols if c in df.columns]].dropna(subset=["Close"])
        if df.empty:
            print("EMPTY", t)
            continue
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        df.to_csv(OHLC_DIR / f"{t}.csv", index_label="Date")
        out[t] = df
        print(f"OHLC {t:6s} {len(df):5d} rows {df.index.min():%Y-%m-%d}..{df.index.max():%Y-%m-%d}")
    return out


def download_dji() -> None:
    raw = yf.download("^DJI", start="1990-01-01", end=(date.today() + timedelta(days=1)).isoformat(),
                      interval="1d", auto_adjust=False, actions=False, threads=False, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw[["Open", "High", "Low", "Close", "Adj Close", "Volume"]].dropna(subset=["Close"])
    raw.index = pd.to_datetime(raw.index).tz_localize(None).normalize()
    raw.to_csv(DJI_FILE, index_label="Date")
    print(f"DJI {len(raw)} rows {raw.index.min():%Y-%m-%d}..{raw.index.max():%Y-%m-%d}")


def main() -> None:
    comp = fetch_components()
    frames = download_ohlc(comp["ticker"].tolist())
    download_dji()
    prices = {t: float(df["Close"].iloc[-1]) for t, df in frames.items()}
    price_date = max(df.index.max() for df in frames.values())
    comp["price_usd"] = comp["ticker"].map(prices)
    # Price-weighted DJIA: weights proportional to share prices.
    comp["weight_pct"] = comp["price_usd"] / comp["price_usd"].sum() * 100.0
    # Shares outstanding via yfinance info (not needed for weighting, used for market cap display).
    shares = {}
    for t in comp["ticker"]:
        try:
            info = yf.Ticker(t).info
            shares[t] = info.get("sharesOutstanding") or float("nan")
        except Exception:
            shares[t] = float("nan")
    comp["shares_outstanding"] = comp["ticker"].map(shares)
    comp["market_cap_usd"] = comp["price_usd"] * comp["shares_outstanding"]
    comp["cik"] = ""
    comp.insert(2, "sector", comp.pop("sector"))
    comp.to_csv(CONSTITUENTS, index=False, encoding="utf-8")

    w = pd.DataFrame({
        "rank": comp["weight_pct"].rank(ascending=False, method="first").astype(int),
        "symbol": comp["ticker"],
        "company": comp["name"],
        "weight_pct": comp["weight_pct"],
        "weight_raw_pct": comp["weight_pct"],
        "price_usd": comp["price_usd"],
        "market_cap_usd": comp["market_cap_usd"],
        "sector": comp["sector"],
        "sub_industry": comp["sector"],
    }).sort_values("weight_pct", ascending=False)
    w.to_csv(WEIGHTS, index=False, encoding="utf-8")
    print(f"Wrote {CONSTITUENTS} and {WEIGHTS} (price date {price_date:%Y-%m-%d}, weight sum {w.weight_pct.sum():.4f}%)")


if __name__ == "__main__":
    main()
