#!/usr/bin/env python3
"""Download SEC EDGAR companyfacts JSON for all Dow Jones constituents."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
CONSTITUENTS = ROOT / "dow_constituents.csv"
OUT_DIR = ROOT / "data/dow/edgar"
HEADERS = {"User-Agent": "Reverse-DCF-Research research@example.com", "Accept-Encoding": "gzip, deflate"}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    comp = pd.read_csv(CONSTITUENTS)
    r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=HEADERS, timeout=60)
    r.raise_for_status()
    cik_map = {v["ticker"]: str(v["cik_str"]).zfill(10) for v in r.json().values()}
    for t in comp["ticker"]:
        out = OUT_DIR / f"{t}.json"
        if out.exists() and out.stat().st_size > 1000:
            print("SKIP", t)
            continue
        cik = cik_map.get(t)
        if not cik:
            print("NO CIK", t)
            continue
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
        for attempt in range(3):
            try:
                resp = requests.get(url, headers=HEADERS, timeout=120)
                resp.raise_for_status()
                out.write_bytes(resp.content)
                print(f"OK   {t} CIK {cik} {len(resp.content):,} bytes")
                break
            except Exception as e:
                print("RETRY", t, e)
                time.sleep(2 + attempt * 2)
        time.sleep(0.15)


if __name__ == "__main__":
    main()
