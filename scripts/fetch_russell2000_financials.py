#!/usr/bin/env python3
"""Fetch annual yfinance statements for Russell 2000 constituents.

Caches one JSON per ticker and a fetch manifest. Fields:
revenue, research & development, EBIT, net income, CapEx (absolute), CFO, SBC.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent
CONSTITUENTS = ROOT / "russell2000_constituents.csv"
CACHE_DIR = ROOT / "data/russell2000/yfinance_financials"
MANIFEST = ROOT / "data/russell2000/fetch_manifest.csv"

INCOME_ROWS = {
    "revenue": ["Total Revenue", "Operating Revenue"],
    "rd": ["Research And Development"],
    "ebit": ["EBIT", "Operating Income"],
    "net_income": ["Net Income Common Stockholders", "Net Income"],
}
CF_ROWS = {
    "capex": ["Capital Expenditure", "Capital Expenditure Reported"],
    "cfo": ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"],
    "sbc": ["Stock Based Compensation", "Share Based Compensation"],
}


def pick_row(df: pd.DataFrame, names: list[str], date) -> float | None:
    if df is None or df.empty or date not in df.columns:
        return None
    for name in names:
        if name in df.index:
            v = df.at[name, date]
            if isinstance(v, (int, float, np.integer, np.floating)) and np.isfinite(v):
                return float(v)
    return None


def fetch_one(ticker: str, retries: int = 2) -> dict:
    last_err = ""
    for attempt in range(retries + 1):
        try:
            tk = yf.Ticker(ticker)
            inc = tk.income_stmt
            cf = tk.cashflow
            dates = sorted(set(inc.columns) | set(cf.columns))
            rows = []
            for d in dates:
                rec = {"date": pd.Timestamp(d).date().isoformat()}
                for key, names in INCOME_ROWS.items():
                    rec[key] = pick_row(inc, names, d)
                for key, names in CF_ROWS.items():
                    rec[key] = pick_row(cf, names, d)
                if rec["capex"] is not None:
                    rec["capex"] = abs(rec["capex"])
                rows.append(rec)
            return {"ticker": ticker, "status": "OK" if rows else "EMPTY", "years": len(rows),
                    "error": "", "data": rows}
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"[:200]
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    return {"ticker": ticker, "status": "ERROR", "years": 0, "error": last_err, "data": []}


def safe_name(ticker: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", ticker)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--delay", type=float, default=0.0, help="Sekunden Pause vor jedem Netzwerkabruf (pro Worker)")
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cons = pd.read_csv(CONSTITUENTS)
    tickers = cons["ticker"].astype(str).tolist()
    if args.limit:
        tickers = tickers[: args.limit]

    def task(t: str):
        p = CACHE_DIR / f"{safe_name(t)}.json"
        if p.exists():
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
                if obj.get("status") == "OK" and obj.get("data"):
                    return {"ticker": t, "status": "CACHED", "years": len(obj["data"]), "error": ""}
            except Exception:
                pass
        if args.delay > 0:
            time.sleep(args.delay)
        obj = fetch_one(t)
        p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
        return {"ticker": t, "status": obj["status"], "years": obj["years"], "error": obj["error"]}

    results = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(task, t): t for t in tickers}
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            results.append(res)
            if i % 100 == 0 or i == len(tickers):
                ok = sum(r["status"] in ("OK", "CACHED") for r in results)
                err = sum(r["status"] == "ERROR" for r in results)
                print(f"[{i}/{len(tickers)}] ok={ok} error={err} elapsed={time.time()-t0:.0f}s", flush=True)
    m = pd.DataFrame(results).sort_values("ticker")
    m.to_csv(MANIFEST, index=False, encoding="utf-8")
    print("Status:", m["status"].value_counts().to_dict())
    print("Wrote", MANIFEST)


if __name__ == "__main__":
    main()
