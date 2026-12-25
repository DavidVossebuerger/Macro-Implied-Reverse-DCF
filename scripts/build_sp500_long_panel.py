#!/usr/bin/env python3
"""Build manifest and long TTM panel from long-history Perplexity SPX workbooks."""
from __future__ import annotations

import os
import pickle
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parent
CONSTITUENTS = ROOT / "data/constituents/sp500_constituents.csv"
if not CONSTITUENTS.exists():
    CONSTITUENTS = ROOT / "sp500_constituents.csv"
IN_DIR = ROOT / "data/sp500/pplx_financials_long"
MANIFEST_OUT = ROOT / "data/sp500/financials_manifest_long.csv"
PANEL_OUT = ROOT / "data/sp500/history_ttm_panel_long.pkl"
FX_FILE = ROOT / "data/market/fx_rates.csv"
OHLC_DIR = ROOT / "data/sp500/yfinance_ohlc"
REQUESTED_FROM = "2009Q1"
REQUESTED_TO = "2027Q3"

import build_sp500_hybrid_index_history as hist
import build_reverse_dcf_models as b

# extract_one opens ROOT / relfile; set it to the repository root so relative
# manifest paths (data/sp500/pplx_financials_long/...) resolve correctly.
hist.ROOT = ROOT


def parse_date(v):
    if v is None:
        return None
    if hasattr(v, "date"):
        try:
            return v.date()
        except Exception:
            pass
    ts = pd.to_datetime(v, errors="coerce")
    return None if pd.isna(ts) else ts.date()


def count_numeric(ws) -> int:
    count = 0
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i == 0:
            continue
        for v in row[1:]:
            if isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v):
                count += 1
    return count


def inspect_workbook(path: Path, ticker: str) -> dict:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheets = wb.sheetnames
    ws = wb["INCOME_STATEMENT"]
    rows = list(ws.iter_rows(values_only=True))
    header = rows[0]
    dates = [parse_date(v) for v in header[1:]]
    dates = [d for d in dates if d is not None]
    rev_vals = None
    for label in ["Total Revenues", "Total Revenues Before Provision for Credit Losses",
                  "Total Revenue", "Revenues"]:
        for row in rows[1:]:
            if row and str(row[0]).strip() == label:
                rev_vals = row[1:1 + len(dates)]
                break
        if rev_vals is not None:
            break
    key_count = count_numeric(wb["KEY_STATS"]) if "KEY_STATS" in sheets else 0
    wb.close()
    if not dates or rev_vals is None:
        raise ValueError("missing dates or revenue row")
    rev_num = sum(
        1 for v in rev_vals
        if isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)
    )
    today = pd.Timestamp.today().date()
    return {
        "requested_from": REQUESTED_FROM,
        "requested_to": REQUESTED_TO,
        "actual_quarters": len(dates),
        "first_actual_date": dates[0].isoformat(),
        "last_actual_date": dates[-1].isoformat(),
        "estimate_quarters": sum(1 for d in dates if d > today),
        "key_stats_nonempty_cells": key_count,
        "revenue_nonempty_quarters": rev_num,
        "sheets": len(sheets),
        "status": "OK",
        "file": str(path.relative_to(ROOT)),
        "error": "",
    }


def build_manifest() -> pd.DataFrame:
    cons = pd.read_csv(CONSTITUENTS)
    rows = []
    for row in cons.itertuples(index=False):
        ticker = str(row.ticker).strip()
        symbol = ticker.replace("-", ".")
        files = sorted(IN_DIR.glob(f"{symbol}_QUARTER_*_FROM_PERPLEXITY.xlsx"))
        if not files:
            files = sorted(IN_DIR.glob(f"{ticker}_QUARTER_*_FROM_PERPLEXITY.xlsx"))
        base = {"ticker": ticker, "name": row.name, "isin": ""}
        if not files:
            base.update({"status": "MISSING", "error": "no workbook", "file": ""})
            rows.append(base)
            continue
        try:
            base.update(inspect_workbook(files[-1], ticker))
        except Exception as exc:
            base.update({"status": "ERROR", "error": str(exc), "file": str(files[-1].relative_to(ROOT))})
        rows.append(base)
    df = pd.DataFrame(rows)
    cols = ["ticker", "name", "isin", "status", "requested_from", "requested_to",
            "actual_quarters", "first_actual_date", "last_actual_date", "estimate_quarters",
            "key_stats_nonempty_cells", "revenue_nonempty_quarters", "sheets", "file", "error"]
    for c in cols:
        if c not in df.columns:
            df[c] = ""
    df = df[cols]
    df.to_csv(MANIFEST_OUT, index=False)
    return df


def _extract(args):
    ticker, relfile, fx, cutoff = args
    try:
        return hist.extract_one((ticker, relfile, fx, cutoff))
    except Exception as exc:
        return [{"ticker": ticker, "error": str(exc)}]


def main():
    manifest = build_manifest()
    print("Manifest:", MANIFEST_OUT, len(manifest), manifest["status"].value_counts().to_dict(), flush=True)
    ok = manifest[manifest["status"] == "OK"]
    fx_df = pd.read_csv(FX_FILE)
    fx_map = dict(zip(fx_df["currency"], fx_df["usd_per_unit"].astype(float)))
    cutoff_path = OHLC_DIR / "AAPL.csv"
    cutoff = pd.read_csv(cutoff_path, parse_dates=["Date"])["Date"].max() if cutoff_path.exists() else pd.Timestamp.today().normalize()
    tasks = []
    for m in ok.itertuples(index=False):
        fx = fx_map.get(b.REPORTING_CCY.get(m.ticker, "USD"), 1.0)
        tasks.append((m.ticker, m.file, fx, cutoff))
    print(f"Extrahiere {len(tasks)} Ticker (cutoff {cutoff.date()}) ...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        for k, res in enumerate(ex.map(_extract, tasks, chunksize=4), 1):
            rows.extend(res)
            if k % 50 == 0 or k == len(tasks):
                good = sum(1 for r in rows if "error" not in r)
                print(f"  {k}/{len(tasks)} ticker, rows={good}", flush=True)
    errors = [r for r in rows if "error" in r]
    panel = pd.DataFrame([r for r in rows if "error" not in r])
    if "fiscal_date" in panel.columns:
        panel["fiscal_date"] = pd.to_datetime(panel["fiscal_date"])
        panel["avail_date"] = pd.to_datetime(panel["avail_date"])
    with open(PANEL_OUT, "wb") as f:
        pickle.dump(panel, f)
    print("Errors:", len(errors), errors[:5], flush=True)
    if len(panel):
        print("Panel:", panel.shape, "tickers", panel.ticker.nunique(),
              "fiscal", panel.fiscal_date.min().date(), panel.fiscal_date.max().date(),
              "avail", panel.avail_date.min().date(), panel.avail_date.max().date(), flush=True)
        print("obs per ticker describe:", panel.groupby("ticker").size().describe().round(1).to_dict(), flush=True)
    print("Wrote", MANIFEST_OUT, PANEL_OUT, flush=True)


if __name__ == "__main__":
    main()
