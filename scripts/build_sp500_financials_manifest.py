#!/usr/bin/env python3
"""Build data/sp500/financials_manifest.csv from downloaded Perplexity workbooks.

Mirrors data/financials_manifest.csv (Nasdaq 100) for the S&P 500 run.
Missing workbooks are marked PENDING.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parent
CONSTITUENTS = ROOT / "sp500_constituents.csv"
IN_DIR = ROOT / "data/sp500/pplx_financials"
OUT = ROOT / "data/sp500/financials_manifest.csv"

FIELDS = [
    "ticker", "name", "isin", "status", "requested_from", "requested_to",
    "actual_quarters", "first_actual_date", "last_actual_date",
    "estimate_quarters", "key_stats_nonempty_cells", "revenue_nonempty_quarters",
    "sheets", "file", "error",
]
REQUIRED_SHEETS = {"INCOME_STATEMENT", "BALANCE_SHEET", "CASH_FLOW", "RATIOS"}
FILENAME_RE = re.compile(
    r"^(?P<sym>.+)_QUARTER_(?P<start>\d{4}Q[1-4])_TO_(?P<end>\d{4}Q[1-4])_FROM_PERPLEXITY\.xlsx$"
)


def parse_date(value):
    if value is None:
        return None
    if hasattr(value, "strftime"):
        return value.date() if hasattr(value, "date") else value
    s = str(value).strip()
    if not s:
        return None
    ts = pd.to_datetime(s, errors="coerce")
    return None if pd.isna(ts) else ts.date()


def count_numeric_cells(ws) -> int:
    count = 0
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i == 0:
            continue
        for v in row[1:]:
            if isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v):
                count += 1
    return count


def read_workbook(path: Path, ticker: str):
    m = FILENAME_RE.match(path.name)
    start = m.group("start") if m else ""
    end = m.group("end") if m else ""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheets = wb.sheetnames
    missing = sorted(REQUIRED_SHEETS - set(sheets))
    if missing:
        wb.close()
        raise ValueError(f"missing sheets: {missing}")

    ws_inc = wb["INCOME_STATEMENT"]
    rows = list(ws_inc.iter_rows(values_only=True))
    if len(rows) < 2:
        wb.close()
        raise ValueError("INCOME_STATEMENT is empty")
    header = rows[0]
    dates = []
    for v in header[1:]:
        d = parse_date(v)
        if d is not None:
            dates.append(d)
    rev_vals = None
    rev_labels = [
        "Total Revenues",
        "Total Revenues Before Provision for Credit Losses",
        "Total Revenue",
        "Revenues",
    ]
    for label in rev_labels:
        for row in rows[1:]:
            if row and str(row[0]).strip() == label:
                rev_vals = row[1:1 + len(dates)]
                break
        if rev_vals is not None:
            break
    if rev_vals is None:
        wb.close()
        raise ValueError("Total Revenues row not found")
    rev_num = [
        isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)
        for v in rev_vals
    ]
    actual_quarters = len(dates)
    revenue_nonempty = int(sum(rev_num))
    first_date = dates[0].isoformat() if dates else ""
    last_date = dates[-1].isoformat() if dates else ""
    today = pd.Timestamp.today().date()
    estimate_quarters = sum(1 for d in dates if d > today)
    key_count = count_numeric_cells(wb["KEY_STATS"]) if "KEY_STATS" in sheets else 0
    wb.close()
    if not dates or revenue_nonempty < 4:
        raise ValueError(f"insufficient revenue history: {revenue_nonempty} quarters")
    return {
        "requested_from": start,
        "requested_to": end,
        "actual_quarters": actual_quarters,
        "first_actual_date": first_date,
        "last_actual_date": last_date,
        "estimate_quarters": estimate_quarters,
        "key_stats_nonempty_cells": key_count,
        "revenue_nonempty_quarters": revenue_nonempty,
        "sheets": len(sheets),
        "status": "OK",
        "error": "",
    }


def main() -> None:
    constituents = pd.read_csv(CONSTITUENTS)
    rows = []
    missing = []
    errors = []
    for row in constituents.itertuples(index=False):
        ticker = str(row.ticker).strip()
        files = sorted(IN_DIR.glob(f"{ticker}_QUARTER_*_FROM_PERPLEXITY.xlsx"))
        if not files and "-" in ticker:
            files = sorted(IN_DIR.glob(f"{ticker.replace('-', '.')}_QUARTER_*_FROM_PERPLEXITY.xlsx"))
        out = {
            "ticker": ticker,
            "name": row.name,
            "isin": "",
        }
        if not files:
            missing.append(ticker)
            out.update({
                "status": "PENDING", "requested_from": "", "requested_to": "",
                "actual_quarters": "", "first_actual_date": "", "last_actual_date": "",
                "estimate_quarters": "", "key_stats_nonempty_cells": "",
                "revenue_nonempty_quarters": "", "sheets": "", "file": "", "error": "no workbook",
            })
            rows.append(out)
            continue
        path = files[-1]
        try:
            info = read_workbook(path, ticker)
        except Exception as exc:
            errors.append((ticker, str(exc)))
            out.update({
                "status": "ERROR", "requested_from": "", "requested_to": "",
                "actual_quarters": "", "first_actual_date": "", "last_actual_date": "",
                "estimate_quarters": "", "key_stats_nonempty_cells": "",
                "revenue_nonempty_quarters": "", "sheets": "", "file": str(path.relative_to(ROOT)),
                "error": str(exc),
            })
        else:
            out.update(info)
            out["file"] = str(path.relative_to(ROOT))
        rows.append(out)

    df = pd.DataFrame(rows, columns=FIELDS)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8")
    print(f"Wrote {OUT} ({len(df)} rows)")
    print("Status:", df["status"].value_counts().to_dict())
    if missing:
        print(f"PENDING ({len(missing)}): {', '.join(missing[:20])}{' ...' if len(missing) > 20 else ''}")
    if errors:
        print(f"ERRORS ({len(errors)}): {errors[:10]}")


if __name__ == "__main__":
    main()
