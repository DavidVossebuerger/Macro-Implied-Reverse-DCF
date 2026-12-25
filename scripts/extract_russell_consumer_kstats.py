#!/usr/bin/env python3
"""Extract latest KEY_STATS valuation fields for Russell 2000 consumer workbooks."""
from __future__ import annotations
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parent
CONS = ROOT / "russell2000_constituents.csv"
IN_DIR = ROOT / "data/russell2000/pplx_financials_long"
OUT = ROOT / "data/russell2000/consumer_kstats_latest.csv"


def parse_num(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v):
        return float(v)
    return np.nan


def extract_one(args):
    ticker, name, sector, weight_pct, path = args
    if path is None:
        return {"ticker": ticker, "name": name, "sector": sector, "weight_pct": weight_pct,
                "file": "", "status": "MISSING"}
    try:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb["KEY_STATS"]
        rows = list(ws.iter_rows(values_only=True))
        wb.close()
        hdr = rows[0]
        dates = [x for x in hdr[1:] if x is not None]
        latest_idx = len(dates) - 1 if dates else None
        vals = {}
        for row in rows[1:]:
            if not row:
                continue
            lab = str(row[0]).strip() if row[0] is not None else ""
            if lab in {"Market Cap", "Enterprise Value", "- Cash", "+ Debt", "Revenue"}:
                vals[lab] = parse_num(row[1 + latest_idx]) if latest_idx is not None and len(row) > 1 + latest_idx else np.nan
        latest_date = pd.to_datetime(dates[-1]).date().isoformat() if dates else ""
        return {
            "ticker": ticker, "name": name, "sector": sector, "weight_pct": weight_pct,
            "file": str(Path(path).relative_to(ROOT)),
            "status": "OK",
            "latest_kstats_date": latest_date,
            "market_cap_usd_m": vals.get("Market Cap", np.nan),
            "enterprise_value_usd_m": vals.get("Enterprise Value", np.nan),
            "cash_usd_m": vals.get("- Cash", np.nan),
            "debt_usd_m": vals.get("+ Debt", np.nan),
        }
    except Exception as exc:
        return {"ticker": ticker, "name": name, "sector": sector, "weight_pct": weight_pct,
                "file": str(Path(path).relative_to(ROOT)), "status": "ERROR", "error": str(exc)}


def main():
    cons = pd.read_csv(CONS)
    cons = cons[cons["sector"].isin(["Consumer Discretionary", "Consumer Staples"])].copy()
    tasks = []
    for r in cons.itertuples(index=False):
        t = str(r.ticker).strip()
        sym = t.replace("-", ".")
        files = sorted(IN_DIR.glob(f"{sym}_QUARTER_*_FROM_PERPLEXITY.xlsx"))
        if not files:
            files = sorted(IN_DIR.glob(f"{t}_QUARTER_*_FROM_PERPLEXITY.xlsx"))
        tasks.append((t, r.name, r.sector, float(r.weight_pct), str(files[-1]) if files else None))
    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as ex:
        rows = list(ex.map(extract_one, tasks, chunksize=8))
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print("Wrote", OUT, df["status"].value_counts().to_dict(), len(df), flush=True)
    print(df[df["status"] == "OK"]["market_cap_usd_m"].notna().sum(), "with market cap", flush=True)


if __name__ == "__main__":
    main()
