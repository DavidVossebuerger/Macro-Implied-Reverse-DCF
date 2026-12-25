#!/usr/bin/env python3
"""Extract latest TTM FCFF margin drivers for Russell 2000 consumer workbooks."""
from __future__ import annotations
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import openpyxl
import pandas as pd

import build_reverse_dcf_models as b

ROOT = Path(__file__).resolve().parent
CONS = ROOT / "russell2000_constituents.csv"
IN_DIR = ROOT / "data/russell2000/pplx_financials_long"
OUT = ROOT / "data/russell2000/consumer_ttm_drivers.csv"


def one(args):
    ticker, name, sector, weight_pct, path = args
    if path is None:
        return {"ticker": ticker, "name": name, "sector": sector, "weight_pct": weight_pct, "status": "MISSING"}
    try:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        d, inc = b.read_sheet(wb, "INCOME_STATEMENT")
        cd, cf = b.read_sheet(wb, "CASH_FLOW")
        bd, bs = b.read_sheet(wb, "BALANCE_SHEET")
        wb.close()
        n = len(d)
        if n < 4:
            return {"ticker": ticker, "name": name, "sector": sector, "weight_pct": weight_pct, "status": "SHORT"}
        rev = None
        for lab in ["Total Revenues", "Total Revenues Before Provision for Credit Losses", "Total Revenue", "Revenues"]:
            cand = b.get(inc, lab)
            if np.isfinite(cand).any():
                rev = cand; break
        if rev is None:
            return {"ticker": ticker, "name": name, "sector": sector, "weight_pct": weight_pct, "status": "NO_REV"}
        ebit = b.get(inc, "Operating Profit")
        pre = b.get(inc, "Income Before Provision for Income Taxes")
        tax = b.get(inc, "Provision for Income Taxes")
        da = b.align_to_dates(b.get(cf, "Depreciation & Amortization"), cd, d)
        capex = b.align_to_dates(b.get(cf, "Capital Expenditure"), cd, d)
        cfo = b.align_to_dates(b.get(cf, "Cash from Operating Activities"), cd, d)
        tca = b.align_to_dates(b.get(bs, "Total Current Assets"), bd, d)
        cash_bs = b.align_to_dates(b.get(bs, "Total Cash and Cash Equivalents"), bd, d)
        if not np.isfinite(cash_bs).any():
            cash_bs = b.align_to_dates(b.get(bs, "Cash and Cash Equivalents"), bd, d)
        tcl = b.align_to_dates(b.get(bs, "Total Current Liabilities"), bd, d)
        std = b.align_to_dates(b.get(bs, "Short-Term Debt"), bd, d)
        cpltd = b.align_to_dates(b.get(bs, "Current Portion of Long-Term Debt"), bd, d)
        cplease = b.align_to_dates(b.get(bs, "Current Portion of Leases"), bd, d)
        std0 = np.where(np.isfinite(std), std, 0.0)
        cpltd0 = np.where(np.isfinite(cpltd), cpltd, 0.0)
        cplease0 = np.where(np.isfinite(cplease), cplease, 0.0)
        nwc = (tca - cash_bs) - (tcl - std0 - cpltd0 - cplease0)

        rev_ttm = b.ttm(rev)
        ebit_ttm = b.ttm(ebit)
        pre_ttm = b.ttm(pre)
        tax_ttm = b.ttm(tax)
        da_ttm = b.ttm(np.where(np.isfinite(da), np.abs(da), np.nan))
        capex_ttm = b.ttm(np.where(np.isfinite(capex), np.abs(capex), np.nan))
        cfo_ttm = b.ttm(cfo)
        margins = []
        fcf_cfo = []
        ebit_last = np.nan; tax_last = 0.21; da_last = np.nan; capex_last = np.nan; nwc_last = 0.0
        for j in range(3, n):
            if not (np.isfinite(rev_ttm[j]) and rev_ttm[j] > 0):
                continue
            ebit_m = ebit_ttm[j] / rev_ttm[j] if np.isfinite(ebit_ttm[j]) else np.nan
            if not np.isfinite(ebit_m):
                continue
            tr = 0.21
            if np.isfinite(pre_ttm[j]) and pre_ttm[j] > 0 and np.isfinite(tax_ttm[j]):
                r = tax_ttm[j] / pre_ttm[j]
                if 0 <= r <= 0.6:
                    tr = r
            da_r = da_ttm[j] / rev_ttm[j] if np.isfinite(da_ttm[j]) else 0.0
            cap_r = capex_ttm[j] / rev_ttm[j] if np.isfinite(capex_ttm[j]) else 0.0
            nwc_r = 0.0
            if j >= 4 and np.isfinite(nwc[j]) and np.isfinite(nwc[j - 4]):
                nwc_r = -(nwc[j] - nwc[j - 4]) / rev_ttm[j]
            fcff_m = ebit_m * (1 - tr) + da_r - cap_r + nwc_r
            if np.isfinite(fcff_m):
                margins.append(fcff_m)
                ebit_last, tax_last, da_last, capex_last, nwc_last = ebit_m, tr, da_r, cap_r, nwc_r
            if np.isfinite(cfo_ttm[j]) and np.isfinite(capex_ttm[j]):
                fcf_cfo.append((cfo_ttm[j] - capex_ttm[j]) / rev_ttm[j])
        if not margins:
            return {"ticker": ticker, "name": name, "sector": sector, "weight_pct": weight_pct, "status": "NO_MARGIN"}
        recent = pd.Series(margins[-12:]).clip(-2.0, 2.0)
        latest_raw = margins[-1]
        latest_clipped = float(np.clip(latest_raw, -2.0, 2.0))
        fcf_latest = float(np.clip(fcf_cfo[-1], -1.0, 1.0)) if fcf_cfo else np.nan
        fcf_recent = float(pd.Series(fcf_cfo[-8:]).clip(-1.0, 1.0).mean()) if fcf_cfo else np.nan
        return {
            "ticker": ticker, "name": name, "sector": sector, "weight_pct": weight_pct,
            "status": "OK", "ttm_windows": len(margins),
            "latest_fiscal_date": pd.Timestamp(d[n - 1]).date().isoformat(),
            "rev_ttm_usd_m": float(rev_ttm[n - 1]),
            "fcff_margin_last": latest_clipped, "fcff_margin_last_raw": float(latest_raw),
            "fcff_margin_recent_mean": float(recent.mean()),
            "fcf_cfo_margin_last": fcf_latest, "fcf_cfo_margin_recent_mean": fcf_recent,
            "ebit_margin_last": float(ebit_last), "tax_last": float(tax_last),
            "da_pct_last": float(da_last), "capex_pct_last": float(capex_last), "nwc_pct_last": float(nwc_last),
        }
    except Exception as exc:
        return {"ticker": ticker, "name": name, "sector": sector, "weight_pct": weight_pct, "status": "ERROR", "error": str(exc)}


def main():
    cons = pd.read_csv(CONS)
    cons = cons[cons["sector"].isin(["Consumer Discretionary", "Consumer Staples"])].copy()
    tasks = []
    for r in cons.itertuples(index=False):
        t = str(r.ticker).strip(); sym = t.replace("-", ".")
        files = sorted(IN_DIR.glob(f"{sym}_QUARTER_*_FROM_PERPLEXITY.xlsx")) or sorted(IN_DIR.glob(f"{t}_QUARTER_*_FROM_PERPLEXITY.xlsx"))
        tasks.append((t, r.name, r.sector, float(r.weight_pct), str(files[-1]) if files else None))
    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as ex:
        rows = list(ex.map(one, tasks, chunksize=8))
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print("Wrote", OUT, df["status"].value_counts().to_dict(), flush=True)
    for t in ["LCID", "NEGG", "SERV", "LWAY", "CHEF", "EAT"]:
        print(t, df[df.ticker == t][["status", "fcff_margin_last_raw", "fcff_margin_last", "fcff_margin_recent_mean"]].round(3).to_dict("records"), flush=True)


if __name__ == "__main__":
    main()
