#!/usr/bin/env python3
"""Extract KEY_STATS and TTM drivers for Russell 2000 B2B/Tech workbooks."""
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
IN_DIR = ROOT / "data" / "russell2000" / "pplx_financials_long"
OUT_K = ROOT / "data" / "russell2000" / "b2b_kstats_latest.csv"
OUT_D = ROOT / "data" / "russell2000" / "b2b_ttm_drivers.csv"
B2B_SECTORS = ["Information Technology", "Industrials", "Communication Services"]


def parse_num(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v):
        return float(v)
    return np.nan


def one(args):
    ticker, name, sector, weight_pct, path = args
    base = {"ticker": ticker, "name": name, "sector": sector, "weight_pct": weight_pct}
    if path is None:
        return {**base, "status": "MISSING"}
    try:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb["KEY_STATS"]
        rows = list(ws.iter_rows(values_only=True))
        hdr = rows[0]
        dates = [x for x in hdr[1:] if x is not None]
        li = len(dates) - 1 if dates else None
        vals = {}
        for row in rows[1:]:
            if not row:
                continue
            lab = str(row[0]).strip() if row[0] is not None else ""
            if lab in {"Market Cap", "Enterprise Value", "- Cash", "+ Debt", "Revenue"}:
                vals[lab] = parse_num(row[1 + li]) if li is not None and len(row) > 1 + li else np.nan
        latest_date = pd.to_datetime(dates[-1]).date().isoformat() if dates else ""

        d, inc = b.read_sheet(wb, "INCOME_STATEMENT")
        cd, cf = b.read_sheet(wb, "CASH_FLOW")
        bd, bs = b.read_sheet(wb, "BALANCE_SHEET")
        wb.close()
        n = len(d)
        if n < 4:
            return {**base, "file": str(Path(path).relative_to(ROOT)),
                    "latest_kstats_date": latest_date, "status": "SHORT",
                    "market_cap_usd_m": vals.get("Market Cap", np.nan),
                    "enterprise_value_usd_m": vals.get("Enterprise Value", np.nan),
                    "cash_usd_m": vals.get("- Cash", np.nan), "debt_usd_m": vals.get("+ Debt", np.nan)}
        rev = None
        for lab in ["Total Revenues", "Total Revenues Before Provision for Credit Losses", "Total Revenue", "Revenues"]:
            cand = b.get(inc, lab)
            if np.isfinite(cand).any():
                rev = cand
                break
        if rev is None:
            return {**base, "file": str(Path(path).relative_to(ROOT)),
                    "latest_kstats_date": latest_date, "status": "NO_REV",
                    "market_cap_usd_m": vals.get("Market Cap", np.nan),
                    "enterprise_value_usd_m": vals.get("Enterprise Value", np.nan),
                    "cash_usd_m": vals.get("- Cash", np.nan), "debt_usd_m": vals.get("+ Debt", np.nan)}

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
        ebit_last = np.nan
        tax_last = 0.21
        da_last = np.nan
        capex_last = np.nan
        nwc_last = 0.0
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
        out = {
            **base,
            "file": str(Path(path).relative_to(ROOT)),
            "latest_kstats_date": latest_date,
            "market_cap_usd_m": vals.get("Market Cap", np.nan),
            "enterprise_value_usd_m": vals.get("Enterprise Value", np.nan),
            "cash_usd_m": vals.get("- Cash", np.nan),
            "debt_usd_m": vals.get("+ Debt", np.nan),
            "ttm_windows": len(margins),
            "latest_fiscal_date": pd.Timestamp(d[n - 1]).date().isoformat(),
            "rev_ttm_usd_m": float(rev_ttm[n - 1]),
        }
        if not margins:
            return {**out, "status": "NO_MARGIN"}
        recent = pd.Series(margins[-12:]).clip(-2.0, 2.0)
        latest_raw = margins[-1]
        out.update({
            "status": "OK",
            "fcff_margin_last": float(np.clip(latest_raw, -2.0, 2.0)),
            "fcff_margin_last_raw": float(latest_raw),
            "fcff_margin_recent_mean": float(recent.mean()),
            "fcf_cfo_margin_last": float(np.clip(fcf_cfo[-1], -1.0, 1.0)) if fcf_cfo else np.nan,
            "fcf_cfo_margin_recent_mean": float(pd.Series(fcf_cfo[-8:]).clip(-1.0, 1.0).mean()) if fcf_cfo else np.nan,
            "ebit_margin_last": float(ebit_last),
            "tax_last": float(tax_last),
            "da_pct_last": float(da_last),
            "capex_pct_last": float(capex_last),
            "nwc_pct_last": float(nwc_last),
        })
        return out
    except Exception as exc:
        return {**base, "status": "ERROR", "error": str(exc)}


def main():
    cons = pd.read_csv(CONS)
    cons = cons[cons["sector"].isin(B2B_SECTORS)].copy()
    tasks = []
    for r in cons.itertuples(index=False):
        t = str(r.ticker).strip()
        sym = t.replace("-", ".")
        files = sorted(IN_DIR.glob(f"{sym}_QUARTER_*_FROM_PERPLEXITY.xlsx"))
        if not files:
            files = sorted(IN_DIR.glob(f"{t}_QUARTER_*_FROM_PERPLEXITY.xlsx"))
        tasks.append((t, r.name, r.sector, float(r.weight_pct), str(files[-1]) if files else None))
    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as ex:
        rows = list(ex.map(one, tasks, chunksize=8))
    df = pd.DataFrame(rows)
    OUT_K.parent.mkdir(parents=True, exist_ok=True)
    # Separate KSTATS-like and driver-like columns into two CSVs while keeping status info
    kcols = ["ticker", "name", "sector", "weight_pct", "file", "status", "latest_kstats_date",
             "market_cap_usd_m", "enterprise_value_usd_m", "cash_usd_m", "debt_usd_m"]
    for c in kcols:
        if c not in df.columns:
            df[c] = np.nan
    df[kcols].to_csv(OUT_K, index=False)
    dcols = ["ticker", "name", "sector", "weight_pct", "status", "ttm_windows", "latest_fiscal_date",
             "rev_ttm_usd_m", "fcff_margin_last", "fcff_margin_last_raw", "fcff_margin_recent_mean",
             "fcf_cfo_margin_last", "fcf_cfo_margin_recent_mean", "ebit_margin_last", "tax_last",
             "da_pct_last", "capex_pct_last", "nwc_pct_last"]
    for c in dcols:
        if c not in df.columns:
            df[c] = np.nan
    df[dcols].to_csv(OUT_D, index=False)
    print("B2B inputs:", len(df), df["status"].value_counts().to_dict(), flush=True)
    print("market cap present:", int(df["market_cap_usd_m"].notna().sum()), "ttm present:", int(df["rev_ttm_usd_m"].notna().sum()), flush=True)
    print("files written:", OUT_K.name, OUT_D.name, flush=True)


if __name__ == "__main__":
    main()
