#!/usr/bin/env python3
"""Build Perplexity-style quarterly financial workbooks for the Dow 30 from SEC EDGAR XBRL.

Reads data/dow/edgar/{ticker}.json (companyfacts) and writes:
- data/dow/pplx_financials/{ticker}_QUARTER_2009Q1_TO_2026Q4_FROM_EDGAR.xlsx
  with INCOME_STATEMENT, BALANCE_SHEET, CASH_FLOW, KEY_STATS
- data/dow/financials_manifest.csv
- data/dow/fcfe_margins.csv

Quarterly flows are taken from 10-Q/10-K facts; YTD values are differenced to
single quarters (Q2 = H1-Q1, Q3 = 9M-H1, Q4 = FY-9M). Values in USD millions.
"""
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parent
CONSTITUENTS = ROOT / "dow_constituents.csv"
EDGAR_DIR = ROOT / "data/dow/edgar"
OUT_DIR = ROOT / "data/dow/pplx_financials"
MANIFEST = ROOT / "data/dow/financials_manifest.csv"
FCFE_CACHE = ROOT / "data/dow/fcfe_margins.csv"
MIN_DATE = pd.Timestamp("2008-01-01")
MAX_DATE = pd.Timestamp("2026-12-31")

FLOW_FORMS = {"10-Q", "10-K", "10-Q/A", "10-K/A", "10-KT", "10-QT"}

REV_TAGS = ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
            "SalesRevenueNet", "SalesRevenueGoodsNet",
            "RevenueFromContractWithCustomerIncludingAssessedTax",
            "RevenuesNetOfInterestExpense", "RevenuesNetOfInterestExpenseAfterProvisionForCreditLosses"]
EBIT_TAGS = ["OperatingIncomeLoss"]
PRETAX_TAGS = ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
               "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
               "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterestAndIncomeLossFromEquityMethodInvestments",
               "IncomeLossFromContinuingOperationsBeforeIncomeTaxesDomestic"]
TAX_TAGS = ["IncomeTaxExpenseBenefit"]
INT_TAGS = ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt",
            "InterestIncomeExpenseNet", "InterestExpenseBorrowings"]
SHARE_TAGS = ["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"]
DA_TAGS = ["DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet",
           "DepreciationAmortizationAndOther", "DepreciationAndAmortization", "Depreciation"]
CAPEX_TAGS = ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
              "PaymentsForCapitalImprovements", "PaymentsToAcquireRealEstate", "PaymentsToAcquireMachineryAndEquipment"]
CFO_TAGS = ["NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"]
DIV_TAGS = ["PaymentsOfDividendsCommonStock", "PaymentsOfDividends", "PaymentsOfOrdinaryDividends",
            "CommonStockDividendsPerShareDeclared"]
BUYBACK_TAGS = ["PaymentsForRepurchaseOfCommonStock", "PaymentsForRepurchaseOfEquity"]
ISSUE_TAGS = ["ProceedsFromIssuanceOfCommonStock", "ProceedsFromIssuanceOrSaleOfEquity",
              "ProceedsFromStockOptionsExercised"]


def pick_series(facts: dict, tags: list[str], flow: bool = True, unit: str = "USD",
                grid: pd.DatetimeIndex | None = None) -> tuple[pd.Series | None, str]:
    for tag in tags:
        if tag not in facts:
            continue
        units = facts[tag]["units"]
        if unit not in units:
            continue
        entries = []
        for e in units[unit]:
            if e.get("form") not in FLOW_FORMS:
                continue
            end = pd.to_datetime(e.get("end"), errors="coerce")
            if pd.isna(end) or end < MIN_DATE - pd.Timedelta(days=400) or end > MAX_DATE:
                continue
            val = e.get("val")
            if val is None or not np.isfinite(val):
                continue
            filed = str(e.get("filed", ""))
            start = pd.to_datetime(e.get("start"), errors="coerce") if flow else None
            entries.append((start, end, float(val), filed))
        if not entries:
            continue
        if flow:
            # best (latest filed) value per (start, end)
            best = {}
            for start, end, val, filed in entries:
                if pd.isna(start):
                    continue
                key = (start, end)
                # earliest filing = original reported figure (no later restatement
                # from spin-offs/discontinued operations, consistent quarters)
                if key not in best or filed < best[key][1]:
                    best[key] = (val, filed)
            rows = [(k[0], k[1], v[0]) for k, v in best.items()]
            series = quarterly_flows(rows)
        else:
            best = {}
            for _, end, val, filed in entries:
                if end not in best or filed < best[end][1]:
                    best[end] = (val, filed)
            series = pd.Series({k: v[0] for k, v in best.items()}, dtype=float).sort_index()
        if grid is not None:
            series = series.reindex(grid)
        if series.notna().sum() >= 4:
            return series, tag
    return None, ""


def pick_series_merged(facts: dict, tags: list[str], flow: bool = True, unit: str = "USD",
                       grid: pd.DatetimeIndex | None = None) -> tuple[pd.Series | None, str]:
    """Merge all matching XBRL tags, earlier tags take priority on overlap."""
    parts = []
    for tag in tags:
        s, _ = pick_series(facts, [tag], flow=flow, unit=unit)
        if s is not None and s.notna().sum() >= 4:
            parts.append((tag, s))
    if not parts:
        return None, ""
    idx = pd.DatetimeIndex(sorted(set().union(*[set(s.index) for _, s in parts])))
    out = pd.Series(np.nan, index=idx, dtype=float)
    # lower priority first, then overwrite overlaps with higher priority tags
    for tag, s in reversed(parts):
        out.loc[s.index] = s.values
    if grid is not None:
        out = out.reindex(grid)
    if out.notna().sum() < 4:
        return None, ""
    return out, "+".join(tag for tag, _ in parts)


def quarterly_flows(rows: list[tuple[pd.Timestamp, pd.Timestamp, float]]) -> pd.Series:
    """Convert flow facts (start, end, val) into single-quarter values by period end."""
    out: dict[pd.Timestamp, float] = {}
    # direct ~3-month facts
    for start, end, val in rows:
        days = (end - start).days
        if 75 <= days <= 105:
            out[end] = val
    # YTD differencing within the same fiscal-year start
    by_start: dict[pd.Timestamp, list[tuple[pd.Timestamp, float]]] = {}
    for start, end, val in rows:
        by_start.setdefault(start, []).append((end, val))
    for start, items in by_start.items():
        items.sort()
        for (e0, v0), (e1, v1) in zip(items, items[1:]):
            gap = (e1 - e0).days
            if 75 <= gap <= 105:
                out.setdefault(e1, v1 - v0)
    return pd.Series(out, dtype=float).sort_index()


def build_ticker(ticker: str) -> dict:
    j = json.load(open(EDGAR_DIR / f"{ticker}.json", encoding="utf-8"))
    gaap = j["facts"].get("us-gaap", {})
    # Base grid from merged revenue series (handles XBRL tag switches over time)
    rev, rev_tag = pick_series_merged(gaap, REV_TAGS, flow=True, unit="USD")
    if rev is None:
        raise RuntimeError(f"{ticker}: no revenue series found")
    grid = pd.DatetimeIndex(rev.index[(rev.index >= pd.Timestamp("2008-01-01")) & (rev.index <= MAX_DATE)])
    rev = rev.reindex(grid)

    def flow(tags):
        s, tag = pick_series_merged(gaap, tags, flow=True, unit="USD", grid=grid)
        return s, tag

    def instant(tags):
        s, tag = pick_series_merged(gaap, tags, flow=False, unit="USD", grid=grid)
        return s, tag

    ebit, ebit_tag = flow(EBIT_TAGS)
    pretax, pretax_tag = flow(PRETAX_TAGS)
    tax, tax_tag = flow(TAX_TAGS)
    if pretax is None:
        # fallback: pretax from net income + tax
        ni, _ = flow(["NetIncomeLoss"])
        if ni is not None and tax is not None:
            pretax = ni + tax
    intexp, int_tag = flow(INT_TAGS)
    if pretax is not None:
        fb = pretax + (intexp.fillna(0.0) if intexp is not None else 0.0)
        if ebit is None:
            ebit = fb
            ebit_tag = f"{pretax_tag}+{int_tag}" if intexp is not None else pretax_tag
        else:
            fill = ebit.isna() & fb.notna()
            if fill.any():
                ebit = ebit.where(~fill, fb)
                ebit_tag = f"{ebit_tag}+PretaxFallback"
    da, da_tag = flow(DA_TAGS)
    capex, capex_tag = flow(CAPEX_TAGS)
    cfo, cfo_tag = flow(CFO_TAGS)
    div, div_tag = flow(DIV_TAGS)
    buyback, bb_tag = flow(BUYBACK_TAGS)
    issue, is_tag = flow(ISSUE_TAGS)
    shares, sh_tag = pick_series_merged(gaap, SHARE_TAGS, flow=True, unit="shares", grid=grid)

    cash, cash_tag = instant(["CashAndCashEquivalentsAtCarryingValue",
                              "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
                              "CashAndDueFromBanks", "Cash"])
    tca, tca_tag = instant(["AssetsCurrent"])
    tcl, tcl_tag = instant(["LiabilitiesCurrent"])
    std, std_tag = instant(["ShortTermBorrowings", "CommercialPaper", "ShortTermDebtCurrent",
                            "OtherShortTermBorrowings"])
    cpltd, cpltd_tag = instant(["LongTermDebtCurrent", "DebtCurrent"])
    cplease, _ = instant(["FinanceLeaseLiabilityCurrent"])
    ltd_nc, ltdnc_tag = instant(["LongTermDebtNoncurrent"])
    ltd, ltd_tag = instant(["LongTermDebt"])

    nwc = None
    if tca is not None and tcl is not None:
        cash0 = cash if cash is not None else pd.Series(0.0, index=grid)
        std0 = std.fillna(0.0) if std is not None else 0.0
        cpltd0 = cpltd.fillna(0.0) if cpltd is not None else 0.0
        cple0 = cplease.fillna(0.0) if cplease is not None else 0.0
        if isinstance(std0, float):
            std0 = pd.Series(0.0, index=grid)
        if isinstance(cpltd0, float):
            cpltd0 = pd.Series(0.0, index=grid)
        if isinstance(cple0, float):
            cple0 = pd.Series(0.0, index=grid)
        nwc = (tca - cash0) - (tcl - std0 - cpltd0 - cple0)

    # Total debt: LT noncurrent + current portion + short-term (fallback LT total)
    debt = None
    if ltd_nc is not None or ltd is not None or std is not None:
        base = ltd_nc if ltd_nc is not None else pd.Series(0.0, index=grid)
        if ltd_nc is None and ltd is not None:
            base = ltd - (cpltd.fillna(0.0) if cpltd is not None else 0.0)
            base = base.clip(lower=0)
        debt = base.fillna(0.0)
        if cpltd is not None:
            debt = debt + cpltd.fillna(0.0)
        if std is not None:
            debt = debt + std.fillna(0.0)
        debt = debt.where(base.notna() | (cpltd is not None) | (std is not None))

    # align everything to grid, convert USD to millions (shares stay in units)
    def usd_m(s):
        return s / 1e6 if s is not None else pd.Series(np.nan, index=grid)

    rev_m = usd_m(rev)
    ebit_m = usd_m(ebit)
    pretax_m = usd_m(pretax)
    tax_m = usd_m(tax)
    int_m = usd_m(intexp)
    da_m = usd_m(da)
    capex_m = usd_m(capex)
    cfo_m = usd_m(cfo)
    div_m = usd_m(div)
    buy_m = usd_m(buyback)
    issue_m = usd_m(issue)
    cash_m = usd_m(cash)
    tca_m = usd_m(tca)
    tcl_m = usd_m(tcl)
    std_m = usd_m(std)
    cpltd_m = usd_m(cpltd)
    cple_m = usd_m(cplease)
    ltdnc_m = usd_m(ltd_nc)
    ltd_m = usd_m(ltd)
    debt_m = usd_m(debt)
    nwc_m = usd_m(nwc)
    sh = shares.reindex(grid) if shares is not None else pd.Series(np.nan, index=grid)

    # Net share issuance: negative = net buyback (PPLX convention)
    if buy_m.notna().any() or issue_m.notna().any():
        net_iss = -buy_m.fillna(0.0) + issue_m.fillna(0.0)
        net_iss = net_iss.where(buy_m.notna() | issue_m.notna())
    else:
        net_iss = pd.Series(np.nan, index=grid)

    df = pd.DataFrame({
        "date": grid,
        "Total Revenues": rev_m,
        "Operating Profit": ebit_m,
        "Income Before Provision for Income Taxes": pretax_m,
        "Provision for Income Taxes": tax_m,
        "Interest Expense": int_m,
        "Diluted Weighted Average Shares Outstanding": sh,
        "Depreciation & Amortization": da_m,
        "Capital Expenditure": capex_m,
        "Cash from Operating Activities": cfo_m,
        "Common Share Dividends Paid": div_m,
        "Net Issuance / (Repurchases) of Common Shares": net_iss,
        "Total Cash and Cash Equivalents": cash_m,
        "Total Current Assets": tca_m,
        "Total Current Liabilities": tcl_m,
        "Short-Term Debt": std_m,
        "Current Portion of Long-Term Debt": cpltd_m,
        "Current Portion of Leases": cple_m,
        "Long-Term Debt": ltd_m,
        "Long-Term Debt Noncurrent": ltdnc_m,
        "Net Working Capital": nwc_m,
    })
    # keep only dates with revenue data
    df = df[df["Total Revenues"].notna()].copy()
    df["- Cash"] = df["Total Cash and Cash Equivalents"]
    df["+ Debt"] = debt_m.reindex(df["date"]).values

    # FCFE margin (CFO - CapEx) / Revenue, TTM average
    r = df.set_index("date")
    rev_ttm = r["Total Revenues"].rolling(4).sum()
    fcfe_ttm = (r["Cash from Operating Activities"] - r["Capital Expenditure"].abs()).rolling(4).sum()
    valid = rev_ttm.notna() & fcfe_ttm.notna() & (rev_ttm > 0)
    fcfe_margin = float((fcfe_ttm[valid] / rev_ttm[valid]).mean()) if valid.any() else np.nan

    out_path = OUT_DIR / f"{ticker}_QUARTER_2009Q1_TO_2026Q4_FROM_EDGAR.xlsx"
    write_workbook(out_path, df)
    info = {
        "ticker": ticker,
        "name": j.get("entityName", ticker),
        "isin": "",
        "status": "OK",
        "requested_from": "2009Q1",
        "requested_to": "2026Q4",
        "actual_quarters": len(df),
        "first_actual_date": df["date"].min().strftime("%Y-%m-%d"),
        "last_actual_date": df["date"].max().strftime("%Y-%m-%d"),
        "estimate_quarters": 0,
        "key_stats_nonempty_cells": int(df[["- Cash", "+ Debt"]].notna().sum().sum()),
        "revenue_nonempty_quarters": int(df["Total Revenues"].notna().sum()),
        "sheets": 4,
        "file": str(out_path.relative_to(ROOT)),
        "error": "",
        "rev_tag": rev_tag,
        "ebit_tag": ebit_tag,
        "nwc_tag": tca_tag,
    }
    print(f"{ticker:6s} n={len(df):2d} {info['first_actual_date']}..{info['last_actual_date']} "
          f"rev={rev_tag[:28]:28s} ebit={'Y' if ebit is not None else '-'} "
          f"cfo={'Y' if cfo is not None else '-'} capex={'Y' if capex is not None else '-'} "
          f"da={'Y' if da is not None else '-'} cash={'Y' if cash is not None else '-'} "
          f"debt={'Y' if debt is not None else '-'} nwc={'Y' if tca is not None else '-'}")
    return info, fcfe_margin


def write_workbook(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    sheets = {
        "KEY_STATS": ["- Cash", "+ Debt"],
        "INCOME_STATEMENT": ["Total Revenues", "Operating Profit",
                             "Income Before Provision for Income Taxes", "Provision for Income Taxes",
                             "Interest Expense", "Diluted Weighted Average Shares Outstanding"],
        "BALANCE_SHEET": ["Total Cash and Cash Equivalents", "Total Current Assets",
                          "Short-Term Debt", "Current Portion of Long-Term Debt",
                          "Current Portion of Leases", "Total Current Liabilities",
                          "Long-Term Debt", "Long-Term Debt Noncurrent"],
        "CASH_FLOW": ["Depreciation & Amortization", "Capital Expenditure",
                      "Cash from Operating Activities", "Common Share Dividends Paid",
                      "Net Issuance / (Repurchases) of Common Shares"],
    }
    dates = [d.to_pydatetime().date() for d in df["date"]]
    for sheet, cols in sheets.items():
        ws = wb.create_sheet(sheet)
        ws.append([" (In Millions of Dollars)"] + dates)
        for c in cols:
            vals = []
            for v in df[c].tolist():
                if v is None or (isinstance(v, float) and not np.isfinite(v)):
                    vals.append("-")
                else:
                    vals.append(float(v))
            ws.append([c] + vals)
    wb.save(path)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    comp = pd.read_csv(CONSTITUENTS)
    infos, fcfe_rows = [], []
    for t in comp["ticker"]:
        info, margin = build_ticker(t)
        infos.append(info)
        fcfe_rows.append({"ticker": t, "fcfe_margin_base": margin,
                          "n_fcfe_windows": ""})
    mf = pd.DataFrame(infos)
    mf.to_csv(MANIFEST, index=False, encoding="utf-8")
    pd.DataFrame(fcfe_rows).to_csv(FCFE_CACHE, index=False, encoding="utf-8")
    print("Wrote", MANIFEST, FCFE_CACHE)


if __name__ == "__main__":
    main()
