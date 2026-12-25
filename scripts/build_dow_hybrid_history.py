#!/usr/bin/env python3
"""Dow Jones (DJIA) hybrid reverse-DCF history for the 5Y/10Y CAGR model.

Builds a monthly time series of implied 5Y and 10Y revenue CAGRs for the 30
current Dow Jones constituents from SEC EDGAR quarterly statements + yfinance
prices. Then computes:
  - 12M rolling average of the implied 5Y/10Y CAGR
  - Delta Average = implied CAGR - own 12M average
  - Realized trailing 5Y/10Y revenue CAGR (from reported TTM revenue)
  - Delta Real = implied CAGR - realized revenue CAGR
  - overlay on DJIA level and descriptive forward returns.

Inputs:
- dow_constituents.csv, data/market/dow_weights.csv, data/market/DJI.csv
- data/dow/financials_manifest.csv, data/dow/pplx_financials/*.xlsx
- data/dow/yfinance_ohlc/*.csv, data/dow/splits.csv
- sp500_reverse_dcf_summary.csv (per-company Ke / WACC, same pipeline)
"""
from __future__ import annotations

import argparse
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from matplotlib.ticker import FuncFormatter

import build_reverse_dcf_models as b
from build_sp500_hybrid_index_reverse_dcf import robust_solve, target_margin_pv, pv_factor, TG

ROOT = Path(__file__).resolve().parent
CONSTITUENTS = ROOT / "dow_constituents.csv"
WEIGHTS = ROOT / "data/market/dow_weights.csv"
DJI_FILE = ROOT / "data/market/DJI.csv"
OHLC_DIR = ROOT / "data/dow/yfinance_ohlc"
SPLITS_FILE = ROOT / "data/dow/splits.csv"
FIN_MANIFEST = ROOT / "data/dow/financials_manifest.csv"
SP_SUMMARY = ROOT / "sp500_reverse_dcf_summary.csv"
PANEL_CACHE = ROOT / "data/dow/history_ttm_panel.pkl"
OUT_CSV = ROOT / "dow_reverse_dcf_history.csv"
OUT_XLSX = ROOT / "dow_reverse_dcf_history.xlsx"
OUT_PNG = ROOT / "dow_hybrid_history.png"
OUT_COMPANY = ROOT / "dow_reverse_dcf_latest_company.csv"

REPORTING_LAG_DAYS = 45
FALLBACK_TAX = 0.21
ERP = 0.05
MIN_COVERAGE = 60.0
MIN_FCFF_MARGIN = 0.02
MODEL_ORDER = [
    "FCFF/EV (bestehend)",
    "Target-Margin FCFF/EV",
    "FCFE/Ke (Financials)",
    "Shareholder Yield/DDM (Financials)",
]


def _roll_mean(ratio: np.ndarray, i: int) -> float:
    w = ratio[: i + 1]
    w = w[np.isfinite(w)]
    return float(w.mean()) if len(w) else np.nan


def _fallback_ratio(q_arr, rev_ttm_i, dates, i):
    idx = np.where(np.isfinite(q_arr[: i + 1]))[0]
    if not len(idx) or not (np.isfinite(rev_ttm_i) and rev_ttm_i > 0):
        return 0.0
    k = idx[-1]
    annual_only = all(dates[j].month == 12 for j in idx)
    val = float(q_arr[k]) if annual_only else float(q_arr[k]) * 4.0
    return val / float(rev_ttm_i)


def extract_one(args):
    ticker, relfile, cutoff = args
    wb = openpyxl.load_workbook(ROOT / relfile, read_only=True, data_only=True)
    d, inc = b.read_sheet(wb, "INCOME_STATEMENT")
    cd, cf = b.read_sheet(wb, "CASH_FLOW")
    bd, bs = b.read_sheet(wb, "BALANCE_SHEET")
    kd, ks = b.read_sheet(wb, "KEY_STATS")
    wb.close()
    n = len(d)
    if n < 4:
        return []

    rev = b.get(inc, "Total Revenues")
    if not np.isfinite(rev).any():
        rev = b.get(inc, "Total Revenue")
    if not np.isfinite(rev).any():
        rev = np.full(n, np.nan)

    def aligned_cf(key):
        return b.align_to_dates(b.get(cf, key), cd, d)

    ebit = b.get(inc, "Operating Profit")
    has_ebit = bool(np.isfinite(ebit).any())
    pre = b.get(inc, "Income Before Provision for Income Taxes")
    tax = b.get(inc, "Provision for Income Taxes")
    da = aligned_cf("Depreciation & Amortization")
    capex = aligned_cf("Capital Expenditure")
    cfo = aligned_cf("Cash from Operating Activities")

    tca = b.align_to_dates(b.get(bs, "Total Current Assets"), bd, d)
    cash_bs = b.align_to_dates(b.get(bs, "Total Cash and Cash Equivalents"), bd, d)
    tcl = b.align_to_dates(b.get(bs, "Total Current Liabilities"), bd, d)
    std = b.align_to_dates(b.get(bs, "Short-Term Debt"), bd, d)
    cpltd = b.align_to_dates(b.get(bs, "Current Portion of Long-Term Debt"), bd, d)
    cplease = b.align_to_dates(b.get(bs, "Current Portion of Leases"), bd, d)

    ks_cash = b.align_to_dates(b.get(ks, "- Cash"), kd, d)
    ks_debt = b.align_to_dates(b.get(ks, "+ Debt"), kd, d)

    # Payout (dividends + net buybacks), Dow workbooks: dividends positive,
    # net issuance negative for buybacks -> payout = dividends - net issuance.
    div = b.get(cf, "Common Share Dividends Paid")
    netcr = b.get(cf, "Net Issuance / (Repurchases) of Common Shares")
    payout_q = np.where(np.isfinite(div) | np.isfinite(netcr),
                        np.nan_to_num(div, nan=0.0) - np.nan_to_num(netcr, nan=0.0), np.nan)
    payout_ttm = b.align_to_dates(b.ttm(payout_q), cd, d)

    rev_ttm = b.ttm(rev)
    ebit_ttm = b.ttm(ebit) if has_ebit else np.full(n, np.nan)
    pre_ttm = b.ttm(pre)
    tax_ttm = b.ttm(tax)
    da_ttm = b.ttm(np.where(np.isfinite(da), np.abs(da), np.nan))
    capex_ttm = b.ttm(np.where(np.isfinite(capex), np.abs(capex), np.nan))
    cfo_ttm = b.ttm(cfo)

    std0 = np.where(np.isfinite(std), std, 0.0)
    cpltd0 = np.where(np.isfinite(cpltd), cpltd, 0.0)
    cplease0 = np.where(np.isfinite(cplease), cplease, 0.0)
    cash_bs0 = np.where(np.isfinite(cash_bs), cash_bs, 0.0)
    nwc = (tca - cash_bs0) - (tcl - std0 - cpltd0 - cplease0)

    ebit_ratio = np.where(np.isfinite(rev_ttm) & (rev_ttm > 0) & np.isfinite(ebit_ttm),
                          ebit_ttm / rev_ttm, np.nan)
    tax_ratio = np.full(n, np.nan)
    for j in range(3, n):
        if np.isfinite(pre_ttm[j]) and pre_ttm[j] > 0 and np.isfinite(tax_ttm[j]):
            r = tax_ttm[j] / pre_ttm[j]
            if 0 <= r <= 0.6:
                tax_ratio[j] = r
    da_ratio = np.where(np.isfinite(rev_ttm) & (rev_ttm > 0) & np.isfinite(da_ttm),
                        da_ttm / rev_ttm, np.nan)
    capex_ratio = np.where(np.isfinite(rev_ttm) & (rev_ttm > 0) & np.isfinite(capex_ttm),
                           capex_ttm / rev_ttm, np.nan)
    fcfe_ratio = np.where(np.isfinite(rev_ttm) & (rev_ttm > 0) & np.isfinite(cfo_ttm) & np.isfinite(capex_ttm),
                          (cfo_ttm - capex_ttm) / rev_ttm, np.nan)

    nwc_ratio = np.full(n, np.nan)
    for j in range(4, n):
        if (np.isfinite(nwc[j]) and np.isfinite(nwc[j - 4])
                and np.isfinite(rev_ttm[j]) and rev_ttm[j] > 0):
            nwc_ratio[j] = -(nwc[j] - nwc[j - 4]) / rev_ttm[j]

    rows = []
    for i in range(3, n):
        if not (np.isfinite(rev_ttm[i]) and rev_ttm[i] > 0):
            continue
        ebit_m = _roll_mean(ebit_ratio, i)
        if not np.isfinite(ebit_m):
            ebit_m = 0.0
        tax_r = _roll_mean(tax_ratio, i)
        if not np.isfinite(tax_r):
            tax_r = FALLBACK_TAX
        da_m = _roll_mean(da_ratio, i)
        if not np.isfinite(da_m):
            da_m = _fallback_ratio(np.where(np.isfinite(da), np.abs(da), np.nan), rev_ttm[i], d, i)
        capex_m = _roll_mean(capex_ratio, i)
        if not np.isfinite(capex_m):
            capex_m = _fallback_ratio(np.where(np.isfinite(capex), np.abs(capex), np.nan), rev_ttm[i], d, i)
        if capex_m <= 0:
            capex_m = 1e-6
        nwc_m = _roll_mean(nwc_ratio, i)
        if not np.isfinite(nwc_m):
            nwc_m = 0.0
        fcff_m = ebit_m * (1.0 - tax_r) + da_m - capex_m + nwc_m
        fcfe_m = _roll_mean(fcfe_ratio, i)

        pay_vals = payout_ttm[: i + 1]
        pay_vals = pay_vals[np.isfinite(pay_vals) & (pay_vals > 0)]
        payout_base = float(pay_vals.mean()) if len(pay_vals) else np.nan

        cash_i = 0.0
        debt_i = 0.0
        idx_c = np.where(np.isfinite(ks_cash[: i + 1]))[0]
        idx_d = np.where(np.isfinite(ks_debt[: i + 1]))[0]
        if len(idx_c):
            cash_i = float(ks_cash[idx_c[-1]])
        if len(idx_d):
            debt_i = float(ks_debt[idx_d[-1]])

        rows.append({
            "ticker": ticker,
            "fiscal_date": pd.Timestamp(d[i]),
            "avail_date": min(pd.Timestamp(d[i]) + pd.Timedelta(days=REPORTING_LAG_DAYS), cutoff),
            "rev_ttm_usd_m": float(rev_ttm[i]),
            "fcff_margin": float(fcff_m),
            "fcfe_margin": float(fcfe_m) if np.isfinite(fcfe_m) else np.nan,
            "payout_avg_usd_m": float(payout_base) if np.isfinite(payout_base) else np.nan,
            "net_debt_usd_m": debt_i - cash_i,
            "ebit_margin": float(ebit_m),
        })
    return rows


def build_panel(manifest: pd.DataFrame, cutoff: pd.Timestamp, refresh: bool = False) -> pd.DataFrame:
    if PANEL_CACHE.exists() and not refresh:
        with open(PANEL_CACHE, "rb") as f:
            return pickle.load(f)
    tasks = [(m.ticker, m.file, cutoff) for m in manifest.itertuples(index=False)]
    n_workers = min(8, os.cpu_count() or 4)
    rows = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(extract_one, tasks, chunksize=2):
            rows.extend(res)
    panel = pd.DataFrame(rows)
    panel.to_pickle(PANEL_CACHE)
    return panel


def load_prices(tickers):
    adj = {}
    for t in tickers:
        p = OHLC_DIR / f"{t}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p, parse_dates=["Date"]).dropna(subset=["Close"])
        if len(df):
            adj[t] = df.set_index("Date")["Close"]
    px = pd.DataFrame(adj).sort_index().ffill()
    return px


def actual_price_matrix(px: pd.DataFrame) -> pd.DataFrame:
    """Undo Yahoo split adjustments for DJIA price-weighting."""
    if not SPLITS_FILE.exists():
        return px.copy()
    sp = pd.read_csv(SPLITS_FILE, parse_dates=["date"])
    out = px.copy()
    for t in px.columns:
        st = sp[sp.ticker == t].sort_values("date")
        if st.empty:
            continue
        factor = pd.Series(1.0, index=px.index)
        for r in st.itertuples(index=False):
            # prices strictly before the split date are in post-split units
            factor.loc[px.index < r.date] *= float(r.split)
        out[t] = px[t] * factor
    return out


def trailing_realized(panel: pd.DataFrame, ticker: str, date: pd.Timestamp, horizon: int):
    """Point-in-time trailing realized TTM revenue CAGR over `horizon` years."""
    g = panel[panel.ticker == ticker].sort_values("avail_date")
    cur = g[g.avail_date <= date]
    if cur.empty:
        return np.nan, np.nan, np.nan
    c = cur.iloc[-1]
    target = c.avail_date - pd.DateOffset(years=horizon)
    past = g[g.avail_date <= c.avail_date]
    if past.empty:
        return np.nan, np.nan, np.nan
    diffs = (past.avail_date - target).abs()
    p = past.loc[diffs.idxmin()]
    if abs((p.avail_date - target).days) > 220:
        return np.nan, np.nan, np.nan
    years = (c.avail_date - p.avail_date).days / 365.25
    if years < horizon - 0.5 or years > horizon + 0.5:
        return np.nan, np.nan, np.nan
    if not (c.rev_ttm_usd_m > 0 and p.rev_ttm_usd_m > 0):
        return np.nan, np.nan, np.nan
    cagr = (c.rev_ttm_usd_m / p.rev_ttm_usd_m) ** (1.0 / years) - 1.0
    return float(cagr), float(years), float(p.rev_ttm_usd_m)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--start", default="2009-01-31")
    args = parser.parse_args()

    comp = pd.read_csv(CONSTITUENTS)
    comp["shares_m"] = comp["shares_outstanding"] / 1e6
    sp_sum = pd.read_csv(SP_SUMMARY)
    comp = comp.merge(sp_sum[["ticker", "beta", "rf", "erp", "ke", "wacc"]], on="ticker", how="left")
    comp["wacc"] = comp["wacc"].fillna(comp["ke"])
    meta = comp[["ticker", "name", "sector", "price_usd", "shares_m", "beta", "rf", "erp", "ke", "wacc"]].copy()

    manifest = pd.read_csv(FIN_MANIFEST)
    cutoff = pd.read_csv(OHLC_DIR / "AAPL.csv", parse_dates=["Date"])["Date"].max()
    print("Lese Dow-Quartalsdaten ...")
    panel = build_panel(manifest, cutoff, refresh=args.refresh)
    print(f"TTM-Panel: {len(panel):,} Zeilen, {panel.ticker.nunique()} Titel, "
          f"{panel.avail_date.min():%Y-%m-%d} bis {panel.avail_date.max():%Y-%m-%d}")

    px = load_prices(comp["ticker"].tolist())
    px_weight = actual_price_matrix(px)
    print(f"Kursmatrix: {px.shape[0]} Tage x {px.shape[1]} Titel")

    dji = pd.read_csv(DJI_FILE, parse_dates=["Date"]).set_index("Date")["Close"].sort_index()
    cal = pd.DatetimeIndex(sorted(set(dji.index) | set(px.index)))
    month_ends = pd.Series(cal, index=cal).groupby([cal.year, cal.month]).max().values
    month_ends = pd.DatetimeIndex(sorted(set(pd.to_datetime(month_ends)) | {px.index.max()}))
    grid = [d for d in month_ends if d >= pd.Timestamp(args.start)]
    print(f"Monatsraster: {len(grid)} Termine ({grid[0]:%Y-%m-%d} bis {grid[-1]:%Y-%m-%d})")

    out_rows = []
    last_snapshot = None
    for d in grid:
        avail = panel[panel.avail_date <= d]
        if avail.empty:
            continue
        pdate = px.index[px.index <= d].max()
        if pd.isna(pdate):
            continue
        universe = meta.copy()
        universe["price"] = universe["ticker"].map(px.loc[pdate])
        universe["price_weight_units"] = universe["ticker"].map(px_weight.loc[pdate])
        universe = universe[universe["price"].notna() & (universe["price"] > 0) & universe["price_weight_units"].notna()].copy()
        if universe.empty:
            continue
        # DJIA price weights across all current 30 priced names
        universe["w_dow_all"] = universe["price_weight_units"] / universe["price_weight_units"].sum()
        latest_fund = avail.sort_values("avail_date").groupby("ticker", as_index=False).tail(1)
        cs = universe.merge(latest_fund, on="ticker", how="inner")
        if cs.empty:
            continue
        cs["mcap_usd_m"] = cs["price"] * cs["shares_m"]
        cs["ev_usd_m"] = cs["mcap_usd_m"] + cs["net_debt_usd_m"]

        isfin = cs["sector"].eq("Financials")
        # Grundregel wie S&P; bei sehr dünner/negativer FCFF-Marge (Base-Effekt)
        # Zielmargen-Modell, damit Near-Zero-FCF nicht zu explodierenden CAGRs führt.
        has_fcff = cs["fcff_margin"].ge(MIN_FCFF_MARGIN) & cs["rev_ttm_usd_m"].gt(0)
        has_fcfe = cs["fcfe_margin"].gt(0) & cs["rev_ttm_usd_m"].gt(0)
        cs["model"] = np.select(
            [~isfin & has_fcff, ~isfin & ~has_fcff, isfin & has_fcfe],
            ["FCFF/EV (bestehend)", "Target-Margin FCFF/EV", "FCFE/Ke (Financials)"],
            default="Shareholder Yield/DDM (Financials)",
        )
        stable = cs[~isfin & cs["fcff_margin"].ge(MIN_FCFF_MARGIN)]
        tm = stable.groupby("sector")["fcff_margin"].mean().to_dict()
        overall = float(stable["fcff_margin"].mean()) if len(stable) else 0.10
        cs["target_margin"] = cs["sector"].map(tm).fillna(overall)

        g5 = np.full(len(cs), np.nan)
        g10 = np.full(len(cs), np.nan)
        for k, r in enumerate(cs.itertuples(index=False)):
            try:
                if r.model == "FCFF/EV (bestehend)":
                    base, target, rate = r.rev_ttm_usd_m * r.fcff_margin, r.ev_usd_m, r.wacc
                    if not (np.isfinite(base) and base > 0 and np.isfinite(rate) and rate > TG):
                        continue
                    for h in (5, 10):
                        g, st = robust_solve(lambda x, h=h, base=base, target=target, rate=rate:
                                             base * pv_factor(x, rate, h, TG) - target)
                        if st.startswith("OK"):
                            if h == 5:
                                g5[k] = g
                            else:
                                g10[k] = g
                elif r.model == "Target-Margin FCFF/EV":
                    rev, m0, mt, rate = r.rev_ttm_usd_m, r.fcff_margin, r.target_margin, r.wacc
                    if not (np.isfinite(rev) and rev > 0 and np.isfinite(mt) and np.isfinite(rate) and rate > TG):
                        continue
                    for h in (5, 10):
                        g, st = robust_solve(lambda x, h=h, rev=rev, m0=m0, mt=mt, rate=rate:
                                             target_margin_pv(x, rev, m0, mt, rate, h, TG) - r.ev_usd_m)
                        if st.startswith("OK"):
                            if h == 5:
                                g5[k] = g
                            else:
                                g10[k] = g
                elif r.model == "FCFE/Ke (Financials)":
                    base, target, rate = r.rev_ttm_usd_m * r.fcfe_margin, r.mcap_usd_m, r.ke
                    if not (np.isfinite(base) and base > 0 and np.isfinite(rate) and rate > TG):
                        continue
                    for h in (5, 10):
                        g, st = robust_solve(lambda x, h=h, base=base, target=target, rate=rate:
                                             base * pv_factor(x, rate, h, TG) - target)
                        if st.startswith("OK"):
                            if h == 5:
                                g5[k] = g
                            else:
                                g10[k] = g
                else:
                    base, target, rate = r.payout_avg_usd_m, r.mcap_usd_m, r.ke
                    if not (np.isfinite(base) and base > 0 and np.isfinite(rate) and rate > TG):
                        continue
                    for h in (5, 10):
                        g, st = robust_solve(lambda x, h=h, base=base, target=target, rate=rate:
                                             base * pv_factor(x, rate, h, TG) - target)
                        if st.startswith("OK"):
                            if h == 5:
                                g5[k] = g
                            else:
                                g10[k] = g
            except Exception:
                continue
        cs["g5"], cs["g10"] = g5, g10

        # realized trailing revenue CAGRs (all priced names, point in time)
        for h in (5, 10):
            vals, yrs, rev0 = [], [], []
            for t in cs["ticker"]:
                cagr, y, r0 = trailing_realized(panel, t, d, h)
                vals.append(cagr); yrs.append(y); rev0.append(r0)
            cs[f"real_{h}y"] = vals
            cs[f"real_{h}y_years"] = yrs
            cs[f"rev_base_{h}y"] = rev0

        solved = cs[cs["g5"].notna() & cs["g10"].notna()].copy()
        if solved.empty:
            continue
        solved["w"] = solved["w_dow_all"] / solved["w_dow_all"].sum()
        row = {
            "date": d,
            "n_priced": len(universe),
            "n_solved": len(solved),
            "weight_coverage_pct": float(solved["w_dow_all"].sum() * 100.0),
            "wavg_5y": float((solved["w"] * solved["g5"]).sum()),
            "wavg_10y": float((solved["w"] * solved["g10"]).sum()),
            "median_5y": float(solved["g5"].median()),
            "median_10y": float(solved["g10"].median()),
            "dow_close": float(dji.loc[:d].iloc[-1]) if (dji.index <= d).any() else np.nan,
        }
        for mn in MODEL_ORDER:
            row[f"w_{mn}"] = float(solved.loc[solved.model == mn, "w"].sum())
        for h in (5, 10):
            valid = cs[cs[f"real_{h}y"].notna()].copy()
            if not valid.empty:
                valid["wr"] = valid["w_dow_all"] / valid["w_dow_all"].sum()
                row[f"real_wavg_{h}y"] = float((valid["wr"] * valid[f"real_{h}y"]).sum())
                row[f"real_coverage_{h}y_pct"] = float(valid["w_dow_all"].sum() * 100.0)
                avg_y = float(valid[f"real_{h}y_years"].mean())
                sum_ratio = float(valid["rev_ttm_usd_m"].sum() / valid[f"rev_base_{h}y"].sum())
                row[f"real_agg_{h}y"] = (sum_ratio ** (1.0 / avg_y) - 1.0) if sum_ratio > 0 and avg_y > 0 else np.nan
                row[f"delta_real_wavg_{h}y"] = row[f"wavg_{h}y"] - row[f"real_wavg_{h}y"]
                row[f"delta_real_agg_{h}y"] = row[f"wavg_{h}y"] - row[f"real_agg_{h}y"]
            else:
                row[f"real_wavg_{h}y"] = np.nan
                row[f"real_coverage_{h}y_pct"] = 0.0
                row[f"real_agg_{h}y"] = np.nan
                row[f"delta_real_wavg_{h}y"] = np.nan
                row[f"delta_real_agg_{h}y"] = np.nan
        out_rows.append(row)
        # save latest snapshot of company-level values, only when date is last grid
        if d == grid[-1]:
            last_snapshot = cs.copy()

    hist = pd.DataFrame(out_rows)
    hist["date"] = pd.to_datetime(hist["date"])
    # signals on the usable history (coverage >= MIN_COVERAGE)
    usable = hist["weight_coverage_pct"] >= MIN_COVERAGE
    hist = hist[usable].reset_index(drop=True)
    for h in (5, 10):
        hist[f"ma12_wavg_{h}y"] = hist[f"wavg_{h}y"].rolling(12, min_periods=6).mean()
        hist[f"delta_avg_{h}y"] = hist[f"wavg_{h}y"] - hist[f"ma12_wavg_{h}y"]
        hist[f"real_ma12_{h}y"] = hist[f"real_wavg_{h}y"].rolling(12, min_periods=6).mean()
    # forward DJIA returns (descriptive)
    for k in (1, 3, 6, 12):
        hist[f"fwd_{k}m"] = hist["dow_close"].shift(-k) / hist["dow_close"] - 1.0

    hist.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"Geschichte ab {hist.date.min():%Y-%m-%d}: {len(hist)} Monate (Coverage >= {MIN_COVERAGE:.0f} %)")
    print(hist[["date", "n_solved", "weight_coverage_pct", "wavg_5y", "wavg_10y", "delta_avg_5y", "delta_avg_10y"]].head(4).to_string(index=False))
    print(hist[["date", "n_solved", "weight_coverage_pct", "wavg_5y", "wavg_10y", "delta_avg_5y", "delta_avg_10y", "real_wavg_5y", "delta_real_wavg_5y"]].tail(4).to_string(index=False))
    print("Wrote", OUT_CSV)

    # save latest company snapshot for charts/workbook
    if last_snapshot is not None:
        last_snapshot = last_snapshot[last_snapshot["g5"].notna()].copy()
        last_snapshot["w_solved"] = last_snapshot["w_dow_all"] / last_snapshot["w_dow_all"].sum()
        last_snapshot.to_csv(OUT_COMPANY, index=False, encoding="utf-8-sig")
        print("Wrote", OUT_COMPANY)
        make_history_chart(hist)
        write_workbook(hist, last_snapshot)
        print("Wrote", OUT_XLSX, OUT_PNG)


def make_history_chart(hist: pd.DataFrame):
    navy, orange, grey, green = "#1F3864", "#C55A11", "#7F7F7F", "#70AD47"
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#BFBFBF",
        "axes.linewidth": 0.8, "axes.labelcolor": "#333333", "xtick.color": "#555555",
        "ytick.color": "#555555", "figure.facecolor": "white", "axes.facecolor": "white",
    })
    fig = plt.figure(figsize=(13, 12.5))
    gs = fig.add_gridspec(4, 1, height_ratios=[3.0, 1.45, 1.25, 1.35], hspace=0.30,
                          left=0.075, right=0.965, top=0.915, bottom=0.10)
    dates = hist["date"]

    ax = fig.add_subplot(gs[0])
    ax.plot(dates, hist["wavg_5y"] * 100, color=orange, lw=2.2, label="5-Jahres-Horizont")
    ax.plot(dates, hist["wavg_10y"] * 100, color=navy, lw=2.4, label="10-Jahres-Horizont")
    ax.plot(dates, hist["ma12_wavg_5y"] * 100, color=orange, lw=1.3, ls=":", alpha=0.9, label="12M-Durchschnitt 5J")
    ax.plot(dates, hist["ma12_wavg_10y"] * 100, color=navy, lw=1.3, ls=":", alpha=0.9, label="12M-Durchschnitt 10J")
    ax.set_title("Dow Jones Hybrid-Index: implizite Wachstumsrate über die Historie",
                 loc="left", fontsize=15, fontweight="bold", color=navy, pad=28)
    ax.text(0, 1.018, "Monatlich · preisgewichtet (DJIA) · 30 aktuelle Dow-Titel · Hybrid-Reverse-DCF",
            transform=ax.transAxes, fontsize=10, color="#555555")
    ax.grid(axis="y", color="#E5E5E5", lw=0.8); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f} %"))
    ax.set_xlim(dates.min(), dates.max().to_pydatetime() + pd.Timedelta(days=80))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=9)
    for col, color, label, dy in [("wavg_5y", orange, "5J", 5), ("wavg_10y", navy, "10J", -12)]:
        val = hist[col].iloc[-1] * 100
        ax.scatter([dates.iloc[-1]], [val], color=color, s=26, zorder=5)
        ax.annotate(f"{label}: {val:.1f} %".replace(".", ","), xy=(dates.iloc[-1], val),
                    xytext=(10, dy), textcoords="offset points", color=color, fontsize=9.5, fontweight="bold")

    ax = fig.add_subplot(gs[1], sharex=ax)
    ax.axhline(0, color="#999999", lw=0.9)
    ax.plot(dates, hist["delta_avg_5y"] * 100, color=orange, lw=2.0, label="5J-Delta zum 12M-Average")
    ax.plot(dates, hist["delta_avg_10y"] * 100, color=navy, lw=2.0, label="10J-Delta zum 12M-Average")
    ax.fill_between(dates, 0, hist["delta_avg_5y"] * 100, where=hist["delta_avg_5y"] < 0,
                    color="#C00000", alpha=0.18, interpolate=True, label="unter Average (5J)")
    ax.set_ylabel("Delta zum\n12M-Average (pp)")
    ax.grid(axis="y", color="#E5E5E5", lw=0.8); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:+.0f}".replace(".", ",")))
    ax.legend(loc="lower left", frameon=False, ncol=3, fontsize=8.5)
    ax.tick_params(axis="x", labelbottom=False)

    ax = fig.add_subplot(gs[2], sharex=ax)
    ax.plot(dates, hist["dow_close"], color=grey, lw=1.8)
    ax.set_ylabel("Dow Jones\n(Indexstand)")
    ax.grid(axis="y", color="#E5E5E5", lw=0.8); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}".replace(",", ".")))
    last = hist.iloc[-1]
    ax.annotate(f"{last['dow_close']:,.0f}".replace(",", "."), xy=(last["date"], last["dow_close"]),
                xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color="#444444")
    ax.tick_params(axis="x", labelbottom=False)

    ax = fig.add_subplot(gs[3], sharex=ax)
    cols = [f"w_{m}" for m in MODEL_ORDER]
    vals = [hist[c].fillna(0).values * 100 for c in cols]
    ax.stackplot(dates, *vals, labels=MODEL_ORDER,
                 colors=["#2F75B5", "#ED7D31", "#70AD47", "#FFC000"], alpha=0.92, lw=0.3, edgecolor="white")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Modell-Mix\n(Gewicht, %)")
    ax.grid(axis="y", color="#E5E5E5", lw=0.8); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f} %"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False, fontsize=8.5)

    fig.text(0.075, 0.025,
             f"Zeitraum: {dates.min():%d.%m.%Y}–{dates.max():%d.%m.%Y} · {len(hist)} Monatswerte · Abdeckung >= {MIN_COVERAGE:.0f} % des DJIA-Preisgewichts. "
             "Aktuelle 30 Dow-Titel (Survivorship Bias), keine historische Indexzusammensetzung. Diskontsätze je Titel konstant (S&P-Pipeline). Keine Anlageberatung.",
             fontsize=8.3, color="#666666")
    fig.savefig(OUT_PNG, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_workbook(hist: pd.DataFrame, snap: pd.DataFrame):
    from openpyxl.styles import Font, PatternFill, Alignment
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as xw:
        hist.to_excel(xw, sheet_name="Historie", index=False)
        last = hist.iloc[-1]
        rows = []
        def add(k, v, note=""):
            rows.append({"Kennzahl": k, "Wert": v, "Hinweis": note})
        add("Datum", last["date"].strftime("%Y-%m-%d"))
        add("Titel gelöst", f"{int(last['n_solved'])} von {int(last['n_priced'])}")
        add("Gewichtsabdeckung (%)", float(last["weight_coverage_pct"]))
        add("Implied 5J CAGR", float(last["wavg_5y"]))
        add("Implied 10J CAGR", float(last["wavg_10y"]))
        add("Median 5J CAGR", float(last["median_5y"]))
        add("Median 10J CAGR", float(last["median_10y"]))
        add("12M-Average 5J", float(last["ma12_wavg_5y"]))
        add("12M-Average 10J", float(last["ma12_wavg_10y"]))
        add("Delta Average 5J (pp)", float(last["delta_avg_5y"]) * 100)
        add("Delta Average 10J (pp)", float(last["delta_avg_10y"]) * 100)
        add("Realisierter Umsatz-CAGR 5J", float(last["real_wavg_5y"]))
        add("Realisierter Umsatz-CAGR 10J", float(last["real_wavg_10y"]))
        add("Delta Real 5J (pp)", float(last["delta_real_wavg_5y"]) * 100)
        add("Delta Real 10J (pp)", float(last["delta_real_wavg_10y"]) * 100)
        add("Dow Jones Stand", float(last["dow_close"]))
        pd.DataFrame(rows).to_excel(xw, sheet_name="Letzter Stand", index=False)
        cols = ["ticker", "name", "sector", "price", "shares_m", "mcap_usd_m", "ev_usd_m", "rev_ttm_usd_m",
                "fcff_margin", "fcfe_margin", "payout_avg_usd_m", "net_debt_usd_m", "model", "g5", "g10",
                "real_5y", "real_10y", "w_dow_all", "w_solved", "target_margin"]
        comp = snap[[c for c in cols if c in snap.columns]].copy()
        comp["delta_real_5y_pp"] = (comp["g5"] - comp["real_5y"]) * 100
        comp["delta_real_10y_pp"] = (comp["g10"] - comp["real_10y"]) * 100
        comp = comp.sort_values("g5", ascending=False)
        comp.to_excel(xw, sheet_name="Unternehmen", index=False)
        notes = pd.DataFrame([
            ("Universum", "30 aktuelle Dow-Jones-Titel (Wikipedia-Liste, Stand 18.12.2026; Onvista-Referenzliste geprüft). Preisgewichtet (DJIA): Gewicht = Preis / Summe der 30 Preise, historische Kurse split-bereinigt zurückgerechnet."),
            ("Historie", "Monatlich ab 2009-08 (Abdeckung >= 60 % des DJIA-Preisgewichts) bis 18.12.2026. Preise yfinance; Finanzdaten SEC EDGAR XBRL, originale Filing-Werte, TTM nach 45 Tagen Meldeverzug."),
            ("Modelle", "Hybrid wie S&P 500: FCFF/EV für Nicht-Financials mit FCFF-Marge >= 2 %; Target-Margin FCFF/EV bei dünner/negativer FCFF-Marge (< 2 %, Zielmarge = Sektor-Durchschnitt stabiler positiver Margen); FCFE/Ke für Financials mit positiver FCFE-Marge; Aktionärsrendite/DDM sonst. WACC/Ke je Titel konstant aus der S&P-500-Pipeline (5J-Beta, rf 4,859 %, ERP 5 %)."),
            ("Delta Average", "Implied CAGR minus eigener 12M-Durchschnitt (rolling 12 Monate, min_periods=6)."),
            ("Delta Real", "Implied CAGR minus trailing realisierter Umsatz-CAGR (TTM-Umsatz vs. TTM-Umsatz 5 bzw. 10 Jahre früher, gewichtet). Positive Werte = Markt preist mehr Wachstum ein als zuletzt geliefert."),
            ("Grenzen", "Survivorship Bias: heutige 30 Dow-Titel, keine historische Indexzusammensetzung; DJIA-Kurs ist offizieller Index mit historischer Zusammensetzung. Datenlücken 2009–2016 (GOOGL ab 2014, AXP ab 2016, DIS ab 2017; GS ab 2012). Brutto-CapEx, Sektorklassen, Finanzmodelle nur Näherung. Keine Anlageberatung."),
        ], columns=["Thema", "Methode / Annahme"])
        notes.to_excel(xw, sheet_name="Methodik", index=False)
        wb = xw.book
        for ws in wb.worksheets:
            ws.freeze_panes = "A2"
            for col_cells in ws.columns:
                letter = col_cells[0].column_letter
                max_len = max((len(str(c.value)) if c.value is not None else 0) for c in col_cells[:80])
                ws.column_dimensions[letter].width = min(max(11, max_len + 2), 70)
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="1F3864")
                cell.alignment = Alignment(wrap_text=True, vertical="center")
            ws.row_dimensions[1].height = 30
            ws.auto_filter.ref = ws.dimensions

        # Historie: Prozente als echte Prozentwerte, Delta mit Vorzeichen
        ws = wb["Historie"]
        delta_cols = {c for c in range(1, ws.max_column + 1)
                      if str(ws.cell(row=1, column=c).value or "").startswith(("delta_", "fwd_"))}
        pct_cols = {c for c in range(1, ws.max_column + 1)
                    if str(ws.cell(row=1, column=c).value or "").startswith(("w_", "ma12_", "real_ma12_"))
                    or str(ws.cell(row=1, column=c).value or "") in
                    ("wavg_5y", "wavg_10y", "median_5y", "median_10y", "real_wavg_5y", "real_wavg_10y", "real_agg_5y", "real_agg_10y")}
        cov_cols = {c for c in range(1, ws.max_column + 1)
                    if "coverage" in str(ws.cell(row=1, column=c).value or "")}
        for row in range(2, ws.max_row + 1):
            for c in range(1, ws.max_column + 1):
                cell = ws.cell(row=row, column=c)
                if c in delta_cols:
                    cell.number_format = "+0.0%;-0.0%;0.0%"
                elif c in pct_cols:
                    cell.number_format = "0.0%"
                elif c in cov_cols:
                    cell.number_format = "0.0"
                elif str(ws.cell(row=1, column=c).value or "") == "dow_close":
                    cell.number_format = "#,##0.0"
                elif str(ws.cell(row=1, column=c).value or "") == "date":
                    cell.number_format = "yyyy-mm-dd"

        # Letzter Stand: Kennzahlenformate
        ws2 = wb["Letzter Stand"]
        for row in range(2, ws2.max_row + 1):
            k = str(ws2.cell(row=row, column=1).value or "")
            cell = ws2.cell(row=row, column=2)
            if isinstance(cell.value, float):
                if k == "Dow Jones Stand":
                    cell.number_format = "#,##0.0"
                elif k == "Gewichtsabdeckung (%)":
                    cell.number_format = "0.0"
                elif "(pp)" in k:
                    cell.number_format = "+0.00;-0.00;0.00"
                elif k.startswith("Titel"):
                    cell.number_format = "General"
                else:
                    cell.number_format = "0.0%"

        # Unternehmen: explizite Formate je Spalte
        wsu = wb["Unternehmen"]
        pct_names = {"fcff_margin", "fcfe_margin", "target_margin", "g5", "g10", "real_5y", "real_10y", "w_dow_all", "w_solved"}
        money_names = {"price", "shares_m", "mcap_usd_m", "ev_usd_m", "rev_ttm_usd_m", "payout_avg_usd_m", "net_debt_usd_m"}
        pp_names = {"delta_real_5y_pp", "delta_real_10y_pp"}
        for c in range(1, wsu.max_column + 1):
            h = str(wsu.cell(row=1, column=c).value or "")
            for row in range(2, wsu.max_row + 1):
                cell = wsu.cell(row=row, column=c)
                if h in pct_names:
                    cell.number_format = "0.0%"
                elif h in pp_names:
                    cell.number_format = "+0.0;-0.0;0.0"
                elif h in money_names:
                    cell.number_format = "#,##0.0"

        # Methodik: Umbruch in Spalte B
        wsm = wb["Methodik"]
        for row in range(2, wsm.max_row + 1):
            wsm.cell(row=row, column=2).alignment = Alignment(wrap_text=True, vertical="top")


if __name__ == "__main__":
    main()
