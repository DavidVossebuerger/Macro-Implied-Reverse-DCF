#!/usr/bin/env python3
"""Hybrid-Index: monatliche Historie der impliziten Wachstumsrate.

Verwendet die maximal kohärente Historie aus vorhandenen Quartals-Workbooks
(TTM-Fundamentaldaten ab ca. November 2022) und täglichen yfinance-Kursen.
Erzeugt:
- sp500_hybrid_index_history.csv
- sp500_hybrid_index_history.png
"""
from __future__ import annotations

import argparse
import os
from datetime import timedelta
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
from build_sp500_tg_4stage import pv_fcff_kvd, target_margin_pv_kvd

ROOT = Path(__file__).resolve().parent.parent
FIN_MANIFEST = ROOT / "data/sp500/financials_manifest.csv"
OHLC_DIR = ROOT / "data/sp500/yfinance_ohlc"
COMPANY = ROOT / "results/sp500/sp500_hybrid_index_company.csv"
WEIGHTS = ROOT / "data/market/sp500_weights.csv"
SP500_FILE = ROOT / "data/market/SP500.csv"
FX_FILE = ROOT / "data/market/fx_rates.csv"
PANEL_CACHE = ROOT / "data/sp500/history_ttm_panel.pkl"
OUT_CSV = ROOT / "results/sp500/sp500_hybrid_index_history.csv"
OUT_PNG = ROOT / "results/sp500/sp500_hybrid_index_history.png"
MACRO_METRICS = ROOT / "results/sp500/sp500_macro_metrics.csv"
SECTOR_TG = ROOT / "results/gics_level2_tg/sp500_sector_tg_company.csv"
TG_4STAGE = ROOT / "results/sp500/tg_4stage/sp500_tg_4stage_base_company.csv"
BENCH_W_US = 0.60

REPORTING_LAG_DAYS = 45
FALLBACK_TAX = 0.21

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
    ticker, relfile, fx, cutoff = args
    wb = openpyxl.load_workbook(ROOT / relfile, read_only=True, data_only=True)
    d, inc = b.read_sheet(wb, "INCOME_STATEMENT")
    cd, cf = b.read_sheet(wb, "CASH_FLOW")
    bd, bs = b.read_sheet(wb, "BALANCE_SHEET")
    kd, ks = b.read_sheet(wb, "KEY_STATS")
    wb.close()

    n = len(d)
    if n < 4:
        return []

    rev = None
    for lab in ["Total Revenues", "Total Revenues Before Provision for Credit Losses",
                "Total Revenue", "Revenues"]:
        cand = b.get(inc, lab)
        if np.isfinite(cand).any():
            rev = cand
            break
    if rev is None:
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
    if not np.isfinite(cash_bs).any():
        cash_bs = b.align_to_dates(b.get(bs, "Cash and Cash Equivalents"), bd, d)
    tcl = b.align_to_dates(b.get(bs, "Total Current Liabilities"), bd, d)
    std = b.align_to_dates(b.get(bs, "Short-Term Debt"), bd, d)
    cpltd = b.align_to_dates(b.get(bs, "Current Portion of Long-Term Debt"), bd, d)
    cplease = b.align_to_dates(b.get(bs, "Current Portion of Leases"), bd, d)

    ks_cash = b.align_to_dates(b.get(ks, "- Cash"), kd, d)
    ks_debt = b.align_to_dates(b.get(ks, "+ Debt"), kd, d)

    # Payout (Dividenden + Netto-Buybacks), identisch zum Hybridmodell
    div = b.get(cf, "Common Share Dividends Paid")
    netcr = b.get(cf, "Net Issuance / (Repurchases) of Common Shares")
    rep = b.get(cf, "Repurchases of Common Shares")
    iss = b.get(cf, "Issuance of Common Shares")
    alt = np.where(np.isfinite(rep) | np.isfinite(iss),
                   np.nan_to_num(rep, nan=0.0) + np.nan_to_num(iss, nan=0.0), np.nan)
    net = np.where(np.isfinite(netcr), netcr, alt)
    has_pay = np.isfinite(div) | np.isfinite(net)
    payout_q = np.where(has_pay, -(np.nan_to_num(div, nan=0.0) + np.nan_to_num(net, nan=0.0)), np.nan)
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
    nwc = (tca - cash_bs) - (tcl - std0 - cpltd0 - cplease0)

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

        # Letzte verfügbare Cash-/Debt-Werte bis zum Bilanzstichtag i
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
            "fiscal_date": d[i],
            "avail_date": min(d[i] + pd.Timedelta(days=REPORTING_LAG_DAYS), cutoff),
            "rev_ttm_usd_m": float(rev_ttm[i]) * fx,
            "fcff_margin": float(fcff_m),
            "fcfe_margin": float(fcfe_m) if np.isfinite(fcfe_m) else np.nan,
            "payout_avg_usd_m": float(payout_base) * fx if np.isfinite(payout_base) else np.nan,
            "net_debt_usd_m": (debt_i - cash_i) * fx,
        })
    return rows


def build_panel(manifest, fx_map, cutoff, refresh=False):
    if PANEL_CACHE.exists() and not refresh:
        with open(PANEL_CACHE, "rb") as f:
            return pickle.load(f)
    tasks = []
    for m in manifest.itertuples(index=False):
        t = m.ticker
        fx = fx_map.get(b.REPORTING_CCY.get(t, "USD"), 1.0)
        tasks.append((t, m.file, fx, cutoff))
    n_workers = min(8, os.cpu_count() or 4)
    rows = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for k, res in enumerate(ex.map(extract_one, tasks, chunksize=4), 1):
            rows.extend(res)
            if k % 100 == 0:
                print(f"  gelesen: {k}/{len(tasks)}")
    panel = pd.DataFrame(rows)
    panel.to_pickle(PANEL_CACHE)
    return panel


def load_prices(tickers):
    series = {}
    for t in tickers:
        p = OHLC_DIR / f"{t}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p, parse_dates=["Date"]).dropna(subset=["Close"])
        if len(df):
            series[t] = df.set_index("Date")["Close"]
    px = pd.DataFrame(series).sort_index()
    return px.ffill()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="TTM-Panel neu aus Workbooks lesen")
    parser.add_argument("--tg-mode", choices=["sector", "4stage"], default="sector",
                        help="Terminal Growth: GICS-Level-2-Sektor-TG oder 4-Stufen-KI-Base-Modell")
    args = parser.parse_args()
    global OUT_CSV, OUT_PNG
    if args.tg_mode == "4stage":
        OUT_CSV = OUT_CSV.with_name("sp500_hybrid_index_history_4stage.csv")
        OUT_PNG = OUT_PNG.with_name("sp500_hybrid_index_history_4stage.png")

    comp = pd.read_csv(COMPANY)
    w = pd.read_csv(WEIGHTS)
    comp = comp.merge(w[["symbol", "price_usd"]], left_on="ticker", right_on="symbol", how="left")
    comp["shares_m"] = comp["market_cap_usd_m"] / comp["price_usd"]
    # Free-Float-Gewichtungsanteile: aktuelle Indexgewichte / aktueller Kurs
    comp["index_shares"] = comp["weight_pct"] / comp["price_usd"]
    # Terminal Growth: Default = GICS-Level-2-Sektor-TG je Titel
    gtg = pd.read_csv(SECTOR_TG)[["ticker", "industry_group", "g_sector_tg_pct"]]
    comp = comp.drop(columns=[c for c in ["industry_group", "g_sector_tg_pct", "tg"] if c in comp.columns], errors="ignore")
    comp = comp.merge(gtg, on="ticker", how="left")
    comp["tg"] = pd.to_numeric(comp["g_sector_tg_pct"], errors="coerce") / 100.0
    meta_cols = ["ticker", "company", "sector", "weight_pct", "ke", "wacc", "shares_m", "index_shares", "tg"]
    if args.tg_mode == "4stage":
        t4 = pd.read_csv(TG_4STAGE)[["ticker", "tg_4stage", "roic_tv", "nopat_margin", "j_drag"]]
        comp = comp.drop(columns=[c for c in ["tg_4stage", "roic_tv", "nopat_margin", "j_drag"] if c in comp.columns], errors="ignore")
        comp = comp.merge(t4, on="ticker", how="left")
        meta_cols += ["tg_4stage", "roic_tv", "nopat_margin", "j_drag"]
    meta = comp[meta_cols].copy()

    fx_df = pd.read_csv(FX_FILE)
    fx_map = dict(zip(fx_df["currency"], fx_df["usd_per_unit"].astype(float)))
    manifest = pd.read_csv(FIN_MANIFEST)
    cutoff = pd.read_csv(OHLC_DIR / "AAPL.csv", parse_dates=["Date"])["Date"].max()
    print("Lese Quartalsdaten ...")
    panel = build_panel(manifest, fx_map, cutoff, refresh=args.refresh)
    print(f"TTM-Panel: {len(panel):,} Zeilen, {panel.ticker.nunique()} Titel, "
          f"{panel.avail_date.min():%Y-%m-%d} bis {panel.avail_date.max():%Y-%m-%d}")

    px = load_prices(comp["ticker"].tolist())
    print(f"Kursmatrix: {px.shape[0]} Tage x {px.shape[1]} Titel")

    sp = pd.read_csv(SP500_FILE, parse_dates=["Date"]).set_index("Date")["Close"].sort_index()
    # Monatsenden aus Handelskaleder + aktueller letzter Kurstag
    ohlc_dates = pd.read_csv(OHLC_DIR / "AAPL.csv", parse_dates=["Date"])["Date"]
    cal = pd.DatetimeIndex(sorted(set(sp.index) | set(ohlc_dates)))
    month_ends = pd.Series(cal, index=cal).groupby([cal.year, cal.month]).max().values
    month_ends = pd.DatetimeIndex(sorted(set(pd.to_datetime(month_ends)) | {ohlc_dates.max()}))
    grid = [d for d in month_ends if d >= pd.Timestamp("2022-06-30")]
    print(f"Monatsraster: {len(grid)} Termine ({grid[0]:%Y-%m-%d} bis {grid[-1]:%Y-%m-%d})")

    out_rows = []
    for d in grid:
        avail = panel[panel["avail_date"] <= d]
        if avail.empty:
            continue
        cs = avail.sort_values("avail_date").groupby("ticker", as_index=False).tail(1)
        cs = cs.merge(meta, on="ticker", how="left")
        # Aktueller Preis (forward-filled)
        if d not in px.index:
            pdate = px.index[px.index <= d].max()
            if pd.isna(pdate):
                continue
            prices = px.loc[pdate]
        else:
            prices = px.loc[d]
        cs["price"] = cs["ticker"].map(prices)
        cs = cs[cs["price"].notna() & (cs["price"] > 0)].copy()
        if cs.empty:
            continue
        cs["mcap_usd_m"] = cs["price"] * cs["shares_m"]
        cs["ev_usd_m"] = cs["mcap_usd_m"] + cs["net_debt_usd_m"]
        cs["w_mcap"] = cs["price"] * cs["index_shares"]

        isfin = cs["sector"].eq("Financials")
        has_fcff = cs["fcff_margin"].gt(0) & cs["rev_ttm_usd_m"].gt(0)
        has_fcfe = cs["fcfe_margin"].gt(0) & cs["rev_ttm_usd_m"].gt(0)
        cs["model"] = np.select(
            [~isfin & has_fcff, ~isfin & ~has_fcff, isfin & has_fcfe],
            ["FCFF/EV (bestehend)", "Target-Margin FCFF/EV", "FCFE/Ke (Financials)"],
            default="Shareholder Yield/DDM (Financials)",
        )
        pos = cs[cs["fcff_margin"] > 0]
        tm = pos.groupby("sector")["fcff_margin"].mean().to_dict()
        overall = float(pos["fcff_margin"].mean()) if len(pos) else 0.0
        cs["target_margin"] = cs["sector"].map(tm).fillna(overall)

        g5 = np.full(len(cs), np.nan)
        g10 = np.full(len(cs), np.nan)
        for k, r in enumerate(cs.itertuples(index=False)):
            model = r.model
            tg = float(r.tg) if np.isfinite(r.tg) else TG
            kvd = args.tg_mode == "4stage"
            if kvd and np.isfinite(getattr(r, "tg_4stage", np.nan)):
                tg = float(r.tg_4stage)
            try:
                if kvd and model == "FCFF/EV (bestehend)":
                    rev, fcfm = r.rev_ttm_usd_m, r.fcff_margin
                    target, rate = r.ev_usd_m, r.wacc
                    if not (np.isfinite(rev) and rev > 0 and np.isfinite(fcfm) and fcfm > 0
                            and np.isfinite(rate) and rate > tg):
                        continue
                    roic_tv = float(r.roic_tv) if np.isfinite(r.roic_tv) else rate
                    npm = float(r.nopat_margin) if np.isfinite(r.nopat_margin) and r.nopat_margin > 0 else np.nan
                    if not np.isfinite(npm):
                        npm = fcfm / max(1.0 - tg / roic_tv, 0.05)
                    drag = float(r.j_drag) if np.isfinite(r.j_drag) else 0.0
                    for h in (5, 10):
                        g, st = robust_solve(lambda x, h=h: pv_fcff_kvd(x, rev, fcfm, rate, h, tg, drag, npm, roic_tv) - target)
                        if st.startswith("OK"):
                            if h == 5:
                                g5[k] = g
                            else:
                                g10[k] = g
                elif kvd and model == "Target-Margin FCFF/EV":
                    rev, m0, mt, rate = r.rev_ttm_usd_m, r.fcff_margin, r.target_margin, r.wacc
                    if not (np.isfinite(rev) and rev > 0 and np.isfinite(mt) and np.isfinite(rate) and rate > tg):
                        continue
                    roic_tv = float(r.roic_tv) if np.isfinite(r.roic_tv) else rate
                    npm = float(r.nopat_margin) if np.isfinite(r.nopat_margin) and r.nopat_margin > 0 else np.nan
                    if not np.isfinite(npm):
                        npm = mt / max(1.0 - tg / roic_tv, 0.05)
                    drag = float(r.j_drag) if np.isfinite(r.j_drag) else 0.0
                    for h in (5, 10):
                        g, st = robust_solve(lambda x, h=h: target_margin_pv_kvd(x, rev, m0, mt, rate, h, tg, drag, npm, roic_tv) - r.ev_usd_m)
                        if st.startswith("OK"):
                            if h == 5:
                                g5[k] = g
                            else:
                                g10[k] = g
                elif model == "FCFF/EV (bestehend)":
                    base = r.rev_ttm_usd_m * r.fcff_margin
                    target, rate = r.ev_usd_m, r.wacc
                    if not (np.isfinite(base) and base > 0 and np.isfinite(rate) and rate > tg):
                        continue
                    for h in (5, 10):
                        g, st = robust_solve(lambda x, h=h, base=base, target=target, rate=rate, tg=tg:
                                             base * pv_factor(x, rate, h, tg) - target)
                        if st.startswith("OK"):
                            if h == 5:
                                g5[k] = g
                            else:
                                g10[k] = g
                elif model == "Target-Margin FCFF/EV":
                    rev, m0, mt, rate = r.rev_ttm_usd_m, r.fcff_margin, r.target_margin, r.wacc
                    if not (np.isfinite(rev) and rev > 0 and np.isfinite(mt) and np.isfinite(rate) and rate > tg):
                        continue
                    for h in (5, 10):
                        g, st = robust_solve(lambda x, h=h, rev=rev, m0=m0, mt=mt, rate=rate, tg=tg:
                                             target_margin_pv(x, rev, m0, mt, rate, h, tg) - r.ev_usd_m)
                        if st.startswith("OK"):
                            if h == 5:
                                g5[k] = g
                            else:
                                g10[k] = g
                elif model == "FCFE/Ke (Financials)":
                    base = r.rev_ttm_usd_m * r.fcfe_margin
                    target, rate = r.mcap_usd_m, r.ke
                    if not (np.isfinite(base) and base > 0 and np.isfinite(rate) and rate > tg):
                        continue
                    for h in (5, 10):
                        g, st = robust_solve(lambda x, h=h, base=base, target=target, rate=rate, tg=tg:
                                             base * pv_factor(x, rate, h, tg) - target)
                        if st.startswith("OK"):
                            if h == 5:
                                g5[k] = g
                            else:
                                g10[k] = g
                else:
                    base = r.payout_avg_usd_m
                    target, rate = r.mcap_usd_m, r.ke
                    if not (np.isfinite(base) and base > 0 and np.isfinite(rate) and rate > tg):
                        continue
                    for h in (5, 10):
                        g, st = robust_solve(lambda x, h=h, base=base, target=target, rate=rate, tg=tg:
                                             base * pv_factor(x, rate, h, tg) - target)
                        if st.startswith("OK"):
                            if h == 5:
                                g5[k] = g
                            else:
                                g10[k] = g
            except Exception:
                continue
        cs["g5"], cs["g10"] = g5, g10
        solved = cs[cs["g5"].notna() & cs["g10"].notna()].copy()
        if solved.empty:
            continue
        solved["w"] = solved["w_mcap"] / solved["w_mcap"].sum()
        row = {
            "date": d,
            "n_priced": len(cs),
            "n_solved": len(solved),
            "weight_coverage_pct": float(solved["weight_pct"].sum()),
            "wavg_5y": float((solved["w"] * solved["g5"]).sum()),
            "wavg_10y": float((solved["w"] * solved["g10"]).sum()),
            "median_5y": float(solved["g5"].median()),
            "median_10y": float(solved["g10"].median()),
            "sp500_close": float(sp.loc[:d].iloc[-1]) if (sp.index <= d).any() else np.nan,
        }
        for mn in MODEL_ORDER:
            sm = solved[solved["model"] == mn]
            row[f"w_{mn}"] = float(sm["w"].sum())
        out_rows.append(row)

    hist = pd.DataFrame(out_rows)
    hist["date"] = pd.to_datetime(hist["date"])
    bench = consumer_spending_benchmark()
    for h in (5, 10):
        hist[f"consumer_bench_{h}y"] = bench[h]
        hist[f"delta_consumer_{h}y"] = hist[f"wavg_{h}y"] - bench[h]
    # Einfache, feste gleitende Durchschnitte (nicht auf Crashs gefittet): 12 Monate
    for h in (5, 10):
        hist[f"ma12_wavg_{h}y"] = hist[f"wavg_{h}y"].rolling(12, min_periods=6).mean()
        hist[f"ma12_delta_consumer_{h}y"] = hist[f"delta_consumer_{h}y"].rolling(12, min_periods=6).mean()
    hist.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print("\nHistorie:")
    show = hist[hist["weight_coverage_pct"] >= 50]
    print(show[["date", "n_solved", "weight_coverage_pct", "wavg_5y", "wavg_10y"]].to_string(
        index=False, formatters={"date": "{:%Y-%m-%d}".format, "weight_coverage_pct": "{:.2f}".format,
                                 "wavg_5y": "{:.2%}".format, "wavg_10y": "{:.2%}".format}))
    last = hist.iloc[-1]
    print(f"\nLetzter Punkt {last.date:%Y-%m-%d}: 5J {last.wavg_5y:.2%}, 10J {last.wavg_10y:.2%}, "
          f"Coverage {last.weight_coverage_pct:.2f}%")

    make_chart(hist)
    print("Wrote:", OUT_CSV, OUT_PNG)


def consumer_spending_benchmark():
    """Makro-Benchmark Umsatzwachstum: 60 % US-PCE ex Fremdreise + 40 % Auslandskonsum (USD)."""
    m = pd.read_csv(MACRO_METRICS)
    md = dict(zip(m["metric"], m["value"].astype(float)))
    return {h: BENCH_W_US * md[f"us_pce_ex_foreign_travel_{h}y"]
            + (1.0 - BENCH_W_US) * md[f"foreign_consumption_usd_{h}y"] for h in (5, 10)}


def make_chart(hist):
    plot = hist[hist["weight_coverage_pct"] >= 50].copy()
    dates = plot["date"]
    bench = consumer_spending_benchmark()
    navy, orange, grey = "#1F3864", "#C55A11", "#7F7F7F"
    model_colors = {
        "FCFF/EV (bestehend)": "#2F75B5",
        "Target-Margin FCFF/EV": "#ED7D31",
        "FCFE/Ke (Financials)": "#70AD47",
        "Shareholder Yield/DDM (Financials)": "#FFC000",
    }
    model_labels = {
        "FCFF/EV (bestehend)": "FCFF/EV bestehend",
        "Target-Margin FCFF/EV": "Target-Margin FCFF/EV",
        "FCFE/Ke (Financials)": "FCFE/Ke Financials",
        "Shareholder Yield/DDM (Financials)": "Aktionärsrendite/DDM",
    }
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#BFBFBF",
        "axes.linewidth": 0.8, "axes.labelcolor": "#333333", "xtick.color": "#555555",
        "ytick.color": "#555555", "figure.facecolor": "white", "axes.facecolor": "white",
    })
    fig = plt.figure(figsize=(13, 12.5))
    gs = fig.add_gridspec(4, 1, height_ratios=[3.0, 1.35, 1.15, 1.45], hspace=0.30,
                          left=0.075, right=0.965, top=0.915, bottom=0.105)

    # Panel 1: implizite Wachstumsrate
    ax = fig.add_subplot(gs[0])
    ax.plot(dates, plot["wavg_5y"] * 100, color=orange, lw=2.4, label="5-Jahres-Horizont")
    ax.plot(dates, plot["wavg_10y"] * 100, color=navy, lw=2.6, label="10-Jahres-Horizont")
    if "ma12_wavg_5y" in plot.columns:
        ax.plot(dates, plot["ma12_wavg_5y"] * 100, color=orange, lw=1.4, ls=":", alpha=0.9,
                label="12M-Durchschnitt 5J")
        ax.plot(dates, plot["ma12_wavg_10y"] * 100, color=navy, lw=1.4, ls=":", alpha=0.9,
                label="12M-Durchschnitt 10J")
    ax.axhline(bench[5] * 100, color=orange, lw=1.3, ls="--", alpha=0.8,
               label=f"Konsum-Benchmark 5J: {bench[5]*100:.1f} %")
    ax.axhline(bench[10] * 100, color=navy, lw=1.3, ls="--", alpha=0.8,
               label=f"Konsum-Benchmark 10J: {bench[10]*100:.1f} %")
    ax.fill_between(dates, plot["wavg_10y"] * 100, plot["wavg_5y"] * 100, color=orange, alpha=0.07)
    ax.set_ylabel("Implizites Umsatz-/FCF-Wachstum p.a. (%)")
    ax.set_title("S&P 500 Hybrid-Index: implizite Wachstumsrate über die verfügbare Historie",
                 loc="left", fontsize=15, fontweight="bold", color="#1F3864", pad=28)
    ax.text(0, 1.018, "Marktkapitalisierungsgewichteter Durchschnitt · monatlich · alle 503 Titel, dynamische Modellzuordnung",
            transform=ax.transAxes, fontsize=10, color="#555555")
    ax.grid(axis="y", color="#E5E5E5", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f} %"))
    ax.set_xlim(dates.min(), dates.max().to_pydatetime() + timedelta(days=80))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=9.5)
    # Endwerte markieren
    for col, color, label, dy in [("wavg_5y", orange, "5J", 4), ("wavg_10y", navy, "10J", -12)]:
        val = plot[col].iloc[-1] * 100
        ax.scatter([dates.iloc[-1]], [val], color=color, s=28, zorder=5)
        ax.annotate(f"{label}: {val:.1f} %".replace(".", ","), xy=(dates.iloc[-1], val),
                    xytext=(10, dy), textcoords="offset points", color=color, fontsize=10, fontweight="bold")
    # Start- und Extremwerte annotieren
    imax5 = plot["wavg_5y"].idxmax()
    ax.annotate(f"5J-Hoch {plot.loc[imax5, 'wavg_5y']*100:.1f} %".replace(".", ","),
                xy=(plot.loc[imax5, "date"], plot.loc[imax5, "wavg_5y"] * 100),
                xytext=(8, 10), textcoords="offset points", fontsize=9, color=orange)
    imax10 = plot["wavg_10y"].idxmax()
    ax.annotate(f"10J-Hoch {plot.loc[imax10, 'wavg_10y']*100:.1f} %".replace(".", ","),
                xy=(plot.loc[imax10, "date"], plot.loc[imax10, "wavg_10y"] * 100),
                xytext=(-12, 16), textcoords="offset points", ha="right", fontsize=9, color=navy)

    # Panel 2: Delta zum Konsum-Benchmark
    axd = fig.add_subplot(gs[1], sharex=ax)
    d5 = plot["delta_consumer_5y"] * 100
    d10 = plot["delta_consumer_10y"] * 100
    axd.axhline(0, color="#999999", lw=0.9)
    axd.plot(dates, d5, color=orange, lw=2.0, label="5J-Implied minus Konsum-Benchmark 5J")
    axd.plot(dates, d10, color=navy, lw=2.0, label="10J-Implied minus Konsum-Benchmark 10J")
    if "ma12_delta_consumer_5y" in plot.columns:
        axd.plot(dates, plot["ma12_delta_consumer_5y"] * 100, color="#7F7F7F", lw=2.2,
                 label="12M-Durchschnitt (5J-Delta)")
        axd.plot(dates, plot["ma12_delta_consumer_10y"] * 100, color="#404040", lw=1.8, ls=":",
                 label="12M-Durchschnitt (10J-Delta)")
    axd.fill_between(dates, 0, d10, where=d10 >= 0, color=navy, alpha=0.08, interpolate=True)
    axd.fill_between(dates, 0, d10, where=d10 < 0, color="#C00000", alpha=0.08, interpolate=True)
    axd.set_ylabel("Delta ggü.\nKonsum-Benchmark (pp)")
    axd.grid(axis="y", color="#E5E5E5", lw=0.8)
    axd.set_axisbelow(True)
    axd.spines[["top", "right"]].set_visible(False)
    axd.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"+{x:.0f} pp" if x > 0 else f"{x:.0f} pp"))
    for s, color, dy in [(d5, orange, 6), (d10, navy, -12)]:
        val = s.iloc[-1]
        axd.scatter([dates.iloc[-1]], [val], color=color, s=22, zorder=5)
        axd.annotate(f"{val:+.1f} pp".replace(".", ","), xy=(dates.iloc[-1], val),
                     xytext=(10, dy), textcoords="offset points", color=color, fontsize=9.5, fontweight="bold")
    axd.legend(loc="upper left", frameon=False, ncol=3, fontsize=8.5)
    axd.tick_params(axis="x", labelbottom=False)

    # Panel 3: S&P 500 Level
    ax2 = fig.add_subplot(gs[2], sharex=ax)
    ax2.plot(plot["date"], plot["sp500_close"], color=grey, lw=1.8)
    ax2.set_ylabel("S&P 500\n(Indexstand)")
    ax2.grid(axis="y", color="#E5E5E5", lw=0.8)
    ax2.set_axisbelow(True)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}".replace(",", ".")))
    ok = plot["sp500_close"].notna()
    if ok.any():
        last_sp = plot.loc[ok].iloc[-1]
        ax2.annotate(f"{last_sp['sp500_close']:,.0f}".replace(",", "."),
                     xy=(last_sp["date"], last_sp["sp500_close"]), xytext=(8, 0),
                     textcoords="offset points", va="center", fontsize=9.5, color="#444444")
    ax2.tick_params(axis="x", labelbottom=False)

    # Panel 4: Modellzusammensetzung
    ax3 = fig.add_subplot(gs[3], sharex=ax)
    cols = [f"w_{m}" for m in MODEL_ORDER]
    vals = [plot[c].fillna(0).values * 100 for c in cols]
    ax3.stackplot(dates, *vals, labels=[model_labels[m] for m in MODEL_ORDER],
                  colors=[model_colors[m] for m in MODEL_ORDER], alpha=0.92, lw=0.3, edgecolor="white")
    ax3.set_ylim(0, 100)
    ax3.set_ylabel("Modell-Mix\n(Gewicht, %)")
    ax3.grid(axis="y", color="#E5E5E5", lw=0.8)
    ax3.set_axisbelow(True)
    ax3.spines[["top", "right"]].set_visible(False)
    ax3.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f} %"))
    ax3.xaxis.set_major_locator(mdates.YearLocator())
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax3.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False, fontsize=9.5)

    # Gemeinsame Fußnote
    cov_min = plot["weight_coverage_pct"].min()
    fig.text(0.075, 0.03,
             f"Zeitraum: {plot['date'].min():%d.%m.%Y}–{plot['date'].max():%d.%m.%Y} (maximale kohärente TTM-Historie; 45 Tage Meldeverzug). "
             f"Abdeckung: {cov_min:.1f}–100 % des aktuellen Indexgewichts. Diskontsätze je Titel konstant; "
             "Gewichte aus aktuellen Indexgewichten × historischem Kurs (Free-Float konstant), auf gelöste Titel normalisiert. "
             f"Konsum-Benchmark: 60 % US-PCE ex Fremdreise + 40 % Auslandskonsum in USD (BEA/World Bank), "
             f"5J {bench[5]*100:.1f} % / 10J {bench[10]*100:.1f} % p.a.",
             fontsize=8.5, color="#666666")

    fig.savefig(OUT_PNG, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
