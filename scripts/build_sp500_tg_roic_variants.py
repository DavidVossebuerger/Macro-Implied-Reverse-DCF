#!/usr/bin/env python3
"""Company-specific time-varying terminal growth (TG) and terminal-ROIC variant.

Part A: TG path
  Macro anchor (monthly, USD): 2.0% + 0.5 * (trailing 3Y average US CPI YoY - 2.0%),
  clipped to [1.75%, 3.0%]. US CPI (TradingEconomics, Macrodata) from 2016-10;
  before that a PCE proxy = BEA nominal PCE YoY - 1.8pp (quarterly, interpolated).
  Company/sector adjustment: 0.12*(firm revenue growth - sector median) +
  0.30*(sector median - universe median), clipped to +/-0.6pp. Growth is the
  trailing 3Y revenue CAGR (fallback 1Y YoY) from the TTM panel, clipped to
  [-15%, +30%]. Final TG = clip(anchor + adjustment, 1.0%, 3.75%), additionally
  capped at min(WACC, Ke) - 1.0pp. Applied to the S&P 500 snapshot, S&P 500
  monthly history and Dow Jones monthly history.

Part B: terminal ROIC variant (S&P 500)
  From the Perplexity workbooks: TTM EBIT, effective tax (0-35%), NOPAT, invested
  capital (debt + equity - cash, 4-quarter average), ROIC. For FCFF/EV titles
  with positive EBIT margin and ROIC, the terminal value becomes
      TV_H = NOPAT_{H+1} * (1 - g_T / ROIC_T) / (WACC - g_T)
  instead of the Gordon-growth FCF terminal value. Scenarios: company ROIC and
  sector-median ROIC, each with baseline TG (2.5%) and with company-specific TG;
  monthly S&P 500 history with the ROIC variant (company ROIC, baseline TG).
  All other titles stay at baseline in the ROIC-only rows; combined rows use the
  company TG for non-eligible titles.

Outputs: data/macro/us_tg_anchor_monthly.csv, results/sp500/tg_roic/*,
docs/sp500_tg_roic_variants.md. No API calls.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import build_sp500_hybrid_index_reverse_dcf as hy  # noqa: E402
import build_sp500_hybrid_index_history as sph  # noqa: E402
import build_dow_hybrid_history as dh  # noqa: E402
from build_sp500_hybrid_index_reverse_dcf import robust_solve, target_margin_pv, pv_factor  # noqa: E402

MACRODATA = Path("/home/davidv/Dokumente/Infrastruktur/Macrodata-Dashbord")
OUT = ROOT / "results/sp500/tg_roic"
DOC = ROOT / "docs/sp500_tg_roic_variants.md"
ANCHOR_CSV = ROOT / "data/macro/us_tg_anchor_monthly.csv"
ANCHOR_MULTI_CSV = ROOT / "data/macro/tg_macro_anchor_monthly.csv"
CCY_COUNTRY = {
    "USD": "united-states", "EUR": "euro-area", "JPY": "japan", "GBP": "united-kingdom",
    "CAD": "canada", "CHF": "switzerland", "AUD": "australia", "HKD": "hong-kong",
    "SEK": "sweden", "DKK": "denmark", "NOK": "norway", "SGD": "singapore",
    "NZD": "new-zealand", "ILS": "israel", "CNY": "china",
}
ROIC_CSV = OUT / "roic_company.csv"
TG_BASE = hy.TG
PLX_DIR = ROOT / "data/sp500/pplx_financials_long"
FIN_DATE = pd.Timestamp("2026-12-19")
AS_OF = "20. Dezember 2026"


def wavg(values, weights):
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not ok.any():
        return np.nan
    return float(np.average(v[ok], weights=w[ok]))


def fmt_de(x, digits=2, suffix=""):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".") + suffix


# ----------------------------------------------------------------------------
# Macro anchor
# ----------------------------------------------------------------------------
def _te_series(slug: str, indicator: str, months: pd.PeriodIndex) -> pd.Series:
    p = MACRODATA / "data/series" / f"{slug}__{indicator}.json"
    if not p.exists():
        return pd.Series(np.nan, index=months, dtype=float)
    pts = json.loads(p.read_text()).get("points", [])
    if not pts:
        return pd.Series(np.nan, index=months, dtype=float)
    d = pd.DataFrame(pts, columns=["ts", "v"])
    d["month"] = pd.to_datetime(d["ts"], unit="ms").dt.to_period("M")
    s = d.groupby("month")["v"].last().astype(float)
    return s.reindex(months).ffill()


def build_macro_anchor_multi() -> pd.DataFrame:
    """Local macro TG anchor for all MSCI reporting currencies (monthly)."""
    months = pd.period_range("2009-01", "2026-12", freq="M")
    pce = pd.read_csv(ROOT / "data/macro/pce_quarterly.csv")
    pce["q"] = pd.PeriodIndex(pce["quarter"], freq="Q")
    pce["month"] = pce["q"].dt.to_timestamp(how="end").dt.to_period("M")
    pce_m = pce.set_index("month")["pce_yoy"].astype(float) * 100.0
    pce_m = pce_m.reindex(months).ffill().interpolate()
    us_proxy = pce_m - 1.8
    parts = []
    for ccy, slug in CCY_COUNTRY.items():
        cpi = _te_series(slug, "inflation-cpi", months)
        if ccy == "USD":
            inflation = cpi.combine_first(us_proxy)
            src = np.where(cpi.notna().to_numpy(), "TE US CPI", "BEA PCE proxy")
        else:
            inflation = cpi.fillna(2.0)
            src = np.where(cpi.notna().to_numpy(), f"TE {slug} CPI", "neutral 2%")
        trend = inflation.rolling(36, min_periods=12).mean().fillna(2.0)
        gdp = _te_series(slug, "gdp-growth-annual", months)
        real_avg = gdp.rolling(60, min_periods=8).mean().fillna(2.0)
        anchor = (2.0 + 0.35 * (trend - 2.0) + 0.25 * (real_avg - 2.0)).clip(1.5, 3.25)
        parts.append(pd.DataFrame({
            "month": months.astype(str), "ccy": ccy,
            "inflation_pct": inflation.to_numpy(),
            "inflation_trend_3y_pct": trend.to_numpy(),
            "real_gdp_growth_5y_pct": real_avg.to_numpy(),
            "tg_anchor_pct": anchor.to_numpy(),
            "source": src,
        }))
    long = pd.concat(parts, ignore_index=True)
    ANCHOR_MULTI_CSV.parent.mkdir(parents=True, exist_ok=True)
    long.to_csv(ANCHOR_MULTI_CSV, index=False, float_format="%.4f")
    # US view kept for the S&P/Dow TG variant (compatible columns).
    us = long[long["ccy"] == "USD"].copy()
    us_tab = pd.DataFrame({
        "month": us["month"].to_numpy(),
        "cpi_yoy_pct": us["inflation_pct"].to_numpy(),
        "pce_proxy_pct": us_proxy.reindex(months).to_numpy(),
        "inflation_proxy_pct": us["inflation_pct"].to_numpy(),
        "inflation_trend_3y_pct": us["inflation_trend_3y_pct"].to_numpy(),
        "real_gdp_growth_5y_pct": us["real_gdp_growth_5y_pct"].to_numpy(),
        "tg_macro_anchor_pct": us["tg_anchor_pct"].to_numpy(),
        "source": us["source"].to_numpy(),
    })
    us_tab.to_csv(ANCHOR_CSV, index=False, float_format="%.4f")
    return long


def build_macro_anchor() -> pd.DataFrame:
    build_macro_anchor_multi()
    return pd.read_csv(ANCHOR_CSV)


def anchor_series(tab: pd.DataFrame) -> pd.Series:
    s = tab.set_index(pd.PeriodIndex(tab["month"], freq="M"))["tg_macro_anchor_pct"].astype(float) / 100.0
    return s.ffill().bfill()


def anchor_by_ccy(long: pd.DataFrame) -> dict[str, pd.Series]:
    out = {}
    for ccy, g in long.groupby("ccy"):
        s = g.set_index(pd.PeriodIndex(g["month"], freq="M"))["tg_anchor_pct"].astype(float) / 100.0
        out[str(ccy)] = s.ffill().bfill()
    return out


# ----------------------------------------------------------------------------
# Company growth from TTM panel
# ----------------------------------------------------------------------------
def panel_with_growth(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.copy()
    p["fiscal_date"] = pd.to_datetime(p["fiscal_date"])
    p["avail_date"] = pd.to_datetime(p["avail_date"])
    parts = []
    for _, g in p.sort_values(["ticker", "fiscal_date"]).groupby("ticker", sort=False):
        dates = g["fiscal_date"].to_numpy(dtype="datetime64[D]")
        rev = pd.to_numeric(g["rev_ttm_usd_m"], errors="coerce").to_numpy(dtype=float)
        gr = np.full(len(g), np.nan)
        for i in range(len(g)):
            if not np.isfinite(rev[i]) or rev[i] <= 0:
                continue
            for years, tol_days in ((3.0, 90), (1.0, 60)):
                if i == 0:
                    continue
                target = dates[i] - np.timedelta64(int(round(years * 365)), "D")
                j = int(np.searchsorted(dates, target, side="right")) - 1
                if j < 0 or j >= i:
                    continue
                gap_days = (dates[i] - dates[j]) / np.timedelta64(1, "D")
                if abs(gap_days - years * 365) > tol_days:
                    continue
                if np.isfinite(rev[j]) and rev[j] > 0:
                    yrs = gap_days / 365.0
                    if yrs >= 0.5:
                        gr[i] = (rev[i] / rev[j]) ** (1.0 / yrs) - 1.0
                        break
        g = g.copy()
        g["rev_growth"] = np.clip(gr, -0.15, 0.30)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def attach_tg(latest: pd.DataFrame, anchor: float) -> pd.DataFrame:
    """latest must have sector, wacc, ke (ke optional), rev_growth."""
    d = latest.copy()
    gr = pd.to_numeric(d.get("rev_growth"), errors="coerce")
    sec_med = gr.groupby(d["sector"]).transform("median")
    univ_med = float(gr.median()) if gr.notna().any() else 0.0
    adj = 0.12 * (gr - sec_med) + 0.30 * (sec_med - univ_med)
    adj = adj.clip(-0.006, 0.006).fillna(0.0)
    tg = pd.Series(anchor, index=d.index) + adj
    tg = tg.clip(0.010, 0.0375)
    cap_rate = d["wacc"].astype(float).copy()
    if "ke" in d.columns:
        cap_rate = cap_rate.where(d["ke"].isna(), np.minimum(cap_rate, d["ke"].astype(float)))
    cap = cap_rate - 0.010
    tg = np.minimum(tg, cap).clip(lower=0.005)
    d["tg"] = tg
    d["tg_adj_pp"] = adj * 100.0
    return d


# ----------------------------------------------------------------------------
# ROIC extraction
# ----------------------------------------------------------------------------
def parse_num(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v) if np.isfinite(v) else np.nan
    if isinstance(v, str):
        s = v.strip().replace(",", "")
        if s in ("", "-", "—", "–", "N/A", "NA", "nan"):
            return np.nan
        try:
            return float(s)
        except ValueError:
            return np.nan
    return np.nan


def find_wb(ticker: str):
    sym = str(ticker).replace("-", ".")
    files = sorted(glob.glob(str(PLX_DIR / f"{sym}_QUARTER_*.xlsx")))
    if not files:
        files = sorted(glob.glob(str(PLX_DIR / f"{ticker}_QUARTER_*.xlsx")))
    return files[-1] if files else None


def _sheet(ws):
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return {}, []
    header = rows[0]
    cols = []
    for j, h in enumerate(header[1:], start=1):
        dt = pd.to_datetime(str(h), errors="coerce") if h is not None else pd.NaT
        cols.append((j, dt))
    out = {}
    for row in rows[1:]:
        if row and row[0] is not None:
            out[str(row[0]).strip()] = row
    return out, cols


def _row(rows, names):
    for n in names:
        if n in rows:
            return rows[n]
    return None


def _vals(row, dated):
    if row is None:
        return {}
    out = {}
    for dt, j in dated:
        if j < len(row):
            v = parse_num(row[j])
            if np.isfinite(v):
                out[dt] = v
    return out


def extract_roic_one(args):
    ticker, directory = args
    out = {
        "ticker": ticker, "roic_status": "NO_FILE", "roic_file": "",
        "latest_fiscal_date": "", "ebit_ttm_usd_m": np.nan, "revenue_ttm_usd_m": np.nan,
        "ebit_margin": np.nan, "tax_rate": np.nan, "nopat_ttm_usd_m": np.nan,
        "equity_latest_usd_m": np.nan, "debt_latest_usd_m": np.nan,
        "cash_latest_usd_m": np.nan, "invested_capital_avg4_usd_m": np.nan,
        "roic_raw": np.nan, "ic_method": "",
    }
    sym = str(ticker).replace("-", ".")
    files = sorted(glob.glob(os.path.join(directory, f"{sym}_QUARTER_*.xlsx")))
    if not files:
        files = sorted(glob.glob(os.path.join(directory, f"{ticker}_QUARTER_*.xlsx")))
    if not files:
        return out
    path = files[-1]
    out["roic_file"] = str(Path(path).resolve().relative_to(ROOT))
    try:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        if "INCOME_STATEMENT" not in wb.sheetnames or "BALANCE_SHEET" not in wb.sheetnames:
            wb.close()
            out["roic_status"] = "NO_SHEET"
            return out
        inc_rows, inc_cols = _sheet(wb["INCOME_STATEMENT"])
        bs_rows, bs_cols = _sheet(wb["BALANCE_SHEET"])
        wb.close()
    except Exception:
        out["roic_status"] = "ERROR"
        return out
    inc_dated = sorted([(dt, j) for j, dt in inc_cols if pd.notna(dt)])
    bs_dated = sorted([(dt, j) for j, dt in bs_cols if pd.notna(dt)])

    ebit = _row(inc_rows, ["Operating Profit", "Operating Income", "EBIT"])
    pretax = _row(inc_rows, ["Income Before Provision for Income Taxes", "Income Before Taxes"])
    tax = _row(inc_rows, ["Provision for Income Taxes", "Income Tax Expense"])
    rev = _row(inc_rows, ["Total Revenues", "Revenue"])
    eq = _row(bs_rows, ["Total Common Shareholders' Equity", "Total Shareholders' Equity", "Total Equity"])
    if any(x is None for x in (ebit, pretax, tax, rev, eq)):
        out["roic_status"] = "MISSING_ROWS"
        return out
    cash = _row(bs_rows, ["Total Cash and Cash Equivalents", "Cash and Cash Equivalents"])
    debt_rows = [
        _row(bs_rows, ["Short-Term Debt"]),
        _row(bs_rows, ["Current Portion of Long-Term Debt"]),
        _row(bs_rows, ["Long-Term Debt"]),
    ]

    def ttm(row):
        v = _vals(row, inc_dated)
        if len(v) < 4:
            return np.nan
        items = sorted(v.items())[-4:]
        dates = [x[0] for x in items]
        gaps = [(dates[k + 1] - dates[k]).days for k in range(3)]
        if any(g < 60 or g > 120 for g in gaps):
            return np.nan
        return float(sum(x[1] for x in items))

    ebit_ttm = ttm(ebit)
    pretax_ttm = ttm(pretax)
    tax_ttm = ttm(tax)
    rev_ttm = ttm(rev)
    if not (np.isfinite(ebit_ttm) and np.isfinite(rev_ttm) and rev_ttm > 0):
        out["roic_status"] = "NO_TTM"
        return out
    out["latest_fiscal_date"] = sorted(_vals(ebit, inc_dated))[-1].date().isoformat()
    out["ebit_ttm_usd_m"] = ebit_ttm
    out["revenue_ttm_usd_m"] = rev_ttm
    out["ebit_margin"] = ebit_ttm / rev_ttm
    tax_rate = np.clip(tax_ttm / pretax_ttm, 0.05, 0.35) if (
        np.isfinite(tax_ttm) and np.isfinite(pretax_ttm) and pretax_ttm > 0
    ) else 0.21
    out["tax_rate"] = float(tax_rate)
    out["nopat_ttm_usd_m"] = ebit_ttm * (1.0 - tax_rate)

    eq_v = _vals(eq, bs_dated)
    cash_v = _vals(cash, bs_dated)
    debt_vs = [_vals(r, bs_dated) for r in debt_rows]
    common_dates = sorted(set(eq_v) & set(cash_v))
    if not common_dates:
        out["roic_status"] = "MISSING_BS"
        return out
    last4 = common_dates[-4:]
    ics = []
    for dt in last4:
        debt = sum(v.get(dt, 0.0) for v in debt_vs)
        ic = eq_v[dt] + debt - cash_v.get(dt, 0.0)
        if np.isfinite(ic):
            ics.append(ic)
    ic = float(np.mean(ics)) if ics else np.nan
    method = "debt+equity-cash"
    if not np.isfinite(ic) or ic <= 0:
        assets = _row(bs_rows, ["Total Assets"])
        cl = _row(bs_rows, ["Total Current Liabilities"])
        st_debt = _row(bs_rows, ["Short-Term Debt"])
        cp_ltd = _row(bs_rows, ["Current Portion of Long-Term Debt"])
        if assets is not None and cl is not None:
            av = _vals(assets, bs_dated)
            clv = _vals(cl, bs_dated)
            stv = _vals(st_debt, bs_dated) if st_debt is not None else {}
            cpv = _vals(cp_ltd, bs_dated) if cp_ltd is not None else {}
            alt = []
            for dt in last4:
                if dt in av and dt in clv:
                    val = av[dt] - (clv[dt] - stv.get(dt, 0.0) - cpv.get(dt, 0.0))
                    if np.isfinite(val):
                        alt.append(val)
            if alt:
                ic = float(np.mean(alt))
                method = "assets-nondebt-current-liabilities"
    out["equity_latest_usd_m"] = eq_v.get(last4[-1], np.nan)
    out["debt_latest_usd_m"] = sum(v.get(last4[-1], 0.0) for v in debt_vs)
    out["cash_latest_usd_m"] = cash_v.get(last4[-1], np.nan)
    out["invested_capital_avg4_usd_m"] = ic
    out["ic_method"] = method
    if not np.isfinite(ic) or ic <= 0:
        out["roic_status"] = "NEG_IC"
        return out
    out["roic_raw"] = out["nopat_ttm_usd_m"] / ic
    out["roic_status"] = "OK"
    return out


def extract_all_roic(meta: pd.DataFrame, workers: int) -> pd.DataFrame:
    tasks = [(str(t), str(PLX_DIR)) for t in meta["ticker"]]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(extract_roic_one, tasks, chunksize=8))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Solving helpers
# ----------------------------------------------------------------------------
def solve_baseline(row, tg: float, h: int):
    try:
        model = row["model"]
        if model == "FCFF/EV (bestehend)":
            base = row["base_revenue_ttm_usd_m"] * row["fcf_margin_base"]
            target = row["ev_usd_m"]
            rate = row["wacc"]
            if not (np.isfinite(base) and base > 0 and np.isfinite(rate) and rate > tg):
                return np.nan, "INVALID"
            f = lambda g: base * pv_factor(g, rate, h, tg) - target
        elif model == "Target-Margin FCFF/EV":
            rev, m0, mt, rate, target = row["base_revenue_ttm_usd_m"], row["fcf_margin_base"], row["target_margin"], row["wacc"], row["ev_usd_m"]
            if not (np.isfinite(rev) and rev > 0 and np.isfinite(mt) and np.isfinite(rate) and rate > tg):
                return np.nan, "INVALID"
            f = lambda g: target_margin_pv(g, rev, m0, mt, rate, h, tg) - target
        elif model == "FCFE/Ke (Financials)":
            base = row["base_revenue_ttm_usd_m"] * row["fcfe_margin_base"]
            target = row["market_cap_usd_m"]
            rate = row["ke"]
            if not (np.isfinite(base) and base > 0 and np.isfinite(rate) and rate > tg):
                return np.nan, "INVALID"
            f = lambda g: base * pv_factor(g, rate, h, tg) - target
        else:
            base = row["payout_base_usd_m"]
            target = row["market_cap_usd_m"]
            rate = row["ke"]
            if not (np.isfinite(base) and base > 0 and np.isfinite(rate) and rate > tg):
                return np.nan, "INVALID"
            f = lambda g: base * pv_factor(g, rate, h, tg) - target
        g, st = robust_solve(f)
        return float(g), st
    except Exception:
        return np.nan, "ERROR"


def pv_roic(g: float, rev: float, m0: float, wacc: float, h: int, tg: float,
            nopat_margin: float, roic: float) -> float:
    t = np.arange(1, h + 1, dtype=float)
    explicit = rev * m0 * float(np.sum((1.0 + g) ** t * (1.0 + wacc) ** (-(t - 0.5))))
    tv = (rev * (1.0 + g) ** h * (1.0 + tg) * nopat_margin
          * (1.0 - tg / roic) / (wacc - tg) * (1.0 + wacc) ** (-(h - 0.5)))
    return float(explicit + tv)


def solve_roic(row, tg: float, roic: float, nopat_margin: float, h: int):
    rev, m0, wacc, target = row["base_revenue_ttm_usd_m"], row["fcf_margin_base"], row["wacc"], row["ev_usd_m"]
    if not (np.isfinite(rev) and rev > 0 and np.isfinite(m0) and np.isfinite(wacc)
            and np.isfinite(target) and target > 0 and np.isfinite(roic)
            and np.isfinite(nopat_margin) and nopat_margin > 0 and roic > tg and wacc > tg):
        return np.nan, "INVALID"
    try:
        g, st = robust_solve(lambda x: pv_roic(x, rev, m0, wacc, h, tg, nopat_margin, roic) - target)
        return float(g), st
    except Exception:
        return np.nan, "ERROR"


# ----------------------------------------------------------------------------
# Histories
# ----------------------------------------------------------------------------
def run_sp500_tg_history(panel_g: pd.DataFrame, comp: pd.DataFrame, w: pd.DataFrame,
                         anchor_by_month: pd.Series, mode: str = "tg",
                         eligible_roic: pd.DataFrame | None = None) -> pd.DataFrame:
    comp = comp.merge(w[["symbol", "price_usd"]], left_on="ticker", right_on="symbol", how="left")
    comp["shares_m"] = comp["market_cap_usd_m"] / comp["price_usd"]
    comp["index_shares"] = comp["weight_pct"] / comp["price_usd"]
    meta = comp[["ticker", "company", "sector", "weight_pct", "ke", "wacc", "shares_m", "index_shares"]].copy()
    if eligible_roic is not None:
        meta = meta.merge(eligible_roic[["ticker", "roic_used", "nopat_margin", "roic_eligible"]], on="ticker", how="left")
    sph.OHLC_DIR = ROOT / "data/sp500/yfinance_ohlc"
    px = sph.load_prices(comp["ticker"].tolist())
    sp = pd.read_csv(ROOT / "data/market/SP500.csv", parse_dates=["Date"]).set_index("Date")["Close"].sort_index()
    ohlc_dates = pd.read_csv(sph.OHLC_DIR / "AAPL.csv", parse_dates=["Date"])["Date"]
    cal = pd.DatetimeIndex(sorted(set(sp.index) | set(ohlc_dates)))
    me = pd.Series(cal, index=cal).groupby([cal.year, cal.month]).max().values
    me = pd.DatetimeIndex(sorted(set(pd.to_datetime(me)) | {ohlc_dates.max()}))
    grid = [d for d in me if d >= pd.Timestamp("2022-06-30")]
    pg = panel_g
    rows = []
    for d in grid:
        avail = pg[pg["avail_date"] <= d]
        if avail.empty:
            continue
        cs = avail.sort_values(["avail_date", "fiscal_date"]).groupby("ticker", as_index=False).tail(1)
        cs = cs.merge(meta, on="ticker", how="left")
        pdate = d if d in px.index else px.index[px.index <= d].max()
        if pd.isna(pdate):
            continue
        prices = px.loc[pdate]
        cs["price"] = cs["ticker"].map(prices)
        cs = cs[cs["price"].notna() & (cs["price"] > 0)].copy()
        if cs.empty:
            continue
        mkey = d.to_period("M")
        anchor = float(anchor_by_month.get(mkey, anchor_by_month.iloc[-1]))
        cs = attach_tg(cs, anchor)
        cs["mcap_usd_m"] = cs["price"] * cs["shares_m"]
        cs["ev_usd_m"] = cs["mcap_usd_m"] + cs["net_debt_usd_m"]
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
        cs["fcf_margin_base"] = cs["fcff_margin"]
        cs["fcfe_margin_base"] = cs["fcfe_margin"]
        cs["base_revenue_ttm_usd_m"] = cs["rev_ttm_usd_m"]
        cs["payout_base_usd_m"] = cs["payout_avg_usd_m"]
        cs["market_cap_usd_m"] = cs["mcap_usd_m"]
        if mode == "roic":
            cs["roic_eligible"] = cs["roic_eligible"].fillna(False).astype(bool)
        g5 = np.full(len(cs), np.nan)
        g10 = np.full(len(cs), np.nan)
        for k, r in enumerate(cs.to_dict("records")):
            if mode == "roic":
                tg_use = TG_BASE
                if r["model"] == "FCFF/EV (bestehend)" and r.get("roic_eligible", False):
                    roic_use = max(float(r["roic_used"]), tg_use + 0.005)
                    for h, arr in ((5, g5), (10, g10)):
                        g, st = solve_roic(r, tg_use, roic_use, float(r["nopat_margin"]), h)
                        if st.startswith("OK"):
                            arr[k] = g
                else:
                    for h, arr in ((5, g5), (10, g10)):
                        g, st = solve_baseline(r, tg_use, h)
                        if st.startswith("OK"):
                            arr[k] = g
            else:
                tg_use = float(r["tg"])
                for h, arr in ((5, g5), (10, g10)):
                    g, st = solve_baseline(r, tg_use, h)
                    if st.startswith("OK"):
                        arr[k] = g
        cs["g5"], cs["g10"] = g5, g10
        solved = cs[cs["g5"].notna() & cs["g10"].notna()].copy()
        if solved.empty:
            continue
        solved["w"] = solved["index_shares"] * solved["price"]
        solved["w"] = solved["w"] / solved["w"].sum()
        rows.append({
            "date": d,
            "n_solved": int(len(solved)),
            "weight_coverage_pct": float(solved["weight_pct"].sum()),
            "wavg_5y": float((solved["w"] * solved["g5"]).sum()),
            "wavg_10y": float((solved["w"] * solved["g10"]).sum()),
            "tg_wavg_pct": float((solved["w"] * solved["tg"]).sum() * 100.0),
            "tg_min_pct": float(solved["tg"].min() * 100.0),
            "tg_max_pct": float(solved["tg"].max() * 100.0),
        })
    return pd.DataFrame(rows)


def run_dow_tg_history(panel_g: pd.DataFrame, meta: pd.DataFrame, anchor_by_month: pd.Series) -> pd.DataFrame:
    meta = meta.copy()
    meta["wacc"] = meta["wacc"].fillna(meta["ke"])
    with open(ROOT / "data/dow/history_ttm_panel.pkl", "rb") as fh:
        _ = fh  # panel_g already loaded
    dh.OHLC_DIR = ROOT / "data/dow/yfinance_ohlc"
    dh.SPLITS_FILE = ROOT / "data/dow/splits.csv"
    px = dh.load_prices(meta["ticker"].tolist())
    px_weight = dh.actual_price_matrix(px)
    dji = pd.read_csv(ROOT / "data/market/DJI.csv", parse_dates=["Date"]).set_index("Date")["Close"].sort_index()
    cal = pd.DatetimeIndex(sorted(set(dji.index) | set(px.index)))
    me = pd.Series(cal, index=cal).groupby([cal.year, cal.month]).max().values
    me = pd.DatetimeIndex(sorted(set(pd.to_datetime(me)) | {px.index.max()}))
    grid = [d for d in me if d >= pd.Timestamp("2009-01-31")]
    rows = []
    for d in grid:
        avail = panel_g[panel_g["avail_date"] <= d]
        if avail.empty:
            continue
        pdate = px.index[px.index <= d].max()
        if pd.isna(pdate):
            continue
        universe = meta.copy()
        universe["price"] = universe["ticker"].map(px.loc[pdate])
        universe["price_weight_units"] = universe["ticker"].map(px_weight.loc[pdate])
        universe = universe[universe["price"].notna() & (universe["price"] > 0)
                            & universe["price_weight_units"].notna()].copy()
        if universe.empty:
            continue
        universe["w_dow_all"] = universe["price_weight_units"] / universe["price_weight_units"].sum()
        latest = avail.sort_values(["avail_date", "fiscal_date"]).groupby("ticker", as_index=False).tail(1)
        cs = universe.merge(latest, on="ticker", how="inner")
        if cs.empty:
            continue
        anchor = float(anchor_by_month.get(d.to_period("M"), anchor_by_month.iloc[-1]))
        cs = attach_tg(cs, anchor)
        cs["mcap_usd_m"] = cs["price"] * cs["shares_m"]
        cs["ev_usd_m"] = cs["mcap_usd_m"] + cs["net_debt_usd_m"]
        isfin = cs["sector"].eq("Financials")
        has_fcff = cs["fcff_margin"].ge(0.02) & cs["rev_ttm_usd_m"].gt(0)
        has_fcfe = cs["fcfe_margin"].gt(0) & cs["rev_ttm_usd_m"].gt(0)
        cs["model"] = np.select(
            [~isfin & has_fcff, ~isfin & ~has_fcff, isfin & has_fcfe],
            ["FCFF/EV (bestehend)", "Target-Margin FCFF/EV", "FCFE/Ke (Financials)"],
            default="Shareholder Yield/DDM (Financials)",
        )
        stable = cs[~isfin & cs["fcff_margin"].ge(0.02)]
        tm = stable.groupby("sector")["fcff_margin"].mean().to_dict()
        overall = float(stable["fcff_margin"].mean()) if len(stable) else 0.10
        cs["target_margin"] = cs["sector"].map(tm).fillna(overall)
        cs["fcf_margin_base"] = cs["fcff_margin"]
        cs["fcfe_margin_base"] = cs["fcfe_margin"]
        cs["base_revenue_ttm_usd_m"] = cs["rev_ttm_usd_m"]
        cs["payout_base_usd_m"] = cs["payout_avg_usd_m"]
        cs["market_cap_usd_m"] = cs["mcap_usd_m"]
        g5 = np.full(len(cs), np.nan)
        g10 = np.full(len(cs), np.nan)
        for k, r in enumerate(cs.to_dict("records")):
            for h, arr in ((5, g5), (10, g10)):
                g, st = solve_baseline(r, float(r["tg"]), h)
                if st.startswith("OK"):
                    arr[k] = g
        cs["g5"], cs["g10"] = g5, g10
        solved = cs[cs["g5"].notna() & cs["g10"].notna()].copy()
        if solved.empty:
            continue
        solved["w"] = solved["w_dow_all"] / solved["w_dow_all"].sum()
        rows.append({
            "date": d,
            "n_solved": int(len(solved)),
            "weight_coverage_pct": float(solved["w_dow_all"].sum() * 100.0),
            "wavg_5y": float((solved["w"] * solved["g5"]).sum()),
            "wavg_10y": float((solved["w"] * solved["g10"]).sum()),
            "tg_wavg_pct": float((solved["w"] * solved["tg"]).sum() * 100.0),
        })
    return pd.DataFrame(rows)


def summarize_history(ds, grp, base, var, col_base="wavg_5y", col_var="wavg_5y"):
    m = base.merge(var, on="date", how="inner", suffixes=("_base", "_var")).sort_values("date")
    m = m[m[f"{col_base}_base"].notna() & m[f"{col_var}_var"].notna()]
    if m.empty:
        return []
    out = []
    for h, cb, cv in ((5, "wavg_5y", "wavg_5y"), (10, "wavg_10y", "wavg_10y")):
        if cb not in base.columns:
            continue
        mm = base[["date", cb]].merge(var[["date", cv]], on="date", how="inner", suffixes=("_base", "_var"))
        mm = mm[mm[f"{cb}_base"].notna() & mm[f"{cv}_var"].notna()].sort_values("date")
        if mm.empty:
            continue
        d = (mm[f"{cv}_var"] - mm[f"{cb}_base"]) * 100.0
        out.append({
            "dataset": ds, "group": grp, "horizon_y": h, "n_months": int(len(mm)),
            "start": mm["date"].min().strftime("%Y-%m-%d"), "end": mm["date"].max().strftime("%Y-%m-%d"),
            "current_base_pct": round(float(mm[f"{cb}_base"].iloc[-1]) * 100, 3),
            "current_var_pct": round(float(mm[f"{cv}_var"].iloc[-1]) * 100, 3),
            "current_diff_pp": round(float(d.iloc[-1]), 3),
            "mean_diff_pp": round(float(d.mean()), 3),
            "mean_abs_diff_pp": round(float(d.abs().mean()), 3),
            "max_abs_diff_pp": round(float(d.abs().max()), 3),
        })
    return out


# ----------------------------------------------------------------------------
# Snapshot
# ----------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--refresh-roic", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    # Macro anchor
    anc_tab = build_macro_anchor()
    anc = anchor_series(anc_tab)
    print("TG macro anchor:", anc_tab["tg_macro_anchor_pct"].min(), "-", anc_tab["tg_macro_anchor_pct"].max(),
          "current", anc_tab["tg_macro_anchor_pct"].iloc[-1], "source", anc_tab["source"].iloc[-1])

    # Data
    comp = pd.read_csv(ROOT / "results/sp500/sp500_hybrid_index_company.csv")
    weights = pd.read_csv(ROOT / "data/market/sp500_weights.csv")
    panel = pickle.load(open(ROOT / "data/sp500/history_ttm_panel.pkl", "rb"))
    panel_g = panel_with_growth(panel)
    latest = panel_g[panel_g["avail_date"] <= FIN_DATE].sort_values(["avail_date", "fiscal_date"]).groupby("ticker", as_index=False).tail(1)
    snap = comp.merge(latest[["ticker", "fiscal_date", "avail_date", "rev_ttm_usd_m", "fcff_margin", "fcfe_margin", "payout_avg_usd_m", "net_debt_usd_m", "rev_growth"]],
                      on="ticker", how="left")
    anchor_now = float(anc.get(pd.Period("2026-12", "M"), anc.iloc[-1]))
    snap = attach_tg(snap, anchor_now)
    snap.to_csv(OUT / "sp500_tg_company_snapshot.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    print("Snapshot TG: mean %.3f%% median %.3f%% min %.3f%% max %.3f%%" % (
        snap["tg"].mean() * 100, snap["tg"].median() * 100, snap["tg"].min() * 100, snap["tg"].max() * 100))

    # ROIC extraction / merge
    if ROIC_CSV.exists() and not args.refresh_roic:
        roic = pd.read_csv(ROIC_CSV)
    else:
        print("Extracting ROIC from workbooks...")
        roic = extract_all_roic(comp, args.workers)
        ROIC_CSV.parent.mkdir(parents=True, exist_ok=True)
        roic.to_csv(ROIC_CSV, index=False, encoding="utf-8-sig", float_format="%.6f")
    roic = comp[["ticker", "model"]].merge(roic.drop(columns=[x for x in ["model"] if x in roic.columns]), on="ticker", how="left")
    roic.to_csv(ROIC_CSV, index=False, encoding="utf-8-sig", float_format="%.6f")
    is_fcff = comp["model"].eq("FCFF/EV (bestehend)")
    roic_ok = roic["roic_status"].eq("OK") & np.isfinite(roic["roic_raw"]) & (roic["roic_raw"] > 0) & (roic["ebit_margin"] > 0)
    roic["roic_clip"] = pd.to_numeric(roic["roic_raw"], errors="coerce").clip(0.02, 0.50)
    valid_roic = is_fcff & roic_ok
    med_roic = roic.loc[valid_roic].groupby(comp.loc[valid_roic, "sector"])["roic_clip"].median()
    overall_roic = float(roic.loc[valid_roic, "roic_clip"].median())
    roic["sector"] = comp["sector"].values
    roic["sector_median_roic"] = roic["sector"].map(med_roic).fillna(overall_roic)
    roic["roic_eligible"] = valid_roic.values
    roic["roic_used"] = np.where(roic["roic_eligible"], roic["roic_clip"], roic["sector_median_roic"])
    roic["roic_sector_used"] = roic["sector_median_roic"]
    roic["nopat_margin"] = roic["ebit_margin"] * (1.0 - roic["tax_rate"])
    roic.to_csv(ROIC_CSV, index=False, encoding="utf-8-sig", float_format="%.6f")
    print("ROIC eligible FCFF:", int(valid_roic.sum()), "weight %.2f%%" % comp.loc[valid_roic, "weight_pct"].sum())
    print("ROIC median %.1f%%; sector medians:" % (overall_roic * 100),
          {k: round(v * 100, 1) for k, v in sorted(med_roic.items())})

    comp["sector"] = comp["sector"].astype(str)
    snap["sector"] = snap["sector"].astype(str)
    # Merge ROIC to snapshot
    snap = snap.merge(roic[["ticker", "roic_status", "roic_raw", "roic_clip", "sector_median_roic",
                             "roic_eligible", "roic_used", "roic_sector_used", "nopat_margin", "ebit_margin", "tax_rate"]],
                      on="ticker", how="left")
    snap["roic_eligible"] = snap["roic_eligible"].fillna(False).astype(bool)
    snap["roic_used"] = snap["roic_used"].astype(float)
    snap["roic_sector_used"] = snap["roic_sector_used"].astype(float)
    snap["nopat_margin"] = snap["nopat_margin"].astype(float)

    # Baseline validation + scenarios
    scen = ["baseline", "tg_company", "roic_company", "roic_sector", "combined_roic_company", "combined_roic_sector"]
    for s in scen:
        snap[f"g5_{s}"] = np.nan
        snap[f"g10_{s}"] = np.nan
        snap[f"st5_{s}"] = "UNCHANGED"
        snap[f"st10_{s}"] = "UNCHANGED"

    base_val_diff = []
    roic_eq_val_diff = []
    for i, r in snap.iterrows():
        row = r.to_dict()
        # Baseline (constant TG)
        for h in (5, 10):
            g, st = solve_baseline(row, TG_BASE, h)
            snap.at[i, f"g{h}_baseline"] = g
            snap.at[i, f"st{h}_baseline"] = st
            gb = float(r[f"g_{h}y_fixed_tg"]) if f"g_{h}y_fixed_tg" in r.index else float(r[f"g_{h}y"])
            if np.isfinite(g) and np.isfinite(gb):
                base_val_diff.append(abs(g - gb))
        # Company TG
        for h in (5, 10):
            g, st = solve_baseline(row, float(r["tg"]), h)
            snap.at[i, f"g{h}_tg_company"] = g
            snap.at[i, f"st{h}_tg_company"] = st
        # ROIC scenarios (only eligible FCFF titles; else unchanged baseline)
        if bool(r["roic_eligible"]) and np.isfinite(r["roic_used"]) and np.isfinite(r["nopat_margin"]) and r["nopat_margin"] > 0:
            for s, roic_col, tg_mode in (
                ("roic_company", "roic_used", "fixed"),
                ("roic_sector", "roic_sector_used", "fixed"),
                ("combined_roic_company", "roic_used", "company"),
                ("combined_roic_sector", "roic_sector_used", "company"),
            ):
                tg_use = TG_BASE if tg_mode == "fixed" else float(r["tg"])
                roic_use = float(r[roic_col])
                roic_use = max(roic_use, tg_use + 0.005)
                for h in (5, 10):
                    g, st = solve_roic(row, tg_use, roic_use, float(r["nopat_margin"]), h)
                    if st.startswith("OK"):
                        snap.at[i, f"g{h}_{s}"] = g
                        snap.at[i, f"st{h}_{s}"] = st
            # Algebraic validation: at baseline g, the ROIC that exactly matches Gordon TV.
            for h in (5, 10):
                gb = float(r[f"g_{h}y_fixed_tg"]) if f"g_{h}y_fixed_tg" in r.index else float(r[f"g_{h}y"])
                m0 = float(r["fcf_margin_base"])
                npm = float(r["nopat_margin"])
                if np.isfinite(gb) and m0 < npm and npm > 0:
                    roic_eq = TG_BASE / (1.0 - m0 / npm)
                    if roic_eq > TG_BASE:
                        g_roic, _ = solve_roic(row, TG_BASE, roic_eq, npm, h)
                        if np.isfinite(g_roic):
                            roic_eq_val_diff.append(abs(g_roic - gb))
        else:
            for s in ("roic_company", "roic_sector", "combined_roic_company", "combined_roic_sector"):
                for h in (5, 10):
                    snap.at[i, f"g{h}_{s}"] = snap.at[i, f"g{h}_baseline"]
                    snap.at[i, f"st{h}_{s}"] = "UNCHANGED"
        # Combined scenarios for non-eligible titles = company TG
        if not (bool(r["roic_eligible"]) and np.isfinite(r["roic_used"]) and np.isfinite(r["nopat_margin"]) and r["nopat_margin"] > 0):
            for s in ("combined_roic_company", "combined_roic_sector"):
                for h in (5, 10):
                    snap.at[i, f"g{h}_{s}"] = snap.at[i, f"g{h}_tg_company"]
                    snap.at[i, f"st{h}_{s}"] = snap.at[i, f"st{h}_tg_company"]

    for h in (5, 10):
        for s in scen:
            snap[f"g{h}_{s}"] = pd.to_numeric(snap[f"g{h}_{s}"], errors="coerce")

    max_base = float(np.nanmax(base_val_diff)) if base_val_diff else np.nan
    assert max_base < 1e-4, f"Baseline solve mismatch {max_base}"
    max_roic_eq = float(np.nanmax(roic_eq_val_diff)) if roic_eq_val_diff else np.nan
    assert max_roic_eq < 1e-4, f"ROIC identity mismatch {max_roic_eq}"

    # Deltas
    for s in scen[1:]:
        for h in (5, 10):
            snap[f"delta{h}_{s}_pp"] = (snap[f"g{h}_{s}"] - snap[f"g{h}_baseline"]) * 100.0

    # Output company snapshot
    out_cols = ["ticker", "company", "sector", "basket", "weight_pct", "model", "wacc", "ke",
                "tg", "tg_adj_pp", "rev_growth", "roic_status", "roic_raw", "roic_used", "roic_sector_used",
                "ebit_margin", "tax_rate", "nopat_margin", "roic_eligible"]
    for h in (5, 10):
        out_cols += [f"g{h}_{s}" for s in scen] + [f"delta{h}_{s}_pp" for s in scen[1:]]
    snap[out_cols].to_csv(OUT / "sp500_tg_roic_company.csv", index=False, encoding="utf-8-sig", float_format="%.6f")

    # Summary groups
    summary_rows = []

    def add_group(label, mask, sleeve=False):
        g = snap.loc[mask]
        if len(g) == 0:
            return
        w = g["weight_pct"] if not sleeve else g["weight_pct"] / g["weight_pct"].sum() * 100.0
        row = {
            "group": label, "sleeve_only": bool(sleeve), "n_companies": int(len(g)),
            "weight_pct_of_parent": round(float(g["weight_pct"].sum()), 6),
            "weight_used_pct": round(float(w.sum()), 6),
            "n_roic_eligible": int(g["roic_eligible"].sum()),
            "weight_roic_eligible_pct": round(float(g.loc[g["roic_eligible"], "weight_pct"].sum()), 6),
            "wavg_tg_pct": round(wavg(g["tg"], w) * 100, 4),
            "wavg_implied_5y_baseline": round(wavg(g["g5_baseline"], w) * 100, 6),
            "wavg_implied_10y_baseline": round(wavg(g["g10_baseline"], w) * 100, 6),
        }
        for s in scen[1:]:
            for h in ("5", "10"):
                row[f"wavg_implied_{h}y_{s}"] = round(wavg(g[f"g{h}_{s}"], w) * 100, 6)
                row[f"delta_{h}y_{s}_pp"] = round((wavg(g[f"g{h}_{s}"], w) - wavg(g[f"g{h}_baseline"], w)) * 100, 6)
        summary_rows.append(row)

    all_mask = pd.Series(True, index=snap.index)
    add_group("S&P 500 (alle Titel)", all_mask)
    add_group("S&P 500 – FCFF/ROIC-Sleeve (renormalisiert)", snap["roic_eligible"], sleeve=True)
    for b in ["B2B / Tech", "Konsum & Finanzen", "Andere"]:
        add_group(f"{b} (alle Titel)", snap["basket"].eq(b))
    add_group("S&P 500 ex AMZN (alle Titel)", snap["ticker"].ne("AMZN"))
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "sp500_tg_roic_summary.csv", index=False, encoding="utf-8-sig")

    # Histories
    print("Running S&P 500 TG history...")
    sp_base = pd.read_csv(ROOT / "results/sp500/sp500_hybrid_index_history.csv", parse_dates=["date"])
    tg_snap_hist = snap[["ticker", "tg"]].copy()
    sp_tg = run_sp500_tg_history(panel_g, comp, weights, anc, mode="tg")
    sp_tg.to_csv(OUT / "sp500_history_tg.csv", index=False, float_format="%.6f")
    hist_rows = summarize_history("sp500", "SPX", sp_base, sp_tg)

    print("Running S&P 500 ROIC history...")
    elig = roic[["ticker", "roic_eligible", "roic_used", "nopat_margin"]].copy()
    sp_roic = run_sp500_tg_history(panel_g, comp, weights, anc, mode="roic", eligible_roic=elig)
    sp_roic.to_csv(OUT / "sp500_history_roic.csv", index=False, float_format="%.6f")
    hist_rows += summarize_history("sp500", "SPX (ROIC)", sp_base, sp_roic)

    print("Running Dow TG history...")
    dow_base = pd.read_csv(ROOT / "results/dow/dow_reverse_dcf_history.csv", parse_dates=["date"])
    dow_meta = pd.read_csv(ROOT / "results/dow/dow_reverse_dcf_latest_company.csv")
    dow_meta["wacc"] = dow_meta["wacc"].fillna(dow_meta["ke"])
    dow_meta = dow_meta[["ticker", "name", "sector", "price_usd", "shares_m", "ke", "wacc"]].copy()
    dpanel = pickle.load(open(ROOT / "data/dow/history_ttm_panel.pkl", "rb"))
    dpanel_g = panel_with_growth(dpanel)
    dow_tg = run_dow_tg_history(dpanel_g, dow_meta, anc)
    dow_tg.to_csv(OUT / "dow_history_tg.csv", index=False, float_format="%.6f")
    hist_rows += summarize_history("dow", "DJIA", dow_base, dow_tg)
    hist = pd.DataFrame(hist_rows)
    hist.to_csv(OUT / "history_compare.csv", index=False, encoding="utf-8-sig")

    # JSON report
    report = {
        "as_of": "2026-12-20",
        "tg_method": {
            "macro_anchor": "per reporting currency: 2.0% + 0.35*(trailing 3Y local CPI YoY - 2.0%) + 0.25*(trailing 5Y local annual real GDP growth - 2.0%), clipped [1.5%, 3.25%]; pre-coverage neutral 2% (USD pre-2016-10: BEA nominal PCE YoY - 1.8pp)",
            "company_adjustment": "clip(0.12*(firm 3Y rev CAGR - sector median) + 0.30*(sector median - universe median), +/-0.6pp); growth clipped [-15%, +30%], fallback 1Y YoY; missing growth -> adj 0",
            "final_tg": "clip(anchor + adj, 1.0%, 3.75%), capped at min(WACC, Ke) - 1.0pp; floor 0.5%",
        },
        "roic_method": {
            "nopat": "TTM EBIT*(1-tax), tax clipped [5%, 35%], fallback 21%",
            "invested_capital": "avg last 4 quarters of debt + equity - cash; fallback assets - (current liabilities - short-term debt - current LTD)",
            "terminal_value": "NOPAT_{H+1}*(1 - TG/ROIC_T)/(WACC - TG); explicit FCFF unchanged",
            "roic_scenarios": "company ROIC clipped [2%, 50%]; sector median of clipped ROIC for eligible FCFF titles",
        },
        "validation": {
            "baseline_max_abs_g_diff": max_base,
            "roic_identity_max_abs_g_diff": max_roic_eq,
            "roic_status_counts": roic["roic_status"].value_counts(dropna=False).to_dict(),
            "n_roic_eligible": int(valid_roic.sum()),
            "weight_roic_eligible_pct": round(float(comp.loc[valid_roic, "weight_pct"].sum()), 6),
            "overall_median_roic": round(overall_roic, 6),
            "sector_median_roic": {k: round(float(v), 6) for k, v in sorted(med_roic.items())},
            "tg_snapshot_min": round(float(snap["tg"].min()), 6),
            "tg_snapshot_weighted": round(wavg(snap["tg"], snap["weight_pct"]), 6),
            "tg_snapshot_max": round(float(snap["tg"].max()), 6),
        },
    }
    (OUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- Markdown report ----------------
    def row_for(label):
        m = summary[summary["group"] == label]
        return m.iloc[0] if len(m) else None

    idx = row_for("S&P 500 (alle Titel)")
    sleeve = row_for("S&P 500 – FCFF/ROIC-Sleeve (renormalisiert)")
    b2b = row_for("B2B / Tech (alle Titel)")
    kons = row_for("Konsum & Finanzen (alle Titel)")
    andere = row_for("Andere (alle Titel)")

    def hrow(ds, grp, h):
        m = hist[(hist["dataset"] == ds) & (hist["group"] == grp) & (hist["horizon_y"] == h)]
        return m.iloc[0] if len(m) else None

    lines = []
    lines.append("# Unternehmensspezifische Terminal-Growth-Pfade und Terminal-ROIC-Variante")
    lines.append("")
    lines.append(f"Stand: {AS_OF} · Datenstand: {AS_OF} · Keine Anlageberatung.")
    lines.append("")
    lines.append("Zwei Ergänzungen zur festen Terminal-Growth-Annahme von 2,5 % (Vergleichsbasis dieses Sensitivitätsmoduls; "
                 "das Defaultmodell nutzt inzwischen die GICS-Level-2-Sektor-TG): (A) ein unternehmens- und zeitabhängiger "
                 "TG-Pfad (Makro-Anker + Firmen-/Sektor-Wachstumsanpassung) für S&P 500 (Snapshot und Monatshistorie) "
                 "und Dow Jones (Monatshistorie); (B) eine Terminal-ROIC-Variante für den S&P 500, die den "
                 "Terminalwert über NOPAT, investiertes Kapital und ROIC statt über die Gordon-Formel des FCFF bildet.")
    lines.append("")
    lines.append("## A) Unternehmensspezifischer TG-Pfad")
    lines.append("")
    lines.append("**Makro-Anker (monatlich, je Währung).** `Anker_ccy,t = 2,0 % + 0,35 × (3J-Inflation_ccy − 2,0 %) + 0,25 × (5J-reales BIP-Wachstum_ccy − 2,0 %)`, "
                 "begrenzt auf 1,5 %–3,25 %. Inflation = lokale CPI-Jahresrate (TradingEconomics/Macrodata) für alle 15 MSCI-Berichtswährungen; "
                 "Realmakro = 5-Jahres-Durchschnitt des lokalen annualen BIP-Wachstums. Vor Beginn der lokalen Reihe (meist 2016) gilt neutral 2 %, "
                 "beim USD davor der bisherige BEA-PCE-Proxy (nominales PCE-Wachstum minus 1,8 pp). "
                 f"US aktuell: {fmt_de(float(anc_tab['tg_macro_anchor_pct'].iloc[-1]))} %; Bandbreite 2009–2026: "
                 f"{fmt_de(float(anc_tab['tg_macro_anchor_pct'].min()))}–{fmt_de(float(anc_tab['tg_macro_anchor_pct'].max()))} %.")
    lines.append("")
    lines.append("**Firmen-/Sektor-Anpassung.** Umsatzwachstum = 3-Jahres-CAGR aus dem TTM-Panel (Fallback 1-Jahres-Wachstum), "
                 "geklippt auf −15 % bis +30 %. `Anpassung = 0,12 × (Firma − Sektor-Median) + 0,30 × (Sektor-Median − Universum-Median)`, "
                 "geklippt auf ±0,6 pp; fehlende Wachstumshistorie ergibt Anpassung 0. "
                 "`TG_i,t = clip(Anker_t + Anpassung, 1,0 %, 3,75 %)`, zusätzlich gedeckelt auf `min(WACC_i, Ke_i) − 1,0 pp`.")
    lines.append("")
    lines.append(f"**Snapshot S&P 500 (20.12.2026):** gewichteter TG {fmt_de(float(idx['wavg_tg_pct']))} %, "
                 f"Minimum {fmt_de(float(snap['tg'].min() * 100))} %, Maximum {fmt_de(float(snap['tg'].max() * 100))} %; "
                 f"Median {fmt_de(float(snap['tg'].median() * 100))} %. Das ist bewusst nur eine moderate Variation um 2,5 %.")
    lines.append("")
    lines.append("| Scope | Gewicht (%) | TG gewichtet (%) | Implied 5J Basis (%) | 5J TG-Pfad (%) | Δ 5J (pp) | Implied 10J Basis (%) | 10J TG-Pfad (%) | Δ 10J (pp) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in summary.itertuples():
        lines.append(
            f"| {r.group} | {fmt_de(r.weight_used_pct)} | {fmt_de(r.wavg_tg_pct, 3)} | "
            f"{fmt_de(r.wavg_implied_5y_baseline)} | {fmt_de(r.wavg_implied_5y_tg_company)} | {fmt_de(r.delta_5y_tg_company_pp)} | "
            f"{fmt_de(r.wavg_implied_10y_baseline)} | {fmt_de(r.wavg_implied_10y_tg_company)} | {fmt_de(r.delta_10y_tg_company_pp)} |"
        )
    lines.append("")
    lines.append("**Historie mit variablem TG-Pfad:** ")
    for ds, grp in (("sp500", "SPX"), ("dow", "DJIA")):
        for h in (5, 10):
            r = hrow(ds, grp, h)
            if r is not None:
                lines.append(
                    f"- {ds.upper()} {h}J ({int(r['n_months'])} Monate, {r['start']}–{r['end']}): aktuell "
                    f"{fmt_de(r['current_base_pct'])} % → {fmt_de(r['current_var_pct'])} % (Δ {fmt_de(r['current_diff_pp'])} pp); "
                    f"im Mittel Δ {fmt_de(r['mean_diff_pp'])} pp, mittlere absolute Differenz {fmt_de(r['mean_abs_diff_pp'])} pp, "
                    f"max. {fmt_de(r['max_abs_diff_pp'])} pp."
                )
    lines.append("")
    lines.append("Der TG-Pfad ist nicht auf die Baseline verankert: Der aktuelle Monat kann vom festen 2,5-%-Wert abweichen. "
                 "Die historische Reihe zeigt zusätzlich, wie sich der Makro-Anker und die Firmen-/Sektor-Wachstumsanpassung "
                 "über die Zeit bewegen (S&P 500 2022–2026, Dow 2009–2026).")
    lines.append("")
    lines.append("## B) Terminal-ROIC-Variante (S&P 500)")
    lines.append("")
    lines.append("**Datenextraktion.** Aus den Perplexity-Workbooks werden je Unternehmen TTM-EBIT, effektive Steuerquote "
                 "(geklippt 5 %–35 %, Fallback 21 %), NOPAT = EBIT × (1 − Steuer) sowie das investierte Kapital "
                 "(Schulden + Buchwert Eigenkapital − Cash; Durchschnitt der letzten vier Quartale; Fallback "
                 "Aktiva − (kurzfristige Verbindlichkeiten − kurzfristige Finanzschulden)) gelesen. ROIC = NOPAT / investiertes Kapital. "
                 f"Valide ROIC-Daten für **{int(valid_roic.sum())} FCFF/EV-Titel** ({fmt_de(float(comp.loc[valid_roic, 'weight_pct'].sum()))} % Indexgewicht); "
                 f"Median-ROIC {fmt_de(overall_roic * 100, 1)} %. Nicht abgedeckte Titel, Target-Margin-Titel und Finanzwerte bleiben "
                 "in den ROIC-Szenarien unverändert.")
    lines.append("")
    lines.append("**Terminalwert.** Statt `TV = FCFF_H × (1+g_T)/(WACC−g_T)` gilt für die ROIC-Titel:")
    lines.append("")
    lines.append("`TV_H = NOPAT_{H+1} × (1 − g_T / ROIC_T) / (WACC − g_T)`")
    lines.append("")
    lines.append("mit `NOPAT_{H+1} = Umsatz_0 × (1+g)^H × (1+g_T) × EBIT-Marge × (1−Steuer)`. Die expliziten FCFF-Jahre bleiben "
                 "unverändert. ROIC-T ist entweder der unternehmenseigene ROIC (geklippt 2 %–50 %) oder der Sektor-Median-ROIC. "
                 "Zusätzlich sind kombinierte Szenarien aus Firmen-TG und Terminal-ROIC ausgewiesen.")
    lines.append("")
    lines.append("| Scope | Gewicht (%) | Implied 5J Basis (%) | 5J TG-Pfad (%) | 5J ROIC Firma (%) | 5J ROIC Sektor (%) | 5J TG+ROIC Firma (%) | 5J TG+ROIC Sektor (%) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in summary.itertuples():
        lines.append(
            f"| {r.group} | {fmt_de(r.weight_used_pct)} | {fmt_de(r.wavg_implied_5y_baseline)} | "
            f"{fmt_de(r.wavg_implied_5y_tg_company)} | {fmt_de(r.wavg_implied_5y_roic_company)} | "
            f"{fmt_de(r.wavg_implied_5y_roic_sector)} | {fmt_de(r.wavg_implied_5y_combined_roic_company)} | "
            f"{fmt_de(r.wavg_implied_5y_combined_roic_sector)} |"
        )
    lines.append("")
    lines.append("| Scope | Gewicht (%) | Implied 10J Basis (%) | 10J TG-Pfad (%) | 10J ROIC Firma (%) | 10J ROIC Sektor (%) | 10J TG+ROIC Firma (%) | 10J TG+ROIC Sektor (%) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in summary.itertuples():
        lines.append(
            f"| {r.group} | {fmt_de(r.weight_used_pct)} | {fmt_de(r.wavg_implied_10y_baseline)} | "
            f"{fmt_de(r.wavg_implied_10y_tg_company)} | {fmt_de(r.wavg_implied_10y_roic_company)} | "
            f"{fmt_de(r.wavg_implied_10y_roic_sector)} | {fmt_de(r.wavg_implied_10y_combined_roic_company)} | "
            f"{fmt_de(r.wavg_implied_10y_combined_roic_sector)} |"
        )
    lines.append("")
    for h in (5, 10):
        r = hrow("sp500", "SPX (ROIC)", h)
        if r is not None:
            lines.append(
                f"- **ROIC-Monatshistorie S&P 500 {h}J ({int(r['n_months'])} Monate):** aktuell "
                f"{fmt_de(r['current_base_pct'])} % → {fmt_de(r['current_var_pct'])} % (Δ {fmt_de(r['current_diff_pp'])} pp); "
                f"im Mittel Δ {fmt_de(r['mean_diff_pp'])} pp, mittlere absolute Differenz {fmt_de(r['mean_abs_diff_pp'])} pp."
            )
    lines.append("")
    lines.append("**Lesart.** Die ROIC-Variante ändert die Terminalwert-Logik, nicht die expliziten Cashflows. "
                 "Liegt der angesetzte Terminal-ROIC über dem WACC, ist der Terminalwert bei gleichem NOPAT höher und die "
                 "implizierte Wachstumshürde niedriger; liegt er darunter, steigt die Hürde. Der Vergleich von Firmen-ROIC und "
                 "Sektor-Median zeigt, wie stark das Ergebnis an der Terminal-ROIC-Annahme hängt. Die kombinierte Variante "
                 "verbindet den langsameren Unternehmens-TG-Pfad mit der ROIC-basierten Reinvestitionslogik.")
    lines.append("")
    lines.append("## Validierung und Grenzen")
    lines.append("")
    lines.append(f"- Baseline-Re-Solve (TG = 2,5 %, Vergleichsbasis): maximale Abweichung {max_base:.2e}; "
                 f"algebraische ROIC-Identität (ROIC so gewählt, dass TV dem Gordon-TV entspricht): maximale Abweichung {max_roic_eq:.2e}.")
    lines.append("- **TG-Pfad ist eine Annahme, keine Prognose:** Der Anker reagiert gedämpft auf lokale Inflation und lokales Realwachstum und ist "
                 "auf 1,5–3,25 % begrenzt; die Firmen-/Sektor-Anpassung ist auf ±0,6 pp begrenzt. Vor Beginn der lokalen Reihen (meist 2016) "
                 "greift neutral 2 %; beim USD vor 2016-10 ein PCE-Proxy (nominales PCE-Wachstum minus 1,8 pp), kein historischer CPI. "
                 "Wachstumsdaten fehlen in frühen Dow-Monaten oder bei jungen Titeln; dort greift Anpassung 0. Eine australische CPI-Reihe "
                 "ist nur kurz (ab 2025) verfügbar und wird davor neutral behandelt.")
    lines.append("- **ROIC:** Bilanz-ROIC ist eine TTM-Größe und kann durch Sondereffekte, Leasingbilanzierung, negative "
                 "investierte Kapitale oder Aktienrückkäufe verzerrt sein; deshalb Klippung 2–50 % und Sektor-Median-Variante. "
                 "Die Terminal-ROIC-Annahme gilt nur für FCFF/EV-Titel mit positiver EBIT-Marge; Target-Margin-Titel "
                 "(Verlustbringer) und Finanzwerte sind nicht abgedeckt. Die expliziten FCFF-Jahre nutzen weiter die bisherige "
                 "Margenprojektion; nur der Terminalwert wird ausgetauscht. Bei ROIC_T nahe g_T wird die Reinvestitionsquote "
                 "(1 − g_T/ROIC_T) klein; ROIC wird mindestens auf g_T + 0,5 pp gesetzt.")
    lines.append("- **Historie:** Die Monatshistorien nutzen die heutige Indexzusammensetzung und heutige Modellparameter "
                 "(WACC/Ke, Margenregeln) mit punkt-in-zeitlichen TTM-Daten; ROIC und NOPAT-Marge sind im ROIC-Historienlauf "
                 "statisch (Snapshot). Die ROIC-Historie ist daher eine Sensitivität zur Terminalwert-Logik, keine Prognose.")
    lines.append("- **Keine Anlageberatung.**")
    lines.append("")
    lines.append("## Dateien")
    lines.append("")
    lines.append("- `scripts/build_sp500_tg_roic_variants.py` – reproduzierbares Skript.")
    lines.append("- `data/macro/us_tg_anchor_monthly.csv` – monatlicher US-TG-Makro-Anker.")
    lines.append("- `results/sp500/tg_roic/sp500_tg_company_snapshot.csv` – Firmen-TG im S&P 500.")
    lines.append("- `results/sp500/tg_roic/roic_company.csv` – ROIC-Extraktion je Titel.")
    lines.append("- `results/sp500/tg_roic/sp500_tg_roic_company.csv` – Titel-Ebene aller Szenarien.")
    lines.append("- `results/sp500/tg_roic/sp500_tg_roic_summary.csv` – aggregierte Szenarien.")
    lines.append("- `results/sp500/tg_roic/sp500_history_tg.csv`, `dow_history_tg.csv`, `sp500_history_roic.csv`, `history_compare.csv` – Historien.")
    lines.append("- `results/sp500/tg_roic/summary.json` – Validierung und Definitionen.")
    lines.append("")
    DOC.write_text("\n".join(lines), encoding="utf-8")

    print("Wrote", OUT, "and", DOC)
    print("Validation: baseline max diff", max_base, "| ROIC identity max diff", max_roic_eq)
    print(summary[["group", "wavg_tg_pct", "wavg_implied_5y_baseline", "wavg_implied_5y_tg_company",
                   "wavg_implied_5y_roic_company", "wavg_implied_5y_roic_sector",
                   "wavg_implied_5y_combined_roic_company", "wavg_implied_10y_baseline",
                   "wavg_implied_10y_tg_company", "wavg_implied_10y_roic_company",
                   "wavg_implied_10y_roic_sector", "wavg_implied_10y_combined_roic_company"]].to_string(index=False))
    print(hist.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
