#!/usr/bin/env python3
"""MSCI World: Hybrid-Reverse-DCF (Ex-US/Nicht-S&P), S&P-500-Reuse und 2-Wege-Attribution.

- S&P-500-Mitglieder (USD-Linien, 436 Titel): Implieds aus dem bestehenden
  S&P-500-Hybridmodell (FCFF/EV, Target-Margin, FCFE/Ke, Aktionärsrendite/DDM)
  und Prognose aus dem S&P-500-Multifaktor-Modell (5-%-Hauptszenario, 3 Treiber).
- Alle übrigen 777 Titel: Hybridmodell auf Perplexity-XLSX-Basis (lange Historie,
  Berichtswährung) mit lokalem WACC/Ke (rf der Berichtswährung + ERP 6 %, Beta 1).
- Makro-Prognose Ex-US: lokale Konsum-/GFCF-CAGRs (IFS 2014->2024 / 2019->2024)
  und 60/40-Domestic-Bridge; die Korb-Gewichte kommen aus der AI-Klassifikation
  der Geschäftsmischung (data/manifests/msci_world_segment_macro_weights.csv).
  Währungsumrechnung in Berichtswährung über Länder-FX-Drift.
- Attribution: Region (USA vs. Ex-USA) und Top-10-Aktien (Gewicht × Delta).

Wichtige Annahmen: Terminal Growth 2,5 %, Mid-Year-Discounting, Beta 1,0,
ERP 6,0 %, Steuer-Fallback 22 %, Kd-Fallback rf + 1,5 %. Keine Anlageberatung.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent.parent
CONST = ROOT / "data/constituents/msci_world_constituents.csv"
XLSX_DIR = ROOT / "data/msci_world/pplx_xlsx"
MACRO_DIR = ROOT / "data/msci_world"
BRIDGE = ROOT / "results/msci_world/msci_world_macro_bridge.csv"
SP_HYBRID = ROOT / "results/sp500/sp500_hybrid_index_company.csv"
SP_MACRO = ROOT / "results/multifactor_macro/sp500_multifactor_macro_company.csv"
AI_WEIGHTS = ROOT / "data/manifests/msci_world_segment_macro_weights.csv"
OUT_DIR = ROOT / "results/msci_world"
DOC = ROOT / "docs/msci_world_reverse_dcf.md"

TG = 0.025
ERP = 0.060
BETA = 1.0
FALLBACK_TAX = 0.22
FALLBACK_SPREAD = 0.015
MIN_HIST_WINDOW_YEARS = 5

CCY_TO_ISO3 = {
    "USD": "USA", "EUR": "DEU", "JPY": "JPN", "GBP": "GBR", "CHF": "CHE",
    "CAD": "CAN", "AUD": "AUS", "SEK": "SWE", "DKK": "DNK", "NOK": "NOR",
    "HKD": "HKG", "SGD": "SGP", "ILS": "ISR", "NZD": "NZL",
}
CONSUMER_SECTORS = {"Consumer Discretionary", "Consumer Staples", "Financials", "Health Care"}
GFCF_SECTORS = {"Information Technology", "Communication Services", "Industrials"}
DOMESTIC_SECTORS = {"Energy", "Materials", "Utilities", "Real Estate"}
BASKETS = {
    "cons": "Consumer/Financials/Health → Konsum",
    "gfcf": "IT/Kommunikation/Industrie → GFCF",
    "domestic": "Energie/Materialien/Versorger/RE → 60/40 Domestic",
}

LABEL_MAP = {
    # INCOME_STATEMENT
    "revenue": "revenue",
    "operating income": "operating_income",
    "pre-tax income": "pretax_income",
    "tax expense": "tax_expense",
    "net income": "net_income",
    "interest expense": "interest_expense",
    "interest income": "interest_income",
    "depreciation & amortization": "da",
    "weighted avg shares out": "shares_basic",
    "weighted avg shares out dil": "shares_diluted",
    # BALANCE_SHEET
    "cash & equivalents": "cash",
    "short-term investments": "sti",
    "total curr. assets": "total_current_assets",
    "short-term debt": "short_term_debt",
    "total curr. liab.": "total_current_liabilities",
    "total debt": "total_debt",
    # CASH_FLOW
    "operating cash flow": "cfo",
    "capital expenditures": "capex",
    "dividends paid": "dividends_paid",
    "stock repurch.": "repurchases",
    "stock issued": "stock_issued",
    "free cash flow": "fcf",
    # KEY_STATS
    "- cash": "ks_cash",
    "+ debt": "ks_debt",
    "market cap": "ks_market_cap",
    "enterprise value": "ks_ev",
}


def clean_label(s) -> str:
    if s is None:
        return ""
    x = str(s).replace("\xa0", " ").strip().lower()
    x = x.replace("’", "'")
    return re.sub(r"\s+", " ", x)


def to_num(v) -> float:
    if v is None or isinstance(v, bool):
        return np.nan
    if isinstance(v, (int, float, np.number)):
        try:
            f = float(v)
            return f if np.isfinite(f) else np.nan
        except Exception:
            return np.nan
    s = str(v).strip().replace(",", "")
    if s in ("", "-", "—", "–", "N/A", "NA", "None", "nan", "%"):
        return np.nan
    if s.endswith("%"):
        s = s[:-1]
    try:
        f = float(s)
        return f if np.isfinite(f) else np.nan
    except ValueError:
        return np.nan


def parse_date_cell(v) -> str | None:
    if v is None:
        return None
    if isinstance(v, (datetime, pd.Timestamp)):
        return v.strftime("%Y-%m-%d")
    s = str(v).strip()
    if not s or "est" in s.lower():
        return None
    m = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{4})", s)
    if m:
        mm, dd, yy = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mm <= 12 and 1 <= dd <= 31:
            return f"{yy:04d}-{mm:02d}-{dd:02d}"
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        return s[:10]
    return None


def parse_xlsx_sheet(ws) -> tuple[list[str], dict[str, list[float]]]:
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return [], {}
    header = rows[0]
    col_dates: list[tuple[int, str]] = []
    for j, cell in enumerate(header[1:], start=1):
        d = parse_date_cell(cell)
        if d is not None:
            col_dates.append((j, d))
    dates = [d for _, d in col_dates]
    out: dict[str, list[float]] = {}
    for r in rows[1:]:
        if not r:
            continue
        label = clean_label(r[0])
        if not label:
            continue
        canon = LABEL_MAP.get(label)
        if not canon:
            continue
        vals = []
        for j, _d in col_dates:
            vals.append(to_num(r[j]) if j < len(r) else np.nan)
        # Bei doppelten Labels (z. B. Operating Cash Flow im Supplemental) gleiche Werte;
        # nur setzen, falls noch nicht vorhanden oder bisher leer.
        if canon not in out or (not np.isfinite(out[canon]).any() and np.isfinite(vals).any()):
            out[canon] = vals
    return dates, out


def load_workbook_statements(path: Path) -> dict:
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    result = {}
    for sn in ("INCOME_STATEMENT", "BALANCE_SHEET", "CASH_FLOW", "KEY_STATS"):
        if sn in wb.sheetnames:
            result[sn] = parse_xlsx_sheet(wb[sn])
        else:
            result[sn] = ([], {})
    wb.close()
    return result


def align_fields(base_dates: list[str], sheets: list[tuple[list[str], dict[str, list[float]]]]) -> dict[str, np.ndarray]:
    fields: dict[str, np.ndarray] = {}
    for _dates, data in sheets:
        for key, vals in data.items():
            if key not in fields:
                fields[key] = np.full(len(base_dates), np.nan)
    for dates, data in sheets:
        idx = {d: i for i, d in enumerate(dates)}
        for key, vals in data.items():
            arr = fields[key]
            for i, d in enumerate(base_dates):
                if d in idx:
                    v = vals[idx[d]]
                    if np.isfinite(v):
                        arr[i] = v
    return fields


def ttm(arr: np.ndarray, k: int) -> np.ndarray:
    k = max(1, int(k))
    out = np.full(len(arr), np.nan)
    for i in range(k - 1, len(arr)):
        w = arr[i - k + 1:i + 1]
        if len(w) == k and np.all(np.isfinite(w)):
            out[i] = float(w.sum())
    return out


def infer_periods_per_year(dates: list[str]) -> int:
    if len(dates) < 2:
        return 4
    ts = pd.to_datetime(pd.Series(dates)).sort_values().reset_index(drop=True)
    diffs = ts.diff().dt.days.dropna()
    if diffs.empty:
        return 4
    med = float(diffs.median())
    if med <= 130:
        return 4
    if med <= 230:
        return 2
    if med <= 420:
        return 1
    return 4


def cagr(a, b, years):
    if not (np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0 and years > 0):
        return np.nan
    return (b / a) ** (1.0 / years) - 1.0


def pv_factor(g: float, rate: float, horizon: int, tg: float = TG) -> float:
    t = np.arange(1, horizon + 1, dtype=float)
    s = np.sum((1.0 + g) ** t * (1.0 + rate) ** (-(t - 0.5)))
    tv = ((1.0 + g) ** horizon) * (1.0 + tg) / ((rate - tg) * (1.0 + rate) ** (horizon - 0.5))
    return float(s + tv)


def robust_solve(f, lo: float = -0.5, hi: float = 1.0):
    flo, fhi = f(lo), f(hi)
    if flo == 0:
        return lo, "OK"
    if fhi == 0:
        return hi, "OK"
    if flo * fhi < 0:
        try:
            return float(brentq(f, lo, hi, xtol=1e-11, rtol=1e-11, maxiter=300)), "OK"
        except Exception:
            pass
    if fhi < 0:
        prev = hi
        for nxt in (1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0):
            fn = f(nxt)
            if fn >= 0:
                try:
                    return float(brentq(f, prev, nxt, xtol=1e-11, rtol=1e-11, maxiter=300)), "OK_ERWEITERT"
                except Exception:
                    break
            prev = nxt
    elif flo > 0:
        prev = lo
        for nxt in (-0.7, -0.85, -0.95, -0.99, -0.995):
            fn = f(nxt)
            if fn <= 0:
                try:
                    return float(brentq(f, nxt, prev, xtol=1e-11, rtol=1e-11, maxiter=300)), "OK_ERWEITERT"
                except Exception:
                    break
            prev = nxt
    grid = np.linspace(-0.5, 2.0, 251)
    vals = np.array([f(x) for x in grid], dtype=float)
    if np.any(vals == 0):
        ix = int(np.where(vals == 0)[0][0])
        return float(grid[ix]), "GRID_FALLBACK"
    ix = int(np.nanargmin(np.abs(vals)))
    status = "GRID_BOUNDARY" if ix in (0, len(grid) - 1) else "GRID_FALLBACK"
    return float(grid[ix]), status


def target_margin_pv(g: float, rev: float, m0: float, mt: float, wacc: float, horizon: int, tg: float = TG) -> float:
    pv = 0.0
    for t in range(1, horizon + 1):
        margin = m0 + (mt - m0) * t / horizon
        pv += rev * (1.0 + g) ** t * margin / (1.0 + wacc) ** (t - 0.5)
    rev_h = rev * (1.0 + g) ** horizon
    pv += rev_h * mt * (1.0 + tg) / ((wacc - tg) * (1.0 + wacc) ** (horizon - 0.5))
    return pv


def norm_key(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return re.sub(r"[^A-Z0-9]", "", str(v).upper())


def sector_basket(sector_en: str) -> str:
    if sector_en in CONSUMER_SECTORS:
        return "cons"
    if sector_en in GFCF_SECTORS:
        return "gfcf"
    return "domestic"


def window_indices_from_last(n: int, k: int, years: int = 5) -> list[int]:
    if n <= 0:
        return []
    # TTM-Fenster: mindestens k Perioden; maximal years*k Perioden Historie
    start = max(k - 1, n - years * k)
    return list(range(start, n))


def analyze_company(row: pd.Series, fx: dict[str, float], rf: dict[str, float], macro_idx: pd.DataFrame) -> dict:
    sym = str(row["symbol"])
    safe = sym.replace("/", "_")
    res = {
        "analysis_status": "NO_DATA", "model_base": "Keine Daten", "model_note": "",
        "base_period_type": "", "latest_fin_date": "", "n_quarters": 0, "n_annuals": 0,
        "reporting_ccy": str(row.get("reporting_ccy", "") or "").upper(),
        "rf": np.nan, "ke": np.nan, "kd": np.nan, "wacc": np.nan,
        "base_revenue_report_m": np.nan, "net_income_ttm_report_m": np.nan,
        "ebit_margin": np.nan, "tax_rate": np.nan, "dna_pct": np.nan, "capex_pct": np.nan,
        "nwc_pct": np.nan, "fcf_margin_base": np.nan, "fcfe_margin_base": np.nan,
        "base_fcff_report_m": np.nan, "base_fcfe_report_m": np.nan,
        "net_debt_report_m": np.nan, "ev_report_m": np.nan,
        "market_cap_report_m": np.nan, "market_cap_usd_m": np.nan,
        "payout_base_report_m": np.nan, "payout_latest_report_m": np.nan,
        "payout_windows": 0, "payout_yield": np.nan,
        "hist_rev_cagr_5y": np.nan, "hist_rev_cagr_10y": np.nan,
        "hist_revenue_latest": np.nan, "notes": "",
    }
    mkt_ccy = str(row.get("market_ccy", "USD") or "USD").upper()
    rep_ccy = str(res["reporting_ccy"] or mkt_ccy).upper()
    res["reporting_ccy"] = rep_ccy
    fx_rep = float(fx.get(rep_ccy, np.nan))
    fx_mkt = float(fx.get(mkt_ccy, np.nan))
    if not (np.isfinite(fx_rep) and fx_rep > 0 and np.isfinite(fx_mkt) and fx_mkt > 0):
        res["notes"] = f"Keine FX-Rate für {rep_ccy}/{mkt_ccy}"
        return res
    rf_ccy = rf.get(rep_ccy, rf.get("USD", 0.0498))
    res["rf"] = rf_ccy
    res["ke"] = rf_ccy + BETA * ERP

    # Marktkapitalisierung: XLS-Kurs × Shares (aus Quote), in Berichtswährung
    mv_usd = float(row.get("mv_usd", np.nan))
    xls_shares = float(row.get("shares", np.nan))
    quote_price = float(row.get("quote_price", np.nan))
    quote_minor = float(row.get("quote_minor_factor", 1.0))
    if not (np.isfinite(quote_minor) and quote_minor > 0):
        quote_minor = 1.0
    quote_mcap_mkt_m = float(row.get("market_cap_market_ccy_m", np.nan))
    mcap_mkt_m = quote_mcap_mkt_m
    if (np.isfinite(mv_usd) and mv_usd > 0 and np.isfinite(xls_shares) and xls_shares > 0
            and np.isfinite(quote_price) and quote_price > 0 and np.isfinite(quote_mcap_mkt_m) and quote_mcap_mkt_m > 0):
        xls_price_usd = mv_usd / xls_shares
        xls_price_mkt = xls_price_usd / fx_mkt
        q_price_major = quote_price / quote_minor
        scale = xls_price_mkt / q_price_major if q_price_major > 0 else np.nan
        if np.isfinite(scale) and 0.25 <= scale <= 4.0:
            mcap_mkt_m = quote_mcap_mkt_m * scale
        else:
            res["notes"] = f"Kurs-Skalierung unplausibel ({scale:.2f}); Quote-Marktkapitalisierung verwendet"
    if not (np.isfinite(mcap_mkt_m) and mcap_mkt_m > 0):
        res["notes"] = "Keine Marktkapitalisierung"
        return res
    mcap_report_m = mcap_mkt_m * fx_mkt / fx_rep
    res["market_cap_report_m"] = mcap_report_m
    res["market_cap_usd_m"] = mcap_mkt_m * fx_mkt

    annual_path = XLSX_DIR / f"{safe}_ANNUAL.xlsx"
    quarter_path = XLSX_DIR / f"{safe}_QUARTER.xlsx"
    ann_data = None
    q_data = None
    if annual_path.exists():
        try:
            ann_data = load_workbook_statements(annual_path)
            res["n_annuals"] = len(ann_data.get("INCOME_STATEMENT", ([], {}))[0])
        except Exception as exc:
            res["notes"] = (res["notes"] + f" | Annual-XLSX-Fehler: {type(exc).__name__}").strip(" |")
    if quarter_path.exists():
        try:
            q_data = load_workbook_statements(quarter_path)
            res["n_quarters"] = len(q_data.get("INCOME_STATEMENT", ([], {}))[0])
        except Exception as exc:
            res["notes"] = (res["notes"] + f" | Quarter-XLSX-Fehler: {type(exc).__name__}").strip(" |")

    # Historisches Umsatzwachstum aus Annual-Workbook (Fallback: Quarterly-TTM)
    if ann_data:
        adates, _ = ann_data["INCOME_STATEMENT"]
        afields = align_fields(adates, [ann_data["INCOME_STATEMENT"]])
        arev = afields.get("revenue", np.array([]))
        ok = [(d, v) for d, v in zip(adates, arev) if np.isfinite(v) and v > 0]
        if ok:
            ok.sort()
            last_d, last_v = ok[-1]
            last_yr = int(str(last_d)[:4])
            res["hist_revenue_latest"] = float(last_v)
            for h, key in ((5, "hist_rev_cagr_5y"), (10, "hist_rev_cagr_10y")):
                target_yr = last_yr - h
                prevs = [(d, v) for d, v in ok if int(str(d)[:4]) <= target_yr]
                if prevs:
                    pdate, pv = prevs[-1]
                    nd = int(str(pdate)[:4]) - last_yr  # negative
                    res[key] = cagr(pv, last_v, last_yr - int(str(pdate)[:4]))

    # Bevorzugt Quarterly-TTM; Annual-Fallback bei <4 Quartalen / fehlenden Daten
    use_annual = False
    base = None
    if q_data:
        qdates, _ = q_data["INCOME_STATEMENT"]
        if len(qdates) >= 4:
            base = ("Q", q_data)
        else:
            use_annual = True
    else:
        use_annual = True
    if use_annual:
        if ann_data and len(ann_data["INCOME_STATEMENT"][0]) >= 1:
            base = ("A", ann_data)
        elif q_data:
            base = ("Q", q_data)
    if base is None:
        res["model_note"] = "Keine Perplexity-XLSX-Dateien"
        return res
    kind, data = base
    dates = data["INCOME_STATEMENT"][0]
    if not dates:
        res["model_note"] = "Leeres Income Statement"
        return res
    fields = align_fields(dates, [data["INCOME_STATEMENT"], data["BALANCE_SHEET"], data["CASH_FLOW"], data["KEY_STATS"]])
    k = infer_periods_per_year(dates) if kind == "Q" else 1
    if kind == "Q" and k == 4 and len(dates) < 4:
        # fällt auf Annual zurück, falls möglich
        if ann_data and len(ann_data["INCOME_STATEMENT"][0]) >= 1:
            kind, data = "A", ann_data
            dates = data["INCOME_STATEMENT"][0]
            fields = align_fields(dates, [data["INCOME_STATEMENT"], data["BALANCE_SHEET"], data["CASH_FLOW"], data["KEY_STATS"]])
            k = 1
            use_annual = True
        else:
            res["model_note"] = "Zu wenige Perioden für TTM"
            return res
    res["base_period_type"] = "FY" if kind == "A" else ("Q" if k == 4 else "H")
    res["latest_fin_date"] = str(dates[-1])
    n = len(dates)

    def arr(key):
        return fields.get(key, np.full(n, np.nan)).astype(float)

    rev = arr("revenue")
    ebit = arr("operating_income")
    pretax = arr("pretax_income")
    tax = arr("tax_expense")
    ni = arr("net_income")
    int_exp = arr("interest_expense")
    da_inc = arr("da")
    cfo_raw = arr("cfo")
    capex_raw = arr("capex")
    div = arr("dividends_paid")
    rep = arr("repurchases")
    iss = arr("stock_issued")
    tca = arr("total_current_assets")
    cash_bs = arr("cash")
    sti = arr("sti")
    tcl = arr("total_current_liabilities")
    std = arr("short_term_debt")
    debt_bs = arr("total_debt")
    ks_cash = arr("ks_cash")
    ks_debt = arr("ks_debt")

    # Falls Capital Expenditures fehlt: PP&E Inv. aus Cash Flow
    if not np.isfinite(capex_raw).any():
        # PP&E Inv. ist nicht in LABEL_MAP; daher über Rohdaten nicht verfügbar -> leer
        pass
    capex = np.where(np.isfinite(capex_raw), np.abs(capex_raw), np.nan)
    da = np.where(np.isfinite(da_inc), np.abs(da_inc), np.nan)

    rev_ttm = ttm(rev, k)
    ni_ttm = ttm(ni, k)
    ebit_ttm = ttm(ebit, k)
    pretax_ttm = ttm(pretax, k)
    tax_ttm = ttm(tax, k)
    da_ttm = ttm(da, k)
    capex_ttm = ttm(capex, k)
    cfo_ttm = ttm(cfo_raw, k)
    int_ttm = ttm(int_exp, k)

    idx_rev = np.where(np.isfinite(rev_ttm) & (rev_ttm > 0))[0]
    if len(idx_rev) == 0:
        res["model_note"] = "Kein vollständiges TTM-Umsatzfenster"
        return res
    last_idx = int(idx_rev[-1])
    base_rev = float(rev_ttm[last_idx])
    # Margin-Fenster: letzte 5 Jahre (max. 5*k Perioden), TTM-Indizes
    win = [i for i in window_indices_from_last(n, k, 5) if i >= k - 1]
    if not win:
        win = [last_idx]

    def avg_ratio(num_arr, den_arr, idxs):
        vals = [num_arr[i] / den_arr[i] for i in idxs
                if np.isfinite(num_arr[i]) and np.isfinite(den_arr[i]) and den_arr[i] > 0]
        return float(np.mean(vals)) if vals else np.nan

    ebit_margin = avg_ratio(ebit_ttm, rev_ttm, win)
    if not np.isfinite(ebit_margin):
        ebit_margin = 0.0
    # Steuerquote
    trs = []
    for i in win:
        if np.isfinite(pretax_ttm[i]) and np.isfinite(tax_ttm[i]) and pretax_ttm[i] > 0:
            r = tax_ttm[i] / pretax_ttm[i]
            if 0 <= r <= 0.6:
                trs.append(r)
    tax_rate = float(np.mean(trs)) if trs else FALLBACK_TAX
    dna_pct = avg_ratio(da_ttm, rev_ttm, win)
    dna_pct = float(dna_pct) if np.isfinite(dna_pct) else 0.0
    capex_pct = avg_ratio(capex_ttm, rev_ttm, win)
    capex_pct = float(capex_pct) if np.isfinite(capex_pct) else 0.0

    # Working Capital: (TCA - Cash) - (TCL - ST-Debt), Veränderung über k Perioden
    cash_use = np.where(np.isfinite(cash_bs), cash_bs, 0.0)
    sti_use = np.where(np.isfinite(sti), sti, 0.0)
    std_use = np.where(np.isfinite(std), std, 0.0)
    nwc = (tca - cash_use - sti_use) - (tcl - std_use)
    nwc_ratios = []
    for i in win:
        if i - k >= 0 and np.isfinite(nwc[i]) and np.isfinite(nwc[i - k]) and np.isfinite(rev_ttm[i]) and rev_ttm[i] > 0:
            nwc_ratios.append(-(nwc[i] - nwc[i - k]) / rev_ttm[i])
    nwc_pct = float(np.mean(nwc_ratios)) if nwc_ratios else 0.0

    fcf_margin = ebit_margin * (1 - tax_rate) + dna_pct - capex_pct + nwc_pct
    fcf_margin = float(np.clip(fcf_margin, -3.0, 1.0))
    fcfe_ttm = cfo_ttm - capex_ttm
    fcfe_margin = avg_ratio(fcfe_ttm, rev_ttm, win)
    if not np.isfinite(fcfe_margin):
        fcfe_margin = 0.0
    fcfe_margin = float(np.clip(fcfe_margin, -3.0, 1.0))

    # Bilanzwerte am letzten Bilanzstichtag (neuester finiter Wert)
    def latest_finite(a):
        idxs = np.where(np.isfinite(a))[0]
        return float(a[idxs[-1]]) if len(idxs) else np.nan

    cash_local = latest_finite(cash_bs)
    if not np.isfinite(cash_local):
        cash_local = latest_finite(ks_cash)
    if not np.isfinite(cash_local):
        cash_local = latest_finite(sti)
    cash_local = float(cash_local) if np.isfinite(cash_local) else 0.0
    debt_local = latest_finite(debt_bs)
    if not np.isfinite(debt_local):
        debt_local = latest_finite(ks_debt)
    debt_local = float(debt_local) if np.isfinite(debt_local) else 0.0
    debt_local = max(debt_local, 0.0)
    cash_local = max(cash_local, 0.0)
    net_debt = debt_local - cash_local
    ev = mcap_report_m + net_debt

    # Aktienrendite: Dividenden + Netto-Buybacks
    has_pay = np.isfinite(div) | np.isfinite(rep) | np.isfinite(iss)
    payout_q = -(np.where(np.isfinite(div), div, 0.0)
                 + np.where(np.isfinite(rep), rep, 0.0)
                 + np.where(np.isfinite(iss), iss, 0.0))
    payout_q = np.where(has_pay, payout_q, np.nan)
    payout_ttm = ttm(payout_q, k)
    valid_pay = [i for i in win if np.isfinite(payout_ttm[i]) and payout_ttm[i] > 0]
    base_pay = float(np.mean([payout_ttm[i] for i in valid_pay])) if valid_pay else np.nan
    latest_pay = float(payout_ttm[valid_pay[-1]]) if valid_pay else np.nan
    payout_yield = base_pay / mcap_report_m if (np.isfinite(base_pay) and mcap_report_m > 0) else np.nan

    # Kd / WACC
    interest = latest_finite(int_ttm)
    if np.isfinite(interest) and interest > 0 and debt_local > 0:
        kd = min(float(interest / debt_local), 0.35)
    else:
        kd = rf_ccy + FALLBACK_SPREAD
    total_cap = mcap_report_m + debt_local
    ew = mcap_report_m / total_cap if total_cap > 0 else 1.0
    dw = debt_local / total_cap if total_cap > 0 else 0.0
    wacc = ew * res["ke"] + dw * kd * (1 - tax_rate)

    res.update({
        "analysis_status": "OK",
        "base_revenue_report_m": base_rev,
        "net_income_ttm_report_m": float(ni_ttm[last_idx]) if np.isfinite(ni_ttm[last_idx]) else np.nan,
        "ebit_margin": ebit_margin, "tax_rate": tax_rate, "dna_pct": dna_pct,
        "capex_pct": capex_pct, "nwc_pct": nwc_pct,
        "fcf_margin_base": fcf_margin, "fcfe_margin_base": fcfe_margin,
        "base_fcff_report_m": base_rev * fcf_margin,
        "base_fcfe_report_m": base_rev * fcfe_margin,
        "net_debt_report_m": net_debt, "ev_report_m": ev,
        "payout_base_report_m": base_pay if np.isfinite(base_pay) else 0.0,
        "payout_latest_report_m": latest_pay if np.isfinite(latest_pay) else 0.0,
        "payout_windows": len(valid_pay), "payout_yield": payout_yield,
        "kd": kd, "wacc": wacc,
        "periods_per_year": k,
    })
    return res


def weighted_avg(vals: pd.Series, weights: pd.Series) -> float:
    ok = vals.notna() & weights.notna() & (weights > 0)
    if not ok.any():
        return np.nan
    return float(np.average(vals[ok], weights=weights[ok]))


AI_MACRO_KEYS = ["CONSUMER_PCE", "B2B_TECH_IP", "INDUSTRIALS_GFCF", "FINANCIALS_RE_UTIL_HC"]
AI_WEIGHT_COLS = ["w_consumer_pce", "w_b2b_tech", "w_industrials_gfcf", "w_other"]


def ai_bridge_weights(ai_row: dict, sector_en: str) -> tuple[float, float, float]:
    """AI-Mix auf die drei MSCI-Makro-Körbe abbilden.

    - Consumer PCE -> Konsum
    - B2B Tech/IP + Industrials/GFCF -> GFCF
    - Financials/RE/Util/HC: Financials/Health Care -> Konsum ( alte MSCI-Zuordnung),
      alle übrigen Sektoren -> Domestic-60/40-Bridge
    """
    try:
        wc = float(ai_row.get("w_consumer_pce", np.nan))
        wb = float(ai_row.get("w_b2b_tech", np.nan))
        wi = float(ai_row.get("w_industrials_gfcf", np.nan))
        wo = float(ai_row.get("w_other", np.nan))
    except (TypeError, ValueError):
        return np.nan, np.nan, np.nan
    if not all(np.isfinite(x) for x in (wc, wb, wi, wo)):
        return np.nan, np.nan, np.nan
    if str(sector_en) in ("Financials", "Health Care"):
        w_cons = wc + wo
        w_dom = 0.0
    else:
        w_cons = wc
        w_dom = wo
    w_gfcf = wb + wi
    tot = w_cons + w_gfcf + w_dom
    if not (np.isfinite(tot) and tot > 0):
        return np.nan, np.nan, np.nan
    return w_cons / tot, w_gfcf / tot, w_dom / tot


def bridge_growth_value(m: pd.Series, basket: str, h: int, open_variant: bool = False) -> float:
    if basket == "domestic":
        col = f"domestic_{'open_local' if open_variant else 'local'}_{h}y"
    else:
        col = f"{basket}_{'open_local' if open_variant else 'local_cagr'}_{h}y"
    return float(m.get(col, np.nan))


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (ROOT / "docs").mkdir(exist_ok=True)

    hold = pd.read_csv(CONST, dtype={"xls_ticker": str, "symbol": str, "sp500_ticker": str, "key": str})
    hold["weight_pct"] = pd.to_numeric(hold["weight_pct"], errors="coerce").fillna(0.0)
    ai_df = pd.read_csv(AI_WEIGHTS, dtype={"xls_ticker": str, "symbol": str})
    ai_df["xls_row_id"] = pd.to_numeric(ai_df["xls_row_id"], errors="coerce").astype(int)
    ai_map = ai_df.set_index("xls_row_id").to_dict("index")
    fx_df = pd.read_csv(MACRO_DIR / "msci_fx_rates.csv")
    fx = dict(zip(fx_df["currency"].astype(str), fx_df["usd_per_unit"].astype(float)))
    rf_df = pd.read_csv(MACRO_DIR / "msci_rf_rates.csv")
    rf = dict(zip(rf_df["currency"].astype(str), rf_df["rf_10y"].astype(float)))
    bridge = pd.read_csv(BRIDGE)
    macro_idx = bridge.set_index("country_iso3")

    sp = pd.read_csv(SP_HYBRID, dtype={"ticker": str})
    sp_mf = pd.read_csv(SP_MACRO, dtype={"ticker": str})
    sp["_key"] = sp["ticker"].map(norm_key)
    sp_mf["_key"] = sp_mf["ticker"].map(norm_key)
    sp_map = sp.drop_duplicates("_key").set_index("_key").to_dict("index")
    mf_map = sp_mf.drop_duplicates("_key").set_index("_key").to_dict("index")

    rows = []
    missing_xlsx = []
    for _, row in hold.iterrows():
        r = row.to_dict()
        row_id = int(row.name)
        key = norm_key(r.get("key", ""))
        is_sp = bool(r.get("is_sp500", False))
        base = {
            "xls_row_id": row_id,
            "xls_ticker": r.get("xls_ticker", ""),
            "symbol": r.get("symbol", ""),
            "sp500_ticker": r.get("sp500_ticker", ""),
            "name": r.get("name", ""),
            "sector_de": r.get("sector_de", ""),
            "sector": r.get("sector_en", ""),
            "country_iso3": r.get("country_iso3", ""),
            "country_name": r.get("country_name", ""),
            "region": "USA" if r.get("country_iso3") == "USA" else "Ex-USA",
            "is_sp500": is_sp,
            "weight_pct": float(r.get("weight_pct", 0.0)),
            "mv_usd": float(r.get("mv_usd", np.nan)),
            "market_ccy": r.get("market_ccy", ""),
            "reporting_ccy": str(r.get("reporting_ccy") if pd.notna(r.get("reporting_ccy")) and str(r.get("reporting_ccy")).strip() else (r.get("market_ccy") if pd.notna(r.get("market_ccy")) else "USD")).upper(),
            "quote_price": r.get("quote_price", np.nan),
            "market_cap_market_ccy_m": r.get("market_cap_market_ccy_m", np.nan),
            "exchange": r.get("exchange", ""),
            "notes": r.get("notes", "") if isinstance(r.get("notes", ""), str) else "",
        }
        ai_row = ai_map.get(row_id, {})
        ai_w = [float(ai_row.get(c, np.nan)) for c in AI_WEIGHT_COLS]
        if all(np.isfinite(x) for x in ai_w):
            j_ai = int(np.argmax(ai_w))
            wc_b, wg_b, wd_b = ai_bridge_weights(ai_row, base["sector"])
            base.update({
                "ai_method": ai_row.get("method", ""),
                "ai_choice": ai_row.get("api_choice", ""),
                "ai_primary_macro": AI_MACRO_KEYS[j_ai],
                "ai_primary_weight": ai_w[j_ai],
                "ai_confidence": float(ai_row.get("weighted_confidence", np.nan)),
                "ai_geo_fallback_share": float(ai_row.get("gics_fallback_share", np.nan)),
                "ai_w_consumer_pce": ai_w[0],
                "ai_w_b2b_tech": ai_w[1],
                "ai_w_industrials_gfcf": ai_w[2],
                "ai_w_other": ai_w[3],
                "ai_bridge_w_cons": wc_b,
                "ai_bridge_w_gfcf": wg_b,
                "ai_bridge_w_domestic": wd_b,
            })
        else:
            base.update({
                "ai_method": "missing", "ai_choice": "", "ai_primary_macro": "",
                "ai_primary_weight": np.nan, "ai_confidence": np.nan, "ai_geo_fallback_share": np.nan,
                "ai_w_consumer_pce": np.nan, "ai_w_b2b_tech": np.nan,
                "ai_w_industrials_gfcf": np.nan, "ai_w_other": np.nan,
                "ai_bridge_w_cons": np.nan, "ai_bridge_w_gfcf": np.nan, "ai_bridge_w_domestic": np.nan,
            })
        if is_sp:
            spr = sp_map.get(key, {})
            mfr = mf_map.get(key, {})
            base.update({
                "source_model": "S&P-500-Modell (Reuse)",
                "analysis_status": "OK" if pd.notna(spr.get("g_5y")) else "NO_DATA",
                "model": spr.get("model", "Keine Daten"),
                "model_note": spr.get("model_note", ""),
                "base_period_type": "S&P-500-Hybrid",
                "latest_fin_date": "",
                "n_quarters": np.nan, "n_annuals": np.nan,
                "market_cap_report_m": spr.get("market_cap_usd_m", np.nan),
                "market_cap_usd_m": spr.get("market_cap_usd_m", np.nan),
                "ev_report_m": spr.get("ev_usd_m", np.nan),
                "ev_usd_m": spr.get("ev_usd_m", np.nan),
                "base_revenue_report_m": spr.get("base_revenue_ttm_usd_m", np.nan),
                "net_income_ttm_report_m": np.nan,
                "ebit_margin": np.nan, "tax_rate": np.nan, "dna_pct": np.nan,
                "capex_pct": np.nan, "nwc_pct": np.nan,
                "fcf_margin_base": spr.get("fcf_margin_base", np.nan),
                "fcfe_margin_base": spr.get("fcfe_margin_base", np.nan),
                "base_fcff_report_m": spr.get("base_fcff_usd_m", np.nan),
                "base_fcfe_report_m": spr.get("base_fcfe_usd_m", np.nan),
                "payout_base_report_m": spr.get("payout_base_usd_m", np.nan),
                "payout_latest_report_m": np.nan,
                "payout_windows": spr.get("payout_windows", np.nan),
                "payout_yield": spr.get("payout_yield", np.nan),
                "rf": np.nan, "ke": spr.get("ke", np.nan), "kd": np.nan, "wacc": spr.get("wacc", np.nan),
                "net_debt_report_m": np.nan,
                "hist_rev_cagr_5y": np.nan, "hist_rev_cagr_10y": np.nan,
                "hist_revenue_latest": np.nan,
                "hist_rev_yoy_sp500": mfr.get("mean_rev_yoy", np.nan),
                "alpha_sp500": mfr.get("alpha_calibrated", np.nan),
                "implied_5y": spr.get("g_5y", np.nan),
                "implied_10y": spr.get("g_10y", np.nan),
                "solve_status_5y": spr.get("solve_status_5y", ""),
                "solve_status_10y": spr.get("solve_status_10y", ""),
                "forecast_5y": mfr.get("g_forecast", np.nan),
                "forecast_10y": mfr.get("g_forecast", np.nan),
                "forecast_open_5y": mfr.get("g_forecast", np.nan),
                "forecast_open_10y": mfr.get("g_forecast", np.nan),
                "forecast_sector_5y": mfr.get("g_forecast", np.nan),
                "forecast_sector_10y": mfr.get("g_forecast", np.nan),
                "forecast_sector_open_5y": mfr.get("g_forecast", np.nan),
                "forecast_sector_open_10y": mfr.get("g_forecast", np.nan),
                "forecast_source": "S&P-500-Multi-Faktor (5%-Hauptszenario)",
                "forecast_basket": "S&P-500 3-Faktor (PCE / IP / GFCF)",
                "forecast_country": "USA",
                "forecast_ccy": "USD",
            })
        else:
            ana = analyze_company(row, fx, rf, macro_idx)
            base.update({
                "source_model": "Hybridmodell (Ex-US/Nicht-S&P)",
                "analysis_status": ana.get("analysis_status", "NO_DATA"),
                "model": ana.get("model_base", "Keine Daten"),
                "model_note": (ana.get("model_note", "") or (str(row.get("notes", "")) if isinstance(row.get("notes", ""), str) else "")),
                "base_period_type": ana.get("base_period_type", ""),
                "latest_fin_date": ana.get("latest_fin_date", ""),
                "n_quarters": ana.get("n_quarters", 0), "n_annuals": ana.get("n_annuals", 0),
                "market_cap_report_m": ana.get("market_cap_report_m", np.nan),
                "market_cap_usd_m": ana.get("market_cap_usd_m", np.nan),
                "ev_report_m": ana.get("ev_report_m", np.nan),
                "ev_usd_m": ana.get("market_cap_usd_m", np.nan) + (ana.get("net_debt_report_m", np.nan) * float(fx.get(str(base["reporting_ccy"]).upper(), np.nan)) if np.isfinite(ana.get("net_debt_report_m", np.nan)) else np.nan),
                "base_revenue_report_m": ana.get("base_revenue_report_m", np.nan),
                "net_income_ttm_report_m": ana.get("net_income_ttm_report_m", np.nan),
                "ebit_margin": ana.get("ebit_margin", np.nan),
                "tax_rate": ana.get("tax_rate", np.nan),
                "dna_pct": ana.get("dna_pct", np.nan),
                "capex_pct": ana.get("capex_pct", np.nan),
                "nwc_pct": ana.get("nwc_pct", np.nan),
                "fcf_margin_base": ana.get("fcf_margin_base", np.nan),
                "fcfe_margin_base": ana.get("fcfe_margin_base", np.nan),
                "base_fcff_report_m": ana.get("base_fcff_report_m", np.nan),
                "base_fcfe_report_m": ana.get("base_fcfe_report_m", np.nan),
                "payout_base_report_m": ana.get("payout_base_report_m", np.nan),
                "payout_latest_report_m": ana.get("payout_latest_report_m", np.nan),
                "payout_windows": ana.get("payout_windows", np.nan),
                "payout_yield": ana.get("payout_yield", np.nan),
                "rf": ana.get("rf", np.nan), "ke": ana.get("ke", np.nan),
                "kd": ana.get("kd", np.nan), "wacc": ana.get("wacc", np.nan),
                "net_debt_report_m": ana.get("net_debt_report_m", np.nan),
                "hist_rev_cagr_5y": ana.get("hist_rev_cagr_5y", np.nan),
                "hist_rev_cagr_10y": ana.get("hist_rev_cagr_10y", np.nan),
                "hist_revenue_latest": ana.get("hist_revenue_latest", np.nan),
                "hist_rev_yoy_sp500": np.nan, "alpha_sp500": np.nan,
                "implied_5y": np.nan, "implied_10y": np.nan,
                "solve_status_5y": "", "solve_status_10y": "",
            })
            # Makro-Prognose in Berichtswährung
            basket = sector_basket(base["sector"])
            iso = base["country_iso3"]
            if iso not in macro_idx.index:
                iso = CCY_TO_ISO3.get(str(base["market_ccy"]).upper(), "USA")
            m = macro_idx.loc[iso] if iso in macro_idx.index else None
            if m is not None:
                rep_ccy = str(base["reporting_ccy"]).upper()
                mkt_ccy = str(base["market_ccy"]).upper()
                d_m5 = float(m.get("fx_drift_5y", np.nan))
                d_m10 = float(m.get("fx_drift_10y", np.nan))
                d_r5, d_r10 = 0.0, 0.0
                if rep_ccy != mkt_ccy:
                    if rep_ccy != "USD":
                        # Fallback für Berichtswährungen ohne eigene Makrobrücke (z. B. CNY): Marktland verwenden
                        rep_iso = CCY_TO_ISO3.get(rep_ccy, iso)
                        if rep_iso in macro_idx.index:
                            d_r5 = float(macro_idx.at[rep_iso, "fx_drift_5y"])
                            d_r10 = float(macro_idx.at[rep_iso, "fx_drift_10y"])
                if np.isfinite(d_m5) and np.isfinite(d_m10):
                    conv5 = 1.0 if rep_ccy == mkt_ccy else (1.0 + d_r5) / (1.0 + d_m5)
                    conv10 = 1.0 if rep_ccy == mkt_ccy else (1.0 + d_r10) / (1.0 + d_m10)
                    # Alte GICS-Sektor-Korb-Prognose als Vergleichsgröße
                    gs5 = bridge_growth_value(m, basket, 5, False)
                    gs10 = bridge_growth_value(m, basket, 10, False)
                    gso5 = bridge_growth_value(m, basket, 5, True)
                    gso10 = bridge_growth_value(m, basket, 10, True)
                    base.update({
                        "forecast_sector_5y": (1.0 + gs5) * conv5 - 1.0 if np.isfinite(gs5) else np.nan,
                        "forecast_sector_10y": (1.0 + gs10) * conv10 - 1.0 if np.isfinite(gs10) else np.nan,
                        "forecast_sector_open_5y": (1.0 + gso5) * conv5 - 1.0 if np.isfinite(gso5) else np.nan,
                        "forecast_sector_open_10y": (1.0 + gso10) * conv10 - 1.0 if np.isfinite(gso10) else np.nan,
                    })
                    # AI-Business-Mix auf die drei Brücken-Körbe: Konsum / GFCF / Domestic
                    wb_c = float(base.get("ai_bridge_w_cons", np.nan))
                    wb_g = float(base.get("ai_bridge_w_gfcf", np.nan))
                    wb_d = float(base.get("ai_bridge_w_domestic", np.nan))
                    if not all(np.isfinite(x) for x in (wb_c, wb_g, wb_d)):
                        wb_c, wb_g, wb_d = {
                            "cons": (1.0, 0.0, 0.0), "gfcf": (0.0, 1.0, 0.0),
                            "domestic": (0.0, 0.0, 1.0),
                        }[basket]
                        base.update({"ai_bridge_w_cons": wb_c, "ai_bridge_w_gfcf": wb_g,
                                     "ai_bridge_w_domestic": wb_d})

                    def _blend_growth(h: int, open_variant: bool) -> float:
                        parts = [(wb_c, "cons"), (wb_g, "gfcf"), (wb_d, "domestic")]
                        tot_w = 0.0
                        acc = 0.0
                        for w_part, b_part in parts:
                            if not (np.isfinite(w_part) and w_part > 0):
                                continue
                            g_part = bridge_growth_value(m, b_part, h, open_variant)
                            if not np.isfinite(g_part):
                                return np.nan
                            acc += w_part * g_part
                            tot_w += w_part
                        return acc / tot_w if tot_w > 0 else np.nan

                    g_ai5 = _blend_growth(5, False)
                    g_ai10 = _blend_growth(10, False)
                    g_ai_o5 = _blend_growth(5, True)
                    g_ai_o10 = _blend_growth(10, True)
                    basket_desc = (
                        f"AI-Mix {base.get('ai_primary_macro', '')} ({base.get('ai_primary_weight', np.nan):.0%}); "
                        f"Bridge K {wb_c:.0%} / G {wb_g:.0%} / D {wb_d:.0%}"
                        if np.isfinite(base.get("ai_primary_weight", np.nan)) else
                        f"{basket}: {BASKETS[basket]} (AI-Fallback)"
                    )
                    base.update({
                        "forecast_5y": (1.0 + g_ai5) * conv5 - 1.0 if np.isfinite(g_ai5) else np.nan,
                        "forecast_10y": (1.0 + g_ai10) * conv10 - 1.0 if np.isfinite(g_ai10) else np.nan,
                        "forecast_open_5y": (1.0 + g_ai_o5) * conv5 - 1.0 if np.isfinite(g_ai_o5) else np.nan,
                        "forecast_open_10y": (1.0 + g_ai_o10) * conv10 - 1.0 if np.isfinite(g_ai_o10) else np.nan,
                        "forecast_source": "Lokale Makro-Brücke + AI-Business-Mix (IFS 2014/2019→2024)",
                        "forecast_basket": basket_desc,
                        "forecast_country": iso,
                        "forecast_ccy": rep_ccy,
                    })
                    # Historie vs. Makro: Alpha in Berichtswährung
                    if np.isfinite(base.get("hist_rev_cagr_5y", np.nan)) and np.isfinite(base.get("forecast_5y", np.nan)):
                        base["hist_alpha_vs_bridge_5y"] = base["hist_rev_cagr_5y"] - base["forecast_5y"]
                    else:
                        base["hist_alpha_vs_bridge_5y"] = np.nan
                    if np.isfinite(base.get("hist_rev_cagr_10y", np.nan)) and np.isfinite(base.get("forecast_10y", np.nan)):
                        base["hist_alpha_vs_bridge_10y"] = base["hist_rev_cagr_10y"] - base["forecast_10y"]
                    else:
                        base["hist_alpha_vs_bridge_10y"] = np.nan
                else:
                    base.update({"forecast_5y": np.nan, "forecast_10y": np.nan,
                                 "forecast_open_5y": np.nan, "forecast_open_10y": np.nan,
                                 "forecast_sector_5y": np.nan, "forecast_sector_10y": np.nan,
                                 "forecast_sector_open_5y": np.nan, "forecast_sector_open_10y": np.nan,
                                 "forecast_source": "Keine Makro-Brücke", "forecast_basket": basket,
                                 "forecast_country": iso, "forecast_ccy": rep_ccy})
            else:
                base.update({"forecast_5y": np.nan, "forecast_10y": np.nan,
                             "forecast_open_5y": np.nan, "forecast_open_10y": np.nan,
                             "forecast_sector_5y": np.nan, "forecast_sector_10y": np.nan,
                             "forecast_sector_open_5y": np.nan, "forecast_sector_open_10y": np.nan,
                             "forecast_source": "Keine Makro-Brücke", "forecast_basket": basket,
                             "forecast_country": iso, "forecast_ccy": base["reporting_ccy"]})
        rows.append(base)

    df = pd.DataFrame(rows)

    # ---------- Hybridmodell für Nicht-S&P: Zielmargen + Modellwahl + Solve ----------
    ns_mask = ~df["is_sp500"]
    ns = df[ns_mask].copy()
    ok_ns = ns["analysis_status"].eq("OK") & ns["fcf_margin_base"].notna()
    pos = ns[ok_ns & (ns["fcf_margin_base"] > 0)]
    tm_mean = pos.groupby("sector")["fcf_margin_base"].mean()
    tm_med = pos.groupby("sector")["fcf_margin_base"].median()
    tm_p75 = pos.groupby("sector")["fcf_margin_base"].quantile(0.75)
    overall = float(pos["fcf_margin_base"].mean()) if len(pos) else 0.05
    ns["target_margin"] = ns["sector"].map(tm_mean).fillna(overall)
    ns["target_margin_median"] = ns["sector"].map(tm_med).fillna(overall)
    ns["target_margin_p75"] = ns["sector"].map(tm_p75).fillna(overall)

    isfin = ns["sector"].eq("Financials")
    has_rev = ns["base_revenue_report_m"].gt(0)
    has_mcap = ns["market_cap_report_m"].gt(0)
    has_pos_fcff = ns["fcf_margin_base"].gt(0) & has_rev
    has_pos_fcfe = ns["fcfe_margin_base"].gt(0) & has_rev
    usable = ns["analysis_status"].eq("OK") & has_mcap
    neg_ev = ns["ev_report_m"].le(0) | ns["ev_report_m"].isna()
    ns["model"] = np.select(
        [usable & ~isfin & has_pos_fcff & ~neg_ev,
         usable & ~isfin & neg_ev & has_pos_fcfe,
         usable & ~isfin & (~has_pos_fcff | neg_ev) & ~has_pos_fcfe,
         usable & isfin & has_pos_fcfe],
        ["FCFF/EV", "FCFE/Ke (negativer EV)", "Target-Margin FCFF/EV", "FCFE/Ke (Financials)"],
        default="Shareholder Yield/DDM (Financials)",
    )
    ns.loc[~usable, "model"] = "Keine Daten"
    # Fallback Payout für Financials
    fin_pay = ns[isfin & usable & ns["payout_base_report_m"].gt(0) & ns["market_cap_report_m"].gt(0)]
    sec_pay_yield = (fin_pay["payout_base_report_m"] / fin_pay["market_cap_report_m"]).groupby(fin_pay["sector"]).median()
    all_pay_yield = float((fin_pay["payout_base_report_m"] / fin_pay["market_cap_report_m"]).median()) if len(fin_pay) else np.nan
    need_pay = ns["model"].eq("Shareholder Yield/DDM (Financials)") & ~ns["payout_base_report_m"].gt(0)
    ns["payout_fallback"] = False
    for i in ns[need_pay].index:
        py = sec_pay_yield.get(ns.at[i, "sector"], all_pay_yield)
        ni = ns.at[i, "net_income_ttm_report_m"]
        mc = ns.at[i, "market_cap_report_m"]
        if np.isfinite(py) and np.isfinite(ni) and ni > 0 and np.isfinite(mc) and mc > 0:
            ns.at[i, "payout_base_report_m"] = py * mc
            ns.at[i, "payout_yield"] = py
            ns.at[i, "payout_fallback"] = True
    ni_model = ns["model"].eq("Shareholder Yield/DDM (Financials)") & ~ns["payout_base_report_m"].gt(0) & ns["net_income_ttm_report_m"].gt(0)
    ns.loc[ni_model, "model"] = "Nettoertrag/Ke (Financials)"

    ns["g_5y"] = np.nan
    ns["g_10y"] = np.nan
    ns["g5_tm_median"] = np.nan
    ns["g10_tm_median"] = np.nan
    ns["g5_tm_p75"] = np.nan
    ns["g10_tm_p75"] = np.nan
    ns["solve_status_5y"] = ""
    ns["solve_status_10y"] = ""
    ns["model_note"] = ""

    for i, r in ns.iterrows():
        model = r["model"]
        if model == "Keine Daten":
            ns.at[i, "model_note"] = r.get("notes", "") or "Keine handelbaren Finanzdaten"
            continue
        if model == "FCFF/EV":
            base_v, target, rate = r["base_fcff_report_m"], r["ev_report_m"], r["wacc"]
            if not np.isfinite(rate) or rate <= TG or not np.isfinite(target) or target <= 0 or not np.isfinite(base_v):
                ns.at[i, "model_note"] = "Kein WACC/EV"
                continue
            for h in (5, 10):
                g, st = robust_solve(lambda x, h=h, base_v=base_v, target=target, rate=rate:
                                     base_v * pv_factor(x, rate, h, TG) - target)
                ns.at[i, f"g_{h}y"], ns.at[i, f"solve_status_{h}y"] = g, st
            ns.at[i, "model_note"] = f"FCFF/EV, WACC {rate:.2%}"
        elif model == "Target-Margin FCFF/EV":
            rev, m0, mt, rate = r["base_revenue_report_m"], r["fcf_margin_base"], r["target_margin"], r["wacc"]
            target = r["ev_report_m"]
            if not np.isfinite(rate) or rate <= TG or not np.isfinite(target) or target <= 0 or not np.isfinite(rev):
                ns.at[i, "model_note"] = "Kein WACC/EV"
                continue
            for h in (5, 10):
                g, st = robust_solve(lambda x, h=h, rev=rev, m0=m0, mt=mt, wacc=rate:
                                     target_margin_pv(x, rev, m0, mt, wacc, h, TG) - target)
                ns.at[i, f"g_{h}y"], ns.at[i, f"solve_status_{h}y"] = g, st
                for colg, colm in [("g5_tm_median" if h == 5 else "g10_tm_median", "target_margin_median"),
                                   ("g5_tm_p75" if h == 5 else "g10_tm_p75", "target_margin_p75")]:
                    mt2 = r[colm]
                    g2, _ = robust_solve(lambda x, h=h, rev=rev, m0=m0, mt=mt2, wacc=rate:
                                         target_margin_pv(x, rev, m0, mt2, wacc, h, TG) - target)
                    ns.at[i, colg] = g2
            ns.at[i, "model_note"] = f"Zielmarge {mt:.2%} (Sektor-Ø positive FCFF-Marge); WACC {rate:.2%}"
        elif model in ("FCFE/Ke (Financials)", "FCFE/Ke (negativer EV)"):
            base_v, target, rate = r["base_fcfe_report_m"], r["market_cap_report_m"], r["ke"]
            if not np.isfinite(base_v) or base_v <= 0 or not np.isfinite(rate) or rate <= TG or not np.isfinite(target):
                ns.at[i, "model_note"] = "Kein FCFE/Ke"
                continue
            for h in (5, 10):
                g, st = robust_solve(lambda x, h=h, base_v=base_v, target=target, rate=rate:
                                     base_v * pv_factor(x, rate, h, TG) - target)
                ns.at[i, f"g_{h}y"], ns.at[i, f"solve_status_{h}y"] = g, st
            ev_note = "; EV <= 0, daher Eigenkapitalmodell" if model == "FCFE/Ke (negativer EV)" else ""
            ns.at[i, "model_note"] = f"FCFE/Ke {rate:.2%}; FCFE-Marge {r['fcfe_margin_base']:.2%}{ev_note}"
        elif model == "Nettoertrag/Ke (Financials)":
            base_v, target, rate = r["net_income_ttm_report_m"], r["market_cap_report_m"], r["ke"]
            if not np.isfinite(base_v) or base_v <= 0 or not np.isfinite(rate) or rate <= TG or not np.isfinite(target):
                ns.at[i, "model_note"] = "Kein Nettoertrag/Ke"
                continue
            for h in (5, 10):
                g, st = robust_solve(lambda x, h=h, base_v=base_v, target=target, rate=rate:
                                     base_v * pv_factor(x, rate, h, TG) - target)
                ns.at[i, f"g_{h}y"], ns.at[i, f"solve_status_{h}y"] = g, st
            ns.at[i, "model_note"] = (f"Nettoertrag/Ke {rate:.2%}: keine nutzbaren Dividenden/Cashflows; "
                                      f"Nettogewinn TTM als Eigenkapital-Cashflow")
        else:  # Shareholder Yield/DDM
            base_v, target, rate = r["payout_base_report_m"], r["market_cap_report_m"], r["ke"]
            if not np.isfinite(base_v) or base_v <= 0 or not np.isfinite(rate) or rate <= TG or not np.isfinite(target):
                ns.at[i, "model_note"] = "Keine positive Aktionärsrendite"
                continue
            for h in (5, 10):
                g, st = robust_solve(lambda x, h=h, base_v=base_v, target=target, rate=rate:
                                     base_v * pv_factor(x, rate, h, TG) - target)
                ns.at[i, f"g_{h}y"], ns.at[i, f"solve_status_{h}y"] = g, st
            fb = " (Payout geschätzt: Sektor-Median-Rendite × Nettogewinn)" if bool(r.get("payout_fallback")) else ""
            ns.at[i, "model_note"] = (f"Aktionärsrendite/DDM: Dividenden + Netto-Buybacks, "
                                      f"Ke {rate:.2%}, Yield {base_v / target:.2%}{fb}")

    # In Gesamttabelle einsetzen
    for col in ["g_5y", "g_10y", "target_margin", "target_margin_median", "target_margin_p75",
                "g5_tm_median", "g10_tm_median", "g5_tm_p75", "g10_tm_p75",
                "solve_status_5y", "solve_status_10y", "model", "model_note"]:
        df.loc[ns_mask, col] = ns[col].values
    # Implied-Spalten für Nicht-S&P aus g_5y/g_10y
    df.loc[ns_mask, "implied_5y"] = ns["g_5y"].values
    df.loc[ns_mask, "implied_10y"] = ns["g_10y"].values
    df["implied_5y"] = pd.to_numeric(df["implied_5y"], errors="coerce")
    df["implied_10y"] = pd.to_numeric(df["implied_10y"], errors="coerce")
    df["forecast_5y"] = pd.to_numeric(df["forecast_5y"], errors="coerce")
    df["forecast_10y"] = pd.to_numeric(df["forecast_10y"], errors="coerce")
    df["forecast_open_5y"] = pd.to_numeric(df["forecast_open_5y"], errors="coerce")
    df["forecast_open_10y"] = pd.to_numeric(df["forecast_open_10y"], errors="coerce")
    for c in ["forecast_sector_5y", "forecast_sector_10y", "forecast_sector_open_5y", "forecast_sector_open_10y",
              "ai_w_consumer_pce", "ai_w_b2b_tech", "ai_w_industrials_gfcf", "ai_w_other",
              "ai_bridge_w_cons", "ai_bridge_w_gfcf", "ai_bridge_w_domestic", "ai_primary_weight", "ai_confidence"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["sector_basket_old"] = df["sector"].map(sector_basket)
    bridge_w = df[["ai_bridge_w_cons", "ai_bridge_w_gfcf", "ai_bridge_w_domestic"]].copy()
    bridge_labels = np.array(["cons", "gfcf", "domestic"], dtype=object)
    df["ai_bridge_primary"] = np.where(
        bridge_w.notna().all(axis=1),
        bridge_labels[np.argmax(bridge_w.to_numpy(dtype=float), axis=1)],
        "",
    )
    ns_ai_mask = (~df["is_sp500"]) & bridge_w.notna().all(axis=1)
    ai_changed_mask = ns_ai_mask & (df["ai_bridge_primary"] != df["sector_basket_old"])

    df["delta_5y"] = df["implied_5y"] - df["forecast_5y"]
    df["delta_10y"] = df["implied_10y"] - df["forecast_10y"]
    # Beiträge in Prozentpunkten des Index (Gewicht in % × Delta in Dezimal)
    df["contribution_5y_pp"] = df["weight_pct"] * df["delta_5y"]
    df["contribution_10y_pp"] = df["weight_pct"] * df["delta_10y"]

    # Falls S&P alpha/hist fehlt, Spalten anlegen
    for c in ["hist_alpha_vs_bridge_5y", "hist_alpha_vs_bridge_10y"]:
        if c not in df.columns:
            df[c] = np.nan
    df["hist_alpha_combined_5y"] = np.where(df["is_sp500"], df["alpha_sp500"], df["hist_alpha_vs_bridge_5y"])
    df["hist_alpha_combined_10y"] = np.where(df["is_sp500"], df["alpha_sp500"], df["hist_alpha_vs_bridge_10y"])

    solved5 = df["implied_5y"].notna() & df["forecast_5y"].notna()
    solved10 = df["implied_10y"].notna() & df["forecast_10y"].notna()
    w_all = df["weight_pct"].sum()
    w_solved5 = df.loc[solved5, "weight_pct"].sum()
    w_solved10 = df.loc[solved10, "weight_pct"].sum()

    def wavg(col, mask):
        sub = df.loc[mask]
        return weighted_avg(pd.to_numeric(sub[col], errors="coerce"), sub["weight_pct"])

    imp5 = wavg("implied_5y", solved5)
    fc5 = wavg("forecast_5y", solved5)
    imp10 = wavg("implied_10y", solved10)
    fc10 = wavg("forecast_10y", solved10)
    gap5 = imp5 - fc5
    gap10 = imp10 - fc10
    total_contrib5 = float(df.loc[solved5, "contribution_5y_pp"].sum())
    total_contrib10 = float(df.loc[solved10, "contribution_10y_pp"].sum())

    # ---------- Regionen ----------
    region_rows = []
    for reg in ["USA", "Ex-USA"]:
        m = df["region"].eq(reg)
        s5 = m & solved5
        s10 = m & solved10
        rw = float(df.loc[m, "weight_pct"].sum())
        rw5 = float(df.loc[s5, "weight_pct"].sum())
        rw10 = float(df.loc[s10, "weight_pct"].sum())
        c5 = float(df.loc[s5, "contribution_5y_pp"].sum())
        c10 = float(df.loc[s10, "contribution_10y_pp"].sum())
        region_rows.append({
            "region": reg,
            "n_titles": int(m.sum()),
            "n_solved_5y": int(s5.sum()),
            "n_solved_10y": int(s10.sum()),
            "weight_pct": rw,
            "weight_solved_5y_pct": rw5,
            "weight_solved_10y_pct": rw10,
            "weight_share_solved_5y_pct": rw5 / w_solved5 * 100 if w_solved5 > 0 else np.nan,
            "weight_share_solved_10y_pct": rw10 / w_solved10 * 100 if w_solved10 > 0 else np.nan,
            "implied_5y": wavg("implied_5y", s5),
            "forecast_5y": wavg("forecast_5y", s5),
            "delta_5y": wavg("delta_5y", s5),
            "implied_10y": wavg("implied_10y", s10),
            "forecast_10y": wavg("forecast_10y", s10),
            "delta_10y": wavg("delta_10y", s10),
            "contribution_5y_pp": c5,
            "contribution_10y_pp": c10,
            "share_of_total_gap_5y_pct": c5 / total_contrib5 * 100 if abs(total_contrib5) > 1e-12 else np.nan,
            "share_of_total_gap_10y_pct": c10 / total_contrib10 * 100 if abs(total_contrib10) > 1e-12 else np.nan,
        })
    regions = pd.DataFrame(region_rows)

    # ---------- Top-10 / Top-N Attribution ----------
    def top_table(h: int, n: int = 10, basis: str = "abs_contribution") -> pd.DataFrame:
        sol = solved5 if h == 5 else solved10
        sub = df.loc[sol].copy()
        col_delta = f"delta_{h}y"
        col_contrib = f"contribution_{h}y_pp"
        if basis == "abs_contribution":
            sub["_sort"] = sub[col_contrib].abs()
        else:
            sub["_sort"] = sub["weight_pct"]
        sub = sub.sort_values("_sort", ascending=False).head(n).reset_index(drop=True)
        total_c = total_contrib5 if h == 5 else total_contrib10
        sub["rank"] = np.arange(1, len(sub) + 1)
        sub["ranking_basis"] = f"{basis}_{h}y"
        sub["horizon_years"] = h
        sub["share_of_total_gap_pct"] = sub[col_contrib] / total_c * 100 if abs(total_c) > 1e-12 else np.nan
        sub["cumulative_share_pct"] = sub["share_of_total_gap_pct"].cumsum()
        return sub[["ranking_basis", "horizon_years", "rank", "symbol", "name", "sector",
                    "region", "country_iso3", "is_sp500", "weight_pct", f"implied_{h}y",
                    f"forecast_{h}y", col_delta, col_contrib, "share_of_total_gap_pct",
                    "cumulative_share_pct"]].rename(columns={
                        f"implied_{h}y": "implied", f"forecast_{h}y": "forecast",
                        col_delta: "delta", col_contrib: "contribution_pp"})

    top_parts = [top_table(5, 10, "abs_contribution"),
                 top_table(10, 10, "abs_contribution"),
                 top_table(5, 10, "msci_weight"),
                 top_table(10, 10, "msci_weight")]
    top_all = pd.concat(top_parts, ignore_index=True)

    # Top-10 US-Mega-Caps nach MSCI-Gewicht
    us = df[df["region"].eq("USA") & df["weight_pct"].gt(0)].sort_values("weight_pct", ascending=False)
    top10_us = us.head(10)
    us_top10_contrib5 = float(top10_us.loc[top10_us.index.intersection(df.index[solved5]), "contribution_5y_pp"].sum())
    us_top10_contrib10 = float(top10_us.loc[top10_us.index.intersection(df.index[solved10]), "contribution_10y_pp"].sum())
    us_top10_share5 = us_top10_contrib5 / total_contrib5 * 100 if abs(total_contrib5) > 1e-12 else np.nan
    us_top10_share10 = us_top10_contrib10 / total_contrib10 * 100 if abs(total_contrib10) > 1e-12 else np.nan

    # Top-10 nach Beitrag (Benchmark)
    top10_contrib10 = df.loc[solved10].sort_values("contribution_10y_pp", ascending=False).head(10)
    top10_contrib5 = df.loc[solved5].sort_values("contribution_5y_pp", ascending=False).head(10)
    share_top10_c5 = float(top10_contrib5["contribution_5y_pp"].sum()) / total_contrib5 * 100 if abs(total_contrib5) > 1e-12 else np.nan
    share_top10_c10 = float(top10_contrib10["contribution_10y_pp"].sum()) / total_contrib10 * 100 if abs(total_contrib10) > 1e-12 else np.nan

    # ---------- Länder / Sektoren / Modellmix ----------
    def group_table(group_col):
        out = []
        for g, sub in df.groupby(group_col, dropna=False):
            s5 = sub["implied_5y"].notna() & sub["forecast_5y"].notna()
            s10 = sub["implied_10y"].notna() & sub["forecast_10y"].notna()
            w = float(sub["weight_pct"].sum())
            w5 = float(sub.loc[s5, "weight_pct"].sum())
            w10 = float(sub.loc[s10, "weight_pct"].sum())
            out.append({
                group_col: g,
                "n": int(len(sub)),
                "n_solved_5y": int(s5.sum()),
                "n_solved_10y": int(s10.sum()),
                "weight_pct": w,
                "weight_solved_5y_pct": w5,
                "weight_solved_10y_pct": w10,
                "implied_5y": weighted_avg(sub.loc[s5, "implied_5y"], sub.loc[s5, "weight_pct"]),
                "forecast_5y": weighted_avg(sub.loc[s5, "forecast_5y"], sub.loc[s5, "weight_pct"]),
                "delta_5y": weighted_avg(sub.loc[s5, "delta_5y"], sub.loc[s5, "weight_pct"]),
                "contribution_5y_pp": float(sub.loc[s5, "contribution_5y_pp"].sum()),
                "implied_10y": weighted_avg(sub.loc[s10, "implied_10y"], sub.loc[s10, "weight_pct"]),
                "forecast_10y": weighted_avg(sub.loc[s10, "forecast_10y"], sub.loc[s10, "weight_pct"]),
                "delta_10y": weighted_avg(sub.loc[s10, "delta_10y"], sub.loc[s10, "weight_pct"]),
                "contribution_10y_pp": float(sub.loc[s10, "contribution_10y_pp"].sum()),
            })
        res = pd.DataFrame(out).sort_values("weight_pct", ascending=False)
        return res

    countries = group_table("country_iso3")
    sectors = group_table("sector")
    model_mix = group_table("model")
    ai_attribution = group_table("ai_primary_macro")

    sector_fc5 = wavg("forecast_sector_5y", solved5)
    sector_fc10 = wavg("forecast_sector_10y", solved10)
    sector_gap5 = imp5 - sector_fc5
    sector_gap10 = imp10 - sector_fc10

    # Sensitivität Open-Economy
    df["delta_open_5y"] = df["implied_5y"] - df["forecast_open_5y"]
    df["delta_open_10y"] = df["implied_10y"] - df["forecast_open_10y"]
    open5 = wavg("forecast_open_5y", solved5)
    open10 = wavg("forecast_open_10y", solved10)
    gap_open5 = imp5 - open5
    gap_open10 = imp10 - open10

    # ---------- Summary ----------
    summary_rows = []

    def add(metric, value, unit="", note=""):
        summary_rows.append({"metric": metric, "value": value, "unit": unit, "note": note})

    add("n_positions", len(df), "count", "MSCI-World-Aktienpositionen laut XLS (17.12.2026)")
    add("n_solved_5y", int(solved5.sum()), "count", "Titel mit Implied und Prognose (5J)")
    add("n_solved_10y", int(solved10.sum()), "count", "Titel mit Implied und Prognose (10J)")
    add("weight_solved_5y_pct", w_solved5, "%", "Abdeckung nach MSCI-Gewicht (normalisiert auf 100 % Aktien)")
    add("weight_solved_10y_pct", w_solved10, "%", "Abdeckung nach MSCI-Gewicht")
    add("index_implied_5y", imp5, "%", "Gewichteter Implied-CAGR über gelöste Titel")
    add("index_forecast_5y", fc5, "%", "Gewichtete Prognose über gelöste Titel")
    add("index_gap_5y_pp", gap5 * 100, "pp", "Implied minus Prognose (5J)")
    add("index_implied_10y", imp10, "%", "Gewichteter Implied-CAGR über gelöste Titel")
    add("index_forecast_10y", fc10, "%", "Gewichtete Prognose über gelöste Titel")
    add("index_gap_10y_pp", gap10 * 100, "pp", "Implied minus Prognose (10J)")
    add("index_forecast_open_5y", open5, "%", "Open-Economy-Variante (Exportgewicht/Welt-BIP)")
    add("index_forecast_open_10y", open10, "%", "Open-Economy-Variante")
    add("index_gap_open_5y_pp", gap_open5 * 100, "pp", "Implied minus Open-Economy-Prognose (5J)")
    add("index_gap_open_10y_pp", gap_open10 * 100, "pp", "Implied minus Open-Economy-Prognose (10J)")
    add("index_forecast_sector_5y", sector_fc5, "%", "Vergleich: alte GICS-Sektor-Körbe (Nicht-S&P), S&P unverändert")
    add("index_forecast_sector_10y", sector_fc10, "%", "Vergleich: alte GICS-Sektor-Körbe (Nicht-S&P), S&P unverändert")
    add("index_gap_sector_5y_pp", sector_gap5 * 100, "pp", "Implied minus Sektor-Korb-Prognose (5J)")
    add("index_gap_sector_10y_pp", sector_gap10 * 100, "pp", "Implied minus Sektor-Korb-Prognose (10J)")
    add("n_nonsp_ai_changed_bridge", int(ai_changed_mask.sum()), "count", "Nicht-S&P-Titel, deren primärer AI-Brücken-Korb vom alten GICS-Korb abweicht")
    add("weight_nonsp_ai_changed_bridge_pct", float(df.loc[ai_changed_mask, "weight_pct"].sum()), "%", "MSCI-Gewicht der geänderten Nicht-S&P-Titel")
    for k_ai, v_ai in df["ai_method"].value_counts().items():
        add(f"ai_method_{k_ai}_n", int(v_ai), "count", "AI-Klassifikationsmethode")
    add("sum_contributions_5y_pp", total_contrib5, "pp", "Summe Gewicht×Delta (Basis 100 % MSCI-World-Aktien)")
    add("sum_contributions_10y_pp", total_contrib10, "pp", "Summe Gewicht×Delta")
    add("n_sp500_titles", int(df["is_sp500"].sum()), "count", "S&P-500-Reuse")
    add("weight_sp500_pct", float(df.loc[df["is_sp500"], "weight_pct"].sum()), "%", "MSCI-Gewicht der S&P-500-Titel")
    add("n_nonsp_titles", int((~df["is_sp500"]).sum()), "count", "Hybridmodell Ex-US/Nicht-S&P")
    add("weight_nonsp_pct", float(df.loc[~df["is_sp500"], "weight_pct"].sum()), "%", "MSCI-Gewicht der Nicht-S&P-Titel")
    add("region_usa_implied_5y", float(regions.loc[regions.region == "USA", "implied_5y"].iloc[0]), "%", "")
    add("region_usa_forecast_5y", float(regions.loc[regions.region == "USA", "forecast_5y"].iloc[0]), "%", "")
    add("region_usa_gap_5y_pp", float(regions.loc[regions.region == "USA", "delta_5y"].iloc[0]) * 100, "pp", "")
    add("region_usa_gap_10y_pp", float(regions.loc[regions.region == "USA", "delta_10y"].iloc[0]) * 100, "pp", "")
    add("region_exusa_implied_5y", float(regions.loc[regions.region == "Ex-USA", "implied_5y"].iloc[0]), "%", "")
    add("region_exusa_forecast_5y", float(regions.loc[regions.region == "Ex-USA", "forecast_5y"].iloc[0]), "%", "")
    add("region_exusa_gap_5y_pp", float(regions.loc[regions.region == "Ex-USA", "delta_5y"].iloc[0]) * 100, "pp", "")
    add("region_exusa_gap_10y_pp", float(regions.loc[regions.region == "Ex-USA", "delta_10y"].iloc[0]) * 100, "pp", "")
    add("region_usa_gap_share_5y_pct", float(regions.loc[regions.region == "USA", "share_of_total_gap_5y_pct"].iloc[0]), "%", "Anteil an Summe Beitrag")
    add("region_usa_gap_share_10y_pct", float(regions.loc[regions.region == "USA", "share_of_total_gap_10y_pct"].iloc[0]), "%", "Anteil an Summe Beitrag")
    add("region_exusa_gap_share_5y_pct", float(regions.loc[regions.region == "Ex-USA", "share_of_total_gap_5y_pct"].iloc[0]), "%", "Anteil an Summe Beitrag")
    add("region_exusa_gap_share_10y_pct", float(regions.loc[regions.region == "Ex-USA", "share_of_total_gap_10y_pct"].iloc[0]), "%", "Anteil an Summe Beitrag")
    add("top10_us_megacap_weight_share_pct", float(top10_us["weight_pct"].sum()), "%", "MSCI-Gewicht der 10 größten US-Titel")
    add("top10_us_megacap_contribution_5y_pp", us_top10_contrib5, "pp", "Beitrag der 10 größten US-Titel zum Gap (5J)")
    add("top10_us_megacap_contribution_10y_pp", us_top10_contrib10, "pp", "Beitrag der 10 größten US-Titel zum Gap (10J)")
    add("top10_us_megacap_gap_share_5y_pct", us_top10_share5, "%", "Prüfgröße >= 50 %?")
    add("top10_us_megacap_gap_share_10y_pct", us_top10_share10, "%", "Prüfgröße >= 50 %?")
    add("top10_by_contribution_share_5y_pct", share_top10_c5, "%", "Top-10 nach absolutem 5J-Beitrag")
    add("top10_by_contribution_share_10y_pct", share_top10_c10, "%", "Top-10 nach absolutem 10J-Beitrag")
    add("top10_us_megacap_ge_50pct_flag_5y", bool(us_top10_share5 >= 50.0), "bool", "Top-10-US-Mega-Caps erklären >=50% des Gaps (5J)")
    add("top10_us_megacap_ge_50pct_flag_10y", bool(us_top10_share10 >= 50.0), "bool", "Top-10-US-Mega-Caps erklären >=50% des Gaps (10J)")
    add("terminal_growth", TG, "%", "Perpetuity Growth, Mid-Year-Discounting")
    add("erp", ERP, "%", "Annahme")
    add("beta", BETA, "x", "Annahme")
    summary = pd.DataFrame(summary_rows)

    # Modellmix-Zeilen in Summary
    for r in model_mix.itertuples(index=False):
        add(f"model_{r.model}_n", r.n, "count", "")
        add(f"model_{r.model}_weight_pct", r.weight_pct, "%", "")
        add(f"model_{r.model}_implied_10y", r.implied_10y, "%", "")
        add(f"model_{r.model}_delta_10y_pp", r.delta_10y * 100 if np.isfinite(r.delta_10y) else np.nan, "pp", "")
    summary = pd.DataFrame(summary_rows)

    # ---------- CSV-Ausgaben ----------
    df = df.sort_values("weight_pct", ascending=False).reset_index(drop=True)
    company_cols = [
        "xls_ticker", "symbol", "sp500_ticker", "name", "sector_de", "sector",
        "country_iso3", "country_name", "region", "is_sp500", "source_model",
        "weight_pct", "mv_usd", "market_ccy", "reporting_ccy", "quote_price",
        "market_cap_market_ccy_m", "market_cap_usd_m", "market_cap_report_m",
        "ev_usd_m", "ev_report_m", "analysis_status", "model", "model_note",
        "base_period_type", "latest_fin_date", "n_quarters", "n_annuals",
        "base_revenue_report_m", "net_income_ttm_report_m", "ebit_margin", "tax_rate",
        "dna_pct", "capex_pct", "nwc_pct", "fcf_margin_base", "fcfe_margin_base",
        "base_fcff_report_m", "base_fcfe_report_m", "target_margin", "target_margin_median",
        "target_margin_p75", "payout_base_report_m", "payout_latest_report_m",
        "payout_windows", "payout_yield", "net_debt_report_m", "rf", "ke", "kd", "wacc",
        "implied_5y", "implied_10y", "g_5y", "g_10y", "solve_status_5y", "solve_status_10y",
        "g5_tm_median", "g10_tm_median", "g5_tm_p75", "g10_tm_p75",
        "forecast_5y", "forecast_10y", "forecast_open_5y", "forecast_open_10y",
        "forecast_sector_5y", "forecast_sector_10y", "forecast_sector_open_5y", "forecast_sector_open_10y",
        "ai_method", "ai_choice", "ai_primary_macro", "ai_primary_weight", "ai_confidence",
        "ai_geo_fallback_share", "ai_w_consumer_pce", "ai_w_b2b_tech", "ai_w_industrials_gfcf", "ai_w_other",
        "ai_bridge_w_cons", "ai_bridge_w_gfcf", "ai_bridge_w_domestic", "ai_bridge_primary", "sector_basket_old",
        "forecast_source", "forecast_basket", "forecast_country", "forecast_ccy",
        "delta_5y", "delta_10y", "contribution_5y_pp", "contribution_10y_pp",
        "hist_rev_cagr_5y", "hist_rev_cagr_10y", "hist_revenue_latest",
        "hist_rev_yoy_sp500", "alpha_sp500", "hist_alpha_vs_bridge_5y",
        "hist_alpha_vs_bridge_10y", "hist_alpha_combined_5y", "hist_alpha_combined_10y",
        "exchange", "notes",
    ]
    for c in company_cols:
        if c not in df.columns:
            df[c] = np.nan
    df[company_cols].to_csv(OUT_DIR / "msci_world_reverse_dcf_company.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(OUT_DIR / "msci_world_reverse_dcf_summary.csv", index=False, encoding="utf-8-sig")
    regions.to_csv(OUT_DIR / "msci_world_region_attribution.csv", index=False, encoding="utf-8-sig")
    top_all.to_csv(OUT_DIR / "msci_world_top10_attribution.csv", index=False, encoding="utf-8-sig")
    countries.to_csv(OUT_DIR / "msci_world_country_attribution.csv", index=False, encoding="utf-8-sig")
    sectors.to_csv(OUT_DIR / "msci_world_sector_attribution.csv", index=False, encoding="utf-8-sig")
    model_mix.to_csv(OUT_DIR / "msci_world_model_mix.csv", index=False, encoding="utf-8-sig")
    ai_attribution.to_csv(OUT_DIR / "msci_world_ai_macro_attribution.csv", index=False, encoding="utf-8-sig")
    top10_us[["symbol", "name", "sector", "country_iso3", "weight_pct", "implied_5y", "forecast_5y",
              "delta_5y", "contribution_5y_pp", "implied_10y", "forecast_10y", "delta_10y",
              "contribution_10y_pp"]].to_csv(
        OUT_DIR / "msci_world_top10_us_megacaps.csv", index=False, encoding="utf-8-sig")

    # JSON-Kompaktbericht
    report = {
        "generated_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "n_positions": int(len(df)),
        "n_solved_5y": int(solved5.sum()), "n_solved_10y": int(solved10.sum()),
        "weight_solved_5y_pct": float(w_solved5), "weight_solved_10y_pct": float(w_solved10),
        "index_implied_5y": float(imp5), "index_forecast_5y": float(fc5), "index_gap_5y_pp": float(gap5 * 100),
        "index_implied_10y": float(imp10), "index_forecast_10y": float(fc10), "index_gap_10y_pp": float(gap10 * 100),
        "index_forecast_open_5y": float(open5), "index_forecast_open_10y": float(open10),
        "index_gap_open_5y_pp": float(gap_open5 * 100), "index_gap_open_10y_pp": float(gap_open10 * 100),
        "index_forecast_sector_5y": float(sector_fc5), "index_forecast_sector_10y": float(sector_fc10),
        "index_gap_sector_5y_pp": float(sector_gap5 * 100), "index_gap_sector_10y_pp": float(sector_gap10 * 100),
        "ai_methods": {str(k): int(v) for k, v in df["ai_method"].value_counts().items()},
        "n_nonsp_ai_changed_bridge": int(ai_changed_mask.sum()),
        "weight_nonsp_ai_changed_bridge_pct": float(df.loc[ai_changed_mask, "weight_pct"].sum()),
        "ai_macro_attribution": ai_attribution.to_dict("records"),
        "sum_contributions_5y_pp": total_contrib5, "sum_contributions_10y_pp": total_contrib10,
        "regions": regions.to_dict("records"),
        "top10_us_megacaps": {
            "weight_share_pct": float(top10_us["weight_pct"].sum()),
            "contribution_5y_pp": us_top10_contrib5, "contribution_10y_pp": us_top10_contrib10,
            "gap_share_5y_pct": us_top10_share5, "gap_share_10y_pct": us_top10_share10,
            "flag_ge_50pct_5y": bool(us_top10_share5 >= 50.0),
            "flag_ge_50pct_10y": bool(us_top10_share10 >= 50.0),
            "names": top10_us["name"].tolist(),
            "symbols": top10_us["symbol"].tolist(),
        },
        "top10_by_contribution": {
            "share_5y_pct": share_top10_c5, "share_10y_pct": share_top10_c10,
            "top5_5y": top10_contrib5[["symbol", "name", "contribution_5y_pp", "delta_5y"]].head(5).to_dict("records"),
            "top10_10y": top10_contrib10[["symbol", "name", "contribution_10y_pp", "delta_10y"]].to_dict("records"),
        },
        "model_mix": model_mix.to_dict("records"),
        "coverage_by_region": regions[["region", "weight_pct", "weight_solved_5y_pct", "weight_solved_10y_pct"]].to_dict("records"),
        "n_sp500": int(df["is_sp500"].sum()),
        "weight_sp500_pct": float(df.loc[df["is_sp500"], "weight_pct"].sum()),
        "n_nonsp": int((~df["is_sp500"]).sum()),
        "weight_nonsp_pct": float(df.loc[~df["is_sp500"], "weight_pct"].sum()),
    }
    (OUT_DIR / "msci_world_reverse_dcf_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- Doku ----------
    def pct(v, dec=1):
        return f"{v * 100:.{dec}f} %" if np.isfinite(v) else "n/a"

    def pp(v, dec=1):
        return f"{v:+.{dec}f} pp" if np.isfinite(v) else "n/a"

    ns_ai = df.loc[(~df["is_sp500"]) & df["ai_w_consumer_pce"].notna()].copy()
    mixed_ai = ns_ai[ns_ai["ai_primary_weight"] < 0.8].sort_values("weight_pct", ascending=False).head(10)
    top_ns_ai = ns_ai.sort_values("weight_pct", ascending=False).head(12)
    ai_method_txt = ", ".join(f"{k}: {int(v)}" for k, v in df["ai_method"].value_counts().items())

    lines = []
    lines += [
        "# MSCI World — Reverse DCF, Makro-Brücke und 2-Wege-Attribution",
        "",
        "**Stand:** 19.12.2026 · **Datenbasis:** iShares Core MSCI World UCITS ETF, Positionen per 17.12.2026 (1.213 Aktien) · **Keine Anlageberatung.**",
        "",
        "## 1. Kurzüberblick",
        "",
        f"- **Universum:** 1.213 Aktienpositionen; XLS-Aktiengewicht 99,65 % (Cash/Derivate 0,30 %). Die Gewichte wurden über alle Aktien auf 100 % normalisiert (Marktwertbasiert).",
        f"- **S&P 500 (US, Reuse):** 436 USD-Linien mit {df.loc[df['is_sp500'], 'weight_pct'].sum():.2f} % MSCI-Gewicht; Implieds aus dem bestehenden S&P-500-Hybridmodell, Prognose aus dem S&P-500-Multi-Faktor-Modell (5-%-Hauptszenario, PCE/IP/GFCF).",
        f"- **Hybridmodell Ex-US/Nicht-S&P:** 777 Titel mit {df.loc[~df['is_sp500'], 'weight_pct'].sum():.2f} % Gewicht; Perplexity-XLSX-Historien (annual + quarterly, ohne Cookie und ohne US-spezifisches `useV3`), Modell wie Asien/S&P-Hybrid in Berichtswährung.",
        f"- **AI-Business-Mix:** alle 1.213 Titel klassifiziert ({ai_method_txt}); 436 S&P-Titel mit vorhandenen Segmentgewichten wiederverwendet, 777 Nicht-S&P-Titel per Decisions-API auf Unternehmensebene. Bei {int(ai_changed_mask.sum())} Nicht-S&P-Titeln ({float(df.loc[ai_changed_mask, 'weight_pct'].sum()):.2f} % Gewicht) weicht der primäre AI-Brücken-Korb vom alten GICS-Sektor-Korb ab.",
        f"- **Abdeckung:** {int(solved5.sum())}/{len(df)} Titel bzw. {w_solved5:.2f} % Gewicht (5J); {int(solved10.sum())}/{len(df)} Titel bzw. {w_solved10:.2f} % Gewicht (10J).",
        f"- **Index-Implied vs. Prognose:** 5J {pct(imp5)} vs. {pct(fc5)} → **{pp(gap5*100)}**; 10J {pct(imp10)} vs. {pct(fc10)} → **{pp(gap10*100)}**.",
        f"- **Regionen:** USA {pp(float(regions.loc[regions.region=='USA','delta_5y'].iloc[0])*100)} (5J) / {pp(float(regions.loc[regions.region=='USA','delta_10y'].iloc[0])*100)} (10J); Ex-USA {pp(float(regions.loc[regions.region=='Ex-USA','delta_5y'].iloc[0])*100)} / {pp(float(regions.loc[regions.region=='Ex-USA','delta_10y'].iloc[0])*100)}.",
        f"- **Top-10 US-Mega-Caps (größte MSCI-Gewichte):** {us_top10_share5:.1f} % des Gaps (5J), {us_top10_share10:.1f} % (10J) → Prüfgröße ≥ 50 %: **{'ja' if us_top10_share5 >= 50 else 'nein'} (5J) / {'ja' if us_top10_share10 >= 50 else 'nein'} (10J)**.",
        "",
        "## 2. Methodik",
        "",
        "### 2.1 Reverse-DCF-Hybridmodell (Nicht-S&P)",
        "",
        "- **Daten:** Perplexity-Finance-XLSX (`annual` und `quarter`, lange Historie) je Symbol; Berichtswährung laut Perplexity-Financials. Der XLSX-Header „In Millions of Dollars“ ist generisch – die Werte stehen in der Berichtswährung.",
        "- **Modelle:** Nicht-Financials mit positiver FCFF-Marge: FCFF/EV; negative FCFF-Marge: Target-Margin-FCFF/EV (Marge rampt auf Sektor-Durchschnitt positiver FCFF-Margen); Financials mit positiver FCFE-Marge: FCFE/Ke; Financials ohne positive FCFE: Aktionärsrendite/DDM (Dividenden + Netto-Buybacks), Fallback Sektor-Payoutrendite × Nettogewinn, sonst Nettogewinn/Ke.",
        "- **Horizont/Diskontierung:** 5 und 10 Jahre explizit, danach Terminal Growth 2,5 %, Mid-Year-Discounting.",
        "- **Diskontsatz:** Ke = rf(Berichtswährung) + 1,0 × ERP 6,0 %; WACC = E/V × Ke + D/V × Kd × (1−t); Kd = Zinsaufwand TTM / Debt (Cap 35 %), Fallback rf + 1,5 %. rf = 10J-Staatsanleihen der Berichtswährung (16.–18.12.2026).",
        "- **Datenbereinigung:** FCFF-/FCFE-Margen auf [−300 %, +100 %] begrenzt; TTM aus den letzten vier Quartalen (bei Halbjahresberichterstattung zwei Halbjahre, bei Annual-Fallback letztes Geschäftsjahr); Margen über die letzten bis zu 5 Jahre gemittelt.",
        "- **Marktkapitalisierung/EV:** aktueller Quote-Marktkapitalisierungswert (Perplexity, Hauptwährung) auf das XLS-Kursniveau skaliert, mit aktuellem FX (19.12.2026) in Berichtswährung umgerechnet; EV = Marktkapitalisierung + Debt − Cash. Alle Modellgrößen in Mio. Berichtswährung.",
        "- **Fallback:** Annual-only-Titel (z. B. Anthropic/ANT) werden mit dem letzten Geschäftsjahr als Basis gerechnet; nicht lösbare Titel bleiben mit Gewicht dokumentiert, gehen aber nicht in die gewichteten Implied-/Prognose-Mittel ein.",
        "",
        "### 2.2 S&P-500-Reuse (US)",
        "",
        "- 436 MSCI-Titel, die USD-Linien von S&P-500-Mitgliedern sind, übernehmen `g_5y`/`g_10y` aus `results/sp500/sp500_hybrid_index_company.csv` und `g_forecast` (5-%-Hauptszenario) aus `results/multifactor_macro/sp500_multifactor_macro_company.csv`.",
        "- Nicht als S&P-Mitglied gewertet werden lokale Nicht-USD-Linien mit gleichem Ticker (z. B. Roche `ROP` vs. Roper `ROP`, BAE `BA.` vs. Boeing `BA`) – diese laufen im Hybridmodell.",
        "",
        "### 2.3 Makro-Prognose Ex-US",
        "",
        "- **Quellen:** DBnomics/IMF IFS (`NCP_XDC`, `NFI_XDC`, `NGDP_XDC`) für Konsum, GFCF und lokales BIP 2014→2024 (10J) und 2019→2024 (5J); DBnomics/World Bank WDI (`NY.GDP.MKTP.CD` inkl. `WLD`) für USD-BIP und Welt-BIP 2013→2023/2018→2023; WDI `NE.EXP.GNFS.ZS` für Exporte/BIP (jeweils letzter verfügbarer Wert); FX von open.er-api.com (19.12.2026).",
        "- **AI-gesteuerte Korb-Gewichte (Nicht-S&P):** Die Brücken-Prognose je Titel ist ein gewichteter Mix aus drei Körben: Consumer PCE → privater Konsum; B2B Tech/IP + Industrials/GFCF → GFCF; Financials/RE/Util/HC → Konsum bei Financials und Health Care (wie bisher), sonst 60/40-Domestic-Bridge aus Konsum und GFCF. Die Gewichte kommen aus der AI-Klassifikation der Geschäftsmischung (Abschnitt 2.4); die alte reine GICS-Sektorzuordnung bleibt als Vergleichsgröße (`forecast_sector_*`) erhalten.",
        "- **Open-Economy-Sensitivität:** `(1−w) × Korb + w × Welt-BIP in lokaler Währung`, `w = min(Exporte/BIP, 100 %)`; Welt-BIP lokal = `(1+Welt-BIP USD) × (1+FX-Drift) − 1`.",
        "- **FX-Drift:** `FX-Drift = (1+lokales BIP-Wachstum)/(1+USD-BIP-Wachstum) − 1` (Lokalwährung pro USD). Bei Berichtswährung ≠ Marktwährung wird die lokale Brücke über den Cross-Drift in die Berichtswährung umgerechnet (z. B. USD-Berichte wie Shell/AstraZeneca: Faktor `1/(1+FX-Drift)`); bei gleicher Währung (z. B. EUR in NL/DE) keine Umrechnung.",
        "- **USA-Nicht-S&P:** nutzen dieselbe US-Länderbrücke (Konsum/GFCF 60/40) in USD; die S&P-500-Titel nutzen weiterhin das 3-Faktor-Modell.",
        "",
        "### 2.4 AI-Klassifikation der Geschäftsmischung",
        "",
        "- **S&P-500-Titel (436):** vorhandene segmentbasierte AI-Klassifikation aus `data/manifests/sp500_segment_macro_weights.csv` übernommen (389 mit `segments_api`, 47 mit GICS-Fallback). Die S&P-Prognose bleibt unverändert das 3-Faktor-Modell, das diese Segmentgewichte bereits nutzt.",
        "- **Nicht-S&P-Titel (777):** Die Perplexity-XLSX-Dateien der Ex-US-Titel enthalten keine `SEGMENTS`-Sheets. Daher wurden die 777 Unternehmen mit Name, iShares-GICS-Sektor, Perplexity-Sektor/Industrie und Land durch die OpenRouter Decisions API (`microsoft/microsoft-decision-1.1`) geschickt. Abgefragt wird eine Umsatzmischung über Consumer PCE, B2B Tech/IP, Industrials/GFCF und Financials/RE/Util/HC; die Wahrscheinlichkeiten dienen als weiche Mischgewichte. `GEOGRAPHIC_OR_GENERIC` wird per GICS-Fallbackvektor umverteilt.",
        "- **Ergebnis:** 777/777 Unternehmen per API klassifiziert, 0 Fehler; alle Gewichte summieren je Zeile exakt zu 1. API-Nutzung: 777 Aufrufe (12 parallele Worker), ca. 309.000 Input-Tokens, ca. 0,013 USD; Cache mit 777 Antworten. Details: `data/manifests/msci_world_segment_macro_detail.csv`, `msci_world_segment_macro_weights.csv`, `msci_world_segment_macro_api_cache.json`.",
        "- **Grenze:** Die Nicht-S&P-Klassifikation ist eine unternehmensbasierte AI-Schätzung der Geschäftsmischung, keine segmentgenaue Umsatzrechnung aus 10-K/Annual-Report-Segmenten. Mischunternehmen werden dadurch weich aufgeteilt, bleiben aber modellgeschätzt.",
        "",
        "## 3. Ergebnisse",
        "",
        "| Kennzahl | 5 Jahre | 10 Jahre |",
        "|---|---:|---:|",
        f"| Gewichtetes Implied-Wachstum | **{pct(imp5)}** | **{pct(imp10)}** |",
        f"| Gewichtete Prognose (Basis) | **{pct(fc5)}** | **{pct(fc10)}** |",
        f"| **Lücke Implied − Prognose** | **{pp(gap5*100)}** | **{pp(gap10*100)}** |",
        f"| Prognose Open Economy | {pct(open5)} | {pct(open10)} |",
        f"| Lücke vs. Open Economy | {pp(gap_open5*100)} | {pp(gap_open10*100)} |",
        f"| Summe Gewicht × Delta (pp, Basis 100 % Aktien) | {total_contrib5:+.2f} pp | {total_contrib10:+.2f} pp |",
        f"| Vergleich: Prognose mit alten GICS-Sektorkörben | {pct(sector_fc5)} | {pct(sector_fc10)} |",
        f"| Vergleich: Lücke mit alten GICS-Sektorkörben | {pp(sector_gap5*100)} | {pp(sector_gap10*100)} |",
        "",
        "### 3.1 Regionen (USA vs. Ex-USA)",
        "",
        "| Region | Titel | gelöst 5J/10J | Gewicht | Implied 5J | Prognose 5J | Delta 5J | Implied 10J | Prognose 10J | Delta 10J | Anteil Gap 5J | Anteil Gap 10J |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in regions.itertuples(index=False):
        lines.append(
            f"| {r.region} | {r.n_titles} | {r.n_solved_5y}/{r.n_solved_10y} | {r.weight_pct:.2f} % | {pct(r.implied_5y)} | {pct(r.forecast_5y)} | "
            f"{pp(r.delta_5y*100)} | {pct(r.implied_10y)} | {pct(r.forecast_10y)} | {pp(r.delta_10y*100)} | {r.share_of_total_gap_5y_pct:.1f} % | {r.share_of_total_gap_10y_pct:.1f} % |"
        )
    lines += [
        "",
        "### 3.2 Top-10-Attribution",
        "",
        "**Top 10 US-Aktien nach MSCI-Gewicht (Mega-Caps):**",
        "",
        "| Rang | Ticker | Name | Gewicht | Implied 5J | Prognose 5J | Delta 5J | Beitrag 5J | Implied 10J | Prognose 10J | Delta 10J | Beitrag 10J |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(top10_us.itertuples(index=False), 1):
        lines.append(
            f"| {i} | {r.symbol} | {r.name} | {r.weight_pct:.2f} % | {pct(r.implied_5y)} | {pct(r.forecast_5y)} | {pp(r.delta_5y*100)} | {r.contribution_5y_pp:+.2f} pp | "
            f"{pct(r.implied_10y)} | {pct(r.forecast_10y)} | {pp(r.delta_10y*100)} | {r.contribution_10y_pp:+.2f} pp |"
        )
    lines += [
        "",
        f"Die 10 größten US-Titel vereinen {top10_us['weight_pct'].sum():.2f} % MSCI-Gewicht und erklären **{us_top10_share5:.1f} % (5J)** bzw. **{us_top10_share10:.1f} % (10J)** der gesamten Bewertungslücke (Summe der Beiträge). Prüfgröße ≥ 50 %: **{'erfüllt' if us_top10_share5 >= 50 and us_top10_share10 >= 50 else 'nicht in beiden Horizonten erfüllt'}** (5J: {us_top10_share5:.1f} %, 10J: {us_top10_share10:.1f} %).",
        "",
        "**Top 10 nach absolutem Beitrag (5J):**",
        "",
        "| Rang | Ticker | Name | Region | Sektor | Gewicht | Implied | Prognose | Delta | Beitrag | Anteil Gap | Kumuliert |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in top_table(5, 10, "abs_contribution").itertuples(index=False):
        lines.append(
            f"| {r.rank} | {r.symbol} | {r.name} | {r.region} | {r.sector} | {r.weight_pct:.2f} % | {pct(r.implied)} | {pct(r.forecast)} | {pp(r.delta*100)} | {r.contribution_pp:+.2f} pp | {r.share_of_total_gap_pct:.1f} % | {r.cumulative_share_pct:.1f} % |"
        )
    lines += [
        "",
        "**Top 10 nach absolutem Beitrag (10J):**",
        "",
        "| Rang | Ticker | Name | Region | Sektor | Gewicht | Implied | Prognose | Delta | Beitrag | Anteil Gap | Kumuliert |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in top_table(10, 10, "abs_contribution").itertuples(index=False):
        lines.append(
            f"| {r.rank} | {r.symbol} | {r.name} | {r.region} | {r.sector} | {r.weight_pct:.2f} % | {pct(r.implied)} | {pct(r.forecast)} | {pp(r.delta*100)} | {r.contribution_pp:+.2f} pp | {r.share_of_total_gap_pct:.1f} % | {r.cumulative_share_pct:.1f} % |"
        )
    lines += [
        "",
        f"Top-10 nach Beitrag erklären {share_top10_c5:.1f} % (5J) bzw. {share_top10_c10:.1f} % (10J) der Gesamtlücke.",
        "",
        "### 3.3 Modellmix (alle Titel inkl. S&P-Reuse)",
        "",
        "| Modell | Titel | Gewicht | gelöst 5J/10J | Implied 5J | Prognose 5J | Delta 5J | Implied 10J | Prognose 10J | Delta 10J | Beitrag 10J |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in model_mix.itertuples(index=False):
        lines.append(
            f"| {r.model} | {r.n} | {r.weight_pct:.2f} % | {r.n_solved_5y}/{r.n_solved_10y} | {pct(r.implied_5y)} | {pct(r.forecast_5y)} | {pp(r.delta_5y*100)} | "
            f"{pct(r.implied_10y)} | {pct(r.forecast_10y)} | {pp(r.delta_10y*100)} | {r.contribution_10y_pp:+.2f} pp |"
        )
    lines += [
        "",
        "### 3.4 Länder (Top 12 nach Gewicht)",
        "",
        "| Land | Titel | Gewicht | Implied 5J | Prognose 5J | Delta 5J | Implied 10J | Prognose 10J | Delta 10J | Beitrag 10J |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in countries.head(12).itertuples(index=False):
        lines.append(
            f"| {r.country_iso3} | {r.n} | {r.weight_pct:.2f} % | {pct(r.implied_5y)} | {pct(r.forecast_5y)} | {pp(r.delta_5y*100)} | "
            f"{pct(r.implied_10y)} | {pct(r.forecast_10y)} | {pp(r.delta_10y*100)} | {r.contribution_10y_pp:+.2f} pp |"
        )
    lines += [
        "",
        "### 3.5 Sektoren (iShares GICS)",
        "",
        "| Sektor | Titel | Gewicht | Implied 5J | Prognose 5J | Delta 5J | Implied 10J | Prognose 10J | Delta 10J | Beitrag 10J |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sectors.itertuples(index=False):
        lines.append(
            f"| {r.sector} | {r.n} | {r.weight_pct:.2f} % | {pct(r.implied_5y)} | {pct(r.forecast_5y)} | {pp(r.delta_5y*100)} | "
            f"{pct(r.implied_10y)} | {pct(r.forecast_10y)} | {pp(r.delta_10y*100)} | {r.contribution_10y_pp:+.2f} pp |"
        )
    lines += [
        "",
        "### 3.6 AI-Makro-Mix und Mischunternehmen",
        "",
        "| AI-Primärkategorie | Titel | Gewicht | Implied 5J | Prognose 5J | Delta 5J | Beitrag 5J | Implied 10J | Prognose 10J | Delta 10J | Beitrag 10J |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ai_attribution.itertuples(index=False):
        lines.append(
            f"| {r.ai_primary_macro} | {r.n} | {r.weight_pct:.2f} % | {pct(r.implied_5y)} | {pct(r.forecast_5y)} | {pp(r.delta_5y*100)} | {r.contribution_5y_pp:+.2f} pp | "
            f"{pct(r.implied_10y)} | {pct(r.forecast_10y)} | {pp(r.delta_10y*100)} | {r.contribution_10y_pp:+.2f} pp |"
        )
    lines += [
        "",
        "**Größte Nicht-S&P-Titel und ihre AI-Mischung:**",
        "",
        "| Symbol | Name | GICS-Sektor | Gewicht | Consumer | B2B Tech | GFCF | Other | AI-Primär | Bridge K/G/D | Alter Korb |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for r in top_ns_ai.itertuples(index=False):
        lines.append(
            f"| {r.symbol} | {r.name} | {r.sector} | {r.weight_pct:.2f} % | {r.ai_w_consumer_pce:.0%} | {r.ai_w_b2b_tech:.0%} | "
            f"{r.ai_w_industrials_gfcf:.0%} | {r.ai_w_other:.0%} | {r.ai_primary_macro} | "
            f"{r.ai_bridge_w_cons:.0%}/{r.ai_bridge_w_gfcf:.0%}/{r.ai_bridge_w_domestic:.0%} | {r.sector_basket_old} |"
        )
    lines += [
        "",
        "**Mischunternehmen mit max. AI-Anteil < 80 % (Top 10 nach MSCI-Gewicht):**",
        "",
        "| Symbol | Name | GICS-Sektor | Gewicht | Consumer | B2B Tech | GFCF | Other | Bridge K/G/D | Alter Korb |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in mixed_ai.itertuples(index=False):
        lines.append(
            f"| {r.symbol} | {r.name} | {r.sector} | {r.weight_pct:.2f} % | {r.ai_w_consumer_pce:.0%} | {r.ai_w_b2b_tech:.0%} | "
            f"{r.ai_w_industrials_gfcf:.0%} | {r.ai_w_other:.0%} | {r.ai_bridge_w_cons:.0%}/{r.ai_bridge_w_gfcf:.0%}/{r.ai_bridge_w_domestic:.0%} | {r.sector_basket_old} |"
        )
    lines += [
        "",
        "## 4. Datenlücken, Annahmen und Grenzen",
        "",
        f"- **Nicht gelöst:** {int((~solved10).sum())} Titel mit {float(df.loc[~solved10, 'weight_pct'].sum()):.2f} % Gewicht (10J). Ursachen: fehlende/leere XLSX (z. B. SMDS), negative/fehlende Cashflows oder keine positive Basis; Details in `msci_world_reverse_dcf_company.csv` (`analysis_status`, `model_note`).",
        "- **Anthropic (ANT):** nur Annual-Historie 2023–2025, keine Quartale; Annual-Fallback, dadurch gröbere Margen-/TTM-Basis (Gewicht 0,16 %).",
        "- **Datenlücken:** Perplexity-/XLSX-Abdeckung ist nicht bei 100 %; die gewichteten Implieds/Prognosen sind auf gelöste Titel normiert. Die Spalte `weight_solved_*` zeigt die Abdeckung. Historisches Umsatzwachstum/Alpha gegen die Makro-Brücke ist nur bei ausreichender Annual-Historie verfügbar (5J: 762/777, 10J: 721/777 Nicht-S&P-Titel).",
        "- **FX-Drift:** Länder-FX-Drift aus nationalem BIP (IFS) vs. USD-BIP (WDI) ist eine Approximation; für Berichtswährungen ≠ Marktwährung wird der Cross-Drift über repräsentative Länder genutzt. Besonders EUR-Länder teilen sich eine Währung, haben aber unterschiedliche BIP-Deflatoren – die Brücke ist eine Benchmark, keine FX-Prognose.",
        "- **S&P-Reuse:** Die S&P-500-Implieds/Prognosen stammen aus dem bestehenden US-Modell (Stand 18./19.12.2026) und wurden nur mit MSCI-Gewichten neu aggregiert; die S&P-Motive (BEA-Treiber, 5-%-Szenario) sind nicht mit der Ex-US-Länderbrücke identisch.",
        "- **AI-Klassifikation:** S&P-Titel nutzen die vorhandenen segmentbasierten AI-Gewichte (inkl. 47 GICS-Fallbacks). Für Nicht-S&P fehlen Segment-Sheets in den Perplexity-XLSX; die Klassifikation erfolgt unternehmensbasiert aus Name, GICS-Sektor, Perplexity-Industrie und Land. Die Wahrscheinlichkeiten sind eine Modellschätzung der Umsatzmischung, keine segmentgenaue Umsatzrechnung; Mischunternehmen werden weich aufgeteilt, bleiben aber modellgeschätzt. Die Abbildung von `Other` auf Konsum (Financials/Health Care) bzw. Domestic (übrige Sektoren) ist eine Annahme.",
        "- **Target-Margen:** Normalisierungsannahme (Sektor-Durchschnitt positiver FCFF-Margen), keine Analystenschätzung. 60/40-Gewichtung der Domestic-Bridge ist eine Annahme.",
        "- **Keine Anlageberatung:** Implied-Growth-Werte sind modellimmanente Hürden, keine Prognosen oder Kursziele.",
        "",
        "## 5. Dateien",
        "",
        "- `data/constituents/msci_world_constituents.csv` — Holdings, Symbol-Mapping, Länder, Berichtswährungen, Marktkapitalisierung.",
        "- `data/msci_world/pplx_xlsx/` — Perplexity-XLSX (annual/quarter, lange Historie) für Nicht-S&P-Symbole.",
        "- `data/manifests/msci_world_segment_macro_weights.csv`, `msci_world_segment_macro_detail.csv`, `msci_world_segment_macro_api_cache.json` — AI-Klassifikation der Geschäftsmischung für alle 1.213 Titel (S&P-Reuse + 777 Unternehmens-API).",
        "- `data/msci_world/msci_macro_sources.json`, `msci_ifs_national_accounts.csv`, `msci_wdi_gdp_usd.csv`, `msci_wdi_exports_gdp.csv`, `msci_fx_rates.csv`, `msci_rf_rates.csv` — Makro-/FX-/Zinsdaten.",
        "- `results/msci_world/msci_world_macro_bridge.csv` — Länder-Makrobrücke (Konsum/GFCF, FX-Drift, Open Economy).",
        "- `results/msci_world/msci_world_reverse_dcf_company.csv` — alle 1.213 Titel mit Implieds, Prognosen, Delta, Beiträgen, Historie/Alpha.",
        "- `results/msci_world/msci_world_reverse_dcf_summary.csv` — Kennzahlen.",
        "- `results/msci_world/msci_world_region_attribution.csv`, `msci_world_top10_attribution.csv`, `msci_world_top10_us_megacaps.csv`, `msci_world_country_attribution.csv`, `msci_world_sector_attribution.csv`, `msci_world_ai_macro_attribution.csv`, `msci_world_model_mix.csv` — Attribution.",
        "- `results/msci_world/msci_world_reverse_dcf_report.json` — kompakter JSON-Bericht.",
        "",
        "**Skripte:** `scripts/prepare_msci_world.py`, `scripts/fetch_msci_world_pplx.py`, `scripts/fetch_msci_world_macro.py`, `scripts/build_msci_world_macro_bridge.py`, `scripts/classify_msci_world_macro.py`, `scripts/build_msci_world_reverse_dcf.py`.",
        "",
    ]
    DOC.write_text("\n".join(lines), encoding="utf-8")

    print("=== SUMMARY ===")
    print(summary.head(36).to_string(index=False))
    print("\n=== REGIONEN ===")
    print(regions.to_string(index=False))
    print("\n=== TOP MODEL MIX ===")
    print(model_mix.to_string(index=False))
    print("\n=== TOP 10 NACH BEITRAG 10J ===")
    print(top10_contrib10[["symbol", "name", "region", "weight_pct", "implied_10y", "forecast_10y",
                           "contribution_10y_pp"]].to_string(index=False))
    print(f"\nWrote {OUT_DIR} und {DOC}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
