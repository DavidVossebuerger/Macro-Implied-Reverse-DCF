#!/usr/bin/env python3
"""
Build a Wall Street Prep-style Reverse DCF Excel model for every ticker in
data/financials_manifest.csv.

Base case:
  - Year 0 revenue = latest TTM revenue (4 quarters), converted to USD if needed
  - Constant operating drivers over 5 forecast years, derived from the average
    of rolling TTM ratios over the available history (normally 5 years)
  - WACC from CAPM (5y daily beta vs S&P 500, 10y UST yield, 5% ERP), cost of
    debt from TTM interest expense / total debt (fallback rf + 1.5%)
  - Terminal value = perpetuity growth (2.5%), mid-year discounting
  - Solved 5-year revenue CAGR = root of Equity Value / shares = current price

Excel Model sheet keeps the exact WSP template layout and formulas (rows/cols:
G3:L3 years, G5:L5 revenue, F6 solved growth, F9 tax, F12 D&A/CapEx,
F13 CapEx/Revenue, F14 Change in NWC/Revenue, F16 WACC, G20:G27 bridge,
L20:L23 share price / implied growth).
"""
import csv
import math
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import openpyxl
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from scipy.optimize import brentq

ROOT = os.path.dirname(os.path.abspath(__file__))
UNIVERSE_PROFILE = os.environ.get('UNIVERSE_PROFILE', 'nasdaq').strip().lower()
if UNIVERSE_PROFILE == 'sp500':
    MANIFEST_CSV = os.path.join(ROOT, 'data/sp500/financials_manifest.csv')
    OHLC_DIR = os.path.join(ROOT, 'data/sp500/yfinance_ohlc')
    OHLC_REL = 'data/sp500/yfinance_ohlc'
    OUTPUT_DIR = os.path.join(ROOT, 'sp500_reverse_dcf_models')
    SUMMARY_CSV = os.path.join(ROOT, 'sp500_reverse_dcf_summary.csv')
    SUMMARY_XLSX = os.path.join(ROOT, 'sp500_reverse_dcf_summary.xlsx')
    CONSTITUENTS_FILE = 'sp500_constituents.csv'
    CONSTITUENTS_NOTE = 'S&P-500-Liste, 503 Titel, Wikipedia/Slickcharts, Stand 18.12.2026'
else:
    MANIFEST_CSV = os.path.join(ROOT, 'data/financials_manifest.csv')
    OHLC_DIR = os.path.join(ROOT, 'data/yfinance_ohlc')
    OHLC_REL = 'data/yfinance_ohlc'
    OUTPUT_DIR = os.path.join(ROOT, 'reverse_dcf_models')
    SUMMARY_CSV = os.path.join(ROOT, 'reverse_dcf_summary.csv')
    SUMMARY_XLSX = os.path.join(ROOT, 'reverse_dcf_summary.xlsx')
    CONSTITUENTS_FILE = 'us_tech_100_constituents.csv'
    CONSTITUENTS_NOTE = 'Onvista-Liste, 101 Titel'

ERP = 0.05
TERM_G = 0.025
FORECAST_YEARS = 5
FALLBACK_TAX = 0.21
FALLBACK_SPREAD = 0.015

# Verified against yfinance info["financialCurrency"] and the workbook P/S
# consistency check. All other tickers report in USD.
REPORTING_CCY = {
    'ASML': 'EUR',
    'CCEP': 'EUR',
    'FER': 'EUR',
    'PDD': 'CNY',
}

# ---------- styling constants ----------
NAVY = '1F3864'
BLUE = '2F75B5'
LIGHT_BLUE = 'D9E2F3'
PALE_BLUE = 'EAF1FB'
LIGHT_GRAY = 'F2F2F2'
MID_GRAY = 'D9D9D9'
GREEN = 'E2EFDA'
GREEN_DARK = '375623'
ORANGE = 'FCE4D6'
ORANGE_DARK = '833C0C'
YELLOW = 'FFF2CC'
INPUT_FILL = 'E8F0FE'
WHITE = 'FFFFFF'
TEXT_DARK = '1F1F1F'
TEXT_GRAY = '595959'
INPUT_BLUE = '0000CC'

thin = Side(style='thin', color='BFBFBF')
hair = Side(style='hair', color='D9D9D9')
BORDER_THIN = Border(left=thin, right=thin, top=thin, bottom=thin)
BOTTOM_HAIR = Border(bottom=hair)
BOTTOM_THIN = Border(bottom=thin)

FONT_TITLE = Font(name='Arial', size=16, bold=True, color=WHITE)
FONT_SECTION = Font(name='Arial', size=10, bold=True, color=NAVY)
FONT_LABEL = Font(name='Arial', size=10, color=TEXT_DARK)
FONT_LABEL_BOLD = Font(name='Arial', size=10, bold=True, color=TEXT_DARK)
FONT_INPUT = Font(name='Arial', size=10, color=INPUT_BLUE)
FONT_FORMULA = Font(name='Arial', size=10, color=TEXT_DARK)
FONT_NOTE = Font(name='Arial', size=9, color=TEXT_GRAY, italic=True)
FONT_SMALL = Font(name='Arial', size=9, color=TEXT_DARK)

FILL_NAVY = PatternFill('solid', fgColor=NAVY)
FILL_BLUE = PatternFill('solid', fgColor=BLUE)
FILL_LIGHT_BLUE = PatternFill('solid', fgColor=LIGHT_BLUE)
FILL_PALE_BLUE = PatternFill('solid', fgColor=PALE_BLUE)
FILL_LIGHT_GRAY = PatternFill('solid', fgColor=LIGHT_GRAY)
FILL_MID_GRAY = PatternFill('solid', fgColor=MID_GRAY)
FILL_GREEN = PatternFill('solid', fgColor=GREEN)
FILL_ORANGE = PatternFill('solid', fgColor=ORANGE)
FILL_YELLOW = PatternFill('solid', fgColor=YELLOW)
FILL_INPUT = PatternFill('solid', fgColor=INPUT_FILL)


# =====================================================================
# DATA LOADING / CALCULATION
# =====================================================================

def to_num(v):
    if isinstance(v, bool) or v is None:
        return np.nan
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace(',', '')
    if s in ('', '-', 'N/A', 'NA', 'None', 'nan', '—', '–'):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def read_sheet(wb, sheet):
    ws = wb[sheet]
    rows = ws.iter_rows(values_only=True)
    hdr = list(next(rows))
    n = len(hdr)
    dates = []
    for x in hdr[1:]:
        if isinstance(x, (datetime, pd.Timestamp)):
            dates.append(pd.Timestamp(x).normalize())
        else:
            dates.append(pd.to_datetime(str(x), errors='coerce'))
    data = {}
    for r in rows:
        if not r or r[0] is None:
            continue
        lab = str(r[0]).strip()
        if lab in data:
            continue
        data[lab] = np.array([to_num(v) for v in r[1:n]], dtype=float)
    # Ensure oldest -> newest
    if len(dates) >= 2 and dates[0] > dates[-1]:
        dates = dates[::-1]
        data = {k: v[::-1] for k, v in data.items()}
    return dates, data


def align_to_dates(arr, src_dates, target_dates):
    m = {dt: i for i, dt in enumerate(src_dates)}
    out = np.full(len(target_dates), np.nan, dtype=float)
    for i, dt in enumerate(target_dates):
        j = m.get(dt)
        if j is not None:
            out[i] = arr[j]
    return out


def get(d, key):
    if key in d:
        return d[key].copy()
    return np.full_like(next(iter(d.values())), np.nan, dtype=float)


def ttm(arr):
    out = np.full(len(arr), np.nan)
    for i in range(3, len(arr)):
        w = arr[i - 3:i + 1]
        if np.all(np.isfinite(w)):
            out[i] = w.sum()
    return out


def beta_from_files(ticker):
    try:
        s = pd.read_csv(os.path.join(OHLC_DIR, f'{ticker}.csv'),
                        parse_dates=['Date']).set_index('Date')
        m = pd.read_csv(os.path.join(ROOT, 'data/market/SP500.csv'),
                        parse_dates=['Date']).set_index('Date')
        s = s[['Adj Close']].rename(columns={'Adj Close': 's'})
        m = m[['Adj Close']].rename(columns={'Adj Close': 'm'})
        df = s.join(m, how='inner').dropna()
        r = df.pct_change().dropna()
        if len(r) < 60:
            return 1.0, len(r), 'Fallback Beta = 1,0 (zu wenige gemeinsame Renditen)'
        var = r['m'].var(ddof=1)
        if var == 0 or not np.isfinite(var):
            return 1.0, len(r), 'Fallback Beta = 1,0 (Marktvarianz 0)'
        beta = r['s'].cov(r['m']) / var
        if not np.isfinite(beta):
            return 1.0, len(r), 'Fallback Beta = 1,0'
        return float(beta), len(r), ''
    except Exception as e:
        return 1.0, 0, f'Fallback Beta = 1,0 ({type(e).__name__})'


def sparse_ratio(arr, rev, dates, label, notes):
    """
    Average TTM ratio arr/rev over all complete 4Q windows.
    If none: fallback to latest non-missing value:
      - annual-only series (all available dates in December): latest value /
        revenue TTM at that date
      - otherwise: latest quarterly value x4 / revenue TTM at that date
    Returns dict with ratio, latest (last TTM ratio or fallback), n, total,
    fallback, note.
    """
    t_arr = ttm(arr)
    t_rev = ttm(rev)
    n = len(arr)
    total = max(n - 3, 0)
    valid = np.isfinite(t_arr) & np.isfinite(t_rev) & (t_rev != 0)
    valid_idx = np.where(valid)[0]
    if len(valid_idx):
        ratios = t_arr[valid_idx] / t_rev[valid_idx]
        ratios = ratios[np.isfinite(ratios)]
        if len(ratios):
            avg = float(np.mean(ratios))
            latest = float(ratios[-1])
            note = ''
            if len(ratios) < total:
                note = f'{label}: {len(ratios)} von {total} TTM-Fenstern verfügbar (Datenlücken); Ø der verfügbaren Fenster'
            return {'ratio': avg, 'latest': latest, 'n': len(ratios), 'total': total,
                    'fallback': False, 'note': note}

    # no complete TTM window -> fallback
    idx = np.where(np.isfinite(arr))[0]
    if len(idx) == 0:
        note = f'{label}: keine Daten -> 0'
        notes.append(note)
        return {'ratio': 0.0, 'latest': 0.0, 'n': 0, 'total': total,
                'fallback': True, 'note': note}
    k = idx[-1]
    val = arr[k]
    obs_dates = [dates[i] for i in idx]
    annual_only = len(obs_dates) > 0 and all(dt.month == 12 for dt in obs_dates)
    if np.isfinite(t_rev[k]) and t_rev[k] != 0:
        denom = t_rev[k]
        date_note = dates[k].strftime('%Y-%m-%d')
        denom_note = f'Umsatz-TTM ({date_note})'
    else:
        j = np.where(np.isfinite(t_rev) & (t_rev != 0))[0]
        if len(j) == 0:
            note = f'{label}: keine Umsatz-TTM -> 0'
            notes.append(note)
            return {'ratio': 0.0, 'latest': 0.0, 'n': 0, 'total': total,
                    'fallback': True, 'note': note}
        denom = t_rev[j[-1]]
        date_note = dates[j[-1]].strftime('%Y-%m-%d')
        denom_note = f'Umsatz-TTM ({date_note})'
    if annual_only:
        ratio = val / denom
        note = f'Fallback {label}: letzter Jahreswert ({date_note}) / {denom_note}'
    else:
        ratio = (val * 4.0) / denom
        note = f'Fallback {label}: letzter Quartalswert ({date_note}) x4 / {denom_note}'
    notes.append(note)
    return {'ratio': float(ratio), 'latest': float(ratio), 'n': 0, 'total': total,
            'fallback': True, 'note': note}


def solve_growth(base_rev, ebit_margin, tax_rate, dna_pct, capex_pct, nwc_pct,
                 wacc, shares, price, net_debt, term_g=TERM_G,
                 forecast_years=FORECAST_YEARS):
    """Solve the WSP reverse DCF for the constant 5y revenue growth rate."""
    fcf_margin = ebit_margin * (1 - tax_rate) + dna_pct - capex_pct + nwc_pct
    target_tev = price * shares + net_debt
    if not np.isfinite(wacc) or wacc <= term_g:
        return None, fcf_margin, f'KEINE LÖSUNG: WACC ({wacc:.2%}) <= Terminal Growth ({term_g:.2%})'
    if fcf_margin <= 0:
        return None, fcf_margin, f'KEINE LÖSUNG: FCFF-Marge <= 0 ({fcf_margin:.2%})'
    if target_tev <= 0:
        return None, fcf_margin, f'KEINE LÖSUNG: Ziel-TEV <= 0 ({target_tev:,.0f} Mio. USD)'
    if shares <= 0 or not np.isfinite(shares):
        return None, fcf_margin, 'KEINE LÖSUNG: verwässerte Aktienzahl fehlt/0'

    def tev_of(g):
        s = sum((1 + g) ** t / (1 + wacc) ** (t - 0.5) for t in range(1, forecast_years + 1))
        # WSP template discounts the terminal value with L16 = years - 0.5 (mid-year convention)
        tv = ((1 + g) ** forecast_years) * (1 + term_g) / (
            (wacc - term_g) * (1 + wacc) ** (forecast_years - 0.5))
        return base_rev * fcf_margin * (s + tv)

    lo = -0.999999
    hi = 0.5
    f_lo = tev_of(lo) - target_tev
    while tev_of(hi) - target_tev < 0 and hi < 100:
        hi *= 1.5
    f_hi = tev_of(hi) - target_tev
    if f_lo > 0:
        return None, fcf_margin, 'KEINE LÖSUNG: TEV bei g→-100% > Ziel-TEV'
    if f_hi < 0:
        return None, fcf_margin, 'KEINE LÖSUNG: Ziel-TEV nicht erreichbar'
    try:
        g = float(brentq(lambda x: tev_of(x) - target_tev, lo, hi,
                         xtol=1e-12, rtol=1e-12, maxiter=300))
    except Exception as e:
        return None, fcf_margin, f'KEINE LÖSUNG: Solver-Fehler {type(e).__name__}'
    return g, fcf_margin, 'OK'


def analyze_ticker(m, fx_rates, rf, rf_date):
    ticker = m['ticker']
    notes = []
    wb = openpyxl.load_workbook(os.path.join(ROOT, m['file']), read_only=True, data_only=True)
    ks_dates, ks = read_sheet(wb, 'KEY_STATS')
    inc_dates, inc = read_sheet(wb, 'INCOME_STATEMENT')
    bs_dates, bs = read_sheet(wb, 'BALANCE_SHEET')
    cf_dates, cf = read_sheet(wb, 'CASH_FLOW')
    wb.close()

    n = len(inc_dates)
    latest_fin_date = inc_dates[-1].strftime('%Y-%m-%d')

    def aligned(source_dates, data, key):
        return align_to_dates(get(data, key), source_dates, inc_dates)

    # Raw arrays aligned to Income Statement dates
    rev_labels = ['Total Revenues', 'Total Revenues Before Provision for Credit Losses',
                  'Total Revenue', 'Revenues']
    rev = None
    rev_label = None
    for label in rev_labels:
        cand = get(inc, label)
        if np.isfinite(cand).any():
            rev, rev_label = cand, label
            break
    if rev is None:
        rev = get(inc, rev_labels[0])
    if rev_label and rev_label != 'Total Revenues':
        notes.append(f'Umsatz: {rev_label} als Fallback verwendet ("Total Revenues" nicht berichtet)')
    ebit = get(inc, 'Operating Profit')
    ebit_missing = not np.isfinite(ebit).any()
    if ebit_missing:
        notes.append('Operating Profit/EBIT nicht berichtet (Finanzsektor) -> kein WSP-FCFF-Reverse-DCF')
        ebit = np.zeros_like(rev)
    pretax = get(inc, 'Income Before Provision for Income Taxes')
    tax = get(inc, 'Provision for Income Taxes')
    int_exp = get(inc, 'Interest Expense')
    dil_sh = get(inc, 'Diluted Weighted Average Shares Outstanding')
    basic_sh = get(inc, 'Basic Weighted Average Shares Outstanding')

    da = aligned(cf_dates, cf, 'Depreciation & Amortization')
    capex = aligned(cf_dates, cf, 'Capital Expenditure')
    cfo = aligned(cf_dates, cf, 'Cash from Operating Activities')

    tca = aligned(bs_dates, bs, 'Total Current Assets')
    cash_bs = aligned(bs_dates, bs, 'Total Cash and Cash Equivalents')
    if not np.isfinite(cash_bs).any():
        cash_bs = aligned(bs_dates, bs, 'Cash and Cash Equivalents')
    tcl = aligned(bs_dates, bs, 'Total Current Liabilities')
    std = aligned(bs_dates, bs, 'Short-Term Debt')
    cpltd = aligned(bs_dates, bs, 'Current Portion of Long-Term Debt')
    cplease = aligned(bs_dates, bs, 'Current Portion of Leases')
    ks_cash = align_to_dates(get(ks, '- Cash'), ks_dates, inc_dates)
    ks_debt = align_to_dates(get(ks, '+ Debt'), ks_dates, inc_dates)

    # TTM series
    rev_ttm = ttm(rev)
    ebit_ttm = ttm(ebit)
    pre_ttm = ttm(pretax)
    tax_ttm = ttm(tax)

    # Shares (latest diluted, fallback basic)
    idx_sh = np.where(np.isfinite(dil_sh) & (dil_sh > 0))[0]
    if len(idx_sh) == 0:
        idx_sh = np.where(np.isfinite(basic_sh) & (basic_sh > 0))[0]
    if len(idx_sh) == 0:
        raise ValueError(f'{ticker}: no shares outstanding')
    shares = float(dil_sh[idx_sh[-1]]) if np.isfinite(dil_sh[idx_sh[-1]]) else float(basic_sh[idx_sh[-1]])
    if ticker == 'BRK-B':
        shares *= 1500.0
        notes.append('BRK-B: Perplexity-Aktienzahl ist Class-A-äquivalent (1,43 Mio.); Umrechnung in Class-B mit Faktor 1.500 (rd. 2,14 Mrd. Aktien).')
    if idx_sh[-1] != n - 1:
        notes.append(f'Aktienzahl: letzter verfügbarer Wert vom {inc_dates[idx_sh[-1]]:%Y-%m-%d}')

    # EBIT margin
    valid_margin = np.isfinite(ebit_ttm) & np.isfinite(rev_ttm) & (rev_ttm != 0)
    margins = ebit_ttm[valid_margin] / rev_ttm[valid_margin]
    ebit_margin = float(np.mean(margins)) if len(margins) else 0.0
    margin_n = int(len(margins))
    margin_total = max(n - 3, 0)
    ebit_margin_last = float(ebit_ttm[-1] / rev_ttm[-1]) if (
        np.isfinite(ebit_ttm[-1]) and np.isfinite(rev_ttm[-1]) and rev_ttm[-1] != 0) else ebit_margin
    if margin_n == 0:
        notes.append('EBIT-Marge: keine vollständigen TTM-Fenster -> 0%')
    elif margin_n < margin_total:
        notes.append(f'EBIT-Marge: {margin_n} von {margin_total} TTM-Fenstern verfügbar (Datenlücken)')

    # Tax rate (0..60%, positive pretax)
    tax_rates = []
    for i in range(3, n):
        if (np.isfinite(pre_ttm[i]) and np.isfinite(tax_ttm[i]) and pre_ttm[i] > 0):
            r = tax_ttm[i] / pre_ttm[i]
            if 0 <= r <= 0.6:
                tax_rates.append(r)
    if len(tax_rates):
        tax_rate = float(np.mean(tax_rates))
        tax_n = len(tax_rates)
        tax_note = f'Ø effektive Steuerquote aus {tax_n} positiven TTM-Fenstern (Filter 0–60%)'
    else:
        tax_rate = FALLBACK_TAX
        tax_n = 0
        tax_note = 'Fallback 21%: keine positiven Vorsteuergewinn-Fenster mit Rate 0–60%'
        notes.append('Steuerquote: ' + tax_note)
    if len(tax_rates) and tax_n < margin_total:
        notes.append(f'Steuerquote: {tax_n} von {margin_total} TTM-Fenstern verwendbar (positive Vorsteuer, 0–60%)')
    if (np.isfinite(pre_ttm[-1]) and np.isfinite(tax_ttm[-1]) and pre_ttm[-1] > 0
            and 0 <= tax_ttm[-1] / pre_ttm[-1] <= 0.6):
        tax_last = float(tax_ttm[-1] / pre_ttm[-1])
    else:
        tax_last = tax_rate

    # D&A and CapEx (magnitudes)
    da_pos = np.where(np.isfinite(da), np.abs(da), np.nan)
    capex_mag = np.where(np.isfinite(capex), np.abs(capex), np.nan)
    dna_info = sparse_ratio(da_pos, rev, inc_dates, 'D&A % Umsatz', notes)
    capex_info = sparse_ratio(capex_mag, rev, inc_dates, 'CapEx % Umsatz', notes)
    dna_pct = dna_info['ratio']
    dna_last = dna_info['latest']
    capex_pct = capex_info['ratio']
    capex_last = capex_info['latest']
    if dna_info['note'] and not dna_info['fallback']:
        notes.append(dna_info['note'])
    if capex_info['note'] and not capex_info['fallback']:
        notes.append(capex_info['note'])
    if capex_pct > 1.0:
        notes.append(f'CapEx % Umsatz ungewöhnlich hoch: {capex_pct:.1%}')
    if capex_pct <= 0:
        notes.append('CapEx % Umsatz <= 0; für WSP-D&A-Link auf 1e-6 gesetzt')
        capex_pct = 1e-6
    if capex_last <= 0:
        capex_last = capex_pct
    dna_capex = dna_pct / capex_pct if capex_pct else 0.0
    dna_capex_last = dna_last / capex_last if capex_last else 0.0

    # NWC
    std0 = np.where(np.isfinite(std), std, 0.0)
    cpltd0 = np.where(np.isfinite(cpltd), cpltd, 0.0)
    cplease0 = np.where(np.isfinite(cplease), cplease, 0.0)
    nwc = (tca - cash_bs) - (tcl - std0 - cpltd0 - cplease0)
    nwc_ratios = []
    for i in range(4, n):
        if (np.isfinite(nwc[i]) and np.isfinite(nwc[i - 4])
                and np.isfinite(rev_ttm[i]) and rev_ttm[i] != 0):
            nwc_ratios.append(-(nwc[i] - nwc[i - 4]) / rev_ttm[i])
    nwc_n = len(nwc_ratios)
    nwc_total = max(n - 4, 0)
    if nwc_n:
        nwc_pct = float(np.mean(nwc_ratios))
        nwc_last = float(nwc_ratios[-1])
        nwc_note = f'Ø −ΔNWC/Umsatz aus {nwc_n} Vorjahresvergleichs-Fenstern'
    else:
        nwc_pct = 0.0
        nwc_last = 0.0
        nwc_note = 'Fallback 0%: keine vollständigen NWC-Vergleichsfenster'
        notes.append(nwc_note)
    if nwc_n and nwc_n < nwc_total:
        notes.append(f'ΔNWC: {nwc_n} von {nwc_total} 4Q-Fenstern verfügbar (Datenlücken)')

    # Cash & debt latest from KEY_STATS
    idx_cash = np.where(np.isfinite(ks_cash))[0]
    idx_debt = np.where(np.isfinite(ks_debt))[0]
    if len(idx_cash):
        cash_local = float(ks_cash[idx_cash[-1]])
        cash_date = inc_dates[idx_cash[-1]]
    else:
        cash_local = 0.0
        cash_date = None
        notes.append('Zahlungsmittel: KEY_STATS-Wert fehlt -> 0')
    if len(idx_debt):
        debt_local = float(ks_debt[idx_debt[-1]])
        debt_date = inc_dates[idx_debt[-1]]
    else:
        debt_local = 0.0
        debt_date = None
        notes.append('Gesamtverschuldung: KEY_STATS-Wert fehlt -> 0')
    if cash_date is not None and cash_date != inc_dates[-1]:
        notes.append(f'Zahlungsmittel: letzter verfügbarer Wert vom {cash_date:%Y-%m-%d}')
    if debt_date is not None and debt_date != inc_dates[-1]:
        notes.append(f'Gesamtverschuldung: letzter verfügbarer Wert vom {debt_date:%Y-%m-%d}')

    # Currency
    reporting_ccy = REPORTING_CCY.get(ticker, 'USD')
    fx = fx_rates.get(reporting_ccy, 1.0) if reporting_ccy != 'USD' else 1.0
    base_rev_local = float(rev_ttm[-1])
    base_rev = base_rev_local * fx
    cash_usd = cash_local * fx
    debt_usd = debt_local * fx
    net_debt = debt_usd - cash_usd

    # Current price
    pxdf = pd.read_csv(os.path.join(OHLC_DIR, f'{ticker}.csv'),
                       parse_dates=['Date']).dropna(subset=['Close'])
    current_price = float(pxdf['Close'].iloc[-1])
    price_date = pxdf['Date'].iloc[-1].strftime('%Y-%m-%d')
    market_cap = current_price * shares

    # Beta / WACC
    beta, beta_n, beta_note = beta_from_files(ticker)
    if beta_note:
        notes.append('Beta: ' + beta_note)
    ke = rf + beta * ERP

    # Interest expense TTM (expense = max(0, -value))
    exp_q = np.where(np.isfinite(int_exp), np.maximum(0.0, -int_exp), np.nan)
    exp_ttm = ttm(exp_q)
    idx_exp = np.where(np.isfinite(exp_ttm) & (exp_ttm > 0))[0]
    if len(idx_exp):
        interest_ttm = float(exp_ttm[idx_exp[-1]])
        interest_note = 'Zinsaufwand TTM (letzte 4 Quartale) / Debt'
    else:
        idx_raw = np.where(np.isfinite(exp_q) & (exp_q > 0))[0]
        interest_ttm = float(exp_q[idx_raw[-1]] * 4.0) if len(idx_raw) else 0.0
        if interest_ttm > 0:
            notes.append('Zinsaufwand: letzter verfügbarer Quartalswert x4')
            interest_note = 'Zinsaufwand letzter verfügbarer Quartalswert x4 / Debt'
        else:
            interest_note = 'kein Zinsaufwand verfügbar'
    if debt_usd > 0 and interest_ttm > 0:
        kd = (interest_ttm * fx) / debt_usd
        kd_source = f'{interest_note} ({kd:.2%})'
        if kd > 0.25:
            notes.append(f'Fremdkapitalkosten rechnerisch hoch: {kd:.2%} (Zinsaufwand / Debt)')
    else:
        kd = rf + FALLBACK_SPREAD
        kd_source = f'Fallback: rf + 1,5% = {kd:.2%} ({interest_note})'
        if debt_usd > 0:
            notes.append('Fremdkapitalkosten: Fallback rf + 1,5% (kein Zinsaufwand verfügbar)')
    total_cap = market_cap + debt_usd
    if total_cap <= 0:
        raise ValueError(f'{ticker}: invalid capital structure')
    e_weight = market_cap / total_cap
    d_weight = debt_usd / total_cap
    wacc = e_weight * ke + d_weight * kd * (1 - tax_rate)

    fcf_margin = ebit_margin * (1 - tax_rate) + dna_pct - capex_pct + nwc_pct
    solved_g, _, status = solve_growth(base_rev, ebit_margin, tax_rate, dna_pct,
                                       capex_pct, nwc_pct, wacc, shares,
                                       current_price, net_debt)
    if ebit_missing:
        solved_g = None
        status = 'KEINE LÖSUNG: Operating Profit/EBIT fehlt (Finanzsektor)'
    if solved_g is not None:
        model_tev = base_rev * fcf_margin * (
            sum((1 + solved_g) ** t / (1 + wacc) ** (t - 0.5) for t in range(1, FORECAST_YEARS + 1))
            + ((1 + solved_g) ** FORECAST_YEARS) * (1 + TERM_G)
            / ((wacc - TERM_G) * (1 + wacc) ** (FORECAST_YEARS - 0.5))
        )
        model_equity = model_tev - net_debt
        model_price = model_equity / shares
    else:
        model_price = None

    # Alternative scenario: latest TTM drivers, WACC consistent with alt tax
    alt_tax = tax_last
    alt_wacc = e_weight * ke + d_weight * kd * (1 - alt_tax)
    alt_fcf_margin = ebit_margin_last * (1 - alt_tax) + dna_last - capex_last + nwc_last
    alt_g, _, alt_status = solve_growth(base_rev, ebit_margin_last, alt_tax,
                                        dna_last, capex_last, nwc_last, alt_wacc,
                                        shares, current_price, net_debt)
    if ebit_missing:
        alt_g = None
        alt_status = 'KEINE LÖSUNG: Operating Profit/EBIT fehlt (Finanzsektor)'

    # Model / data-quality notes
    if n < 20:
        notes.append(f'Historie: {n} Quartale (weniger als 5 Jahre)')
    if reporting_ccy != 'USD':
        notes.append(f'Berichtswährung {reporting_ccy}: Finanzdaten in Mio. {reporting_ccy}; '
                     f'Umrechnung in USD mit FX {fx:.6f} USD/{reporting_ccy} (2026-12-15) für '
                     f'Basisumsatz, Debt und Cash im Model')
    if ticker in ('SHOP', 'TRI'):
        notes.append('SHOP/TRI: Perplexity-RATIOS führt Kurs/Marktcap in CAD; Finanzdaten sind in USD. '
                     'Modell nutzt yfinance-USD-Kurs und USD-Finanzdaten.')
    if ticker == 'SNDK':
        notes.append('SNDK: yfinance meldet Split 8:1 am 2026-11-20, Kurshistorie/Aktienzahl sind '
                     f'dazu inkonsistent (keine 8x-Anpassung); Modell nutzt berichtete verwässerte '
                     f'Aktien und yfinance-Schlusskurs {current_price:.2f} USD.')
    if ticker in ('FDX', 'FDXF', 'FERG'):
        notes.append('Datenqualität: Perplexity-Workbook enthält gemischte Fiskal-/Kalenderdaten; '
                     'TTM-Fenster und Margen können dadurch verzerrt sein.')
    if solved_g is not None:
        if solved_g > 1.0:
            notes.append(f'Modellhinweis: implizierter 5J-CAGR {solved_g:.1%} (>100%) — '
                         f'Extrapolation bei niedriger FCFF-Marge ({fcf_margin:.2%}); als Extremszenario lesen.')
        if 0 < fcf_margin < 0.02:
            notes.append(f'Modellhinweis: FCFF-Marge nur {fcf_margin:.2%} (<2%) — '
                         f'impliziertes Wachstum sehr sensitiv auf Annahmen.')
    else:
        notes.append('Keine Lösung: Das WSP-Modell mit konstanten Annahmen kann bei FCFF-Marge <= 0 '
                     '(oder WACC <= Terminal Growth) keinen positiven TEV erzeugen. '
                     'F6 = 0/n/a; alle Formeln bleiben nachvollziehbar.')

    # Remove duplicate notes while preserving order
    seen = set()
    notes_clean = []
    for s in notes:
        if s not in seen:
            seen.add(s)
            notes_clean.append(s)

    raw = {
        'rev': rev, 'ebit': ebit, 'pretax': pretax, 'tax': tax,
        'int_exp': int_exp, 'dil_sh': dil_sh,
        'da': da, 'capex': capex, 'cfo': cfo,
        'tca': tca, 'cash_bs': cash_bs, 'tcl': tcl,
        'std': std, 'cpltd': cpltd, 'cplease': cplease,
        'ks_cash': ks_cash, 'ks_debt': ks_debt,
        'nwc': nwc,
    }

    res = {
        'ticker': ticker,
        'name': m['name'],
        'isin': m.get('isin', ''),
        'file': m['file'],
        'reporting_ccy': reporting_ccy,
        'fx': fx,
        'n_quarters': n,
        'dates': inc_dates,
        'latest_fin_date': latest_fin_date,
        'price_date': price_date,
        'current_price': current_price,
        'shares': shares,
        'market_cap': market_cap,
        'debt_local': debt_local,
        'cash_local': cash_local,
        'debt_usd': debt_usd,
        'cash_usd': cash_usd,
        'net_debt': net_debt,
        'rf': rf,
        'rf_date': rf_date,
        'erp': ERP,
        'beta': beta,
        'beta_n': beta_n,
        'ke': ke,
        'kd': kd,
        'kd_source': kd_source,
        'e_weight': e_weight,
        'd_weight': d_weight,
        'wacc': wacc,
        'base_rev_local': base_rev_local,
        'base_rev': base_rev,
        'ebit_margin': ebit_margin,
        'ebit_margin_last': ebit_margin_last,
        'margin_n': margin_n,
        'margin_total': margin_total,
        'tax_rate': tax_rate,
        'tax_last': tax_last,
        'tax_n': tax_n,
        'tax_note': tax_note,
        'dna_pct': dna_pct,
        'dna_last': dna_last,
        'dna_n': dna_info['n'],
        'dna_total': dna_info['total'],
        'dna_fallback': dna_info['fallback'],
        'dna_note': dna_info['note'] or (
            f'Ø TTM D&A/Umsatz aus {dna_info["n"]} von {dna_info["total"]} TTM-Fenstern'),
        'capex_pct': capex_pct,
        'capex_last': capex_last,
        'capex_n': capex_info['n'],
        'capex_total': capex_info['total'],
        'capex_fallback': capex_info['fallback'],
        'capex_note': capex_info['note'] or (
            f'Ø TTM |CapEx|/Umsatz aus {capex_info["n"]} von {capex_info["total"]} TTM-Fenstern'),
        'dna_capex': dna_capex,
        'dna_capex_last': dna_capex_last,
        'nwc_pct': nwc_pct,
        'nwc_last': nwc_last,
        'nwc_n': nwc_n,
        'nwc_total': nwc_total,
        'nwc_note': nwc_note,
        'fcf_margin': fcf_margin,
        'alt_fcf_margin': alt_fcf_margin,
        'alt_tax': alt_tax,
        'alt_wacc': alt_wacc,
        'alt_status': alt_status,
        'alt_g': alt_g,
        'terminal_g': TERM_G,
        'forecast_years': FORECAST_YEARS,
        'solved_g': solved_g,
        'status': status,
        'model_price': model_price,
        'notes': notes_clean,
        'raw': raw,
    }
    return res


# =====================================================================
# EXCEL HELPERS
# =====================================================================

def setup_sheet(ws, tab_color=None, width_map=None, landscape=False):
    ws.sheet_view.showGridLines = False
    if tab_color:
        ws.sheet_properties.tabColor = tab_color
    if width_map:
        for col, w in width_map.items():
            ws.column_dimensions[col].width = w
    if landscape:
        ws.page_setup.orientation = 'landscape'
        ws.page_setup.fitToWidth = 1
        ws.sheet_properties.pageSetUpPr.fitToPage = True


def merged_cell(ws, range_str, value, font=None, fill=None, align=None, border=None, fmt=None):
    ws.merge_cells(range_str)
    first = range_str.split(':')[0]
    cell = ws[first]
    cell.value = value
    if font:
        cell.font = font
    if fill:
        cell.fill = fill
    if align:
        cell.alignment = align
    if border:
        cell.border = border
    if fmt:
        cell.number_format = fmt
    return cell


def style_section(ws, row, text, first_col='B', last_col='F'):
    rng = f'{first_col}{row}:{last_col}{row}'
    merged_cell(ws, rng, text, font=FONT_SECTION, fill=FILL_LIGHT_BLUE,
                align=Alignment(vertical='center', horizontal='left', indent=1))
    ws.row_dimensions[row].height = 18


def write_cell(ws, coord, value, font=None, fill=None, fmt=None, align=None,
               border=None, wrap=False):
    c = ws[coord]
    c.value = value
    if font:
        c.font = font
    if fill:
        c.fill = fill
    if fmt:
        c.number_format = fmt
    if align or wrap:
        c.alignment = align or Alignment(wrap_text=wrap, vertical='top')
    if border:
        c.border = border
    return c


def set_notes_sheet_paragraph(ws, row, text, cols='B:C', height=None, indent=0):
    rng = f'B{row}:C{row}'
    ws.merge_cells(rng)
    c = ws[f'B{row}']
    c.value = text
    c.font = Font(name='Arial', size=10, color=TEXT_DARK)
    c.alignment = Alignment(wrap_text=True, vertical='top', indent=indent)
    if height is None:
        height = max(16, math.ceil(max(len(text), 1) / 130.0) * 15 + 3)
    ws.row_dimensions[row].height = height
    return row + 1


# =====================================================================
# WORKBOOK SHEETS
# =====================================================================

def write_cover(wb, res):
    ws = wb.active
    ws.title = 'Cover'
    setup_sheet(ws, tab_color=NAVY,
                width_map={'A': 2, 'B': 30, 'C': 20, 'D': 20, 'E': 20, 'F': 20, 'G': 20, 'H': 2})

    merged_cell(ws, 'B2:G5',
                f'REVERSE DCF MODEL\n{res["ticker"]} — {res["name"]}',
                font=Font(name='Arial', size=20, bold=True, color=WHITE),
                fill=FILL_NAVY,
                align=Alignment(horizontal='center', vertical='center', wrap_text=True))
    for r in range(2, 6):
        ws.row_dimensions[r].height = 22
    merged_cell(ws, 'B6:G6',
                'Wall Street Prep Template · 5-Jahres-Prognose · Mid-Year-Discounting · Perpetuity-Growth · CAPM-WACC',
                font=Font(name='Arial', size=9, color=WHITE), fill=FILL_BLUE,
                align=Alignment(horizontal='center', vertical='center'))
    ws.row_dimensions[6].height = 18

    style_section(ws, 8, 'KENNZAHLEN', 'B', 'G')
    rows = [
        ('Aktueller Aktienkurs (USD)', '=Inputs!C10', '$#,##0.00', None,
         f'Yahoo Finance Schlusskurs {res["price_date"]}'),
        ('Implizierter Aktienkurs (USD)',
         '=Model!L21' if res['solved_g'] is not None else 'n/a',
         '$#,##0.00' if res['solved_g'] is not None else None, None,
         'Modellwert bei gelöstem Wachstum (L21)'),
        ('Implizierter 5J-Umsatz-CAGR',
         '=Model!F6' if res['solved_g'] is not None else 'n/a',
         '0.00%' if res['solved_g'] is not None else None, None,
         'Lösung von Goal Seek: L21 = L22'),
        ('WACC', '=Inputs!C48', '0.00%', None,
         'CAPM: E×Ke + D×Kd×(1−t) nach Marktwerten/Buchwert Debt'),
        ('FCFF-Marge (konstant)', '=Inputs!C32', '0.0%', None,
         'EBIT×(1−t)+D&A−CapEx+ΔNWC; abgeleitet aus 5J-Historie'),
        ('Marktkapitalisierung (Mio. USD)', '=Inputs!C12', '#,##0.0', None,
         'Kurs × verwässerte Aktien'),
    ]
    r = 9
    for label, val, fmt, fill, note in rows:
        write_cell(ws, f'B{r}', label, font=FONT_LABEL_BOLD, border=BOTTOM_HAIR)
        merged_cell(ws, f'C{r}:D{r}', val,
                    font=FONT_FORMULA, fmt=fmt, fill=fill,
                    align=Alignment(horizontal='right'))
        merged_cell(ws, f'E{r}:G{r}', note, font=FONT_NOTE,
                    align=Alignment(horizontal='left', vertical='center', wrap_text=True))
        ws.row_dimensions[r].height = 18
        r += 1
    write_cell(ws, 'B15', 'Status', font=FONT_LABEL_BOLD, border=BOTTOM_HAIR)
    ok = res['solved_g'] is not None
    merged_cell(ws, 'C15:G15', res['status'],
                font=Font(name='Arial', size=10, bold=True, color=(GREEN_DARK if ok else ORANGE_DARK)),
                fill=FILL_GREEN if ok else FILL_ORANGE,
                align=Alignment(horizontal='left', vertical='center', wrap_text=True))
    ws.row_dimensions[15].height = 30

    style_section(ws, 17, 'DATEN & STICHTAG', 'B', 'G')
    data_rows = [
        ('Letzter Finanzdaten-Stichtag', res['latest_fin_date'], 'Perplexity quartärer Datensatz'),
        ('Kursstichtag', res['price_date'], 'Yahoo Finance Tagesdaten'),
        ('Umsatz Jahr 0 (TTM, Mio. USD)', round(res['base_rev'], 1), 'Letzte 4 Quartale, ggf. mit FX in USD umgerechnet'),
        ('Berichtswährung', res['reporting_ccy'],
         f'FX: 1 {res["reporting_ccy"]} = {res["fx"]:.6f} USD' if res['reporting_ccy'] != 'USD' else 'USD-Reporting'),
    ]
    r = 18
    for label, val, note in data_rows:
        write_cell(ws, f'B{r}', label, font=FONT_LABEL, border=BOTTOM_HAIR)
        write_cell(ws, f'C{r}', val, font=FONT_FORMULA, border=BOTTOM_HAIR)
        merged_cell(ws, f'D{r}:G{r}', note, font=FONT_NOTE,
                    align=Alignment(horizontal='left', vertical='center', wrap_text=True))
        r += 1

    style_section(ws, 23, 'WORKBOOK-STRUKTUR', 'B', 'G')
    guide = [
        ('Cover', 'Übersicht, Status und zentrale Ergebnisse'),
        ('Model', 'Reverse DCF im WSP-Layout (Live-Formeln; F6 = gelöstes 5J-Wachstum)'),
        ('Inputs', 'Daten, Treiber (5J-Ø und letztes TTM), WACC und Fallbacks'),
        ('Historical Data', 'Quartalsdaten aus Perplexity-Workbook und TTM-Formeln'),
        ('Sensitivity', 'WACC-/Terminal-Growth-Gitter und Treiber-Szenario'),
        ('Notes & Sources', 'Methodik, Quellen, Datenlücken und Einschränkungen'),
    ]
    r = 24
    for sh, desc in guide:
        write_cell(ws, f'B{r}', sh, font=FONT_LABEL_BOLD, border=BOTTOM_HAIR)
        merged_cell(ws, f'C{r}:G{r}', desc, font=FONT_SMALL, border=BOTTOM_HAIR,
                    align=Alignment(horizontal='left', vertical='center'))
        r += 1

    style_section(ws, 31, 'DISCLAIMER', 'B', 'G')
    merged_cell(ws, 'B32:G34',
                'Nur für Forschungs- und Ausbildungszwecke; keine Anlageberatung. Das Modell nutzt '
                'historische Daten und konstante Annahmen über fünf Jahre. Es zeigt, welches Umsatzwachstum '
                'bei den gesetzten Annahmen im aktuellen Kurs eingepreist ist – nicht einen fairen Wert. '
                'Datenquellen: Perplexity Financials (Quartale), Yahoo Finance (Kurse, Beta, rf, FX).',
                font=FONT_SMALL,
                align=Alignment(wrap_text=True, vertical='top'))
    for rr in range(32, 35):
        ws.row_dimensions[rr].height = 24


def write_model(wb, res):
    ws = wb.create_sheet('Model')
    setup_sheet(ws, tab_color=BLUE, landscape=True,
                width_map={'A': 2.5, 'B': 34, 'C': 2.5, 'D': 2.5, 'E': 15,
                           'F': 12, 'G': 14, 'H': 12.5, 'I': 20, 'J': 12.5,
                           'K': 12.5, 'L': 12.5})

    merged_cell(ws, 'B1:L1',
                f'{res["ticker"]} — {res["name"]}  |  Reverse DCF (Wall Street Prep Template)',
                font=Font(name='Arial', size=10, bold=True, color=NAVY),
                fill=FILL_LIGHT_GRAY,
                align=Alignment(horizontal='left', vertical='center', indent=1))
    ws.row_dimensions[1].height = 18

    write_cell(ws, 'B2', 'Reverse DCF Model',
               font=Font(name='Arial', size=16, bold=True, color=NAVY))
    write_cell(ws, 'B3', '($ in millions, USD)', font=Font(name='Arial', size=10, italic=True, color=TEXT_GRAY))

    # --- Header row: year 0..5, exact WSP cells G3:L3 ---
    for col in range(7, 13):
        cell = ws.cell(row=3, column=col)
        cell.number_format = '0'
        cell.font = FONT_LABEL_BOLD
        cell.alignment = Alignment(horizontal='center')
        cell.fill = FILL_LIGHT_BLUE
        cell.border = BORDER_THIN
    ws['G3'] = 0
    for col in range(8, 13):
        L = get_column_letter(col)
        prev = get_column_letter(col - 1)
        ws[f'{L}3'] = f'=+{prev}3+1'

    # --- Row 5: Revenue ---
    write_cell(ws, 'B5', 'Revenue', font=FONT_LABEL_BOLD)
    write_cell(ws, 'G5', '=Inputs!C25', font=FONT_INPUT, fill=FILL_INPUT,
               fmt='#,##0.0;(#,##0.0)', border=BOTTOM_THIN)
    for col in range(8, 13):
        L = get_column_letter(col)
        prev = get_column_letter(col - 1)
        write_cell(ws, f'{L}5', f'=+{prev}5*(1+{L}6)', font=FONT_FORMULA,
                   fmt='#,##0.0;(#,##0.0)', border=BOTTOM_THIN)

    # --- Row 6: Growth ---
    write_cell(ws, 'B6', '% Growth Rate', font=FONT_LABEL)
    write_cell(ws, 'E6', '% 5-Year CAGR', font=FONT_NOTE)
    solvable = res['solved_g'] is not None
    f6_val = res['solved_g'] if solvable else 0.0
    write_cell(ws, 'F6', f6_val,
               font=Font(name='Arial', size=10, bold=True, color=INPUT_BLUE),
               fill=(FILL_YELLOW if solvable else FILL_ORANGE),
               fmt='0.00%' if solvable else '0.00%;-0.00%;"n/a"',
               border=BORDER_THIN)
    for col in range(8, 13):
        L = get_column_letter(col)
        write_cell(ws, f'{L}6', '=+$F$6', font=FONT_FORMULA, fmt='0.00%', border=BOTTOM_HAIR)

    # --- Row 7: EBIT ---
    write_cell(ws, 'B7', 'EBIT', font=FONT_LABEL)
    for col in range(7, 13):
        L = get_column_letter(col)
        write_cell(ws, f'{L}7', f'=+{L}8*{L}5', font=FONT_FORMULA,
                   fmt='#,##0.0;(#,##0.0)', border=BOTTOM_HAIR)

    # --- Row 8: EBIT margin ---
    write_cell(ws, 'B8', '% EBIT Margin', font=FONT_LABEL)
    write_cell(ws, 'G8', '=Inputs!C26', font=FONT_INPUT, fill=FILL_INPUT,
               fmt='0.0%', border=BOTTOM_HAIR)
    for col in range(8, 13):
        L = get_column_letter(col)
        prev = get_column_letter(col - 1)
        write_cell(ws, f'{L}8', f'=+{prev}8', font=FONT_FORMULA, fmt='0.0%', border=BOTTOM_HAIR)

    # --- Row 9: Taxes ---
    write_cell(ws, 'B9', 'Less: Taxes', font=FONT_LABEL)
    write_cell(ws, 'E9', '% Tax Rate', font=FONT_NOTE)
    write_cell(ws, 'F9', '=Inputs!C27', font=FONT_INPUT, fill=FILL_INPUT,
               fmt='0.0%', border=BORDER_THIN)
    for col in range(7, 13):
        L = get_column_letter(col)
        write_cell(ws, f'{L}9', f'=-$F$9*{L}7', font=FONT_FORMULA,
                   fmt='#,##0.0;(#,##0.0)', border=BOTTOM_HAIR)

    # --- Row 10: NOPAT ---
    write_cell(ws, 'B10', 'NOPAT', font=FONT_LABEL_BOLD)
    for col in range(7, 13):
        L = get_column_letter(col)
        write_cell(ws, f'{L}10', f'=+{L}7+{L}9', font=FONT_LABEL_BOLD,
                   fmt='#,##0.0;(#,##0.0)', border=BOTTOM_HAIR)

    # --- Row 11: NOPAT margin ---
    write_cell(ws, 'B11', '% NOPAT Margin', font=FONT_LABEL)
    for col in range(7, 13):
        L = get_column_letter(col)
        write_cell(ws, f'{L}11', f'=+{L}10/{L}5', font=FONT_FORMULA,
                   fmt='0.0%', border=BOTTOM_HAIR)

    # --- Row 12: D&A ---
    write_cell(ws, 'B12', 'Plus: D&A', font=FONT_LABEL)
    write_cell(ws, 'E12', '% Capex', font=FONT_NOTE)
    write_cell(ws, 'F12', '=Inputs!C30', font=FONT_INPUT, fill=FILL_INPUT,
               fmt='#,##0%', border=BORDER_THIN)
    for col in range(7, 13):
        L = get_column_letter(col)
        write_cell(ws, f'{L}12', f'=-$F$12*{L}13', font=FONT_FORMULA,
                   fmt='#,##0.0;(#,##0.0)', border=BOTTOM_HAIR)

    # --- Row 13: Capex ---
    write_cell(ws, 'B13', 'Less: Capex', font=FONT_LABEL)
    write_cell(ws, 'E13', '% Revenue', font=FONT_NOTE)
    write_cell(ws, 'F13', '=Inputs!C29', font=FONT_INPUT, fill=FILL_INPUT,
               fmt='0.00%', border=BORDER_THIN)
    for col in range(7, 13):
        L = get_column_letter(col)
        write_cell(ws, f'{L}13', f'=-$F$13*{L}5', font=FONT_FORMULA,
                   fmt='#,##0.0;(#,##0.0)', border=BOTTOM_HAIR)

    # --- Row 14: Change in NWC ---
    write_cell(ws, 'B14', 'Less: Change in NWC', font=FONT_LABEL)
    write_cell(ws, 'E14', '% Revenue', font=FONT_NOTE)
    write_cell(ws, 'F14', '=Inputs!C31', font=FONT_INPUT, fill=FILL_INPUT,
               fmt='0.00%', border=BORDER_THIN)
    write_cell(ws, 'G14', '=$F$14*G5', font=FONT_FORMULA,
               fmt='#,##0.0;(#,##0.0)', border=BOTTOM_HAIR)
    for col in range(8, 13):
        L = get_column_letter(col)
        write_cell(ws, f'{L}14', f'=+$F$14*{L}5', font=FONT_FORMULA,
                   fmt='#,##0.0;(#,##0.0)', border=BOTTOM_HAIR)

    # --- Row 15: FCFF ---
    write_cell(ws, 'B15', 'Free Cash Flow to Firm (FCFF)', font=FONT_LABEL_BOLD)
    for col in range(7, 13):
        L = get_column_letter(col)
        write_cell(ws, f'{L}15', f'=+{L}10+SUM({L}12:{L}14)', font=FONT_LABEL_BOLD,
                   fmt='#,##0.0;(#,##0.0)', border=BORDER_THIN)

    # --- Row 16: Discount factor ---
    write_cell(ws, 'B16', 'Discount Factor', font=FONT_LABEL)
    write_cell(ws, 'E16', '% WACC', font=FONT_NOTE)
    write_cell(ws, 'F16', '=Inputs!C48', font=FONT_INPUT, fill=FILL_INPUT,
               fmt='0.00%', border=BORDER_THIN)
    for col in range(8, 13):
        L = get_column_letter(col)
        write_cell(ws, f'{L}16', f'=+COUNTA($H$3:{L}3)-0.5', font=FONT_FORMULA,
                   fmt='0.0', border=BOTTOM_HAIR)

    # --- Row 17: PV of FCFF ---
    write_cell(ws, 'B17', 'Present Value of FCFF', font=FONT_LABEL)
    for col in range(8, 13):
        L = get_column_letter(col)
        write_cell(ws, f'{L}17', f'=+{L}15/(1+$F$16)^{L}16', font=FONT_FORMULA,
                   fmt='#,##0.0;(#,##0.0)', border=BOTTOM_HAIR)

    # --- Valuation block rows 19-27 ---
    write_cell(ws, 'B19', 'Implied DCF Valuation', font=FONT_LABEL_BOLD)
    write_cell(ws, 'I19', 'Share Price Calculation', font=FONT_LABEL_BOLD)
    ws['B19'].fill = FILL_LIGHT_GRAY
    ws['I19'].fill = FILL_LIGHT_GRAY

    def label_val(label_row, label, formula, fmt='#,##0.0;(#,##0.0)',
                  bold=False, fill=None):
        write_cell(ws, f'B{label_row}', label,
                   font=FONT_LABEL_BOLD if bold else FONT_LABEL)
        write_cell(ws, f'G{label_row}', formula,
                   font=FONT_LABEL_BOLD if bold else FONT_FORMULA,
                   fmt=fmt, fill=fill, border=BOTTOM_HAIR)

    label_val(20, 'Present Value of FCFFs', '=+SUM(H17:L17)', bold=True)
    label_val(21, 'Long-Term Growth Rate', '=Inputs!C37', fmt='0.00%',
              fill=FILL_INPUT)
    label_val(22, 'Final Year FCF × (1 + g)', '=+L15*(1+G21)')
    label_val(23, 'Terminal Value in Final Year', '=+G22/(F16-G21)')
    label_val(24, 'Present Value of Terminal Value', '=+G23/(1+F16)^L16')
    label_val(25, 'Total Enterprise Value (TEV)', '=+G20+G24', bold=True)
    label_val(26, 'Less: Net Debt', '=-Inputs!C15', fill=FILL_INPUT)
    label_val(27, 'Equity Value', '=SUM(G25:G26)', bold=True)

    # Share price block
    write_cell(ws, 'I20', 'Diluted Shares Outstanding (mm)', font=FONT_LABEL)
    write_cell(ws, 'L20', '=Inputs!C11', font=FONT_INPUT, fill=FILL_INPUT,
               fmt='#,##0.0', border=BOTTOM_HAIR)
    write_cell(ws, 'I21', 'Implied Share Price', font=FONT_LABEL)
    write_cell(ws, 'L21', '=+G27/L20', font=FONT_LABEL_BOLD, fmt='$#,##0.00',
               border=BOTTOM_HAIR)
    write_cell(ws, 'I22', 'Current Market Share Price', font=FONT_LABEL)
    write_cell(ws, 'L22', '=Inputs!C10', font=FONT_INPUT, fill=FILL_INPUT,
               fmt='$#,##0.00', border=BOTTOM_HAIR)
    write_cell(ws, 'I23', 'Implied Growth Rate', font=FONT_LABEL)
    write_cell(ws, 'L23', '=+F6',
               font=FONT_LABEL_BOLD,
               fmt=('0.00%' if solvable else '0.00%;-0.00%;"n/a"'),
               border=BOTTOM_HAIR)

    # Borders for model tables
    for r in range(5, 18):
        for col in range(2, 13):
            if col in (3, 4):
                continue
            cell = ws.cell(row=r, column=col)
            if cell.value is not None:
                existing = cell.border
                cell.border = Border(left=existing.left, right=existing.right,
                                     top=existing.top, bottom=thin if r in (15, 17) else existing.bottom)

    # --- Status & diagnostics (below WSP model) ---
    write_cell(ws, 'B29', 'Solver Status:', font=FONT_LABEL_BOLD)
    merged_cell(ws, 'C29:L29', res['status'],
                font=Font(name='Arial', size=10, bold=True,
                          color=(GREEN_DARK if solvable else ORANGE_DARK)),
                fill=FILL_GREEN if solvable else FILL_ORANGE,
                align=Alignment(horizontal='left', vertical='center', wrap_text=True))
    ws.row_dimensions[29].height = 30

    write_cell(ws, 'B30', 'Goal-Seek-Check (Implied − Current Price):', font=FONT_LABEL_BOLD)
    write_cell(ws, 'C30', '=L21-L22', font=FONT_FORMULA,
               fmt='$#,##0.00;($#,##0.00)', fill=FILL_LIGHT_GRAY)
    merged_cell(ws, 'D30:L30', 'soll 0,00 (numerisch gelöst)', font=FONT_NOTE,
                align=Alignment(horizontal='left', vertical='center'))

    write_cell(ws, 'B31', 'Hinweis:', font=FONT_LABEL_BOLD)
    if solvable:
        hint = ('F6 ist die per Goal Seek (numerischer Solver in Python) gelöste 5-Jahres-Wachstumsrate; '
                'L21 = L22 (Check Zeile 30 ≈ 0). Bei Änderung der Inputs F6 über Daten → Was-wäre-wenn → '
                'Zielwertsuche (Ziel L21 = L22, Ändern F6) neu lösen.')
    else:
        hint = ('Keine Lösung: Bei nicht-positiver FCFF-Marge (oder WACC ≤ Terminal Growth) kann das '
                'WSP-Modell mit konstanten Annahmen keinen positiven TEV erzeugen. F6 ist 0/n/a; '
                'Status und Datenhinweise siehe Zeile 29 und Sheets Inputs / Notes & Sources.')
    merged_cell(ws, 'C31:L31', hint, font=FONT_SMALL,
                align=Alignment(wrap_text=True, vertical='top'))
    ws.row_dimensions[31].height = 32

    write_cell(ws, 'B32', 'Details:', font=FONT_LABEL_BOLD)
    merged_cell(ws, 'C32:L32',
                'Inputs · Historical Data · Sensitivity · Notes & Sources',
                font=FONT_NOTE, align=Alignment(horizontal='left', vertical='center'))


def write_inputs(wb, res):
    ws = wb.create_sheet('Inputs')
    setup_sheet(ws, tab_color='7F7F7F',
                width_map={'A': 2, 'B': 42, 'C': 17, 'D': 17, 'E': 14, 'F': 88})

    merged_cell(ws, 'B1:F1', f'Inputs & Annahmen — {res["ticker"]} — {res["name"]}',
                font=Font(name='Arial', size=14, bold=True, color=NAVY),
                align=Alignment(vertical='center'))
    ws.row_dimensions[1].height = 24
    merged_cell(ws, 'B2:F2',
                f'Alle Beträge in Mio. USD, sofern nicht anders angegeben · '
                f'Finanzdaten-Stichtag: {res["latest_fin_date"]} · Kursstichtag: {res["price_date"]}',
                font=FONT_NOTE, align=Alignment(vertical='center'))
    ws.row_dimensions[2].height = 16

    style_section(ws, 4, 'A. MARKT- UND KAPITALDATEN', 'B', 'F')
    for col, text in zip('BCDEF', ['Parameter', 'Basis (5J-Durchschnitt)', 'Letztes TTM', 'Einheit', 'Quelle / Herleitung']):
        write_cell(ws, f'{col}5', text, font=Font(name='Arial', size=9, bold=True, color=WHITE),
                   fill=FILL_BLUE, align=Alignment(horizontal='left' if col in 'BF' else 'center',
                                                   vertical='center', wrap_text=True),
                   border=BORDER_THIN)
    ws.row_dimensions[5].height = 28

    def row_write(r, label, c_val, d_val, unit, note,
                  c_fmt=None, d_fmt=None, c_style='input', d_style='input',
                  label_bold=False):
        write_cell(ws, f'B{r}', label,
                   font=FONT_LABEL_BOLD if label_bold else FONT_LABEL,
                   border=BOTTOM_HAIR, align=Alignment(vertical='center', wrap_text=True))
        for col, val, fmt, st in (('C', c_val, c_fmt, c_style), ('D', d_val, d_fmt, d_style)):
            if val is None:
                write_cell(ws, f'{col}{r}', None, border=BOTTOM_HAIR)
                continue
            if st == 'input':
                font, fill = FONT_INPUT, FILL_INPUT
            elif st == 'formula':
                font, fill = FONT_FORMULA, None
            else:
                font, fill = FONT_LABEL, None
            write_cell(ws, f'{col}{r}', val, font=font, fill=fill, fmt=fmt,
                       border=BOTTOM_HAIR, align=Alignment(horizontal='right', vertical='center'))
        write_cell(ws, f'E{r}', unit, font=FONT_SMALL, border=BOTTOM_HAIR,
                   align=Alignment(horizontal='center', vertical='center'))
        write_cell(ws, f'F{r}', note, font=FONT_NOTE, border=BOTTOM_HAIR,
                   align=Alignment(horizontal='left', vertical='center', wrap_text=True))
        return r + 1

    r = 6
    r = row_write(r, 'Ticker', res['ticker'], None, '', f'Index-Konstituente {CONSTITUENTS_FILE}',
                  c_style='text')
    r = row_write(r, 'Unternehmen', res['name'], None, '', f'ISIN {res["isin"]}', c_style='text')
    fx_note = ('USD-Reporting; FX = 1,000000' if res['reporting_ccy'] == 'USD' else
               f'FX-Kurs USD je {res["reporting_ccy"]}; Yahoo Finance FX Close {res["price_date"]}')
    r = row_write(r, 'Berichtswährung', res['reporting_ccy'], None, '',
                  f'Berichtswährung der Perplexity-Finanzdaten; {fx_note}', c_style='text')
    r = row_write(r, 'FX-Kurs (USD je Währung)', res['fx'], None, 'USD/CCY',
                  f'1 {res["reporting_ccy"]} = {res["fx"]:.6f} USD (Stichtag {res["price_date"]}); Quelle: data/market/fx_rates.csv',
                  c_fmt='0.000000')
    r = row_write(r, 'Aktueller Aktienkurs', res['current_price'], None, 'USD',
                  f'Yahoo Finance Schlusskurs {res["price_date"]}; {OHLC_REL}/{res["ticker"]}.csv',
                  c_fmt='$#,##0.00')
    r = row_write(r, 'Verwässerte Aktien', res['shares'], None, 'Mio.',
                  f'Diluted Weighted Average Shares Outstanding, {res["latest_fin_date"]}',
                  c_fmt='#,##0.0')
    r = row_write(r, 'Marktkapitalisierung', '=C10*C11', None, 'Mio. USD',
                  'Kurs × verwässerte Aktien', c_fmt='#,##0.0', c_style='formula')
    r = row_write(r, 'Gesamtverschuldung', res['debt_usd'], None, 'Mio. USD',
                  f'KEY_STATS "+ Debt" ({res["debt_local"]:,.1f} {res["reporting_ccy"]} Mio.) × FX',
                  c_fmt='#,##0.0')
    r = row_write(r, 'Zahlungsmittel', res['cash_usd'], None, 'Mio. USD',
                  f'KEY_STATS "- Cash" ({res["cash_local"]:,.1f} {res["reporting_ccy"]} Mio.) × FX',
                  c_fmt='#,##0.0')
    r = row_write(r, 'Nettofinanzverschuldung', '=C13-C14', None, 'Mio. USD',
                  'Gesamtverschuldung − Zahlungsmittel; positiv = Netto-Schuld, negativ = Netto-Cash',
                  c_fmt='#,##0.0', c_style='formula')
    r = row_write(r, 'Risikofreier Zins (rf)', res['rf'], None, '%',
                  f'^TNX (10J US Treasury) Close {res["rf_date"]} ÷ 100',
                  c_fmt='0.00%')
    r = row_write(r, 'Marktrisikoprämie (ERP)', res['erp'], None, '%',
                  'Annahme 5,0% (Standard-ERP; Input, änderbar)',
                  c_fmt='0.00%')
    r = row_write(r, 'Beta (5J täglich vs. S&P 500)', res['beta'], None, 'x',
                  f'Regression Tagesrenditen Adj Close gegen S&P 500; {res["beta_n"]} gemeinsame Renditepaare',
                  c_fmt='0.00')
    r = row_write(r, 'Eigenkapitalkosten (Ke)', '=C16+C18*C17', None, '%',
                  'CAPM: rf + Beta × ERP', c_fmt='0.00%', c_style='formula')
    r = row_write(r, 'Fremdkapitalkosten vor Steuern (Kd)', res['kd'], None, '%',
                  res['kd_source'], c_fmt='0.00%')
    r = row_write(r, 'Fremdkapitalkosten nach Steuern', '=C20*(1-C27)', None, '%',
                  'Kd × (1 − Steuerquote Basis)', c_fmt='0.00%', c_style='formula')
    assert r == 22, r

    style_section(ws, 23, 'B. OPERATIVE TREIBER (TTM-FENSTER; BASIS = 5J-DURCHSCHNITT)', 'B', 'F')
    for col, text in zip('BCDEF', ['Parameter', 'Basis (5J-Durchschnitt)', 'Letztes TTM', 'Einheit', 'Quelle / Herleitung']):
        write_cell(ws, f'{col}24', text, font=Font(name='Arial', size=9, bold=True, color=WHITE),
                   fill=FILL_BLUE, align=Alignment(horizontal='left' if col in 'BF' else 'center',
                                                   vertical='center', wrap_text=True),
                   border=BORDER_THIN)
    ws.row_dimensions[24].height = 28
    r = 25
    r = row_write(r, 'Umsatz TTM (Jahr 0)', res['base_rev'], None, 'Mio. USD',
                  (f'Letzte 4 Quartale ({res["base_rev_local"]:,.1f} Mio. {res["reporting_ccy"]} × FX {res["fx"]:.6f}); Stichtag {res["latest_fin_date"]}'
                   if res['reporting_ccy'] != 'USD' else
                   f'Summe der letzten 4 Quartale; Stichtag {res["latest_fin_date"]}'),
                  c_fmt='#,##0.0')
    # overwrite row 25 D note
    write_cell(ws, 'D25', None, border=BOTTOM_HAIR)
    r = row_write(r, 'EBIT-Marge', res['ebit_margin'], res['ebit_margin_last'], '%',
                  f'Ø TTM-EBIT/TTM-Umsatz über {res["margin_n"]} TTM-Fenster; Letztes TTM = letzte 4 Quartale',
                  c_fmt='0.00%', d_fmt='0.00%')
    r = row_write(r, 'Steuerquote', res['tax_rate'], res['tax_last'], '%',
                  f'{res["tax_note"]}; letztes TTM nur falls positiv und 0–60%, sonst Basis',
                  c_fmt='0.00%', d_fmt='0.00%')
    r = row_write(r, 'D&A % Umsatz', res['dna_pct'], res['dna_last'], '%',
                  res['dna_note'], c_fmt='0.00%', d_fmt='0.00%')
    r = row_write(r, 'CapEx % Umsatz', res['capex_pct'], res['capex_last'], '%',
                  res['capex_note'], c_fmt='0.00%', d_fmt='0.00%')
    r = row_write(r, 'D&A als % von CapEx (F12)', '=IF(C29=0,0,C28/C29)', '=IF(D29=0,0,D28/D29)',
                  '% v. CapEx',
                  'WSP F12: D&A = % Capex × Capex; = D&A%Umsatz / CapEx%Umsatz (projektionsäquivalent)',
                  c_fmt='#,##0%', d_fmt='#,##0%', c_style='formula', d_style='formula')
    r = row_write(r, 'ΔNWC in % Umsatz (F14)', res['nwc_pct'], res['nwc_last'], '% Umsatz',
                  f'{res["nwc_note"]}; Vorzeichen wie WSP: negativ = Cash-Abfluss durch NWC-Anstieg',
                  c_fmt='0.00%', d_fmt='0.00%')
    r = row_write(r, 'FCFF-Marge (abgeleitet)', '=C26*(1-C27)+C28-C29+C31',
                  '=D26*(1-D27)+D28-D29+D31', '%',
                  'EBIT×(1−t) + D&A − CapEx + ΔNWC; keine separate Annahme',
                  c_fmt='0.00%', d_fmt='0.00%', c_style='formula', d_style='formula')
    r = row_write(r, 'Historie (Quartale)', res['n_quarters'], None, 'Quartale',
                  'Verfügbare Quartale im Perplexity-Workbook', c_fmt='0')
    assert r == 34, r

    style_section(ws, 35, 'C. MODELLPARAMETER (WSP-TEMPLATE)', 'B', 'F')
    r = 36
    r = row_write(r, 'Prognosejahre', res['forecast_years'], None, 'Jahre',
                  'WSP-Template: 5 Jahre konstantes Umsatzwachstum', c_fmt='0')
    r = row_write(r, 'Terminal Growth (g)', res['terminal_g'], None, '%',
                  'WSP-Template: 2,5% Perpetuity Growth (Input, änderbar)', c_fmt='0.00%')
    r = row_write(r, 'Mid-Year-Convention', 'Ja: t − 0,5', None, '',
                  'WSP-Template: H16:L16 = COUNTA($H$3:H3) − 0,5', c_style='text')
    r = row_write(r, 'Solver-Status', res['status'], None, '',
                  'Status der numerischen Lösung (Zielwertsuche L21 = L22)', c_style='status')
    r = row_write(r, 'Lösungsvariable F6 (5J-CAGR)', res['solved_g'] if solvable(res) else 'n/a',
                  None, '%' if solvable(res) else '',
                  'Numerisch gelöst (Brentq; entspricht Excel-Zielwertsuche); in Model!F6 übernommen',
                  c_fmt='0.00%' if solvable(res) else None,
                  c_style='input' if solvable(res) else 'status')
    r = row_write(r, 'Implied Share Price (Modell)', res['model_price'] if solvable(res) else 'n/a',
                  None, 'USD' if solvable(res) else '',
                  'G27 / L20; Kontrolle gegen aktuellen Kurs',
                  c_fmt='$#,##0.00' if solvable(res) else None,
                  c_style='formula' if solvable(res) else 'status')
    r = row_write(r, 'Aktueller Kurs (Kontrolle)', '=C10', None, 'USD',
                  'muss bei gelöstem F6 dem implizierten Kurs entsprechen',
                  c_fmt='$#,##0.00', c_style='formula')
    # Statuszeile zusammenführen und farblich markieren
    ws.merge_cells('C39:E39')
    ws['C39'].alignment = Alignment(horizontal='left', vertical='center', wrap_text=True)
    if solvable(res):
        ws['C39'].font = Font(name='Arial', size=9, bold=True, color=GREEN_DARK)
        ws['C39'].fill = FILL_GREEN
    else:
        ws['C39'].font = Font(name='Arial', size=9, bold=True, color=ORANGE_DARK)
        ws['C39'].fill = FILL_ORANGE
    ws.row_dimensions[39].height = 24
    merged_cell(ws, 'C43:F43',
                'Mechanik: konstante Treiber in Jahren 1–5 · Perpetuity-Growth-Terminal-Value · '
                'Mid-Year-Discounting · EV→Equity-Bridge (Less: Net Debt)',
                font=FONT_SMALL, fill=FILL_LIGHT_GRAY,
                align=Alignment(vertical='center', wrap_text=True))
    ws.row_dimensions[43].height = 20
    assert r == 43, r

    style_section(ws, 45, 'D. WACC-BERECHNUNG (CAPM)', 'B', 'F')
    r = 46
    r = row_write(r, 'Eigenkapitalgewicht E/(D+E)', '=IF(C12+C13=0,0,C12/(C12+C13))', None, '%',
                  'Marktwert Eigenkapital / (Marktwert EK + Buchwert Debt)',
                  c_fmt='0.0%', c_style='formula')
    r = row_write(r, 'Fremdkapitalgewicht D/(D+E)', '=IF(C12+C13=0,0,C13/(C12+C13))', None, '%',
                  'Buchwert Debt / (Marktwert EK + Buchwert Debt)',
                  c_fmt='0.0%', c_style='formula')
    r = row_write(r, 'WACC', '=C46*C19+C47*C21', None, '%',
                  'Model F16: E×Ke + D×Kd×(1−t), gewichtet',
                  c_fmt='0.00%', c_style='formula')
    assert r == 49, r

    style_section(ws, 50, 'E. DATENHINWEISE, FALLBACKS & QUALITÄT', 'B', 'F')
    all_notes = list(res['notes'])
    if not all_notes:
        all_notes = ['Keine Fallbacks erforderlich; alle Treiber aus verfügbaren TTM-Fenstern.']
    r = 52
    for note in all_notes:
        merged_cell(ws, f'B{r}:F{r}', f'• {note}', font=FONT_SMALL,
                    align=Alignment(wrap_text=True, vertical='top'))
        ws.row_dimensions[r].height = max(15, math.ceil(len(note) / 110.0) * 14 + 3)
        r += 1


def solvable(res):
    return res['solved_g'] is not None


def write_historical(wb, res):
    ws = wb.create_sheet('Historical Data')
    setup_sheet(ws, tab_color='7F7F7F', landscape=True,
                width_map={'A': 2, 'B': 42, **{get_column_letter(c): 11.5 for c in range(3, 23)}})
    dates = res['dates']
    n = len(dates)
    cols = [get_column_letter(3 + i) for i in range(n)]
    first_c, last_c = cols[0], cols[-1]
    raw = res['raw']

    merged_cell(ws, f'B1:{last_c}1',
                f'Historical Data — {res["ticker"]} — {res["name"]}',
                font=Font(name='Arial', size=14, bold=True, color=NAVY),
                align=Alignment(vertical='center'))
    ws.row_dimensions[1].height = 22
    merged_cell(ws, f'B2:{last_c}2',
                f'Quartalsdaten aus {res["file"]} · Berichtswährung: {res["reporting_ccy"]} (Mio.) · '
                f'Stichtag: {res["latest_fin_date"]} · leere Zellen = Quellwert "-" (nicht berichtet)',
                font=FONT_NOTE, align=Alignment(vertical='center', wrap_text=True))
    ws.row_dimensions[2].height = 26

    def section_bar(row, text):
        merged_cell(ws, f'B{row}:{last_c}{row}', text, font=FONT_SECTION,
                    fill=FILL_LIGHT_BLUE, align=Alignment(vertical='center', indent=1))
        ws.row_dimensions[row].height = 18

    # Row 4 header dates
    write_cell(ws, 'B4', 'Position / Quartal (Berichtswährung, Mio.)',
               font=Font(name='Arial', size=9, bold=True, color=WHITE),
               fill=FILL_BLUE, align=Alignment(vertical='center', wrap_text=True))
    for i, col in enumerate(cols):
        c = ws[f'{col}4']
        c.value = dates[i].to_pydatetime()
        c.number_format = 'DD.MM.YYYY'
        c.font = Font(name='Arial', size=9, bold=True, color=WHITE)
        c.fill = FILL_BLUE
        c.alignment = Alignment(horizontal='center', vertical='center')
        c.border = BORDER_THIN
    ws['B4'].border = BORDER_THIN
    ws.row_dimensions[4].height = 28

    def write_data_row(row, label, key, fmt='#,##0.0;(#,##0.0)', italic_if_empty=False,
                       zero_missing_optional=False):
        write_cell(ws, f'B{row}', label, font=FONT_SMALL,
                   border=BOTTOM_HAIR, align=Alignment(vertical='center', wrap_text=True))
        arr = raw[key]
        has_any = False
        for i, col in enumerate(cols):
            v = arr[i] if i < len(arr) else np.nan
            if np.isfinite(v):
                has_any = True
                write_cell(ws, f'{col}{row}', float(v), font=FONT_SMALL, fmt=fmt,
                           border=BOTTOM_HAIR, align=Alignment(horizontal='right'))
            else:
                write_cell(ws, f'{col}{row}', None, font=FONT_SMALL, border=BOTTOM_HAIR)
        if italic_if_empty and not has_any:
            ws[f'B{row}'].font = Font(name='Arial', size=9, italic=True, color=TEXT_GRAY)
        return has_any

    # A. Income Statement
    section_bar(5, 'A. INCOME STATEMENT')
    write_data_row(6, 'Total Revenues', 'rev')
    write_data_row(7, 'Operating Profit (EBIT)', 'ebit')
    write_data_row(8, 'Income Before Provision for Income Taxes', 'pretax')
    write_data_row(9, 'Provision for Income Taxes', 'tax')
    write_data_row(10, 'Interest Expense (wie berichtet)', 'int_exp')
    write_data_row(11, 'Diluted Weighted Average Shares Outstanding (Mio.)', 'dil_sh', fmt='#,##0')

    # B. Cash Flow
    section_bar(13, 'B. CASH FLOW')
    write_data_row(14, 'Depreciation & Amortization (wie berichtet; Treiber nutzt Betrag)', 'da')
    write_data_row(15, 'Capital Expenditure (wie berichtet; Treiber nutzt |CapEx| je Quartal)', 'capex')
    write_data_row(16, 'Cash from Operating Activities', 'cfo')

    # C. Balance Sheet
    section_bar(18, 'C. BALANCE SHEET (NWC-KOMPONENTEN; fehlende Debt-Zeilen = 0)')
    write_data_row(19, 'Total Current Assets', 'tca')
    write_data_row(20, 'Total Cash and Cash Equivalents', 'cash_bs')
    write_data_row(21, 'Total Current Liabilities', 'tcl')
    write_data_row(22, 'Short-Term Debt (leer = 0)', 'std', italic_if_empty=True)
    write_data_row(23, 'Current Portion of Long-Term Debt (leer = 0)', 'cpltd', italic_if_empty=True)
    write_data_row(24, 'Current Portion of Leases (leer = 0)', 'cplease', italic_if_empty=True)
    write_cell(ws, 'B25', 'Net Working Capital (NWC) [Formel]', font=Font(name='Arial', size=9, bold=True),
               border=BOTTOM_HAIR)
    for col in cols:
        ws[f'{col}25'] = (f'=IF(OR({col}19="",{col}20="",{col}21=""),"",'
                          f'({col}19-{col}20)-({col}21-N({col}22)-N({col}23)-N({col}24)))')
        for fmt_attr in ('font', 'number_format', 'border', 'alignment'):
            pass
        c = ws[f'{col}25']
        c.font = FONT_SMALL
        c.number_format = '#,##0.0;(#,##0.0)'
        c.border = BOTTOM_HAIR
        c.alignment = Alignment(horizontal='right')

    # D. TTM metrics
    section_bar(27, 'D. TTM-KENNZAHLEN & MODELLTREIBER (FORMELN; ERSTES TTM AB 4. QUARTAL)')
    ttm_rows = {
        28: ('Revenue TTM', 6, 'SUM', '#,##0.0;(#,##0.0)'),
        29: ('EBIT TTM', 7, 'SUM', '#,##0.0;(#,##0.0)'),
        31: ('Pretax Income TTM', 8, 'SUM', '#,##0.0;(#,##0.0)'),
        32: ('Provision for Income Taxes TTM', 9, 'SUM', '#,##0.0;(#,##0.0)'),
        34: ('D&A TTM (Betrag je Quartal)', 14, 'ABS_SUM', '#,##0.0;(#,##0.0)'),
        36: ('CapEx TTM (Betrag |CapEx| je Quartal)', 15, 'ABS_SUM', '#,##0.0;(#,##0.0)'),
    }
    for row, (label, src_row, mode, fmt) in ttm_rows.items():
        write_cell(ws, f'B{row}', label, font=FONT_SMALL, border=BOTTOM_HAIR)
        for i, col in enumerate(cols):
            if i >= 3:
                c0 = cols[i - 3]
                rng = f'{c0}{src_row}:{col}{src_row}'
                if mode == 'ABS_SUM':
                    ws[f'{col}{row}'] = f'=IF(COUNT({rng})=4,SUMPRODUCT(ABS({rng})),"")'
                else:
                    ws[f'{col}{row}'] = f'=IF(COUNT({rng})=4,SUM({rng}),"")'
            cell = ws[f'{col}{row}']
            cell.font = FONT_SMALL
            cell.number_format = fmt
            cell.border = BOTTOM_HAIR
            cell.alignment = Alignment(horizontal='right')
    # ratio rows
    def ttm_formula_row(row, label, formula_fn, fmt='0.00%', bold=False):
        write_cell(ws, f'B{row}', label,
                   font=Font(name='Arial', size=9, bold=bold), border=BOTTOM_HAIR)
        for i, col in enumerate(cols):
            if formula_fn is not None:
                f = formula_fn(i, col)
                if f:
                    ws[f'{col}{row}'] = f
            cell = ws[f'{col}{row}']
            cell.font = Font(name='Arial', size=9, bold=bold)
            cell.number_format = fmt
            cell.border = BOTTOM_HAIR
            cell.alignment = Alignment(horizontal='right')

    ttm_formula_row(30, 'EBIT-Marge TTM',
                    lambda i, c: f'=IF(OR({c}28="",{c}28=0,{c}29=""),"",{c}29/{c}28)' if i >= 3 else None)
    ttm_formula_row(33, 'Effektivsteuerquote TTM (nur 0–60% bei Pretax>0)',
                    lambda i, c: (f'=IF(OR({c}31="",{c}32="",{c}31<=0),"",'
                                  f'IF(AND({c}32/{c}31>=0,{c}32/{c}31<=0.6),{c}32/{c}31,""))')
                    if i >= 3 else None)
    ttm_formula_row(35, 'D&A % Umsatz TTM',
                    lambda i, c: (f'=IF(OR({c}28="",{c}28=0,{c}34=""),"",{c}34/{c}28)'
                                  if i >= 3 else None))
    ttm_formula_row(37, 'CapEx % Umsatz TTM (|CapEx|/Umsatz)',
                    lambda i, c: (f'=IF(OR({c}28="",{c}28=0,{c}36=""),"",{c}36/{c}28)'
                                  if i >= 3 else None))
    ttm_formula_row(38, 'ΔNWC 4Q (aktuelles Quartal − Vorjahresquartal)',
                    lambda i, c: (f'=IF(OR({c}25="",{cols[i-4]}25=""),"",{c}25-{cols[i-4]}25)'
                                  if i >= 4 else None), fmt='#,##0.0;(#,##0.0)')
    ttm_formula_row(39, 'ΔNWC % Umsatz TTM (WSP: −ΔNWC / Umsatz)',
                    lambda i, c: (f'=IF(OR({c}38="",{c}28="",{c}28=0),"",-{c}38/{c}28)'
                                  if i >= 4 else None), fmt='0.00%', bold=True)

    # E. KEY_STATS
    section_bar(41, 'E. KEY_STATS (BRIDGE FÜR NET DEBT)')
    write_data_row(42, '- Cash (KEY_STATS)', 'ks_cash')
    write_data_row(43, '+ Debt (KEY_STATS)', 'ks_debt')
    write_cell(ws, 'B45', 'Net Debt (KEY_STATS Debt − Cash)', font=FONT_SMALL, border=BOTTOM_HAIR)
    for col in cols:
        ws[f'{col}45'] = f'=IF(OR({col}42="",{col}43=""),"",{col}43-{col}42)'
        c = ws[f'{col}45']
        c.font = FONT_SMALL
        c.number_format = '#,##0.0;(#,##0.0)'
        c.border = BOTTOM_HAIR
        c.alignment = Alignment(horizontal='right')

    # F. Control block
    section_bar(47, 'F. KONTROLLE ZU INPUTS (FORMELN VS. BERECHNETE TREIBER)')
    header_row = 48
    for col, txt in [('B', 'Kennzahl'), ('C', '5J-Durchschnitt (Formel)'),
                     ('D', 'Letztes TTM (Formel)'), ('E', 'Gültige Fenster'),
                     ('F', f'Hinweis')]:
        write_cell(ws, f'{col}{header_row}', txt,
                   font=Font(name='Arial', size=9, bold=True, color=WHITE),
                   fill=FILL_BLUE, border=BORDER_THIN,
                   align=Alignment(horizontal='center', vertical='center', wrap_text=True))
    ws.row_dimensions[header_row].height = 26
    ws.merge_cells(f'F{header_row}:{last_c}{header_row}')
    control = [
        (49, 'EBIT-Marge', 30, '#,##0.0', res['margin_n'],
         f'Ø über {res["margin_n"]} TTM-Fenster; letztes TTM = letzte 4 Quartale'),
        (50, 'Steuerquote', 33, '#,##0.0', res['tax_n'],
         'Ø der gültigen TTM-Raten (Pretax > 0, Rate 0–60%); Fallback 21% wenn leer'),
        (51, 'D&A % Umsatz', 35, '#,##0.00', res['dna_n'],
         'Fallback-Wert in Inputs, falls keine vollständigen TTM-Fenster'),
        (52, 'CapEx % Umsatz', 37, '#,##0.00', res['capex_n'],
         'Fallback-Wert in Inputs, falls keine vollständigen TTM-Fenster'),
        (53, 'ΔNWC % Umsatz', 39, '#,##0.00', res['nwc_n'],
         'WSP-Vorzeichen: negativ = Cash-Abfluss durch NWC-Anstieg'),
    ]
    for row, label, src_row, fmt, cnt, note in control:
        write_cell(ws, f'B{row}', label, font=FONT_SMALL, border=BOTTOM_HAIR)
        write_cell(ws, f'C{row}', f'=IFERROR(AVERAGE(C{src_row}:{last_c}{src_row}),"")',
                   font=FONT_SMALL, border=BOTTOM_HAIR, fmt='0.00%' if src_row in (35, 37, 39) else '0.00%',
                   align=Alignment(horizontal='right'))
        write_cell(ws, f'D{row}', f'=IFERROR(LOOKUP(9E+307,C{src_row}:{last_c}{src_row}),"")',
                   font=FONT_SMALL, border=BOTTOM_HAIR, fmt='0.00%',
                   align=Alignment(horizontal='right'))
        write_cell(ws, f'E{row}', cnt, font=FONT_SMALL, border=BOTTOM_HAIR, fmt='0',
                   align=Alignment(horizontal='center'))
        write_cell(ws, f'F{row}', note, font=FONT_NOTE, border=BOTTOM_HAIR,
                   align=Alignment(horizontal='left', vertical='center', wrap_text=True))
        ws.merge_cells(f'F{row}:{last_c}{row}')
    merged_cell(ws, f'B55:{last_c}55',
                'Leere Zellen = Quellwert "-" (nicht berichtet). TTM = Summe der letzten 4 Quartale; '
                'NWC-Vergleich = aktuelles Quartal gegen Vorjahresquartal. Fallback-Werte bei unvollständigen '
                'Reihen stehen in Inputs / Notes & Sources.',
                font=FONT_NOTE, align=Alignment(wrap_text=True, vertical='top'))
    ws.row_dimensions[55].height = 26
    ws.freeze_panes = 'C5'


def write_sensitivity(wb, res):
    ws = wb.create_sheet('Sensitivity')
    setup_sheet(ws, tab_color='2F75B5',
                width_map={'A': 2, 'B': 28, 'C': 16, 'D': 16, 'E': 16, 'F': 16, 'G': 16,
                           'H': 44})

    merged_cell(ws, 'B1:H1', f'Sensitivity — {res["ticker"]} — {res["name"]}',
                font=Font(name='Arial', size=14, bold=True, color=NAVY),
                align=Alignment(vertical='center'))
    ws.row_dimensions[1].height = 22

    # --- Table 1: WACC x terminal growth ---
    merged_cell(ws, 'B3:G3', '1. Implied 5Y Revenue CAGR — Sensitivität WACC vs. Terminal Growth (Basis-Treiber)',
                font=FONT_SECTION, fill=FILL_LIGHT_BLUE,
                align=Alignment(vertical='center', indent=1))
    merged_cell(ws, 'B4:G4',
                'Zeilen: WACC = Basis ± 2,0%-Punkte (0,5%-Schritte) · Spalten: Terminal Growth = Basis ± 1,0%-Punkte '
                '(0,5%-Schritte) · n/a = keine Lösung (FCFF-Marge ≤ 0 oder WACC ≤ Terminal Growth).',
                font=FONT_NOTE, align=Alignment(wrap_text=True, vertical='top'))
    ws.row_dimensions[4].height = 26

    g_deltas = [-0.01, -0.005, 0.0, 0.005, 0.01]
    g_vals = [res['terminal_g'] + d for d in g_deltas]
    w_deltas = [-0.02, -0.015, -0.01, -0.005, 0.0, 0.005, 0.01, 0.015, 0.02]
    w_vals = [res['wacc'] + d for d in w_deltas]

    write_cell(ws, 'B5', 'WACC  \\  Terminal Growth', font=Font(name='Arial', size=9, bold=True, color=WHITE),
               fill=FILL_BLUE, border=BORDER_THIN,
               align=Alignment(horizontal='center', vertical='center', wrap_text=True))
    for j, g in enumerate(g_vals):
        col = get_column_letter(3 + j)
        write_cell(ws, f'{col}5', g, font=Font(name='Arial', size=9, bold=True, color=WHITE),
                   fill=FILL_BLUE, border=BORDER_THIN, fmt='0.00%',
                   align=Alignment(horizontal='center', vertical='center'))
    ws.row_dimensions[5].height = 26

    for i, w in enumerate(w_vals):
        row = 6 + i
        is_base_w = abs(w - res['wacc']) < 1e-12
        write_cell(ws, f'B{row}', w,
                   font=Font(name='Arial', size=9, bold=is_base_w),
                   fill=FILL_LIGHT_GRAY, border=BORDER_THIN, fmt='0.00%',
                   align=Alignment(horizontal='center'))
        for j, g in enumerate(g_vals):
            col = get_column_letter(3 + j)
            g_solved, _, _ = solve_growth(
                res['base_rev'], res['ebit_margin'], res['tax_rate'],
                res['dna_pct'], res['capex_pct'], res['nwc_pct'], w,
                res['shares'], res['current_price'], res['net_debt'], term_g=g)
            if g_solved is None:
                val = 'n/a'
                fmt = None
            else:
                val = g_solved
                fmt = '0.00%'
            is_base = is_base_w and abs(g - res['terminal_g']) < 1e-12
            write_cell(ws, f'{col}{row}', val,
                       font=Font(name='Arial', size=9, bold=is_base,
                                 color=(TEXT_GRAY if val == 'n/a' else TEXT_DARK)),
                       fill=(FILL_YELLOW if is_base else (FILL_GREEN if val != 'n/a' else FILL_ORANGE)),
                       border=BORDER_THIN, fmt=fmt,
                       align=Alignment(horizontal='center'))

    # --- Table 2: driver scenarios ---
    merged_cell(ws, 'B16:G16', '2. Treiber-Szenario: 5J-Durchschnitt (Basis) vs. letztes TTM',
                font=FONT_SECTION, fill=FILL_LIGHT_BLUE,
                align=Alignment(vertical='center', indent=1))
    merged_cell(ws, 'B17:G17',
                'Basis = im Model verwendetes Szenario (Ø TTM-Fenster). Letztes TTM = aktuelles 4-Quartals-Fenster; '
                'WACC im Alternativszenario mit alternativer Steuerquote. Fallbacks wie in Inputs.',
                font=FONT_NOTE, align=Alignment(wrap_text=True, vertical='top'))
    ws.row_dimensions[17].height = 26

    for col, txt in [('B', 'Parameter'), ('C', 'Basis (5J-Ø)'), ('D', 'Letztes TTM'), ('E', 'Einheit'), ('F', 'Hinweis')]:
        write_cell(ws, f'{col}18', txt, font=Font(name='Arial', size=9, bold=True, color=WHITE),
                   fill=FILL_BLUE, border=BORDER_THIN,
                   align=Alignment(horizontal='center', vertical='center', wrap_text=True))
    ws.row_dimensions[18].height = 24

    alt_g = res['alt_g']
    scenario_rows = [
        (19, 'Umsatz TTM (Jahr 0)', res['base_rev'], res['base_rev'], '#,##0.0', 'Mio. USD', 'identisch; Basisumsatz unverändert'),
        (20, 'EBIT-Marge', res['ebit_margin'], res['ebit_margin_last'], '0.00%', '%', 'Ø vs. letzte 4 Quartale'),
        (21, 'Steuerquote', res['tax_rate'], res['tax_last'], '0.00%', '%', 'Basis: Ø 0–60%; TTM: letztes Fenster falls gültig, sonst Basis'),
        (22, 'D&A % Umsatz', res['dna_pct'], res['dna_last'], '0.00%', '%', 'Fallback bei Datenlücke'),
        (23, 'CapEx % Umsatz', res['capex_pct'], res['capex_last'], '0.00%', '%', 'Fallback bei Datenlücke'),
        (24, 'D&A % CapEx (F12)', res['dna_capex'], res['dna_capex_last'], '#,##0%', '% v. CapEx', 'abgeleitet: D&A% / CapEx%'),
        (25, 'ΔNWC % Umsatz (F14)', res['nwc_pct'], res['nwc_last'], '0.00%', '%', 'WSP-Vorzeichen'),
        (26, 'FCFF-Marge', res['fcf_margin'], res['alt_fcf_margin'], '0.00%', '%', 'abgeleitet'),
        (27, 'WACC', res['wacc'], res['alt_wacc'], '0.00%', '%', 'Basis vs. alternative Steuerquote'),
        (28, 'Implied 5Y CAGR', res['solved_g'] if res['solved_g'] is not None else 'n/a',
         alt_g if alt_g is not None else 'n/a', '0.00%', '%', 'numerisch gelöst (WSP-Modell)'),
    ]
    for row, label, base_val, alt_val, fmt, unit, hint in scenario_rows:
        write_cell(ws, f'B{row}', label, font=FONT_SMALL, border=BOTTOM_HAIR,
                   align=Alignment(vertical='center', wrap_text=True))
        for col, val in (('C', base_val), ('D', alt_val)):
            is_text = isinstance(val, str)
            write_cell(ws, f'{col}{row}', val,
                       font=Font(name='Arial', size=9, bold=isinstance(val, float) and label == 'Implied 5Y CAGR' and col == 'C'),
                       fill=(FILL_PALE_BLUE if col == 'C' else None),
                       border=BOTTOM_HAIR,
                       fmt=None if is_text else fmt,
                       align=Alignment(horizontal='center'))
        write_cell(ws, f'E{row}', unit, font=FONT_SMALL, border=BOTTOM_HAIR,
                   align=Alignment(horizontal='center'))
        write_cell(ws, f'F{row}', hint, font=FONT_NOTE, border=BOTTOM_HAIR,
                   align=Alignment(horizontal='left', vertical='center', wrap_text=True))
    # status rows
    write_cell(ws, 'B29', 'Status', font=FONT_LABEL_BOLD, border=BOTTOM_HAIR)
    merged_cell(ws, 'C29:F29', res['status'], font=FONT_SMALL,
                fill=(FILL_GREEN if res['solved_g'] is not None else FILL_ORANGE),
                border=BORDER_THIN, align=Alignment(wrap_text=True, vertical='center'))
    ws.row_dimensions[29].height = 30

    merged_cell(ws, 'B31:G33',
                'Hinweis: Die Sensitivitätswerte wurden mit demselben WSP-Modell in Python numerisch gelöst '
                '(keine Excel-Datentabelle). Das Sheet Model rechnet live; nach Input-Änderungen müssen die '
                'Sensitivitätswerte mit dem Skript bzw. Goal Seek aktualisiert werden. Weitere Details und '
                'Datenlücken: Notes & Sources.',
                font=FONT_NOTE, align=Alignment(wrap_text=True, vertical='top'))
    for rr in range(31, 34):
        ws.row_dimensions[rr].height = 16


def write_notes(wb, res):
    ws = wb.create_sheet('Notes & Sources')
    setup_sheet(ws, tab_color='7F7F7F',
                width_map={'A': 2, 'B': 28, 'C': 118})

    merged_cell(ws, 'B1:C1', f'Notes & Sources — {res["ticker"]} — {res["name"]}',
                font=Font(name='Arial', size=14, bold=True, color=NAVY),
                align=Alignment(vertical='center'))
    ws.row_dimensions[1].height = 24
    merged_cell(ws, 'B2:C2',
                f'Finanzdaten-Stichtag: {res["latest_fin_date"]} · Kursstichtag: {res["price_date"]} · '
                f'Berichtswährung: {res["reporting_ccy"]} · Erstellt mit build_reverse_dcf_models.py',
                font=FONT_NOTE)
    ws.row_dimensions[2].height = 16

    def bar(row, text):
        merged_cell(ws, f'B{row}:C{row}', text, font=FONT_SECTION, fill=FILL_LIGHT_BLUE,
                    align=Alignment(vertical='center', indent=1))
        ws.row_dimensions[row].height = 18
        return row + 1

    r = 4
    r = bar(r, '1. MODELL & BERECHNUNGSLOGIK (WALL STREET PREP)')
    paras = [
        'Modell: Wall Street Prep – Reverse DCF Model. Artikel: '
        'https://www.wallstreetprep.com/knowledge/reverse-dcf-model/ (aktualisiert 15.07.2024); '
        'Original-Template: WSP-Reverse-DCF_vF.xlsx (Layout und Formeln übernommen).',
        'Prognose: 5 Jahre konstantes Umsatzwachstum (F6), EBIT-Marge, Steuerquote, D&A (% CapEx), '
        'CapEx (% Umsatz) und Change in NWC (% Umsatz) werden über die Stage 1 konstant gehalten.',
        'FCFF = EBIT × (1 − Steuerquote) + D&A − CapEx + Change in NWC (Change in NWC negativ bei '
        'NWC-Anstieg, d. h. Cash-Abfluss).',
        'Diskontierung: Mid-Year-Convention mit Diskontfaktor t − 0,5 (H16:L16 = COUNTA($H$3:H3) − 0,5). '
        'Terminal Value: Perpetuity Growth (G21 = 2,5%, Input), TV = FCFF_5 × (1+g) / (WACC − g), '
        'diskontiert mit (1+WACC)^4,5.',
        'Enterprise Value = PV der FCFFs (Jahre 1–5) + PV des Terminal Value. Equity Value = TEV − Net Debt '
        '(bzw. + Net Cash). Implied Share Price = Equity Value / verwässerte Aktien. '
        'Goal Seek: L21 = L22 durch Ändern von F6. F6 wurde in Python mit Brentq gelöst und als '
        'Zahl in Model!F6 übernommen; die Check-Zeile 30 zeigt L21 − L22 ≈ 0.',
    ]
    for p in paras:
        r = set_notes_sheet_paragraph(ws, r, '• ' + p, height=max(16, math.ceil(len(p) / 130.0) * 15 + 4))

    r += 0
    r = bar(r, '2. DATENQUELLEN')
    # shorten file path relative to project
    src_file = res['file']
    sources = [
        f'Finanzdaten (GuV, Bilanz, Cash Flow, KEY_STATS): {src_file} (Blätter KEY_STATS, '
        f'INCOME_STATEMENT, BALANCE_SHEET, CASH_FLOW). Alle Quartalsdaten wurden ohne Schätzspalten '
        f'übernommen; "-" = nicht berichtet.',
        f'Kurse: {OHLC_REL}/{res["ticker"]}.csv (Yahoo Finance, Tagesdaten, letzter Close '
        f'{res["price_date"]}); Beta gegen data/market/SP500.csv (^GSPC) über gemeinsame Tagesrenditen '
        f'der verfügbaren Historie ({res["beta_n"]} Renditepaare).',
        f'Risikofreier Zins: data/market/TNX.csv (^TNX, 10Y US Treasury), letzter Close '
        f'{res["rf_date"]}: {res["rf"]:.3%} p.a.; Marktrisikoprämie: 5,0% (Annahme/Input).',
        ('FX: data/market/fx_rates.csv, Stichtag 2026-12-15; für dieses Unternehmen: '
         f'1 {res["reporting_ccy"]} = {res["fx"]:.6f} USD.'
         if res['reporting_ccy'] != 'USD' else
         'FX: USD-Reporting, keine Umrechnung erforderlich (FX = 1,000000).'),
        f'Index-Konstituenten: {CONSTITUENTS_FILE} ({CONSTITUENTS_NOTE}).',
    ]
    for p in sources:
        r = set_notes_sheet_paragraph(ws, r, '• ' + p, height=max(16, math.ceil(len(p) / 130.0) * 15 + 4))

    r = bar(r, '3. METHODIK DER TREIBER & WACC')
    method = [
        'Umsatz Jahr 0: Summe der letzten vier Quartale (TTM) zum Stichtag; bei nicht-USD-Reporting '
        'mit FX-Stichtagskurs in USD umgerechnet. Alle Bewertungsgrößen im Model sind Mio. USD.',
        'Operative Treiber (Basis): arithmetischer Durchschnitt über alle vollständigen rollierenden '
        'TTM-Fenster der verfügbaren Historie (i. d. R. 5 Jahre / 17 Fenster). Das Alternativszenario '
        '"Letztes TTM" verwendet das letzte 4-Quartals-Fenster; beide Werte stehen in Inputs und Sensitivity.',
        'EBIT-Marge = TTM Operating Profit / TTM Revenue. Steuerquote = TTM Provision for Income Taxes / '
        'TTM Pretax Income, nur Fenster mit Pretax > 0 und Rate 0–60%; Fallback 21%, wenn kein Fenster gültig.',
        'D&A % Umsatz = Ø TTM D&A / TTM Revenue. CapEx % Umsatz = Ø TTM |Capital Expenditure| / TTM Revenue. '
        'D&A und CapEx werden je Quartal als Betrag (|Wert|) behandelt, damit vereinzelte Vorzeichenfehler in den '
        'Quelldaten die Treiber nicht verzerren. '
        'Für das WSP-Feld F12 "D&A as % of CapEx" wird der Quotient D&A % Umsatz / CapEx % Umsatz verwendet; '
        'damit entspricht die projizierte D&A in jedem Jahr der D&A-Intensität (D&A = F12 × CapEx, Capex negativ).',
        'NWC = (Total Current Assets − Total Cash and Cash Equivalents) − (Total Current Liabilities − '
        'Short-Term Debt − Current Portion of Long-Term Debt − Current Portion of Leases). Fehlende '
        'Debt-/Lease-Zeilen werden als 0 behandelt. ΔNWC % Umsatz = Ø [−(NWC_t − NWC_{t−4}) / Revenue_TTM_t]; '
        'negativ = Cash-Abfluss durch NWC-Aufbau (WSP-Vorzeichen).',
        'WACC: Ke = rf + Beta × ERP; Beta = Cov(Stock-Rendite, S&P-500-Rendite) / Var(S&P-500-Rendite) aus '
        'täglichen Adj-Close-Renditen; Mindestzahl 60 Renditen, sonst Beta = 1,0. Kd = TTM Zinsaufwand / '
        'Buchwert Debt (aus KEY_STATS "+ Debt"); falls kein Zinsaufwand verfügbar: Fallback rf + 1,5%. '
        'Gewichte: Marktkapitalisierung (Kurs × verwässerte Aktien) und Buchwert Debt; Steuerschild mit '
        'Basis-Steuerquote. WACC = E/(D+E)×Ke + D/(D+E)×Kd×(1−t).',
        'Modellgrenze: Bei konstanter FCFF-Marge ≤ 0 (oder WACC ≤ Terminal Growth) ist mit dem WSP-Modell '
        'kein positiver Enterprise Value darstellbar; dann wird keine Wachstumsrate gelöst (F6 = 0 / n/a, '
        'Status "KEINE LÖSUNG", Formeln bleiben vollständig sichtbar).',
    ]
    for p in method:
        r = set_notes_sheet_paragraph(ws, r, '• ' + p, height=max(16, math.ceil(len(p) / 130.0) * 15 + 4))

    r = bar(r, '4. UNTERNEHMENSSPEZIFISCHE HINWEISE, FALLBACKS & DATENQUALITÄT')
    if not res['notes']:
        r = set_notes_sheet_paragraph(ws, r, '• Keine Fallbacks oder besonderen Datenhinweise für dieses Unternehmen.')
    else:
        for p in res['notes']:
            r = set_notes_sheet_paragraph(ws, r, '• ' + p, height=max(16, math.ceil(len(p) / 130.0) * 15 + 4))

    r = bar(r, '5. WICHTIGE EINSCHRÄNKUNGEN')
    limits = [
        'Das Modell prognostiziert nicht die tatsächliche Zukunft, sondern zeigt das bei den gesetzten '
        'Annahmen implizit im Kurs eingepreiste 5-Jahres-Umsatzwachstum. Andere Annahmen (Margen, WACC, '
        'Terminal Growth, NWC) führen zu anderen implizierten Wachstumsraten.',
        'Konstante Treiber über 5 Jahre ignorieren Zyklizität, Skaleneffekte, Margin-Expansion, '
        'SBC/Verwässerung, Restrukturierungen und steuerliche Einmaleffekte. Historische Durchschnitte '
        'sind keine Prognose.',
        'Datenlücken in den Perplexity-Workbooks (insbesondere CapEx/D&A bei einzelnen Unternehmen) '
        'können die Treiber verzerren; die verwendeten Fallbacks sind oben dokumentiert.',
        'Der 5-Jahres-Beta-Schätzer nutzt die verfügbare Kurshistorie (bei jungen Unternehmen kürzer); '
        'CAPM ist eine vereinfachte Eigenkapitalkosten-Schätzung. Kein Anlage- oder Anlageberatungscharakter.',
    ]
    for p in limits:
        r = set_notes_sheet_paragraph(ws, r, '• ' + p, height=max(16, math.ceil(len(p) / 130.0) * 15 + 4))


def build_workbook(res, out_path):
    wb = Workbook()
    wb.properties.title = f'{res["ticker"]} Reverse DCF Model'
    wb.properties.creator = 'Reverse DCF Builder'
    wb.properties.description = 'Wall Street Prep-style Reverse DCF model'
    wb.calculation.calcMode = 'auto'
    wb.calculation.fullCalcOnLoad = True
    wb.calculation.forceFullCalc = True

    write_cover(wb, res)
    write_model(wb, res)
    write_inputs(wb, res)
    write_historical(wb, res)
    write_sensitivity(wb, res)
    write_notes(wb, res)

    # Print setup: landscape, fit all columns on one page width (screen view unchanged)
    for ws in wb.worksheets:
        ws.sheet_view.zoomScale = 100
        ws.page_setup.orientation = 'landscape'
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 0
    wb.save(out_path)


# =====================================================================
# SUMMARY
# =====================================================================

def build_summary(results):
    cols = [
        'ticker', 'company', 'status', 'implied_5y_cagr', 'implied_5y_cagr_last_ttm',
        'current_price_usd', 'implied_share_price_usd', 'wacc', 'wacc_last_ttm',
        'ebit_margin_base', 'ebit_margin_last', 'tax_rate_base', 'tax_rate_last',
        'dna_pct_base', 'dna_pct_last', 'capex_pct_base', 'capex_pct_last',
        'dna_capex_base', 'dna_capex_last', 'nwc_pct_base', 'nwc_pct_last',
        'fcf_margin_base', 'fcf_margin_last', 'beta', 'beta_obs', 'rf', 'erp', 'ke', 'kd',
        'reporting_ccy', 'fx_usd_per_ccy', 'base_revenue_ttm_usd_m', 'diluted_shares_m',
        'total_debt_usd_m', 'cash_usd_m', 'net_debt_usd_m', 'market_cap_usd_m',
        'terminal_growth', 'forecast_years', 'latest_fin_date', 'price_date', 'n_quarters',
        'ebit_windows', 'tax_windows', 'dna_windows', 'capex_windows', 'nwc_windows',
        'cost_of_debt_source', 'notes', 'file'
    ]
    rows = []
    for r in results:
        out_path = os.path.join('reverse_dcf_models', f'{r["ticker"]}_Reverse_DCF.xlsx')
        rows.append({
            'ticker': r['ticker'], 'company': r['name'], 'status': r['status'],
            'implied_5y_cagr': r['solved_g'] if r['solved_g'] is not None else '',
            'implied_5y_cagr_last_ttm': r['alt_g'] if r['alt_g'] is not None else '',
            'current_price_usd': r['current_price'], 'implied_share_price_usd': r['model_price'] if r['model_price'] is not None else '',
            'wacc': r['wacc'], 'wacc_last_ttm': r['alt_wacc'],
            'ebit_margin_base': r['ebit_margin'], 'ebit_margin_last': r['ebit_margin_last'],
            'tax_rate_base': r['tax_rate'], 'tax_rate_last': r['tax_last'],
            'dna_pct_base': r['dna_pct'], 'dna_pct_last': r['dna_last'],
            'capex_pct_base': r['capex_pct'], 'capex_pct_last': r['capex_last'],
            'dna_capex_base': r['dna_capex'], 'dna_capex_last': r['dna_capex_last'],
            'nwc_pct_base': r['nwc_pct'], 'nwc_pct_last': r['nwc_last'],
            'fcf_margin_base': r['fcf_margin'], 'fcf_margin_last': r['alt_fcf_margin'],
            'beta': r['beta'], 'beta_obs': r['beta_n'], 'rf': r['rf'], 'erp': r['erp'],
            'ke': r['ke'], 'kd': r['kd'], 'reporting_ccy': r['reporting_ccy'],
            'fx_usd_per_ccy': r['fx'], 'base_revenue_ttm_usd_m': r['base_rev'],
            'diluted_shares_m': r['shares'], 'total_debt_usd_m': r['debt_usd'],
            'cash_usd_m': r['cash_usd'], 'net_debt_usd_m': r['net_debt'],
            'market_cap_usd_m': r['market_cap'],
            'terminal_growth': r['terminal_g'], 'forecast_years': r['forecast_years'],
            'latest_fin_date': r['latest_fin_date'], 'price_date': r['price_date'],
            'n_quarters': r['n_quarters'], 'ebit_windows': r['margin_n'],
            'tax_windows': r['tax_n'], 'dna_windows': r['dna_n'],
            'capex_windows': r['capex_n'], 'nwc_windows': r['nwc_n'],
            'cost_of_debt_source': r['kd_source'], 'notes': '; '.join(r['notes']),
            'file': out_path,
        })
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(SUMMARY_CSV, index=False, encoding='utf-8-sig')

    # Summary Excel
    wb = Workbook()
    ws = wb.active
    ws.title = 'Summary'
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = 'C2'
    ws.auto_filter.ref = f'A1:{get_column_letter(len(cols))}{len(df)+1}'
    headers = {
        'ticker': 'Ticker', 'company': 'Unternehmen', 'status': 'Status',
        'implied_5y_cagr': 'Implied 5J-CAGR (Basis)', 'implied_5y_cagr_last_ttm': 'Implied 5J-CAGR (letztes TTM)',
        'current_price_usd': 'Kurs USD', 'implied_share_price_usd': 'Implied Price USD',
        'wacc': 'WACC', 'wacc_last_ttm': 'WACC (letztes TTM)', 'ebit_margin_base': 'EBIT-Marge Basis',
        'ebit_margin_last': 'EBIT-Marge letztes TTM', 'tax_rate_base': 'Steuerquote Basis',
        'tax_rate_last': 'Steuerquote letztes TTM', 'dna_pct_base': 'D&A % Umsatz Basis',
        'dna_pct_last': 'D&A % Umsatz letztes TTM', 'capex_pct_base': 'CapEx % Umsatz Basis',
        'capex_pct_last': 'CapEx % Umsatz letztes TTM', 'dna_capex_base': 'D&A % CapEx Basis',
        'dna_capex_last': 'D&A % CapEx letztes TTM', 'nwc_pct_base': 'ΔNWC % Umsatz Basis',
        'nwc_pct_last': 'ΔNWC % Umsatz letztes TTM', 'fcf_margin_base': 'FCFF-Marge Basis',
        'fcf_margin_last': 'FCFF-Marge letztes TTM', 'beta': 'Beta', 'beta_obs': 'Beta Beobachtungen',
        'rf': 'rf', 'erp': 'ERP', 'ke': 'Ke', 'kd': 'Kd', 'reporting_ccy': 'Währung',
        'fx_usd_per_ccy': 'FX USD/CCY', 'base_revenue_ttm_usd_m': 'Umsatz TTM Mio. USD',
        'diluted_shares_m': 'Verwässerte Aktien Mio.', 'total_debt_usd_m': 'Debt Mio. USD',
        'cash_usd_m': 'Cash Mio. USD', 'net_debt_usd_m': 'Net Debt Mio. USD',
        'market_cap_usd_m': 'Marktkap. Mio. USD', 'terminal_growth': 'Terminal Growth',
        'forecast_years': 'Prognosejahre', 'latest_fin_date': 'Finanz-Stichtag', 'price_date': 'Kurs-Stichtag',
        'n_quarters': 'Quartale', 'ebit_windows': 'EBIT-Fenster', 'tax_windows': 'Steuer-Fenster',
        'dna_windows': 'D&A-Fenster', 'capex_windows': 'CapEx-Fenster', 'nwc_windows': 'NWC-Fenster',
        'cost_of_debt_source': 'Kd-Quelle', 'notes': 'Hinweise / Fallbacks', 'file': 'Datei'
    }
    pct_cols = {'implied_5y_cagr', 'implied_5y_cagr_last_ttm', 'wacc', 'wacc_last_ttm',
                'ebit_margin_base', 'ebit_margin_last', 'tax_rate_base', 'tax_rate_last',
                'dna_pct_base', 'dna_pct_last', 'capex_pct_base', 'capex_pct_last',
                'dna_capex_base', 'dna_capex_last', 'nwc_pct_base', 'nwc_pct_last',
                'fcf_margin_base', 'fcf_margin_last', 'rf', 'erp', 'ke', 'kd',
                'terminal_growth'}
    price_cols = {'current_price_usd', 'implied_share_price_usd'}
    for j, c in enumerate(cols, 1):
        cell = ws.cell(row=1, column=j, value=headers[c])
        cell.font = Font(name='Arial', size=9, bold=True, color=WHITE)
        cell.fill = FILL_NAVY
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        cell.border = BORDER_THIN
    ws.row_dimensions[1].height = 34
    for i, row in enumerate(df.to_dict('records'), start=2):
        ok = row['status'] == 'OK'
        for j, c in enumerate(cols, 1):
            v = row[c]
            if v == '' or (isinstance(v, float) and math.isnan(v)):
                v = None
            cell = ws.cell(row=i, column=j, value=v)
            cell.font = Font(name='Arial', size=9, color=TEXT_DARK)
            cell.border = BOTTOM_HAIR
            if c == 'status':
                cell.fill = FILL_GREEN if ok else FILL_ORANGE
            elif c in pct_cols:
                cell.number_format = '0.00%'
                cell.alignment = Alignment(horizontal='right')
            elif c in price_cols:
                cell.number_format = '$#,##0.00'
                cell.alignment = Alignment(horizontal='right')
            elif c in ('base_revenue_ttm_usd_m', 'diluted_shares_m', 'total_debt_usd_m', 'cash_usd_m',
                       'net_debt_usd_m', 'market_cap_usd_m'):
                cell.number_format = '#,##0.0'
                cell.alignment = Alignment(horizontal='right')
            elif c in ('beta',):
                cell.number_format = '0.00'
                cell.alignment = Alignment(horizontal='right')
            else:
                cell.alignment = Alignment(horizontal='left')
    widths = {'ticker': 9, 'company': 26, 'status': 44, 'notes': 80, 'file': 38,
              'cost_of_debt_source': 38}
    for j, c in enumerate(cols, 1):
        ws.column_dimensions[get_column_letter(j)].width = widths.get(c, 15)
    # Pretty formatting of the summary sheet
    ws.row_dimensions[1].height = 42
    wb.calculation.calcMode = 'auto'
    wb.calculation.fullCalcOnLoad = True
    wb.properties.title = 'Reverse DCF Summary'
    wb.save(SUMMARY_XLSX)
    return df


# =====================================================================
# MAIN
# =====================================================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    manifest = list(csv.DictReader(open(MANIFEST_CSV, encoding='utf-8')))
    fx_rates = {}
    fx_path = os.path.join(ROOT, 'data/market/fx_rates.csv')
    with open(fx_path, encoding='utf-8') as f:
        for row in csv.DictReader(f):
            fx_rates[row['currency']] = float(row['usd_per_unit'])
    tnx = pd.read_csv(os.path.join(ROOT, 'data/market/TNX.csv'), parse_dates=['Date']).dropna(subset=['Close'])
    rf = float(tnx['Close'].iloc[-1]) / 100.0
    rf_date = tnx['Date'].iloc[-1].strftime('%Y-%m-%d')

    results = []
    total = len(manifest)
    for i, m in enumerate(manifest, 1):
        ticker = m['ticker']
        try:
            res = analyze_ticker(m, fx_rates, rf, rf_date)
            out_path = os.path.join(OUTPUT_DIR, f'{ticker}_Reverse_DCF.xlsx')
            build_workbook(res, out_path)
            results.append(res)
            g = f'{res["solved_g"]:.2%}' if res['solved_g'] is not None else 'n/a'
            print(f'[{i:03d}/{total}] {ticker:5s} -> {g:>10s} | {res["status"]}')
        except Exception as e:
            print(f'ERROR {ticker}: {type(e).__name__}: {e}', file=sys.stderr)
            raise
    summary = build_summary(results)
    print(f'\nBuilt {len(results)} workbooks in {OUTPUT_DIR}')
    print(f'Summary CSV:  {SUMMARY_CSV}')
    print(f'Summary XLSX: {SUMMARY_XLSX}')
    n_ok = (summary['status'] == 'OK').sum()
    print(f'OK: {n_ok}/{len(summary)}; KEINE LÖSUNG: {len(summary)-n_ok}/{len(summary)}')


if __name__ == '__main__':
    main()
