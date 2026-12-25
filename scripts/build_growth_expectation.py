#!/usr/bin/env python3
"""
Quantitatives Expected-Growth-Framework fuer das Nasdaq-Tech-Universum.

g_FCF_base = 0,4 * CAGR_3J + 0,4 * CAGR_5J + 0,2 * CAGR_10J   (aus FCF, nicht Umsatz)
decay      = max(0, (log10(Marktkap_Mrd_USD) - 1) * 0,05)
g_vor_SGR  = g_FCF_base * (1 - decay)
SGR        = ROE * (1 - Payout Ratio)
g_expected = SGR, falls SGR vorhanden und g_vor_SGR > SGR, sonst g_vor_SGR
Gap (pp)   = (Implied_5J_CAGR - g_expected) * 100

Hinweis zur Decay-Formel: Im Auftrag steht log10 - 2, die Beispieltabelle und
das ADBE-Beispiel (77 Mrd. USD -> 4,4 %) entsprechen aber log10 - 1:
  10 Mrd. -> 0,0 %; 30 Mrd. -> 2,39 %; 77 Mrd. -> 4,43 %;
  200 Mrd. -> 6,51 %; 1.000 Mrd. -> 10,0 %.
Deshalb wird hier die zur Tabelle passende Variante mit -1 verwendet.
"""
import csv
import math
import os
import shutil
import subprocess
import tempfile

import numpy as np
import openpyxl
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

import build_reverse_dcf_models as dcf

ROOT = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(ROOT, 'data/financials_manifest.csv')
SUMMARY_CSV = os.path.join(ROOT, 'reverse_dcf_summary.csv')
SUMMARY_XLSX = os.path.join(ROOT, 'reverse_dcf_summary.xlsx')
OUT_CSV = os.path.join(ROOT, 'reverse_dcf_growth_expectation.csv')
OUT_XLSX = os.path.join(ROOT, 'reverse_dcf_growth_expectation.xlsx')

MIN_LONG_YEARS = 2.0
MIN_3Y_YEARS = 2.5

NAVY = '1F3864'
WHITE = 'FFFFFF'
TEXT_DARK = '1F1F1F'
GREEN = 'E2EFDA'
ORANGE = 'FCE4D6'
GREY = 'F2F2F2'

FONT_HDR = Font(name='Arial', size=9, bold=True, color=WHITE)
FONT_BODY = Font(name='Arial', size=9, color=TEXT_DARK)
FONT_BOLD = Font(name='Arial', size=9, bold=True, color=TEXT_DARK)
FONT_TITLE = Font(name='Arial', size=14, bold=True, color=NAVY)
FILL_NAVY = PatternFill('solid', fgColor=NAVY)
FILL_GREEN = PatternFill('solid', fgColor=GREEN)
FILL_ORANGE = PatternFill('solid', fgColor=ORANGE)
FILL_GREY = PatternFill('solid', fgColor=GREY)
BORDER_THIN = Border(left=Side(style='thin', color='BFBFBF'),
                     right=Side(style='thin', color='BFBFBF'),
                     top=Side(style='thin', color='BFBFBF'),
                     bottom=Side(style='thin', color='BFBFBF'))
BOTTOM_HAIR = Border(bottom=Side(style='thin', color='D9D9D9'))


def latest_finite(arr):
    if arr is None:
        return np.nan
    for v in arr[::-1]:
        if np.isfinite(v):
            return float(v)
    return np.nan


def compute_rows():
    manifest = list(csv.DictReader(open(MANIFEST, encoding='utf-8')))
    summary = pd.read_csv(SUMMARY_CSV)
    summary_by_ticker = {str(r['ticker']).strip(): r for _, r in summary.iterrows()}

    rows = []
    for m in manifest:
        t = m['ticker']
        s = summary_by_ticker[t]
        dcf_status = str(s['status'])
        implied = float(s['implied_5y_cagr']) if (
            dcf_status == 'OK' and pd.notna(s['implied_5y_cagr'])
        ) else np.nan
        mcap_m = float(s['market_cap_usd_m']) if pd.notna(s['market_cap_usd_m']) else np.nan
        mcap_b = mcap_m / 1000.0 if np.isfinite(mcap_m) else np.nan
        # decay: zur Beispieltabelle passende Variante (log10 - 1), siehe Modul-Docstring
        decay = max(0.0, (math.log10(mcap_b) - 1.0) * 0.05) if (np.isfinite(mcap_b) and mcap_b > 0) else np.nan

        wb = openpyxl.load_workbook(m['file'], read_only=True, data_only=True)
        dates, cf = dcf.read_sheet(wb, 'CASH_FLOW')
        _, ratios = dcf.read_sheet(wb, 'RATIOS')
        wb.close()

        roe = latest_finite(dcf.get(ratios, 'Return on Equity'))
        payout_raw = latest_finite(dcf.get(ratios, 'Payout Ratio'))
        payout_missing = not np.isfinite(payout_raw)
        payout = np.nan
        payout_invalid = False
        sgr = np.nan

        if np.isfinite(roe) and roe > 0:
            if payout_missing:
                payout = 0.0
            elif 0.0 <= payout_raw <= 1.0:
                payout = float(payout_raw)
            else:
                payout_invalid = True
            if not payout_invalid:
                sgr = roe * (1.0 - payout)
        else:
            payout = float(payout_raw) if np.isfinite(payout_raw) else np.nan

        cfo = dcf.get(cf, 'Cash from Operating Activities')
        capex = dcf.get(cf, 'Capital Expenditure')
        capex_missing = int(np.sum(np.isfinite(cfo) & ~np.isfinite(capex)))
        capex_eff = np.where(np.isfinite(capex), -np.abs(capex), 0.0)
        fcf_q = np.where(np.isfinite(cfo), cfo, np.nan) + capex_eff
        fcf = dcf.ttm(fcf_q)
        valid = np.where(np.isfinite(fcf))[0]

        rec = {
            'ticker': t,
            'company': m.get('name', ''),
            'reporting_ccy': str(s.get('reporting_ccy', '')),
            'dcf_status': dcf_status,
            'implied': implied,
            'mcap_b': mcap_b,
            'decay': decay,
            'roe': roe,
            'payout': payout,
            'payout_raw': payout_raw if np.isfinite(payout_raw) else np.nan,
            'payout_missing': payout_missing,
            'payout_invalid': payout_invalid,
            'sgr': sgr,
            'capex_missing': capex_missing,
            'cagr3': np.nan,
            'cagr5': np.nan,
            'cagr10': np.nan,
            'years3': np.nan,
            'years_long': np.nan,
            'long_start': '',
            'long_end': '',
            'fcf_start': np.nan,
            'fcf_end': np.nan,
            'gbase': np.nan,
            'g_before': np.nan,
            'g_expected': np.nan,
            'gap_pp': np.nan,
            'sgr_bind': None,
            'fcf_status': '',
            'weights': '',
            'notes': [],
        }
        notes = rec['notes']

        if len(valid) == 0:
            rec['fcf_status'] = 'keine TTM-FCF-Daten'
            notes.append('keine gültigen TTM-FCF-Daten -> g_expected n/a')
        else:
            end_i = int(valid[-1])
            end_v = float(fcf[end_i])
            end_d = dates[end_i]
            rec['fcf_end'] = end_v
            rec['long_end'] = end_d.strftime('%Y-%m-%d')

            if end_v <= 0:
                rec['fcf_status'] = 'TTM FCF <= 0'
                notes.append(f'TTM FCF <= 0 ({end_v:,.1f} Mio. {rec["reporting_ccy"]}) -> FCF-CAGR nicht sinnvoll, g_expected n/a')
            else:
                # ---- CAGR 3J: TTM-Fenster 12 Quartale zuvor ----
                i3 = end_i - 12
                if i3 < 0:
                    notes.append(f'3J-Fenster nicht verfügbar (nur {len(valid)} TTM-Quartale)')
                elif not np.isfinite(fcf[i3]):
                    notes.append('3J-Start-TTM fehlt -> 3J-CAGR n/a')
                elif fcf[i3] <= 0:
                    notes.append(f'3J-Start-TTM <= 0 ({fcf[i3]:,.1f} Mio.) -> 3J-CAGR n/a')
                else:
                    years3 = (end_d - dates[i3]).days / 365.25
                    rec['years3'] = years3
                    if years3 >= MIN_3Y_YEARS:
                        rec['cagr3'] = (end_v / float(fcf[i3])) ** (1.0 / years3) - 1.0
                    else:
                        notes.append(f'3J-Abstand nur {years3:.2f}J -> 3J-CAGR n/a')

                # ---- 5J/10J: Proxy = laengste positive TTM-FCF-Historie ----
                pos = np.where(np.isfinite(fcf) & (fcf > 0))[0]
                if len(pos) == 0:
                    notes.append('keine positive TTM-FCF-Historie -> 5J/10J-CAGR n/a')
                else:
                    start_i = int(pos[0])
                    start_v = float(fcf[start_i])
                    start_d = dates[start_i]
                    years_long = (end_d - start_d).days / 365.25
                    rec['years_long'] = years_long
                    rec['long_start'] = start_d.strftime('%Y-%m-%d')
                    rec['fcf_start'] = start_v
                    if years_long >= MIN_LONG_YEARS:
                        long_cagr = (end_v / start_v) ** (1.0 / years_long) - 1.0
                        rec['cagr5'] = long_cagr
                        rec['cagr10'] = long_cagr
                        notes.append(
                            f'5J/10J = Proxy: CAGR über längste positive TTM-FCF-Historie '
                            f'({years_long:.2f}J, {rec["long_start"]} bis {rec["long_end"]})'
                        )
                    else:
                        notes.append(
                            f'positive FCF-Historie zu kurz ({years_long:.2f}J < {MIN_LONG_YEARS:.0f}J) '
                            f'-> 5J/10J-CAGR n/a'
                        )

                # ---- g_FCF_base mit Gewichts-Renormalisierung ----
                if np.isfinite(rec['cagr5']):
                    if np.isfinite(rec['cagr3']):
                        rec['gbase'] = 0.4 * rec['cagr3'] + 0.4 * rec['cagr5'] + 0.2 * rec['cagr10']
                        rec['weights'] = '0,4×3J + 0,4×5J-Proxy + 0,2×10J-Proxy'
                    else:
                        rec['gbase'] = rec['cagr5']  # (0,4+0,2)/0,6 = 1
                        rec['weights'] = '1,0×5J/10J-Proxy (3J n/a, Gewichte renormalisiert)'
                elif np.isfinite(rec['cagr3']):
                    rec['gbase'] = rec['cagr3']
                    rec['weights'] = '1,0×3J (5J/10J n/a)'

                if np.isfinite(rec['gbase']):
                    rec['fcf_status'] = 'OK'
                    rec['g_before'] = rec['gbase'] * (1.0 - decay)
                    if np.isfinite(sgr) and rec['g_before'] > sgr:
                        rec['sgr_bind'] = True
                        rec['g_expected'] = sgr
                        notes.append(f'SGR-Cap bindet ({sgr:.1%} < {rec["g_before"]:.1%})')
                    else:
                        rec['sgr_bind'] = False
                        rec['g_expected'] = rec['g_before']
                    if np.isfinite(implied):
                        rec['gap_pp'] = (implied - rec['g_expected']) * 100.0
                else:
                    rec['fcf_status'] = 'FCF-CAGR n/a'

        if np.isfinite(roe) and roe <= 0:
            notes.append('ROE <= 0 -> SGR nicht sinnvoll, kein SGR-Cap')
        elif not np.isfinite(roe):
            notes.append('ROE fehlt -> SGR n/a')
        if np.isfinite(roe) and roe > 0:
            if payout_missing:
                notes.append('Payout Ratio fehlt -> 0% unterstellt (keine Dividende)')
            elif payout_invalid:
                notes.append(f'Payout Ratio unplausibel ({payout_raw:.2f}) -> SGR n/a')
        if capex_missing > 0:
            notes.append(f'CapEx in {capex_missing} Quartalen fehlend -> 0 gesetzt (FCF ggf. überschätzt)')
        if dcf_status != 'OK':
            notes.append('DCF-Modell: keine Lösung -> Gap nicht berechnet')

        rows.append(rec)
    return rows


def fmt_note(rec):
    seen = []
    for n in rec['notes']:
        if n not in seen:
            seen.append(n)
    return '; '.join(seen)


def write_csv(rows, df_summary):
    cols = [
        'ticker', 'company', 'reporting_ccy', 'dcf_status', 'implied_5y_cagr',
        'cagr_3y_fcf', 'cagr_5y_fcf_proxy', 'cagr_10y_fcf_proxy', 'g_fcf_base',
        'market_cap_b_usd', 'decay', 'g_expected_pre_sgr', 'roe', 'payout_ratio',
        'sgr', 'sgr_binding', 'g_expected', 'gap_pp',
        'fcf_ttm_end_local_m', 'fcf_ttm_start_local_m', 'fcf_long_start_date',
        'fcf_latest_date', 'years_3y', 'years_long', 'weights_used',
        'capex_missing_quarters', 'fcf_status', 'notes'
    ]
    out = []
    for r in rows:
        out.append({
            'ticker': r['ticker'], 'company': r['company'], 'reporting_ccy': r['reporting_ccy'],
            'dcf_status': r['dcf_status'], 'implied_5y_cagr': r['implied'],
            'cagr_3y_fcf': r['cagr3'], 'cagr_5y_fcf_proxy': r['cagr5'],
            'cagr_10y_fcf_proxy': r['cagr10'], 'g_fcf_base': r['gbase'],
            'market_cap_b_usd': r['mcap_b'], 'decay': r['decay'],
            'g_expected_pre_sgr': r['g_before'], 'roe': r['roe'], 'payout_ratio': r['payout'],
            'sgr': r['sgr'],
            'sgr_binding': ('' if r['sgr_bind'] is None else ('Ja' if r['sgr_bind'] else 'Nein')),
            'g_expected': r['g_expected'], 'gap_pp': r['gap_pp'],
            'fcf_ttm_end_local_m': r['fcf_end'], 'fcf_ttm_start_local_m': r['fcf_start'],
            'fcf_long_start_date': r['long_start'], 'fcf_latest_date': r['long_end'],
            'years_3y': r['years3'], 'years_long': r['years_long'],
            'weights_used': r['weights'], 'capex_missing_quarters': r['capex_missing'],
            'fcf_status': r['fcf_status'], 'notes': fmt_note(r),
        })
    df_out = pd.DataFrame(out, columns=cols)
    df_out.to_csv(OUT_CSV, index=False, encoding='utf-8-sig')
    return df_out


def build_growth_workbook(rows, counts):
    wb = Workbook()
    ws = wb.active
    ws.title = 'Growth Expectation'
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = 'C2'

    headers = [
        'Ticker', 'Unternehmen', 'DCF-Status', 'Implied 5J-CAGR',
        'CAGR 3J FCF', 'CAGR 5J FCF (Proxy)', 'CAGR 10J FCF (Proxy)', 'g_FCF_base',
        'Marktkap. Mrd. USD', 'decay', 'g_expected vor SGR', 'ROE', 'Payout Ratio',
        'SGR', 'SGR bindet?', 'g_expected', 'Gap Implied − g_expected (pp)',
        'Währung', 'FCF TTM Ende (Mio. lokal)', 'FCF TTM Start lang (Mio. lokal)',
        'Startdatum lang', 'Enddatum TTM', 'Jahre 3J', 'Jahre lang',
        'Gewichte verwendet', 'CapEx fehlende Q.', 'Hinweise'
    ]
    # Spaltenbuchstaben
    L = {h: get_column_letter(i) for i, h in enumerate(headers, 1)}
    c_c3 = L['CAGR 3J FCF']
    c_c5 = L['CAGR 5J FCF (Proxy)']
    c_c10 = L['CAGR 10J FCF (Proxy)']
    c_gb = L['g_FCF_base']
    c_mb = L['Marktkap. Mrd. USD']
    c_dc = L['decay']
    c_gp = L['g_expected vor SGR']
    c_roe = L['ROE']
    c_po = L['Payout Ratio']
    c_sgr = L['SGR']
    c_bind = L['SGR bindet?']
    c_ge = L['g_expected']
    c_gap = L['Gap Implied − g_expected (pp)']

    for j, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=j, value=h)
        cell.font = FONT_HDR
        cell.fill = FILL_NAVY
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        cell.border = BORDER_THIN
    ws.row_dimensions[1].height = 44

    for i, r in enumerate(rows, start=2):
        vals = {
            'Ticker': r['ticker'], 'Unternehmen': r['company'], 'DCF-Status': r['dcf_status'],
            'Implied 5J-CAGR': r['implied'],
            'CAGR 3J FCF': r['cagr3'], 'CAGR 5J FCF (Proxy)': r['cagr5'],
            'CAGR 10J FCF (Proxy)': r['cagr10'],
            'g_FCF_base': f'=IF(AND(ISNUMBER({c_c3}{i}),ISNUMBER({c_c5}{i}),ISNUMBER({c_c10}{i})),'
                          f'0.4*{c_c3}{i}+0.4*{c_c5}{i}+0.2*{c_c10}{i},'
                          f'IF(AND(ISNUMBER({c_c5}{i}),ISNUMBER({c_c10}{i})),'
                          f'(0.4*{c_c5}{i}+0.2*{c_c10}{i})/0.6,'
                          f'IF(ISNUMBER({c_c3}{i}),{c_c3}{i},"")))',
            'Marktkap. Mrd. USD': r['mcap_b'],
            'decay': f'=IF(ISNUMBER({c_mb}{i}),MAX(0,(LOG10({c_mb}{i})-1)*0.05),"")',
            'g_expected vor SGR': f'=IF(ISNUMBER({c_gb}{i}),{c_gb}{i}*(1-{c_dc}{i}),"")',
            'ROE': r['roe'], 'Payout Ratio': r['payout'],
            'SGR': f'=IF(AND(ISNUMBER({c_roe}{i}),{c_roe}{i}>0),'
                   f'{c_roe}{i}*(1-IF(ISNUMBER({c_po}{i}),{c_po}{i},0)),"")',
            'SGR bindet?': f'=IF(AND(ISNUMBER({c_sgr}{i}),ISNUMBER({c_gp}{i})),'
                           f'IF({c_gp}{i}>{c_sgr}{i},"Ja","Nein"),"n/a")',
            'g_expected': f'=IF(ISNUMBER({c_gp}{i}),'
                          f'IF(AND(ISNUMBER({c_sgr}{i}),{c_gp}{i}>{c_sgr}{i}),{c_sgr}{i},{c_gp}{i}),"")',
            'Gap Implied − g_expected (pp)': f'=IF(AND(ISNUMBER(D{i}),ISNUMBER({c_ge}{i})),(D{i}-{c_ge}{i})*100,"")',
            'Währung': r['reporting_ccy'],
            'FCF TTM Ende (Mio. lokal)': r['fcf_end'],
            'FCF TTM Start lang (Mio. lokal)': r['fcf_start'],
            'Startdatum lang': r['long_start'], 'Enddatum TTM': r['long_end'],
            'Jahre 3J': r['years3'], 'Jahre lang': r['years_long'],
            'Gewichte verwendet': r['weights'],
            'CapEx fehlende Q.': r['capex_missing'],
            'Hinweise': fmt_note(r),
        }
        for j, h in enumerate(headers, 1):
            v = vals[h]
            if isinstance(v, float) and not np.isfinite(v):
                v = None
            if isinstance(v, str) and v == '' and h in ('Startdatum lang', 'Enddatum TTM'):
                v = None
            cell = ws.cell(row=i, column=j, value=v)
            cell.font = FONT_BODY
            cell.border = BOTTOM_HAIR
            if h == 'DCF-Status':
                cell.fill = FILL_GREEN if r['dcf_status'] == 'OK' else FILL_ORANGE
                cell.alignment = Alignment(horizontal='left', vertical='center')
            elif h in ('Implied 5J-CAGR', 'CAGR 3J FCF', 'CAGR 5J FCF (Proxy)',
                       'CAGR 10J FCF (Proxy)', 'g_FCF_base', 'decay', 'g_expected vor SGR',
                       'ROE', 'Payout Ratio', 'SGR', 'g_expected'):
                cell.number_format = '0.00%'
                cell.alignment = Alignment(horizontal='right')
            elif h == 'Gap Implied − g_expected (pp)':
                cell.number_format = '+0.0" pp";-0.0" pp";0.0" pp"'
                cell.alignment = Alignment(horizontal='right')
            elif h == 'Marktkap. Mrd. USD':
                cell.number_format = '#,##0.0'
                cell.alignment = Alignment(horizontal='right')
            elif h in ('FCF TTM Ende (Mio. lokal)', 'FCF TTM Start lang (Mio. lokal)'):
                cell.number_format = '#,##0.0'
                cell.alignment = Alignment(horizontal='right')
            elif h in ('Jahre 3J', 'Jahre lang'):
                cell.number_format = '0.00'
                cell.alignment = Alignment(horizontal='right')
            elif h == 'CapEx fehlende Q.':
                cell.number_format = '0'
                cell.alignment = Alignment(horizontal='center')
            elif h == 'SGR bindet?':
                cell.alignment = Alignment(horizontal='center')
                if v == 'Ja':
                    cell.fill = FILL_ORANGE
            elif h == 'Hinweise':
                cell.alignment = Alignment(horizontal='left', vertical='top', wrap_text=True)
            else:
                cell.alignment = Alignment(horizontal='left', vertical='top')

    widths = {
        'Ticker': 8, 'Unternehmen': 24, 'DCF-Status': 40, 'Implied 5J-CAGR': 12,
        'CAGR 3J FCF': 11, 'CAGR 5J FCF (Proxy)': 12, 'CAGR 10J FCF (Proxy)': 12,
        'g_FCF_base': 11, 'Marktkap. Mrd. USD': 12, 'decay': 9,
        'g_expected vor SGR': 12, 'ROE': 9, 'Payout Ratio': 10, 'SGR': 10,
        'SGR bindet?': 10, 'g_expected': 11, 'Gap Implied − g_expected (pp)': 14,
        'Währung': 8, 'FCF TTM Ende (Mio. lokal)': 13, 'FCF TTM Start lang (Mio. lokal)': 14,
        'Startdatum lang': 12, 'Enddatum TTM': 12, 'Jahre 3J': 8, 'Jahre lang': 8,
        'Gewichte verwendet': 30, 'CapEx fehlende Q.': 10, 'Hinweise': 95,
    }
    for j, h in enumerate(headers, 1):
        ws.column_dimensions[get_column_letter(j)].width = widths.get(h, 12)
    ws.auto_filter.ref = f'A1:{get_column_letter(len(headers))}{len(rows)+1}'
    ws.page_setup.orientation = 'landscape'
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0

    # ---------------- Methodik-Sheet ----------------
    ms = wb.create_sheet('Methodik')
    ms.sheet_view.showGridLines = False
    ms.column_dimensions['A'].width = 34
    ms.column_dimensions['B'].width = 135
    ms['A1'] = 'Quantitatives Expected-Growth-Framework – Methodik & Grenzen'
    ms['A1'].font = FONT_TITLE
    ms.merge_cells('A1:B1')
    ms.row_dimensions[1].height = 24

    sections = [
        ('1. Formeln (Spalten in Growth Expectation)', ''),
        ('g_FCF_base', '= 0,4 × CAGR_3J + 0,4 × CAGR_5J + 0,2 × CAGR_10J. Alle CAGRs aus FCF (nicht Umsatz). Fehlt CAGR_3J, werden die Gewichte auf die verfügbaren 5J/10J-Komponenten renormalisiert (hier: 100 % Long-Proxy).'),
        ('decay', '= MAX(0; (LOG10(Marktkap_Mrd_USD) − 1) × 0,05). Hinweis: Die im Auftrag notierte Formel mit −2 widerspricht der Beispieltabelle und dem ADBE-Beispiel. Mit −1 ergeben sich: 10 Mrd. → 0,0 %; 30 Mrd. → 2,39 %; 77 Mrd. → 4,43 %; 200 Mrd. → 6,51 %; 1.000 Mrd. → 10,0 %. Mit −2 wären 10/30/77 Mrd. alle 0 % und 200/1.000 Mrd. nur 1,5 %/5,0 %. Die Formel in Spalte J nutzt −1; für die wörtliche Variante −1 durch −2 ersetzen.'),
        ('g_expected vor SGR', '= g_FCF_base × (1 − decay)'),
        ('SGR', '= ROE × (1 − Payout Ratio). ROE und Payout aus RATIOS (neuester verfügbarer Wert). Fehlt Payout Ratio, wird 0 % unterstellt (keine Dividende); das ist in den Hinweisen je Zeile vermerkt. Bei ROE ≤ 0 wird kein SGR-Cap angewendet, weil SGR dann ökonomisch nicht sinnvoll ist (negative ROE, teils negative Buchwerte nach Buybacks).'),
        ('g_expected', '= SGR, falls SGR vorhanden und g_expected vor SGR > SGR; sonst g_expected vor SGR.'),
        ('Gap (pp)', '= (Implied 5J-CAGR − g_expected) × 100. Negative Werte bedeuten: Der Markt preist ein geringeres Wachstum ein als das quantitative Framework (potenziell unterbewertet).'),
        ('2. FCF-Definition und TTM', ''),
        ('FCF je Quartal', '= Cash from Operating Activities − |Capital Expenditure|. TTM-FCF = Summe der letzten 4 Quartale. Quelle: CASH_FLOW-Sheet der Perplexity/Modell-Workbooks.'),
        ('Fehlendes CapEx', f'Fehlende CapEx-Werte werden als 0 behandelt und je Zeile markiert (betroffene Ticker: {counts["capex_tickers_text"]}). Dadurch kann FCF in diesen Fällen überschätzt sein.'),
        ('3. Historie, 5J/10J-Proxy und Hochrechnung', ''),
        ('Datenhistorie', f'Die Quartalsdaten reichen maximal ~20 Quartale zurück; damit existieren nur ca. 17 TTM-Fenster (max. ~4,0 Jahre). Ein echtes 5J- oder 10J-Fenster ist in den vorliegenden Quartalsdaten nicht enthalten. Deshalb ist CAGR_5J und CAGR_10J ein Proxy aus der längsten positiven TTM-FCF-Historie (mindestens 2,0 Jahre). Beide Spalten enthalten denselben Proxy-Wert; das ist je Zeile dokumentiert.'),
        ('CAGR_3J', '=(FCF_TTM_aktuell / FCF_TTM vor 12 Quartalen)^(1 / Jahre) − 1. Nur berechnet, wenn Start- und End-FCF positiv sind und der Abstand mindestens 2,5 Jahre beträgt.'),
        ('CAGR_5J / 10J (Proxy)', '=(FCF_TTM_aktuell / frühester positiver FCF_TTM)^(1 / Jahre) − 1 über die längste verfügbare positive TTM-Historie; Mindestlänge 2,0 Jahre. Bei 3J nicht verfügbar, aber Long-Proxy verfügbar: g_FCF_base = Long-Proxy (Gewichte renormalisiert).'),
        ('Nicht verwendet', 'Die RATIOS-Labels „Levered/Unlevered Free Cash Flow 3Y/5Y/10Y CAGR“ wurden nicht verwendet: Sie basieren auf quartalsweisen Einzelwerten und bei „Levered“ zusätzlich auf Netto-Debt-Aufnahme; das ist nicht der hier definierte TTM-FCF (CFO − CapEx).'),
        ('4. Ergebnis, Abdeckung und Datenfallen', ''),
        ('Ticker gesamt', f'{counts["total"]}'),
        ('g_expected berechnet', f'{counts["g_expected_ok"]} von {counts["total"]}'),
        ('Gap berechnet', f'{counts["gap_ok"]} von {counts["total"]} (nur für DCF-Ticker mit Status OK und vorhandenem g_expected)'),
        ('SGR-Cap bindet', f'{counts["sgr_bind"]} Ticker: {counts["sgr_bind_text"]}'),
        ('g_expected n/a', f'{counts["gexp_na"]} Ticker: {counts["gexp_na_text"]}'),
        ('3J-CAGR n/a (trotz g_expected)', f'{counts["cagr3_na_text"] if counts["cagr3_na_text"] else "keine"}'),
        ('5J/10J-Proxy kürzer als 3,75J', counts['short_proxy_text'] or 'keine'),
        ('ROE ≤ 0 (kein SGR-Cap)', f'{counts["neg_roe_count"]} Ticker: {counts["neg_roe_text"]}'),
        ('Payout Ratio fehlend → 0 %', f'{counts["payout_missing_count"]} Ticker mit ROE > 0 (Payout-Zeile in RATIOS fehlt; Annahme keine Dividende).'),
        ('Sehr kurze positive FCF-Historie', 'FCF-CAGR n/a bei CEG (0,75J), HONA (0,74J), INTC (0,25J), SNDK (1,00J) sowie allen Tickern mit aktuellem TTM-FCF ≤ 0 (AMZN, AEP, CRWV, EXC, MRNA, NBIS, RKLB, SPCX, MSTR, XEL).'),
        ('Extreme Wachstumsraten', 'Bei niedriger FCF-Basis entstehen sehr hohe CAGRs (z. B. PLTR, SHOP, ALAB, ALNY, NVDA, WDC). Es gibt außer dem SGR-Cap keine zusätzliche subjektive Kappung; solche Werte sind mit Vorsicht zu interpretieren.'),
        ('Extreme Implied-CAGRs / Gaps', 'Das Reverse-DCF-Modell liefert bei sehr niedriger FCFF-Marge Extremwerte (Implied 5J-CAGR > 100 % bei ARM, CRWD, PLTR, TSLA, SNDK, DDOG). Dadurch werden Gaps mechanisch sehr groß (z. B. ARM +392 pp). Diese Zeilen sind nicht als belastbare Bewertungsaussage zu lesen, sondern als Hinweis auf Modellgrenzen bzw. sehr niedrige FCFF-Marge.'),
        ('Währung', 'FCF-Werte in lokaler Berichtswährung (Mio.); CAGRs sind dimensionslos. Marktkapitalisierung in USD aus reverse_dcf_summary.csv (Basis 2026-12-15).'),
        ('5. Reproduzierbarkeit', ''),
        ('Skript', 'build_growth_expectation.py (führt alle 101 Ticker aus data/financials_manifest.csv + reverse_dcf_summary.csv durch; schreibt reverse_dcf_growth_expectation.csv/.xlsx und ergänzt die Spalten im Screening reverse_dcf_summary.csv/.xlsx).'),
        ('Excel-Formeln', 'Die Spalten g_FCF_base, decay, g_expected vor SGR, SGR, SGR bindet?, g_expected und Gap sind in der Mappe live als Formeln hinterlegt (keine hart kodierten Ergebnisse); die CAGR-Eingangswerte sind berechnete Werte aus dem Python-Skript.'),
    ]
    r = 3
    for a, b in sections:
        ca = ms.cell(row=r, column=1, value=a)
        cb = ms.cell(row=r, column=2, value=b)
        if b == '':
            ca.font = Font(name='Arial', size=10, bold=True, color=WHITE)
            ca.fill = FILL_NAVY
            cb.fill = FILL_NAVY
            ms.row_dimensions[r].height = 20
        else:
            ca.font = FONT_BOLD
            ca.fill = FILL_GREY
            cb.font = FONT_BODY
            ca.alignment = Alignment(vertical='top', wrap_text=True)
            cb.alignment = Alignment(vertical='top', wrap_text=True)
            est_lines = max(1, int(len(b) / 125) + 1)
            ms.row_dimensions[r].height = max(16, 13 * est_lines)
        ca.border = BOTTOM_HAIR
        cb.border = BOTTOM_HAIR
        r += 1

    wb.calculation.calcMode = 'auto'
    wb.calculation.fullCalcOnLoad = True
    wb.properties.title = 'Reverse DCF – Expected Growth Framework'
    wb.save(OUT_XLSX)


def update_summary(rows):
    """Ergänzt die Framework-Spalten im bestehenden Screening (CSV + XLSX)."""
    by_ticker = {r['ticker']: r for r in rows}
    df = pd.read_csv(SUMMARY_CSV)
    new_cols = [
        'cagr_3y_fcf', 'cagr_5y_fcf_proxy', 'cagr_10y_fcf_proxy', 'g_fcf_base',
        'market_cap_b_usd', 'decay', 'g_expected_pre_sgr', 'roe', 'payout_ratio',
        'sgr', 'sgr_binding', 'g_expected', 'gap_pp', 'growth_notes'
    ]
    df = df[[c for c in df.columns if c not in new_cols]]
    add = []
    for t in df['ticker'].astype(str):
        r = by_ticker[t]
        add.append({
            'cagr_3y_fcf': r['cagr3'], 'cagr_5y_fcf_proxy': r['cagr5'],
            'cagr_10y_fcf_proxy': r['cagr10'], 'g_fcf_base': r['gbase'],
            'market_cap_b_usd': r['mcap_b'], 'decay': r['decay'],
            'g_expected_pre_sgr': r['g_before'], 'roe': r['roe'], 'payout_ratio': r['payout'],
            'sgr': r['sgr'],
            'sgr_binding': ('' if r['sgr_bind'] is None else ('Ja' if r['sgr_bind'] else 'Nein')),
            'g_expected': r['g_expected'], 'gap_pp': r['gap_pp'],
            'growth_notes': fmt_note(r),
        })
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(add)], axis=1)
    df.to_csv(SUMMARY_CSV, index=False, encoding='utf-8-sig')

    # --- Summary XLSX: Spalten rechts anhängen und live mit Formeln füllen ---
    wb = load_workbook(SUMMARY_XLSX)
    ws = wb['Summary']
    old_headers = [ws.cell(row=1, column=j).value for j in range(1, ws.max_column + 1)]
    header_map = {str(h): j for j, h in enumerate(old_headers, 1) if h is not None}
    start_col = 51
    # Falls bereits Framework-Spalten vorhanden: ab Spalte 51 entfernen
    if ws.max_column >= start_col:
        ws.delete_cols(start_col, ws.max_column - start_col + 1)

    headers = [
        'CAGR 3J FCF', 'CAGR 5J FCF (Proxy)', 'CAGR 10J FCF (Proxy)', 'g_FCF_base',
        'Marktkap. Mrd. USD', 'decay', 'g_expected vor SGR', 'ROE', 'Payout Ratio',
        'SGR', 'SGR bindet?', 'g_expected', 'Gap Implied − g_expected (pp)',
        'Hinweise Expected Growth'
    ]
    cols = {name: start_col + i for i, name in enumerate(headers)}
    letters = {name: get_column_letter(c) for name, c in cols.items()}
    implied_col = get_column_letter(header_map['Implied 5J-CAGR (Basis)'])
    mcap_col = get_column_letter(header_map['Marktkap. Mio. USD'])

    for name, c in cols.items():
        cell = ws.cell(row=1, column=c, value=name)
        cell.font = FONT_HDR
        cell.fill = FILL_NAVY
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        cell.border = BORDER_THIN
        ws.column_dimensions[get_column_letter(c)].width = (
            90 if name == 'Hinweise Expected Growth' else 14
        )
    ws.row_dimensions[1].height = 44

    c_c3 = letters['CAGR 3J FCF']
    c_c5 = letters['CAGR 5J FCF (Proxy)']
    c_c10 = letters['CAGR 10J FCF (Proxy)']
    c_gb = letters['g_FCF_base']
    c_mb = letters['Marktkap. Mrd. USD']
    c_dc = letters['decay']
    c_gp = letters['g_expected vor SGR']
    c_roe = letters['ROE']
    c_po = letters['Payout Ratio']
    c_sgr = letters['SGR']
    c_bind = letters['SGR bindet?']
    c_ge = letters['g_expected']
    c_gap = letters['Gap Implied − g_expected (pp)']
    c_note = letters['Hinweise Expected Growth']

    for row_i in range(2, ws.max_row + 1):
        t = str(ws.cell(row=row_i, column=1).value).strip()
        r = by_ticker.get(t)
        if r is None:
            continue
        formulas = {
            cols['CAGR 3J FCF']: r['cagr3'], cols['CAGR 5J FCF (Proxy)']: r['cagr5'],
            cols['CAGR 10J FCF (Proxy)']: r['cagr10'],
            cols['g_FCF_base']: (f'=IF(AND(ISNUMBER({c_c3}{row_i}),ISNUMBER({c_c5}{row_i}),ISNUMBER({c_c10}{row_i})),'
                                 f'0.4*{c_c3}{row_i}+0.4*{c_c5}{row_i}+0.2*{c_c10}{row_i},'
                                 f'IF(AND(ISNUMBER({c_c5}{row_i}),ISNUMBER({c_c10}{row_i})),'
                                 f'(0.4*{c_c5}{row_i}+0.2*{c_c10}{row_i})/0.6,'
                                 f'IF(ISNUMBER({c_c3}{row_i}),{c_c3}{row_i},"")))'),
            cols['Marktkap. Mrd. USD']: f'=IF(ISNUMBER({mcap_col}{row_i}),{mcap_col}{row_i}/1000,"")',
            cols['decay']: f'=IF(ISNUMBER({c_mb}{row_i}),MAX(0,(LOG10({c_mb}{row_i})-1)*0.05),"")',
            cols['g_expected vor SGR']: f'=IF(ISNUMBER({c_gb}{row_i}),{c_gb}{row_i}*(1-{c_dc}{row_i}),"")',
            cols['ROE']: r['roe'], cols['Payout Ratio']: r['payout'],
            cols['SGR']: f'=IF(AND(ISNUMBER({c_roe}{row_i}),{c_roe}{row_i}>0),'
                        f'{c_roe}{row_i}*(1-IF(ISNUMBER({c_po}{row_i}),{c_po}{row_i},0)),"")',
            cols['SGR bindet?']: f'=IF(AND(ISNUMBER({c_sgr}{row_i}),ISNUMBER({c_gp}{row_i})),'
                               f'IF({c_gp}{row_i}>{c_sgr}{row_i},"Ja","Nein"),"n/a")',
            cols['g_expected']: f'=IF(ISNUMBER({c_gp}{row_i}),'
                               f'IF(AND(ISNUMBER({c_sgr}{row_i}),{c_gp}{row_i}>{c_sgr}{row_i}),{c_sgr}{row_i},{c_gp}{row_i}),"")',
            cols['Gap Implied − g_expected (pp)']: f'=IF(AND(ISNUMBER({implied_col}{row_i}),ISNUMBER({c_ge}{row_i})),'
                                                   f'({implied_col}{row_i}-{c_ge}{row_i})*100,"")',
            cols['Hinweise Expected Growth']: fmt_note(r),
        }
        pct_cols = {cols[x] for x in ('CAGR 3J FCF', 'CAGR 5J FCF (Proxy)', 'CAGR 10J FCF (Proxy)',
                                      'g_FCF_base', 'decay', 'g_expected vor SGR', 'ROE',
                                      'Payout Ratio', 'SGR', 'g_expected')}
        for col, v in formulas.items():
            if isinstance(v, float) and not np.isfinite(v):
                v = None
            cell = ws.cell(row=row_i, column=col, value=v)
            cell.font = FONT_BODY
            cell.border = BOTTOM_HAIR
            if col in pct_cols:
                cell.number_format = '0.00%'
                cell.alignment = Alignment(horizontal='right')
            elif col == cols['Marktkap. Mrd. USD']:
                cell.number_format = '#,##0.0'
                cell.alignment = Alignment(horizontal='right')
            elif col == cols['Gap Implied − g_expected (pp)']:
                cell.number_format = '+0.0" pp";-0.0" pp";0.0" pp"'
                cell.alignment = Alignment(horizontal='right')
            elif col == cols['SGR bindet?']:
                cell.alignment = Alignment(horizontal='center')
                if v == 'Ja':
                    cell.fill = FILL_ORANGE
            elif col == cols['Hinweise Expected Growth']:
                cell.alignment = Alignment(horizontal='left', vertical='top', wrap_text=True)
            else:
                cell.alignment = Alignment(horizontal='left')
    ws.auto_filter.ref = f'A1:{get_column_letter(max(cols.values()))}{ws.max_row}'
    wb.calculation.calcMode = 'auto'
    wb.calculation.fullCalcOnLoad = True
    wb.save(SUMMARY_XLSX)


def make_counts(rows):
    g_ok = [r for r in rows if np.isfinite(r['g_expected'])]
    gap_ok = [r for r in rows if np.isfinite(r['gap_pp'])]
    bind = [r['ticker'] for r in rows if r['sgr_bind']]
    gna = [r for r in rows if not np.isfinite(r['g_expected'])]
    neg_roe = [r['ticker'] for r in rows if np.isfinite(r['roe']) and r['roe'] <= 0]
    pm = [r['ticker'] for r in rows if np.isfinite(r['roe']) and r['roe'] > 0 and r['payout_missing']]
    cap = [(r['ticker'], r['capex_missing']) for r in rows if r['capex_missing'] > 0]
    short_proxy = [r for r in rows if np.isfinite(r['cagr5']) and r['years_long'] < 3.75]
    cagr3_na = [r['ticker'] for r in rows if np.isfinite(r['g_expected']) and not np.isfinite(r['cagr3'])]
    return {
        'total': len(rows),
        'g_expected_ok': len(g_ok),
        'gap_ok': len(gap_ok),
        'sgr_bind': len(bind),
        'sgr_bind_text': ', '.join(bind),
        'gexp_na': len(gna),
        'gexp_na_text': ', '.join(
            f"{r['ticker']} ({r['fcf_status']})" if r['fcf_status'] else r['ticker'] for r in gna
        ),
        'neg_roe_count': len(neg_roe),
        'neg_roe_text': ', '.join(neg_roe),
        'payout_missing_count': len(pm),
        'capex_tickers_text': ', '.join(f'{t} ({n} Q)' for t, n in cap) if cap else 'keine',
        'cagr3_na_text': ', '.join(cagr3_na),
        'short_proxy_text': ', '.join(
            f"{r['ticker']} ({r['years_long']:.2f}J)" for r in short_proxy
        ),
    }


def validate_with_libreoffice(rows):
    """Berechnet beide Mappen in LibreOffice neu und prüft Formelwerte gegen Python."""
    tmp = tempfile.mkdtemp(prefix='lo_growth_')
    try:
        for src_name in ('reverse_dcf_growth_expectation.xlsx', 'reverse_dcf_summary.xlsx'):
            src = os.path.join(ROOT, src_name)
            shutil.copy2(src, os.path.join(tmp, src_name))
        profile = os.path.join(tmp, 'profile')
        cmd = [
            'soffice', '--headless', '--norestore', '--calc',
            f'-env:UserInstallation=file://{profile}',
            '--convert-to', 'xlsx', '--outdir', os.path.join(tmp, 'out'),
            os.path.join(tmp, 'reverse_dcf_growth_expectation.xlsx'),
            os.path.join(tmp, 'reverse_dcf_summary.xlsx'),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if res.returncode != 0:
            print(res.stdout, res.stderr)
        # LibreOffice convert-to ueberschreibt ggf. nicht in out? out existiert erst nach Start
        # Falls out fehlt, direkt im tmp-Ordner nach umbenannten Dateien suchen
        out_dir = os.path.join(tmp, 'out')
        if not os.path.isdir(out_dir) or not os.listdir(out_dir):
            out_dir = tmp
        gwb = load_workbook(os.path.join(out_dir, 'reverse_dcf_growth_expectation.xlsx'), data_only=True)
        gws = gwb['Growth Expectation']
        by_t = {r['ticker']: r for r in rows}
        max_diff = 0.0
        errors = []
        checked = 0
        for i in range(2, gws.max_row + 1):
            t = str(gws.cell(row=i, column=1).value).strip()
            r = by_t[t]
            # Spalten: H=gbase, J=decay, K=g_before, N=sgr, P=gexp, Q=gap
            checks = {
                8: r['gbase'], 10: r['decay'], 11: r['g_before'], 14: r['sgr'],
                16: r['g_expected'], 17: r['gap_pp'],
            }
            for col, exp in checks.items():
                v = gws.cell(row=i, column=col).value
                if isinstance(v, str) and ('#' in v or 'Err' in v):
                    errors.append((t, col, v))
                    continue
                if exp is None or (isinstance(exp, float) and not np.isfinite(exp)):
                    if v not in (None, ''):
                        errors.append((t, col, f'expected blank, got {v!r}'))
                    continue
                if not isinstance(v, (int, float)):
                    errors.append((t, col, f'expected {exp}, got {v!r}'))
                    continue
                max_diff = max(max_diff, abs(float(v) - float(exp)))
                checked += 1
        # Summary-Mappe: neue Spalten 51..63 mit Python vergleichen
        swb = load_workbook(os.path.join(out_dir, 'reverse_dcf_summary.xlsx'), data_only=True)
        sws = swb['Summary']
        smax = 0.0
        serr = []
        for i in range(2, sws.max_row + 1):
            t = str(sws.cell(row=i, column=1).value).strip()
            r = by_t[t]
            for col, exp in {
                51: r['cagr3'], 52: r['cagr5'], 53: r['cagr10'], 54: r['gbase'],
                55: r['mcap_b'], 56: r['decay'], 57: r['g_before'], 58: r['roe'],
                59: r['payout'], 60: r['sgr'], 62: r['g_expected'], 63: r['gap_pp'],
            }.items():
                v = sws.cell(row=i, column=col).value
                if isinstance(v, str) and ('#' in v or 'Err' in v):
                    serr.append((t, col, v))
                    continue
                if exp is None or (isinstance(exp, float) and not np.isfinite(exp)):
                    if v not in (None, ''):
                        serr.append((t, col, f'expected blank, got {v!r}'))
                    continue
                if not isinstance(v, (int, float)):
                    serr.append((t, col, f'expected {exp}, got {v!r}'))
                    continue
                smax = max(smax, abs(float(v) - float(exp)))
        return {
            'rows_growth': gws.max_row - 1,
            'rows_summary': sws.max_row - 1,
            'checked_values': checked,
            'max_abs_diff_growth': max_diff,
            'errors_growth': errors,
            'max_abs_diff_summary': smax,
            'errors_summary': serr,
            'libreoffice_rc': res.returncode,
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    rows = compute_rows()
    counts = make_counts(rows)
    df_summary = pd.read_csv(SUMMARY_CSV)
    df_out = write_csv(rows, df_summary)
    build_growth_workbook(rows, counts)
    update_summary(rows)
    val = validate_with_libreoffice(rows)

    print(f'Ticker: {len(rows)} | g_expected: {counts["g_expected_ok"]} | Gap: {counts["gap_ok"]}')
    print(f'g_expected n/a: {counts["gexp_na"]}: {counts["gexp_na_text"]}')
    print(f'SGR bindet: {counts["sgr_bind"]}: {counts["sgr_bind_text"]}')
    print(f'ROE <= 0 (kein SGR-Cap): {counts["neg_roe_count"]}: {counts["neg_roe_text"]}')
    print(f'Payout fehlt -> 0: {counts["payout_missing_count"]} (ROE > 0)')
    print(f'CapEx fehlend -> 0: {counts["capex_tickers_text"]}')
    print(f'3J n/a trotz g_expected: {counts["cagr3_na_text"] or "keine"}')
    print(f'5J/10J-Proxy < 3,75J: {counts["short_proxy_text"] or "keine"}')
    adbe = next(r for r in rows if r['ticker'] == 'ADBE')
    print(
        'ADBE: CAGR3={:.2%} LongProxy={:.2%} g_base={:.2%} decay={:.2%} '
        'ROE={:.2%} Payout={:.2%} SGR={:.2%} g_expected={:.2%} gap={:+.1f}pp'.format(
            adbe['cagr3'], adbe['cagr5'], adbe['gbase'], adbe['decay'], adbe['roe'],
            adbe['payout'], adbe['sgr'], adbe['g_expected'], adbe['gap_pp']
        )
    )
    print('LibreOffice check:', {k: v for k, v in val.items() if k not in ('errors_growth', 'errors_summary')})
    if val['errors_growth'] or val['errors_summary']:
        print('ERRORS growth:', val['errors_growth'][:10])
        print('ERRORS summary:', val['errors_summary'][:10])
    print('Geschrieben:', OUT_CSV)
    print('Geschrieben:', OUT_XLSX)
    print('Aktualisiert:', SUMMARY_CSV)
    print('Aktualisiert:', SUMMARY_XLSX)


if __name__ == '__main__':
    main()
