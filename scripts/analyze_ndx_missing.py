#!/usr/bin/env python3
"""
Diagnose der nicht paarweise abgedeckten Nasdaq-100-Gewichte ("fehlende 17,94 %").

Liest:
- data/market/nasdaq100_weights.csv
- reverse_dcf_summary.csv
- reverse_dcf_growth_expectation.csv
- nasdaq100_overpricing.csv

Schreibt:
- nasdaq100_missing_analysis.csv
- nasdaq100_missing_analysis.xlsx
"""
import os
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd
import openpyxl
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(ROOT, 'data/market/nasdaq100_weights.csv')
SUMMARY = os.path.join(ROOT, 'reverse_dcf_summary.csv')
GROWTH = os.path.join(ROOT, 'reverse_dcf_growth_expectation.csv')
NDX = os.path.join(ROOT, 'nasdaq100_overpricing.csv')
OUT_CSV = os.path.join(ROOT, 'nasdaq100_missing_analysis.csv')
OUT_XLSX = os.path.join(ROOT, 'nasdaq100_missing_analysis.xlsx')

NAVY = '1F3864'
BLUE = '2E75B6'
WHITE = 'FFFFFF'
TEXT_DARK = '1F1F1F'
TEXT_GRAY = '595959'
GREEN = 'E2EFDA'
ORANGE = 'FCE4D6'
YELLOW = 'FFF2CC'
GREY = 'F2F2F2'
LIGHT_BLUE = 'DDEBF7'

FONT_TITLE = Font(name='Arial', size=14, bold=True, color=WHITE)
FONT_HDR = Font(name='Arial', size=9, bold=True, color=WHITE)
FONT_BODY = Font(name='Arial', size=9, color=TEXT_DARK)
FONT_BOLD = Font(name='Arial', size=9, bold=True, color=TEXT_DARK)
FONT_NAVY = Font(name='Arial', size=9, bold=True, color=NAVY)
FONT_NOTE = Font(name='Arial', size=8, color=TEXT_GRAY)
FONT_KPI = Font(name='Arial', size=10, bold=True, color=NAVY)
FILL_NAVY = PatternFill('solid', fgColor=NAVY)
FILL_BLUE = PatternFill('solid', fgColor=BLUE)
FILL_GREEN = PatternFill('solid', fgColor=GREEN)
FILL_ORANGE = PatternFill('solid', fgColor=ORANGE)
FILL_YELLOW = PatternFill('solid', fgColor=YELLOW)
FILL_GREY = PatternFill('solid', fgColor=GREY)
FILL_LIGHT_BLUE = PatternFill('solid', fgColor=LIGHT_BLUE)
BORDER_THIN = Border(left=Side(style='thin', color='BFBFBF'),
                     right=Side(style='thin', color='BFBFBF'),
                     top=Side(style='thin', color='BFBFBF'),
                     bottom=Side(style='thin', color='BFBFBF'))
BOTTOM_HAIR = Border(bottom=Side(style='thin', color='D9D9D9'))


def fmt_pct(v):
    return '' if pd.isna(v) else f'{v:.1%}'


def fmt_pp(v):
    return '' if pd.isna(v) else f'{v:+.1f} pp'


def main():
    s = pd.read_csv(SUMMARY).set_index('ticker')
    g = pd.read_csv(GROWTH).set_index('ticker')
    w = pd.read_csv(WEIGHTS).set_index('symbol')
    ndx = pd.read_csv(NDX)

    miss = ndx[ndx['contribution_to_ndx_gap_pp'].isna()].copy()
    assert len(miss) == 21
    miss['weight'] = miss['ndx_weight_pct']

    def classify(t):
        gexp_ok = pd.notna(g.loc[t, 'g_expected'])
        if not gexp_ok:
            if g.loc[t, 'fcf_status'] == 'TTM FCF <= 0':
                return 'A'
            return 'B'
        if pd.notna(s.loc[t, 'implied_5y_cagr_last_ttm']):
            return 'C'
        return 'D'

    miss['bucket'] = miss['ticker'].map(classify)
    labels = {
        'A': 'A: kein g_expected – TTM-FCF ≤ 0',
        'B': 'B: kein g_expected – positive FCF-Historie < 2J',
        'C': 'C: g_expected da, DCF-Basis gescheitert; Last-TTM-Lösung da',
        'D': 'D: g_expected da, DCF-Basis & Last-TTM gescheitert',
    }
    miss['bucket_label'] = miss['bucket'].map(labels)

    rows = []
    for _, r in miss.sort_values('weight', ascending=False).iterrows():
        t = r['ticker']
        last = s.loc[t, 'implied_5y_cagr_last_ttm']
        gexp = r['g_expected']
        prov_gap = (last - gexp) * 100.0 if pd.notna(last) and pd.notna(gexp) else np.nan
        prov_contrib = prov_gap * r['weight'] / 100.0 if pd.notna(prov_gap) else np.nan
        base = s.loc[t, 'fcf_margin_base']
        latest = s.loc[t, 'fcf_margin_last']
        reason = [
            f"Status: {r['dcf_status']}",
            f"TTM-FCF: {g.loc[t, 'fcf_ttm_end_local_m']:,.1f} Mio. {g.loc[t, 'reporting_ccy']}",
        ]
        if pd.notna(g.loc[t, 'years_long']):
            reason.append(f"positive FCF-Historie: {g.loc[t, 'years_long']:.2f}J")
        if pd.notna(prov_gap):
            reason.append('Last-TTM-Gap nur Szenario, nicht Primärwert')
        rows.append({
            'rank_ndx': int(r['rank_ndx_weight']),
            'ticker': t,
            'company': r['company'],
            'bucket': r['bucket'],
            'bucket_label': labels[r['bucket']],
            'ndx_weight_pct': r['weight'],
            'market_cap_b_usd': r['market_cap_b_usd'],
            'fcf_ttm_local_m': g.loc[t, 'fcf_ttm_end_local_m'],
            'years_long': g.loc[t, 'years_long'],
            'fcf_margin_base': base,
            'fcf_margin_last_ttm': latest,
            'g_expected': gexp,
            'implied_base': r['implied_5y_cagr'],
            'implied_last_ttm': last,
            'provisional_gap_pp': prov_gap,
            'provisional_contrib_pp': prov_contrib,
            'reason': '; '.join(reason),
        })
    df = pd.DataFrame(rows)

    # Bucket summary
    bsum = df.groupby('bucket').agg(n=('ticker', 'size'), weight=('ndx_weight_pct', 'sum'),
                                    provisional_contrib=('provisional_contrib_pp', 'sum'))
    bsum['label'] = [labels[b] for b in bsum.index]

    rec = df[df['provisional_gap_pp'].notna()]
    rec_weight = float(rec['ndx_weight_pct'].sum())
    rec_contrib = float(rec['provisional_contrib_pp'].sum())
    base_paired = ndx[ndx['contribution_to_ndx_gap_pp'].notna()]
    base_w = float(base_paired['ndx_weight_pct'].sum())
    base_contrib = float(base_paired['contribution_to_ndx_gap_pp'].sum())
    base_gap = base_contrib / base_w * 100.0
    scen_w = base_w + rec_weight
    scen_contrib = base_contrib + rec_contrib
    scen_gap = scen_contrib / scen_w * 100.0
    missing_w = float(df['ndx_weight_pct'].sum())

    df.to_csv(OUT_CSV, index=False, encoding='utf-8-sig')

    # ---------------- Workbook ----------------
    wb = Workbook()
    ws = wb.active
    ws.title = 'Fehlende 18%'
    ws.sheet_view.showGridLines = False
    ncol = 16
    headers = [
        'Rang NDX', 'Ticker', 'Unternehmen', 'NDX-Gewicht', 'Marktkap. Mrd. USD',
        'Kategorie', 'TTM-FCF (Mio. lokal)', 'Positive Historie (J)', 'FCFF-Marge Basis',
        'FCFF-Marge letztes TTM', 'g_expected', 'Implied Basis', 'Implied Last TTM',
        'Prov. Gap (pp)', 'Prov. Beitrag (pp)', 'Was fehlt / Hinweis'
    ]
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=ncol)
    c = ws.cell(row=1, column=1, value='Nasdaq 100: Diagnose der fehlenden 17,94 % (21 Titel)')
    c.font = FONT_TITLE
    c.fill = FILL_NAVY
    c.alignment = Alignment(vertical='center', indent=1)
    ws.row_dimensions[1].height = 28

    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=ncol)
    c = ws.cell(row=2, column=1, value=(
        'Warum fehlt der Gap? Kategorien: A = kein g_expected, weil TTM-FCF ≤ 0; '
        'B = kein g_expected, weil positive FCF-Historie kürzer als 2 Jahre; '
        'C = g_expected vorhanden, aber DCF-Basis gescheitert (FCFF-Marge ≤ 0), '
        'jedoch Last-TTM-Szenario lösbar; D = g_expected vorhanden, DCF-Basis und Last-TTM gescheitert. '
        'Last-TTM-Werte sind ein Szenario aus den bestehenden Workbooks, nicht der Primärwert.'
    ))
    c.font = FONT_NOTE
    c.alignment = Alignment(wrap_text=True, vertical='top', indent=1)
    ws.row_dimensions[2].height = 42

    ws.merge_cells(start_row=4, start_column=1, end_row=4, end_column=ncol)
    c = ws.cell(row=4, column=1, value='ÜBERBLICK')
    c.font = FONT_HDR
    c.fill = FILL_NAVY
    c.alignment = Alignment(vertical='center', indent=1)
    ws.row_dimensions[4].height = 18

    a_w = float(bsum.loc['A', 'weight']) if 'A' in bsum.index else 0.0
    b_w = float(bsum.loc['B', 'weight']) if 'B' in bsum.index else 0.0
    c_w = float(bsum.loc['C', 'weight']) if 'C' in bsum.index else 0.0
    d_w = float(bsum.loc['D', 'weight']) if 'D' in bsum.index else 0.0
    kpis = [
        ('Fehlende Titel', '21'),
        ('Fehlendes NDX-Gewicht', f'{missing_w:.2f} %'),
        ('A: kein g_expected – TTM-FCF ≤ 0', f"{int(bsum.loc['A','n']) if 'A' in bsum.index else 0} Titel · {a_w:.2f} %"),
        ('B: kein g_expected – FCF-Historie < 2J', f"{int(bsum.loc['B','n']) if 'B' in bsum.index else 0} Titel · {b_w:.2f} %"),
        ('C: g_expected da, Last-TTM-Lösung da', f"{int(bsum.loc['C','n']) if 'C' in bsum.index else 0} Titel · {c_w:.2f} %"),
        ('D: g_expected da, DCF Basis + Last-TTM gescheitert', f"{int(bsum.loc['D','n']) if 'D' in bsum.index else 0} Titel · {d_w:.2f} %"),
        ('Größte fehlende Brocken', 'AMZN 4,78 %, MU 4,14 %, SPCX 3,01 %, INTC 1,39 %'),
        ('Primärer Gap (80 Titel, 82,06 %)', f'{base_gap:+.2f} pp'),
        ('Szenario + Last-TTM (85 Titel, 87,62 %)', f'{scen_gap:+.2f} pp'),
        ('Beitrag zum Gesamtindex primär / Szenario', f'{base_contrib:+.2f} pp / {scen_contrib:+.2f} pp'),
        ('Restgewinn nach Last-TTM-Szenario', f'{a_w + b_w + d_w:.2f} %'),
    ]
    r = 5
    for label, val in kpis:
        a = ws.cell(row=r, column=1, value=label)
        b = ws.cell(row=r, column=4, value=val)
        a.font = FONT_BODY
        a.fill = FILL_GREY
        a.border = BOTTOM_HAIR
        b.font = FONT_KPI
        b.alignment = Alignment(horizontal='left')
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=3)
        r += 1

    table_header_row = r + 1
    ws.merge_cells(start_row=table_header_row, start_column=1, end_row=table_header_row, end_column=ncol)
    c = ws.cell(row=table_header_row, column=1, value='DIE 21 FEHLENDEN TITEL (sortiert nach NDX-Gewicht)')
    c.font = FONT_HDR
    c.fill = FILL_NAVY
    c.alignment = Alignment(vertical='center', indent=1)
    ws.row_dimensions[table_header_row].height = 18

    hr = table_header_row + 1
    for j, h in enumerate(headers, 1):
        cell = ws.cell(row=hr, column=j, value=h)
        cell.font = FONT_HDR
        cell.fill = FILL_BLUE
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        cell.border = BORDER_THIN
    ws.row_dimensions[hr].height = 34

    for i, (_, row) in enumerate(df.iterrows(), start=hr + 1):
        vals = [
            row['rank_ndx'], row['ticker'], row['company'], row['ndx_weight_pct'] / 100.0,
            row['market_cap_b_usd'], row['bucket'], row['fcf_ttm_local_m'],
            row['years_long'] if pd.notna(row['years_long']) else None,
            row['fcf_margin_base'] if pd.notna(row['fcf_margin_base']) else None,
            row['fcf_margin_last_ttm'] if pd.notna(row['fcf_margin_last_ttm']) else None,
            row['g_expected'] if pd.notna(row['g_expected']) else None,
            row['implied_base'] if pd.notna(row['implied_base']) else None,
            row['implied_last_ttm'] if pd.notna(row['implied_last_ttm']) else None,
            row['provisional_gap_pp'] if pd.notna(row['provisional_gap_pp']) else None,
            row['provisional_contrib_pp'] if pd.notna(row['provisional_contrib_pp']) else None,
            row['reason'],
        ]
        for j, v in enumerate(vals, 1):
            cell = ws.cell(row=i, column=j, value=v)
            cell.font = FONT_BODY
            cell.border = BOTTOM_HAIR
            if j == 1:
                cell.alignment = Alignment(horizontal='center')
            elif j == 2:
                cell.font = FONT_BOLD
            elif j == 4:
                cell.number_format = '0.00%'
                cell.alignment = Alignment(horizontal='right')
            elif j == 5:
                cell.number_format = '#,##0.0'
                cell.alignment = Alignment(horizontal='right')
            elif j == 6:
                cell.alignment = Alignment(horizontal='center')
                cell.fill = {'A': FILL_ORANGE, 'B': FILL_YELLOW, 'C': FILL_GREEN, 'D': FILL_GREY}.get(row['bucket'], FILL_GREY)
            elif j == 7:
                cell.number_format = '#,##0.0'
                cell.alignment = Alignment(horizontal='right')
            elif j == 8:
                cell.number_format = '0.00'
                cell.alignment = Alignment(horizontal='right')
            elif j in (9, 10, 11, 12, 13):
                cell.number_format = '0.00%'
                cell.alignment = Alignment(horizontal='right')
            elif j == 14:
                cell.number_format = '+0.0" pp";-0.0" pp";0.0" pp"'
                cell.alignment = Alignment(horizontal='right')
            elif j == 15:
                cell.number_format = '+0.00" pp";-0.00" pp";0.00" pp"'
                cell.alignment = Alignment(horizontal='right')
            else:
                cell.alignment = Alignment(horizontal='left', wrap_text=True)

    last_row = hr + len(df)
    tot = last_row + 1
    ws.cell(row=tot, column=3, value='Summe fehlende Titel').font = FONT_BOLD
    ws.cell(row=tot, column=4, value=f'=SUM(D{hr+1}:D{last_row})').font = FONT_BOLD
    ws.cell(row=tot, column=4).number_format = '0.00%'
    ws.cell(row=tot, column=15, value=f'=SUM(O{hr+1}:O{last_row})').font = FONT_BOLD
    ws.cell(row=tot, column=15).number_format = '+0.00" pp";-0.00" pp";0.00" pp"'
    for j in range(1, ncol + 1):
        ws.cell(row=tot, column=j).fill = FILL_LIGHT_BLUE
        ws.cell(row=tot, column=j).border = BORDER_THIN
        ws.cell(row=tot, column=j).alignment = Alignment(horizontal='right' if j in (4, 15) else 'left')

    widths = {1: 7, 2: 8, 3: 25, 4: 10, 5: 12, 6: 7, 7: 13, 8: 10, 9: 11, 10: 11,
              11: 11, 12: 11, 13: 12, 14: 11, 15: 12, 16: 58}
    for col, wdt in widths.items():
        ws.column_dimensions[get_column_letter(col)].width = wdt
    ws.freeze_panes = f'C{hr + 1}'
    ws.auto_filter.ref = f'A{hr}:{get_column_letter(ncol)}{last_row}'
    ws.page_setup.orientation = 'landscape'
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0

    # ---------------- Methodik ----------------
    ms = wb.create_sheet('Methodik')
    ms.sheet_view.showGridLines = False
    ms.column_dimensions['A'].width = 38
    ms.column_dimensions['B'].width = 135
    ms['A1'] = 'Fehlende 17,94 % – Kategorien, Szenario und Grenzen'
    ms['A1'].font = FONT_TITLE
    ms.merge_cells('A1:B1')
    ms.row_dimensions[1].height = 24

    sections = [
        ('1. Kategorien', ''),
        ('A – TTM-FCF ≤ 0', f'{int(bsum.loc["A","n"])} Titel, {a_w:.2f}% Gewicht: AMZN, SPCX, MRNA, AEP, XEL, EXC, RKLB, MSTR, NBIS, CRWV. Bei negativem aktuellem TTM-FCF ist eine FCF-CAGR nach der Framework-Definition nicht berechenbar (Endwert ≤ 0).'),
        ('B – FCF-Historie < 2J', f'{int(bsum.loc["B","n"])} Titel, {b_w:.2f}% Gewicht: INTC, SNDK, CEG, HONA. Aktueller TTM-FCF positiv, aber die erste positive TTM-Periode liegt weniger als 2 Jahre zurück; der Long-Proxy (5J/10J) ist daher nicht berechenbar.'),
        ('C – DCF-Basis gescheitert, Last-TTM lösbar', f'{int(bsum.loc["C","n"])} Titel, {c_w:.2f}% Gewicht: MU, SHOP, TTWO, ALAB, ALNY. Die DCF-Basis verwendet den 5J-Durchschnitt der FCFF-Marge und ist negativ; das Last-TTM-Szenario (letztes TTM-Fenster) ist positiv und liefert bereits eine Implied-5J-CAGR im bestehenden Workbook (Spalte implied_5y_cagr_last_ttm).'),
        ('D – DCF-Basis & Last-TTM gescheitert', f'{int(bsum.loc["D","n"])} Titel, {d_w:.2f}% Gewicht: LITE, AXON. Beide FCFF-Margen (Basis und letztes TTM) sind negativ; es gibt keinen positiven DCF-Pfad, nur g_expected.'),
        ('2. Last-TTM-Szenario', ''),
        ('Was ist das?', 'Das Last-TTM-Szenario setzt die DCF-Treiber auf das letzte TTM-Fenster statt auf den 5J-Durchschnitt. Es ist im Screening bereits als Alternativszenario enthalten und empfindlicher gegenüber Zyklus-/Capex-Effekten; es ist kein Primärwert.'),
        ('Ergebnis', f'Für {len(rec)} Titel ({rec_weight:.2f}% Gewicht) liefert das Last-TTM-Szenario einen Implied-Wert. Zusammen mit dem Basissample: {int(bsum.loc["C","n"]) + int(bsum.loc["C","n"]) if False else 85} Titel, {scen_w:.2f}% Gewicht, gewichteter Gap {scen_gap:+.2f} pp (vorher {base_gap:+.2f} pp bei {base_w:.2f}%). Der Beitrag zum Gesamtindex sinkt von {base_contrib:+.2f} pp auf {scen_contrib:+.2f} pp, weil die 5 zusätzlichen Titel im gewichteten Mittel einen negativen provisorischen Gap von {(rec_contrib / rec_weight * 100):+.2f} pp haben (getrieben von MU und ALNY).'),
        ('Einzelwerte C', 'MU: Last-TTM-Implied 19,0% vs. g_expected 87,8% → Gap −68,8 pp bei 4,14% Gewicht (Beitrag −2,85 pp). SHOP: 99,9% vs. 16,8% → +83,1 pp (Beitrag +0,78 pp). TTWO: 36,7% vs. −3,3% → +40,0 pp. ALAB: 204,5% vs. 28,2% → +176,3 pp. ALNY: 20,6% vs. 142,0% → −121,4 pp.'),
        ('3. Was bleibt offen?', ''),
        ('Restgewicht', f'{a_w + b_w + d_w:.2f}% des Index: A {a_w:.2f}% + B {b_w:.2f}% + D {d_w:.2f}%. Allein AMZN (4,78%), SPCX (3,01%) und INTC (1,39%) machen 9,17% aus.'),
        ('Warum nicht einfach füllen?', 'Bei A und B fehlt die Datenbasis für die Framework-Formel (negativer oder zu kurzer FCF-Verlauf); bei D ist der DCF-Pfad negativ. Ersatzschätzungen (z. B. Levered/Unlevered-FCF-CAGRs aus RATIOS) wären methodisch inkonsistent, weil sie Quartalsendpunkte und teils Debt-Effekte enthalten. AMZN ist mit 4,78% der größte Einzelblock; sein Basis-DCF-Implied liegt bei 75,8%, aber TTM-FCF ist wegen 27% CapEx/Umsatz negativ (−46,9 Mrd. USD).'),
        ('4. Fazit für den Index', ''),
        ('Kernaussage', 'Die fehlenden 17,94% sind keine Zufallsstreuung: 9,47% haben negatives TTM-FCF (v. a. AMZN und SPCX), 2,51% zu kurze positive Historie, und 5,56% sind nur wegen der 5J-Durchschnittsmethode im DCF gescheitert (letztes TTM positiv). Mit Last-TTM-Szenario sinkt der gewichtete Gap von +28,58 pp auf +24,68 pp, bleibt aber deutlich positiv.'),
        ('Keine Anlageberatung', 'Quantitative Diagnose auf Basis der vorhandenen Workbooks; keine Empfehlung.'),
    ]
    r = 3
    for a, b in sections:
        ca = ms.cell(row=r, column=1, value=a)
        cb = ms.cell(row=r, column=2, value=b)
        if b == '':
            ca.font = FONT_HDR
            ca.fill = FILL_NAVY
            cb.fill = FILL_NAVY
            ms.row_dimensions[r].height = 18
        else:
            ca.font = FONT_BOLD
            ca.fill = FILL_GREY
            cb.font = FONT_BODY
            ca.alignment = Alignment(vertical='top', wrap_text=True)
            cb.alignment = Alignment(vertical='top', wrap_text=True)
            ms.row_dimensions[r].height = max(16, 13 * (int(len(b) / 125) + 1))
        ca.border = BOTTOM_HAIR
        cb.border = BOTTOM_HAIR
        r += 1

    wb.calculation.calcMode = 'auto'
    wb.calculation.fullCalcOnLoad = True
    wb.properties.title = 'Nasdaq 100 Missing 18% Analysis'
    wb.save(OUT_XLSX)

    # ---------------- Validierung mit LibreOffice ----------------
    tmp = tempfile.mkdtemp(prefix='lo_missing_')
    try:
        shutil.copy2(OUT_XLSX, os.path.join(tmp, 'nasdaq100_missing_analysis.xlsx'))
        profile = os.path.join(tmp, 'profile')
        cmd = ['soffice', '--headless', '--norestore', '--calc',
               f'-env:UserInstallation=file://{profile}',
               '--convert-to', 'xlsx', '--outdir', os.path.join(tmp, 'out'),
               os.path.join(tmp, 'nasdaq100_missing_analysis.xlsx')]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        out_dir = os.path.join(tmp, 'out')
        if not os.path.isdir(out_dir) or not os.listdir(out_dir):
            out_dir = tmp
        vwb = openpyxl.load_workbook(os.path.join(out_dir, 'nasdaq100_missing_analysis.xlsx'), data_only=True)
        vws = vwb['Fehlende 18%']
        errors = []
        data_rows = 0
        for rr in range(1, vws.max_row + 1):
            v = vws.cell(row=rr, column=2).value
            if isinstance(v, str) and len(v) <= 5 and v.isupper() and v != 'TICKER':
                data_rows += 1
            for cc in range(1, ncol + 1):
                cv = vws.cell(row=rr, column=cc).value
                if isinstance(cv, str) and (cv.startswith('#') or 'Err:' in cv):
                    errors.append((rr, cc, cv))
        print(f'Missing rows: {len(df)} | weight {missing_w:.2f}% | buckets A/B/C/D = {a_w:.2f}/{b_w:.2f}/{c_w:.2f}/{d_w:.2f}%')
        print(f'Last-TTM recoverable: {len(rec)} titles, {rec_weight:.2f}% weight, contrib {rec_contrib:+.2f} pp')
        print(f'Primary gap {base_gap:+.2f} pp ({base_w:.2f}% weight) -> scenario {scen_gap:+.2f} pp ({scen_w:.2f}% weight)')
        print(f'LibreOffice rc={res.returncode}, parsed data rows={data_rows}, errors={errors[:5]}')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print('Geschrieben:', OUT_CSV)
    print('Geschrieben:', OUT_XLSX)


if __name__ == '__main__':
    main()
