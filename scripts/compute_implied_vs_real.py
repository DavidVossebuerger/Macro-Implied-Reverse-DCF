#!/usr/bin/env python3
"""
Compare the Reverse-DCF implied 5-year revenue CAGR (Base case) with the
realized revenue CAGR from the available quarterly history.

Realized CAGR:
  first complete positive TTM (4 quarters) -> last complete positive TTM
  years = actual days between the two TTM end dates / 365.25
  CAGR = (TTM_last / TTM_first) ^ (1 / years) - 1

Delta = implied 5-year CAGR - realized revenue CAGR, in percentage points.
For no-solution workbooks (status != OK), delta is left empty.
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import openpyxl
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import build_reverse_dcf_models as b

ROOT = SCRIPT_DIR.parent
LEGACY_DATA_DIR = ROOT / 'data' / 'legacy_nasdaq100'
MANIFEST_CSV = LEGACY_DATA_DIR / 'financials_manifest.csv'
SUMMARY_CSV = ROOT / 'results' / 'legacy_nasdaq100' / 'reverse_dcf_summary.csv'
OUT_DIR = ROOT / 'results' / 'legacy_nasdaq100'
OUT_CSV = OUT_DIR / 'reverse_dcf_implied_vs_real.csv'
OUT_XLSX = OUT_DIR / 'reverse_dcf_implied_vs_real.xlsx'

NAVY = b.NAVY
WHITE = b.WHITE
TEXT_DARK = b.TEXT_DARK
TEXT_GRAY = b.TEXT_GRAY
FONT_TITLE = Font(name='Arial', size=16, bold=True, color=WHITE)
FONT_SECTION = b.FONT_SECTION
FONT_LABEL = b.FONT_LABEL
FONT_LABEL_BOLD = b.FONT_LABEL_BOLD
FONT_NOTE = b.FONT_NOTE
FONT_SMALL = Font(name='Arial', size=9, color=TEXT_DARK)
FILL_NAVY = PatternFill('solid', fgColor=NAVY)
FILL_BLUE = PatternFill('solid', fgColor=b.BLUE)
FILL_LIGHT_BLUE = PatternFill('solid', fgColor=b.LIGHT_BLUE)
FILL_LIGHT_GRAY = PatternFill('solid', fgColor=b.LIGHT_GRAY)
FILL_GREEN = PatternFill('solid', fgColor=b.GREEN)
FILL_ORANGE = PatternFill('solid', fgColor=b.ORANGE)
FILL_YELLOW = PatternFill('solid', fgColor=b.YELLOW)
FILL_PALE_BLUE = PatternFill('solid', fgColor=b.PALE_BLUE)
thin = Side(style='thin', color='BFBFBF')
hair = Side(style='hair', color='D9D9D9')
BORDER_THIN = Border(left=thin, right=thin, top=thin, bottom=thin)
BOTTOM_HAIR = Border(bottom=hair)


def resolve_workbook_path(stored_file: str):
    """Resolve a manifest workbook path in the cleaned-up repository layout."""
    p = Path(str(stored_file))
    candidates = []
    if p.is_absolute():
        candidates.append(p)
    else:
        candidates.extend([
            ROOT / p,
            LEGACY_DATA_DIR / p,
            ROOT / 'data' / 'pplx_financials' / p.name,
            LEGACY_DATA_DIR / 'pplx_financials' / p.name,
        ])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def compute():
    with open(MANIFEST_CSV, encoding='utf-8-sig', newline='') as fh:
        manifest = list(csv.DictReader(fh))
    summary = pd.read_csv(SUMMARY_CSV)
    summary_by_ticker = summary.drop_duplicates('ticker').set_index('ticker')
    resolved = {}
    missing = []
    for m in manifest:
        path = resolve_workbook_path(m['file'])
        if path is None:
            missing.append(f"{m['ticker']}: {m['file']}")
        else:
            resolved[m['ticker']] = path
    if missing:
        raise FileNotFoundError(
            f'{len(missing)} Workbooks nicht gefunden (Manifest {MANIFEST_CSV}): ' + ', '.join(missing[:5])
        )
    rows = []
    for m in manifest:
        ticker = m['ticker']
        wb = openpyxl.load_workbook(resolved[ticker], read_only=True, data_only=True)
        dates, inc = b.read_sheet(wb, 'INCOME_STATEMENT')
        wb.close()
        rev = b.get(inc, 'Total Revenues')
        rev_ttm = b.ttm(rev)
        valid = np.where(np.isfinite(rev_ttm) & (rev_ttm > 0))[0]
        if len(valid) >= 2:
            i0, i1 = int(valid[0]), int(valid[-1])
            t0, t1 = float(rev_ttm[i0]), float(rev_ttm[i1])
            start, end = dates[i0], dates[i1]
            years = (end - start).days / 365.25
            if years > 0:
                realized = (t1 / t0) ** (1.0 / years) - 1.0
            else:
                realized = np.nan
        else:
            t0 = t1 = np.nan
            years = np.nan
            realized = np.nan
            start = end = None

        if ticker not in summary_by_ticker.index:
            raise KeyError(f'Ticker {ticker} fehlt in {SUMMARY_CSV}')
        srow = summary_by_ticker.loc[ticker]
        status = str(srow['status'])
        ok = status.strip().upper() == 'OK'
        implied = float(srow['implied_5y_cagr']) if ok and pd.notna(srow['implied_5y_cagr']) else np.nan
        delta_pp = (implied - realized) * 100.0 if np.isfinite(implied) and np.isfinite(realized) else np.nan

        notes = []
        if not ok:
            notes.append('Kein Implied CAGR: Status KEINE LÖSUNG')
        if np.isfinite(years) and years < 3.9:
            notes.append(f'Kurze Historie: {years:.2f} Jahre (weniger als 4J)')
        rows.append({
            'ticker': ticker,
            'company': m['name'],
            'status': status,
            'implied_5y_cagr': implied,
            'realized_revenue_cagr': realized,
            'delta_implied_minus_real_pp': delta_pp,
            'realized_start': start.strftime('%Y-%m-%d') if start is not None else '',
            'realized_end': end.strftime('%Y-%m-%d') if end is not None else '',
            'realized_years': years,
            'ttm_start_local_m': t0,
            'ttm_end_local_m': t1,
            'n_quarters': len(rev),
            'note': '; '.join(notes),
        })
    df = pd.DataFrame(rows)
    # Rank valid deltas: 1 = highest implied CAGR above realized CAGR
    valid_idx = df['delta_implied_minus_real_pp'].dropna().sort_values(ascending=False).index
    df['rank_delta'] = np.nan
    for rank, idx in enumerate(valid_idx, 1):
        df.loc[idx, 'rank_delta'] = rank
    df = df.sort_values('delta_implied_minus_real_pp', ascending=False, na_position='last').reset_index(drop=True)
    df['rank_delta'] = df['rank_delta'].astype('Int64')
    cols = ['rank_delta', 'ticker', 'company', 'status', 'implied_5y_cagr',
            'realized_revenue_cagr', 'delta_implied_minus_real_pp',
            'realized_start', 'realized_end', 'realized_years',
            'ttm_start_local_m', 'ttm_end_local_m', 'n_quarters', 'note']
    df = df[cols]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False, encoding='utf-8-sig')
    return df


def write_xlsx(df):
    wb = Workbook()
    ws = wb.active
    ws.title = 'Implied vs Real'
    ws.sheet_view.showGridLines = False
    widths = {'A': 8, 'B': 9, 'C': 28, 'D': 44, 'E': 16, 'F': 18, 'G': 20,
              'H': 13, 'I': 13, 'J': 10, 'K': 15, 'L': 15, 'M': 9, 'N': 44}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    ws.merge_cells('A1:N1')
    c = ws['A1']
    c.value = 'Reverse DCF: Implied 5J Revenue CAGR vs. realisierter Umsatz-CAGR'
    c.font = FONT_TITLE
    c.fill = FILL_NAVY
    c.alignment = Alignment(horizontal='center', vertical='center')
    ws.row_dimensions[1].height = 28
    ws.merge_cells('A2:N2')
    c = ws['A2']
    c.value = ('Delta = Implied 5J-CAGR (Basis) − realisierter Umsatz-CAGR in Prozentpunkten. '
               'Realisiert: erste bis letzte positive TTM-Periode (4 Quartale), annualisiert mit '
               'Kalendertagen/365,25. Die meisten Titel haben ~4,0 Jahre Historie (nicht 5), '
               'kurze Historien sind in Spalte N markiert. KEINE LÖSUNG = kein Delta.')
    c.font = FONT_NOTE
    c.alignment = Alignment(wrap_text=True, vertical='top')
    ws.row_dimensions[2].height = 34

    # Summary stats
    valid = df['delta_implied_minus_real_pp'].dropna()
    stats = [
        ('Titel mit Delta', f'{len(valid)} von {len(df)}'),
        ('Median Delta (pp)', f'{valid.median():+.1f}'),
        ('Mittelwert Delta (pp)', f'{valid.mean():+.1f}'),
        ('Positiv (Implied > Real)', f'{(valid > 0).sum()}'),
        ('Negativ (Implied < Real)', f'{(valid < 0).sum()}'),
    ]
    ws.merge_cells('A4:N4')
    c = ws['A4']
    c.value = 'ÜBERBLICK'
    c.font = FONT_SECTION
    c.fill = FILL_LIGHT_BLUE
    c.alignment = Alignment(vertical='center', indent=1)
    ws.row_dimensions[4].height = 18
    col = 1
    for label, value in stats:
        lc = ws.cell(row=5, column=col, value=label)
        lc.font = Font(name='Arial', size=8, color=TEXT_GRAY)
        lc.alignment = Alignment(wrap_text=True, vertical='center')
        vc = ws.cell(row=5, column=col + 1, value=value)
        vc.font = Font(name='Arial', size=11, bold=True, color=NAVY)
        vc.alignment = Alignment(horizontal='left', vertical='center')
        col += 2
    ws.row_dimensions[5].height = 22

    headers = ['Rang', 'Ticker', 'Unternehmen', 'Status', 'Implied 5J CAGR',
               'Realisiert (CAGR)', 'Delta (pp)', 'Start TTM', 'Ende TTM',
               'Jahre', 'TTM Start (Mio.)', 'TTM Ende (Mio.)', 'Quartale', 'Hinweis']
    header_row = 7
    for j, h in enumerate(headers, 1):
        cell = ws.cell(row=header_row, column=j, value=h)
        cell.font = Font(name='Arial', size=9, bold=True, color=WHITE)
        cell.fill = FILL_BLUE
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        cell.border = BORDER_THIN
    ws.row_dimensions[header_row].height = 30

    for i, r in enumerate(df.to_dict('records'), start=header_row + 1):
        vals = [r['rank_delta'], r['ticker'], r['company'], r['status'],
                r['implied_5y_cagr'], r['realized_revenue_cagr'],
                r['delta_implied_minus_real_pp'], r['realized_start'],
                r['realized_end'], r['realized_years'], r['ttm_start_local_m'],
                r['ttm_end_local_m'], r['n_quarters'], r['note']]
        ok = r['status'] == 'OK'
        for j, v in enumerate(vals, 1):
            if isinstance(v, float) and math.isnan(v):
                v = None
            if pd.isna(v) if not isinstance(v, str) else False:
                v = None
            cell = ws.cell(row=i, column=j, value=v)
            cell.font = FONT_SMALL
            cell.border = BOTTOM_HAIR
            if j == 1:
                cell.alignment = Alignment(horizontal='center')
            elif j == 2:
                cell.font = Font(name='Arial', size=9, bold=True, color=TEXT_DARK)
                cell.alignment = Alignment(horizontal='left')
            elif j == 3:
                cell.alignment = Alignment(horizontal='left')
            elif j == 4:
                cell.alignment = Alignment(horizontal='left', wrap_text=True)
                cell.fill = FILL_GREEN if ok else FILL_ORANGE
            elif j in (5, 6):
                cell.number_format = '0.00%'
                cell.alignment = Alignment(horizontal='right')
            elif j == 7:
                cell.number_format = '+0.0" pp";-0.0" pp";0.0" pp"'
                cell.alignment = Alignment(horizontal='right')
                cell.font = Font(name='Arial', size=9, bold=True,
                                 color=(b.ORANGE_DARK if isinstance(v, (int, float)) and v > 0
                                        else (b.GREEN_DARK if isinstance(v, (int, float)) and v < 0 else TEXT_GRAY)))
                if isinstance(v, (int, float)):
                    cell.fill = FILL_ORANGE if v > 0 else FILL_GREEN
            elif j in (8, 9):
                cell.alignment = Alignment(horizontal='center')
            elif j == 10:
                cell.number_format = '0.00'
                cell.alignment = Alignment(horizontal='right')
            elif j in (11, 12):
                cell.number_format = '#,##0.0'
                cell.alignment = Alignment(horizontal='right')
            elif j == 13:
                cell.number_format = '0'
                cell.alignment = Alignment(horizontal='center')
            else:
                cell.alignment = Alignment(horizontal='left', wrap_text=True)
        if not ok:
            ws.row_dimensions[i].height = 26
    last_row = header_row + len(df)
    ws.auto_filter.ref = f'A{header_row}:N{last_row}'
    ws.freeze_panes = f'C{header_row + 1}'

    # Bottom note
    note_row = last_row + 2
    ws.merge_cells(start_row=note_row, start_column=1, end_row=note_row + 2, end_column=14)
    nc = ws.cell(row=note_row, column=1)
    nc.value = ('Methodik: realisierter Umsatz-CAGR = (TTM_Ende / TTM_Start)^(1 / Jahre) − 1, '
                'wobei TTM die Summe der letzten vier Quartale ist und die Jahre aus der tatsächlichen '
                'Differenz der TTM-Stichtage (Tage / 365,25) berechnet werden. Delta positiv = Markt '
                'preist höheres Wachstum ein als realisiert; Delta negativ = Markt preist niedrigeres '
                'Wachstum ein als realisiert. Implied 5J-CAGR stammt aus dem jeweiligen Reverse-DCF-Workbook '
                '(Basis: 5J-Durchschnitt der TTM-Treiber). Keine Anlageberatung.')
    nc.font = FONT_NOTE
    nc.alignment = Alignment(wrap_text=True, vertical='top')
    for rr in range(note_row, note_row + 3):
        ws.row_dimensions[rr].height = 18

    for ws2 in [ws]:
        ws2.page_setup.orientation = 'landscape'
        ws2.sheet_properties.pageSetUpPr.fitToPage = True
        ws2.page_setup.fitToWidth = 1
        ws2.page_setup.fitToHeight = 0
    wb.calculation.calcMode = 'auto'
    wb.calculation.fullCalcOnLoad = True
    wb.properties.title = 'Reverse DCF Implied vs Realized Revenue CAGR'
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wb.save(OUT_XLSX)


def main():
    df = compute()
    write_xlsx(df)
    valid = df['delta_implied_minus_real_pp'].dropna()
    print(f'Wrote {OUT_CSV} ({len(df)} rows)')
    print(f'Wrote {OUT_XLSX}')
    print(f'Valid deltas: {len(valid)}/{len(df)} | median {valid.median():+.1f} pp | mean {valid.mean():+.1f} pp')
    print(f'Positive: {(valid > 0).sum()} | Negative: {(valid < 0).sum()}')
    print('\nTop 8 (Implied above Real):')
    print(df.dropna(subset=['delta_implied_minus_real_pp']).head(8)[
        ['rank_delta', 'ticker', 'implied_5y_cagr', 'realized_revenue_cagr', 'delta_implied_minus_real_pp', 'realized_years']
    ].to_string(index=False))
    print('\nBottom 8 (Implied below Real):')
    print(df.dropna(subset=['delta_implied_minus_real_pp']).sort_values('delta_implied_minus_real_pp').head(8)[
        ['rank_delta', 'ticker', 'implied_5y_cagr', 'realized_revenue_cagr', 'delta_implied_minus_real_pp', 'realized_years']
    ].to_string(index=False))


if __name__ == '__main__':
    main()
