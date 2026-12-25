#!/usr/bin/env python3
"""
Nasdaq-100-Gewichtung nachstellen und Index-Overpricing aus dem Expected-Growth-Framework.

Datenbasis:
- data/market/nasdaq100_weights.csv: 101 QQQ-/Nasdaq-100-Aktiengewichte
  (Quelle: Invesco-QQQ-Holdings via ETFIQ, Stand 11.12.2026, Rohsumme 99,82%;
  Cash/Kollateral/Contra-Future ~0,18% entfernt und auf 100% normiert)
- reverse_dcf_growth_expectation.csv: Implied 5J-CAGR, g_expected, Gap etc.
- reverse_dcf_summary.csv: Status / Marktkapitalisierung / ROE etc.

Overpricing-Kennzahl:
  gewichteter Gap = Summe(w_i * Gap_i) / Summe(w_i) ueber paarweise vorhandene
  NDX-Titel (Implied 5J-CAGR und g_expected vorhanden), w_i = NDX-Gewicht.
  Gap_i = Implied_i - g_expected_i in Prozentpunkten.
  Positiver Gap = Markt preist mehr Wachstum ein als das Framework erlaubt.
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
NDX_WEIGHTS = os.path.join(ROOT, 'data/market/nasdaq100_weights.csv')
GROWTH_CSV = os.path.join(ROOT, 'reverse_dcf_growth_expectation.csv')
SUMMARY_CSV = os.path.join(ROOT, 'reverse_dcf_summary.csv')
OUT_CSV = os.path.join(ROOT, 'nasdaq100_overpricing.csv')
OUT_SUMMARY_CSV = os.path.join(ROOT, 'nasdaq100_overpricing_summary.csv')
OUT_XLSX = os.path.join(ROOT, 'nasdaq100_overpricing.xlsx')

NAVY = '1F3864'
BLUE = '2E75B6'
WHITE = 'FFFFFF'
TEXT_DARK = '1F1F1F'
TEXT_GRAY = '595959'
GREEN = 'E2EFDA'
ORANGE = 'FCE4D6'
GREY = 'F2F2F2'
LIGHT_BLUE = 'DDEBF7'

FONT_TITLE = Font(name='Arial', size=14, bold=True, color=WHITE)
FONT_HDR = Font(name='Arial', size=9, bold=True, color=WHITE)
FONT_BODY = Font(name='Arial', size=9, color=TEXT_DARK)
FONT_BOLD = Font(name='Arial', size=9, bold=True, color=TEXT_DARK)
FONT_NAVY = Font(name='Arial', size=9, bold=True, color=NAVY)
FONT_NOTE = Font(name='Arial', size=8, color=TEXT_GRAY)
FONT_KPI = Font(name='Arial', size=11, bold=True, color=NAVY)
FILL_NAVY = PatternFill('solid', fgColor=NAVY)
FILL_BLUE = PatternFill('solid', fgColor=BLUE)
FILL_GREEN = PatternFill('solid', fgColor=GREEN)
FILL_ORANGE = PatternFill('solid', fgColor=ORANGE)
FILL_GREY = PatternFill('solid', fgColor=GREY)
FILL_LIGHT_BLUE = PatternFill('solid', fgColor=LIGHT_BLUE)
BORDER_THIN = Border(left=Side(style='thin', color='BFBFBF'),
                     right=Side(style='thin', color='BFBFBF'),
                     top=Side(style='thin', color='BFBFBF'),
                     bottom=Side(style='thin', color='BFBFBF'))
BOTTOM_HAIR = Border(bottom=Side(style='thin', color='D9D9D9'))


def compute():
    weights = pd.read_csv(NDX_WEIGHTS)
    growth = pd.read_csv(GROWTH_CSV)
    summary = pd.read_csv(SUMMARY_CSV)

    assert len(weights) == 101, f'Erwarte 101 NDX-Gewichte, habe {len(weights)}'
    assert weights['symbol'].is_unique
    weights['weight_pct'] = weights['weight_pct'].astype(float)
    weights['weight_pct'] = weights['weight_pct'] / weights['weight_pct'].sum() * 100.0

    g = growth.merge(
        summary[['ticker', 'status', 'market_cap_usd_m', 'implied_5y_cagr_last_ttm']],
        on='ticker', how='left', suffixes=('', '_sum')
    )
    assert set(g['ticker']) == set(weights['symbol']), 'Universum und NDX-Gewichte passen nicht 1:1'
    wmap = weights.set_index('symbol')
    g['ndx_weight_pct'] = g['ticker'].map(wmap['weight_pct'])
    g['ndx_weight_qqq_pct'] = g['ticker'].map(wmap['weight_qqq_pct'])
    g['market_cap_b_usd'] = g['market_cap_usd_m'] / 1000.0
    g['paired'] = np.isfinite(g['implied_5y_cagr']) & np.isfinite(g['g_expected'])
    g['contribution_pp'] = np.where(
        g['paired'],
        g['ndx_weight_pct'] * g['gap_pp'] / 100.0,
        np.nan
    )
    # Zusatz-Szenario: Basissample plus die Titel, bei denen die DCF-Basis
    # scheitert, aber ein Last-TTM-Implied und g_expected vorhanden sind.
    g['scenario_implied'] = np.where(
        g['paired'], g['implied_5y_cagr'],
        np.where(np.isfinite(g['g_expected']) & np.isfinite(g['implied_5y_cagr_last_ttm']),
                 g['implied_5y_cagr_last_ttm'], np.nan)
    )
    g['scenario_paired'] = np.isfinite(g['scenario_implied']) & np.isfinite(g['g_expected'])
    g['scenario_gap_pp'] = np.where(
        g['paired'], g['gap_pp'],
        np.where(g['scenario_paired'],
                 (g['implied_5y_cagr_last_ttm'] - g['g_expected']) * 100.0, np.nan)
    )
    g['scenario_contribution_pp'] = np.where(
        g['scenario_paired'], g['ndx_weight_pct'] * g['scenario_gap_pp'] / 100.0, np.nan
    )
    g['scenario_flag'] = np.where(
        g['paired'], 'Basissample',
        np.where(g['scenario_paired'], 'Last-TTM-Szenario', '')
    )

    notes = []
    for _, r in g.iterrows():
        if r['paired']:
            if float(r['implied_5y_cagr']) > 1.0:
                notes.append('Implied 5J-CAGR > 100% (Extremwert)')
            else:
                notes.append('')
        elif not np.isfinite(r['g_expected']):
            fs = str(r.get('fcf_status', ''))
            if fs == 'TTM FCF <= 0':
                notes.append('kein g_expected (TTM-FCF <= 0)')
            elif fs:
                notes.append(f'kein g_expected ({fs})')
            else:
                notes.append('kein g_expected')
        elif not np.isfinite(r['implied_5y_cagr']):
            notes.append('kein Implied 5J-CAGR (DCF: KEINE LÖSUNG)')
        else:
            notes.append('')
    g['weighting_note'] = notes

    g = g.sort_values(['ndx_weight_pct', 'ticker'], ascending=[False, True]).reset_index(drop=True)
    g['rank_ndx_weight'] = np.arange(1, len(g) + 1)

    paired = g[g['paired']].copy()
    w = paired['ndx_weight_pct'].astype(float)
    paired_weight = float(w.sum())
    weighted_implied = float(np.average(paired['implied_5y_cagr'], weights=w))
    weighted_expected = float(np.average(paired['g_expected'], weights=w))
    weighted_gap = float(np.average(paired['gap_pp'], weights=w))
    weighted_median = float(
        paired.sort_values('gap_pp').assign(
            cum=lambda x: x['ndx_weight_pct'].cumsum() / x['ndx_weight_pct'].sum()
        ).loc[lambda x: x['cum'] >= 0.5, 'gap_pp'].iloc[0]
    )
    pos_weight = float(paired.loc[paired['gap_pp'] > 0, 'ndx_weight_pct'].sum())
    neg_weight = float(paired.loc[paired['gap_pp'] < 0, 'ndx_weight_pct'].sum())
    contrib_sum = float((paired['ndx_weight_pct'] * paired['gap_pp'] / 100.0).sum())
    ex_extreme = paired[paired['implied_5y_cagr'] <= 1.0]
    ex_extreme_weight = float(ex_extreme['ndx_weight_pct'].sum())
    ex_extreme_gap = float(np.average(ex_extreme['gap_pp'], weights=ex_extreme['ndx_weight_pct']))
    n_extreme = int((paired['implied_5y_cagr'] > 1.0).sum())

    cat_no_gexp = g[~np.isfinite(g['g_expected'])]
    cat_g_only = g[np.isfinite(g['g_expected']) & ~np.isfinite(g['gap_pp'])]

    scen = g[g['scenario_paired']].copy()
    sw = scen['ndx_weight_pct'].astype(float)
    scenario_weight = float(sw.sum())
    scenario_implied = float(np.average(scen['scenario_implied'], weights=sw))
    scenario_expected = float(np.average(scen['g_expected'], weights=sw))
    scenario_gap = float(np.average(scen['scenario_gap_pp'], weights=sw))
    scenario_contrib = float((scen['ndx_weight_pct'] * scen['scenario_gap_pp'] / 100.0).sum())
    scen_added = g[g['scenario_flag'] == 'Last-TTM-Szenario'].copy()
    added_weight = float(scen_added['ndx_weight_pct'].sum())
    added_contrib = float((scen_added['ndx_weight_pct'] * scen_added['scenario_gap_pp'] / 100.0).sum())
    added_gap = added_contrib / added_weight * 100.0 if added_weight > 0 else np.nan

    stats = {
        'n_ndx': len(weights),
        'ndx_weight_sum': float(weights['weight_pct'].sum()),
        'qqq_raw_equity_weight_sum': float(weights['weight_qqq_pct'].sum()),
        'cash_other_pct': 100.0 - float(weights['weight_qqq_pct'].sum()),
        'n_universe': len(g),
        'n_paired': len(paired),
        'paired_weight': paired_weight,
        'weighted_implied': weighted_implied,
        'weighted_expected': weighted_expected,
        'weighted_gap': weighted_gap,
        'weighted_median': weighted_median,
        'pos_weight_share': pos_weight / paired_weight,
        'neg_weight_share': neg_weight / paired_weight,
        'contrib_sum_pp': contrib_sum,
        'n_ex_extreme': n_extreme,
        'ex_extreme_weight': ex_extreme_weight,
        'ex_extreme_gap': ex_extreme_gap,
        'not_covered_weight': 100.0 - paired_weight,
        'n_no_gexp': len(cat_no_gexp),
        'weight_no_gexp': float(cat_no_gexp['ndx_weight_pct'].sum()),
        'n_gonly': len(cat_g_only),
        'weight_gonly': float(cat_g_only['ndx_weight_pct'].sum()),
        'top10_weight': float(weights.sort_values('weight_pct', ascending=False).head(10)['weight_pct'].sum()),
        'n_scenario': len(scen),
        'scenario_weight': scenario_weight,
        'scenario_implied': scenario_implied,
        'scenario_expected': scenario_expected,
        'scenario_gap': scenario_gap,
        'scenario_contrib_pp': scenario_contrib,
        'scenario_uncovered_weight': 100.0 - scenario_weight,
        'scenario_n_added': len(scen_added),
        'scenario_added_weight': added_weight,
        'scenario_added_gap': added_gap,
        'scenario_added_contrib_pp': added_contrib,
    }

    assert abs((weighted_implied - weighted_expected) * 100.0 - weighted_gap) < 1e-8
    assert abs(contrib_sum - weighted_gap * paired_weight / 100.0) < 1e-8
    assert abs(paired_weight + stats['weight_no_gexp'] + stats['weight_gonly'] - 100.0) < 1e-8
    assert abs(weights['weight_pct'].sum() - 100.0) < 1e-6
    assert abs((scenario_implied - scenario_expected) * 100.0 - scenario_gap) < 1e-8
    assert abs(scenario_contrib - scenario_gap * scenario_weight / 100.0) < 1e-8
    assert abs(scenario_contrib - (contrib_sum + added_contrib)) < 1e-8
    return g, weights, stats, paired, cat_no_gexp, cat_g_only


def write_outputs(g, weights, stats, paired, cat_no_gexp, cat_g_only):
    out = g.copy()
    csv_cols = [
        'rank_ndx_weight', 'ticker', 'company', 'ndx_weight_pct', 'ndx_weight_qqq_pct',
        'market_cap_b_usd', 'dcf_status', 'implied_5y_cagr', 'g_expected', 'gap_pp',
        'contribution_pp', 'scenario_implied', 'scenario_gap_pp', 'scenario_contribution_pp',
        'scenario_flag', 'decay', 'sgr', 'sgr_binding', 'fcf_status', 'weighting_note'
    ]
    out['sgr_binding'] = out['sgr_binding'].fillna('')
    out['scenario_flag'] = out['scenario_flag'].fillna('')
    out_csv = out[csv_cols].rename(columns={
        'contribution_pp': 'contribution_to_ndx_gap_pp',
        'scenario_implied': 'scenario_implied_5y_cagr',
        'scenario_gap_pp': 'scenario_gap_pp',
        'scenario_contribution_pp': 'scenario_contribution_to_ndx_gap_pp',
        'ndx_weight_qqq_pct': 'ndx_weight_qqq_raw_pct',
    })
    out_csv.to_csv(OUT_CSV, index=False, encoding='utf-8-sig')

    summary_rows = [
        ('ndx_constituents', stats['n_ndx'], 'Anzahl', '101 Aktien im QQQ-/Nasdaq-100-Holdings (ETFIQ/Invesco, 11.12.2026)'),
        ('qqq_raw_equity_weight_pct', stats['qqq_raw_equity_weight_sum'], '%', 'Rohgewicht der 101 Aktien in QQQ'),
        ('qqq_cash_other_pct', stats['cash_other_pct'], '%', 'Cash/Kollateral/Contra-Future in QQQ, ausgeschlossen und auf 100% normiert'),
        ('universe_constituents', stats['n_universe'], 'Anzahl', 'Unser Modelluniversum = Nasdaq 100 (1:1 gematcht)'),
        ('paired_constituents', stats['n_paired'], 'Anzahl', 'Implied 5J-CAGR und g_expected vorhanden'),
        ('paired_weight_pct', stats['paired_weight'], '%', 'Summe NDX-Gewicht der paarweise verfügbaren Ticker'),
        ('weighted_implied_5y_cagr_pct', stats['weighted_implied'] * 100.0, '%', 'Gewichtet mit NDX-Gewichten'),
        ('weighted_g_expected_pct', stats['weighted_expected'] * 100.0, '%', 'Gewichtet mit NDX-Gewichten'),
        ('weighted_gap_pp', stats['weighted_gap'], 'pp', 'Overpricing-Kennzahl: Implied minus g_expected'),
        ('weighted_median_gap_pp', stats['weighted_median'], 'pp', 'Gewichteter Median der Einzel-Gaps'),
        ('positive_gap_weight_share_pct', stats['pos_weight_share'] * 100.0, '%', 'Anteil am paarweisen Gewicht mit Gap > 0'),
        ('negative_gap_weight_share_pct', stats['neg_weight_share'] * 100.0, '%', 'Anteil am paarweisen Gewicht mit Gap < 0'),
        ('ex_extreme_implied_over_100pct_weighted_gap_pp', stats['ex_extreme_gap'], 'pp',
         f"ohne {stats['n_ex_extreme']} Titel mit Implied > 100% (verbleibendes Gewicht {stats['ex_extreme_weight']:.2f}%)"),
        ('full_ndx_min_contribution_pp', stats['contrib_sum_pp'], 'pp',
         'Summe w_i*Gap_i/100 über paarweise Titel; nicht abgedeckte Titel = 0 Gap unterstellt'),
        ('uncovered_ndx_weight_pct', stats['not_covered_weight'], '%', 'NDX-Gewicht ohne paarweisen Gap'),
        ('top10_weight_pct', stats['top10_weight'], '%', 'Gewicht der Top-10-NDX-Titel'),
        ('scenario_constituents', stats['n_scenario'], 'Anzahl',
         f"Basissample + {stats['scenario_n_added']} Titel mit Last-TTM-Implied statt fehlender DCF-Basis"),
        ('scenario_weight_pct', stats['scenario_weight'], '%', 'Abgedecktes NDX-Gewicht im Szenario + Last-TTM'),
        ('scenario_weighted_implied_5y_cagr_pct', stats['scenario_implied'] * 100.0, '%',
         'Gewichtet mit NDX-Gewichten; Last-TTM-Implied für die 5 Zusatztitel'),
        ('scenario_weighted_g_expected_pct', stats['scenario_expected'] * 100.0, '%',
         'Gewichtet mit NDX-Gewichten'),
        ('scenario_weighted_gap_pp', stats['scenario_gap'], 'pp',
         'Overpricing-Kennzahl im Szenario + Last-TTM'),
        ('scenario_full_ndx_min_contribution_pp', stats['scenario_contrib_pp'], 'pp',
         'Summe w_i*Gap_i/100 im Szenario; nicht abgedeckte Titel = 0 Gap unterstellt'),
        ('scenario_uncovered_ndx_weight_pct', stats['scenario_uncovered_weight'], '%',
         'NDX-Gewicht ohne Gap im Szenario + Last-TTM'),
    ]
    pd.DataFrame(summary_rows, columns=['metric', 'value', 'unit', 'note']).to_csv(
        OUT_SUMMARY_CSV, index=False, encoding='utf-8-sig'
    )

    # ---------------- Workbook ----------------
    wb = Workbook()
    ws = wb.active
    ws.title = 'NDX Overpricing'
    ws.sheet_view.showGridLines = False

    ncol = 13
    headers = [
        'Rang NDX', 'Ticker', 'Unternehmen', 'NDX-Gewicht', 'Marktkap. Mrd. USD',
        'Implied 5J-CAGR', 'g_expected', 'Gap (pp)', 'Beitrag NDX-Gap (pp)',
        'decay', 'SGR', 'DCF-Status', 'Hinweis / Abdeckung'
    ]
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=ncol)
    c = ws.cell(row=1, column=1, value='Nasdaq 100: nachgestellte Gewichtung & quantitatives Overpricing')
    c.font = FONT_TITLE
    c.fill = FILL_NAVY
    c.alignment = Alignment(vertical='center', horizontal='left', indent=1)
    ws.row_dimensions[1].height = 28

    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=ncol)
    c = ws.cell(row=2, column=1, value=(
        'Gewichte: QQQ-/Nasdaq-100-Holdings (Invesco/ETFIQ, Stand 11.12.2026; 101 Aktien, '
        'Cash/Kollateral entfernt und auf 100% normiert). Overpricing = gewichteter Gap '
        '(Implied 5J-CAGR − g_expected) in Prozentpunkten über die paarweise verfügbaren Titel. '
        'Positiv = Markt preist mehr Wachstum ein als das Framework.'
    ))
    c.font = FONT_NOTE
    c.alignment = Alignment(wrap_text=True, vertical='top', indent=1)
    ws.row_dimensions[2].height = 30

    ws.merge_cells(start_row=4, start_column=1, end_row=4, end_column=ncol)
    c = ws.cell(row=4, column=1, value='ÜBERBLICK')
    c.font = FONT_HDR
    c.fill = FILL_NAVY
    c.alignment = Alignment(vertical='center', indent=1)
    ws.row_dimensions[4].height = 18

    kpis = [
        ('Nasdaq-100-Aktien (QQQ-Holdings)', stats['n_ndx'], '0'),
        ('Unser Modelluniversum', stats['n_universe'], '0'),
        ('Paarweise verfügbar (Implied + g_expected)', stats['n_paired'], '0'),
        ('Paarweises NDX-Gewicht', stats['paired_weight'] / 100.0, '0.00%'),
        ('Top-10-Gewicht im NDX', stats['top10_weight'] / 100.0, '0.00%'),
        ('Gewichteter Implied 5J-CAGR', stats['weighted_implied'], '0.00%'),
        ('Gewichtetes g_expected', stats['weighted_expected'], '0.00%'),
        ('GEWICHTETER GAP / OVERPRICING', stats['weighted_gap'], '+0.0" pp";-0.0" pp";0.0" pp"'),
        ('Gewichteter Median-Gap', stats['weighted_median'], '+0.0" pp";-0.0" pp";0.0" pp"'),
        ('Gewichtsanteil positiver Gap', stats['pos_weight_share'], '0.0%'),
        ('Gewichtsanteil negativer Gap', stats['neg_weight_share'], '0.0%'),
        (f"Gewichteter Gap ohne Implied >100% ({stats['n_ex_extreme']} Titel)", stats['ex_extreme_gap'],
         '+0.0" pp";-0.0" pp";0.0" pp"'),
        ('NDX-Mindestbeitrag (nicht abgedeckte Titel = 0 Gap)', stats['contrib_sum_pp'],
         '+0.0" pp";-0.0" pp";0.0" pp"'),
        ('Nicht paarweise abgedecktes NDX-Gewicht', stats['not_covered_weight'] / 100.0, '0.00%'),
        (f"Szenario + Last-TTM: Titel ({stats['scenario_n_added']} zusätzlich)", stats['n_scenario'], '0'),
        ('Szenario + Last-TTM: NDX-Gewicht', stats['scenario_weight'] / 100.0, '0.00%'),
        ('Szenario + Last-TTM: gewichteter Gap', stats['scenario_gap'],
         '+0.0" pp";-0.0" pp";0.0" pp"'),
        ('Szenario + Last-TTM: NDX-Mindestbeitrag', stats['scenario_contrib_pp'],
         '+0.0" pp";-0.0" pp";0.0" pp"'),
        ('Szenario + Last-TTM: nicht abgedecktes Gewicht', stats['scenario_uncovered_weight'] / 100.0, '0.00%'),
    ]
    r = 5
    for label, val, fmt in kpis:
        a = ws.cell(row=r, column=1, value=label)
        is_main = 'GEWICHTETER GAP' in label
        a.font = FONT_BOLD if is_main else FONT_BODY
        a.fill = FILL_LIGHT_BLUE if is_main else FILL_GREY
        a.border = BOTTOM_HAIR
        a.alignment = Alignment(vertical='center')
        b = ws.cell(row=r, column=3, value=val)
        b.font = FONT_KPI if is_main else FONT_NAVY
        b.number_format = fmt
        b.alignment = Alignment(horizontal='right', vertical='center')
        b.border = BOTTOM_HAIR
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=2)
        r += 1

    table_header_row = r + 1
    ws.merge_cells(start_row=table_header_row, start_column=1, end_row=table_header_row, end_column=ncol)
    c = ws.cell(row=table_header_row, column=1,
                value='NASDAQ 100: GEWICHTUNG & BEITRAG ZUM OVERPRICING-GAP (sortiert nach NDX-Gewicht)')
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
    ws.row_dimensions[hr].height = 32

    for i, (_, row) in enumerate(g.iterrows(), start=hr + 1):
        vals = [
            int(row['rank_ndx_weight']), row['ticker'], row['company'],
            row['ndx_weight_pct'] / 100.0,
            row['market_cap_b_usd'] if pd.notna(row['market_cap_b_usd']) else None,
            row['implied_5y_cagr'] if pd.notna(row['implied_5y_cagr']) else None,
            row['g_expected'] if pd.notna(row['g_expected']) else None,
            row['gap_pp'] if pd.notna(row['gap_pp']) else None,
            row['contribution_pp'] if pd.notna(row['contribution_pp']) else None,
            row['decay'] if pd.notna(row['decay']) else None,
            row['sgr'] if pd.notna(row['sgr']) else None,
            row['dcf_status'], row['weighting_note'],
        ]
        for j, v in enumerate(vals, 1):
            cell = ws.cell(row=i, column=j, value=v)
            cell.font = FONT_BODY
            cell.border = BOTTOM_HAIR
            if j == 1:
                cell.alignment = Alignment(horizontal='center')
            elif j == 2:
                cell.font = FONT_BOLD
                cell.alignment = Alignment(horizontal='left')
            elif j == 3:
                cell.alignment = Alignment(horizontal='left')
            elif j == 4:
                cell.number_format = '0.00%'
                cell.alignment = Alignment(horizontal='right')
            elif j == 5:
                cell.number_format = '#,##0.0'
                cell.alignment = Alignment(horizontal='right')
            elif j in (6, 7, 10, 11):
                cell.number_format = '0.00%'
                cell.alignment = Alignment(horizontal='right')
            elif j == 8:
                cell.number_format = '+0.0" pp";-0.0" pp";0.0" pp"'
                cell.alignment = Alignment(horizontal='right')
                if isinstance(v, (int, float)):
                    cell.fill = FILL_ORANGE if v > 0 else FILL_GREEN
            elif j == 9:
                cell.number_format = '+0.00" pp";-0.00" pp";0.00" pp"'
                cell.alignment = Alignment(horizontal='right')
                if isinstance(v, (int, float)):
                    cell.fill = FILL_ORANGE if v > 0 else FILL_GREEN
            elif j == 12:
                cell.alignment = Alignment(horizontal='left', wrap_text=True)
                if isinstance(v, str) and v != 'OK':
                    cell.fill = FILL_ORANGE
            else:
                cell.alignment = Alignment(horizontal='left', wrap_text=True)

    last_data_row = hr + len(g)
    total_row = last_data_row + 1
    ws.cell(row=total_row, column=3, value='Summe Nasdaq 100 (101 Titel)').font = FONT_BOLD
    ws.cell(row=total_row, column=4, value=f'=SUM(D{hr+1}:D{last_data_row})').font = FONT_BOLD
    ws.cell(row=total_row, column=4).number_format = '0.00%'
    ws.cell(row=total_row, column=9, value=f'=SUM(I{hr+1}:I{last_data_row})').font = FONT_BOLD
    ws.cell(row=total_row, column=9).number_format = '+0.00" pp";-0.00" pp";0.00" pp"'
    for j in range(1, ncol + 1):
        ws.cell(row=total_row, column=j).fill = FILL_LIGHT_BLUE
        ws.cell(row=total_row, column=j).border = BORDER_THIN
        ws.cell(row=total_row, column=j).alignment = Alignment(horizontal='right' if j in (4, 9) else 'left')

    widths = {
        1: 8, 2: 8, 3: 25, 4: 10, 5: 13, 6: 12, 7: 12, 8: 11, 9: 13,
        10: 9, 11: 10, 12: 36, 13: 42,
    }
    for col, wdt in widths.items():
        ws.column_dimensions[get_column_letter(col)].width = wdt
    ws.freeze_panes = f'C{hr + 1}'
    ws.auto_filter.ref = f'A{hr}:{get_column_letter(ncol)}{last_data_row}'
    ws.page_setup.orientation = 'landscape'
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0

    # ---------------- Sheet: 101 NDX-Gewichte ----------------
    ws2 = wb.create_sheet('NDX Gewichte 101')
    ws2.sheet_view.showGridLines = False
    headers2 = ['Rang', 'Symbol', 'Unternehmen', 'QQQ-Gewicht roh', 'NDX-Gewicht normiert',
                'Implied 5J-CAGR', 'g_expected', 'Gap (pp)']
    ws2.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(headers2))
    c = ws2.cell(row=1, column=1, value='Nasdaq 100 / QQQ – alle 101 Aktiengewichte (Invesco/ETFIQ, 11.12.2026)')
    c.font = FONT_TITLE
    c.fill = FILL_NAVY
    c.alignment = Alignment(vertical='center', indent=1)
    ws2.row_dimensions[1].height = 26
    ws2.merge_cells(start_row=2, start_column=1, end_row=2, end_column=len(headers2))
    c = ws2.cell(row=2, column=1, value=(
        'Rohgewichte aus den QQQ-Holdings (Summe 99,82% der 101 Aktien); Cash, Collateral und '
        'Contra-Future (zusammen 0,18%) sind entfernt. Die Spalte "NDX-Gewicht normiert" '
        'skaliert die 101 Aktiengewichte auf 100,00% und wird für die Aggregation verwendet.'
    ))
    c.font = FONT_NOTE
    c.alignment = Alignment(wrap_text=True, vertical='top', indent=1)
    ws2.row_dimensions[2].height = 26
    hr2 = 4
    for j, h in enumerate(headers2, 1):
        cell = ws2.cell(row=hr2, column=j, value=h)
        cell.font = FONT_HDR
        cell.fill = FILL_BLUE
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        cell.border = BORDER_THIN
    ws2.row_dimensions[hr2].height = 30

    g_by_t = g.set_index('ticker')
    w_sorted = weights.sort_values('rank').reset_index(drop=True)
    for i, row in enumerate(w_sorted.itertuples(index=False), start=hr2 + 1):
        gr = g_by_t.loc[row.symbol]
        vals = [
            int(row.rank), row.symbol, row.company,
            row.weight_qqq_pct / 100.0, row.weight_pct / 100.0,
            gr['implied_5y_cagr'] if pd.notna(gr['implied_5y_cagr']) else None,
            gr['g_expected'] if pd.notna(gr['g_expected']) else None,
            gr['gap_pp'] if pd.notna(gr['gap_pp']) else None,
        ]
        for j, v in enumerate(vals, 1):
            cell = ws2.cell(row=i, column=j, value=v)
            cell.font = FONT_BODY
            cell.border = BOTTOM_HAIR
            if j == 1:
                cell.alignment = Alignment(horizontal='center')
            elif j == 2:
                cell.font = FONT_BOLD
            elif j in (4, 5):
                cell.number_format = '0.00%'
                cell.alignment = Alignment(horizontal='right')
            elif j in (6, 7):
                cell.number_format = '0.00%'
                cell.alignment = Alignment(horizontal='right')
            elif j == 8:
                cell.number_format = '+0.0" pp";-0.0" pp";0.0" pp"'
                cell.alignment = Alignment(horizontal='right')
            else:
                cell.alignment = Alignment(horizontal='left')
    last2 = hr2 + len(w_sorted)
    tr2 = last2 + 1
    ws2.cell(row=tr2, column=2, value='Summe').font = FONT_BOLD
    ws2.cell(row=tr2, column=3, value='101 Nasdaq-100-Aktien').font = FONT_BOLD
    ws2.cell(row=tr2, column=4, value=f'=SUM(D{hr2+1}:D{last2})').font = FONT_BOLD
    ws2.cell(row=tr2, column=4).number_format = '0.00%'
    ws2.cell(row=tr2, column=5, value=f'=SUM(E{hr2+1}:E{last2})').font = FONT_BOLD
    ws2.cell(row=tr2, column=5).number_format = '0.00%'
    for j in range(1, len(headers2) + 1):
        ws2.cell(row=tr2, column=j).fill = FILL_LIGHT_BLUE
        ws2.cell(row=tr2, column=j).border = BORDER_THIN
    widths2 = {1: 6, 2: 8, 3: 40, 4: 13, 5: 15, 6: 12, 7: 12, 8: 11}
    for col, wdt in widths2.items():
        ws2.column_dimensions[get_column_letter(col)].width = wdt
    ws2.freeze_panes = 'C5'
    ws2.auto_filter.ref = f'A{hr2}:{get_column_letter(len(headers2))}{last2}'
    ws2.page_setup.orientation = 'landscape'
    ws2.sheet_properties.pageSetUpPr.fitToPage = True
    ws2.page_setup.fitToWidth = 1
    ws2.page_setup.fitToHeight = 0

    # ---------------- Sheet: Szenario Last-TTM ----------------
    ws3 = wb.create_sheet('Szenario Last-TTM')
    ws3.sheet_view.showGridLines = False
    headers3 = ['Ticker', 'Unternehmen', 'NDX-Gewicht', 'g_expected', 'Implied Last TTM',
                'Gap Last TTM (pp)', 'Beitrag (pp)', 'Hinweis']
    ws3.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(headers3))
    c = ws3.cell(row=1, column=1, value='Nasdaq 100 – Szenario + Last-TTM (5 zusätzlich abgedeckte Titel)')
    c.font = FONT_TITLE
    c.fill = FILL_NAVY
    c.alignment = Alignment(vertical='center', indent=1)
    ws3.row_dimensions[1].height = 26
    ws3.merge_cells(start_row=2, start_column=1, end_row=2, end_column=len(headers3))
    c = ws3.cell(row=2, column=1, value=(
        'Ergänzung zum Primärsample: Für 5 Titel, deren DCF-Basis an der negativen 5J-Durchschnitts-FCFF-Marge '
        'scheitert, wird das bereits im Reverse-DCF-Modell vorhandene Last-TTM-Implied verwendet. '
        'Das Szenario ist zyklusanfällig und kein Primärwert; alle übrigen Lücken bleiben offen.'
    ))
    c.font = FONT_NOTE
    c.alignment = Alignment(wrap_text=True, vertical='top', indent=1)
    ws3.row_dimensions[2].height = 32

    ws3.merge_cells(start_row=4, start_column=1, end_row=4, end_column=len(headers3))
    c = ws3.cell(row=4, column=1, value='VERGLEICH BASISSAMPLE VS. SZENARIO')
    c.font = FONT_HDR
    c.fill = FILL_NAVY
    c.alignment = Alignment(vertical='center', indent=1)
    ws3.row_dimensions[4].height = 18
    comp_headers = ['Variante', 'Titel', 'NDX-Gewicht', 'Gewichteter Gap (pp)',
                    'Beitrag Gesamtindex (pp)', 'Nicht abgedeckt', '', '']
    for j, h in enumerate(comp_headers, 1):
        cell = ws3.cell(row=5, column=j, value=h if h else None)
        cell.font = FONT_HDR
        cell.fill = FILL_BLUE
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        cell.border = BORDER_THIN
    ws3.row_dimensions[5].height = 28
    comp_rows = [
        ('Basissample (Primär)', stats['n_paired'], stats['paired_weight'] / 100.0,
         stats['weighted_gap'], stats['contrib_sum_pp'], stats['not_covered_weight'] / 100.0),
        ('Szenario + Last-TTM', stats['n_scenario'], stats['scenario_weight'] / 100.0,
         stats['scenario_gap'], stats['scenario_contrib_pp'], stats['scenario_uncovered_weight'] / 100.0),
    ]
    for i, vals in enumerate(comp_rows, start=6):
        for j, v in enumerate(vals, 1):
            cell = ws3.cell(row=i, column=j, value=v)
            cell.font = FONT_BOLD if i == 7 else FONT_BODY
            cell.border = BOTTOM_HAIR
            if j in (1, 2):
                cell.alignment = Alignment(horizontal='left')
            elif j == 3:
                cell.number_format = '0.00%'
                cell.alignment = Alignment(horizontal='right')
            elif j in (4, 5):
                cell.number_format = '+0.00" pp";-0.00" pp";0.00" pp"'
                cell.alignment = Alignment(horizontal='right')
            elif j == 6:
                cell.number_format = '0.00%'
                cell.alignment = Alignment(horizontal='right')

    ws3.merge_cells(start_row=9, start_column=1, end_row=9, end_column=len(headers3))
    c = ws3.cell(row=9, column=1, value='TITEL IM LAST-TTM-SZENARIO (nur zusätzliche Titel)')
    c.font = FONT_HDR
    c.fill = FILL_NAVY
    c.alignment = Alignment(vertical='center', indent=1)
    ws3.row_dimensions[9].height = 18
    hr3 = 10
    for j, h in enumerate(headers3, 1):
        cell = ws3.cell(row=hr3, column=j, value=h)
        cell.font = FONT_HDR
        cell.fill = FILL_BLUE
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        cell.border = BORDER_THIN
    ws3.row_dimensions[hr3].height = 30
    added = g[g['scenario_flag'] == 'Last-TTM-Szenario'].sort_values(
        'ndx_weight_pct', ascending=False
    ).reset_index(drop=True)
    for i, row in added.iterrows():
        r3 = hr3 + 1 + i
        vals = [
            row['ticker'], row['company'], row['ndx_weight_pct'] / 100.0,
            row['g_expected'], row['scenario_implied'], row['scenario_gap_pp'],
            row['scenario_contribution_pp'],
            'Last-TTM-Implied; DCF-Basis negativ (5J-FCFF-Marge)',
        ]
        for j, v in enumerate(vals, 1):
            cell = ws3.cell(row=r3, column=j, value=v)
            cell.font = FONT_BODY
            cell.border = BOTTOM_HAIR
            if j == 1:
                cell.font = FONT_BOLD
                cell.alignment = Alignment(horizontal='left')
            elif j == 2:
                cell.alignment = Alignment(horizontal='left')
            elif j == 3:
                cell.number_format = '0.00%'
                cell.alignment = Alignment(horizontal='right')
            elif j in (4, 5):
                cell.number_format = '0.00%'
                cell.alignment = Alignment(horizontal='right')
            elif j == 6:
                cell.number_format = '+0.0" pp";-0.0" pp";0.0" pp"'
                cell.alignment = Alignment(horizontal='right')
                if isinstance(v, (int, float)):
                    cell.fill = FILL_ORANGE if v > 0 else FILL_GREEN
            elif j == 7:
                cell.number_format = '+0.00" pp";-0.00" pp";0.00" pp"'
                cell.alignment = Alignment(horizontal='right')
                if isinstance(v, (int, float)):
                    cell.fill = FILL_ORANGE if v > 0 else FILL_GREEN
            else:
                cell.alignment = Alignment(horizontal='left', wrap_text=True)
    tr3 = hr3 + 1 + len(added)
    ws3.cell(row=tr3, column=2, value=f'Summe Szenario ({len(added)} zusätzliche Titel)').font = FONT_BOLD
    ws3.cell(row=tr3, column=3, value=f'=SUM(C{hr3+1}:C{tr3-1})').font = FONT_BOLD
    ws3.cell(row=tr3, column=3).number_format = '0.00%'
    ws3.cell(row=tr3, column=7, value=f'=SUM(G{hr3+1}:G{tr3-1})').font = FONT_BOLD
    ws3.cell(row=tr3, column=7).number_format = '+0.00" pp";-0.00" pp";0.00" pp"'
    for j in range(1, len(headers3) + 1):
        ws3.cell(row=tr3, column=j).fill = FILL_LIGHT_BLUE
        ws3.cell(row=tr3, column=j).border = BORDER_THIN
    widths3 = {1: 9, 2: 28, 3: 12, 4: 12, 5: 14, 6: 15, 7: 12, 8: 46}
    for col, wdt in widths3.items():
        ws3.column_dimensions[get_column_letter(col)].width = wdt
    ws3.freeze_panes = 'C11'
    ws3.page_setup.orientation = 'landscape'
    ws3.sheet_properties.pageSetUpPr.fitToPage = True
    ws3.page_setup.fitToWidth = 1
    ws3.page_setup.fitToHeight = 0

    # ---------------- Sheet: Methodik ----------------
    ms = wb.create_sheet('Methodik')
    ms.sheet_view.showGridLines = False
    ms.column_dimensions['A'].width = 38
    ms.column_dimensions['B'].width = 135
    ms['A1'] = 'Nasdaq 100 – Gewichtung & Overpricing: Methodik, Abdeckung und Grenzen'
    ms['A1'].font = FONT_TITLE
    ms.merge_cells('A1:B1')
    ms.row_dimensions[1].height = 24

    top10 = weights.sort_values('weight_pct', ascending=False).head(10)
    top10_txt = ', '.join(f"{r.symbol} {r.weight_pct:.2f}%" for r in top10.itertuples(index=False))
    contributors = paired.copy()
    contributors['contrib'] = contributors['ndx_weight_pct'] * contributors['gap_pp'] / 100.0
    contributors = contributors.sort_values('contrib', ascending=False)
    top_pos = ', '.join(
        f"{r.ticker} {r.contrib:+.2f} pp" for _, r in contributors.head(9).iterrows()
    )
    top_neg = ', '.join(
        f"{r.ticker} {r.contrib:+.2f} pp" for _, r in contributors.sort_values('contrib').head(5).iterrows()
    )
    no_gexp_list = ', '.join(
        f"{r['ticker']} ({r['ndx_weight_pct']:.2f}%)"
        for _, r in cat_no_gexp.sort_values('ndx_weight_pct', ascending=False).iterrows()
    )
    gonly_list = ', '.join(
        f"{r['ticker']} ({r['ndx_weight_pct']:.2f}%)"
        for _, r in cat_g_only.sort_values('ndx_weight_pct', ascending=False).iterrows()
    )
    extremes = paired[paired['implied_5y_cagr'] > 1.0].sort_values('implied_5y_cagr', ascending=False)
    extremes_txt = ', '.join(
        f"{r['ticker']} ({r['ndx_weight_pct']:.2f}%, Implied {r['implied_5y_cagr']:.1%}, Gap {r['gap_pp']:+.1f} pp)"
        for _, r in extremes.iterrows()
    )

    sections = [
        ('1. Gewichtung', ''),
        ('Datenquelle', f'QQQ-/Nasdaq-100-Holdings der Invesco QQQ Trust Series I via ETFIQ (etfiq.com/funds/qqq/holdings), Stand 11.12.2026 (Invesco-Tagesdatei, veröffentlicht 13.12.2026; abgerufen 15.12.2026). 101 Aktien = exakt unser Modelluniversum. Rohgewicht der 101 Aktien: 99,82%; Cash & Equivalents, Cash Collateral und Contra-Future (zusammen ca. 0,18%) wurden entfernt, die 101 Aktiengewichte auf 100,00% normiert. Es handelt sich um die tatsächlichen QQQ-/Indexgewichte (modifizierte Marktkapitalisierung), nicht um einfache Marktkapitalisierungsgewichte. Top-10-Gewicht: {stats["top10_weight"]:.2f}% ({top10_txt}).'),
        ('Abgleich', 'Unser Universum aus us_tech_100_constituents.csv stimmt 1:1 mit den 101 QQQ-Aktien überein; es gibt keine nicht gematchten Ticker.'),
        ('2. Overpricing-Kennzahl', ''),
        ('Gewichteter Gap', 'Gewichteter Gap = Σ(w_i × Gap_i) / Σ(w_i) über alle NDX-Titel, für die sowohl Implied 5J-CAGR als auch g_expected vorliegen (paarweise Stichprobe). w_i = NDX-Gewicht in Prozent; Gap_i = Implied 5J-CAGR − g_expected in Prozentpunkten. Ein positiver Wert bedeutet: Der Markt preist im gewichteten Mittel mehr Wachstum ein, als das quantitative Framework erwarten lässt.'),
        ('Abdeckung', f'{stats["n_paired"]} von {stats["n_ndx"]} Titeln paarweise verfügbar = {stats["paired_weight"]:.2f}% des NDX-Gewichts. Gewichteter Implied 5J-CAGR: {stats["weighted_implied"]:.2%}; gewichtetes g_expected: {stats["weighted_expected"]:.2%}; Differenz = gewichteter Gap: {stats["weighted_gap"]:+.2f} pp.'),
        ('Robustheit', f'Gewichteter Median-Gap: {stats["weighted_median"]:+.2f} pp; Gewichtsanteil mit positivem Gap: {stats["pos_weight_share"]:.1%}, negativ: {stats["neg_weight_share"]:.1%}. Ohne die {stats["n_ex_extreme"]} Titel mit Implied > 100% ({extremes_txt}) bleibt ein gewichteter Gap von {stats["ex_extreme_gap"]:+.2f} pp bei {stats["ex_extreme_weight"]:.2f}% Indexgewicht.'),
        ('Vollständiger NDX (Mindestbeitrag)', f'Für {stats["not_covered_weight"]:.2f}% des NDX-Gewichts liegt kein paarweiser Gap vor. Wenn man für diese Titel einen Gap von 0 unterstellt, ergibt sich als Beitrag zum Gesamtindex: Σ(w_i × Gap_i)/100 = {stats["contrib_sum_pp"]:+.2f} pp. Bei Übertragung des Gaps der abgedeckten Titel auf den gesamten Index wären es {stats["weighted_gap"]:+.2f} pp.'),
        ('Szenario + Last-TTM', f'Für {stats["scenario_n_added"]} Titel ({stats["scenario_added_weight"]:.2f}% Indexgewicht) liegt kein Basis-Implied vor, weil die DCF-Basis an der negativen 5J-Durchschnitts-FCFF-Marge scheitert; das im Reverse-DCF-Modell vorhandene Last-TTM-Implied liefert aber einen Wert. Im Szenario steigt die Abdeckung auf {stats["n_scenario"]} Titel = {stats["scenario_weight"]:.2f}% des NDX-Gewichts; der gewichtete Gap sinkt auf {stats["scenario_gap"]:+.2f} pp (Beitrag Gesamtindex {stats["scenario_contrib_pp"]:+.2f} pp). Die {stats["scenario_n_added"]} Zusatztitel haben zusammen einen gewichteten provisorischen Gap von {stats["scenario_added_gap"]:+.2f} pp. Das Last-TTM-Szenario ist zyklusanfällig und bleibt ein Alternativszenario, kein Primärwert; Details im Sheet "Szenario Last-TTM". Die restlichen {stats["scenario_uncovered_weight"]:.2f}% des Index bleiben ohne belastbare Datenbasis.'),
        ('Größte positive Beiträge', top_pos),
        ('Größte negative Beiträge', top_neg),
        ('3. Abdeckung im Detail', ''),
        ('Paarweise (Gap berechnet)', f'{stats["n_paired"]} Ticker, {stats["paired_weight"]:.2f}% Indexgewicht'),
        ('g_expected vorhanden, aber kein Implied', f'{stats["n_gonly"]} Ticker, {stats["weight_gonly"]:.2f}% Indexgewicht: {gonly_list}'),
        ('Kein g_expected', f'{stats["n_no_gexp"]} Ticker, {stats["weight_no_gexp"]:.2f}% Indexgewicht: {no_gexp_list}'),
        ('4. Grenzen', ''),
        ('Selektive Abdeckung', f'Im Primärsample fehlen 17,94% des Indexgewichts; nach dem Last-TTM-Szenario bleiben {stats["scenario_uncovered_weight"]:.2f}% offen, überwiegend AMZN (4,78%, TTM-FCF ≤ 0), SPCX (3,01%, TTM-FCF ≤ 0) und INTC (1,39%, FCF-Historie zu kurz). Die Primär-Aussage gilt für die {stats["paired_weight"]:.2f}% des Index mit Basis-Implied und g_expected; das Szenario deckt {stats["scenario_weight"]:.2f}% ab. Der Mindestbeitrag setzt für alle nicht abgedeckten Titel 0 Gap an.'),
        ('Extremwerte', 'Das Reverse-DCF-Modell liefert bei sehr niedriger FCFF-Marge extreme Implied-CAGRs (u. a. ARM, CRWD, DDOG, PLTR, TSLA). Diese Werte sind modellgetrieben und sollten nicht als Punktprognose gelesen werden; deshalb zusätzlich Median und Gap ohne Implied > 100%.'),
        ('Methodik der Einzelwerte', 'Die Einzelwerte stammen aus reverse_dcf_growth_expectation.csv (5J/10J-FCF-CAGR als Proxy aus max. ~4 Jahren Quartalshistorie; SGR-Cap mit ROE/Payout; Decay mit log10(Marktkap. Mrd. USD) − 1). Details und Einschränkungen stehen im Sheet Methodik der Datei reverse_dcf_growth_expectation.xlsx.'),
        ('Keine Anlageberatung', 'Die Analyse ist ein quantitatives Screening auf Basis historischer FCF-CAGRs, eines Reverse-DCF-Modells und öffentlicher Indexgewichte; keine Empfehlung und keine Prognose.'),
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
    wb.properties.title = 'Nasdaq 100 Weighting & Overpricing'
    wb.save(OUT_XLSX)


def validate_with_libreoffice(g, stats):
    tmp = tempfile.mkdtemp(prefix='lo_ndx_')
    try:
        src = os.path.join(ROOT, 'nasdaq100_overpricing.xlsx')
        shutil.copy2(src, os.path.join(tmp, 'nasdaq100_overpricing.xlsx'))
        profile = os.path.join(tmp, 'profile')
        cmd = ['soffice', '--headless', '--norestore', '--calc',
               f'-env:UserInstallation=file://{profile}',
               '--convert-to', 'xlsx', '--outdir', os.path.join(tmp, 'out'),
               os.path.join(tmp, 'nasdaq100_overpricing.xlsx')]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        out_dir = os.path.join(tmp, 'out')
        if not os.path.isdir(out_dir) or not os.listdir(out_dir):
            out_dir = tmp
        wb = openpyxl.load_workbook(os.path.join(out_dir, 'nasdaq100_overpricing.xlsx'), data_only=True)
        ws = wb['NDX Overpricing']
        ws2 = wb['NDX Gewichte 101']
        ws3 = wb['Szenario Last-TTM']
        errors = []
        header_row = None
        for rr in range(1, ws.max_row + 1):
            if ws.cell(row=rr, column=1).value == 'Rang NDX':
                header_row = rr
                break
        assert header_row is not None
        data_rows = 0
        contrib_sum = 0.0
        weight_sum = 0.0
        for rr in range(header_row + 1, ws.max_row + 1):
            t = ws.cell(row=rr, column=2).value
            if t is None:
                continue
            data_rows += 1
            wv = ws.cell(row=rr, column=4).value
            cv = ws.cell(row=rr, column=9).value
            if isinstance(wv, str) and wv.startswith('#'):
                errors.append((t, 4, wv))
            if isinstance(cv, str) and cv.startswith('#'):
                errors.append((t, 9, cv))
            if isinstance(wv, (int, float)):
                weight_sum += wv * 100.0
            if isinstance(cv, (int, float)):
                contrib_sum += cv
        raw_total = ws2.cell(row=ws2.max_row, column=4).value
        norm_total = ws2.cell(row=ws2.max_row, column=5).value
        if isinstance(norm_total, str) and norm_total.startswith('#'):
            errors.append(('weights_total', 5, norm_total))
        # Szenario-Sheet validieren
        hr3 = None
        for rr in range(1, ws3.max_row + 1):
            if ws3.cell(row=rr, column=1).value == 'Ticker':
                hr3 = rr
                break
        assert hr3 is not None
        scen_rows = 0
        scen_weight = 0.0
        scen_contrib = 0.0
        for rr in range(hr3 + 1, ws3.max_row + 1):
            t = ws3.cell(row=rr, column=1).value
            if t is None:
                continue
            scen_rows += 1
            wv = ws3.cell(row=rr, column=3).value
            cv = ws3.cell(row=rr, column=7).value
            if isinstance(wv, str) and wv.startswith('#'):
                errors.append((f'scenario:{t}', 3, wv))
            if isinstance(cv, str) and cv.startswith('#'):
                errors.append((f'scenario:{t}', 7, cv))
            if isinstance(wv, (int, float)):
                scen_weight += wv * 100.0
            if isinstance(cv, (int, float)):
                scen_contrib += cv
        return {
            'libreoffice_rc': res.returncode,
            'rows_universe': data_rows,
            'rows_weights': ws2.max_row - 5,
            'weight_sum_sheet_pct': weight_sum,
            'contrib_sum_sheet_pp': contrib_sum,
            'weights_total_raw_pct': raw_total,
            'weights_total_norm_pct': norm_total,
            'scenario_rows': scen_rows,
            'scenario_weight_sheet_pct': scen_weight,
            'scenario_contrib_sheet_pp': scen_contrib,
            'errors': errors,
            'expected_contrib_sum_pp': stats['contrib_sum_pp'],
            'expected_scenario_rows': stats['scenario_n_added'],
            'expected_scenario_added_weight_pct': stats['scenario_added_weight'],
            'expected_scenario_added_contrib_pp': stats['scenario_added_contrib_pp'],
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    g, weights, stats, paired, cat_no_gexp, cat_g_only = compute()
    write_outputs(g, weights, stats, paired, cat_no_gexp, cat_g_only)
    val = validate_with_libreoffice(g, stats)
    print(f"NDX: {stats['n_ndx']} Aktien, normierte Gewichtssumme {stats['ndx_weight_sum']:.4f}% (QQQ-Rohsumme Aktien {stats['qqq_raw_equity_weight_sum']:.2f}%, Cash etc. {stats['cash_other_pct']:.2f}%)")
    print(f"Paarweise: {stats['n_paired']} Ticker ({stats['paired_weight']:.2f}% Gewicht)")
    print(f"Gewichteter Implied: {stats['weighted_implied']:.2%} | g_expected: {stats['weighted_expected']:.2%}")
    print(f"GEWICHTETER GAP: {stats['weighted_gap']:+.2f} pp | Median: {stats['weighted_median']:+.2f} pp")
    print(f"Positiv/Negativ: {stats['pos_weight_share']:.1%}/{stats['neg_weight_share']:.1%}")
    print(f"Ohne Implied>100% ({stats['n_ex_extreme']} Titel): {stats['ex_extreme_gap']:+.2f} pp bei {stats['ex_extreme_weight']:.2f}% Gewicht")
    print(f"NDX-Mindestbeitrag (Rest=0): {stats['contrib_sum_pp']:+.2f} pp")
    print(f"Szenario + Last-TTM: {stats['n_scenario']} Ticker ({stats['scenario_weight']:.2f}% Gewicht), "
          f"Gap {stats['scenario_gap']:+.2f} pp, Beitrag {stats['scenario_contrib_pp']:+.2f} pp, "
          f"offen {stats['scenario_uncovered_weight']:.2f}%")
    print(f"Zusatztitel: {stats['scenario_n_added']} Titel, {stats['scenario_added_weight']:.2f}% Gewicht, "
          f"gewichteter Gap {stats['scenario_added_gap']:+.2f} pp, Beitrag {stats['scenario_added_contrib_pp']:+.2f} pp")
    print('LibreOffice:', {k: v for k, v in val.items() if k != 'errors'})
    if val['errors']:
        print('ERRORS:', val['errors'][:10])
    print('Geschrieben:', OUT_CSV)
    print('Geschrieben:', OUT_SUMMARY_CSV)
    print('Geschrieben:', OUT_XLSX)


if __name__ == '__main__':
    main()
