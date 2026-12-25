#!/usr/bin/env python3
"""Build formatted Excel workbook for S&P 500 index reverse DCF results."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent
AUX = ROOT / "sp500_index_reverse_dcf_aux.pkl"
COMPANY = ROOT / "sp500_index_reverse_dcf_company.csv"
SUMMARY = ROOT / "sp500_index_reverse_dcf_summary.csv"
OUT = ROOT / "sp500_index_reverse_dcf.xlsx"

NAVY = "1F3864"
BLUE = "2F5597"
LIGHT = "D9E2F3"
LIGHTER = "EEF3FA"
GREEN = "E2EFDA"
YELLOW = "FFF2CC"
RED = "FCE4D6"
GREY = "F2F2F2"
WHITE = "FFFFFF"

thin = Side(style="thin", color="BFBFBF")
BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)
TITLE_FONT = Font(name="Calibri", size=15, bold=True, color=WHITE)
TITLE_FILL = PatternFill("solid", fgColor=NAVY)
SUB_FONT = Font(name="Calibri", size=9, italic=True, color="595959")
H_FONT = Font(name="Calibri", size=10, bold=True, color=WHITE)
H_FILL = PatternFill("solid", fgColor=BLUE)
SEC_FONT = Font(name="Calibri", size=11, bold=True, color=NAVY)
SEC_FILL = PatternFill("solid", fgColor=LIGHT)
B_FONT = Font(name="Calibri", size=10, bold=True)
N_FONT = Font(name="Calibri", size=10)
SMALL_FONT = Font(name="Calibri", size=9, color="404040")
WRAP = Alignment(wrap_text=True, vertical="top")
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
PCT = "0.00%"
PCT1 = "0.0%"
PP = '+0.0" pp";-0.0" pp";0.0" pp"'
NUM1 = "#,##0.0"
NUM2 = "#,##0.00"
TN = '#,##0.0" tn"'


def setup_sheet(ws, title, subtitle, ncols):
    ws.sheet_view.showGridLines = False
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=ncols)
    c = ws.cell(1, 1, title)
    c.font = TITLE_FONT
    c.fill = TITLE_FILL
    c.alignment = Alignment(vertical="center")
    ws.row_dimensions[1].height = 26
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=ncols)
    c2 = ws.cell(2, 1, subtitle)
    c2.font = SUB_FONT
    c2.alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[2].height = 30


def section(ws, row, text, ncols):
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=ncols)
    c = ws.cell(row, 1, text)
    c.font = SEC_FONT
    c.fill = SEC_FILL
    c.border = BORDER
    ws.row_dimensions[row].height = 20
    return row + 1


def header_row(ws, row, headers):
    for j, h in enumerate(headers, 1):
        c = ws.cell(row, j, h)
        c.font = H_FONT
        c.fill = H_FILL
        c.alignment = CENTER
        c.border = BORDER
    ws.row_dimensions[row].height = 30
    return row + 1


def put(ws, row, values, fills=None, bold_first=False, formats=None, height=None):
    for j, v in enumerate(values, 1):
        c = ws.cell(row, j, v)
        c.font = B_FONT if (bold_first and j == 1) else N_FONT
        c.border = BORDER
        c.alignment = Alignment(wrap_text=True, vertical="top")
        if formats and j - 1 < len(formats) and formats[j - 1]:
            c.number_format = formats[j - 1]
        if fills and j - 1 < len(fills) and fills[j - 1]:
            c.fill = PatternFill("solid", fgColor=fills[j - 1])
    if height:
        ws.row_dimensions[row].height = height
    return row + 1


def set_widths(ws, widths):
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w


def text_rows(ws, start_row, lines, ncols, height=32):
    r = start_row
    for line in lines:
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=ncols)
        c = ws.cell(r, 1, line)
        c.font = N_FONT
        c.alignment = WRAP
        c.border = BORDER
        ws.row_dimensions[r].height = height
        r += 1
    return r


def main():
    with open(AUX, "rb") as f:
        aux = pickle.load(f)
    vals = aux["vals"]
    md = aux["md"]
    macro_rows = aux["macro_rows"]
    baskets = aux["baskets"]
    sens = aux["sens"]
    macro_grid = aux["macro_grid"]
    rf, erp, ke_uni, wacc_uni, tg = aux["rf"], aux["erp"], aux["ke_uni"], aux["wacc_uni"], aux["tg"]

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Index Reverse DCF"
    setup_sheet(ws, "S&P 500 — Index-Level Reverse DCF & Makro-Benchmark",
                "Datenstand: 18.12.2026 | Methodik nach AI-Vorgaben: Index-Cashflows aggregieren, FCFF mit EV gewichten, Marktkapitalisierung mit FCFE/Ke | Keine Anlageberatung",
                4)
    set_widths(ws, [62, 16, 16, 58])
    r = 4
    r = section(ws, r, "HAUPTERGEBNIS — impliziter nominaler Umsatz-CAGR bei konstanter Marge", 4)
    r = header_row(ws, r, ["Kennzahl", "5 Jahre", "10 Jahre", "Bedeutung / Einordnung"])
    rows = [
        ("Index-Level FCFE (Marktkap., einheitliche Ke = rf + 5,0%)",
         vals["index_fcfe_uniform_ke_5y"], vals["index_fcfe_uniform_ke_10y"],
         "Hauptwert: aggregierte FCFE aller 399 positiven Titel vs. aggregierte Marktkapitalisierung; ein gemeinsames g; einheitlicher Diskontsatz."),
        ("Index-Level FCFE (Marktkap., unternehmensspezifische Ke)",
         vals["index_fcfe_company_ke_5y"], vals["index_fcfe_company_ke_10y"],
         "Gleiche Aggregation, aber CAPM-Ke je Titel aus dem Einzelmodell."),
        ("Marktkap.-gewichteter Durchschnitt der FCFE-Einzel-Implieds",
         vals["weighted_avg_fcfe_mcap_5y"], vals["weighted_avg_fcfe_mcap_10y"],
         "Jeder Titel separat gelöst, dann nach Marktkapitalisierung gewichtet. Höher, weil Mega-Caps mit niedriger FCF-Rendite hohe Einzel-Hürden haben."),
        ("Index-Level FCFF (EV-Ziel, unternehmensspezifischer WACC)",
         vals["index_fcff_ev_5y"], vals["index_fcff_ev_10y"],
         "AI-konforme FCFF/EV-Gegenprobe auf 427 OK-Titeln; nicht mit Marktkapitalisierung gewichtet."),
        ("Index-Level FCFF (EV-Ziel, einheitlicher WACC)",
         vals["index_fcff_uniform_wacc_5y"], vals["index_fcff_uniform_wacc_10y"],
         "Sensitivität mit EV-gewichtetem Durchschnitts-WACC statt Titel-WACC."),
        ("Marktkap.-gewichteter Durchschnitt der FCFF-Einzel-Implieds",
         vals["weighted_avg_fcff_mcap_5y"], vals["weighted_avg_fcff_mcap_10y"],
         "Nur Referenz; AI warnt: FCFF nicht mit Marktkapitalisierung gewichten (EV-Kongruenz verletzt)."),
    ]
    for i, (name, v5, v10, note) in enumerate(rows):
        fill = GREEN if i == 0 else (LIGHTER if i in (2, 5) else None)
        r = put(ws, r, [name, v5, v10, note],
                fills=[fill, fill, fill, fill], bold_first=(i == 0),
                formats=[None, PCT, PCT, None], height=32)
    r += 1
    r = section(ws, r, "ABDECKUNG & ZENTRALE ANNAHMEN", 4)
    cover = [
        ("S&P-500-Universum", "503 Titel", "100,00% Indexgewicht", "GICS-Sektoren, Marktgewichte 18.12.2026"),
        ("FCFF-OK-Universe", "427 Titel", "90,80% Indexgewicht", "64,3 Bio. USD Marktkap.; 69,5 Bio. USD EV; 76 Titel ohne Lösung (Finanzen, negative FCFF-Marge)"),
        ("FCFE-Subset", "399 Titel", "88,52% Indexgewicht", "OK-Titel mit positiver FCFE-Marge (CFO − CapEx); 62,8 Bio. USD Marktkapitalisierung"),
        ("Risikofreier Zins rf", f"{rf:.2%}", "10Y US Treasury", "Aus data/market/TNX.csv"),
        ("ERP", f"{erp:.2%}", "Annahme", "Historische Aktienrisikoprämie, AI-Vorgabe 4,5–5,0%"),
        ("Ke uniform", f"{ke_uni:.2%}", "rf + 1,0 × ERP", "Hauptwert-Diskontsatz für FCFE-Index"),
        ("Terminal Growth", f"{tg:.2%}", "Mid-Year-Discounting", "Perpetuity Growth nach Prognosehorizont; 5J und 10J explizit"),
    ]
    r = header_row(ws, r, ["Baustein", "Wert", "Gewicht / Annahme", "Hinweis"])
    for row in cover:
        r = put(ws, r, list(row), height=30)
    r += 1
    r = section(ws, r, "MAKRO-VERGLEICH (AI-Brücke: 60% US-Konsum, 40% Ausland, Margen-/Buyback-Brücke 2,0–2,5%)", 4)
    r = header_row(ws, r, ["Kennzahl", "5 Jahre", "10 Jahre", "Interpretation"])
    m5 = macro_rows[macro_rows.horizon_years == 5].iloc[0]
    m10 = macro_rows[macro_rows.horizon_years == 10].iloc[0]
    macro_rows_out = [
        ("Makro-Benchmark Umsatz (60% US-PCE ex Fremdreise + 40% Ausland)", m5.consumer_macro_revenue, m10.consumer_macro_revenue,
         "Nominale USD-Wachstumsgrößen; Ausland = World-Bank-Haushaltskonsum Welt ex USA (enthält FX)."),
        ("Makro-Benchmark FCF (Umsatz + 2,0% Margen-/Buyback-Brücke)", m5.consumer_macro_fcf_base, m10.consumer_macro_fcf_base,
         "Basisszenario; Bandbreite Bridge 1,5–2,5%: 5J 7,80–8,80%, 10J 5,82–6,82%."),
        ("Lücke Index-FCFE (uniform Ke) vs. Makro-Basis", vals["index_fcfe_uniform_ke_5y"] - m5.consumer_macro_fcf_base,
         vals["index_fcfe_uniform_ke_10y"] - m10.consumer_macro_fcf_base,
         "Positiv = Markt preist mehr Wachstum ein als die Makro-Brücke hergibt."),
        ("Lücke Index-FCFE (uniform Ke) vs. Makro-Obergrenze (2,5%)", vals["index_fcfe_uniform_ke_5y"] - m5.consumer_macro_fcf_high,
         vals["index_fcfe_uniform_ke_10y"] - m10.consumer_macro_fcf_high,
         "Konservative Gegenprobe mit maximaler Brücke."),
        ("Lücke FCFE-gewichteter Durchschnitt vs. Makro-Basis", vals["weighted_avg_fcfe_mcap_5y"] - m5.consumer_macro_fcf_base,
         vals["weighted_avg_fcfe_mcap_10y"] - m10.consumer_macro_fcf_base,
         "Einzel-Implieds nach Marktkapitalisierung; deutlich höhere Hürde."),
        ("Lücke Index-FCFF (EV/WACC) vs. Makro-Basis", vals["index_fcff_ev_5y"] - m5.consumer_macro_fcf_base,
         vals["index_fcff_ev_10y"] - m10.consumer_macro_fcf_base,
         "FCFF/EV-Gegenprobe; niedriger als FCFE, weil Cashflow-gewichtete Aggregation anders wirkt."),
    ]
    for i, (name, v5, v10, note) in enumerate(macro_rows_out):
        fmt = [None, PP if i >= 2 else PCT, PP if i >= 2 else PCT, None]
        if i >= 2:
            v5, v10 = v5 * 100, v10 * 100
        r = put(ws, r, [name, v5, v10, note], formats=fmt, height=30)
    r += 1
    r = section(ws, r, "KURZLESUNG", 4)
    gap10_lo = (vals["index_fcfe_uniform_ke_10y"] - m10.consumer_macro_fcf_low) * 100
    gap10_hi = (vals["index_fcfe_uniform_ke_10y"] - m10.consumer_macro_fcf_high) * 100
    gap5_lo = (vals["index_fcfe_uniform_ke_5y"] - m5.consumer_macro_fcf_low) * 100
    gap5_hi = (vals["index_fcfe_uniform_ke_5y"] - m5.consumer_macro_fcf_high) * 100
    lines = [
        f"1) Hauptwert (Index-Level FCFE, Marktkapitalisierung, einheitliche Ke = {ke_uni:.2%}): 10 Jahre {vals['index_fcfe_uniform_ke_10y']:.2%} p.a., 5 Jahre {vals['index_fcfe_uniform_ke_5y']:.2%} p.a.",
        f"2) Makro-Brücke 10 Jahre: {m10.consumer_macro_fcf_low:.2%}–{m10.consumer_macro_fcf_high:.2%} p.a.; der Markt preist damit {min(gap10_lo, gap10_hi):+.1f} bis {max(gap10_lo, gap10_hi):+.1f} pp mehr Wachstum ein als US-Konsum, Auslandsnachfrage und Margen/Buybacks hergeben.",
        f"3) 5-Jahres-Fenster: Markt {vals['index_fcfe_uniform_ke_5y']:.2%} vs. Makro {m5.consumer_macro_fcf_low:.2%}–{m5.consumer_macro_fcf_high:.2%} → Lücke {min(gap5_lo, gap5_hi):+.1f} bis {max(gap5_lo, gap5_hi):+.1f} pp. Kürzerer Horizont erhöht die nötige CAGR systematisch.",
        f"4) Marktkap.-gewichteter Durchschnitt der FCFE-Einzelhürden: 10J {vals['weighted_avg_fcfe_mcap_10y']:.2%}, 5J {vals['weighted_avg_fcfe_mcap_5y']:.2%}. Die Differenz zum Index-Aggregat ist methodisch bedingt: Einzel-Implieds werden von Mega-Caps mit niedriger FCF-Rendite dominiert; das Index-Aggregat gewichtet nach Cashflow-Dollar.",
        "5) FCFF/EV-Gegenprobe 10J 8,18% (WACC) bzw. 12,78% (einheitlicher WACC). Sie bestätigt die Richtung, ist aber nicht der Hauptwert, weil die AI-Vorgabe für Marktkapitalisierungs-Gewichtung FCFE/Ke verlangt.",
        "6) Sektor-Körbe: B2B/Tech preist die höchste Wachstumsprämie ein; Konsum/Finanzen liegt ebenfalls über der Makro-Brücke. Details und Coverage je Korb siehe Sheet 'Sektorkoerbe'.",
        "7) Wichtige Einschränkungen: 9,20% des Indexgewichts haben keine FCFF-Lösung; im FCFE-Subset fehlen 11,48% Indexgewicht (u. a. Banken, Utilities, REITs, negative FCFE-Marge). Keine Anlageberatung.",
    ]
    r = text_rows(ws, r, lines, 4, height=34)
    ws.freeze_panes = "A4"

    build_macro_sheet(wb, aux)
    build_baskets_sheet(wb, aux)
    build_sens_sheet(wb, aux)
    build_methodik_sheet(wb, aux)
    build_company_sheet(wb)

    wb.save(OUT)
    print("Wrote", OUT)


def build_macro_sheet(wb, aux):
    md = aux["md"]
    macro_rows = aux["macro_rows"]
    macro_grid = aux["macro_grid"]
    ws = wb.create_sheet("Makro-Bruecke")
    setup_sheet(ws, "S&P 500 — Makro-Brücke (US-Konsum, Ausland, FX, Margen/Buybacks)",
                "Quellen: BEA NIPA 1.1.5A & 2.5.5A (aktuell 2025), World Bank WDI (aktuell 2024, USD nominal), Yahoo Finance DXY (18.12.2026). Kein FRED-Key nötig.",
                5)
    set_widths(ws, [48, 15, 15, 15, 54])
    r = 4
    r = section(ws, r, "1) MAKRO-INPUTS — annualisierte nominale Wachstumsraten", 5)
    r = header_row(ws, r, ["Größe", "5 Jahre", "10 Jahre", "Einheit", "Quelle / Hinweis"])
    inputs = [
        ("US-PCE nominal (BEA)", "us_pce_nominal_5y", "us_pce_nominal_10y", "BEA NIPA 2.5.5A, 2020–2025 / 2015–2025"),
        ("US-PCE ex Fremdreise (BEA)", "us_pce_ex_foreign_travel_5y", "us_pce_ex_foreign_travel_10y", "PCE minus 'Foreign travel by U.S. residents' (Linie 129); relevant für Inlandsnachfrage"),
        ("Auslandskonsum Welt ex USA (USD)", "foreign_consumption_usd_5y", "foreign_consumption_usd_10y", "World Bank Haushaltskonsum in laufenden USD; enthält Wechselkurseffekte; aktuell 2024"),
        ("Welt-BIP nominal (USD)", "world_gdp_usd_5y", "world_gdp_usd_10y", "World Bank, laufende USD; aktuell 2024"),
        ("US Nonresidential Investment", "us_nonresidential_investment_5y", "us_nonresidential_investment_10y", "BEA NIPA 1.1.5A; B2B-/Capex-Proxy USA"),
        ("World GFCF (Bruttoanlageinvestitionen)", "world_gfcf_usd_5y", "world_gfcf_usd_10y", "World Bank, laufende USD; globaler Capex-Proxy"),
        ("B2B-Capex-Blend (50% USA / 50% Welt)", "b2b_blend_5y", "b2b_blend_10y", "Eigene Berechnung als Benchmark für B2B/Tech"),
        ("US-Importe Güter & Dienstleistungen", "us_imports_5y", "us_imports_10y", "BEA NIPA 1.1.5A; Importleckage-Diagnose"),
        ("DXY (US-Dollar-Index)", "dxy_change_5y", "dxy_change_10y", "Yahoo Finance DX-Y.NYB; positiv = Dollar-Stärke; separat als FX-Hinweis"),
    ]
    for label, k5, k10, note in inputs:
        if k5 == "b2b_blend_5y":
            v5 = 0.5 * (md["us_nonresidential_investment_5y"] + md["world_gfcf_usd_5y"])
            v10 = 0.5 * (md["us_nonresidential_investment_10y"] + md["world_gfcf_usd_10y"])
        else:
            v5, v10 = md[k5], md[k10]
        r = put(ws, r, [label, v5, v10, "% p.a.", note], formats=[None, PCT, PCT, None, None], height=28)
    r += 1
    r = section(ws, r, "2) STRUKTUR- & FX-DIAGNOSE (aktueller Stand)", 5)
    r = header_row(ws, r, ["Diagnose", "Wert", "", "", "Kommentar"])
    diag = [
        ("Fremdreise-Anteil am US-PCE", md["us_foreign_travel_share_pce_latest"], "Foreign travel by U.S. residents 2025 / PCE; aus PCE für Inlandsnachfrage entfernt."),
        ("Importe / US-PCE", md["us_imports_share_pce_latest"], "20,4% Importanteil; kein sauberer Consumer-Split verfügbar, daher nur Diagnose und kein direkter Abzug."),
        ("DXY annualisiert 10J", md["dxy_change_10y"], "Dollar-Stärke dämpft USD-Wachstum ausländischer Nachfrage; World-Bank-USD-Reihen enthalten FX bereits."),
        ("DXY annualisiert 5J", md["dxy_change_5y"], "Aktueller 5J-Trend: +1,96% p.a. Dollar-Aufwertung."),
    ]
    for label, val, note in diag:
        r = put(ws, r, [label, val, "", "", note], formats=[None, PCT, None, None, None], height=30)
    r += 1
    r = section(ws, r, "3) BRIDGE-FORMELN & ERGEBNIS (Basisszenario 60% USA / 40% Ausland)", 5)
    r = header_row(ws, r, ["Kennzahl", "5 Jahre", "10 Jahre", "Einheit", "Formel / Hinweis"])
    bridge_rows = [
        ("US-Konsum (bereinigt)", md["us_pce_ex_foreign_travel_5y"], md["us_pce_ex_foreign_travel_10y"], "% p.a.", "g_US_PCE_bereinigt"),
        ("Auslandskonsum (Welt ex USA, USD)", md["foreign_consumption_usd_5y"], md["foreign_consumption_usd_10y"], "% p.a.", "g_Ausland (enthält FX)"),
        ("Umsatz-Benchmark (60/40)", macro_rows.iloc[0].consumer_macro_revenue, macro_rows.iloc[1].consumer_macro_revenue, "% p.a.", "w_US × g_US + (1−w_US) × g_Ausland"),
        ("FCF-Benchmark Basis (+2,0% Bridge)", macro_rows.iloc[0].consumer_macro_fcf_base, macro_rows.iloc[1].consumer_macro_fcf_base, "% p.a.", "+ Margenhebel + Buybacks (Basisszenario)"),
        ("FCF-Benchmark Bandbreite unten (+1,5%)", macro_rows.iloc[0].consumer_macro_fcf_low, macro_rows.iloc[1].consumer_macro_fcf_low, "% p.a.", "Margen-/Buyback-Brücke 1,5%"),
        ("FCF-Benchmark Bandbreite oben (+2,5%)", macro_rows.iloc[0].consumer_macro_fcf_high, macro_rows.iloc[1].consumer_macro_fcf_high, "% p.a.", "Margen-/Buyback-Brücke 2,5%"),
        ("B2B-Capex-Blend Umsatz", macro_rows.iloc[0].b2b_capex_blend_revenue, macro_rows.iloc[1].b2b_capex_blend_revenue, "% p.a.", "50% US Nonresidential + 50% World GFCF"),
        ("B2B-Benchmark FCF Basis (+2,0%)", macro_rows.iloc[0].b2b_macro_fcf_base, macro_rows.iloc[1].b2b_macro_fcf_base, "% p.a.", "B2B/Tech-Benchmark; Bandbreite 1,5–2,5%: 5J 8,76–9,76%, 10J 6,64–7,64%"),
    ]
    for label, v5, v10, unit, note in bridge_rows:
        r = put(ws, r, [label, v5, v10, unit, note], formats=[None, PCT, PCT, None, None], height=28)
    r += 1
    r = section(ws, r, "4) SENSITIVITÄT DER MAKRO-BRÜCKE — FCF-Wachstum nach US-Gewicht und Bridge", 5)
    for h in (5, 10):
        ws.cell(r, 1, f"Horizont {h} Jahre").font = B_FONT
        r += 1
        r = header_row(ws, r, ["US-Gewicht", "Bridge 1,5%", "Bridge 2,0%", "Bridge 2,5%", "Umsatz-Basis bei 60/40"])
        for wus in (0.5, 0.6, 0.7):
            g = macro_grid[(macro_grid.horizon == h) & (np.isclose(macro_grid.w_us, wus))]
            gmap = {round(x.bridge, 3): x for x in g.itertuples(index=False)}
            base_rev = macro_rows[macro_rows.horizon_years == h].iloc[0].consumer_macro_revenue
            r = put(ws, r, [f"{wus:.0%}", gmap[0.015].fcf_growth, gmap[0.020].fcf_growth, gmap[0.025].fcf_growth, base_rev],
                    formats=[None, PCT, PCT, PCT, PCT], height=22)
        r += 1
    lines = [
        "FX: Die World-Bank-Werte für Auslandskonsum sind in laufenden USD und enthalten Wechselkurseffekte bereits. Der DXY ist deshalb kein zusätzlicher Aufschlag, sondern eine Diagnose: Ein starker Dollar (+1,96% p.a. über 5J) drückt das USD-Wachstum ausländischer Nachfrage; eine Dollar-Schwäche würde den Auslandsbeitrag erhöhen.",
        "Fremdreise: 'Foreign travel by U.S. residents' (2025: 256,7 Mrd. USD, 1,23% des PCE) wird vom US-PCE abgezogen, weil es Nachfrage ins Ausland verlagert. Importe (20,4% des PCE) werden nicht direkt abgezogen, da BEA-Importe auch Vorleistungen/Investitionen enthalten und kein sauberer Consumer-Split vorliegt.",
        "Grenzen: 5J/10J sind historische CAGR, keine Prognose. World-Bank-Daten enden 2024, BEA 2025. Der 60/40-US/Ausland-Split ist eine Annahme aus der AI-Diskussion (FactSet-nahe), keine Schätzung aus den S&P-Umsatzdaten. Margen-/Buyback-Brücke 1,5–2,5% ist eine Annahme.",
    ]
    text_rows(ws, r, lines, 5, height=42)
    ws.freeze_panes = "A4"


def build_baskets_sheet(wb, aux):
    baskets = aux["baskets"]
    macro_rows = aux["macro_rows"]
    ws = wb.create_sheet("Sektorkoerbe")
    setup_sheet(ws, "S&P 500 — Sektor-Körbe: Konsum vs. B2B/Tech vs. Andere",
                "FCFE/Ke ist die marktkapitalisierungs-konforme Methode; FCFF/EV als Gegenprobe. Coverage ist je Korb ausgewiesen, da nicht alle Titel eine Lösung haben.",
                13)
    set_widths(ws, [26, 9, 11, 13, 13, 13, 13, 13, 13, 12, 12, 12, 12])
    r = 4
    r = section(ws, r, "KÖRBE — implizite Wachstumsraten und Makro-Lücke (10J)", 13)
    headers = ["Korb / Sektor", "n FCFE", "Gewicht", "Mktkap. tn USD", "FCFE gew. Ø 5J", "FCFE gew. Ø 10J",
               "Index FCFE uni. Ke 5J", "Index FCFE uni. Ke 10J", "Index FCFF EV 10J",
               "Makro-Benchmark 10J unten", "Makro-Benchmark 10J oben", "Lücke 10J unten", "Lücke 10J oben"]
    r = header_row(ws, r, headers)
    m5 = macro_rows[macro_rows.horizon_years == 5].iloc[0]
    m10 = macro_rows[macro_rows.horizon_years == 10].iloc[0]
    for row in baskets.itertuples(index=False):
        if row.basket == "Konsum & Finanzen":
            lo, hi = m10.consumer_macro_fcf_low, m10.consumer_macro_fcf_high
        elif row.basket == "B2B / Tech":
            lo, hi = m10.b2b_macro_fcf_low, m10.b2b_macro_fcf_high
        else:
            lo, hi = np.nan, np.nan
        gap_lo = (row.fcfe_index_uniform_ke_10y - lo) * 100 if np.isfinite(lo) else np.nan
        gap_hi = (row.fcfe_index_uniform_ke_10y - hi) * 100 if np.isfinite(hi) else np.nan
        vals_row = [row.basket, row.n_fcfe, row.weight_fcfe_pct / 100.0, row.mcap_fcfe_tn,
                    row.fcfe_weighted_avg_5y, row.fcfe_weighted_avg_10y,
                    row.fcfe_index_uniform_ke_5y, row.fcfe_index_uniform_ke_10y, row.fcff_index_ev_10y,
                    lo, hi, gap_lo, gap_hi]
        r = put(ws, r, vals_row,
                formats=[None, "0", PCT, NUM1, PCT, PCT, PCT, PCT, PCT, PCT, PCT, PP, PP], height=28)
    r += 1
    r = section(ws, r, "EINORDNUNG", 13)
    gap_b2b_lo = (baskets.loc[baskets.basket == "B2B / Tech", "fcfe_index_uniform_ke_10y"].iloc[0] - m10.b2b_macro_fcf_low) * 100
    gap_b2b_hi = (baskets.loc[baskets.basket == "B2B / Tech", "fcfe_index_uniform_ke_10y"].iloc[0] - m10.b2b_macro_fcf_high) * 100
    gap_k_lo = (baskets.loc[baskets.basket == "Konsum & Finanzen", "fcfe_index_uniform_ke_10y"].iloc[0] - m10.consumer_macro_fcf_low) * 100
    gap_k_hi = (baskets.loc[baskets.basket == "Konsum & Finanzen", "fcfe_index_uniform_ke_10y"].iloc[0] - m10.consumer_macro_fcf_high) * 100
    lines = [
        f"B2B/Tech (IT, Industrie, Communication Services): 50,00% Indexgewicht im FCFE-Subset; Index-FCFE-Hürde 10J {baskets.loc[baskets.basket=='B2B / Tech','fcfe_index_uniform_ke_10y'].iloc[0]:.2%} vs. Capex-Benchmark {m10.b2b_macro_fcf_low:.2%}–{m10.b2b_macro_fcf_high:.2%} → Lücke {gap_b2b_lo:+.1f} bis {gap_b2b_hi:+.1f} pp.",
        f"Konsum & Finanzen (Cons. Discretionary, Staples, Financials, Health Care): 32,23% FCFE-Gewicht; Index-FCFE-Hürde 10J {baskets.loc[baskets.basket=='Konsum & Finanzen','fcfe_index_uniform_ke_10y'].iloc[0]:.2%} vs. Konsum-Benchmark {m10.consumer_macro_fcf_low:.2%}–{m10.consumer_macro_fcf_high:.2%} → Lücke {gap_k_lo:+.1f} bis {gap_k_hi:+.1f} pp.",
        "Andere (Energy, Materials, Utilities, Real Estate): nur 6,29% FCFE-Gewicht, weil Utilities/REITs/Energie teils negative FCFE-Margen oder keine OK-Lösung haben. Kein belastbarer Makro-Benchmark; Werte nur als Kontext lesen.",
        "Die Körbe sind GICS-Sektoraggregate, keine Umsatz-Clean-Play-Zuordnung. Ein Tech-Unternehmen kann Umsatz mit Konsumenten machen; die Zuordnung folgt der AI-Vorgabe 'Konsum vs. B2B/Tech' auf Sektorebene.",
    ]
    text_rows(ws, r, lines, 13, height=38)
    ws.freeze_panes = "A4"


def build_sens_sheet(wb, aux):
    sens = aux["sens"]
    macro_grid = aux["macro_grid"]
    vals = aux["vals"]
    rf = aux["rf"]
    ws = wb.create_sheet("Sensitivitaet")
    setup_sheet(ws, "S&P 500 — Sensitivitäten (Diskontsatz, Terminal Growth, Makro-Brücke)",
                "Alle Werte sind implizite nominale Umsatz-CAGR bei konstanter Marge; Index-Level FCFE, Marktkapitalisierungsziel, 399 Titel mit positivem FCFE.",
                6)
    set_widths(ws, [34, 16, 16, 16, 16, 44])
    r = 4
    r = section(ws, r, "1) ERP-SENSITIVITÄT — einheitliche Ke = rf + ERP", 6)
    r = header_row(ws, r, ["ERP", "Ke uniform", "5 Jahre", "10 Jahre", "Delta 10J vs. Basis", "Hinweis"])
    base10 = vals["index_fcfe_uniform_ke_10y"]
    for erp_i in (0.045, 0.05, 0.055):
        g5 = sens[(sens.type == "ERP") & np.isclose(sens.value, erp_i) & (sens.horizon == 5)]["result"].iloc[0]
        g10 = sens[(sens.type == "ERP") & np.isclose(sens.value, erp_i) & (sens.horizon == 10)]["result"].iloc[0]
        r = put(ws, r, [erp_i, rf + erp_i, g5, g10, (g10 - base10) * 100,
                        "Basis" if np.isclose(erp_i, 0.05) else ""],
                formats=[PCT, PCT, PCT, PCT, PP, None], height=24)
    r += 1
    r = section(ws, r, "2) TERMINAL-GROWTH-SENSITIVITÄT — Index-Level FCFE, uniform Ke", 6)
    r = header_row(ws, r, ["Terminal Growth", "", "5 Jahre", "10 Jahre", "Delta 10J vs. Basis", "Hinweis"])
    for tg_i in (0.02, 0.025, 0.03):
        g5 = sens[(sens.type == "Terminal Growth") & np.isclose(sens.value, tg_i) & (sens.horizon == 5)]["result"].iloc[0]
        g10 = sens[(sens.type == "Terminal Growth") & np.isclose(sens.value, tg_i) & (sens.horizon == 10)]["result"].iloc[0]
        r = put(ws, r, [tg_i, "", g5, g10, (g10 - base10) * 100,
                        "Basis" if np.isclose(tg_i, 0.025) else ""],
                formats=[PCT, None, PCT, PCT, PP, None], height=24)
    r += 1
    r = section(ws, r, "3) MAKRO-LÜCKE — Index-FCFE (uniform Ke) minus Makro-FCF bei variiertem US-Gewicht und Bridge", 6)
    r = header_row(ws, r, ["Horizont", "US-Gewicht", "Bridge", "Makro-FCF", "Index-FCFE", "Lücke (pp)"])
    for h in (5, 10):
        implied = vals[f"index_fcfe_uniform_ke_{h}y"]
        for row in macro_grid[macro_grid.horizon == h].itertuples(index=False):
            r = put(ws, r, [f"{h} Jahre", row.w_us, row.bridge, row.fcf_growth, implied, (implied - row.fcf_growth) * 100],
                    formats=[None, PCT, PCT, PCT, PCT, PP], height=20)
    r += 1
    lines = [
        "Lesart: Steigt die Ke um 50 bp (ERP 5,0% → 5,5%), sinkt die implizite Wachstumsrate deutlich stärker als linear, weil der Terminal Value länger diskontiert wird. Bei 10J bleibt die Hürde klar über der Makro-Brücke.",
        "Die Makro-Lücke bleibt über alle US-Gewichte (50–70%) und alle Bridges (1,5–2,5%) positiv. Selbst im konservativsten Fall (US 50%, Bridge 1,5%, 10J: Makro 5,55%) liegt der Markt mit 12,19% rund 6,6 pp darüber.",
    ]
    text_rows(ws, r, lines, 6, height=40)
    ws.freeze_panes = "A4"


def build_methodik_sheet(wb, aux):
    ws = wb.create_sheet("Methodik")
    setup_sheet(ws, "Methodik, Annahmen und Datenquellen",
                "Reverse-DCF-Pipeline S&P 500 | Umsetzung der AI-Vorgaben | Datenstand 18.12.2026 | Keine Anlageberatung", 2)
    set_widths(ws, [34, 150])
    r = 4
    r = section(ws, r, "1) ZIEL UND AUFBAU", 2)
    r = text_rows(ws, r, [
        "Gesucht ist eine finale, marktkapitalisierungsgewichtete implizite Cashflow-/Umsatzwachstumsrate für den S&P 500, die mit US-Konsum, Auslandsnachfrage, Dollar und Investitionen verglichen wird. Die AI-Vorgabe lautet: Index-Cashflows aggregieren, FCFF mit Enterprise Value (EV) gewichten, bei Marktkapitalisierungs-Gewichtung FCFE und Eigenkapitalkosten (Ke) verwenden, einheitlicher Diskontsatz/ERP, Makro-Brücke mit 60% USA / 40% Ausland und Margen-/Buyback-Brücke 1,5–2,5 pp.",
    ], 2, height=58)
    r += 1
    r = section(ws, r, "2) WARUM ES ZWEI 'FINALE' ZAHLEN GIBT", 2)
    r = text_rows(ws, r, [
        "A) Index-Level-Aggregat (Hauptwert): Alle FCFE der 399 positiven Titel werden summiert und der aggregierten Marktkapitalisierung gegenübergestellt. Gesucht ist ein gemeinsames g, das den Index als ein Unternehmen bewertet. Das ist die AI-präferierte Methode und näher an einem Index-Reverse-DCF.",
        "B) Marktkapitalisierungsgewichteter Durchschnitt der Einzel-Implieds: Jeder Titel wird separat gelöst und das Ergebnis mit seiner Marktkapitalisierung gewichtet. Das beantwortet wörtlich 'finale Zahl nach Market Cap gewichten', ist aber eine Hürde pro Marktkapitalisierungs-Dollar und keine Index-Cashflow-Rechnung.",
        "Die beiden Zahlen weichen stark ab (10J: 12,19% vs. 16,99%), weil Mega-Caps mit sehr niedriger FCF-Rendite hohe Einzel-hürden haben. Im Aggregat zählt jeder Cashflow-Dollar gleich; teure Titel mit wenig Cashflow dominieren den gewichteten Durchschnitt stärker. Beide Werte werden transparent ausgewiesen; Hauptwert ist das Index-Level-Aggregat mit einheitlicher Ke.",
    ], 2, height=52)
    r += 1
    r = section(ws, r, "3) FCFE/Ke-RECHNUNG (MARKTKAPITALISIERUNG)", 2)
    r = text_rows(ws, r, [
        "FCFE-Proxy = Cash from Operating Activities − |Capital Expenditure|. Je Titel wird die TTM-Marge über die verfügbaren TTM-Fenster gemittelt und mit dem TTM-Umsatz multipliziert (base_FCFE). Das ist ein Equity-Cashflow-Proxy; Zins- und Nettoverschuldungseffekte sowie SBC-Verwässerung werden nicht separat bereinigt.",
        "Barwertformel: PV(g) = base_FCFE × [Σ_{t=1..H} (1+g)^t/(1+r)^(t−0,5) + (1+g)^H × (1+tg)/((r−tg)(1+r)^(H−0,5))]. H = 5 oder 10 Jahre, tg = 2,5%, Mid-Year-Discounting, r = Ke. g wird per Brent-Verfahren so gelöst, dass Σ PV = Σ Marktkapitalisierung.",
        "Hauptwert: einheitliche Ke = rf + 1,0 × ERP = 4,859% + 5,0% = 9,859% (rf aus data/market/TNX.csv). Sensitivität: unternehmensspezifische CAPM-Ke aus den Einzelmodellen (5J 15,72%, 10J 9,68%). Das FCFE-Subset umfasst 399 von 503 Titeln bzw. 88,52% Indexgewicht und 62,8 Bio. USD Marktkapitalisierung.",
    ], 2, height=58)
    r += 1
    r = section(ws, r, "4) FCFF/EV-GEGENPROBE (AI-WARNHINWEIS)", 2)
    r = text_rows(ws, r, [
        "FCFF-Basis = TTM-Umsatz × Ø-FCF-Marge; Zielgröße = Σ(Marktkapitalisierung + Net Debt) = EV. Diskontierung mit unternehmensspezifischem WACC aus dem Einzelmodell (Hauptgegenprobe) und zusätzlich mit EV-gewichtetem Durchschnitts-WACC (Sensitivität). 427 OK-Titel, 90,80% Indexgewicht, 64,3 Bio. USD Marktkapitalisierung, 69,5 Bio. USD EV.",
        "FCFF darf nicht mit Marktkapitalisierung gewichtet werden, weil FCFF allen Kapitalgebern gehört. Der marktkapitalisierungsgewichtete FCFF-Durchschnitt (5J 32,98%, 10J 17,68%) ist deshalb nur eine Referenz und keine Hauptkennzahl. Die FCFF/EV-Gegenprobe (10J 8,18% mit Titel-WACC bzw. 12,78% mit einheitlichem WACC) bestätigt die hohe Bewertungshürde, fällt aber niedriger aus als FCFE, weil die Aggregation nach Cashflow-Dollar andere Titel stärker gewichtet.",
    ], 2, height=58)
    r += 1
    r = section(ws, r, "5) MAKRO-BRÜCKE", 2)
    r = text_rows(ws, r, [
        "Formel: g_Umsatz = w_US × g_US_PCE_bereinigt + (1−w_US) × g_Ausland + ΔFX-Hinweis; g_FCF = g_Umsatz + Margenhebel + Buybacks. Basis: w_US = 60%, w_Ausland = 40% (Annahme aus der AI-Diskussion, nicht aus S&P-Umsatzdaten geschätzt), Bridge 2,0% (Bandbreite 1,5–2,5%).",
        "US-Konsum: nominales PCE-Wachstum aus BEA NIPA 2.5.5A (2025), um 'Foreign travel by U.S. residents' bereinigt (2025: 256,7 Mrd. USD = 1,23% des PCE; 5J 7,77%, 10J 5,42%). Ausland: World-Bank-Haushaltskonsum Welt ex USA in laufenden USD (5J 4,09%, 10J 2,68%, aktuell 2024); enthält FX bereits. DXY separat als Diagnose (5J +1,96% p.a., 10J +0,30% p.a.).",
        "Importe: BEA-Importe 2025 = 20,4% des PCE; sie werden nur als Diagnose gezeigt und nicht direkt abgezogen, weil kein sauberer Consumer-Split verfügbar ist. B2B-Benchmark: 50% US Nonresidential Investment (5J 8,73%, 10J 5,70%) + 50% World GFCF (5J 5,79%, 10J 4,58%) plus Bridge. 5J/10J sind historische CAGR, keine Prognose.",
    ], 2, height=58)
    r += 1
    r = section(ws, r, "6) DATENQUELLEN, FRED & COVERAGE", 2)
    r = text_rows(ws, r, [
        "FRED: Kein Key nötig. Die FRED-Website war aus der Umgebung nicht erreichbar und die FRED-API verlangt einen Key. Stattdessen wurden öffentliche Quellen ohne Key genutzt: BEA-Direktdownloads (Section1All_xls.xlsx, Section2All_xls.xlsx), World-Bank-API (worldbank_raw.json) und Yahoo Finance für den DXY (dxy.csv). rf stammt aus data/market/TNX.csv.",
        "Coverage S&P 500: 503 Titel. 427 OK = 90,80% Indexgewicht (76 ohne Lösung: 56 negative FCFF-Marge, 18 Finanzsektor ohne EBIT, 1 negatives Ziel-EV, 1 Solver-Fehler). FCFE-Subset 399 = 88,52% Indexgewicht. Die fehlenden 9,20% bzw. 11,48% Indexgewicht sind eine echte Coverage-Lücke und keine stillschweigende Ersatzschätzung.",
        "Sektor-Körbe: Konsum & Finanzen = Cons. Discretionary, Staples, Financials, Health Care; B2B/Tech = IT, Industrials, Communication Services; Andere = Energy, Materials, Utilities, Real Estate. Die Zuordnung erfolgt auf GICS-Sektorebene, nicht auf Umsatz-Clean-Play-Ebene. Andere hat nur 6,29% FCFE-Coverage und keinen belastbaren Makro-Benchmark.",
        "Wichtige Einschränkungen: Einzelmodelle nutzen TTM-Daten und 5J-Trends; FCFE-Proxy enthält SBC-Addback; Finanzwerte/Utilities/REITs sind unterrepräsentiert; World-Bank-Daten enden 2024; 60/40-Split und Bridge sind Annahmen; keine Anlageberatung.",
    ], 2, height=52)
    ws.freeze_panes = "A4"


def build_company_sheet(wb):
    df = pd.read_csv(COMPANY)
    ws = wb.create_sheet("Unternehmen")
    ncols = len(df.columns)
    setup_sheet(ws, "S&P 500 — Unternehmensdetails (Reverse-DCF-Basis)",
                "503 Titel | OK-Status, FCFE-/FCFF-Basis, implizite 5J/10J-Raten | Fehlende Werte = keine Lösung bzw. nicht im FCFE-Subset | Keine Anlageberatung",
                ncols)
    r = 4
    r = header_row(ws, r, list(df.columns))
    pct_cols = {"implied_5y_cagr", "fcf_margin_base", "fcfe_margin_base", "ke", "ke_uni", "wacc", "wacc_uni",
                "fcff_implied_5y", "fcff_implied_10y", "fcfe_implied_5y", "fcfe_implied_10y"}
    num_cols = {"weight_pct", "market_cap_usd_m", "ev_usd_m", "base_revenue_ttm_usd_m", "base_fcff_usd_m", "base_fcfe_usd_m"}
    for row in df.itertuples(index=False):
        for j, col in enumerate(df.columns, 1):
            v = getattr(row, col)
            if isinstance(v, float) and np.isnan(v):
                v = None
            c = ws.cell(r, j, v)
            c.font = N_FONT
            c.border = BORDER
            if col in pct_cols:
                c.number_format = PCT
            elif col in num_cols:
                c.number_format = NUM1
            elif col in ("fcff_in_ok", "fcfe_in_subset"):
                c.alignment = CENTER
            if col in ("notes", "company"):
                c.alignment = Alignment(wrap_text=False, vertical="top")
        r += 1
    ws.freeze_panes = "B5"
    ws.auto_filter.ref = f"A4:{get_column_letter(ncols)}{r-1}"
    widths = {"ticker": 9, "company": 28, "sector": 24, "status": 24, "notes": 45, "file": 42}
    for j, col in enumerate(df.columns, 1):
        ws.column_dimensions[get_column_letter(j)].width = widths.get(col, 14)
    ws.row_dimensions[4].height = 32
    return ws


if __name__ == "__main__":
    main()
