#!/usr/bin/env python3
"""Build formatted Excel workbook for hybrid S&P 500 reverse DCF (100% coverage)."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

import build_sp500_index_reverse_dcf_xlsx as xh

ROOT = Path(__file__).resolve().parent
AUX = ROOT / "sp500_hybrid_index_aux.pkl"
COMPANY = ROOT / "sp500_hybrid_index_company.csv"
SUMMARY = ROOT / "sp500_hybrid_index_summary.csv"
MISSING = ROOT / "sp500_hybrid_missing_resolved.csv"
OUT = ROOT / "sp500_hybrid_index_reverse_dcf.xlsx"


def fmt_pct(v, digits=2):
    return f"{v * 100:.{digits}f}%" if np.isfinite(v) else "n/a"


def build_overview(wb, s, aux):
    models, macro, tm_sens, old = aux["models"], aux["macro"], aux["tm_sens"], aux["old"]
    ws = wb.active
    ws.title = "Hybrid Uebersicht"
    xh.setup_sheet(ws, "S&P 500 — Hybrider Reverse DCF mit 100% Indexabdeckung",
                   "Datenstand 18.12.2026 | Sektor-Weiche: Nicht-Financials FCFF/EV, Financials Eigenkapitalmodelle | Alte 9,20%-Lücke (76 Titel) vollständig gelöst | Keine Anlageberatung",
                   8)
    xh.set_widths(ws, [52, 18, 18, 58, 14, 14, 14, 14])
    r = 4
    r = xh.section(ws, r, "1) ABDECKUNG — VORHER (BASELINE) vs. NACHHER (HYBRID)", 8)
    r = xh.header_row(ws, r, ["Baustein", "Vorher: Titel", "Vorher: Gewicht", "Nachher: Titel / Gewicht", "Hinweis", "", "", ""])
    rows = [
        ("FCFF/EV-Lösungen (Baseline, alle Sektoren)", 427, "90,80%", "—", "Baseline enthielt 48 Financials; 76 Titel ohne Lösung."),
        ("Hybrid: Nicht-Financials über FCFF/EV", "—", "—", "426 Titel / 87,56%", "379 bestehende FCFF-Modelle + 47 Target-Margin-Modelle."),
        ("Hybrid: Financials über Eigenkapitalmodelle", "—", "—", "77 Titel / 12,44%", "54 FCFE/Ke + 23 Aktionärsrendite-/DDM-Modelle."),
        ("Gesamt-Abdeckung Hybrid", "427 FCFF / 90,80%", "399 FCFE / 88,52%", "503 Titel / 100,00%", "Alle 503 Titel haben 5J- und 10J-Implied; 76 alte Lücken gelöst."),
        ("Alte 76 Titel ohne FCFF-Lösung (9,20%)", 76, "9,20%", "76 gelöst / 9,20%", "Zuvor 56 negative FCFF-Marge, 18 Finanzwerte ohne EBIT, STT negatives EV, HIG Solver-Fehler."),
        ("Positive FCFE/Ke-Titel (erweitert)", 399, "88,52%", "423 Titel / 90,15%", "Erweitertes FCFE-Aggregat; Financials-Payoutmodelle sind nicht enthalten."),
    ]
    for i, row in enumerate(rows):
        fill = xh.GREEN if i in (3,) else (xh.LIGHTER if i == 4 else None)
        vals = list(row) + ["", "", ""]
        r = xh.put(ws, r, vals[:8], fills=[fill] * 8, height=30)
    r += 1
    r = xh.section(ws, r, "2) HAUPTERGEBNIS — impliziter nominaler Umsatz-CAGR bei konstanter/normalisierter Marge", 8)
    r = xh.header_row(ws, r, ["Kennzahl", "5 Jahre", "10 Jahre", "Bedeutung", "", "", "", ""])
    old_fcfe5 = old.get("index_fcfe_uniform_ke_5y", np.nan)
    old_fcfe10 = old.get("index_fcfe_uniform_ke_10y", np.nan)
    main_rows = [
        ("Hybrid-Index (alle 503 Titel, marktkapitalisierungsgewichtet)", s["hybrid_wavg_5y"], s["hybrid_wavg_10y"],
         "Hauptwert der Hybrid-Architektur: ein Modell je Titel, Gewicht = SPX-Marktgewicht; 100% Abdeckung.", xh.GREEN),
        ("Median der Einzel-Implieds (Hybrid)", s["hybrid_median_5y"], s["hybrid_median_10y"],
         "Median zeigt den typischen Titel ohne Mega-Cap-Gewichtung.", None),
        ("Erweitertes FCFE/Ke-Indexaggregat (423 Titel, 90,15%, uniform Ke)", s["ext_fcfe_uniform_ke_5y"], s["ext_fcfe_uniform_ke_10y"],
         "Index-Cashflows aggregiert, Marktkapitalisierung als Ziel, einheitliche Ke = rf + 5,0%; nicht mit Payout- und FCFF-Sleeves mischbar.", xh.LIGHTER),
        ("Baseline: FCFE/Ke-Indexaggregat (399 Titel, 88,52%)", old_fcfe5, old_fcfe10,
         "Alter Hauptwert vor der Hybrid-Erweiterung; nur Referenz.", None),
    ]
    for name, v5, v10, note, fill in main_rows:
        vals = [name, v5, v10, note, "", "", "", ""]
        r = xh.put(ws, r, vals, fills=[fill] * 8, bold_first=(fill == xh.GREEN),
                   formats=[None, xh.PCT, xh.PCT, None, None, None, None, None], height=32)
    r += 1
    r = xh.section(ws, r, "3) MODELLÜBERSICHT — Titel, Gewicht und Implied-Wachstum", 8)
    r = xh.header_row(ws, r, ["Modell", "Titel", "Gewicht", "Implied 5J gew. Ø", "Implied 10J gew. Ø", "Median 10J", "Spanne 10J min/max", "Beschreibung"])
    for row in models.itertuples(index=False):
        vals = [row.model, row.n, row.weight_pct / 100.0, row.wavg_5y, row.wavg_10y, row.median_10y,
                f"{fmt_pct(row.min_10y, 1)} bis {fmt_pct(row.max_10y, 1)}", row.note]
        r = xh.put(ws, r, vals, formats=[None, "0", xh.PCT, xh.PCT, xh.PCT, xh.PCT, None, None], height=30)
    r += 1
    r = xh.section(ws, r, "4) MAKRO-VERGLEICH (unveränderte Makro-Brücke: 60% US-PCE ex Fremdreise, 40% Ausland, Bridge 2,0–2,5%)", 8)
    r = xh.header_row(ws, r, ["Kennzahl", "5 Jahre", "10 Jahre", "Interpretation", "", "", "", ""])
    macro_rows = [
        ("Makro-Benchmark FCF (unten, Bridge 1,5%)", s["macro_consumer_fcf_low_5y"], s["macro_consumer_fcf_low_10y"],
         "US-PCE ex Fremdreise + Auslandskonsum + 1,5% Margen-/Buyback-Brücke.", xh.PCT, None),
        ("Makro-Benchmark FCF (Basis, Bridge 2,0%)", s["macro_consumer_fcf_base_5y"], s["macro_consumer_fcf_base_10y"],
         "Basisszenario der AI-Brücke.", xh.PCT, None),
        ("Makro-Benchmark FCF (oben, Bridge 2,5%)", s["macro_consumer_fcf_high_5y"], s["macro_consumer_fcf_high_10y"],
         "Obergrenze der AI-Brücke.", xh.PCT, None),
        ("Lücke Hybrid-Index vs. Makro (unten)", s["gap_hybrid_vs_macro_low_5y"], s["gap_hybrid_vs_macro_low_10y"],
         "Hybrid minus Makro unten; positiv = Markt preist mehr ein.", xh.PP, None),
        ("Lücke Hybrid-Index vs. Makro (Basis)", s["gap_hybrid_vs_macro_base_5y"], s["gap_hybrid_vs_macro_base_10y"],
         "Hybrid minus Makro Basis.", xh.PP, None),
        ("Lücke Hybrid-Index vs. Makro (oben)", s["gap_hybrid_vs_macro_high_5y"], s["gap_hybrid_vs_macro_high_10y"],
         "Konservative Gegenprobe.", xh.PP, None),
    ]
    for name, v5, v10, note, fmt, fill in macro_rows:
        r = xh.put(ws, r, [name, v5, v10, note, "", "", "", ""], fills=[fill] * 8,
                   formats=[None, fmt, fmt, None, None, None, None, None], height=26)
    r += 1
    r = xh.section(ws, r, "5) KURZLESUNG", 8)
    gap10_lo = s["gap_hybrid_vs_macro_low_10y"]
    gap10_hi = s["gap_hybrid_vs_macro_high_10y"]
    gap5_lo = s["gap_hybrid_vs_macro_low_5y"]
    gap5_hi = s["gap_hybrid_vs_macro_high_5y"]
    lines = [
        f"1) Die alte Lücke von 9,20% Indexgewicht (76 Titel) ist vollständig gelöst: 76/76 Titel haben jetzt 5J- und 10J-Wachstumsraten. Die Hybrid-Abdeckung liegt bei 503/503 = 100,00%.",
        f"2) Hybrid-Hauptwert marktkapitalisierungsgewichtet: 10 Jahre {fmt_pct(s['hybrid_wavg_10y'])} p.a., 5 Jahre {fmt_pct(s['hybrid_wavg_5y'])} p.a. Der Median liegt bei {fmt_pct(s['hybrid_median_10y'])} (10J) bzw. {fmt_pct(s['hybrid_median_5y'])} (5J); die Gewichtung zu Mega-Caps mit hohen Einzelhürden treibt den Durchschnitt nach oben.",
        f"3) Makro-Brücke unverändert: 10 Jahre 5,82%–6,82% (Basis 6,32%), 5 Jahre 7,80%–8,80% (Basis 8,30%). Lücke Hybrid-Index: 10J {gap10_lo:+.1f} bis {gap10_hi:+.1f} pp, 5J {gap5_lo:+.1f} bis {gap5_hi:+.1f} pp.",
        f"4) Index-Aggregat (erweitertes FCFE/Ke, 423 positive Titel, 90,15% Gewicht): 10J {fmt_pct(s['ext_fcfe_uniform_ke_10y'])} und 5J {fmt_pct(s['ext_fcfe_uniform_ke_5y'])}. Es liegt näher an der Makro-Brücke als der gewichtete Einzel-Durchschnitt, weil es nach Cashflow-Dollar statt nach Marktkapitalisierung aggregiert.",
        f"5) Financials sind zu 100% über Eigenkapitalmodelle abgedeckt: 54 Titel über FCFE/Ke, 23 Titel (v. a. JPM, BAC, MS, GS, WFC, C, STT, HIG) über Aktionärsrendite/DDM (Dividenden + Netto-Buybacks). Die 23 Payout-Titel haben 4,47% Indexgewicht.",
        "6) Target-Margin-Sleeve (47 Nicht-Financials mit negativer FCFF-Marge) hat 4,43% Indexgewicht und 10J 22,41%. Die Sensitivität über Sektor-Median/-75%-Quantil bewegt den Gesamtindex nur auf 17,28–17,59% (10J) — die Abdeckung ist also nicht von einer einzelnen Margenannahme abhängig.",
        "7) Wichtige Grenzen: Das Payout-Modell ist kein echtes FCFE (Buybacks schwanken); Target-Margin nutzt Sektor-Durchschnitte positiver FCFF-Margen statt Analystenschätzungen; extreme Einzelwerte (z. B. MRNA, BE) bleiben Datenrealität; keine Anlageberatung. Details im Sheet 'Methodik Hybrid'.",
    ]
    r = xh.text_rows(ws, r, lines, 8, height=36)
    ws.freeze_panes = "A4"


def build_models(wb, aux):
    models = aux["models"]
    ws = wb.create_sheet("Modelle")
    xh.setup_sheet(ws, "Hybrid-Modelle — Übersicht und Annahmen",
                   "Je Titel genau ein Modell; alle 503 Titel haben 5J/10J-Implieds. Solver-Fallback: Bracket-Erweiterung + Grid-Suche (-50% bis +200%).",
                   11)
    xh.set_widths(ws, [30, 8, 11, 12, 12, 12, 12, 12, 12, 12, 46])
    r = 4
    r = xh.section(ws, r, "MODELLKENNZAHLEN", 11)
    r = xh.header_row(ws, r, ["Modell", "n", "Gewicht", "Mktkap. tn USD", "EV tn USD", "gelöst 5J", "gelöst 10J",
                              "gew. Ø 5J", "gew. Ø 10J", "Median 10J", "Min/Max 10J"])
    for row in models.itertuples(index=False):
        r = xh.put(ws, r, [row.model, row.n, row.weight_pct / 100.0, row.mcap_tn, row.ev_tn, row.solved_5y, row.solved_10y,
                           row.wavg_5y, row.wavg_10y, row.median_5y, f"{fmt_pct(row.min_10y, 1)} bis {fmt_pct(row.max_10y, 1)}"],
                   formats=[None, "0", xh.PCT, xh.NUM1, xh.NUM1, "0", "0", xh.PCT, xh.PCT, xh.PCT, None], height=28)
    r += 1
    r = xh.section(ws, r, "MODELLBESCHREIBUNG", 11)
    r = xh.header_row(ws, r, ["Modell", "Beschreibung / Formel", "", "", "", "", "", "", "", "", ""])
    descriptions = [
        ("FCFF/EV (bestehend)", "Nicht-Financials mit positiver FCFF-Marge. Basis = TTM-Umsatz × Ø-FCF-Marge; Ziel = EV (Marktkap. + Net Debt); Diskontsatz = WACC; 5J/10J explizit, danach 2,5% Terminalwachstum; Mid-Year-Discounting."),
        ("Target-Margin FCFF/EV", "Nicht-Financials mit negativer FCFF-Marge. Basis = TTM-Umsatz; Marge rampt linear vom aktuellen Trailing-Wert auf die Zielmarge (Sektor-Durchschnitt positiver FCFF-Margen) bis Jahr H; Terminalwert mit Zielmarge; Ziel = EV; Diskontsatz = WACC."),
        ("FCFE/Ke (Financials)", "Financials mit positiver FCFE-Marge (CFO − CapEx). Basis = TTM-Umsatz × Ø-FCFE-Marge; Ziel = Marktkapitalisierung; Diskontsatz = CAPM-Ke je Titel; 5J/10J; 2,5% Terminalwachstum."),
        ("Shareholder Yield/DDM (Financials)", "Financials ohne positive FCFE. Basis = Ø TTM-Aktionärsrendite = Dividenden + Netto-Buybacks (Repurchases − Issuance); Ziel = Marktkapitalisierung; Diskontsatz = Ke; 5J/10J; 2,5% Terminalwachstum."),
    ]
    for name, desc in descriptions:
        c1 = ws.cell(r, 1, name)
        c1.font = xh.B_FONT
        c1.border = xh.BORDER
        c1.alignment = Alignment(wrap_text=True, vertical="top")
        ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=11)
        c2 = ws.cell(r, 2, desc)
        c2.font = xh.N_FONT
        c2.alignment = Alignment(wrap_text=True, vertical="top")
        c2.border = xh.BORDER
        ws.row_dimensions[r].height = 44
        r += 1
    ws.freeze_panes = "A4"


def build_sens(wb, aux):
    tm_sens, macro = aux["tm_sens"], aux["macro"]
    summ = dict(zip(aux["summary"]["metric"], aux["summary"]["value"]))
    comp = pd.read_csv(COMPANY)
    ws = wb.create_sheet("Sensitivitaet")
    xh.setup_sheet(ws, "Hybrid — Sensitivitäten (Target-Margin-Annahme und Makro-Brücke)",
                   "Die 47 Target-Margin-Titel haben 4,43% Indexgewicht; deshalb bleibt der Gesamtindex über die Margen-Szenarien stabil.", 6)
    xh.set_widths(ws, [38, 16, 16, 16, 16, 48])
    r = 4
    r = xh.section(ws, r, "1) TARGET-MARGIN-SENSITIVITÄT — Sektor-Durchschnitt vs. Median vs. 75%-Quantil positiver FCFF-Margen", 6)
    r = xh.header_row(ws, r, ["Szenario", "Target-Sleeve 5J", "Target-Sleeve 10J", "Hybrid gesamt 5J", "Hybrid gesamt 10J", "Hinweis"])
    for i, row in tm_sens.iterrows():
        r = xh.put(ws, r, [row.scenario, row.target_wavg_5y, row.target_wavg_10y, row.hybrid_wavg_5y, row.hybrid_wavg_10y,
                           "Basis" if i == 0 else ""],
                   fills=[xh.GREEN if i == 0 else None] * 6,
                   formats=[None, xh.PCT, xh.PCT, xh.PCT, xh.PCT, None], height=26)
    r += 1
    r = xh.section(ws, r, "2) TARGET-MARGIN-ANNAHMEN JE SEKTOR (nur Titel mit negativer FCFF-Marge)", 6)
    r = xh.header_row(ws, r, ["Sektor", "n Titel", "Gewicht", "Zielmarge (Mittel)", "aktueller Ø-FCFF-Marge", "Implied 10J gew. Ø"])
    t = comp[comp["model"].eq("Target-Margin FCFF/EV")]
    for sec, g in t.groupby("sector"):
        r = xh.put(ws, r, [sec, len(g), g["weight_pct"].sum() / 100.0, g["target_margin"].iloc[0], g["fcf_margin_base"].mean(),
                           np.average(g["g_10y"], weights=g["weight_pct"])],
                   formats=[None, "0", xh.PCT, xh.PCT, xh.PCT, xh.PCT], height=24)
    r += 1
    r = xh.section(ws, r, "3) MAKRO-LÜCKE — Hybrid-Index (gewichtet) vs. Makro-Brücke bei US-Gewicht und Bridge", 6)
    r = xh.header_row(ws, r, ["Horizont", "US-Gewicht", "Bridge", "Makro-FCF", "Hybrid-Index", "Lücke (pp)"])
    for h in (5, 10):
        hy = summ[f"hybrid_wavg_{h}y"]
        mr = macro[macro.horizon == h].iloc[0]
        usg = mr["us"]
        fg = mr["foreign"]
        for wus in (0.5, 0.6, 0.7):
            for br in (0.015, 0.020, 0.025):
                mf = wus * usg + (1 - wus) * fg + br
                r = xh.put(ws, r, [f"{h} Jahre", wus, br, mf, hy, (hy - mf) * 100],
                           formats=[None, xh.PCT, xh.PCT, xh.PCT, xh.PCT, xh.PP], height=20)
    ws.freeze_panes = "A4"


def build_baskets(wb, aux):
    baskets, macro = aux["baskets"], aux["macro"]
    ws = wb.create_sheet("Sektorkoerbe")
    xh.setup_sheet(ws, "Hybrid — Sektor-Körbe mit 100% Abdeckung",
                   "Konsum & Finanzen enthält Financials über Eigenkapitalmodelle; B2B/Tech und Andere enthalten Target-Margin-Titel. Gewichte sind Indexgewichte, nicht nur Modell-Subset.", 12)
    xh.set_widths(ws, [26, 8, 11, 13, 13, 13, 13, 13, 13, 13, 13, 44])
    r = 4
    r = xh.section(ws, r, "SEKTOR-KÖRBE — Hybrid-Implieds vs. Makro-Benchmark", 12)
    r = xh.header_row(ws, r, ["Korb", "n", "Gewicht", "Mktkap. tn USD", "Hybrid 5J", "Hybrid 10J",
                              "Makro unten 5J", "Makro oben 5J", "Makro unten 10J", "Makro oben 10J",
                              "Lücke 10J unten (pp)", "Lücke 10J oben (pp)"])
    for row in baskets.itertuples(index=False):
        r = xh.put(ws, r, [row.basket, row.n, row.weight_pct / 100.0, row.mcap_tn, row.hybrid_wavg_5y, row.hybrid_wavg_10y,
                           row.macro_low_5y, row.macro_high_5y, row.macro_low_10y, row.macro_high_10y,
                           row.gap_low_10y_pp, row.gap_high_10y_pp],
                   fills=[xh.LIGHTER] * 12,
                   formats=[None, "0", xh.PCT, xh.NUM1, xh.PCT, xh.PCT, xh.PCT, xh.PCT, xh.PCT, xh.PCT, xh.PP, xh.PP], height=28)
    r += 1
    r = xh.section(ws, r, "EINORDNUNG", 12)
    def bval(name, col):
        return baskets.loc[baskets["basket"].eq(name), col].iloc[0]
    lines = [
        f"Konsum & Finanzen: {bval('Konsum & Finanzen','weight_pct'):.2f}% Indexgewicht; Hybrid 10J {fmt_pct(bval('Konsum & Finanzen','hybrid_wavg_10y'))} vs. Konsum-Benchmark {fmt_pct(bval('Konsum & Finanzen','macro_low_10y'))}–{fmt_pct(bval('Konsum & Finanzen','macro_high_10y'))} → Lücke {bval('Konsum & Finanzen','gap_low_10y_pp'):+.1f} bis {bval('Konsum & Finanzen','gap_high_10y_pp'):+.1f} pp. Financials sind jetzt vollständig enthalten.",
        f"B2B / Tech: {bval('B2B / Tech','weight_pct'):.2f}% Indexgewicht; Hybrid 10J {fmt_pct(bval('B2B / Tech','hybrid_wavg_10y'))} vs. Capex-Benchmark {fmt_pct(bval('B2B / Tech','macro_low_10y'))}–{fmt_pct(bval('B2B / Tech','macro_high_10y'))} → Lücke {bval('B2B / Tech','gap_low_10y_pp'):+.1f} bis {bval('B2B / Tech','gap_high_10y_pp'):+.1f} pp. Target-Margin-Titel (MU, INTC) treiben den Korb zusätzlich.",
        "Andere (Energy, Materials, Utilities, Real Estate): 8,78% Indexgewicht, jetzt ebenfalls 100% abgedeckt. Der größte Teil kommt aus Target-Margin-Titeln (Utilities/REITs); kein direkter Makro-Benchmark verfügbar.",
        "Die Basket-Aufteilung ist GICS-basiert, keine Umsatz-Clean-Play-Zuordnung. Financials wurden in 'Konsum & Finanzen' belassen, wie in der AI-Vorgabe vorgesehen.",
    ]
    xh.text_rows(ws, r, lines, 12, height=38)
    ws.freeze_panes = "A4"


def build_missing(wb):
    df = pd.read_csv(MISSING)
    ws = wb.create_sheet("Fehlende 76 geloest")
    xh.setup_sheet(ws, f"Zuvor fehlende 76 Titel — vollständig gelöst ({df['weight_pct'].sum():.2f}% Indexgewicht)",
                   "Alle 76 Titel mit vormals fehlender FCFF-Lösung haben jetzt 5J- und 10J-Implieds. Financials über Equity-Modelle, Nicht-Financials über Target-Margin-FCFF/EV.",
                   16)
    cols = ["ticker", "company", "sector", "weight_pct", "old_status", "model", "fcf_margin_base", "fcfe_margin_base",
            "target_margin", "payout_yield", "payout_base_usd_m", "g_5y", "g_10y", "solve_status_5y", "solve_status_10y", "model_note"]
    r = 4
    r = xh.header_row(ws, r, cols)
    pct_cols = {"fcf_margin_base", "fcfe_margin_base", "target_margin", "payout_yield", "g_5y", "g_10y"}
    num_cols = {"weight_pct", "payout_base_usd_m"}
    for row in df.itertuples(index=False):
        vals = [getattr(row, c) for c in cols]
        vals = [None if isinstance(v, float) and np.isnan(v) else v for v in vals]
        r = xh.put(ws, r, vals, formats=[xh.PCT if c in pct_cols else (xh.NUM1 if c in num_cols else None) for c in cols], height=24)
    widths = {"ticker": 9, "company": 26, "sector": 22, "old_status": 38, "model": 28, "model_note": 55}
    for j, c in enumerate(cols, 1):
        ws.column_dimensions[get_column_letter(j)].width = widths.get(c, 13)
    ws.freeze_panes = "B5"
    ws.auto_filter.ref = f"A4:P{r-1}"
    return ws


def build_company(wb):
    df = pd.read_csv(COMPANY)
    cols = ["ticker", "company", "sector", "basket", "weight_pct", "market_cap_usd_m", "ev_usd_m", "old_status",
            "model", "model_note", "fcf_margin_base", "fcfe_margin_base", "base_revenue_ttm_usd_m", "base_fcff_usd_m",
            "base_fcfe_usd_m", "target_margin", "payout_base_usd_m", "payout_yield", "payout_windows", "ke", "wacc",
            "implied_5y_cagr", "g_5y", "g_10y", "solve_status_5y", "solve_status_10y"]
    ws = wb.create_sheet("Unternehmen Hybrid")
    xh.setup_sheet(ws, "S&P 500 — Unternehmensdetails Hybrid (alle 503 Titel)",
                   "Ein Modell je Titel; Gewicht in % des S&P 500 | g_5y/g_10y = impliziter nominaler Umsatz-CAGR | Modelle und Annahmen siehe Methodik Hybrid | Keine Anlageberatung",
                   len(cols))
    r = 4
    r = xh.header_row(ws, r, cols)
    pct_cols = {"fcf_margin_base", "fcfe_margin_base", "target_margin", "payout_yield", "ke", "wacc",
                "implied_5y_cagr", "g_5y", "g_10y"}
    num_cols = {"weight_pct", "market_cap_usd_m", "ev_usd_m", "base_revenue_ttm_usd_m", "base_fcff_usd_m", "base_fcfe_usd_m", "payout_base_usd_m"}
    for row in df.itertuples(index=False):
        for j, c in enumerate(cols, 1):
            v = getattr(row, c)
            if isinstance(v, float) and np.isnan(v):
                v = None
            cell = ws.cell(r, j, v)
            cell.font = xh.N_FONT
            cell.border = xh.BORDER
            if c in pct_cols:
                cell.number_format = xh.PCT
            elif c in num_cols:
                cell.number_format = xh.NUM1
            if c in ("solve_status_5y", "solve_status_10y"):
                cell.alignment = xh.CENTER
        r += 1
    ws.freeze_panes = "B5"
    ws.auto_filter.ref = f"A4:{get_column_letter(len(cols))}{r-1}"
    widths = {"ticker": 9, "company": 27, "sector": 23, "basket": 22, "old_status": 34, "model": 28, "model_note": 55}
    for j, c in enumerate(cols, 1):
        ws.column_dimensions[get_column_letter(j)].width = widths.get(c, 13)
    ws.row_dimensions[4].height = 30
    return ws


def build_methodik(wb, aux):
    ws = wb.create_sheet("Methodik Hybrid")
    xh.setup_sheet(ws, "Methodik Hybrid — Modelle, Annahmen, Coverage und Grenzen",
                   "Umsetzung der AI-Vorgaben: Sektor-Weiche, Zielmargen-Normalisierung, Equity-Modelle für Financials, Solver-Fallback | Datenstand 18.12.2026 | Keine Anlageberatung", 2)
    xh.set_widths(ws, [34, 155])
    r = 4
    r = xh.section(ws, r, "1) ZIEL UND ERGEBNIS", 2)
    r = xh.text_rows(ws, r, [
        "Ziel: Die zuvor fehlenden 9,20% des S&P-500-Indexgewichts (76 Titel ohne FCFF-Lösung) fast vollständig abdecken und eine konsistente hybride Indexarchitektur bauen. Ergebnis: Alle 503 Titel haben 5J- und 10J-Implieds; Gesamtcoverage 100,00%. Die 76 alten Lücken sind vollständig gelöst (76/76, 9,20% Indexgewicht).",
        "Sektor-Weiche: 426 Nicht-Financials (87,56% Gewicht) laufen über FCFF/EV; davon 379 bestehende FCFF-Modelle und 47 neue Target-Margin-Modelle. 77 Financials (12,44% Gewicht) laufen über Eigenkapitalmodelle: 54 über FCFE/Ke und 23 über Aktionärsrendite/DDM. Damit verschwinden die 18 Finanzwerte ohne EBIT sowie STT und HIG aus der Lücke.",
    ], 2, height=52)
    r += 1
    r = xh.section(ws, r, "2) FINANCIALS — EIGENKAPITALMODELLE", 2)
    r = xh.text_rows(ws, r, [
        "Financials mit positiver FCFE-Marge (54 Titel, 7,98% Gewicht): FCFE = Cash from Operating Activities − |Capital Expenditure|; Basis = TTM-Umsatz × Ø-TTM-FCFE-Marge; Ziel = Marktkapitalisierung; Diskontsatz = CAPM-Ke je Titel; 5J/10J explizit; 2,5% Terminalwachstum; Mid-Year-Discounting. Neu hinzugekommen sind 15 Financials, die zuvor nur wegen fehlender FCFF-Lösung nicht im FCFE-Subset waren (z. B. SCHW, COF, BNY, HOOD, FITB, MTB, HBAN, KEY, CFG).",
        "Financials ohne positive FCFE (23 Titel, 4,47% Gewicht): Aktionärsrendite-/DDM-Modell. Basis = Ø TTM-Aktionärsrendite = Common Share Dividends Paid + Netto-Buybacks (Repurchases of Common Shares − Issuance of Common Shares, jeweils aus CASH_FLOW); Ziel = Marktkapitalisierung; Diskontsatz = Ke; 5J/10J; 2,5% Terminalwachstum. Abgedeckt sind u. a. JPM, BAC, MS, GS, WFC, C, USB, PNC, TFC, STT, HIG, COIN, RF, SYF, EG.",
        "Warum nicht Residual Income? Ein Excess-Return-/Residual-Income-Modell auf Basis Buchwert und ROE wurde getestet. Es lieferte für viele Banken keine endliche Lösung (ROE nahe oder unter Ke bei hohem Kurs-Buchwert-Verhältnis) bzw. extreme implizite g-Werte. Deshalb wurde das vom AI-Text ebenfalls genannte DDM/FCFE-Modell auf Basis der Aktionärsrendite als Hauptmodell verwendet. Das Payout-Modell löst alle 23 Titel; Buybacks sind allerdings zyklisch und das Modell ist kein perfektes FCFE.",
        "Die Aktienrendite ist eine Equity-Cashflow-Größe und wird deshalb gegen Marktkapitalisierung (nicht EV) und mit Ke (nicht WACC) gerechnet. Das ist konsistent mit der AI-Vorgabe 'Marktkapitalisierung → FCFE/Ke'.",
    ], 2, height=64)
    r += 1
    r = xh.section(ws, r, "3) NICHT-FINANCIALS — TARGET-MARGIN-FCFF/EV", 2)
    r = xh.text_rows(ws, r, [
        "47 Nicht-Financials mit negativer FCFF-Marge (4,43% Gewicht) nutzen ein umsatzbasiertes Reverse DCF: Basis = TTM-Umsatz; die FCFF-Marge rampt linear vom aktuellen Trailing-Wert (negativ) bis zum Endjahr H auf die normalisierte Zielmarge; der Terminalwert nutzt die Zielmarge mit 2,5% Wachstum; Diskontsatz = WACC je Titel; Ziel = EV (Marktkapitalisierung + Net Debt). 5J und 10J werden getrennt gelöst.",
        "Zielmarge = Durchschnitt der positiven FCFF-Margen aller Titel desselben GICS-Sektors (Branchendurchschnitt; positive Margen aus dem Universum, damit Verlustbringer den Durchschnitt nicht nach unten ziehen). Beispiele: Information Technology 18,5%, Real Estate 24,5%, Communication Services 14,3%, Health Care 14,3%, Industrials 13,4%, Utilities 4,7%. Das ist eine bewusste Normalisierungsannahme, keine Analystenschätzung.",
        "Die Zielmarge ist der größte Stellhebel des Sleeves. Deshalb enthält das Sheet 'Sensitivitaet' drei Szenarien (Sektor-Durchschnitt, Sektor-Median, Sektor-75%-Quantil). Der Gesamtindex schwankt im 10J-Hybridwert nur zwischen 17,28% und 17,59%, weil der Target-Margin-Sleeve nur 4,43% Gewicht hat. Extremwerte wie MRNA, BE oder MU bleiben als Datenrealität sichtbar.",
    ], 2, height=60)
    r += 1
    r = xh.section(ws, r, "4) SOLVER-FALLBACK UND METHODISCHE KONSISTENZ", 2)
    r = xh.text_rows(ws, r, [
        "Solver: Zunächst Brent-Verfahren mit Bracket-Erweiterung (g von −50% bis +100%, danach bis +200% erweitert). Wenn kein Vorzeichenwechsel gefunden wird, läuft eine Grid-Suche von −50% bis +200% mit 251 Punkten; ausgegeben wird der Punkt mit der kleinsten Barwertdifferenz (Status GRID_FALLBACK/GRID_BOUNDARY). Im finalen Lauf wurde kein Grid-Fallback benötigt; alle 503 Titel wurden per Brent/erweitertem Bracket gelöst.",
        "Diskontierung: Mid-Year-Discounting wie in den Einzelmodellen; Terminalwachstum 2,5%; Ke je Titel aus CAPM (rf 4,86%, ERP 5,0%, Beta aus den Einzelmodellen); WACC je Titel aus dem Einzelmodell. Der Hybrid-Index ist ein marktkapitalisierungsgewichteter Durchschnitt der Einzel-Implieds (Gewicht = SPX-Marktgewicht). Zusätzlich wird das erweiterte FCFE/Ke-Indexaggregat auf 423 Titeln (90,15% Gewicht) gezeigt; es ist nicht mit den Payout-/FCFF-Sleeves additiv mischbar.",
    ], 2, height=54)
    r += 1
    r = xh.section(ws, r, "5) COVERAGE-VERGLEICH UND GRENZEN", 2)
    r = xh.text_rows(ws, r, [
        "Vergleich: Baseline FCFF 427 Titel / 90,80% Gewicht; Baseline FCFE 399 Titel / 88,52%. Hybrid: 503 Titel / 100,00% — Nicht-Financials 426 / 87,56%, Financials 77 / 12,44%. Alte Lücke: 76 Titel / 9,20%, davon 56 negative FCFF-Marge, 18 Finanzwerte ohne EBIT, STT negatives Ziel-EV, HIG Solver-Fehler; alle 76 jetzt gelöst (davon 15 Financials über FCFE, 14 über Payout, 47 Nicht-Financials über Target-Margin).",
        "Datenquellen: bestehende S&P-500-Einzelmodelle und Perplexity-Workbooks (Eigenkapital, Cashflow, Dividenden, Buybacks); BEA NIPA 1.1.5A/2.5.5A (US-PCE 2025); World Bank WDI (Auslandskonsum/GFCF, USD 2024); Yahoo Finance DXY; FRED nicht nötig. Makro-Brücke unverändert: 60% US-PCE ex Fremdreise, 40% Ausland, 1,5–2,5% Margen-/Buyback-Bridge (Basis 2,0%).",
        "Grenzen: Target-Margin-Normalisierung ist eine Annahme, kein Analystenkonsens; Payout-Modell nutzt Buybacks, die zyklisch sind; FCFE-Proxy enthält SBC-Addback; Financials sind nicht mit EV/FCFF bewertbar; 5J/10J sind implizite historische CAGR-Hürden, keine Prognose; keine Anlageberatung.",
    ], 2, height=54)
    ws.freeze_panes = "A4"


def main():
    with open(AUX, "rb") as f:
        aux = pickle.load(f)
    summ = dict(zip(aux["summary"]["metric"], aux["summary"]["value"]))
    wb = openpyxl.Workbook()
    build_overview(wb, summ, aux)
    build_models(wb, aux)
    build_sens(wb, aux)
    build_baskets(wb, aux)
    build_missing(wb)
    build_company(wb)
    build_methodik(wb, aux)
    wb.save(OUT)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
