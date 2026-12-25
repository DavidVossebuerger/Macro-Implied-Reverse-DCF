#!/usr/bin/env python3
"""Build the MSCI World SPX-parity package (T48).

Creates:
- results/msci_world/msci_world_hybrid_index_history.csv  (fixed-weight monthly history, PIT)
- results/msci_world/msci_world_model_mix_history.csv      (monthly model-mix shares, PIT)
- results/msci_world/msci_world_model_mix_history.png
- results/msci_world/msci_world_delta_history.png
- results/msci_world/msci_world_reverse_dcf.xlsx           (formatted workbook)

Inputs (read-only): results/msci_world/msci_world_geo_company.csv,
msci_world_geo_history_company_quarterly.csv, msci_world_geo_delta_history_monthly.csv,
msci_world_geo_delta_zscore_current.csv, msci_world_geo_delta_zscore_thresholds.csv,
msci_world_geo_delta_zscore_report.json, geo_model_report.json,
evaluation/*.csv, msci_world_region_business_matrix.csv, msci_world_macro_bridge.csv.

Method history:
- Point-in-time: for each month-end date t (grid = dates of the official monthly
  geo-delta history, 2010-01-31 .. 2026-12-19), take rows with avail_date <= t,
  then the latest fiscal_date per position (idx).
- Fixed current index weights (weight_pct from the 19.12.2026 MSCI snapshot).
- Solved = finite g5 and g10. Weight coverage is relative to total index weight.
- Model groups: FCFF/EV (incl. 'FCFF/EV (bestehend)'), Target-Margin FCFF/EV,
  FCFE/Ke (Financials), Shareholder Yield/DDM (Financials).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results/msci_world"
EVAL = RES / "evaluation"

OUT_HYB = RES / "msci_world_hybrid_index_history.csv"
OUT_MIX = RES / "msci_world_model_mix_history.csv"
OUT_MIX_PNG = RES / "msci_world_model_mix_history.png"
OUT_DELTA_PNG = RES / "msci_world_delta_history.png"
OUT_XLSX = RES / "msci_world_reverse_dcf.xlsx"

MODEL_ORDER = [
    "FCFF/EV",
    "Target-Margin FCFF/EV",
    "FCFE/Ke (Financials)",
    "Shareholder Yield/DDM (Financials)",
]
MODEL_COLORS = {
    "FCFF/EV": "#1F3864",
    "Target-Margin FCFF/EV": "#C55A11",
    "FCFE/Ke (Financials)": "#2E75B6",
    "Shareholder Yield/DDM (Financials)": "#BF9000",
}
MODEL_MAP = {
    "FCFF/EV (bestehend)": "FCFF/EV",
    "FCFF/EV": "FCFF/EV",
    "Target-Margin FCFF/EV": "Target-Margin FCFF/EV",
    "FCFE/Ke (Financials)": "FCFE/Ke (Financials)",
    "Shareholder Yield/DDM (Financials)": "Shareholder Yield/DDM (Financials)",
}

NAVY = "#1F3864"
ORANGE = "#C55A11"
BLUE = "#2E75B6"
GREEN = "#548235"
GOLD = "#BF9000"
GREY = "#7F7F7F"
RED = "#C0392B"

# ---------------------------------------------------------------------------
# Excel styles (mirroring build_sp500_index_reverse_dcf_xlsx.py)
# ---------------------------------------------------------------------------
NAVY_X = "FF1F3864"
BLUE_X = "FF2F5597"
LIGHT = "FFD9E2F3"
LIGHTER = "FFEEF3FA"
GREEN_X = "FFE2EFDA"
YELLOW_X = "FFFFF2CC"
GREY_X = "FFF2F2F2"
WHITE = "FFFFFFFF"

thin = Side(style="thin", color="BFBFBF")
BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)
TITLE_FONT = Font(name="Calibri", size=15, bold=True, color=WHITE)
TITLE_FILL = PatternFill("solid", fgColor=NAVY_X)
SUB_FONT = Font(name="Calibri", size=9, italic=True, color="595959")
H_FONT = Font(name="Calibri", size=10, bold=True, color=WHITE)
H_FILL = PatternFill("solid", fgColor=BLUE_X)
SEC_FONT = Font(name="Calibri", size=11, bold=True, color=NAVY_X)
SEC_FILL = PatternFill("solid", fgColor=LIGHT)
B_FONT = Font(name="Calibri", size=10, bold=True)
N_FONT = Font(name="Calibri", size=10)
WRAP = Alignment(wrap_text=True, vertical="top")
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
PCT = "0.00%"
PCT1 = "0.0%"
PP = '+0.0" pp";-0.0" pp";0.0" pp"'
PP2 = '+0.00" pp";-0.00" pp";0.00" pp"'
NUM1 = "#,##0.0"
NUM2 = "#,##0.00"
NUM0 = "#,##0"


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


def _cell_value(v):
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return None
        return float(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (pd.Timestamp,)):
        return v.strftime("%Y-%m-%d")
    return v


def put(ws, row, values, fills=None, bold_first=False, formats=None, height=None):
    for j, v in enumerate(values, 1):
        c = ws.cell(row, j, _cell_value(v))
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


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
def build_history() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    co = pd.read_csv(RES / "msci_world_geo_company.csv")
    weights = co.set_index("xls_row_id")["weight_pct"].astype(float)
    total_weight = float(co["weight_pct"].sum())

    h = pd.read_csv(RES / "msci_world_geo_history_company_quarterly.csv")
    h["avail_dt"] = pd.to_datetime(h["avail_date"])
    h["fiscal_dt"] = pd.to_datetime(h["fiscal_date"])
    h["model_group"] = h["model"].map(MODEL_MAP)
    if h["model_group"].isna().any():
        raise ValueError(f"Unmapped models: {sorted(h.loc[h['model_group'].isna(), 'model'].unique())}")

    monthly = pd.read_csv(RES / "msci_world_geo_delta_history_monthly.csv")
    monthly["date_dt"] = pd.to_datetime(monthly["date"])
    dates = pd.to_datetime(sorted(monthly["date_dt"].dropna().unique()))
    dates = pd.DatetimeIndex(dates)

    # Latest fiscal_date per idx at each point in time; groupby tail keeps one row per idx.
    rows = []
    for t in dates:
        sub = h[h["avail_dt"] <= t]
        if sub.empty:
            continue
        latest = (
            sub.sort_values(["idx", "fiscal_dt"], kind="mergesort")
            .groupby("idx", as_index=False)
            .tail(1)
        )
        latest = latest.assign(weight_pct=latest["idx"].map(weights))
        latest = latest[latest["weight_pct"].notna()]
        solved = latest[np.isfinite(latest["g5"]) & np.isfinite(latest["g10"])].copy()
        wsum = float(solved["weight_pct"].sum())
        if wsum <= 0:
            continue
        w = solved["weight_pct"]
        r = {
            "date": t.strftime("%Y-%m-%d"),
            "n_history_positions": int(latest["idx"].nunique()),
            "n_solved": int(len(solved)),
            "solved_weight_pct": wsum,
            "weight_coverage_pct": wsum / total_weight * 100.0,
            "wavg_5y": float((solved["g5"] * w).sum() / wsum),
            "wavg_10y": float((solved["g10"] * w).sum() / wsum),
            "median_5y": float(solved["g5"].median()),
            "median_10y": float(solved["g10"].median()),
        }
        for m in MODEL_ORDER:
            mask = solved["model_group"] == m
            r[f"w_{m}"] = float(w[mask].sum() / wsum)
            r[f"n_{m}"] = int(mask.sum())
        rows.append(r)

    hist = pd.DataFrame(rows)

    # Official geo monthly history for Gesamt (market-cap weighted, reference).
    off = monthly[monthly["group"] == "Gesamt"].copy()
    keep_cols = ["date", "horizon_y", "wavg_implied_pct", "wavg_forecast_pct", "delta_pp",
                 "z_sym", "z_asym", "z_zone", "pct_rank", "n_solved", "weight_coverage_pct"]
    off = off[[c for c in keep_cols if c in off.columns]]
    parts = []
    for hz in (5, 10):
        o = off[off["horizon_y"] == hz].copy()
        rename = {c: f"geo_{c}_{hz}y" for c in o.columns if c not in ("date", "horizon_y")}
        o = o.rename(columns=rename)
        parts.append(o)
    off_wide = parts[0]
    for p in parts[1:]:
        off_wide = off_wide.merge(p, on="date", how="outer")
    hist = hist.merge(off_wide, on="date", how="left")

    # CHANGED COLUMN ORDER: keep core fields first.
    core = ["date", "n_history_positions", "n_solved", "solved_weight_pct", "weight_coverage_pct",
            "wavg_5y", "wavg_10y", "median_5y", "median_10y"]
    mix_cols = [f"w_{m}" for m in MODEL_ORDER] + [f"n_{m}" for m in MODEL_ORDER]
    geo_cols = [c for c in hist.columns if c.startswith("geo_")]
    hist = hist[core + mix_cols + geo_cols].sort_values("date").reset_index(drop=True)

    mix = hist[["date", "n_solved", "weight_coverage_pct"] + mix_cols].copy()

    latest = hist.iloc[-1]
    snapshot_implied_5 = float(co["implied_5y"].dropna().mul(
        co.loc[co["implied_5y"].notna(), "weight_pct"]).sum()
        / co.loc[co["implied_5y"].notna(), "weight_pct"].sum())
    snapshot_implied_10 = float(co["implied_10y"].dropna().mul(
        co.loc[co["implied_10y"].notna(), "weight_pct"]).sum()
        / co.loc[co["implied_10y"].notna(), "weight_pct"].sum())
    meta = {
        "n_dates": int(len(hist)),
        "first_date": str(hist["date"].iloc[0]),
        "last_date": str(hist["date"].iloc[-1]),
        "latest_n_solved": int(latest["n_solved"]),
        "latest_weight_coverage_pct": float(latest["weight_coverage_pct"]),
        "latest_wavg_5y": float(latest["wavg_5y"]),
        "latest_wavg_10y": float(latest["wavg_10y"]),
        "latest_median_5y": float(latest["median_5y"]),
        "latest_median_10y": float(latest["median_10y"]),
        "snapshot_implied_5y": snapshot_implied_5,
        "snapshot_implied_10y": snapshot_implied_10,
        "min_weight_coverage_pct": float(hist["weight_coverage_pct"].min()),
        "max_mix_sum_error": float((mix[[f"w_{m}" for m in MODEL_ORDER]].sum(axis=1) - 1.0).abs().max()),
        "n_positions_with_history": int(co["xls_row_id"].isin(h["idx"]).sum()),
        "history_weight_coverage_pct": float(co.loc[co["xls_row_id"].isin(h["idx"]), "weight_pct"].sum() / total_weight * 100.0),
        "n_positions_without_history": int((~co["xls_row_id"].isin(h["idx"])).sum()),
    }
    return hist, mix, meta


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color="#E6E6E6", linewidth=0.6)
    ax.set_axisbelow(True)


def make_charts(hist: pd.DataFrame, mix: pd.DataFrame, monthly: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": NAVY,
            "axes.labelsize": 9,
            "axes.edgecolor": "#BFBFBF",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#E6E6E6",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "text.color": "#222222",
            "axes.unicode_minus": True,
            "legend.frameon": False,
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
        }
    )

    # --- Model mix history -------------------------------------------------
    d = mix.copy()
    d["dt"] = pd.to_datetime(d["date"])
    d = d.sort_values("dt")
    fig, ax = plt.subplots(figsize=(9.4, 3.4))
    vals = [d[f"w_{m}"].to_numpy() * 100.0 for m in MODEL_ORDER]
    labels = ["FCFF/EV (inkl. Bestand)", "Target-Margin FCFF/EV", "FCFE/Ke (Financials)",
              "Shareholder Yield/DDM (Financials)"]
    colors = [MODEL_COLORS[m] for m in MODEL_ORDER]
    ax.stackplot(d["dt"], *vals, labels=labels, colors=colors, alpha=0.94, linewidth=0.3, edgecolor="white")
    ax.set_ylim(0, 100)
    ax.set_xlim(d["dt"].min(), d["dt"].max())
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    style_axes(ax)
    ax.grid(axis="y", color="#E6E6E6")
    ax.grid(axis="x", visible=False)
    latest = d.iloc[-1]
    ax.set_title("MSCI World — Modellmix-Historie (gewichtete Anteile am gelösten Index)")
    ax.set_ylabel("Anteil am gelösten Indexgewicht")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, fontsize=7.8)
    txt = "\n".join(
        f"{lab}: {latest[f'w_{m}'] * 100:.1f} %".replace(".", ",")
        for lab, m in zip(["FCFF/EV", "Target-Margin", "FCFE/Ke", "Shareholder Yield"], MODEL_ORDER)
    )
    ax.text(0.01, 0.97, "Stand 19.12.2026\n" + txt, transform=ax.transAxes, va="top", ha="left",
            fontsize=7.3, color="#333333",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#D9D9D9", alpha=0.9))
    foot = (
        "Punkt-in-Zeit-Historie (avail_date ≤ Stichtag), fixierte aktuelle MSCI-World-Indexgewichte; "
        "204 Stichtage (Monatsenden 2010-01-31 bis 2026-11-30 plus 19.12.2026) · "
        f"Gewichtsabdeckung zuletzt {latest['weight_coverage_pct']:.2f} % · Keine Anlageberatung"
    ).replace(".", ",")
    fig.text(0.5, -0.13, foot, ha="center", fontsize=7.1, color="#666666")
    fig.tight_layout()
    fig.savefig(OUT_MIX_PNG)
    plt.close(fig)

    # --- Delta / implied history ------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    ax = axes[0]
    h = hist.copy()
    h["dt"] = pd.to_datetime(h["date"])
    ax.plot(h["dt"], h["wavg_5y"] * 100, color=ORANGE, lw=1.6, label="Implied 5J (fixe Gewichte)")
    ax.plot(h["dt"], h["wavg_10y"] * 100, color=NAVY, lw=1.6, label="Implied 10J (fixe Gewichte)")
    for col, color, lab, dy in [("wavg_5y", ORANGE, "5J", 4), ("wavg_10y", NAVY, "10J", -12)]:
        v = float(h[col].iloc[-1]) * 100
        ax.scatter([h["dt"].iloc[-1]], [v], color=color, s=18, zorder=5)
        ax.annotate(f"{lab}: {v:.1f} %".replace(".", ","), xy=(h["dt"].iloc[-1], v),
                    xytext=(5, dy), textcoords="offset points", fontsize=7.3, color=color, fontweight="bold")
    ax.set_xlim(h["dt"].min(), h["dt"].max() + pd.DateOffset(days=320))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylabel("Nominaler Umsatz-CAGR (%)")
    ax.set_title("Fixgewichte Hybrid-Historie (Implied 5J/10J)")
    style_axes(ax)
    ax.legend(loc="upper left", fontsize=7.6)

    ax = axes[1]
    mo = monthly[monthly["group"] == "Gesamt"].copy()
    mo["dt"] = pd.to_datetime(mo["date"])
    for hz, col, lab in [(5, ORANGE, "Delta 5J"), (10, NAVY, "Delta 10J")]:
        s = mo[mo["horizon_y"] == hz].sort_values("dt")
        ax.plot(s["dt"], s["delta_pp"], color=col, lw=1.6, label=lab)
        v = float(s["delta_pp"].iloc[-1])
        ax.scatter([s["dt"].iloc[-1]], [v], color=col, s=18, zorder=5)
        ax.annotate(f"{v:+.1f} pp".replace(".", ","), xy=(s["dt"].iloc[-1], v),
                    xytext=(5, 0), textcoords="offset points", va="center", fontsize=7.3, color=col,
                    fontweight="bold")
    ax.axhline(0, color="#999999", lw=0.7)
    ax.set_xlim(mo["dt"].min(), mo["dt"].max() + pd.DateOffset(days=320))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylabel("Delta = Implied − Geo-Prognose (pp)")
    ax.set_title("Geo-Delta-Historie Gesamt-MSCI-World")
    style_axes(ax)
    ax.legend(loc="upper left", fontsize=7.6)

    fig.suptitle("MSCI World — Bewertungslücke und Hybrid-Historie", fontsize=11, fontweight="bold",
                 color=NAVY, y=1.04)
    foot = (
        "Stand 19.12.2026 · links: fixe Indexgewichte, Punkt-in-Zeit, 1.207 gelöste Titel im Snapshot (99,863 % Gewicht) · "
        "rechts: offizielle marktgewichtete Geo-Delta-Historie · Keine Anlageberatung"
    )
    fig.text(0.5, -0.07, foot, ha="center", fontsize=7.1, color="#666666")
    fig.tight_layout()
    fig.savefig(OUT_DELTA_PNG)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Excel workbook
# ---------------------------------------------------------------------------
def build_overview(wb, data):
    co, rc, geo_report, reg, zcur, zthr, tbs, rbm, model_mix = (
        data["co"], data["rc"], data["geo_report"], data["reg"], data["zcur"], data["zthr"],
        data["tbs"], data["rbm"], data["model_mix"],
    )
    ws = wb.active
    ws.title = "Übersicht"
    setup_sheet(
        ws,
        "MSCI World — Reverse DCF, Geo-Makro-Brücke und 12M-Z-Score",
        "Datenstand 19.12.2026 | 1.213 Positionen | 1.207 implizite Wachstumsraten gelöst (99,863 % Gewicht) | "
        "Business-Mix aus TradingView-Business-Segmenten | Keine Anlageberatung",
        8,
    )
    set_widths(ws, [54, 18, 18, 62, 16, 16, 16, 16])
    r = 4
    r = section(ws, r, "1) ABDECKUNG & DATENBASIS", 8)
    r = header_row(ws, r, ["Baustein", "Wert", "Einheit", "Hinweis", "", "", "", ""])
    n_pos = int(geo_report["n_companies"])
    solved = int(geo_report["n_solved_5y"])
    cov = float(geo_report["weight_solved_5y_pct"])
    fb_n = int(geo_report["business_mix_fallback_companies"])
    fb_w = float(geo_report["business_mix_fallback_weight_pct"])
    rows = [
        ("Positionen im MSCI World (iShares XLS)", n_pos, "Titel",
         "1.213 Positionszeilen inkl. Doppelzeilen (SYY, CSU); Indexgewichte aus der XLS.", None),
        ("Indexgewicht gesamt", 1.0, "Anteil",
         "Summe der Positionsgewichte = 100 % (Doppelzeilen separat gewichtet).", None),
        ("Implied 5J/10J gelöst", f"{solved} Titel / {cov:.3f} %".replace(".", ","), "Gewicht",
         "Reverse-DCF-Implieds aus Perplexity-Workbooks bzw. S&P-500-Reuse.", GREEN_X),
        ("Business-Mix aus TradingView-Business-Segmenten", f"{n_pos - fb_n} Titel / {100 - fb_w:.2f} %".replace(".", ","), "Gewicht",
         "1.209 Symbole mit TV-Business-Segmenten; geografische Labels ausgeschlossen; 24 Titel Legacy-Fallback.", LIGHTER),
        ("Legacy-Fallback Business-Mix", f"{fb_n} Titel / {fb_w:.3f} %".replace(".", ","), "Gewicht",
         "23× Abdeckung < 50 % der Nicht-Geo-Segmentumsätze, 1× fehlendes TV-Symbol (HOLX).", None),
        ("Geo-Fallback Heimatland", f"{int(geo_report['geo_fallback_companies'])} Titel / "
         f"{float(geo_report['geo_fallback_weight_pct']):.4f} %".replace(".", ","), "Gewicht",
         "2 Titel ohne nutzbare Regionsegmente nutzen das Heimatland.", None),
        ("AI-Anteil am genutzten Business-Segmentumsatz", float(geo_report["business_mix_weighted_ai_share"]), "Anteil",
         "Regelbasierte generische Segmente: 3,07 % gewichtet; Rest AI-klassifiziert (microsoft-decision-1.1).", None),
    ]
    for i, (name, val, unit, note, fill) in enumerate(rows):
        fmt = PCT if (i in (1, 6)) else None
        r = put(ws, r, [name, val, unit, note, "", "", "", ""], fills=[fill] * 8,
                formats=[None, fmt, None, None, None, None, None, None], height=28)
    r += 1

    g = reg[(reg["group_type"] == "USA_vs_ExUSA") & (reg["group"] == "Gesamt")].iloc[0]
    r = section(ws, r, "2) HAUPTERGEBNISSE — gewichteter Index, gelöste Titel", 8)
    r = header_row(ws, r, ["Kennzahl", "5 Jahre", "10 Jahre", "Bedeutung", "", "", "", ""])
    main_rows = [
        ("Implied nominaler Umsatz-CAGR (marktgewichtet)", g["weighted_mean_implied_5y_pct"] / 100,
         g["weighted_mean_implied_10y_pct"] / 100,
         "Was der Markt als 5J-/10J-Umsatzwachstum einpreist (Marktkapitalisierung als Ziel).", GREEN_X),
        ("Geo-gewichtete Makro-Prognose", g["weighted_mean_forecast_5y_pct"] / 100,
         g["weighted_mean_forecast_10y_pct"] / 100,
         "Lokale Makro-Brücke (Konsum, GFCF, Investitionen) mal Regionen- und Business-Mix.", None),
        ("Geo-Delta = Implied − Geo-Prognose", g["weighted_mean_delta_5y_pp"],
         g["weighted_mean_delta_10y_pp"],
         "Positive Werte: Markt preist mehr Wachstum ein als die Makro-Brücke trägt.", YELLOW_X),
        ("Median-Delta der Einzelwerte", g["median_delta_5y_pp"], g["median_delta_10y_pp"],
         "Median zeigt den typischen Titel ohne Mega-Cap-Gewichtung.", None),
    ]
    for name, v5, v10, note, fill in main_rows:
        is_pp = "Delta" in name
        fmt = PP if is_pp else PCT
        r = put(ws, r, [name, v5, v10, note, "", "", "", ""], fills=[fill] * 8, bold_first=(fill == GREEN_X),
                formats=[None, fmt, fmt, None, None, None, None, None], height=30)
    # Top-10 contribution
    t5 = tbs[(tbs["horizon"] == "5y") & (tbs["side"] == "top10_positive")].iloc[0]
    t10 = tbs[(tbs["horizon"] == "10y") & (tbs["side"] == "top10_positive")].iloc[0]
    t5_share = f"{t5['share_of_total_delta_pct']:.1f}".replace(".", ",")
    t10_share = f"{t10['share_of_total_delta_pct']:.1f}".replace(".", ",")
    t5_weight = f"{t5['sum_weight_pct']:.2f}".replace(".", ",")
    top10_note = (
        f"10 größte positive Beiträge (Gewicht {t5_weight} % des Index) tragen "
        f"{t5_share} % (5J) bzw. {t10_share} % (10J) bei."
    )
    r = put(ws, r, ["Top-10-Beitrag zum Delta",
                    f"+{t5['sum_contribution_pp']:.2f} pp ({t5_share} %)".replace(".", ","),
                    f"+{t10['sum_contribution_pp']:.2f} pp ({t10_share} %)".replace(".", ","),
                    top10_note, "", "", "", ""], height=30)
    r += 1

    r = section(ws, r, "3) BUSINESS-MIX & MODELLMIX (Indexgewicht, Stand 19.12.2026)", 8)
    r = header_row(ws, r, ["Business-Mix", "Gewicht", "Modell", "Gewicht", "", "", "", ""])
    tot = rbm[rbm["region_block"] == "TOTAL"].iloc[0]
    biz = [
        ("Consumer (PCE)", tot["Consumer (PCE)"] / 100),
        ("B2B/Tech (IP/GFCF)", tot["B2B/Tech (IP/GFCF)"] / 100),
        ("Industrials/GFCF", tot["Industrials/GFCF"] / 100),
        ("Other (Fin/RE/Util/HC)", tot["Other (Fin/RE/Util/HC)"] / 100),
    ]
    mm = model_mix.copy()
    mm["model_group"] = mm["model"].map(MODEL_MAP).fillna(mm["model"])
    mm = mm[mm["model_group"].isin(MODEL_ORDER)]
    mix_vals = {
        m: float(mm.loc[mm["model_group"] == m, "weight_solved_5y_pct"].sum()) / 100.0 for m in MODEL_ORDER
    }
    for i in range(4):
        bname, bval = biz[i]
        if i < len(MODEL_ORDER):
            mname = MODEL_ORDER[i]
            mval = mix_vals[mname]
        else:
            mname, mval = "", None
        r = put(ws, r, [bname, bval, mname, mval, "", "", "", ""],
                formats=[None, PCT, None, PCT, None, None, None, None], height=20)
    r += 1

    r = section(ws, r, "4) 12M-Z-SCORE (Stand 19.12.2026)", 8)
    r = header_row(ws, r, ["Gruppe", "Horizont", "Delta (pp)", "z_sym", "z_asym", "Zone", "Perzentil-Rang", ""])
    for row in zcur.itertuples(index=False):
        r = put(ws, r, [row.group, f"{int(row.horizon_y)} Jahre", row.delta_pp, row.z_sym, row.z_asym,
                        row.z_zone, row.pct_rank / 100.0, ""],
                formats=[None, None, PP2, NUM2, NUM2, None, PCT, None], height=20)
    r += 1

    r = section(ws, r, "5) EINORDNUNG", 8)
    lines = [
        "Der Markt preist im MSCI World 28,02 % (5J) bzw. 14,97 % (10J) nominales Umsatzwachstum ein; die geo-gewichtete Makro-Brücke liegt bei 7,60 % / 7,05 %.",
        "Geo-Delta +20,42 pp (5J) / +7,92 pp (10J): USA +25,11 / +9,78 pp, Ex-USA +7,59 / +2,84 pp. Das 10J-Delta von Ex-USA liegt im Warnbereich (z_asym −0,87).",
        "12M-Z-Score (asymmetrisch): Gesamt 5J +1,70σ (Heiß), 10J +0,99σ (Gesund); USA 5J +1,98σ, 10J +1,64σ (Heiß).",
        "Z-Score vs. rohes Delta: Das rohe %-Delta zeigt das strukturelle Bewertungsniveau (diskont-/margenabhängig). z_asym normiert das Delta-Average an σ_neg/σ_pos (z_sym an der rollierenden 12M-Std) und ist für Vergleiche über Regionen und Horizonte aussagekräftiger: USA 5J/10J +2,24/+0,83 pp über 12M, z_asym +1,98/+1,64; Ex-USA 10J +2,84 pp Delta, z_asym −0,87 (Warnzone).",
        "Grenzen: Makro-Brücke und Delta sind Modellrechnungen, keine Prognose und keine Anlageberatung; Implieds sind keine erwarteten Renditen; Business-Mix teils AI-basiert; Historie mit festen Gewichten.",
    ]
    r = text_rows(ws, r, lines, 8, height=30)
    ws.freeze_panes = "A4"


def build_company(wb, co):
    ws = wb.create_sheet("Unternehmen")
    setup_sheet(ws, "MSCI World — Unternehmen (1.213 Positionen)",
                "Indexgewichte und Business-Mix aus TradingView-Segmenten (wechselnder Stichtag) | Implieds aus Reverse-DCF | "
                "Geo-Prognose/Delta aus Makro-Brücke | Stand 19.12.2026 | Keine Anlageberatung", 22)
    cols = [
        ("Ticker", "xls_ticker", None, 12),
        ("Name", "name", None, 34),
        ("Sektor", "sector", None, 24),
        ("Land", "country_name", None, 18),
        ("Region", "region", None, 16),
        ("Gewicht", "weight_pct", PCT, 10),
        ("Mktkap. USD Mio.", "market_cap_usd_m", NUM0, 14),
        ("Modell", "model", None, 28),
        ("Quelle Modell", "source_model", None, 22),
        ("Implied 5J", "implied_5y", PCT, 11),
        ("Implied 10J", "implied_10y", PCT, 11),
        ("Geo-Prognose 5J", "geo_forecast_5y", PCT, 14),
        ("Geo-Prognose 10J", "geo_forecast_10y", PCT, 14),
        ("Geo-Delta 5J", "geo_delta_5y", PP, 12),
        ("Geo-Delta 10J", "geo_delta_10y", PP, 12),
        ("Beitrag 5J (pp)", "geo_contribution_5y_pp", PP, 13),
        ("Beitrag 10J (pp)", "geo_contribution_10y_pp", PP, 13),
        ("Business-Mix Quelle", "business_mix_source", None, 22),
        ("w Consumer (PCE)", "geo_bw_consumer", PCT, 14),
        ("w B2B/Tech", "geo_bw_b2b", PCT, 12),
        ("w Industrials/GFCF", "geo_bw_industrials", PCT, 16),
        ("w Other", "geo_bw_other", PCT, 10),
    ]
    set_widths(ws, [c[3] for c in cols])
    r = 4
    r = header_row(ws, r, [c[0] for c in cols])
    header_ref = f"A{r - 1}:{get_column_letter(len(cols))}{r - 1}"
    co = co.sort_values("weight_pct", ascending=False)
    for row in co.itertuples(index=False):
        vals = []
        fmts = []
        for _, src, fmt, _ in cols:
            v = getattr(row, src, None)
            if src == "weight_pct":
                v = float(v) / 100.0 if pd.notna(v) else np.nan
            elif src == "geo_delta_5y" or src == "geo_delta_10y":
                # stored as decimal fraction; display as pp
                v = float(v) * 100.0 if pd.notna(v) else np.nan
            vals.append(v)
            fmts.append(fmt)
        r = put(ws, r, vals, formats=fmts, height=16)
    ws.auto_filter.ref = f"A{r - len(co) - 1}:{get_column_letter(len(cols))}{r - 1}"
    ws.freeze_panes = "C5"


def build_region_sector_country(wb, data):
    # Regionen
    reg = data["reg"]
    ws = wb.create_sheet("Regionen")
    setup_sheet(ws, "MSCI World — Regionen", "Geo-Modell, marktgewichtete Kennzahlen | Gesamt und USA vs. Ex-USA | Stand 19.12.2026", 15)
    cols = [
        ("Gruppentyp", "group_type", None, 15),
        ("Gruppe", "group", None, 20),
        ("Unternehmen", "n_companies", NUM0, 11),
        ("Gelöst 5J", "n_solved_5y", NUM0, 10),
        ("Gewicht", "weight_pct", PCT, 10),
        ("Gewicht gelöst", "weight_solved_pct", PCT, 12),
        ("Implied 5J", "weighted_mean_implied_5y_pct", PCT, 11),
        ("Prognose 5J", "weighted_mean_forecast_5y_pct", PCT, 11),
        ("Delta 5J", "weighted_mean_delta_5y_pp", PP, 10),
        ("Implied 10J", "weighted_mean_implied_10y_pct", PCT, 11),
        ("Prognose 10J", "weighted_mean_forecast_10y_pct", PCT, 11),
        ("Delta 10J", "weighted_mean_delta_10y_pp", PP, 10),
        ("Beitrag 5J (pp)", "contribution_5y_pp", PP, 12),
        ("Beitrag 10J (pp)", "contribution_10y_pp", PP, 12),
        ("Anteil Delta 5J", "contribution_share_5y_pct", PCT, 12),
    ]
    set_widths(ws, [c[3] for c in cols])
    r = 4
    r = header_row(ws, r, [c[0] for c in cols])
    for row in reg.itertuples(index=False):
        vals, fmts = [], []
        for _, src, fmt, _ in cols:
            v = getattr(row, src, np.nan)
            if fmt == PCT and pd.notna(v):
                v = float(v) / 100.0
            vals.append(v)
            fmts.append(fmt)
        r = put(ws, r, vals, formats=fmts, height=18)
    ws.freeze_panes = "A5"

    # Sektoren
    sec = pd.read_csv(EVAL / "sectors.csv")
    ws = wb.create_sheet("Sektoren")
    setup_sheet(ws, "MSCI World — Sektoren", "GICS-Sektoren, marktgewichtet | Stand 19.12.2026 | Keine Anlageberatung", 13)
    cols = [
        ("Sektor", "sector", None, 26),
        ("Unternehmen", "n_companies", NUM0, 11),
        ("Gelöst 5J", "n_solved_5y", NUM0, 10),
        ("Gewicht", "weight_pct", PCT, 10),
        ("Gewicht gelöst", "weight_solved_pct", PCT, 12),
        ("Implied 5J", "weighted_mean_implied_5y_pct", PCT, 11),
        ("Prognose 5J", "weighted_mean_forecast_5y_pct", PCT, 11),
        ("Delta 5J", "weighted_mean_delta_5y_pp", PP, 10),
        ("Implied 10J", "weighted_mean_implied_10y_pct", PCT, 11),
        ("Prognose 10J", "weighted_mean_forecast_10y_pct", PCT, 11),
        ("Delta 10J", "weighted_mean_delta_10y_pp", PP, 10),
        ("Beitrag 5J (pp)", "contribution_5y_pp", PP, 12),
        ("Beitrag 10J (pp)", "contribution_10y_pp", PP, 12),
    ]
    set_widths(ws, [c[3] for c in cols])
    r = 4
    r = header_row(ws, r, [c[0] for c in cols])
    for row in sec.sort_values("weight_pct", ascending=False).itertuples(index=False):
        vals, fmts = [], []
        for _, src, fmt, _ in cols:
            v = getattr(row, src, np.nan)
            if fmt == PCT and pd.notna(v):
                v = float(v) / 100.0
            vals.append(v)
            fmts.append(fmt)
        r = put(ws, r, vals, formats=fmts, height=18)
    ws.freeze_panes = "A5"

    # Länder
    ca = pd.read_csv(RES / "msci_world_country_attribution.csv")
    mb = pd.read_csv(RES / "msci_world_macro_bridge.csv")
    name_map = mb.set_index("country_iso3")["country_name"].to_dict()
    ca["country_name"] = ca["country_iso3"].map(name_map).fillna(ca["country_iso3"])
    ws = wb.create_sheet("Länder")
    setup_sheet(ws, "MSCI World — Länder", "Länderattribution (Sitzland), marktgewichtet | Stand 19.12.2026 | Keine Anlageberatung", 14)
    cols = [
        ("ISO3", "country_iso3", None, 8),
        ("Land", "country_name", None, 22),
        ("Titel", "n", NUM0, 8),
        ("Gelöst 5J", "n_solved_5y", NUM0, 10),
        ("Gewicht", "weight_pct", PCT, 10),
        ("Gewicht gelöst", "weight_solved_5y_pct", PCT, 12),
        ("Implied 5J", "implied_5y", PCT, 10),
        ("Prognose 5J", "forecast_5y", PCT, 10),
        ("Delta 5J", "delta_5y", PP, 10),
        ("Beitrag 5J (pp)", "contribution_5y_pp", PP, 12),
        ("Implied 10J", "implied_10y", PCT, 10),
        ("Prognose 10J", "forecast_10y", PCT, 10),
        ("Delta 10J", "delta_10y", PP, 10),
        ("Beitrag 10J (pp)", "contribution_10y_pp", PP, 12),
    ]
    set_widths(ws, [c[3] for c in cols])
    r = 4
    r = header_row(ws, r, [c[0] for c in cols])
    for row in ca.sort_values("weight_pct", ascending=False).itertuples(index=False):
        vals, fmts = [], []
        for _, src, fmt, _ in cols:
            v = getattr(row, src, np.nan)
            if src == "delta_5y" or src == "delta_10y":
                v = float(v) * 100.0 if pd.notna(v) else np.nan
            elif src in ("weight_solved_5y_pct", "weight_pct") and pd.notna(v):
                v = float(v) / 100.0
            vals.append(v)
            fmts.append(fmt)
        r = put(ws, r, vals, formats=fmts, height=18)
    ws.freeze_panes = "A5"


def build_baskets(wb, data):
    bd = data["bd"]
    be = data["be"]
    ws = wb.create_sheet("Körbe")
    setup_sheet(ws, "MSCI World — Körbe nach dominierendem Business-Mix und Exposure",
                "A) Dominanter Business-Mix je Titel; B) Exposure-Körbe (Summe der Business-Gewichte) | Stand 19.12.2026", 14)
    set_widths(ws, [28, 11, 11, 10, 12, 12, 12, 11, 12, 12, 11, 12, 12, 12])
    r = 4
    r = section(ws, r, "A) DOMINANTER BUSINESS-MIX (Titel eindeutig zugeordnet)", 14)
    r = header_row(ws, r, ["Basket", "Unternehmen", "Gelöst 5J", "Gewicht", "Gewicht gelöst", "Implied 5J", "Prognose 5J",
                           "Delta 5J", "Implied 10J", "Prognose 10J", "Delta 10J", "Beitrag 5J (pp)", "Beitrag 10J (pp)", "Anteil Delta 5J"])
    for row in bd.itertuples(index=False):
        vals = [
            row.basket, row.n_companies, row.n_solved_5y, row.weight_pct / 100.0, row.weight_solved_pct / 100.0,
            row.weighted_mean_implied_5y_pct / 100.0, row.weighted_mean_forecast_5y_pct / 100.0,
            row.weighted_mean_delta_5y_pp, row.weighted_mean_implied_10y_pct / 100.0,
            row.weighted_mean_forecast_10y_pct / 100.0, row.weighted_mean_delta_10y_pp,
            row.contribution_5y_pp, row.contribution_10y_pp, row.contribution_share_5y_pct / 100.0,
        ]
        r = put(ws, r, vals, formats=[None, NUM0, NUM0, PCT, PCT, PCT, PCT, PP, PCT, PCT, PP, PP, PP, PCT], height=20)
    r += 1
    r = section(ws, r, "B) EXPOSURE-KÖRBE (Überlappung möglich; Exposure = Summe Business-Gewichte)", 14)
    r = header_row(ws, r, ["Basket", "Unternehmen", "Exposure-Gewicht", "", "", "Implied 5J", "Prognose 5J", "Delta 5J",
                           "Implied 10J", "Prognose 10J", "Delta 10J", "Beitrag 5J (pp)", "Beitrag 10J (pp)", "Anteil Delta 5J"])
    for row in be.itertuples(index=False):
        share5 = getattr(row, "contribution_share_5y_pct", np.nan)
        vals = [
            row.basket, row.n_companies, row.exposure_weight_pct / 100.0, None, None,
            row.weighted_mean_implied_5y_pct / 100.0, row.weighted_mean_forecast_5y_pct / 100.0,
            row.weighted_mean_delta_5y_pp, row.weighted_mean_implied_10y_pct / 100.0,
            row.weighted_mean_forecast_10y_pct / 100.0, row.weighted_mean_delta_10y_pp,
            row.contribution_5y_pp, row.contribution_10y_pp, share5 / 100.0 if pd.notna(share5) else None,
        ]
        r = put(ws, r, vals, formats=[None, NUM0, PCT, None, None, PCT, PCT, PP, PCT, PCT, PP, PP, PP, PCT], height=20)
    ws.freeze_panes = "A4"


def build_top_bottom(wb, data):
    tb = data["tb"]
    tbs = data["tbs"]
    ws = wb.create_sheet("Top-Bottom")
    setup_sheet(ws, "MSCI World — Top-10 / Bottom-10 Beiträge zum Geo-Delta",
                "Beitrag = Indexgewicht × Delta (pp); Share = Anteil am Gesamt-Delta | Stand 19.12.2026 | Keine Anlageberatung", 15)
    set_widths(ws, [10, 16, 9, 11, 30, 10, 24, 12, 10, 10, 10, 10, 10, 12, 12])
    r = 4
    r = section(ws, r, "ZUSAMMENFASSUNG", 15)
    r = header_row(ws, r, ["Horizont", "Seite", "n", "Summe Gewicht", "Summe Beitrag (pp)", "Anteil Gesamt-Delta",
                           "Gesamt-Delta (pp)", "Summe aller Beiträge (pp)", "", "", "", "", "", "", ""])
    for row in tbs.itertuples(index=False):
        r = put(ws, r, [row.horizon, row.side, row.n, row.sum_weight_pct / 100.0, row.sum_contribution_pp,
                        row.share_of_total_delta_pct / 100.0, row.total_index_delta_pp, row.all_contributions_sum_pp,
                        "", "", "", "", "", "", ""],
                formats=[None, None, NUM0, PCT, PP, PCT, PP, PP, None, None, None, None, None, None, None], height=20)
    r += 1
    r = section(ws, r, "TOP-10 POSITIV / BOTTOM-10 NEGATIV", 15)
    r = header_row(ws, r, ["Horizont", "Seite", "Rang", "Ticker", "Name", "Land", "Sektor", "Währung", "Gewicht",
                           "Implied", "Geo-Prognose", "Delta (pp)", "Beitrag (pp)", "Anteil Gesamt-Delta", "Kumuliert"])
    for row in tb.itertuples(index=False):
        r = put(ws, r, [row.horizon, row.side, row.rank, row.xls_ticker, row.name, row.country_iso3, row.sector,
                        row.reporting_ccy, row.weight_pct / 100.0, row.implied_pct / 100.0,
                        row.forecast_geo_pct / 100.0, row.delta_pp, row.contribution_pp,
                        row.share_of_total_delta_pct / 100.0, row.cumulative_share_pct / 100.0],
                formats=[None, None, NUM0, None, None, None, None, None, PCT, PCT, PCT, PP, PP, PCT, PCT], height=18)
    ws.freeze_panes = "A4"


def build_zscore(wb, data):
    zcur = data["zcur"]
    zthr = data["zthr"]
    ws = wb.create_sheet("12M-Z-Score")
    setup_sheet(ws, "MSCI World — 12M-Z-Score des Geo-Deltas",
                "Symmetrischer und asymmetrischer Z-Score der Delta-Historie (12M-Fenster gegen 2026-12-19) | "
                "Zonen: Stress < −1σ, Warnung −1 bis 0, Gesund 0 bis +1,5, Heiß +1,5 bis +2,3, Extrem > +2,3 | Keine Anlageberatung", 15)
    set_widths(ws, [12, 10, 12, 11, 11, 11, 11, 10, 10, 28, 11, 24, 10, 12, 12])
    r = 4
    r = section(ws, r, "AKTUELLER STAND (Snapshot 19.12.2026)", 15)
    r = header_row(ws, r, ["Gruppe", "Horizont", "Stichtag", "Delta (pp)", "μ12 (pp)", "Δavg (pp)", "σ12 (pp)",
                           "z_sym", "z_asym", "Zone (z_asym)", "Perzentil", "Perzentil-Zone", "Monate",
                           "min. Abdeckung", "Stichtag"])
    for row in zcur.itertuples(index=False):
        r = put(ws, r, [row.group, f"{int(row.horizon_y)}J", row.end_date, row.delta_pp, row.mu12_pp,
                        row.delta_avg_pp, row.sigma12_pp, row.z_sym, row.z_asym, row.z_zone,
                        row.pct_rank / 100.0, row.pct_zone, row.n_months_delta_avg,
                        row.min_weight_coverage_pct / 100.0, row.end_date],
                formats=[None, None, None, PP2, PP2, PP2, PP2, NUM2, NUM2, None, PCT, None, NUM0, PCT, None], height=24)
    r += 1
    r = section(ws, r, "HISTORISCHE SCHWELLEN & AKTUELLER VERGLEICH", 15)
    r = header_row(ws, r, ["Gruppe", "Horizont", "Start", "Ende", "Monate", "Ø Δavg (pp)", "Median Δavg",
                           "σ Δavg", "Aktuelles Delta (pp)", "Aktueller z_asym", "Aktuelle Zone",
                           "Aktuelles Perzentil", "n_obs", "min Δ (pp)", "max Δ (pp)"])
    for row in zthr.itertuples(index=False):
        r = put(ws, r, [row.group, f"{int(row.horizon_y)}J", row.start_date, row.end_date,
                        row.n_months_delta_avg, row.mean_delta_avg_pp, row.median_delta_avg_pp,
                        row.std_delta_avg_pp, row.current_delta_pp, row.current_z_asym, row.current_z_zone,
                        row.current_pct_rank / 100.0, row.n_obs, row.min_delta_pp, row.max_delta_pp],
                formats=[None, None, None, None, NUM0, PP2, PP2, PP2, PP2, NUM2, None, PCT, NUM0, PP2, PP2], height=30)
    ws.freeze_panes = "A4"


def build_matrix(wb, data):
    rbm = data["rbm"]
    ws = wb.create_sheet("2D-Matrix")
    setup_sheet(ws, "MSCI World — 2D-Matrix Region × Business-Mix",
                "Indexgewicht in % = Regionen-Exposure × Business-Mix (TradingView-Business-Segmente) | "
                "Stand 19.12.2026 | Unternehmen können in mehreren Regionen Umsatz machen (n_companies mehrfach möglich)", 9)
    set_widths(ws, [16, 22, 14, 18, 18, 24, 14, 12, 12])
    r = 4
    r = header_row(ws, r, ["Region-Block", "Region", "Consumer (PCE)", "B2B/Tech (IP/GFCF)", "Industrials/GFCF",
                           "Other (Fin/RE/Util/HC)", "Region gesamt", "n_companies", ""])
    biz_cols = ["Consumer (PCE)", "B2B/Tech (IP/GFCF)", "Industrials/GFCF", "Other (Fin/RE/Util/HC)"]
    for _, row in rbm.iterrows():
        is_total = row["region_block"] == "TOTAL"
        r = put(ws, r, [row["region_block"], row["region_label"]] + [float(row[c]) / 100.0 for c in biz_cols] +
                [float(row["region_total_pct"]) / 100.0, int(row["n_companies"]), ""],
                formats=[None, None, PCT, PCT, PCT, PCT, PCT, NUM0, None],
                fills=[GREEN_X if is_total else None] * 9, bold_first=is_total, height=20)
    r += 1
    r = text_rows(ws, r, [
        "Lesart: Zeile USA = 48,07 % des Indexgewichts; davon 13,93 %-Punkte Consumer, 11,10 %-Punkte B2B/Tech, 8,24 %-Punkte Industrials/GFCF und 14,79 %-Punkte Other.",
        "Die Spalten- und Zeilensummen ergeben jeweils 100 % des Indexgewichts. Business-Mix: 1.189 Titel aus TradingView-Business-Segmenten (98,92 % Gewicht), 24 Titel Legacy-Fallback (1,08 %).",
    ], 9, height=30)
    ws.freeze_panes = "A5"


def build_history_sheet(wb, hist):
    ws = wb.create_sheet("Modellmix-Historie")
    setup_sheet(ws, "MSCI World — Monatshistorie Modellmix und Hybrid-Implieds",
                "Fixierte aktuelle Indexgewichte, Punkt-in-Zeit (avail_date ≤ Stichtag), letzter Quartalswert je Position | "
                "offizielle Geo-Spalten aus marktgewichteter Historie | Stand 19.12.2026 | Keine Anlageberatung", 17)
    cols = [
        ("Datum", "date", None, 11),
        ("Gelöst", "n_solved", NUM0, 8),
        ("Gew.abdeckung", "weight_coverage_pct", PCT, 12),
        ("Ø Implied 5J", "wavg_5y", PCT, 11),
        ("Ø Implied 10J", "wavg_10y", PCT, 11),
        ("Median 5J", "median_5y", PCT, 10),
        ("Median 10J", "median_10y", PCT, 10),
        ("w FCFF/EV", "w_FCFF/EV", PCT, 10),
        ("w Target-Margin", "w_Target-Margin FCFF/EV", PCT, 13),
        ("w FCFE/Ke", "w_FCFE/Ke (Financials)", PCT, 10),
        ("w Shareholder Yield", "w_Shareholder Yield/DDM (Financials)", PCT, 15),
        ("Geo-Prognose 5J", "geo_wavg_forecast_pct_5y", PCT, 13),
        ("Geo-Prognose 10J", "geo_wavg_forecast_pct_10y", PCT, 13),
        ("Geo-Delta 5J", "geo_delta_pp_5y", PP, 11),
        ("Geo-Delta 10J", "geo_delta_pp_10y", PP, 11),
        ("z_asym 5J", "geo_z_asym_5y", NUM2, 10),
        ("z_asym 10J", "geo_z_asym_10y", NUM2, 10),
    ]
    set_widths(ws, [c[3] for c in cols])
    r = 4
    r = header_row(ws, r, [c[0] for c in cols])
    for _, row in hist.iterrows():
        vals, fmts = [], []
        for _, src, fmt, _ in cols:
            v = row.get(src, np.nan)
            if src == "weight_coverage_pct" and pd.notna(v):
                v = float(v) / 100.0
            elif src in ("geo_wavg_forecast_pct_5y", "geo_wavg_forecast_pct_10y") and pd.notna(v):
                v = float(v) / 100.0
            vals.append(v)
            fmts.append(fmt)
        r = put(ws, r, vals, formats=fmts, height=16)
    ws.auto_filter.ref = f"A{r - len(hist) - 1}:{get_column_letter(len(cols))}{r - 1}"
    ws.freeze_panes = "B5"


def build_methodik(wb, meta):
    ws = wb.create_sheet("Methodik")
    setup_sheet(ws, "MSCI World — Methodik, Datenquellen und Grenzen",
                "Paritäts-Workbook zum S&P-500-Hybrid-Workbook | Datenstand 19.12.2026 | Keine Anlageberatung", 4)
    set_widths(ws, [48, 26, 26, 78])
    lines = [
        "1) Universum: MSCI World nach iShares Core MSCI World UCITS ETF (Stichtag 19.12.2026), 1.213 Positionszeilen; Indexgewichte aus der XLS. Doppelzeilen (SYY, CSU.TO) sind separat gewichtet.",
        "2) Reverse DCF: je Titel ein Modell (FCFF/EV, Target-Margin FCFF/EV, FCFE/Ke für Financials, Shareholder Yield/DDM für Financials); S&P-500-Unternehmen nutzen die bestehenden S&P-Ergebnisse; 1.207 von 1.213 Titeln gelöst (99,863 % Gewicht). Details: docs/msci_world_reverse_dcf.md.",
        "3) Regionen-Exposure: TradingView-Regionsegmente (neuestes Geschäftsjahr), regelbasiert + AI-klassifiziert; 2 Titel mit Heimatland-Fallback; gewichtete Regel-/AI-Anteile laut geo_model_report.json.",
        "4) Business-Mix: TradingView-Business-Segmente (neuestes Geschäftsjahr, geografische Labels ausgeschlossen), klassifiziert in Consumer (PCE), B2B/Tech (IP/GFCF), Industrials/GFCF und Other (Fin/RE/Util/HC); 3.511 AI-Klassifikationen (microsoft/microsoft-decision-1.1), 463 GICS-Regelzeilen; 1.189 Titel (98,92 % Gewicht) aus TV-Business, 24 Titel Legacy-Fallback (1,08 %). Details: docs/msci_world_tv_business_mix.md.",
        "5) Makro-Prognose: lokale Makro-Brücke je Land (Konsum, GFCF, Investitionen, FX-Drift) mal Regionen- und Business-Mix; gewichtetes Delta = Implied − Geo-Prognose (5J/10J). Details: docs/msci_world_geo_evaluation.md.",
        "6) 12M-Z-Score: symmetrischer/asymmetrischer Z-Score der Delta-Historie gegen 2026-12-19 (12M-Fenster, 199 Monate Schwellen ab 2010-06); Zonen Stress/Warnung/Gesund/Heiß/Extrem. Das rohe %-Delta misst das strukturelle Bewertungsniveau (diskont-/margenabhängig); z_asym normiert das Delta-Average an der eigenen historischen Volatilität (σ_neg/σ_pos), z_sym an der rollierenden 12M-Std des Deltas. Der Z-Score kürzt fixe Modell-Offsets gegen den 12M-Schnitt größtenteils heraus und ist für Vergleiche über Regionen, Horizonte und Regimes die aussagekräftigere Kennzahl (z. B. USA 5J/10J: +2,24/+0,83 pp über 12M, z_asym +1,98/+1,64; Ex-USA 10J: +2,84 pp Delta, z_asym −0,87). Details: docs/msci_world_geo_delta_zscore.md.",
        "7) Historie (204 Stichtage: Monatsenden 2010-01-31 bis 2026-11-30 plus aktueller Stand 19.12.2026, letzter Punkt ist kein Monatsende): Punkt-in-Zeit (avail_date ≤ Stichtag), letzter verfügbarer Quartalswert je Position (idx), gelöst = endliche g5/g10; fixierte aktuelle Indexgewichte. 1.204 von 1.213 Positionen (99,57 % Gewicht) haben Historie; 9 Positionen (0,43 %) fehlen. Auf dem gemeinsamen gelösten Set mit dem Snapshot (1.203 Positionen, 99,53 % Gewicht) liegt die fixgewichtete PIT-Historie bei 28,74 % / 15,25 % vs. 27,88 % / 14,91 % im Snapshot (Ø-Differenz +0,86 / +0,35 pp; Median der absoluten Einzeldifferenzen 2,50 / 1,42 pp); Ursache sind die anders rekonstruierte PIT-Quartalsreihe/Datenvintage und die fehlenden Positionen. Offizielle Geo-Spalten (Prognose, Delta, z_asym) stammen aus der marktgewichteten Historie und können daher leicht von der fixgewichteten Spalte 'Ø Implied' abweichen.",
        "8) Datenquellen: iShares MSCI World XLS (Positionen/Gewichte), Perplexity Financials/Workbooks (MSCI, S&P-Reuse), TradingView-Segmente (Region + Business), BEA/World Bank/IFS-Makrodaten, Marktpreise/FX (siehe Daten-READMEs).",
        "9) Grenzen: Makro-Brücke und Delta sind Modellrechnungen, keine Prognose und keine Anlageberatung; Reverse-DCF-Implieds sind keine erwarteten Renditen; AI-Klassifikation und GICS-Fallbacks enthalten Unsicherheit; fixe Gewichte in der Historie; 9 Positionen ohne Historie; extreme Einzelwerte (z. B. NET, AMZN, TSLA) bleiben Datenrealität.",
        f"10) Kennzahlen der Historie: {meta['n_dates']} Stichtage, {meta['first_date']} bis {meta['last_date']}; letzter Stichtag: n_gelöst={meta['latest_n_solved']}, Gewichtsabdeckung={meta['latest_weight_coverage_pct']:.3f} %, Ø Implied 5J={meta['latest_wavg_5y']*100:.2f} %, 10J={meta['latest_wavg_10y']*100:.2f} %; Snapshot: 5J={meta['snapshot_implied_5y']*100:.2f} %, 10J={meta['snapshot_implied_10y']*100:.2f} %.",
    ]
    text_rows(ws, 4, lines, 4, height=44)
    ws.freeze_panes = "A4"


def build_workbook(hist, meta):
    data = {
        "co": pd.read_csv(RES / "msci_world_geo_company.csv"),
        "rc": pd.read_csv(RES / "msci_world_reverse_dcf_company.csv"),
        "geo_report": json.loads((RES / "geo_model_report.json").read_text(encoding="utf-8")),
        "reg": pd.read_csv(EVAL / "regions.csv"),
        "bd": pd.read_csv(EVAL / "baskets_dominant.csv"),
        "be": pd.read_csv(EVAL / "baskets_exposure.csv"),
        "tb": pd.read_csv(EVAL / "top_bottom_attribution.csv"),
        "tbs": pd.read_csv(EVAL / "top_bottom_summary.csv"),
        "zcur": pd.read_csv(RES / "msci_world_geo_delta_zscore_current.csv"),
        "zthr": pd.read_csv(RES / "msci_world_geo_delta_zscore_thresholds.csv"),
        "rbm": pd.read_csv(RES / "msci_world_region_business_matrix.csv"),
        "model_mix": pd.read_csv(RES / "msci_world_model_mix.csv"),
    }
    wb = openpyxl.Workbook()
    build_overview(wb, data)
    build_company(wb, data["co"])
    build_region_sector_country(wb, data)
    build_baskets(wb, data)
    build_top_bottom(wb, data)
    build_zscore(wb, data)
    build_matrix(wb, data)
    build_history_sheet(wb, hist)
    build_methodik(wb, meta)
    wb.save(OUT_XLSX)


def validate(hist, mix, meta):
    wb = openpyxl.load_workbook(OUT_XLSX, data_only=False)
    expected = ["Übersicht", "Unternehmen", "Regionen", "Sektoren", "Länder", "Körbe", "Top-Bottom",
                "12M-Z-Score", "2D-Matrix", "Modellmix-Historie", "Methodik"]
    assert wb.sheetnames == expected, wb.sheetnames
    err = []
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for c in row:
                if isinstance(c.value, str) and c.value.startswith("#"):
                    err.append((ws.title, c.coordinate, c.value))
    assert not err, err[:10]
    ws = wb["Unternehmen"]
    assert ws.max_row == 1213 + 4, ws.max_row
    ws = wb["Modellmix-Historie"]
    assert ws.max_row == len(hist) + 4, ws.max_row
    # Headline values in Übersicht (column B, main results block rows 16-19)
    vals = {}
    for row in range(1, 40):
        lab = wb["Übersicht"].cell(row, 1).value
        if isinstance(lab, str):
            vals[lab] = (wb["Übersicht"].cell(row, 2).value, wb["Übersicht"].cell(row, 3).value)
    key_impl = vals.get("Implied nominaler Umsatz-CAGR (marktgewichtet)")
    key_prog = vals.get("Geo-gewichtete Makro-Prognose")
    key_delta = vals.get("Geo-Delta = Implied − Geo-Prognose")
    assert key_impl and abs(key_impl[0] - 0.280212974) < 1e-6 and abs(key_impl[1] - 0.149704437) < 1e-6, key_impl
    assert key_prog and abs(key_prog[0] - 0.07600504) < 2e-4 and abs(key_prog[1] - 0.07049677) < 2e-4, key_prog
    assert key_delta and abs(key_delta[0] - 20.420794) < 1e-4 and abs(key_delta[1] - 7.920767) < 1e-4, key_delta
    wb.close()
    return {
        "sheets": expected,
        "company_rows": 1213,
        "history_rows": len(hist),
        "headline": {
            "implied_5y": key_impl[0], "implied_10y": key_impl[1],
            "forecast_5y": key_prog[0], "forecast_10y": key_prog[1],
            "delta_5y_pp": key_delta[0], "delta_10y_pp": key_delta[1],
        },
    }


def main():
    hist, mix, meta = build_history()
    hist.to_csv(OUT_HYB, index=False, encoding="utf-8-sig")
    mix.to_csv(OUT_MIX, index=False, encoding="utf-8-sig")
    make_charts(hist, mix, pd.read_csv(RES / "msci_world_geo_delta_history_monthly.csv"))
    build_workbook(hist, meta)
    val = validate(hist, mix, meta)
    print(f"Wrote {OUT_HYB} ({len(hist)} rows, {meta['first_date']}..{meta['last_date']})")
    print(f"Wrote {OUT_MIX} ({len(mix)} rows)")
    print(f"Wrote {OUT_MIX_PNG}")
    print(f"Wrote {OUT_DELTA_PNG}")
    print(f"Wrote {OUT_XLSX}")
    print("META:", json.dumps(meta, ensure_ascii=False, indent=1))
    print("VALIDATION:", json.dumps(val, ensure_ascii=False))
    print("\nLatest history row:")
    print(hist.tail(1).T.to_string())


if __name__ == "__main__":
    main()
