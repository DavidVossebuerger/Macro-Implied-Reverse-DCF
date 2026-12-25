#!/usr/bin/env python3
"""B2B/Tech-Wachstum vs Finanzmittel + Russell-2000-CapEx-Analyse.

Teile:
1. BEA-Benchmarks: Corporate Profits nach Steuern, Nonresidential Equipment,
   Intellectual Property Products, Software, R&D, nominales BIP.
2. S&P 500: tatsächliches Umsatz-, CapEx- und R&D-Wachstum aus den
   Perplexity-Quartalsworkbooks (TTM-Fenster, ca. 4 Jahre) nach Körben.
3. B2B/Tech-Implied aus dem Hybridmodell vs diese Finanzmittel.
4. Russell 2000: CapEx-Wachstum vs Umsatzwachstum, CapEx-Intensität,
   CFO-Deckung, balanciertes 2022-2025-Panel, nach Körben/Sektoren.

Erzeugt:
- b2b_financial_resources.csv, sp500_capex_rd_summary.csv
- russell2000_capex_company.csv, russell2000_capex_summary.csv, russell2000_capex_years.csv
- b2b_russell2000_analysis.xlsx, b2b_russell2000_analysis.md
- b2b_financial_resources.png, russell2000_capex.png
"""
from __future__ import annotations

import glob
import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from matplotlib.ticker import FuncFormatter

import build_reverse_dcf_models as b

ROOT = Path(__file__).resolve().parent
SP_COMPANY = ROOT / "sp500_hybrid_index_company.csv"
SP_MANIFEST = ROOT / "data/sp500/financials_manifest.csv"
SP_EXTRA_CACHE = ROOT / "data/sp500/aggregate_extra_panel.pkl"
BEA_FILE = ROOT / "data/macro/BEA_Section1All_xls.xlsx"
FX_FILE = ROOT / "data/market/fx_rates.csv"
RUSSELL_CONS = ROOT / "russell2000_constituents.csv"
RUSSELL_CACHE = ROOT / "data/russell2000/yfinance_financials"

OUT_BENCH = ROOT / "b2b_financial_resources.csv"
OUT_BEA = ROOT / "b2b_bea_benchmarks.csv"
OUT_SP_AGG = ROOT / "sp500_capex_rd_summary.csv"
OUT_R_CO = ROOT / "russell2000_capex_company.csv"
OUT_R_SUM = ROOT / "russell2000_capex_summary.csv"
OUT_R_YEARS = ROOT / "russell2000_capex_years.csv"
OUT_XLSX = ROOT / "b2b_russell2000_analysis.xlsx"
OUT_MD = ROOT / "b2b_russell2000_analysis.md"
OUT_PNG1 = ROOT / "b2b_financial_resources.png"
OUT_PNG2 = ROOT / "russell2000_capex.png"

B2B_SECTORS = ["Information Technology", "Industrials", "Communication Services"]
CONSUMER_SECTORS = ["Consumer Discretionary", "Consumer Staples"]
BASKETS = {
    "B2B / Tech": B2B_SECTORS,
    "Consumer": CONSUMER_SECTORS,
}
BEA_ITEMS = [
    ("T11200-A", "15", "Corporate Profits after Tax", "Corporate Profits after Tax (IVA & CCAdj)"),
    ("T11200-A", "13", "Corporate Profits before Tax", "Corporate Profits before Tax (IVA & CCAdj)"),
    ("T10505-A", "28", "Nonresidential Investment", "Nonresidential Fixed Investment"),
    ("T10505-A", "30", "Equipment", "Nonresidential Equipment"),
    ("T10505-A", "37", "IP Products", "Nonresidential Intellectual Property Products"),
    ("T10505-A", "38", "Software", "Software (in IP Products)"),
    ("T10505-A", "39", "R&D", "Research and Development (in IP Products)"),
    ("T10505-A", "1", "Nominal GDP", "Nominal GDP"),
]


def extract_sp500_extra(args):
    ticker, relfile, fx = args
    wb = openpyxl.load_workbook(ROOT / relfile, read_only=True, data_only=True)
    d, inc = b.read_sheet(wb, "INCOME_STATEMENT")
    cd, cf = b.read_sheet(wb, "CASH_FLOW")
    wb.close()
    n = len(d)
    if n < 4:
        return None

    rev = None
    for lab in ["Total Revenues", "Total Revenues Before Provision for Credit Losses",
                "Total Revenue", "Revenues"]:
        cand = b.get(inc, lab)
        if np.isfinite(cand).any():
            rev = cand
            break
    if rev is None:
        return None

    def aligned_cf(key):
        return b.align_to_dates(b.get(cf, key), cd, d)

    rd = b.get(inc, "Research & Development Expenses")
    if not np.isfinite(rd).any():
        rd = b.get(inc, "Research And Development")
    capex = aligned_cf("Capital Expenditure")
    capex = np.where(np.isfinite(capex), np.abs(capex), np.nan)
    cfo = aligned_cf("Cash from Operating Activities")

    rev_ttm = b.ttm(rev)
    rd_ttm = b.ttm(rd)
    capex_ttm = b.ttm(capex)
    cfo_ttm = b.ttm(cfo)

    valid = np.where(np.isfinite(rev_ttm) & (rev_ttm > 0))[0]
    if len(valid) == 0:
        return None
    latest = int(valid[-1])
    target_date = d[latest] - pd.Timedelta(days=int(round(4 * 365.25)))
    cand = [i for i in valid if i < latest and abs((d[latest] - d[i]).days / 365.25 - 4.0) <= 0.35]
    if not cand:
        return None
    start = min(cand, key=lambda i: abs((d[latest] - d[i]).days / 365.25 - 4.0))
    years = (d[latest] - d[start]).days / 365.25
    if not (3.5 <= years <= 4.5):
        return None

    def val(arr, i):
        return float(arr[i]) * fx if i < len(arr) and np.isfinite(arr[i]) else np.nan

    return {
        "ticker": ticker,
        "start_date": d[start],
        "end_date": d[latest],
        "years": years,
        "rev_start": val(rev_ttm, start), "rev_end": val(rev_ttm, latest),
        "capex_start": val(capex_ttm, start), "capex_end": val(capex_ttm, latest),
        "rd_start": val(rd_ttm, start), "rd_end": val(rd_ttm, latest),
        "cfo_start": val(cfo_ttm, start), "cfo_end": val(cfo_ttm, latest),
    }


def load_sp500_extra(refresh=False):
    if SP_EXTRA_CACHE.exists() and not refresh:
        with open(SP_EXTRA_CACHE, "rb") as f:
            return pickle.load(f)
    manifest = pd.read_csv(SP_MANIFEST)
    fx_df = pd.read_csv(FX_FILE)
    fx_map = dict(zip(fx_df["currency"], fx_df["usd_per_unit"].astype(float)))
    tasks = []
    for m in manifest.itertuples(index=False):
        t = m.ticker
        fx = fx_map.get(b.REPORTING_CCY.get(t, "USD"), 1.0)
        tasks.append((t, m.file, fx))
    rows = []
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        for res in ex.map(extract_sp500_extra, tasks, chunksize=4):
            if res:
                rows.append(res)
    df = pd.DataFrame(rows)
    df.to_pickle(SP_EXTRA_CACHE)
    return df


def read_bea_series(sheet: str, line: str):
    wb = openpyxl.load_workbook(BEA_FILE, read_only=True, data_only=True)
    ws = wb[sheet]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()
    hdr = rows[7]
    years = [str(x) for x in hdr[3:] if x is not None]
    for r in rows[8:]:
        if r and str(r[0]).strip() == str(line):
            vals = []
            for v in r[3:3 + len(years)]:
                try:
                    vals.append(float(v))
                except Exception:
                    vals.append(np.nan)
            return pd.Series(vals, index=years, dtype=float), str(r[1]).strip()
    raise ValueError(f"BEA line not found: {sheet}:{line}")


def build_bea_benchmarks():
    rows = []
    series_map = {}
    for sheet, line, label, raw_label_desc in BEA_ITEMS:
        s, raw_label = read_bea_series(sheet, line)
        series_map[label] = s
        rows.append({
            "metric": label, "table": sheet, "line": line, "raw_label": raw_label,
            "basis": "nominal USD", "value_2015_usd_bn": s.get("2015", np.nan) / 1000.0,
            "value_2020_usd_bn": s.get("2020", np.nan) / 1000.0,
            "value_2025_usd_bn": s.get("2025", np.nan) / 1000.0,
            "cagr_5y": (s["2025"] / s["2020"]) ** (1 / 5) - 1 if s["2020"] > 0 and s["2025"] > 0 else np.nan,
            "cagr_10y": (s["2025"] / s["2015"]) ** (1 / 10) - 1 if s["2015"] > 0 and s["2025"] > 0 else np.nan,
        })
    comb = series_map["Equipment"] + series_map["IP Products"]
    rows.append({
        "metric": "Equipment + IP Products", "table": "T10505-A (sum lines 30+37)", "line": "30+37",
        "raw_label": "Nonresidential Equipment + Intellectual Property Products", "basis": "nominal USD",
        "value_2015_usd_bn": comb["2015"] / 1000.0, "value_2020_usd_bn": comb["2020"] / 1000.0,
        "value_2025_usd_bn": comb["2025"] / 1000.0,
        "cagr_5y": (comb["2025"] / comb["2020"]) ** (1 / 5) - 1,
        "cagr_10y": (comb["2025"] / comb["2015"]) ** (1 / 10) - 1,
    })
    return pd.DataFrame(rows), series_map


def basket_of(sector: str) -> str:
    if sector in B2B_SECTORS:
        return "B2B / Tech"
    if sector in CONSUMER_SECTORS:
        return "Consumer"
    if sector == "Financials":
        return "Financials"
    return "Other nonfinancial"


def agg_growth(df: pd.DataFrame, start_col: str, end_col: str):
    sub = df[np.isfinite(df[start_col]) & np.isfinite(df[end_col]) & (df[start_col] > 0) & (df[end_col] > 0)].copy()
    if sub.empty:
        return {"n": 0, "weight_pct": 0.0, "sum_start_usd_m": np.nan, "sum_end_usd_m": np.nan,
                "mean_years": np.nan, "cagr": np.nan, "median_cagr": np.nan}
    yrs = float(sub["years"].mean())
    agg = (sub[end_col].sum() / sub[start_col].sum()) ** (1.0 / yrs) - 1.0 if sub[start_col].sum() > 0 else np.nan
    co = (sub[end_col] / sub[start_col]) ** (1.0 / sub["years"]) - 1.0
    return {
        "n": len(sub), "weight_pct": float(sub["weight_pct"].sum()),
        "sum_start_usd_m": float(sub[start_col].sum()), "sum_end_usd_m": float(sub[end_col].sum()),
        "mean_years": yrs, "cagr": float(agg), "median_cagr": float(co.median()),
    }


def build_sp500_aggregate(extra: pd.DataFrame, sp: pd.DataFrame):
    df = extra.merge(sp[["ticker", "sector", "weight_pct", "basket"]], on="ticker", how="left")
    df["basket"] = df["sector"].map(basket_of)
    df = df[df["basket"] != "Financials"].copy()
    rows = []
    groups = ["B2B / Tech", "Consumer", "Other nonfinancial", "Nonfinancials"]
    metrics = {
        "Umsatz": ("rev_start", "rev_end"),
        "CapEx": ("capex_start", "capex_end"),
        "R&D": ("rd_start", "rd_end"),
        "CapEx + R&D": None,
    }
    for group in groups:
        g = df if group == "Nonfinancials" else df[df["basket"] == group]
        for metric, cols in metrics.items():
            if metric == "CapEx + R&D":
                gg = g[np.isfinite(g["capex_start"]) & np.isfinite(g["capex_end"]) &
                       np.isfinite(g["rd_start"]) & np.isfinite(g["rd_end"]) &
                       (g["capex_start"] > 0) & (g["capex_end"] > 0) &
                       (g["rd_start"] > 0) & (g["rd_end"] > 0)].copy()
                if gg.empty:
                    res = {"n": 0, "weight_pct": 0.0, "sum_start_usd_m": np.nan, "sum_end_usd_m": np.nan,
                           "mean_years": np.nan, "cagr": np.nan, "median_cagr": np.nan}
                else:
                    gg["combo_start"] = gg["capex_start"] + gg["rd_start"]
                    gg["combo_end"] = gg["capex_end"] + gg["rd_end"]
                    res = agg_growth(gg, "combo_start", "combo_end")
            else:
                res = agg_growth(g, cols[0], cols[1])
            res.update({"group": group, "metric": metric})
            rows.append(res)
    summary = pd.DataFrame(rows)
    # Intensitäten auf demselben balancierten Panel (CapEx + R&D)
    int_rows = []
    for group in groups:
        g = df if group == "Nonfinancials" else df[df["basket"] == group]
        gg = g[np.isfinite(g["capex_start"]) & np.isfinite(g["capex_end"]) &
               np.isfinite(g["rd_start"]) & np.isfinite(g["rd_end"]) &
               np.isfinite(g["rev_start"]) & np.isfinite(g["rev_end"]) &
               (g["rev_start"] > 0) & (g["rev_end"] > 0) &
               (g["capex_start"] > 0) & (g["capex_end"] > 0) &
               (g["rd_start"] > 0) & (g["rd_end"] > 0)].copy()
        if gg.empty:
            continue
        int_rows.append({
            "group": group, "n": len(gg), "years": gg["years"].mean(),
            "capex_intensity_start": gg["capex_start"].sum() / gg["rev_start"].sum(),
            "capex_intensity_end": gg["capex_end"].sum() / gg["rev_end"].sum(),
            "rd_intensity_start": gg["rd_start"].sum() / gg["rev_start"].sum(),
            "rd_intensity_end": gg["rd_end"].sum() / gg["rev_end"].sum(),
            "capex_rd_intensity_start": (gg["capex_start"] + gg["rd_start"]).sum() / gg["rev_start"].sum(),
            "capex_rd_intensity_end": (gg["capex_end"] + gg["rd_end"]).sum() / gg["rev_end"].sum(),
        })
    return summary, pd.DataFrame(int_rows)


# ---------------- Russell 2000 ----------------

def load_russell_company_metrics():
    cons = pd.read_csv(RUSSELL_CONS)
    recs = []
    for row in cons.itertuples(index=False):
        t = row.ticker
        p = RUSSELL_CACHE / f"{t}.json"
        if not p.exists():
            continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if obj.get("status") != "OK" or not obj.get("data"):
            continue
        df = pd.DataFrame(obj["data"])
        if df.empty:
            continue
        df["date"] = pd.to_datetime(df["date"])
        for col in ["revenue", "rd", "ebit", "net_income", "capex", "cfo", "sbc"]:
            if col not in df.columns:
                df[col] = np.nan
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.drop_duplicates("date").set_index("date").sort_index()
        df = df[df["revenue"].notna() & (df["revenue"] > 0)]
        if df.empty:
            continue

        # Letztes gemeinsames Jahr mit Umsatz und CapEx
        common = df[df["capex"].notna() & (df["capex"] >= 0)]
        if common.empty:
            continue
        latest_date = common.index.max()
        latest = df.loc[latest_date]
        rec = {
            "ticker": t, "name": row.name, "sector": row.sector, "location": row.location,
            "weight_pct": row.weight_pct, "market_value_usd": row.market_value_usd,
            "basket": basket_of(row.sector), "latest_fy": latest_date.date().isoformat(),
            "revenue_latest": latest["revenue"], "capex_latest": latest["capex"],
            "cfo_latest": latest["cfo"], "rd_latest": latest["rd"], "ebit_latest": latest["ebit"],
            "sbc_latest": latest["sbc"],
            "capex_intensity_latest": latest["capex"] / latest["revenue"],
            "capex_to_cfo_latest": latest["capex"] / latest["cfo"] if pd.notna(latest["cfo"]) and latest["cfo"] > 0 else np.nan,
            "rd_intensity_latest": latest["rd"] / latest["revenue"] if pd.notna(latest["rd"]) else np.nan,
        }

        for h in (1, 3, 4):
            target_days = h * 365.25
            cand = df.index[(df.index < latest_date)]
            if len(cand) == 0:
                continue
            gaps = np.array([(latest_date - x).days for x in cand], dtype=float)
            ok = np.abs(gaps / 365.25 - h) <= 0.35
            if not ok.any():
                continue
            idx_candidates = np.where(ok)[0]
            j = idx_candidates[np.argmin(np.abs(gaps[idx_candidates] / 365.25 - h))]
            base_date = cand[j]
            base = df.loc[base_date]
            yrs = (latest_date - base_date).days / 365.25
            rev_g = (latest["revenue"] / base["revenue"]) ** (1 / yrs) - 1 if base["revenue"] > 0 else np.nan
            cap_g = np.nan
            if pd.notna(base["capex"]) and base["capex"] > 0 and latest["capex"] > 0:
                cap_g = (latest["capex"] / base["capex"]) ** (1 / yrs) - 1
            rec[f"base_fy_{h}y"] = base_date.date().isoformat()
            rec[f"years_{h}y"] = yrs
            rec[f"revenue_{h}y_cagr"] = rev_g
            rec[f"capex_{h}y_cagr"] = cap_g
            rec[f"delta_{h}y_pp"] = (cap_g - rev_g) * 100 if pd.notna(cap_g) and pd.notna(rev_g) else np.nan
            if pd.notna(base["capex"]) and pd.notna(base["revenue"]):
                rec[f"capex_intensity_{h}y_ago"] = base["capex"] / base["revenue"]
                rec[f"intensity_change_{h}y_pp"] = (rec["capex_intensity_latest"] - base["capex"] / base["revenue"]) * 100
            # R&D-Wachstum, falls vorhanden
            rd_g = np.nan
            if pd.notna(base["rd"]) and base["rd"] > 0 and pd.notna(latest["rd"]) and latest["rd"] > 0:
                rd_g = (latest["rd"] / base["rd"]) ** (1 / yrs) - 1
            rec[f"rd_{h}y_cagr"] = rd_g
        recs.append(rec)
    return pd.DataFrame(recs)


def summarize_russell(co: pd.DataFrame):
    group_defs = [
        ("Nonfinancials", lambda d: d["basket"] != "Financials"),
        ("B2B / Tech", lambda d: d["basket"] == "B2B / Tech"),
        ("Information Technology", lambda d: d["sector"] == "Information Technology"),
        ("Industrials", lambda d: d["sector"] == "Industrials"),
        ("Communication Services", lambda d: d["sector"] == "Communication Services"),
        ("Consumer", lambda d: d["basket"] == "Consumer"),
        ("Health Care", lambda d: d["sector"] == "Health Care"),
        ("Energy", lambda d: d["sector"] == "Energy"),
        ("Materials", lambda d: d["sector"] == "Materials"),
        ("Utilities", lambda d: d["sector"] == "Utilities"),
        ("Real Estate", lambda d: d["sector"] == "Real Estate"),
    ]
    rows = []
    for gname, fn in group_defs:
        g = co[fn(co)].copy()
        for h in (1, 3):
            rc, cc = f"revenue_{h}y_cagr", f"capex_{h}y_cagr"
            sub = g[g[rc].notna() & g[cc].notna()].copy()
            if sub.empty:
                continue
            base_col = f"base_fy_{h}y"
            # Aggregat über Summen (balanced: gleiche Firmen mit Umsatz und CapEx in beiden Jahren)
            rev_base_sum = np.nan
            rev_end_sum = sub["revenue_latest"].sum()
            cap_end_sum = sub["capex_latest"].sum()
            # Für Aggregat-CAGR brauchen wir die Basiswerte; aus Company-Metriken rekonstruieren
            # über Wachstum und Jahre: base = latest / (1+g)^years
            yrs = sub[f"years_{h}y"].astype(float)
            rev_base = sub["revenue_latest"] / (1.0 + sub[rc]) ** yrs
            cap_base = sub["capex_latest"] / (1.0 + sub[cc]) ** yrs
            mean_yrs = float(yrs.mean())
            rev_agg = (rev_end_sum / rev_base.sum()) ** (1 / mean_yrs) - 1
            cap_agg = (cap_end_sum / cap_base.sum()) ** (1 / mean_yrs) - 1
            int_latest = cap_end_sum / rev_end_sum
            int_base = cap_base.sum() / rev_base.sum()
            rows.append({
                "group": gname, "horizon_years": h, "n": len(sub), "weight_pct": float(sub["weight_pct"].sum()),
                "mean_years_actual": mean_yrs,
                "revenue_end_usd_bn": rev_end_sum / 1e9, "capex_end_usd_bn": cap_end_sum / 1e9,
                "revenue_cagr": float(rev_agg), "capex_cagr": float(cap_agg),
                "median_revenue_cagr": float(sub[rc].median()),
                "median_capex_cagr": float(sub[cc].median()),
                "delta_pp": (cap_agg - rev_agg) * 100,
                "median_delta_pp": float((sub[cc] - sub[rc]).median() * 100),
                "capex_intensity_latest": float(int_latest),
                "capex_intensity_base": float(int_base),
                "intensity_change_pp": (int_latest - int_base) * 100,
                "share_capex_gt_revenue_pct": float((sub[cc] > sub[rc]).mean() * 100),
                "share_capex_cut_pct": float((sub[cc] < 0).mean() * 100),
                "median_capex_to_cfo": float(sub["capex_to_cfo_latest"].median()),
                "share_capex_gt_cfo_pct": float((sub["capex_to_cfo_latest"] > 1).sum() / sub["capex_to_cfo_latest"].notna().sum() * 100) if sub["capex_to_cfo_latest"].notna().any() else np.nan,
            })
    return pd.DataFrame(rows)


def build_russell_years(co: pd.DataFrame):
    """Balanciertes 2022-2025-Panel: Aggregatindex Umsatz/CapEx und Intensität."""
    rows = []
    for row in co.itertuples(index=False):
        p = RUSSELL_CACHE / f"{row.ticker}.json"
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if obj.get("status") != "OK":
            continue
        df = pd.DataFrame(obj["data"])
        if df.empty:
            continue
        df["date"] = pd.to_datetime(df["date"])
        df["fy"] = df["date"].dt.year
        for c in ["revenue", "capex"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df[df["revenue"].notna() & (df["revenue"] > 0) & df["capex"].notna() & (df["capex"] > 0)]
        df = df.sort_values("date").drop_duplicates("fy", keep="last")
        vals = df.set_index("fy")[["revenue", "capex"]]
        if not all(y in vals.index for y in range(2022, 2026)):
            continue
        for y in range(2022, 2026):
            rows.append({
                "ticker": row.ticker, "sector": row.sector, "basket": row.basket,
                "weight_pct": row.weight_pct, "fy": y,
                "revenue": float(vals.at[y, "revenue"]), "capex": float(vals.at[y, "capex"]),
            })
    raw = pd.DataFrame(rows)
    if raw.empty:
        return raw, pd.DataFrame()
    out_rows = []
    for gname, mask in [("Nonfinancials", raw["basket"] != "Financials"),
                        ("B2B / Tech", raw["basket"] == "B2B / Tech"),
                        ("Consumer", raw["basket"] == "Consumer")]:
        g = raw[mask]
        # nur Firmen mit allen 5 Jahren (sollte durch Aufbau gegeben sein)
        cnt = g.groupby("ticker")["fy"].nunique()
        keep = cnt[cnt == 4].index
        g = g[g["ticker"].isin(keep)]
        agg = g.groupby("fy").agg(n=("ticker", "nunique"), revenue=("revenue", "sum"), capex=("capex", "sum")).reset_index()
        agg["group"] = gname
        agg["revenue_index"] = agg["revenue"] / agg.loc[agg.fy == 2022, "revenue"].iloc[0] * 100
        agg["capex_index"] = agg["capex"] / agg.loc[agg.fy == 2022, "capex"].iloc[0] * 100
        agg["revenue_yoy"] = agg["revenue"].pct_change()
        agg["capex_yoy"] = agg["capex"].pct_change()
        agg["capex_intensity"] = agg["capex"] / agg["revenue"]
        agg["delta_yoy_pp"] = (agg["capex_yoy"] - agg["revenue_yoy"]) * 100
        out_rows.append(agg)
    return raw, pd.concat(out_rows, ignore_index=True)


def pct(x):
    return float(x) if x is not None and np.isfinite(x) else np.nan


def make_bench_table(bea, sp_agg, r_sum, sp_company, macro):
    rows = []
    def add(category, metric, horizon, value, note=""):
        rows.append({"category": category, "metric": metric, "horizon": horizon,
                     "growth": value, "note": note})

    sp = sp_company.copy()
    b2b = sp[sp["sector"].isin(B2B_SECTORS)]
    w = b2b["weight_pct"]
    w10 = np.average(b2b["g_10y"], weights=w)
    w5 = np.average(b2b["g_5y"], weights=w)
    add("S&P 500 Hybrid", "B2B / Tech implied (gewichtet)", "10J", w10, f"{len(b2b)} Titel, {w.sum():.2f}% Indexgewicht")
    add("S&P 500 Hybrid", "B2B / Tech implied (gewichtet)", "5J", w5, f"{len(b2b)} Titel, {w.sum():.2f}% Indexgewicht")
    add("S&P 500 Hybrid", "B2B / Tech implied (Median)", "10J", float(b2b["g_10y"].median()), "Median der Einzeltitel")
    add("S&P 500 Hybrid", "B2B / Tech implied (Median)", "5J", float(b2b["g_5y"].median()), "Median der Einzeltitel")

    for row in bea.itertuples(index=False):
        add("BEA NIPA", row.metric, "10J", row.cagr_10y, f"{row.table} Zeile {row.line}; 2015-2025, nominal USD")
        add("BEA NIPA", row.metric, "5J", row.cagr_5y, f"{row.table} Zeile {row.line}; 2020-2025, nominal USD")

    for row in sp_agg.itertuples(index=False):
        if row.group in ("B2B / Tech", "Nonfinancials"):
            add("S&P 500 tatsächlich", f"{row.group}: {row.metric}", f"{row.mean_years:.1f}J", row.cagr,
                f"n={row.n}; TTM-Fenster, Perplexity-Workbooks")

    for row in r_sum.itertuples(index=False):
        if row.group in ("B2B / Tech", "Nonfinancials") and row.horizon_years in (3, 1):
            add("Russell 2000 tatsächlich", f"{row.group}: Umsatz", f"{row.horizon_years}J",
                row.revenue_cagr, f"n={row.n}; aggregierte Summen")
            add("Russell 2000 tatsächlich", f"{row.group}: CapEx", f"{row.horizon_years}J",
                row.capex_cagr, f"n={row.n}; aggregierte Summen")
            add("Russell 2000 tatsächlich", f"{row.group}: Median-Umsatz", f"{row.horizon_years}J",
                row.median_revenue_cagr, f"n={row.n}; Median der Firmen")
            add("Russell 2000 tatsächlich", f"{row.group}: Median-CapEx", f"{row.horizon_years}J",
                row.median_capex_cagr, f"n={row.n}; Median der Firmen")
    return pd.DataFrame(rows)


def make_chart_bench(bea, sp_agg, r_sum, sp_company, macro, bench):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#BFBFBF",
        "axes.linewidth": 0.8, "axes.labelcolor": "#333333", "xtick.color": "#555555",
        "ytick.color": "#555555", "figure.facecolor": "white", "axes.facecolor": "white",
    })
    sp = sp_company
    b2b = sp[sp["sector"].isin(B2B_SECTORS)]
    w = b2b["weight_pct"]
    w10 = np.average(b2b["g_10y"], weights=w) * 100
    w5 = np.average(b2b["g_5y"], weights=w) * 100
    bmap = {r.metric: r for r in bea.itertuples(index=False)}
    md = dict(zip(macro["metric"], macro["value"].astype(float))) if macro is not None else {}

    fig = plt.figure(figsize=(13, 9.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.42, wspace=0.68,
                          left=0.20, right=0.97, top=0.88, bottom=0.11)
    navy, orange, teal, grey, green = "#1F3864", "#C55A11", "#2F75B5", "#7F7F7F", "#70AD47"

    for ax, h, hstr in [(fig.add_subplot(gs[0, 0]), 10, "10J"),
                        (fig.add_subplot(gs[0, 1]), 5, "5J")]:
        items = [
            ("B2B/Tech implizit (Hybrid)", w10 if h == 10 else w5, orange),
            ("Corporate Profits after Tax", bmap["Corporate Profits after Tax"].cagr_10y * 100 if h == 10 else bmap["Corporate Profits after Tax"].cagr_5y * 100, teal),
            ("Equipment + IP Products", bmap["Equipment + IP Products"].cagr_10y * 100 if h == 10 else bmap["Equipment + IP Products"].cagr_5y * 100, teal),
            ("Equipment", bmap["Equipment"].cagr_10y * 100 if h == 10 else bmap["Equipment"].cagr_5y * 100, teal),
            ("IP Products", bmap["IP Products"].cagr_10y * 100 if h == 10 else bmap["IP Products"].cagr_5y * 100, teal),
            ("Software", bmap["Software"].cagr_10y * 100 if h == 10 else bmap["Software"].cagr_5y * 100, teal),
            ("R&D", bmap["R&D"].cagr_10y * 100 if h == 10 else bmap["R&D"].cagr_5y * 100, teal),
            ("Nominal GDP", bmap["Nominal GDP"].cagr_10y * 100 if h == 10 else bmap["Nominal GDP"].cagr_5y * 100, grey),
        ]
        items = sorted(items, key=lambda x: x[1])
        labels = [x[0] for x in items]
        vals = [x[1] for x in items]
        cols = [x[2] for x in items]
        ax.barh(labels, vals, color=cols, height=0.68)
        for y, v in enumerate(vals):
            ax.text(v + 0.35, y, f"{v:.1f} %".replace(".", ","), va="center", fontsize=9.5, color="#222222")
        ax.set_xlim(0, max(vals) * 1.20)
        ax.set_title(f"{hstr}-Horizont: B2B/Tech-Implied vs Finanzmittel", loc="left", fontsize=11.5, fontweight="bold", color=navy)
        ax.grid(axis="x", color="#E5E5E5", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f} %"))
        ax.tick_params(axis="y", labelsize=9)

    # Unten: tatsächliche 4J-Wachstumsraten B2B/Tech S&P vs Russell
    ax = fig.add_subplot(gs[1, :])
    sp_b2b = sp_agg[(sp_agg["group"] == "B2B / Tech")]
    def spv(metric):
        r = sp_b2b[sp_b2b["metric"] == metric]
        return float(r["cagr"].iloc[0]) * 100 if len(r) else np.nan
    r_b2b = r_sum[(r_sum["group"] == "B2B / Tech") & (r_sum["horizon_years"] == 3)]
    r_all = r_sum[(r_sum["group"] == "Nonfinancials") & (r_sum["horizon_years"] == 3)]
    cats = ["S&P 500 B2B/Tech\n(4J, TTM)", "Russell 2000 B2B/Tech\n(3J, aggregiert)", "Russell 2000 Nonfinancials\n(3J, aggregiert)"]
    rev = [spv("Umsatz"), float(r_b2b["revenue_cagr"].iloc[0]) * 100 if len(r_b2b) else np.nan,
           float(r_all["revenue_cagr"].iloc[0]) * 100 if len(r_all) else np.nan]
    cap = [spv("CapEx"), float(r_b2b["capex_cagr"].iloc[0]) * 100 if len(r_b2b) else np.nan,
           float(r_all["capex_cagr"].iloc[0]) * 100 if len(r_all) else np.nan]
    rd = [spv("R&D"), np.nan, np.nan]
    x = np.arange(len(cats))
    bw = 0.24
    ax.bar(x - bw, rev, bw, label="Umsatz", color=navy)
    ax.bar(x, cap, bw, label="CapEx", color=orange)
    ax.bar(x + bw, rd, bw, label="R&D (nur S&P)", color=teal)
    ax.set_ylim(0, max(cap) * 1.14)
    for i in range(len(cats)):
        for off, val in [(-bw, rev[i]), (0, cap[i]), (bw, rd[i])]:
            if np.isfinite(val):
                ax.text(x[i] + off, val + 0.35, f"{val:.1f}".replace(".", ","), ha="center", fontsize=9)
    ax.axhline(w10, color=orange, ls="--", lw=1.3)
    ax.text(2.42, w10 + 0.5, f"B2B/Tech implizit 10J: {w10:.1f} %".replace(".", ","), color=orange, fontsize=9, ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9.5)
    ax.set_ylabel("p.a. (%)")
    ax.set_title("Tatsächliches Wachstum vs eingepreiste 10J-Hürde", loc="left", fontsize=11.5, fontweight="bold", color=navy)
    ax.grid(axis="y", color="#E5E5E5", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f} %"))
    ax.legend(loc="upper right", frameon=False, ncol=3, fontsize=9)

    fig.suptitle("B2B/Tech: eingepreistes Wachstum vs Finanzmittel der Unternehmen",
                 x=0.05, y=0.965, ha="left", fontsize=15, fontweight="bold", color=navy)
    fig.text(0.05, 0.925, "BEA NIPA 2015/2020–2025, nominal USD · S&P-500-Quartalsdaten (TTM ~4 Jahre) · Russell 2000 yfinance-Jahresabschlüsse",
             fontsize=9.5, color="#555555")
    fig.text(0.05, 0.02, "Hinweis: S&P-500-Ist = 4J TTM (Q3 2022–Q3 2026); Russell-2000-Ist = 3J (2022–2025) bzw. 1J, aggregierte Summen. Gestrichelte Linie = B2B/Tech-Implied 10J.",
             fontsize=8.5, color="#666666")
    fig.savefig(OUT_PNG1, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_chart_russell(r_years, r_sum):
    years_agg = r_years[r_years["group"].isin(["B2B / Tech", "Nonfinancials"])]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.25, 1.15, 1.0]})
    navy, orange, grey, teal = "#1F3864", "#C55A11", "#7F7F7F", "#2F75B5"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": "#BFBFBF"})

    ax = axes[0]
    for group, color in [("B2B / Tech", orange), ("Nonfinancials", navy)]:
        g = years_agg[years_agg["group"] == group].sort_values("fy")
        lw = 2.4 if group == "B2B / Tech" else 1.7
        ax.plot(g["fy"], g["revenue_index"], color=color, lw=lw, ls="-", label=f"{group}: Umsatz")
        ax.plot(g["fy"], g["capex_index"], color=color, lw=lw, ls="--", label=f"{group}: CapEx")
    ax.axhline(100, color="#999999", lw=0.8)
    ax.set_title("Index 2022 = 100\n(balanciertes Panel 2022–2025)", loc="left", fontsize=10.5, fontweight="bold", color=navy)
    ax.set_ylabel("Index")
    ax.grid(axis="y", color="#E5E5E5", lw=0.8); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.set_xticks(sorted(years_agg["fy"].unique()))

    ax = axes[1]
    groups = ["Nonfinancials", "B2B / Tech", "Consumer"]
    x = np.arange(len(groups))
    for h, col, off in [(3, navy, -0.18), (1, teal, 0.18)]:
        sub = r_sum[(r_sum["horizon_years"] == h)].set_index("group")
        rev = [float(sub.loc[g, "revenue_cagr"]) * 100 if g in sub.index else np.nan for g in groups]
        cap = [float(sub.loc[g, "capex_cagr"]) * 100 if g in sub.index else np.nan for g in groups]
        ax.plot(x + off, rev, "o", color=col, ms=6, label=f"Umsatz {h}J")
        ax.plot(x + off, cap, "s", color=col, ms=6, mfc="white", label=f"CapEx {h}J")
        for xi, rv, cv in zip(x + off, rev, cap):
            ax.plot([xi, xi], [rv, cv], color=col, lw=1.4, alpha=0.7)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(["Nonfinancials", "B2B / Tech", "Consumer"], fontsize=9)
    ax.set_ylabel("Aggregiertes Wachstum p.a. (%)")
    ax.set_title("CapEx- vs Umsatzwachstum\n(aggregierte Summen)", loc="left", fontsize=10.5, fontweight="bold", color=navy)
    ax.grid(axis="y", color="#E5E5E5", lw=0.8); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f} %"))
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="lower left")

    ax = axes[2]
    for group, color, ls in [("B2B / Tech", orange, "-"), ("Nonfinancials", navy, "--"), ("Consumer", teal, "-.")]:
        g = years_agg[years_agg["group"] == group].sort_values("fy")
        if len(g):
            ax.plot(g["fy"], g["capex_intensity"] * 100, color=color, lw=2.2, ls=ls, label=group)
    ax.set_title("CapEx / Umsatz\n(balanciertes Panel)", loc="left", fontsize=10.5, fontweight="bold", color=navy)
    ax.set_ylabel("CapEx-Intensität (%)")
    ax.grid(axis="y", color="#E5E5E5", lw=0.8); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f} %"))
    _ints = years_agg["capex_intensity"].dropna() * 100
    ax.set_ylim(float(_ints.min()) - 0.4, float(_ints.max()) + 0.5)
    ax.set_xticks(sorted(years_agg["fy"].unique()))
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.suptitle("Russell 2000: CapEx-Wachstum, Umsatzwachstum und CapEx-Intensität",
                 x=0.02, y=1.04, ha="left", fontsize=14, fontweight="bold", color=navy)
    fig.text(0.02, -0.03, "Quelle: yfinance-Jahresabschlüsse, IWM-Holdings 17.12.2026. Balanciertes Panel: Unternehmen mit Umsatz und CapEx in allen Jahren 2022–2025. Aggregat = Summen, nicht Durchschnitt von Wachstumsraten.",
             fontsize=8, color="#666666")
    fig.tight_layout()
    fig.savefig(OUT_PNG2, dpi=200, bbox_inches="tight")
    plt.close(fig)


def russell_coverage():
    cons = pd.read_csv(RUSSELL_CONS)
    ok_tickers = set()
    for f in glob.glob(str(RUSSELL_CACHE / "*.json")):
        try:
            obj = json.loads(Path(f).read_text(encoding="utf-8"))
            if obj.get("status") == "OK" and obj.get("data"):
                ok_tickers.add(obj.get("ticker"))
        except Exception:
            pass
    ok_mask = cons["ticker"].astype(str).isin(ok_tickers)
    return (int(ok_mask.sum()), float(cons.loc[ok_mask, "weight_pct"].sum()),
            int((~ok_mask).sum()), float(cons.loc[~ok_mask, "weight_pct"].sum()))


def write_workbook(bea, sp_sum, sp_int, r_co, r_sum, r_years, bench):
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as xw:
        bench.to_excel(xw, sheet_name="B2B vs Finanzmittel", index=False)
        bea.to_excel(xw, sheet_name="BEA Daten", index=False)
        sp_sum.to_excel(xw, sheet_name="S&P CapEx R&D", index=False)
        sp_int.to_excel(xw, sheet_name="S&P Intensitaet", index=False)
        r_sum.to_excel(xw, sheet_name="Russell Summary", index=False)
        r_years.to_excel(xw, sheet_name="Russell Jahre", index=False)
        r_co.to_excel(xw, sheet_name="Russell Firmen", index=False)
        wb = xw.book
        for ws in wb.worksheets:
            ws.freeze_panes = "A2"
            for col_cells in ws.columns:
                letter = col_cells[0].column_letter
                max_len = max((len(str(c.value)) if c.value is not None else 0) for c in col_cells[:80])
                ws.column_dimensions[letter].width = min(max(11, max_len + 2), 52)
            for cell in ws[1]:
                cell.font = openpyxl.styles.Font(bold=True, color="FFFFFF")
                cell.fill = openpyxl.styles.PatternFill("solid", fgColor="1F3864")
                cell.alignment = openpyxl.styles.Alignment(wrap_text=True, vertical="center")
            ws.row_dimensions[1].height = 30
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    if isinstance(cell.value, float):
                        h = str(ws.cell(row=1, column=cell.column).value or "").lower()
                        if h.endswith("_pct") or h.endswith("_pp") or "years" in h:
                            cell.number_format = "0.0"
                        elif any(k in h for k in ["cagr", "growth", "intensity", "value_"]):
                            cell.number_format = "0.0%"
                        else:
                            cell.number_format = "#,##0.00"
            ws.auto_filter.ref = ws.dimensions
        # Methodik-Sheet
        ws = wb.create_sheet("Methodik")
        n_ok, w_ok, n_miss, w_miss = russell_coverage()
        notes = [
            ("B2B/Tech vs Finanzmittel", "BEA NIPA Tabellen 1.12 (Corporate Profits after Tax, IVA & CCAdj) und 1.5.5 (Equipment, IP Products, Software, R&D, nominales BIP). CAGR 2020-2025 (5J) und 2015-2025 (10J), nominal USD."),
            ("S&P 500 tatsächlich", "Perplexity-Quartalsworkbooks, TTM-Fenster ca. 4 Jahre (Q3 2022 vs Q3 2026, 45 Tage Meldeverzug). Aggregat = Summe der Endwerte / Summe der Startwerte, annualisiert mit der mittleren Fensterlänge. Nur Nicht-Financials; R&D nur bei berichteten Werten."),
            ("Russell 2000", f"IWM-Holdings 17.12.2026 (1982 Equity-Zeilen, 1978 eindeutige Ticker). yfinance-Jahresabschlüsse; {n_ok} Titel mit Daten = {w_ok:.1f} % des IWM-Gewichts. {n_miss} Titel ({w_miss:.1f} % Gewicht) ohne verwertbare Daten (Yahoo-Rate-Limit/leere Antworten oder keine Fundamentals); überwiegend Mikro-Caps."),
            ("CapEx-Analyse", "Financials ausgeschlossen. CapEx = |Capital Expenditure|, Umsatz = Total/Operating Revenue, CFO = Operating Cash Flow, R&D = Research & Development. Aggregat = Summen; Median = Firmenmedian. CapEx-Intensität = CapEx/Umsatz. 1J/3J = CAGR des letzten gemeinsamen Geschäftsjahres vs. 1/3 Jahre früher (Toleranz ±0,35 Jahre). 4J ist wegen nur vier Umsatzjahren in yfinance (2022-2025) nicht breit verfügbar."),
            ("Balanciertes Panel 2022-2025", "Unternehmen mit Umsatz und CapEx > 0 in allen vier Geschäftsjahren 2022-2025. Aggregatindex 2022=100. Geschäftsjahre können vom Kalenderjahr abweichen."),
            ("Grenzen", "Survivorship Bias (heutige IWM-Holdings), yfinance-Datenqualität, heterogene Geschäftsjahre, CapEx ist Bruttoinvestition und enthält M&A/Immobilien je nach Gesellschaft; Russell 2000 ist eine kleine US-Stichprobe. Keine Anlageberatung."),
        ]
        ws.append(["Thema", "Methode / Annahme"])
        for row in notes:
            ws.append(list(row))
        for cell in ws[1]:
            cell.font = openpyxl.styles.Font(bold=True, color="FFFFFF")
            cell.fill = openpyxl.styles.PatternFill("solid", fgColor="1F3864")
        ws.column_dimensions["A"].width = 28
        ws.column_dimensions["B"].width = 120
        for row in ws.iter_rows(min_row=2):
            row[1].alignment = openpyxl.styles.Alignment(wrap_text=True, vertical="top")
        # Übersicht
        ws2 = wb.create_sheet("Uebersicht", 0)
        ws2.append(["Kennzahl", "Wert", "Hinweis"])
        sp = pd.read_csv(SP_COMPANY)
        b2b = sp[sp["sector"].isin(B2B_SECTORS)]
        w10 = np.average(b2b["g_10y"], weights=b2b["weight_pct"])
        w5 = np.average(b2b["g_5y"], weights=b2b["weight_pct"])
        rb = r_sum[(r_sum.group == "B2B / Tech") & (r_sum.horizon_years == 3)].iloc[0]
        ra = r_sum[(r_sum.group == "Nonfinancials") & (r_sum.horizon_years == 3)].iloc[0]
        spb = sp_sum[(sp_sum.group == "B2B / Tech") & (sp_sum.metric == "CapEx + R&D")].iloc[0]
        sprev = sp_sum[(sp_sum.group == "B2B / Tech") & (sp_sum.metric == "Umsatz")].iloc[0]
        overview = [
            ("Russell 2000 Datenabdeckung", f"{n_ok} Titel", f"{w_ok:.1f} % des IWM-Gewichts; {n_miss} Titel ({w_miss:.1f} %) fehlen"),
            ("B2B/Tech implied 10J (Hybrid)", f"{w10:.2%}", "S&P 500 B2B/Tech, 52,7 % Indexgewicht"),
            ("B2B/Tech implied 5J (Hybrid)", f"{w5:.2%}", "S&P 500 B2B/Tech"),
            ("BEA Corporate Profits after Tax 10J", f"{bea[bea.metric == 'Corporate Profits after Tax'].cagr_10y.iloc[0]:.2%}", "2015-2025 nominal"),
            ("BEA Equipment + IP 10J", f"{bea[bea.metric == 'Equipment + IP Products'].cagr_10y.iloc[0]:.2%}", "2015-2025 nominal"),
            ("S&P 500 B2B/Tech CapEx + R&D 4J", f"{spb.cagr:.2%}", f"n={int(spb.n)}, {spb.mean_years:.1f} Jahre"),
            ("S&P 500 B2B/Tech Umsatz 4J", f"{sprev.cagr:.2%}", f"n={int(sprev.n)}"),
            ("Russell 2000 B2B/Tech CapEx 3J", f"{rb.capex_cagr:.2%}", f"n={int(rb.n)}"),
            ("Russell 2000 B2B/Tech Umsatz 3J", f"{rb.revenue_cagr:.2%}", f"n={int(rb.n)}"),
            ("Russell 2000 B2B/Tech CapEx-Intensität aktuell", f"{rb.capex_intensity_latest:.2%}", f"Veränderung {rb.intensity_change_pp:+.2f} pp"),
            ("Russell 2000 Nonfinancials CapEx 3J", f"{ra.capex_cagr:.2%}", f"n={int(ra.n)}"),
            ("Russell 2000 Nonfinancials Umsatz 3J", f"{ra.revenue_cagr:.2%}", f"n={int(ra.n)}"),
            ("Russell 2000 Nonfinancials CapEx-Intensität aktuell", f"{ra.capex_intensity_latest:.2%}", f"Veränderung {ra.intensity_change_pp:+.2f} pp"),
        ]
        for row in overview:
            ws2.append(list(row))
        ws2.column_dimensions["A"].width = 47
        ws2.column_dimensions["B"].width = 14
        ws2.column_dimensions["C"].width = 40
        for cell in ws2[1]:
            cell.font = openpyxl.styles.Font(bold=True, color="FFFFFF")
            cell.fill = openpyxl.styles.PatternFill("solid", fgColor="1F3864")


def write_markdown(bea, sp_agg, sp_int, r_co, r_sum, r_years, sp):
    def f1(x):
        return f"{x:.1f}".replace(".", ",")
    def fp(x):
        return (f"{x * 100:.1f} %".replace(".", ","))
    def fpp(x):
        return (f"{x:+.1f} pp".replace(".", ",").replace("+-", "-"))

    bmap = {r.metric: r for r in bea.itertuples(index=False)}
    b2b = sp[sp["sector"].isin(B2B_SECTORS)]
    w10 = float(np.average(b2b["g_10y"], weights=b2b["weight_pct"]))
    w5 = float(np.average(b2b["g_5y"], weights=b2b["weight_pct"]))
    m10 = float(b2b["g_10y"].median())
    m5 = float(b2b["g_5y"].median())
    bea10 = bea.set_index("metric")["cagr_10y"].astype(float)
    bea5 = bea.set_index("metric")["cagr_5y"].astype(float)
    best10_name = bea10.idxmax(); best10 = float(bea10.max())
    best5_name = bea5.idxmax(); best5 = float(bea5.max())
    n_ok, w_ok, n_miss, w_miss = russell_coverage()

    def rrow(group, h):
        z = r_sum[(r_sum.group == group) & (r_sum.horizon_years == h)]
        return z.iloc[0] if len(z) else None
    rn3, rb3 = rrow("Nonfinancials", 3), rrow("B2B / Tech", 3)
    rn1, rb1 = rrow("Nonfinancials", 1), rrow("B2B / Tech", 1)
    panel = r_years[r_years.group.isin(["B2B / Tech", "Nonfinancials"])]
    def pvals(g):
        z = panel[panel.group == g].sort_values("fy")
        return z
    pb, pn = pvals("B2B / Tech"), pvals("Nonfinancials")
    def yoystr(z, col):
        return ", ".join(f"{int(row.fy)}: {fp(getattr(row, col))}" for row in z.itertuples(index=False) if np.isfinite(getattr(row, col)))
    def intstr(z):
        return " → ".join(f"{int(row.fy)}: {fp(row.capex_intensity)}" for row in z.itertuples(index=False))
    def intcells(z):
        return " | ".join(fp(float(row.capex_intensity)) for row in z.itertuples(index=False))

    L = []
    L.append("# B2B/Tech-Wachstum vs Finanzmittel und CapEx im Russell 2000")
    L.append("")
    L.append("Stand: 18.12.2026. Datenquelle u. a. iShares IWM (17.12.2026), yfinance-Jahresabschlüsse, BEA NIPA, bestehendes S&P-500-Hybridmodell. Keine Anlageberatung.")
    L.append("")
    L.append("## Kurzfazit")
    L.append("")
    L.append(f"1. **B2B/Tech-Implied liegt weit über den gesamten Finanzmitteln der Unternehmen.** Der gewichtete B2B/Tech-Implied aus dem S&P-500-Hybridmodell liegt bei {fp(w10)} (10J) bzw. {fp(w5)} (5J; {len(b2b)} Titel, {f1(float(b2b['weight_pct'].sum()))} % Indexgewicht). Die schnellste BEA-Finanzmittelgröße sind {best10_name} mit {fp(best10)} (10J) bzw. {best5_name} mit {fp(best5)} (5J). Lücke: {fpp((w10-best10)*100)} (10J) und {fpp((w5-best5)*100)} (5J).")
    L.append(f"2. **Auch der Median entkommt dem Befund nicht.** Der Median der 181 B2B/Tech-Einzeltitel liegt bei {fp(m10)} (10J) und {fp(m5)} (5J) und damit über allen BEA-Finanzmittelgrößen. Die Verteilung ist stark rechtsschief: Einzelne hohe Implieds treiben den gewichteten Wert zusätzlich nach oben.")
    L.append(f"3. **Das tatsächliche S&P-500-B2B/Tech-Wachstum der letzten vier Jahre war hoch, erklärt aber nicht die 5J-Hürde.** Im TTM-Fenster Q3 2022–Q3 2026 wuchsen B2B/Tech-CapEx um {fp(float(sp_agg[(sp_agg.group=='B2B / Tech') & (sp_agg.metric=='CapEx')].cagr.iloc[0]))} und R&D um {fp(float(sp_agg[(sp_agg.group=='B2B / Tech') & (sp_agg.metric=='R&D')].cagr.iloc[0]))}; CapEx + R&D zusammen um {fp(float(sp_agg[(sp_agg.group=='B2B / Tech') & (sp_agg.metric=='CapEx + R&D')].cagr.iloc[0]))} p.a., bei einem Umsatzwachstum von nur {fp(float(sp_agg[(sp_agg.group=='B2B / Tech') & (sp_agg.metric=='Umsatz')].cagr.iloc[0]))}. Das sind 4 Jahre eines außergewöhnlichen CapEx-Booms und keine 10-Jahres-Nachhaltigkeitsprobe.")
    L.append(f"4. **Im Russell 2000 hat CapEx den Umsatz über drei Jahre überholt – aber nur bei den aggregierten Summen, und der Höhepunkt scheint überschritten.** 2022–2025 (3J CAGR): Nonfinancials CapEx {fp(float(rn3.capex_cagr))} vs. Umsatz {fp(float(rn3.revenue_cagr))} ({fpp(float(rn3.delta_pp))}; n={int(rn3.n)}); B2B/Tech CapEx {fp(float(rb3.capex_cagr))} vs. Umsatz {fp(float(rb3.revenue_cagr))} ({fpp(float(rb3.delta_pp))}; n={int(rb3.n)}). Im letzten Jahr kippt das Bild: Nonfinancials CapEx {fp(float(rn1.capex_cagr))} vs. Umsatz {fp(float(rn1.revenue_cagr))} ({fpp(float(rn1.delta_pp))}; n={int(rn1.n)}), B2B/Tech CapEx {fp(float(rb1.capex_cagr))} vs. Umsatz {fp(float(rb1.revenue_cagr))} ({fpp(float(rb1.delta_pp))}; n={int(rb1.n)}).")
    L.append(f"5. **Wichtige Nuance: Der Median-B2B/Tech-Titel hat sein CapEx über 3J nicht schneller ausgeweitet als den Umsatz.** Über 3J liegt der Median-B2B/Tech-CapEx bei {fp(float(rb3.median_capex_cagr))}, der Median-Umsatz bei {fp(float(rb3.median_revenue_cagr))}; im letzten Jahr steigt der Median-CapEx ({fp(float(rb1.median_capex_cagr))}) dagegen noch stärker als der Median-Umsatz ({fp(float(rb1.median_revenue_cagr))}). Die negative Aggregatentwicklung im letzten Jahr kommt also von einzelnen großen CapEx-Kürzern, nicht vom typischen kleinen Unternehmen.")
    L.append("")
    L.append("## 1. B2B/Tech-Implied vs. Finanzmittel der Unternehmen")
    L.append("")
    L.append("| Kennzahl | 10J (2015–2025) | 5J (2020–2025) | Quelle / Hinweis |")
    L.append("|---|---:|---:|---|")
    L.append(f"| **B2B/Tech implied, gewichtet** | **{fp(w10)}** | **{fp(w5)}** | S&P 500 Hybrid, {len(b2b)} Titel, {f1(float(b2b['weight_pct'].sum()))} % Indexgewicht |")
    L.append(f"| B2B/Tech implied, Median | {fp(m10)} | {fp(m5)} | Median der Einzeltitel |")
    for name in ["Corporate Profits after Tax", "Corporate Profits before Tax", "Nonresidential Investment", "Equipment", "IP Products", "Software", "R&D", "Equipment + IP Products", "Nominal GDP"]:
        L.append(f"| {name} | {fp(float(bea10[name]))} | {fp(float(bea5[name]))} | BEA NIPA, nominal USD |")
    L.append("")
    L.append(f"Der B2B/Tech-Implied ist damit etwa {f1(w10 / float(bea10['Corporate Profits after Tax']))}× so hoch wie das nominale Wachstum der Nachsteuer-Unternehmensgewinne (10J) und {f1(w5 / float(bea5['Corporate Profits after Tax']))}× im 5J-Fenster. Selbst gegenüber Software – der stärksten BEA-Kategorie – bleibt eine Lücke von {fpp((w10-float(bea10['Software']))*100)} (10J) bzw. {fpp((w5-float(bea5['Software']))*100)} (5J).")
    L.append("")
    L.append("Hinweis: BEA-Wachstumsraten sind nominale CAGR 2015–2025 bzw. 2020–2025; die S&P-Implieds sind nominale, mehrjährige Wachstumsraten aus dem Hybridmodell. Ein Teil der BEA-Werte ist Rückrechnung (Software, IP, R&D) und nicht 1:1 mit Unternehmens-CapEx gleichzusetzen.")
    L.append("")
    L.append("## 2. Tatsächliches Wachstum im S&P 500 (TTM ~4 Jahre)")
    L.append("")
    L.append("| Gruppe | Metrik | n | Ø Fenster (Jahre) | CAGR |")
    L.append("|---|---|---:|---:|---:|")
    for row in sp_agg.itertuples(index=False):
        if row.group in ("B2B / Tech", "Nonfinancials") and row.metric in ("Umsatz", "CapEx", "R&D", "CapEx + R&D"):
            L.append(f"| {row.group} | {row.metric} | {int(row.n)} | {row.mean_years:.1f}".replace(".", ",") + f" | {fp(float(row.cagr))} |")
    L.append("")
    L.append("Zeitraum: Q3 2022 vs. Q3 2026 (45 Tage Meldeverzug), Aggregat = Summe der Endwerte / Summe der Startwerte, annualisiert mit der mittleren Fensterlänge. R&D nur bei berichteten Werten; CapEx + R&D nur für Titel mit beiden Werten in beiden Endpunkten. Finanzwerte ausgeschlossen.")
    L.append("")
    L.append("## 3. CapEx im Russell 2000")
    L.append("")
    L.append(f"Datenbasis: IWM-Holdings 17.12.2026 (1.978 eindeutige Ticker); yfinance-Jahresabschlüsse für {n_ok} Titel = {f1(w_ok)} % des IWM-Gewichts. {n_miss} Titel ({f1(w_miss)} % Gewicht) ohne verwertbare yfinance-Daten (leere Antworten/keine Fundamentals) sind meist Mikro-Caps. Financials sind aus der CapEx-Analyse ausgeschlossen. 1J/3J = CAGR des jeweils letzten gemeinsamen Geschäftsjahres (Toleranz ±0,35 Jahre); die meisten Titel haben Geschäftsjahr 2025, ein Teil 2026.")
    L.append("")
    L.append("### 3.1 Aggregierte Summen vs. Median, 3J und 1J")
    L.append("")
    L.append("| Gruppe | Horizont | n | Gewicht | Umsatz-CAGR | CapEx-CAGR | Differenz | Median Umsatz | Median CapEx | CapEx/Umsatz aktuell | CapEx/Umsatz Basis | Änderung Intensität | Anteil CapEx > Umsatz | Anteil CapEx gesenkt |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for h in (3, 1):
        for g in ["Nonfinancials", "B2B / Tech", "Information Technology", "Industrials", "Consumer", "Health Care", "Energy", "Materials", "Utilities", "Real Estate"]:
            z = rrow(g, h)
            if z is None:
                continue
            L.append(f"| {g} | {h}J | {int(z.n)} | {f1(float(z.weight_pct))} % | {fp(float(z.revenue_cagr))} | {fp(float(z.capex_cagr))} | {fpp(float(z.delta_pp))} | {fp(float(z.median_revenue_cagr))} | {fp(float(z.median_capex_cagr))} | {fp(float(z.capex_intensity_latest))} | {fp(float(z.capex_intensity_base))} | {fpp(float(z.intensity_change_pp))} | {f1(float(z.share_capex_gt_revenue_pct))} % | {f1(float(z.share_capex_cut_pct))} % |")
    L.append("")
    L.append("Lesehilfe: 'Anteil CapEx > Umsatz' = Unternehmen mit CapEx-Wachstum über Umsatzwachstum; 'Anteil CapEx gesenkt' = Unternehmen mit negativem CapEx-Wachstum. Aggregat = Summen, nicht Durchschnitt von Wachstumsraten. Gewicht = Anteil am IWM-Gesamtgewicht (Financials eingeschlossen).")
    L.append("")
    L.append("### 3.2 Balanciertes Panel 2022–2025")
    L.append("")
    L.append(f"Unternehmen mit Umsatz und CapEx > 0 in allen vier Jahren 2022–2025: B2B/Tech n={int(pb.n.iloc[0])}, Nonfinancials n={int(pn.n.iloc[0])}. Index 2022 = 100.")
    L.append("")
    L.append("| Gruppe | CapEx-Index 2025 | Umsatz-Index 2025 | CapEx YoY | Umsatz YoY | CapEx/Umsatz 2022 | CapEx/Umsatz 2023 | CapEx/Umsatz 2024 | CapEx/Umsatz 2025 |")
    L.append("|---|---:|---:|---|---|---|---:|---:|---:|---:|")
    for name, z in [("B2B / Tech", pb), ("Nonfinancials", pn)]:
        end = z[z.fy == 2025].iloc[0]
        L.append(f"| {name} | {f1(float(end.capex_index))} | {f1(float(end.revenue_index))} | {yoystr(z, 'capex_yoy')} | {yoystr(z, 'revenue_yoy')} | {intcells(z)} |")
    L.append("")
    pb_last, pb_prev = pb[pb.fy == 2025].iloc[0], pb[pb.fy == 2024].iloc[0]
    L.append(f"Das Panel zeigt denselben Musterwechsel: CapEx wächst 2023 und 2024 deutlich schneller als der Umsatz, 2025 fast im Gleichschritt bzw. im Falle von B2B/Tech nur noch mit {fp(float(pb_last.capex_yoy))} YoY; die CapEx-Intensität von B2B/Tech sinkt 2025 erstmals leicht ({fp(float(pb_last.capex_intensity))} nach {fp(float(pb_prev.capex_intensity))}).")
    L.append("")
    L.append("### 3.3 Was die Aggregate treibt")
    L.append("")
    L.append("Die aggregierten CapEx-Summen werden von wenigen großen Investoren getrieben. Im 3J-Fenster 2022–2025 steigen z. B. die absoluten CapEx-Ausgaben bei BIP (Utilities), LUMN (Communication), EQPT (Industrials) und mehreren Energie-/Versorgerwerten stark; zugleich kürzen andere Titel wie TDS, RIG oder CALY deutlich. Der Median zeigt deshalb ein anderes Bild als die Summe. Für die Frage 'investiert die Breite des Russell 2000?' ist der Median die robustere Kennzahl; für die Frage 'wie viel zusätzliches B2B-Umsatzpotenzial entsteht' zählt die Summe.")
    L.append("")
    L.append("## 4. Einordnung")
    L.append("")
    L.append(f"- **Die Finanzmittel-Probe bestätigt ein hohes Anspruchsniveau:** {fp(w10)} (10J) bzw. {fp(w5)} (5J) B2B/Tech-Implied stehen {fp(float(bea10.min()))}–{fp(float(bea10.max()))} (10J) bzw. {fp(float(bea5.min()))}–{fp(float(bea5.max()))} (5J) gesamtwirtschaftlichen Finanzmitteln gegenüber. Das ist kein Beweis für ein falsches Preisniveau, aber der Markt preist ein Wachstum ein, das die aggregierten Unternehmensgewinne und Investitionen derzeit nicht liefern.")
    L.append(f"- **S&P-500-Ist bestätigt den aktuellen CapEx-Schub, nicht die Dauerhaftigkeit:** +{f1(float(sp_agg[(sp_agg.group=='B2B / Tech') & (sp_agg.metric=='CapEx + R&D')].cagr.iloc[0])*100)} % CapEx+R&D p.a. über vier Jahre sind historisch außergewöhnlich und liegen über der 10J-Hürde von {f1(w10*100)} %, aber klar unter der 5J-Hürde von {f1(w5*100)} %. Ein 4-Jahres-Fenster im Nach-Covid-CapEx-Boom ist kein belastbarer Nachweis für 10 Jahre.")
    it1 = rrow("Information Technology", 1)
    L.append(f"- **Russell 2000 liefert ein Frühwarnsignal:** Kleine Unternehmen haben 2023–2024 stark investiert, 2025 aber gebremst (B2B/Tech CapEx {fp(float(rb1.capex_cagr))} YoY vs. Umsatz {fp(float(rb1.revenue_cagr))}; IT sogar {fp(float(it1.capex_cagr))} vs. Umsatz {fp(float(it1.revenue_cagr))}). Wenn der Russell 2000 ein Vorlaufindikator für B2B-Nachfrage ist, spricht das für eine Normalisierung des CapEx-Zyklus und gegen eine Beschleunigung auf 38 %.")
    L.append(f"- **Aber:** Der Median der Russell-2000-B2B/Tech-Firmen erhöht CapEx im letzten Jahr noch ({fp(float(rb1.median_capex_cagr))} vs. Umsatz {fp(float(rb1.median_revenue_cagr))}), und die Aggregate sind stark von einzelnen großen Investoren abhängig. Der Befund ist deshalb 'Abkühlung auf hohem Niveau mit breiter werdender Schere', nicht 'Investitionsstopp'.")
    L.append("- **Datenqualität:** Survivorship Bias (heutige IWM-Holdings), heterogene Geschäftsjahre, Brutto-CapEx inkl. M&A/Immobilien je nach Gesellschaft, yfinance-Lücken und zum Teil negative/verzerrte Werte bei Mikro-Caps. Die Russell-Ergebnisse sind eine Stichprobe mit {:.1f} % IWM-Gewicht, nicht der vollständige Index.".format(w_ok))
    L.append("")
    L.append("## 5. Dateien")
    L.append("")
    L.append("- `b2b_russell2000_analysis.xlsx`: Übersicht, B2B-vs-Finanzmittel, BEA, S&P-CapEx/R&D, Russell-Summary, Panel, Firmendaten, Methodik")
    L.append("- `b2b_financial_resources.png`: B2B-Implied vs. BEA-Finanzmittel und tatsächliches Wachstum")
    L.append("- `russell2000_capex.png`: CapEx-Index, CapEx-vs-Umsatz-Wachstum, CapEx-Intensität")
    L.append("- `b2b_financial_resources.csv`, `b2b_bea_benchmarks.csv`, `sp500_capex_rd_summary.csv`, `russell2000_capex_company.csv`, `russell2000_capex_summary.csv`, `russell2000_capex_years.csv`")
    L.append("- Skripte: `build_b2b_russell2000_analysis.py`, `prepare_russell2000.py`, `fetch_russell2000_financials.py`")
    L.append("")
    OUT_MD.write_text("\n".join(L), encoding="utf-8")
    print("Wrote", OUT_MD)


def main():
    print("Lade S&P-500-Zusatzdaten (CapEx/R&D/Umsatz TTM) ...")
    sp_extra = load_sp500_extra()
    bea, _ = build_bea_benchmarks()
    sp = pd.read_csv(SP_COMPANY)
    macro = pd.read_csv(ROOT / "sp500_macro_metrics.csv") if (ROOT / "sp500_macro_metrics.csv").exists() else None
    sp_agg, sp_int = build_sp500_aggregate(sp_extra, sp)
    print("Lade Russell-2000-Jahresabschlüsse ...")
    r_co = load_russell_company_metrics()
    r_sum = summarize_russell(r_co)
    _, r_years = build_russell_years(r_co)
    bench = make_bench_table(bea, sp_agg, r_sum, sp, macro)

    bea.to_csv(OUT_BEA, index=False, encoding="utf-8-sig")
    bench.to_csv(OUT_BENCH, index=False, encoding="utf-8-sig")
    sp_agg.to_csv(OUT_SP_AGG, index=False, encoding="utf-8-sig")
    r_co.to_csv(OUT_R_CO, index=False, encoding="utf-8-sig")
    r_sum.to_csv(OUT_R_SUM, index=False, encoding="utf-8-sig")
    r_years.to_csv(OUT_R_YEARS, index=False, encoding="utf-8-sig")
    write_workbook(bea, sp_agg, sp_int, r_co, r_sum, r_years, bench)
    make_chart_bench(bea, sp_agg, r_sum, sp, macro, bench)
    make_chart_russell(r_years, r_sum)
    write_markdown(bea, sp_agg, sp_int, r_co, r_sum, r_years, sp)

    print("\nBEA Benchmarks (10J / 5J):")
    print(bea[["metric", "cagr_10y", "cagr_5y"]].to_string(index=False, formatters={"cagr_10y": "{:.2%}".format, "cagr_5y": "{:.2%}".format}))
    print("\nS&P 500 Aggregate (~4J):")
    print(sp_agg[sp_agg.metric.isin(["Umsatz", "CapEx", "R&D", "CapEx + R&D"])][["group", "metric", "n", "mean_years", "cagr"]].to_string(index=False, formatters={"mean_years": "{:.2f}".format, "cagr": "{:.2%}".format}))
    print("\nRussell 2000 Summary (3J):")
    cols = ["group", "horizon_years", "n", "revenue_cagr", "capex_cagr", "delta_pp", "capex_intensity_latest", "capex_intensity_base", "intensity_change_pp", "share_capex_gt_revenue_pct", "share_capex_cut_pct"]
    print(r_sum[r_sum.horizon_years == 3][cols].to_string(index=False, formatters={
        "revenue_cagr": "{:.2%}".format, "capex_cagr": "{:.2%}".format, "delta_pp": "{:+.1f}".format,
        "capex_intensity_latest": "{:.2%}".format, "capex_intensity_base": "{:.2%}".format,
        "intensity_change_pp": "{:+.1f}".format, "share_capex_gt_revenue_pct": "{:.1f}".format, "share_capex_cut_pct": "{:.1f}".format}))
    print("\nRussell 2000 Summary (1J):")
    print(r_sum[r_sum.horizon_years == 1][cols].to_string(index=False, formatters={
        "revenue_cagr": "{:.2%}".format, "capex_cagr": "{:.2%}".format, "delta_pp": "{:+.1f}".format,
        "capex_intensity_latest": "{:.2%}".format, "capex_intensity_base": "{:.2%}".format,
        "intensity_change_pp": "{:+.1f}".format, "share_capex_gt_revenue_pct": "{:.1f}".format, "share_capex_cut_pct": "{:.1f}".format}))
    print("\nRussell 2000 balanciertes Panel 2022-2025:")
    print(r_years.to_string(index=False, formatters={"revenue_yoy": "{:.2%}".format, "capex_yoy": "{:.2%}".format, "capex_intensity": "{:.2%}".format, "delta_yoy_pp": "{:+.1f}".format}))
    print("\nWrote:", OUT_BEA, OUT_BENCH, OUT_SP_AGG, OUT_R_CO, OUT_R_SUM, OUT_R_YEARS, OUT_XLSX, OUT_PNG1, OUT_PNG2)


if __name__ == "__main__":
    main()
