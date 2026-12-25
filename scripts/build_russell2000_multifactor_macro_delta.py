#!/usr/bin/env python3
"""Russell 2000 Multi-Faktor-Makro-Prognose und kalibriertes Delta (T41).

Spiegelt das S&P-500-Modul (build_sp500_multifactor_macro_delta.py):
- Konsistenter Reverse-DCF-Snapshot fuer das gesamte Russell-2000-Universum
  (alle 1.957 Perplexity-Workbooks) mit FCFF/EV (Target-Margin-Fallback) bzw.
  FCFE/Ke fuer Financials/Real Estate.
- Segment-zu-Makro-Klassifikation der SEGMENTS-Sheets (KI, Cache) mit
  GICS-Fallback fuer Unternehmen ohne nutzbare Segmente.
- Gepoolte Fixed-Effects-Betas (cluster-robuste SE nach Unternehmen,
  trim_abs_50, 2016Q3-2026Q3) fuer:
  * PCE (GICS Consumer Discretionary + Staples)
  * B2B Tech/IP (w_b2b_tech >= 0.50) vs. BEA IP Products
  * Industrials/GFCF (w_industrials_gfcf >= 0.50) vs. BEA Nonresidential
- Alpha-Kalibrierung je Unternehmen, Szenarien 3/5/7 % (Hauptszenario 5 %),
  Delta = Implied - Prognose, Top-10-Attribution und Gruppen-/Sektorauswertung.

Outputs:
- data/manifests/russell2000_segment_macro_weights.csv
- data/manifests/russell2000_segment_macro_detail.csv
- data/manifests/russell2000_segment_macro_api_cache.json
- results/russell2000/russell2000_multifactor_macro_betas.csv
- results/russell2000/russell2000_multifactor_macro_company.csv
- results/russell2000/russell2000_multifactor_macro_summary.csv
- results/russell2000/russell2000_multifactor_macro_attribution.csv
- results/russell2000/russell2000_multifactor_macro_overlap_check.csv
- results/russell2000/russell2000_multifactor_macro_report.json
- docs/russell2000_multifactor_macro_delta.md (separat erstellt)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_sp500_hybrid_index_reverse_dcf as hy  # noqa: E402
import classify_segments_macro as csm  # noqa: E402

MODEL_LABEL = "Multi-Faktor-Makro (PCE + B2B IP + GFCF)"
START = pd.Period("2016Q3", freq="Q")
END = pd.Period("2026Q3", freq="Q")
TRIM_ABS = 0.50
MIN_OBS = 8
SCENARIOS = [0.03, 0.05, 0.07]
MAIN_SCENARIO = 0.05

# Diskontierungsannahmen wie im Russell-Consumer-Modul (Proxy, Beta = 1).
RF = 0.04859
ERP = 0.05
BETA = 1.0
KD_SPREAD = 0.015
TAX = 0.21
TG = hy.TG

CONSUMER_SECTORS = ["Consumer Discretionary", "Consumer Staples"]
B2B_GICS_SECTORS = ["Information Technology", "Communication Services"]
IND_GICS_SECTORS = ["Industrials", "Energy", "Materials"]
WEIGHT_COLS = ["w_consumer_pce", "w_b2b_tech", "w_industrials_gfcf", "w_other"]
WEIGHT_LABELS = {
    "w_consumer_pce": "Consumer PCE",
    "w_b2b_tech": "B2B Tech/IP",
    "w_industrials_gfcf": "Industrials/GFCF",
    "w_other": "Other (Fin/RE/Util/HC)",
}
SECTOR_NORMALIZE = {
    "Communication": "Communication Services",
}

CONS = ROOT / "data" / "constituents" / "russell2000_constituents.csv"
IN_DIR = ROOT / "data" / "russell2000" / "pplx_financials_long"
PANEL_PATH = ROOT / "data" / "russell2000" / "history_ttm_panel_long.pkl"
DRIVERS_CONS = ROOT / "data" / "russell2000" / "consumer_ttm_drivers.csv"
DRIVERS_B2B = ROOT / "data" / "russell2000" / "b2b_ttm_drivers.csv"
MACRO_DRIVERS = ROOT / "results" / "multifactor_macro" / "macro_drivers_quarterly.csv"
SP500_BETAS = ROOT / "results" / "multifactor_macro" / "multifactor_macro_betas.csv"
OLD_CONS = ROOT / "results" / "russell2000" / "russell2000_consumer_reverse_dcf.csv"
OLD_B2B = ROOT / "archive" / "legacy_b2b_russell" / "russell2000_b2b_valuation.csv"

OUT_DIR = ROOT / "results" / "russell2000"
MANIFEST_DIR = ROOT / "data" / "manifests"
WEIGHTS_OUT = MANIFEST_DIR / "russell2000_segment_macro_weights.csv"
DETAIL_OUT = MANIFEST_DIR / "russell2000_segment_macro_detail.csv"
CACHE_PATH = MANIFEST_DIR / "russell2000_segment_macro_api_cache.json"

OUT_BETAS = OUT_DIR / "russell2000_multifactor_macro_betas.csv"
OUT_COMPANY = OUT_DIR / "russell2000_multifactor_macro_company.csv"
OUT_SUMMARY = OUT_DIR / "russell2000_multifactor_macro_summary.csv"
OUT_ATTRIBUTION = OUT_DIR / "russell2000_multifactor_macro_attribution.csv"
OUT_OVERLAP = OUT_DIR / "russell2000_multifactor_macro_overlap_check.csv"
OUT_REPORT = OUT_DIR / "russell2000_multifactor_macro_report.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_num(v) -> float:
    if isinstance(v, bool) or v is None:
        return np.nan
    if isinstance(v, (int, float, np.integer, np.floating)):
        try:
            f = float(v)
            return f if np.isfinite(f) else np.nan
        except Exception:
            return np.nan
    s = str(v).strip().replace(",", "").replace("$", "")
    if s in ("", "-", "—", "–", "N/A", "NA", "n/a", "nan", "None"):
        return np.nan
    if s.startswith("(") and s.endswith(")"):
        s = "-" + s[1:-1]
    try:
        f = float(s)
        return f if np.isfinite(f) else np.nan
    except Exception:
        return np.nan


def normalize_sector(sector: str) -> str:
    s = "" if sector is None or (isinstance(sector, float) and np.isnan(sector)) else str(sector).strip()
    return SECTOR_NORMALIZE.get(s, s)


def first_existing(paths):
    for p in paths:
        if p.exists():
            return p
    raise FileNotFoundError(f"Nicht gefunden: {[str(p) for p in paths]}")


def load_api_key() -> str:
    for k in ("OPENROUTER_API_KEY", "OR_KEY"):
        v = os.environ.get(k)
        if v and v.strip():
            return v.strip()
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() in ("OR_KEY", "OPENROUTER_API_KEY") and v.strip():
                return v.strip().strip('"').strip("'")
    raise RuntimeError("Kein API-Key: OPENROUTER_API_KEY oder OR_KEY in .env setzen (nicht ins Repo speichern).")


def parse_date_header(x):
    if x is None:
        return None
    if isinstance(x, (pd.Timestamp,)) or hasattr(x, "year"):
        try:
            dt = pd.Timestamp(x)
            return dt.normalize() if dt.year >= 1990 else None
        except Exception:
            return None
    s = str(x).strip()
    if not s:
        return None
    dt = pd.to_datetime(s, format="%m/%d/%Y", errors="coerce")
    if pd.isna(dt):
        dt = pd.to_datetime(s, errors="coerce")
    if pd.isna(dt) or dt.year < 1990:
        return None
    return dt.normalize()


# ---------------------------------------------------------------------------
# KEY_STATS extraction + valuation snapshot
# ---------------------------------------------------------------------------

KSTAT_LABELS = {
    "Market Cap": "market_cap_usd_m",
    "- Cash": "cash_usd_m",
    "+ Debt": "debt_usd_m",
    "Enterprise Value": "ev_reported_usd_m",
    "Revenue": "revenue_q",
    "Operating Cash Flow": "cfo_q",
    "CapEx": "capex_q",
    "Free Cash Flow": "fcf_q",
}


def parse_key_stats(rows) -> dict:
    out = {}
    if not rows:
        return out
    hdr = rows[0]
    date_cols = []
    for j, x in enumerate(hdr[1:], start=1):
        dt = parse_date_header(x)
        if dt is not None:
            date_cols.append((j, dt))
    date_cols.sort(key=lambda t: t[1])
    if not date_cols:
        return out
    arrs = {}
    for r in rows[1:]:
        if not r:
            continue
        lab = " ".join(str(r[0]).split()) if r[0] is not None else ""
        lab = lab.replace("\u00a0", " ").strip()
        if lab in KSTAT_LABELS:
            key = KSTAT_LABELS[lab]
            arrs[key] = np.array(
                [parse_num(r[j]) if j < len(r) else np.nan for j, _ in date_cols], dtype=float
            )

    def latest(arr) -> float:
        if arr is None:
            return np.nan
        fin = arr[np.isfinite(arr)]
        return float(fin[-1]) if len(fin) else np.nan

    def ttm(arr) -> float:
        if arr is None or len(arr) < 4:
            return np.nan
        fin = arr[np.isfinite(arr)]
        if len(fin) < 4:
            return np.nan
        return float(np.sum(fin[-4:]))

    rev_ttm = ttm(arrs.get("revenue_q"))
    # Free Cash Flow bevorzugt aus CFO + CapEx (CapEx ist negativ gebucht).
    fcf_ttm = np.nan
    cfo, capex = arrs.get("cfo_q"), arrs.get("capex_q")
    if cfo is not None and capex is not None:
        mask = np.isfinite(cfo) & np.isfinite(capex)
        if mask.sum() >= 4:
            fcf_ttm = float(np.sum((cfo + capex)[mask][-4:]))
    if not np.isfinite(fcf_ttm):
        fcf_ttm = ttm(arrs.get("fcf_q"))
    margin_kstats = (fcf_ttm / rev_ttm) if (np.isfinite(fcf_ttm) and np.isfinite(rev_ttm) and rev_ttm > 0) else np.nan
    if np.isfinite(margin_kstats):
        margin_kstats = float(np.clip(margin_kstats, -0.5, 0.5))
    latest_date = date_cols[-1][1].strftime("%Y-%m-%d")
    return {
        "latest_kstats_date": latest_date,
        "market_cap_usd_m": latest(arrs.get("market_cap_usd_m")),
        "cash_usd_m": latest(arrs.get("cash_usd_m")),
        "debt_usd_m": latest(arrs.get("debt_usd_m")),
        "ev_reported_usd_m": latest(arrs.get("ev_reported_usd_m")),
        "revenue_ttm_kstats_usd_m": rev_ttm,
        "fcff_margin_kstats": margin_kstats,
    }


def extract_one(task):
    """Worker: KEY_STATS + (falls vorhanden) SEGMENTS eines Workbooks lesen."""
    ticker, path = task
    res = {"ticker": ticker, "has_workbook": path is not None, "kstats": {},
           "segments": None, "error": ""}
    if path is None:
        res["segments"] = {"status": "fallback", "reason": "no_workbook", "segments": []}
        return res
    try:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            if "KEY_STATS" in wb.sheetnames:
                rows = list(wb["KEY_STATS"].iter_rows(values_only=True))
                res["kstats"] = parse_key_stats(rows)
            if "SEGMENTS" in wb.sheetnames:
                seg_rows = [tuple(r) for r in wb["SEGMENTS"].iter_rows(values_only=True)]
                inc_rows = []
                if "INCOME_STATEMENT" in wb.sheetnames:
                    inc_rows = [tuple(r) for r in wb["INCOME_STATEMENT"].iter_rows(values_only=True)]
                total_rev = csm.total_revenue_ttm_from_income(inc_rows) if inc_rows else np.nan
                res["segments"] = csm.extract_segments_from_rows(
                    seg_rows, ticker, total_revenue_ttm=total_rev
                )
            else:
                res["segments"] = {"status": "fallback", "reason": "no_segments_sheet", "segments": []}
        finally:
            wb.close()
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {exc}"
        if res["segments"] is None:
            res["segments"] = {"status": "fallback", "reason": "workbook_error", "segments": []}
    return res


def find_workbooks(cons: pd.DataFrame) -> dict:
    files = sorted(IN_DIR.glob("*_QUARTER_*_FROM_PERPLEXITY.xlsx"))
    by_prefix = {}
    for f in files:
        prefix = f.name.split("_QUARTER_")[0]
        by_prefix[prefix] = f
    out = {}
    for t in cons["ticker"].astype(str):
        p = by_prefix.get(t) or by_prefix.get(t.replace("-", "."))
        out[t] = str(p) if p is not None else None
    return out


def read_all_workbooks(cons: pd.DataFrame, workers: int) -> dict:
    files = find_workbooks(cons)
    tasks = [(str(t), files.get(str(t))) for t in cons["ticker"]]
    # Expliziter fork-Kontext: funktioniert auch, wenn das Modul aus einem
    # Testrunner/Interpreter ohne importierbares __main__ geladen wird.
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=max(1, workers), mp_context=ctx) as ex:
        results = list(ex.map(extract_one, tasks, chunksize=8))
    return {r["ticker"]: r for r in results}


def _solve_growth(f5, f10):
    g5, s5 = hy.robust_solve(f5, -0.5, 1.0)
    g10, s10 = hy.robust_solve(f10, -0.5, 1.0)
    return float(g5), float(g10), str(s5), str(s10)


def solve_company(row, tm_ff, tm_ff_overall, tm_fcfe, tm_fcfe_overall):
    """Solve implied 5Y/10Y growth for one company row (dict)."""
    gics = row["gics_sector"]
    rev = row["rev_ttm_usd_m"]
    mcap = row["market_cap_usd_m"]
    ev = row["ev_usd_m"]
    ke = row["ke"]
    wacc = row["wacc"]
    is_fin = gics in ("Financials", "Real Estate")
    tm_f = tm_fcfe.get(gics, tm_fcfe_overall)
    tm_i = tm_ff.get(gics, tm_ff_overall)

    base_out = {
        "implied_5y": np.nan, "implied_10y": np.nan,
        "solve_status_5y": "", "solve_status_10y": "",
        "model": "", "model_note": "", "target_margin_used": np.nan,
    }
    if not (np.isfinite(rev) and rev > 0):
        return {**base_out, "solve_status_5y": "NO_INPUT", "solve_status_10y": "NO_INPUT"}

    # Financials / Real Estate: FCFE/Ke gegen Marktkapitalisierung.
    if is_fin and np.isfinite(ke) and ke > TG and np.isfinite(mcap) and mcap > 0:
        m0 = row["fcfe_margin"]
        if np.isfinite(m0) and m0 > 0:
            base = rev * m0
            f5 = lambda x: base * hy.pv_factor(x, ke, 5, TG) - mcap
            f10 = lambda x: base * hy.pv_factor(x, ke, 10, TG) - mcap
            g5, g10, s5, s10 = _solve_growth(f5, f10)
            return {**base_out, "implied_5y": g5, "implied_10y": g10,
                    "solve_status_5y": s5, "solve_status_10y": s10,
                    "model": "FCFE/Ke (Financials/RE)", "target_margin_used": np.nan,
                    "model_note": f"FCFE-Marge {m0:.2%}, Ke {ke:.2%}"}
        if np.isfinite(tm_f) and tm_f > 0:
            m0v = m0 if np.isfinite(m0) else 0.0
            f5 = lambda x: hy.target_margin_pv(x, rev, m0v, tm_f, ke, 5, TG) - mcap
            f10 = lambda x: hy.target_margin_pv(x, rev, m0v, tm_f, ke, 10, TG) - mcap
            g5, g10, s5, s10 = _solve_growth(f5, f10)
            return {**base_out, "implied_5y": g5, "implied_10y": g10,
                    "solve_status_5y": s5, "solve_status_10y": s10,
                    "model": "Target-Margin FCFE/Ke (Financials/RE)",
                    "target_margin_used": float(tm_f),
                    "model_note": f"FCFE-Marge {m0v:.2%} -> Zielmarge {tm_f:.2%}, Ke {ke:.2%}"}
        # Fallback: falls EV und FCFF-Marge vorhanden, unten weiter versuchen.

    if not (np.isfinite(ev) and ev > 0):
        return {**base_out, "solve_status_5y": "NO_EV", "solve_status_10y": "NO_EV"}
    if not (np.isfinite(wacc) and wacc > TG):
        return {**base_out, "solve_status_5y": "NO_WACC", "solve_status_10y": "NO_WACC"}
    m0 = row["fcff_margin"]
    if np.isfinite(m0) and m0 > 0:
        base = rev * m0
        f5 = lambda x: base * hy.pv_factor(x, wacc, 5, TG) - ev
        f10 = lambda x: base * hy.pv_factor(x, wacc, 10, TG) - ev
        g5, g10, s5, s10 = _solve_growth(f5, f10)
        return {**base_out, "implied_5y": g5, "implied_10y": g10,
                "solve_status_5y": s5, "solve_status_10y": s10,
                "model": "FCF/EV (CFO-CapEx)", "target_margin_used": np.nan,
                "model_note": f"FCFF-Marge {m0:.2%}, WACC {wacc:.2%}"}
    if np.isfinite(tm_i) and tm_i > 0:
        m0v = m0 if np.isfinite(m0) else 0.0
        f5 = lambda x: hy.target_margin_pv(x, rev, m0v, tm_i, wacc, 5, TG) - ev
        f10 = lambda x: hy.target_margin_pv(x, rev, m0v, tm_i, wacc, 10, TG) - ev
        g5, g10, s5, s10 = _solve_growth(f5, f10)
        return {**base_out, "implied_5y": g5, "implied_10y": g10,
                "solve_status_5y": s5, "solve_status_10y": s10,
                "model": "Target-Margin FCF/EV (CFO-CapEx)",
                "target_margin_used": float(tm_i),
                "model_note": f"FCFF-Marge {m0v:.2%} -> Zielmarge {tm_i:.2%}, WACC {wacc:.2%}"}
    return {**base_out, "solve_status_5y": "NO_TARGET", "solve_status_10y": "NO_TARGET"}


def build_valuation(cons: pd.DataFrame, extracted: dict) -> pd.DataFrame:
    ks_rows = []
    for r in extracted.values():
        d = {"ticker": r["ticker"], "has_workbook": r.get("has_workbook", False),
             "extract_error": r.get("error", "")}
        for k, v in (r.get("kstats") or {}).items():
            d[f"k_{k}"] = v
        ks_rows.append(d)
    ks = pd.DataFrame(ks_rows)

    df = cons.copy()
    df["gics_sector"] = df["sector"].map(normalize_sector)
    df = df.merge(ks, on="ticker", how="left")

    # Letzter TTM-Panelstand je Ticker.
    panel = pd.read_pickle(PANEL_PATH).copy()
    panel["fiscal_date"] = pd.to_datetime(panel["fiscal_date"], errors="coerce")
    panel["avail_date"] = pd.to_datetime(panel["avail_date"], errors="coerce")
    panel = panel[panel["fiscal_date"].notna() & panel["rev_ttm_usd_m"].notna() &
                  (panel["rev_ttm_usd_m"] > 0)].copy()
    panel = panel.sort_values(["ticker", "fiscal_date"])
    latest = panel.groupby("ticker", as_index=False).tail(1).copy()
    latest = latest.rename(columns={
        "fiscal_date": "panel_fiscal_date",
        "avail_date": "panel_avail_date",
        "rev_ttm_usd_m": "panel_rev_ttm_usd_m",
        "fcff_margin": "panel_fcff_margin",
        "fcfe_margin": "panel_fcfe_margin",
        "payout_avg_usd_m": "payout_avg_usd_m",
        "net_debt_usd_m": "panel_net_debt_usd_m",
    })
    keep = ["ticker", "panel_fiscal_date", "panel_avail_date", "panel_rev_ttm_usd_m",
            "panel_fcff_margin", "panel_fcfe_margin", "payout_avg_usd_m", "panel_net_debt_usd_m"]
    df = df.merge(latest[keep], on="ticker", how="left")

    # TTM-Margen aus den Consumer-/B2B-Treibern (fuer die 732 Titel) bevorzugen wir,
    # um mit den bestehenden Consumer-/B2B-Snapshots konsistent zu bleiben.
    drv_frames = []
    for p in (DRIVERS_CONS, DRIVERS_B2B):
        if p.exists():
            d = pd.read_csv(p)
            if "ticker" in d.columns and "fcf_cfo_margin_last" in d.columns:
                drv_frames.append(d[["ticker", "fcf_cfo_margin_last"]])
    if drv_frames:
        drv = pd.concat(drv_frames, ignore_index=True).drop_duplicates("ticker")
        drv["fcff_margin_driver"] = pd.to_numeric(drv["fcf_cfo_margin_last"], errors="coerce").clip(-0.5, 0.5)
        df = df.merge(drv[["ticker", "fcff_margin_driver"]], on="ticker", how="left")
    else:
        df["fcff_margin_driver"] = np.nan

    df["in_panel"] = df["panel_rev_ttm_usd_m"].notna()
    df["fiscal_date"] = df["panel_fiscal_date"]
    df["rev_ttm_usd_m"] = df["panel_rev_ttm_usd_m"]
    df["valuation_source"] = np.where(df["in_panel"], "ttm_panel", "none")
    missing_panel = ~df["in_panel"]
    use_ks = missing_panel & df.get("k_revenue_ttm_kstats_usd_m", pd.Series(np.nan, index=df.index)).notna()
    df.loc[use_ks, "rev_ttm_usd_m"] = df.loc[use_ks, "k_revenue_ttm_kstats_usd_m"]
    df.loc[use_ks, "valuation_source"] = "key_stats_ttm"
    kdate = pd.to_datetime(df.get("k_latest_kstats_date"), errors="coerce")
    df.loc[missing_panel & kdate.notna(), "fiscal_date"] = kdate[missing_panel & kdate.notna()]

    df["fcff_margin"] = df["fcff_margin_driver"].where(
        df["fcff_margin_driver"].notna(), df["panel_fcff_margin"]
    )
    if "k_fcff_margin_kstats" in df.columns:
        df["fcff_margin"] = df["fcff_margin"].where(df["fcff_margin"].notna(), df["k_fcff_margin_kstats"])
    df["fcff_margin"] = pd.to_numeric(df["fcff_margin"], errors="coerce").clip(-0.5, 0.5)
    df["fcfe_margin"] = pd.to_numeric(df["panel_fcfe_margin"], errors="coerce").clip(-0.5, 0.5)

    df["market_cap_usd_m"] = df.get("k_market_cap_usd_m", np.nan)
    df["cash_usd_m"] = df.get("k_cash_usd_m", np.nan)
    df["debt_usd_m"] = df.get("k_debt_usd_m", np.nan)
    df["net_debt_calc"] = df["debt_usd_m"] - df["cash_usd_m"]
    df["net_debt_usd_m"] = df["net_debt_calc"].where(df["net_debt_calc"].notna(), df["panel_net_debt_usd_m"])
    df["ev_usd_m"] = df["market_cap_usd_m"] + df["net_debt_usd_m"]
    ev_rep = df.get("k_ev_reported_usd_m", pd.Series(np.nan, index=df.index))
    df["ev_usd_m"] = df["ev_usd_m"].where(df["ev_usd_m"].notna() & (df["ev_usd_m"] > 0), ev_rep)

    df["ke"] = RF + BETA * ERP
    df["kd"] = RF + KD_SPREAD
    debt_for_w = df["debt_usd_m"].where(df["debt_usd_m"].notna() & (df["debt_usd_m"] >= 0), np.maximum(df["net_debt_usd_m"], 0))
    debt_for_w = debt_for_w.fillna(0.0).clip(lower=0.0)
    total_cap = df["market_cap_usd_m"] + debt_for_w
    df["e_weight"] = np.where(total_cap > 0, df["market_cap_usd_m"] / total_cap, np.nan)
    df["d_weight"] = np.where(total_cap > 0, debt_for_w / total_cap, np.nan)
    df["wacc"] = df["e_weight"] * df["ke"] + df["d_weight"] * df["kd"] * (1.0 - TAX)

    pos_ff = df[df["fcff_margin"] > 0]
    tm_ff = pos_ff.groupby("gics_sector")["fcff_margin"].mean().to_dict()
    tm_ff_overall = float(pos_ff["fcff_margin"].mean()) if len(pos_ff) else np.nan
    pos_fcfe = df[df["fcfe_margin"] > 0]
    tm_fcfe = pos_fcfe.groupby("gics_sector")["fcfe_margin"].mean().to_dict()
    tm_fcfe_overall = float(pos_fcfe["fcfe_margin"].mean()) if len(pos_fcfe) else np.nan

    solved_cols = []
    for rec in df.to_dict("records"):
        res = solve_company(rec, tm_ff, tm_ff_overall, tm_fcfe, tm_fcfe_overall)
        solved_cols.append(res)
    sol = pd.DataFrame(solved_cols)
    for c in sol.columns:
        df[c] = sol[c].values
    df["status"] = np.where(
        pd.to_numeric(df["implied_5y"], errors="coerce").notna() &
        pd.to_numeric(df["implied_10y"], errors="coerce").notna(), "OK", "NO_SOLUTION"
    )
    return df


# ---------------------------------------------------------------------------
# Segment classification (AI + cache) and GICS fallback
# ---------------------------------------------------------------------------

WEIGHT_COLS_CSM = csm.WEIGHT_COLS


def gics_weights(sector: str) -> dict:
    return csm.exact_weights(csm.gics_vector(sector))


def build_segment_outputs(cons: pd.DataFrame, extracted: dict, cache: dict, args) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rows = []
    for r in cons.itertuples(index=False):
        ticker = str(r.ticker)
        gics_sector = normalize_sector(r.sector)
        ex = extracted.get(ticker, {})
        parsed = ex.get("segments") or {"status": "fallback", "reason": "no_segments_sheet", "segments": []}
        rows.append({
            "ticker": ticker, "company_name": r.name, "gics_sector": gics_sector,
            "site_sector": r.sector, "name": r.name, "sector": r.sector,
            "weight_pct": float(r.weight_pct), "parsed": parsed,
        })

    detail_rows = []
    company_rows = []
    api_failed_tickers = []

    for x in rows:
        ticker = x["ticker"]
        sector = x["gics_sector"]
        parsed = x["parsed"]
        if parsed.get("status") == "segments" and parsed.get("segments"):
            segs = parsed["segments"]
            ready = True
            for s in segs:
                payload = csm.make_payload(
                    ticker, x["company_name"], sector, "",
                    s["segment_name"], s["ttm_revenue_usd_m"], s["weight_in_company"],
                )
                ck = csm.payload_cache_key(payload)
                s["cache_key"] = ck
                if ck not in cache:
                    ready = False
            if ready:
                comp_w = {c: 0.0 for c in WEIGHT_COLS_CSM}
                conf_sum = 0.0
                geo_share = 0.0
                for s in segs:
                    entry = cache[s["cache_key"]]
                    probs = entry.get("probabilities") or entry.get("probs") or {}
                    wmap, p_geo = csm.map_probs_to_weights(probs, sector)
                    wgt = float(s["weight_in_company"])
                    for c in WEIGHT_COLS_CSM:
                        comp_w[c] += wgt * float(wmap.get(c, 0.0))
                    conf_sum += wgt * float(entry.get("confidence", 0.0))
                    geo_share += wgt * float(p_geo)
                    usage = entry.get("usage") or {}
                    detail_rows.append({
                        "ticker": ticker, "company_name": x["company_name"],
                        "gics_sector": sector, "gics_sub_industry": "",
                        "segment_order": s.get("segment_order", 0),
                        "segment_name": s["segment_name"],
                        "section_header": parsed.get("section", ""),
                        "ttm_revenue_usd_m": s["ttm_revenue_usd_m"],
                        "ttm_quarters": s.get("ttm_quarters", 0),
                        "latest_quarter": s.get("latest_quarter", ""),
                        "weight_in_company": wgt,
                        "source": "segments_api",
                        "api_choice": entry.get("choice", ""),
                        "confidence": float(entry.get("confidence", 0.0)),
                        "p_consumer_pce": probs.get("CONSUMER_PCE", np.nan),
                        "p_b2b_tech_ip": probs.get("B2B_TECH_IP", np.nan),
                        "p_industrials_gfcf": probs.get("INDUSTRIALS_GFCF", np.nan),
                        "p_financials_re_util_hc": probs.get("FINANCIALS_RE_UTIL_HC", np.nan),
                        "p_geographic_or_generic": probs.get("GEOGRAPHIC_OR_GENERIC", np.nan),
                        "mapped_consumer_pce": wmap["w_consumer_pce"],
                        "mapped_b2b_tech": wmap["w_b2b_tech"],
                        "mapped_industrials_gfcf": wmap["w_industrials_gfcf"],
                        "mapped_other": wmap["w_other"],
                        "model": entry.get("model", csm.MODEL),
                        "provider": entry.get("provider", ""),
                        "api_input_tokens": int(usage.get("input_tokens", 0) or 0),
                        "api_output_tokens": int(usage.get("output_tokens", 0) or 0),
                        "api_cost": float(usage.get("cost", 0.0) or 0.0),
                    })
                final_w = csm.exact_weights(comp_w)
                company_rows.append({
                    "ticker": ticker, "company_name": x["company_name"], "gics_sector": sector,
                    "method": "segments_api", "fallback_reason": "",
                    "n_segments": len(segs), "segment_section": parsed.get("section", ""),
                    "ttm_revenue_usd_m": parsed.get("ttm_revenue_usd_m", np.nan),
                    "total_revenue_ttm_usd_m": parsed.get("total_revenue_ttm", np.nan),
                    "segment_coverage": parsed.get("segment_coverage", np.nan),
                    "latest_quarter": parsed.get("latest_quarter", ""),
                    **final_w,
                    "weighted_confidence": float(conf_sum),
                    "gics_fallback_share": float(geo_share),
                    "model": csm.MODEL,
                })
                continue
            else:
                reason = "api_error"
                api_failed_tickers.append(ticker)
        else:
            reason = parsed.get("reason", "") or "no_valid_revenue_segments"

        fw = gics_weights(sector)
        detail_rows.append({
            "ticker": ticker, "company_name": x["company_name"], "gics_sector": sector,
            "gics_sub_industry": "", "segment_order": 1,
            "segment_name": f"GICS_FALLBACK: {sector}", "section_header": "",
            "ttm_revenue_usd_m": np.nan, "ttm_quarters": 0, "latest_quarter": "",
            "weight_in_company": 1.0, "source": "gics_fallback", "api_choice": "",
            "confidence": 1.0,
            "p_consumer_pce": np.nan, "p_b2b_tech_ip": np.nan,
            "p_industrials_gfcf": np.nan, "p_financials_re_util_hc": np.nan,
            "p_geographic_or_generic": np.nan,
            "mapped_consumer_pce": fw["w_consumer_pce"],
            "mapped_b2b_tech": fw["w_b2b_tech"],
            "mapped_industrials_gfcf": fw["w_industrials_gfcf"],
            "mapped_other": fw["w_other"],
            "model": csm.MODEL, "provider": "",
            "api_input_tokens": 0, "api_output_tokens": 0, "api_cost": 0.0,
        })
        company_rows.append({
            "ticker": ticker, "company_name": x["company_name"], "gics_sector": sector,
            "method": "gics_fallback", "fallback_reason": reason,
            "n_segments": 0, "segment_section": "",
            "ttm_revenue_usd_m": np.nan,
            "total_revenue_ttm_usd_m": np.nan, "segment_coverage": np.nan,
            "latest_quarter": "",
            **fw,
            "weighted_confidence": 1.0, "gics_fallback_share": 1.0,
            "model": csm.MODEL,
        })

    comp_df = pd.DataFrame(company_rows).sort_values("ticker").reset_index(drop=True)
    detail_df = pd.DataFrame(detail_rows).sort_values(["ticker", "segment_order"]).reset_index(drop=True)
    comp_df["weight_sum_check"] = comp_df[WEIGHT_COLS_CSM].sum(axis=1).round(6)
    if not ((comp_df["weight_sum_check"] - 1.0).abs() < 1e-6).all():
        raise ValueError("Segmentgewichte summieren nicht zu 1")
    comp_df = comp_df.drop(columns=["weight_sum_check"])
    meta = {"api_failed_tickers": api_failed_tickers}
    return comp_df, detail_df, meta


# ---------------------------------------------------------------------------
# Revenue panel + pooled FE betas
# ---------------------------------------------------------------------------

def nearest_quarter(date) -> pd.Period:
    d = pd.Timestamp(date)
    best = None
    best_days = None
    for y in (d.year - 1, d.year, d.year + 1):
        for month, day, q in ((3, 31, 1), (6, 30, 2), (9, 30, 3), (12, 31, 4)):
            end = pd.Timestamp(year=y, month=month, day=day)
            days = abs((d - end).days)
            if best_days is None or days < best_days:
                best_days = days
                best = pd.Period(year=y, quarter=q, freq="Q")
    return best


def load_revenue_panel(panel_path: Path = PANEL_PATH) -> pd.DataFrame:
    panel = pd.read_pickle(panel_path)
    for col in ("ticker", "fiscal_date", "rev_ttm_usd_m"):
        if col not in panel.columns:
            raise ValueError(f"Spalte {col} fehlt in {panel_path}")
    panel = panel.copy()
    panel["fiscal_date"] = pd.to_datetime(panel["fiscal_date"], errors="coerce")
    panel["rev_ttm_usd_m"] = pd.to_numeric(panel["rev_ttm_usd_m"], errors="coerce")
    panel = panel[panel["fiscal_date"].notna() & (panel["rev_ttm_usd_m"] > 0)].copy()
    panel["quarter"] = panel["fiscal_date"].map(nearest_quarter)
    panel = panel.sort_values(["ticker", "fiscal_date"]).drop_duplicates(["ticker", "quarter"], keep="last")
    pivot = panel.pivot_table(index="quarter", columns="ticker", values="rev_ttm_usd_m", aggfunc="last").sort_index()
    yoy = (pivot / pivot.shift(4) - 1.0).loc[START:END]
    long = yoy.stack().rename("rev_yoy").reset_index()
    long = long[np.isfinite(long["rev_yoy"])].copy()
    long["quarter"] = long["quarter"].astype(str)
    long = long[np.abs(long["rev_yoy"]) <= TRIM_ABS].copy()
    return long


def pooled_fe(df: pd.DataFrame, xcol: str, ycol: str = "rev_yoy") -> dict:
    d = df[["ticker", ycol, xcol]].dropna().copy()
    n = len(d)
    firms = d["ticker"].nunique()
    out = {
        "n_obs": int(n), "n_firms": int(firms), "companies": int(firms),
        "beta_fe": np.nan, "se_cluster": np.nan, "t_stat": np.nan, "p_value": np.nan,
        "ci_low": np.nan, "ci_high": np.nan, "r2_within": np.nan,
        "mean_rev_yoy": np.nan, "mean_driver_yoy": np.nan,
        "median_company_beta": np.nan, "p10_company_beta": np.nan, "p90_company_beta": np.nan,
    }
    if n == 0:
        return out
    out["mean_rev_yoy"] = float(d[ycol].mean())
    out["mean_driver_yoy"] = float(d[xcol].mean())
    company_betas = []
    for _, g in d.groupby("ticker"):
        if len(g) >= MIN_OBS and g[xcol].std() > 1e-12:
            Xg = np.column_stack([np.ones(len(g)), g[xcol].to_numpy(float)])
            coef, *_ = np.linalg.lstsq(Xg, g[ycol].to_numpy(float), rcond=None)
            company_betas.append(float(coef[1]))
    if company_betas:
        out["median_company_beta"] = float(np.median(company_betas))
        out["p10_company_beta"] = float(np.percentile(company_betas, 10))
        out["p90_company_beta"] = float(np.percentile(company_betas, 90))

    if firms < 2 or d[xcol].std() <= 1e-12:
        if firms == 1 and len(d) >= 3:
            X = np.column_stack([np.ones(n), d[xcol].to_numpy(float)])
            coef, *_ = np.linalg.lstsq(X, d[ycol].to_numpy(float), rcond=None)
            out["beta_fe"] = float(coef[1])
        return out

    cat = pd.Categorical(d["ticker"])
    dummies = pd.get_dummies(cat, drop_first=True, dtype=float).to_numpy()
    X = np.column_stack([np.ones(n), dummies, d[xcol].to_numpy(float)])
    y = d[ycol].to_numpy(float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    beta = float(coef[-1])
    resid = y - X @ coef
    k = X.shape[1]

    dm = d.groupby("ticker")[[ycol, xcol]].transform("mean")
    yy = (d[ycol] - dm[ycol]).to_numpy(float)
    xx = (d[xcol] - dm[xcol]).to_numpy(float)
    within_resid = yy - beta * xx
    ss_tot_within = float(np.sum(yy ** 2))
    out["beta_fe"] = beta
    out["r2_within"] = float(1.0 - np.sum(within_resid ** 2) / ss_tot_within) if ss_tot_within > 0 else np.nan

    XtX_inv = np.linalg.pinv(X.T @ X)
    meat = np.zeros((k, k))
    for _, idx in d.groupby("ticker").groups.items():
        ii = d.index.get_indexer(idx)
        Xg = X[ii]
        eg = resid[ii]
        score = Xg.T @ eg
        meat += np.outer(score, score)
    factor = (firms / (firms - 1)) * ((n - 1) / max(n - k, 1))
    V = XtX_inv @ meat @ XtX_inv * factor
    se = float(np.sqrt(max(float(V[-1, -1]), 0.0)))
    out["se_cluster"] = se
    if se > 0:
        t_val = beta / se
        dfree = max(firms - 1, 1)
        crit = float(stats.t.ppf(0.975, df=dfree))
        out["t_stat"] = float(t_val)
        out["p_value"] = float(2.0 * stats.t.sf(abs(t_val), df=dfree))
        out["ci_low"] = float(beta - crit * se)
        out["ci_high"] = float(beta + crit * se)
    return out


def load_macro_meta() -> dict:
    meta = {
        "pce": {"table": "T20305-Q", "line": "1", "raw_label": "Personal consumption expenditures (PCE)", "col": "pce_yoy"},
        "ip_products": {"table": "T10505-Q", "line": "37", "raw_label": "Intellectual property products", "col": "ip_products_yoy"},
        "software": {"table": "T10505-Q", "line": "38", "raw_label": "Software\\4\\", "col": "software_yoy"},
        "nonres_inv": {"table": "T10505-Q", "line": "28", "raw_label": "Nonresidential", "col": "nonres_inv_yoy"},
        "equipment": {"table": "T10505-Q", "line": "30", "raw_label": "Equipment", "col": "equipment_yoy"},
    }
    if SP500_BETAS.exists():
        try:
            b = pd.read_csv(SP500_BETAS).drop_duplicates("driver").set_index("driver")
            for d, r in b.iterrows():
                if d in meta:
                    meta[d]["table"] = str(r.get("bea_table", meta[d]["table"]))
                    meta[d]["line"] = str(r.get("bea_line", meta[d]["line"]))
                    meta[d]["raw_label"] = str(r.get("bea_raw_label", meta[d]["raw_label"]))
        except Exception:
            pass
    return meta


def beta_row(macro_factor, driver, sample_name, sample_rule, d, meta, primary, used):
    r = pooled_fe(d, meta[driver]["col"])
    return {
        "macro_factor": macro_factor,
        "driver": driver,
        "bea_table": meta[driver]["table"],
        "bea_line": meta[driver]["line"],
        "bea_raw_label": meta[driver]["raw_label"],
        "sample": sample_name,
        "sample_rule": sample_rule,
        "companies_in_sample": int(d["ticker"].nunique()),
        **r,
        "spec": "trim_abs_50",
        "start_quarter": str(START),
        "end_quarter": str(END),
        "primary": bool(primary),
        "used_in_model": bool(used),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description="Russell 2000 Multi-Faktor-Makro-Delta (T41)")
    ap.add_argument("--workers", type=int, default=10, help="Parallele API-/Workbook-Worker")
    ap.add_argument("--force-api", action="store_true", help="API-Cache ignorieren")
    ap.add_argument("--out-dir", type=str, default=None)
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir) if args.out_dir else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    cons = pd.read_csv(CONS)
    cons["ticker"] = cons["ticker"].astype(str)
    print(f"Universe: {len(cons)} Positionen, Gewichtssumme {cons['weight_pct'].sum():.2f}%", flush=True)

    # 1) Workbooks einlesen (KEY_STATS + SEGMENTS) und Bewertung loesen.
    wb_workers = min(max(1, args.workers), os.cpu_count() or 4, 12)
    n_xlsx = sum(1 for _ in IN_DIR.glob("*_QUARTER_*_FROM_PERPLEXITY.xlsx"))
    print(f"Lese {n_xlsx} Workbooks mit {wb_workers} Prozessen ...", flush=True)
    extracted = read_all_workbooks(cons, wb_workers)
    n_wb = sum(1 for r in extracted.values() if r.get("has_workbook"))
    n_err = sum(1 for r in extracted.values() if r.get("error"))
    print(f"Workbooks gelesen: {n_wb}/{len(cons)} (Fehler: {n_err})", flush=True)
    company_val = build_valuation(cons, extracted)
    solved_mask = company_val["status"] == "OK"
    raw_total_weight = float(cons["weight_pct"].sum())
    solved_raw_weight = float(company_val.loc[solved_mask, "weight_pct"].sum())
    print(
        f"Valuation: {int(solved_mask.sum())}/{len(company_val)} geloest, "
        f"Rohgewicht {solved_raw_weight:.2f}% von {raw_total_weight:.2f}% "
        f"({solved_raw_weight / raw_total_weight * 100:.1f}%), "
        f"Modelle {company_val.loc[solved_mask, 'model'].value_counts().to_dict()}",
        flush=True,
    )
    print("Valuation-Quellen:", company_val.loc[solved_mask, "valuation_source"].value_counts().to_dict(), flush=True)
    if company_val.loc[solved_mask, "implied_5y"].notna().any():
        print(
            "Implied 5J/10J Median:",
            round(float(company_val.loc[solved_mask, "implied_5y"].median()), 4),
            round(float(company_val.loc[solved_mask, "implied_10y"].median()), 4),
            "| Max 5J:", round(float(company_val.loc[solved_mask, "implied_5y"].max()), 4),
            "| Min 5J:", round(float(company_val.loc[solved_mask, "implied_5y"].min()), 4),
            flush=True,
        )

    # 2) Segmentklassifikation (KI mit Cache) fuer alle Unternehmen mit nutzbaren Segmenten.
    parsed_rows = {}
    tasks = []
    cache = {}
    if CACHE_PATH.exists() and not args.force_api:
        try:
            cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            cache = {}
    n_seg_companies = 0
    n_segments = 0
    for r in cons.itertuples(index=False):
        ticker = str(r.ticker)
        parsed = (extracted.get(ticker) or {}).get("segments") or {
            "status": "fallback", "reason": "no_segments_sheet", "segments": []}
        parsed_rows[ticker] = parsed
        if parsed.get("status") == "segments" and parsed.get("segments"):
            n_seg_companies += 1
            sector = normalize_sector(r.sector)
            for s in parsed["segments"]:
                n_segments += 1
                payload = csm.make_payload(
                    ticker, r.name, sector, "",
                    s["segment_name"], s["ttm_revenue_usd_m"], s["weight_in_company"],
                )
                ck = csm.payload_cache_key(payload)
                s["cache_key"] = ck
                tasks.append((ticker, s["segment_name"], payload, ck))
    todo = [t for t in tasks if t[3] not in cache or args.force_api]
    print(
        f"Segmente: {n_seg_companies} Unternehmen, {n_segments} Segmente; "
        f"Cache-Treffer {len(tasks) - len(todo)}, API-Aufrufe {len(todo)}",
        flush=True,
    )
    if todo:
        api_key = load_api_key()
        lock = threading.Lock()
        completed = 0
        errors = []
        save_lock = threading.Lock()

        def worker(item):
            ticker, seg_name, payload, ck = item
            return ticker, seg_name, ck, csm.call_decisions(payload, api_key)

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = {ex.submit(worker, item): item for item in todo}
            for fut in as_completed(futs):
                ticker, seg_name, payload, ck = futs[fut]
                try:
                    t2, s2, ck2, resp = fut.result()
                    parsed = csm.parse_answer(resp)
                    entry = {
                        "prompt_version": csm.PROMPT_VERSION,
                        "model": parsed["model"],
                        "provider": parsed["provider"],
                        "choice": parsed["choice"],
                        "confidence": parsed["confidence"],
                        "probabilities": parsed["probs"],
                        "usage": {
                            "input_tokens": parsed["input_tokens"],
                            "output_tokens": parsed["output_tokens"],
                            "cost": parsed["cost"],
                        },
                    }
                    with lock:
                        cache[ck2] = entry
                    completed += 1
                    if completed % 25 == 0 or completed == len(todo):
                        with save_lock:
                            CACHE_PATH.write_text(
                                json.dumps(cache, ensure_ascii=False, indent=1, sort_keys=True),
                                encoding="utf-8",
                            )
                        print(f"  API-Fortschritt: {completed}/{len(todo)}", flush=True)
                except Exception as exc:
                    errors.append((ticker, seg_name, str(exc)[:200]))
                    print(f"  ERROR {ticker} / {str(seg_name)[:40]}: {str(exc)[:160]}", flush=True)
        CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
        if errors:
            print(f"WARNUNG: {len(errors)} API-Fehler; betroffene Unternehmen fallen auf GICS zurueck.", flush=True)

    weights_df, detail_df, seg_meta = build_segment_outputs(cons, extracted, cache, args)
    weights_df.to_csv(WEIGHTS_OUT, index=False)
    detail_df.to_csv(DETAIL_OUT, index=False)
    method_counts = weights_df["method"].value_counts().to_dict()
    print(f"Geschrieben: {WEIGHTS_OUT} ({len(weights_df)} Zeilen), {DETAIL_OUT} ({len(detail_df)} Zeilen)", flush=True)
    print("Klassifikationsmethoden:", method_counts, flush=True)
    print("Fallback-Gruende:", weights_df.loc[weights_df["method"] == "gics_fallback", "fallback_reason"].value_counts().to_dict(), flush=True)
    # Gewichtete Methodenanteile
    wsum_all = float(weights_df.merge(cons[["ticker", "weight_pct"]], on="ticker", how="left")["weight_pct"].sum())
    seg_weight_share = float(
        weights_df.loc[weights_df["method"] == "segments_api", "ticker"].map(
            cons.set_index("ticker")["weight_pct"]
        ).fillna(0).sum() / wsum_all * 100.0
    ) if wsum_all > 0 else np.nan
    print(f"Gewichtsanteil mit KI-Segmentklassifikation: {seg_weight_share:.1f}%", flush=True)

    # 3) Revenue-Panel + Makro-Treiber + Betas.
    macro = pd.read_csv(MACRO_DRIVERS)
    needed_macro = ["quarter", "pce_yoy", "ip_products_yoy", "nonres_inv_yoy", "software_yoy", "equipment_yoy"]
    for c in needed_macro:
        if c not in macro.columns:
            raise ValueError(f"Makro-Spalte fehlt: {c}")
    macro_w = macro[(macro["quarter"] >= str(START)) & (macro["quarter"] <= str(END))].copy()
    meta = load_macro_meta()
    rev = load_revenue_panel(PANEL_PATH)
    panel = rev.merge(macro, on="quarter", how="inner")
    panel = panel.merge(company_val[["ticker", "gics_sector"]], on="ticker", how="left")
    panel = panel.merge(weights_df[["ticker", *WEIGHT_COLS]], on="ticker", how="left")
    print(f"Panel: {len(panel)} Beobachtungen, {panel['ticker'].nunique()} Ticker, "
          f"{panel['quarter'].min()}..{panel['quarter'].max()}", flush=True)

    cons_sample = panel[panel["gics_sector"].isin(CONSUMER_SECTORS)]
    b2b_sample = panel[panel["w_b2b_tech"] >= 0.50]
    b2b_sample_06 = panel[panel["w_b2b_tech"] >= 0.60]
    b2b_gics = panel[panel["gics_sector"].isin(B2B_GICS_SECTORS)]
    ind_sample = panel[panel["w_industrials_gfcf"] >= 0.50]
    ind_sample_06 = panel[panel["w_industrials_gfcf"] >= 0.60]
    ind_gics = panel[panel["gics_sector"].isin(IND_GICS_SECTORS)]

    beta_rows = [
        beta_row("CONSUMER_PCE", "pce", "GICS Consumer Discretionary + Staples",
                 "gics_sector in Consumer Discretionary, Consumer Staples", cons_sample, meta, True, True),
        beta_row("B2B_TECH_IP", "ip_products", "Macro weight B2B >= 50%",
                 "w_b2b_tech >= 0.50", b2b_sample, meta, True, True),
        beta_row("B2B_TECH_IP", "software", "Macro weight B2B >= 50%",
                 "w_b2b_tech >= 0.50", b2b_sample, meta, False, False),
        beta_row("B2B_TECH_IP", "ip_products", "Macro weight B2B >= 60%",
                 "w_b2b_tech >= 0.60", b2b_sample_06, meta, False, False),
        beta_row("B2B_TECH_IP", "ip_products", "GICS Information Technology + Communication Services",
                 "gics_sector in Information Technology, Communication Services", b2b_gics, meta, False, False),
        beta_row("INDUSTRIALS_GFCF", "nonres_inv", "Macro weight Industrials >= 50%",
                 "w_industrials_gfcf >= 0.50", ind_sample, meta, True, True),
        beta_row("INDUSTRIALS_GFCF", "equipment", "Macro weight Industrials >= 50%",
                 "w_industrials_gfcf >= 0.50", ind_sample, meta, False, False),
        beta_row("INDUSTRIALS_GFCF", "nonres_inv", "Macro weight Industrials >= 60%",
                 "w_industrials_gfcf >= 0.60", ind_sample_06, meta, False, False),
        beta_row("INDUSTRIALS_GFCF", "nonres_inv", "GICS Industrials + Energy + Materials",
                 "gics_sector in Industrials, Energy, Materials", ind_gics, meta, False, False),
    ]
    beta_df = pd.DataFrame(beta_rows)
    primary = beta_df[beta_df["used_in_model"]].set_index("macro_factor")
    beta_pce = float(primary.loc["CONSUMER_PCE", "beta_fe"])
    beta_b2b = float(primary.loc["B2B_TECH_IP", "beta_fe"])
    beta_ind = float(primary.loc["INDUSTRIALS_GFCF", "beta_fe"])

    # 4) Unternehmens-Mittel, Alpha-Kalibrierung, Szenarien, Delta.
    comp_means = (
        panel.groupby("ticker")
        .agg(
            n_obs=("rev_yoy", "size"),
            start_quarter=("quarter", "min"),
            end_quarter=("quarter", "max"),
            mean_rev_yoy=("rev_yoy", "mean"),
            mean_pce_yoy=("pce_yoy", "mean"),
            mean_ip_yoy=("ip_products_yoy", "mean"),
            mean_gfcf_yoy=("nonres_inv_yoy", "mean"),
        )
        .reset_index()
    )
    full_means = {
        "pce": float(macro_w["pce_yoy"].mean()),
        "ip": float(macro_w["ip_products_yoy"].mean()),
        "gfcf": float(macro_w["nonres_inv_yoy"].mean()),
    }
    long_means = comp_means[comp_means["n_obs"] >= MIN_OBS].merge(
        company_val[["ticker", "gics_sector"]], on="ticker", how="left"
    )
    sector_med = long_means.groupby("gics_sector")["mean_rev_yoy"].median().to_dict()
    overall_med = float(long_means["mean_rev_yoy"].median()) if len(long_means) else np.nan

    w_merge_cols = ["ticker", "method", "fallback_reason", "n_segments", "segment_section",
                    "segment_coverage", "latest_quarter", "weighted_confidence",
                    "gics_fallback_share", *WEIGHT_COLS]
    out = company_val.merge(weights_df[w_merge_cols], on="ticker", how="left", validate="one_to_one")
    if out[WEIGHT_COLS].isna().any().any():
        raise ValueError("Ticker-Abgleich zwischen Bewertung und Segmentgewichten fehlgeschlagen")
    out = out.merge(comp_means, on="ticker", how="left")
    out["n_obs"] = out["n_obs"].fillna(0).astype(int)
    out["alpha_source"] = np.where(out["n_obs"] >= MIN_OBS, "company_mean", "gics_sector_median_proxy")
    use_fallback = out["n_obs"] < MIN_OBS
    if use_fallback.any():
        sec_med_vals = out.loc[use_fallback, "gics_sector"].map(sector_med).fillna(overall_med)
        out.loc[use_fallback, "mean_rev_yoy"] = sec_med_vals.to_numpy(float)
        out.loc[use_fallback, "mean_pce_yoy"] = full_means["pce"]
        out.loc[use_fallback, "mean_ip_yoy"] = full_means["ip"]
        out.loc[use_fallback, "mean_gfcf_yoy"] = full_means["gfcf"]
        out.loc[use_fallback, "start_quarter"] = str(START)
        out.loc[use_fallback, "end_quarter"] = str(END)

    out["exposure_beta_pce"] = out["w_consumer_pce"] * beta_pce
    out["exposure_beta_b2b"] = out["w_b2b_tech"] * beta_b2b
    out["exposure_beta_gfcf"] = out["w_industrials_gfcf"] * beta_ind
    macro_at_mean = (
        out["exposure_beta_pce"] * out["mean_pce_yoy"]
        + out["exposure_beta_b2b"] * out["mean_ip_yoy"]
        + out["exposure_beta_gfcf"] * out["mean_gfcf_yoy"]
    )
    out["alpha_calibrated"] = out["mean_rev_yoy"] - macro_at_mean
    for s in SCENARIOS:
        key = f"{int(round(s * 100))}pct"
        out[f"g_forecast_{key}"] = (
            out["alpha_calibrated"]
            + out["exposure_beta_pce"] * s
            + out["exposure_beta_b2b"] * s
            + out["exposure_beta_gfcf"] * s
        )
    out["contrib_pce_main"] = out["exposure_beta_pce"] * MAIN_SCENARIO
    out["contrib_b2b_main"] = out["exposure_beta_b2b"] * MAIN_SCENARIO
    out["contrib_gfcf_main"] = out["exposure_beta_gfcf"] * MAIN_SCENARIO
    out["g_forecast"] = out["g_forecast_5pct"]
    out["delta_5y"] = out["implied_5y"] - out["g_forecast"]
    out["delta_10y"] = out["implied_10y"] - out["g_forecast"]
    for s in (0.03, 0.07):
        key = f"{int(round(s * 100))}pct"
        out[f"delta_5y_{key}"] = out["implied_5y"] - out[f"g_forecast_{key}"]
        out[f"delta_10y_{key}"] = out["implied_10y"] - out[f"g_forecast_{key}"]

    solved = out["status"] == "OK"
    solved_weight_raw = float(out.loc[solved, "weight_pct"].sum())
    out["weight_frac"] = np.where(solved_weight_raw > 0, out["weight_pct"] / solved_weight_raw, np.nan)
    out["weight_norm_pct"] = out["weight_frac"] * 100.0
    out["contribution_5y_pp"] = out["weight_norm_pct"] * out["delta_5y"]
    out["contribution_10y_pp"] = out["weight_norm_pct"] * out["delta_10y"]
    out["dominant_bucket"] = out[WEIGHT_COLS].idxmax(axis=1).map(WEIGHT_LABELS)
    out = out.sort_values("ticker").reset_index(drop=True)
    # Nach dem Reset die Masken neu bilden, damit die Index-Ausrichtung stimmt.
    solved = out["status"] == "OK"
    fallback_final = out["alpha_source"] != "company_mean"

    # 5) Overlap-Checks gegen bestehende Consumer-/B2B-Snapshots.
    overlap_rows = []
    overlap_stats = {}
    for label, path in (("consumer", OLD_CONS), ("b2b", OLD_B2B)):
        if not path.exists():
            continue
        old = pd.read_csv(path)
        m = old[["ticker", "weight_pct", "status", "implied_5y", "implied_10y"]].merge(
            out[["ticker", "implied_5y", "implied_10y", "status", "model"]],
            on="ticker", how="outer", suffixes=("_old", "_new"), indicator=True,
        )
        for _, r in m.iterrows():
            both_src = r["_merge"] == "both"
            overlap_rows.append({
                "snapshot": label, "ticker": r["ticker"],
                "in_old": both_src or r["_merge"] == "left_only",
                "in_new": both_src or r["_merge"] == "right_only",
                "status_old": r.get("status_old", ""), "status_new": r.get("status_new", ""),
                "implied_5y_old": r.get("implied_5y_old"), "implied_5y_new": r.get("implied_5y_new"),
                "implied_10y_old": r.get("implied_10y_old"), "implied_10y_new": r.get("implied_10y_new"),
            })
        both = m.dropna(subset=["implied_5y_old", "implied_5y_new"]).copy()
        if len(both) == 0:
            continue
        d5 = both["implied_5y_new"] - both["implied_5y_old"]
        d10 = both["implied_10y_new"] - both["implied_10y_old"]
        overlap_stats[label] = {
            "n_old": int(len(old)),
            "n_old_ok": int((old["status"] == "OK").sum()) if "status" in old.columns else int(old["implied_5y"].notna().sum()),
            "n_matched": int((m["_merge"] != "right_only").sum()),
            "n_both_solved": int(len(both)),
            "corr_5y": float(both["implied_5y_old"].corr(both["implied_5y_new"])),
            "corr_10y": float(both["implied_10y_old"].corr(both["implied_10y_new"])),
            "mean_diff_5y": float(d5.mean()),
            "median_abs_diff_5y": float(d5.abs().median()),
            "mean_diff_10y": float(d10.mean()),
            "median_abs_diff_10y": float(d10.abs().median()),
        }
    overlap_df = pd.DataFrame(overlap_rows)
    if len(overlap_df):
        overlap_df.to_csv(OUT_OVERLAP, index=False)

    # 6) Summary nach Index, Makro-Bucket und GICS-Sektor.
    solved_df = out[out["status"] == "OK"].copy()
    groups = [("index", "Russell 2000")]
    groups += [("macro_bucket", lbl) for lbl in WEIGHT_LABELS.values()]
    groups += [("gics_sector", sec) for sec in sorted(solved_df["gics_sector"].dropna().unique())]
    summary_rows = []
    for s in SCENARIOS:
        key = f"{int(round(s * 100))}pct"
        gkey = f"g_forecast_{key}"
        d5col = "delta_5y" if key == "5pct" else f"delta_5y_{key}"
        d10col = "delta_10y" if key == "5pct" else f"delta_10y_{key}"
        for gtype, group in groups:
            if gtype == "index":
                d = solved_df.copy()
            elif gtype == "macro_bucket":
                d = solved_df[solved_df["dominant_bucket"] == group].copy()
            else:
                d = solved_df[solved_df["gics_sector"] == group].copy()
            if d.empty:
                continue
            w = d["weight_norm_pct"].to_numpy(float)
            wsum = float(np.sum(w))
            if wsum <= 0:
                continue

            def wavg(col):
                v = pd.to_numeric(d[col], errors="coerce").to_numpy(float)
                mask = np.isfinite(v)
                return float(np.sum(v[mask] * w[mask]) / np.sum(w[mask])) if mask.any() else np.nan

            d5 = pd.to_numeric(d[d5col], errors="coerce").to_numpy(float)
            d10 = pd.to_numeric(d[d10col], errors="coerce").to_numpy(float)
            imp5 = pd.to_numeric(d["implied_5y"], errors="coerce").to_numpy(float)
            imp10 = pd.to_numeric(d["implied_10y"], errors="coerce").to_numpy(float)
            gpred = pd.to_numeric(d[gkey], errors="coerce").to_numpy(float)
            c5 = w / wsum * d5 * 100.0
            c10 = w / wsum * d10 * 100.0
            order5 = np.argsort(-np.abs(c5))
            order10 = np.argsort(-np.abs(c10))
            w_d5 = wavg(d5col)
            w_d10 = wavg(d10col)
            summary_rows.append({
                "scenario_driver_growth": s,
                "scenario": key,
                "group_type": gtype,
                "group": group,
                "n_companies": int(len(d)),
                "weight_sum_pct": wsum,
                "raw_weight_pct": float(d["weight_pct"].sum()),
                "weighted_implied_5y": wavg("implied_5y"),
                "weighted_g_forecast": wavg(gkey),
                "weighted_delta_5y": w_d5,
                "weighted_implied_10y": wavg("implied_10y"),
                "weighted_delta_10y": w_d10,
                "median_implied_5y": float(np.nanmedian(imp5)),
                "median_g_forecast": float(np.nanmedian(gpred)),
                "median_delta_5y": float(np.nanmedian(d5)),
                "median_delta_10y": float(np.nanmedian(d10)),
                "share_delta_positive_5y": float(np.nanmean(d5 > 0)),
                "weighted_share_delta_positive_5y": float(np.sum(w[d5 > 0]) / wsum),
                "share_delta_positive_10y": float(np.nanmean(d10 > 0)),
                "weighted_share_delta_positive_10y": float(np.sum(w[d10 > 0]) / wsum),
                "top1_contrib_5y_pp": float(np.sum(c5[order5[:1]])),
                "top3_contrib_5y_pp": float(np.sum(c5[order5[:3]])),
                "top5_contrib_5y_pp": float(np.sum(c5[order5[:5]])),
                "top10_contrib_5y_pp": float(np.sum(c5[order5[:10]])),
                "top1_contrib_10y_pp": float(np.sum(c10[order10[:1]])),
                "top3_contrib_10y_pp": float(np.sum(c10[order10[:3]])),
                "top5_contrib_10y_pp": float(np.sum(c10[order10[:5]])),
                "top10_contrib_10y_pp": float(np.sum(c10[order10[:10]])),
                "top5_share_of_weighted_delta_5y": (float(np.sum(c5[order5[:5]]) / 100.0 / w_d5) if np.isfinite(w_d5) and w_d5 > 0.02 else np.nan),
                "top5_share_of_weighted_delta_10y": (float(np.sum(c10[order10[:5]]) / 100.0 / w_d10) if np.isfinite(w_d10) and w_d10 > 0.02 else np.nan),
                "weighted_contrib_pce_5pct": wavg("contrib_pce_main") if key == "5pct" else np.nan,
                "weighted_contrib_b2b_5pct": wavg("contrib_b2b_main") if key == "5pct" else np.nan,
                "weighted_contrib_gfcf_5pct": wavg("contrib_gfcf_main") if key == "5pct" else np.nan,
                "weighted_macro_contrib_total_5pct": (
                    wavg("contrib_pce_main") + wavg("contrib_b2b_main") + wavg("contrib_gfcf_main")
                    if key == "5pct" else np.nan
                ),
                "weighted_contrib_alpha_5pct": (
                    wavg("g_forecast_5pct") - (wavg("contrib_pce_main") + wavg("contrib_b2b_main") + wavg("contrib_gfcf_main"))
                    if key == "5pct" else np.nan
                ),
                "n_capped_companies": np.nan,
                "capped_weight_pct": np.nan,
            })
    summary_df = pd.DataFrame(summary_rows)

    # Winsorisierte Index-Sensitivitaet: Das Target-Margin-Modell erzeugt bei
    # Firmen mit sehr kleiner Umsatzbasis und hohem EV extrem hohe Implied-Raten
    # (z. B. Biotech). Deshalb berichten wir zusaetzlich gedeckelte Varianten.
    for cap in (0.50, 1.00, 1.50, 2.00):
        for s in SCENARIOS:
            key = f"{int(round(s * 100))}pct"
            gkey = f"g_forecast_{key}"
            w = solved_df["weight_norm_pct"].to_numpy(float)
            wsum = float(np.sum(w))
            if wsum <= 0:
                continue
            imp5_raw = solved_df["implied_5y"].to_numpy(float)
            imp10_raw = solved_df["implied_10y"].to_numpy(float)
            gpred = pd.to_numeric(solved_df[gkey], errors="coerce").to_numpy(float)
            imp5 = np.minimum(imp5_raw, cap)
            imp10 = np.minimum(imp10_raw, cap)
            d5 = imp5 - gpred
            d10 = imp10 - gpred
            capped = (imp5_raw > cap) | (imp10_raw > cap)
            c5 = w / wsum * d5 * 100.0
            c10 = w / wsum * d10 * 100.0
            order5 = np.argsort(-np.abs(c5))
            order10 = np.argsort(-np.abs(c10))
            w_d5 = float(np.sum(w * d5) / wsum)
            w_d10 = float(np.sum(w * d10) / wsum)
            summary_rows.append({
                "scenario_driver_growth": s,
                "scenario": key,
                "group_type": "winsorized_index",
                "group": f"Russell 2000 (Implied <= {int(round(cap * 100))}%)",
                "n_companies": int(len(solved_df)),
                "weight_sum_pct": wsum,
                "raw_weight_pct": float(solved_df["weight_pct"].sum()),
                "weighted_implied_5y": float(np.sum(w * imp5) / wsum),
                "weighted_g_forecast": float(np.sum(w * gpred) / wsum),
                "weighted_delta_5y": w_d5,
                "weighted_implied_10y": float(np.sum(w * imp10) / wsum),
                "weighted_delta_10y": w_d10,
                "median_implied_5y": float(np.median(imp5)),
                "median_g_forecast": float(np.median(gpred)),
                "median_delta_5y": float(np.median(d5)),
                "median_delta_10y": float(np.median(d10)),
                "share_delta_positive_5y": float(np.mean(d5 > 0)),
                "weighted_share_delta_positive_5y": float(np.sum(w[d5 > 0]) / wsum),
                "share_delta_positive_10y": float(np.mean(d10 > 0)),
                "weighted_share_delta_positive_10y": float(np.sum(w[d10 > 0]) / wsum),
                "top1_contrib_5y_pp": float(np.sum(c5[order5[:1]])),
                "top3_contrib_5y_pp": float(np.sum(c5[order5[:3]])),
                "top5_contrib_5y_pp": float(np.sum(c5[order5[:5]])),
                "top10_contrib_5y_pp": float(np.sum(c5[order5[:10]])),
                "top1_contrib_10y_pp": float(np.sum(c10[order10[:1]])),
                "top3_contrib_10y_pp": float(np.sum(c10[order10[:3]])),
                "top5_contrib_10y_pp": float(np.sum(c10[order10[:5]])),
                "top10_contrib_10y_pp": float(np.sum(c10[order10[:10]])),
                "top5_share_of_weighted_delta_5y": (float(np.sum(c5[order5[:5]]) / 100.0 / w_d5) if np.isfinite(w_d5) and w_d5 > 0.02 else np.nan),
                "top5_share_of_weighted_delta_10y": (float(np.sum(c10[order10[:5]]) / 100.0 / w_d10) if np.isfinite(w_d10) and w_d10 > 0.02 else np.nan),
                "weighted_contrib_pce_5pct": np.nan,
                "weighted_contrib_b2b_5pct": np.nan,
                "weighted_contrib_gfcf_5pct": np.nan,
                "weighted_macro_contrib_total_5pct": np.nan,
                "weighted_contrib_alpha_5pct": np.nan,
                "n_capped_companies": int(capped.sum()),
                "capped_weight_pct": float(np.sum(w[capped]) / wsum * 100.0),
            })
    summary_df = pd.DataFrame(summary_rows)

    # 7) Top-10-Attribution je Szenario/Horizont.
    attr_rows = []
    for s in SCENARIOS:
        key = f"{int(round(s * 100))}pct"
        for h in (5, 10):
            delta_col = f"delta_{h}y_{key}" if key != "5pct" else f"delta_{h}y"
            if delta_col not in out.columns:
                delta_col = f"delta_{h}y_{key}"
            d = solved_df.copy()
            d["_contrib"] = d["weight_norm_pct"] * pd.to_numeric(d[delta_col], errors="coerce")
            d["_abs_contrib"] = d["_contrib"].abs()
            valid = d[np.isfinite(d["_contrib"])].copy()
            order = valid.sort_values("_abs_contrib", ascending=False).head(10).index
            abs_total = float(valid["_abs_contrib"].sum())
            cum = 0.0
            for rank, idx in enumerate(order, start=1):
                row = valid.loc[idx]
                c_pp = float(row["_contrib"])
                cum += c_pp
                attr_rows.append({
                    "scenario_driver_growth": s,
                    "scenario": key,
                    "horizon_years": h,
                    "rank": rank,
                    "ticker": row["ticker"],
                    "name": row["name"],
                    "gics_sector": row["gics_sector"],
                    "dominant_bucket": row["dominant_bucket"],
                    "weight_pct": float(row["weight_pct"]),
                    "weight_norm_pct": float(row["weight_norm_pct"]),
                    "implied_rate": float(row[f"implied_{h}y"]),
                    "g_forecast": float(row[f"g_forecast_{key}"]),
                    "delta": float(row[delta_col]),
                    "contribution_pp": c_pp,
                    "cumulative_contribution_pp": cum,
                    "abs_contribution_share": float(row["_abs_contrib"] / abs_total) if abs_total > 0 else np.nan,
                })
    attr_df = pd.DataFrame(attr_rows)

    # 8) Company-Output zusammenstellen.
    company_out = out[[
        "ticker", "name", "sector", "gics_sector", "weight_pct", "weight_norm_pct",
        "market_cap_usd_m", "ev_usd_m", "rev_ttm_usd_m", "fcff_margin", "fcfe_margin",
        "ke", "wacc", "target_margin_used", "valuation_source", "in_panel", "has_workbook",
        "method", "fallback_reason", "n_segments", "segment_section", "segment_coverage",
        "latest_quarter", "weighted_confidence", "gics_fallback_share",
        *WEIGHT_COLS,
        "n_obs", "start_quarter", "end_quarter", "alpha_source",
        "mean_rev_yoy", "mean_pce_yoy", "mean_ip_yoy", "mean_gfcf_yoy",
        "alpha_calibrated",
        "exposure_beta_pce", "exposure_beta_b2b", "exposure_beta_gfcf",
        "g_forecast_3pct", "g_forecast_5pct", "g_forecast_7pct",
        "g_forecast", "contrib_pce_main", "contrib_b2b_main", "contrib_gfcf_main",
        "implied_5y", "implied_10y",
        "delta_5y_3pct", "delta_5y", "delta_5y_7pct",
        "delta_10y_3pct", "delta_10y", "delta_10y_7pct",
        "contribution_5y_pp", "contribution_10y_pp",
        "dominant_bucket", "model", "model_note", "solve_status_5y", "solve_status_10y", "status",
    ]].copy()
    for col, val in [("beta_pce", beta_pce), ("beta_b2b", beta_b2b), ("beta_industrials", beta_ind)]:
        company_out.insert(company_out.columns.get_loc("exposure_beta_pce"), col, val)

    # 9) Schreiben.
    beta_df.to_csv(OUT_BETAS, index=False)
    company_out.to_csv(OUT_COMPANY, index=False)
    summary_df.to_csv(OUT_SUMMARY, index=False)
    attr_df.to_csv(OUT_ATTRIBUTION, index=False)

    main_row = summary_df[(summary_df["group_type"] == "index") & (summary_df["scenario"] == "5pct")].iloc[0]
    report = {
        "generated": "2026-12-19",
        "universe": {
            "positions": int(len(cons)),
            "workbooks_read": int(n_wb),
            "workbook_errors": int(n_err),
            "constituent_weight_pct": raw_total_weight,
            "solved_companies": int(solved_mask.sum()),
            "solved_raw_weight_pct": solved_raw_weight,
            "solved_weight_coverage_of_constituents_pct": solved_raw_weight / raw_total_weight * 100.0,
        },
        "valuation_models": company_out.loc[company_out["status"] == "OK", "model"].value_counts().to_dict(),
        "valuation_sources": company_out.loc[company_out["status"] == "OK", "valuation_source"].value_counts().to_dict(),
        "overlap_checks": overlap_stats,
        "segment_classification": {
            "companies_with_usable_segments": int(n_seg_companies),
            "segments_classified": int(n_segments),
            "method_counts": {str(k): int(v) for k, v in method_counts.items()},
            "fallback_reasons": {str(k): int(v) for k, v in weights_df.loc[weights_df["method"] == "gics_fallback", "fallback_reason"].value_counts().items()},
            "weight_share_segments_api_pct": float(seg_weight_share) if np.isfinite(seg_weight_share) else None,
            "api_calls_this_run": int(len(todo)),
            "api_failed_tickers": seg_meta.get("api_failed_tickers", []),
        },
        "betas_primary": beta_df[beta_df["used_in_model"]].to_dict(orient="records"),
        "headline_5pct": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                          for k, v in main_row.to_dict().items()},
        "winsorized_sensitivity_5pct": [
            {k: (float(v) if isinstance(v, (int, float, np.floating)) and not pd.isna(v) else v)
             for k, v in r.items()}
            for r in summary_df[(summary_df["group_type"] == "winsorized_index") &
                                (summary_df["scenario"] == "5pct")].to_dict(orient="records")
        ],
        "alpha_fallback": {
            "n": int(fallback_final.sum()),
            "n_solved": int((fallback_final & solved).sum()),
            "weight_pct_of_solved": float(out.loc[fallback_final & solved, "weight_norm_pct"].sum()),
        },
        "limitations": [
            "Segmentklassifikation nur fuer Workbooks mit nutzbaren SEGMENTS-Sheets (GICS-Fallback fuer uebrige).",
            "Vereinfachtes Proxy-Diskontierungsmodell (Beta 1,0; rf 4,859 %; ERP 5 %; Kd rf+1,5 %; Steuer 21 %).",
            "Financials/Real Estate via FCFE/Ke (Target-Margin-Fallback); kein DDM wie im S&P-Modell.",
            "TTM-Panel nutzt fiscal_date (nearest quarter) statt avail_date; keine Look-ahead-Korrektur wie S&P-Modul.",
            "Kleine Werte mit Extremwachstum koennen gewichtete Kennzahlen beeinflussen; Mediane und Top-10 werden mitberichtet.",
            "Keine Anlageberatung.",
        ],
    }
    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    print("\nPrimaere Betas (Pooled FE, cluster-robuste SE):", flush=True)
    cols = ["macro_factor", "driver", "sample", "companies_in_sample", "n_obs", "beta_fe",
            "se_cluster", "t_stat", "p_value", "r2_within"]
    print(beta_df[beta_df["used_in_model"]][cols].to_string(index=False), flush=True)
    print("\nRobustheits-Betas:", flush=True)
    print(beta_df[~beta_df["used_in_model"]][cols].to_string(index=False), flush=True)
    print("\nHeadline (Index, 5%-Szenario):", flush=True)
    for c in ["n_companies", "raw_weight_pct", "weighted_implied_5y", "weighted_g_forecast",
              "weighted_delta_5y", "weighted_implied_10y", "weighted_delta_10y",
              "median_implied_5y", "median_g_forecast", "median_delta_5y", "median_delta_10y",
              "share_delta_positive_5y", "weighted_share_delta_positive_5y",
              "top1_contrib_5y_pp", "top3_contrib_5y_pp", "top5_contrib_5y_pp", "top10_contrib_5y_pp",
              "top10_contrib_10y_pp"]:
        print(f"  {c}: {main_row[c]}", flush=True)
    print("\nAlpha-Fallback:", int(fallback_final.sum()), "Firmen (", int((fallback_final & solved).sum()),
          "geloest), Gewichtsanteil geloest",
          round(float(out.loc[fallback_final & solved, 'weight_norm_pct'].sum()), 2), "%", flush=True)
    print("\nWinsorisierte Sensitivitaet (Index, 5%-Szenario):", flush=True)
    wsel = summary_df[(summary_df["group_type"] == "winsorized_index") & (summary_df["scenario"] == "5pct")]
    print(wsel[["group", "n_capped_companies", "capped_weight_pct", "weighted_implied_5y",
                "weighted_delta_5y", "weighted_implied_10y", "weighted_delta_10y"]].round(4).to_string(index=False), flush=True)
    print("\nTop-10 5J (5%):", flush=True)
    a5 = attr_df[(attr_df["scenario"] == "5pct") & (attr_df["horizon_years"] == 5)]
    print(a5[["rank", "ticker", "name", "gics_sector", "weight_pct", "implied_rate", "g_forecast",
              "delta", "contribution_pp", "cumulative_contribution_pp"]].to_string(index=False), flush=True)
    print("\nTop-10 10J (5%):", flush=True)
    a10 = attr_df[(attr_df["scenario"] == "5pct") & (attr_df["horizon_years"] == 10)]
    print(a10[["rank", "ticker", "name", "gics_sector", "weight_pct", "implied_rate", "g_forecast",
               "delta", "contribution_pp", "cumulative_contribution_pp"]].to_string(index=False), flush=True)
    print("\nBucket-/Sektor-Tabelle (Index + Makro-Buckets, 5J/10J, 5%):", flush=True)
    sel = summary_df[(summary_df["scenario"] == "5pct") & (summary_df["group_type"].isin(["index", "macro_bucket"]))]
    print(sel[["group", "n_companies", "weight_sum_pct", "weighted_implied_5y", "weighted_g_forecast",
               "weighted_delta_5y", "weighted_delta_10y"]].to_string(index=False), flush=True)
    print(f"\nWrote outputs to {out_dir} und {MANIFEST_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
