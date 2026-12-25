#!/usr/bin/env python3
"""S&P 500 gap checks from T21 (SBC sensitivity, concentration/winsorizing, baskets).

Reads the existing hybrid-index and multifactor output and the Perplexity workbooks.
Writes only files into results/sp500/gap_checks/ and docs/sp500_gap_checks.md.

Checks:
1. SBC sensitivity: extract TTM "Share-Based Compensation Expense" from CASH_FLOW,
   subtract it from FCFF and re-solve implied 5Y/10Y growth with the same model
   functions as build_sp500_hybrid_index_reverse_dcf.py.
2. Concentration/winsorizing: ex-top-10, cap at 40%, winsorize at p1/p99 and
   top-k weight/contribution shares for the index and baskets.
3. Baskets: Pure Consumer (ex AMZN/TSLA), ex-Mag7, Industrials (plus reference
   scopes) with weighted implied growth and multifactor macro forecast/delta.
4. Normalized FCF margin: FCFF/EV titles with positive average margin but
   non-positive latest TTM margin (e.g. AMZN after AI CapEx) are re-solved with
   the sector target margin (constant) and with a linear ramp from the latest
   TTM margin to the target margin.
"""
from __future__ import annotations

import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

import build_sp500_hybrid_index_reverse_dcf as hy

ROOT = Path(__file__).resolve().parent.parent
COMPANY = ROOT / "results/sp500/sp500_hybrid_index_company.csv"
BASE_SUMMARY = ROOT / "results/sp500/sp500_reverse_dcf_summary.csv"
HYBRID_SUMMARY = ROOT / "results/sp500/sp500_hybrid_index_summary.csv"
MF_COMPANY = ROOT / "results/multifactor_macro/sp500_multifactor_macro_company.csv"
MF_SUMMARY = ROOT / "results/multifactor_macro/sp500_multifactor_macro_summary.csv"
PPLX_DIR = ROOT / "data/sp500/pplx_financials_long"
OUT_DIR = ROOT / "results/sp500/gap_checks"
DOC = ROOT / "docs/sp500_gap_checks.md"

MAG7 = {"AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "GOOG", "META", "TSLA"}
CONSUMER_SECTORS = {"Consumer Discretionary", "Consumer Staples"}
CAP_40 = 0.40
MIN_OBS = 4
CAPEX_RATIO_MIN = 1.3
AS_OF = "25. Dezember 2026"
DATA_AS_OF = "18./19. Dezember 2026"


def parse_num(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v) if np.isfinite(v) else np.nan
    if isinstance(v, str):
        s = v.strip().replace(",", "")
        if s in ("", "-", "—", "–", "N/A", "NA", "nan"):
            return np.nan
        try:
            return float(s)
        except ValueError:
            return np.nan
    return np.nan


def find_workbook(ticker: str, directory: str) -> str | None:
    sym = str(ticker).replace("-", ".")
    files = sorted(glob.glob(os.path.join(directory, f"{sym}_QUARTER_*.xlsx")))
    if not files:
        files = sorted(glob.glob(os.path.join(directory, f"{ticker}_QUARTER_*.xlsx")))
    return files[-1] if files else None


def extract_sbc_one(args):
    """Extract latest 4 consecutive quarterly Share-Based Compensation values."""
    ticker, directory = args
    out = {
        "ticker": ticker,
        "sbc_file": "",
        "sbc_status": "NO_FILE",
        "sbc_n_quarters": 0,
        "sbc_ttm_usd_m": np.nan,
        "sbc_latest_date": "",
    }
    path = find_workbook(ticker, directory)
    if path is None:
        return out
    out["sbc_file"] = str(Path(path).resolve().relative_to(ROOT))
    try:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        if "CASH_FLOW" not in wb.sheetnames:
            wb.close()
            out["sbc_status"] = "NO_SHEET"
            return out
        rows = list(wb["CASH_FLOW"].iter_rows(values_only=True))
        wb.close()
    except Exception:
        out["sbc_status"] = "ERROR"
        return out
    if not rows:
        out["sbc_status"] = "NO_SHEET"
        return out
    header = rows[0]
    date_cols = []
    for j, h in enumerate(header[1:], start=1):
        dt = pd.to_datetime(str(h), errors="coerce") if h is not None else pd.NaT
        date_cols.append((j, dt))
    found = None
    for row in rows[1:]:
        if row and row[0] is not None and str(row[0]).strip().lower() == "share-based compensation expense":
            found = row
            break
    if found is None:
        out["sbc_status"] = "NO_ROW"
        return out
    pairs = []
    for j, dt in date_cols:
        if pd.isna(dt) or j >= len(found):
            continue
        val = parse_num(found[j])
        if np.isfinite(val):
            pairs.append((dt, val))
    # Drop duplicate dates (keep first), sort chronologically.
    seen = set()
    uniq = []
    for dt, val in sorted(pairs, key=lambda x: x[0]):
        if dt in seen:
            continue
        seen.add(dt)
        uniq.append((dt, val))
    out["sbc_n_quarters"] = len(uniq)
    if len(uniq) < MIN_OBS:
        out["sbc_status"] = "LT4"
        return out
    last4 = uniq[-4:]
    dates = [x[0] for x in last4]
    gaps = [(dates[k + 1] - dates[k]).days for k in range(3)]
    if any(g < 60 or g > 120 for g in gaps):
        out["sbc_status"] = "NONCONSEC"
        return out
    vals = np.array([x[1] for x in last4], dtype=float)
    out["sbc_ttm_usd_m"] = float(vals.sum())
    out["sbc_latest_date"] = dates[-1].date().isoformat()
    out["sbc_status"] = "OK"
    return out


def wavg(values, weights):
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not ok.any():
        return np.nan
    return float(np.average(v[ok], weights=w[ok]))


def fmt_de(x, digits=2, suffix=""):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    text = f"{x:,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return text.replace("-", "−") + suffix


def scope_concentration(name, df):
    """Concentration/winsorizing metrics for one scope; returns list of rows."""
    n = len(df)
    w = df["weight_pct"].to_numpy(dtype=float)
    wsum = float(w.sum())
    g5 = df["g_5y"].to_numpy(dtype=float)
    g10 = df["g_10y"].to_numpy(dtype=float)
    order = np.argsort(-w, kind="stable")
    top10_mask = np.zeros(n, dtype=bool)
    top10_mask[order[:10]] = True

    base5 = wavg(g5, w)
    base10 = wavg(g10, w)
    ex10_5 = wavg(g5[~top10_mask], w[~top10_mask])
    ex10_10 = wavg(g10[~top10_mask], w[~top10_mask])
    cap5 = wavg(np.minimum(g5, CAP_40), w)
    cap10 = wavg(np.minimum(g10, CAP_40), w)
    lo5, hi5 = np.nanpercentile(g5, [1, 99])
    lo10, hi10 = np.nanpercentile(g10, [1, 99])
    win5 = wavg(np.clip(g5, lo5, hi5), w)
    win10 = wavg(np.clip(g10, lo10, hi10), w)

    out = []

    def add(metric, value, unit="pct", note=""):
        out.append({
            "scope": name,
            "n_companies": n,
            "weight_pct": round(wsum, 6),
            "metric": metric,
            "value": None if value is None or not np.isfinite(value) else round(float(value), 6),
            "unit": unit,
            "note": note,
        })

    add("wavg_implied_5y_baseline", base5 * 100)
    add("wavg_implied_10y_baseline", base10 * 100)
    add("wavg_implied_5y_ex_top10", ex10_5 * 100, note="Top-10 nach Indexgewicht entfernt")
    add("wavg_implied_10y_ex_top10", ex10_10 * 100, note="Top-10 nach Indexgewicht entfernt")
    add("wavg_implied_5y_cap40", cap5 * 100, note="Einzel-Implied auf 40% gedeckelt")
    add("wavg_implied_10y_cap40", cap10 * 100, note="Einzel-Implied auf 40% gedeckelt")
    add("wavg_implied_5y_winsor_p1_p99", win5 * 100, note=f"Clip auf [{lo5:.4f}, {hi5:.4f}]")
    add("wavg_implied_10y_winsor_p1_p99", win10 * 100, note=f"Clip auf [{lo10:.4f}, {hi10:.4f}]")

    for k in (1, 3, 5, 10):
        idx = order[:k]
        add(f"top{k}_weight_share", float(w[idx].sum() / wsum * 100))
        contrib5 = float(np.sum(w[idx] * g5[idx]) / np.sum(w * g5) * 100) if np.sum(w * g5) != 0 else np.nan
        contrib10 = float(np.sum(w[idx] * g10[idx]) / np.sum(w * g10) * 100) if np.sum(w * g10) != 0 else np.nan
        add(f"top{k}_contribution_share_5y", contrib5)
        add(f"top{k}_contribution_share_10y", contrib10)
        add(f"top{k}_contrib_to_wavg_5y", float(np.sum(w[idx] / wsum * g5[idx]) * 100), unit="pp")
        add(f"top{k}_contrib_to_wavg_10y", float(np.sum(w[idx] / wsum * g10[idx]) * 100), unit="pp")
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.joinpath("").exists()
    c = pd.read_csv(COMPANY)
    mf = pd.read_csv(MF_COMPANY)
    summary = pd.read_csv(HYBRID_SUMMARY).set_index("metric")["value"]
    mf_sum = pd.read_csv(MF_SUMMARY)

    # Sanity: reproduce headline from company file.
    base5 = wavg(c["g_5y"], c["weight_pct"])
    base10 = wavg(c["g_10y"], c["weight_pct"])
    headline5 = float(summary.loc["hybrid_wavg_5y"])
    headline10 = float(summary.loc["hybrid_wavg_10y"])
    assert abs(base5 - headline5) < 1e-8, (base5, headline5)
    assert abs(base10 - headline10) < 1e-8, (base10, headline10)

    # --- 1) SBC extraction and re-solving -----------------------------------
    tasks = [(str(t), str(PPLX_DIR)) for t in c["ticker"]]
    workers = min(12, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        sbc_rows = list(ex.map(extract_sbc_one, tasks, chunksize=8))
    sbc = pd.DataFrame(sbc_rows)
    df = c.merge(sbc, on="ticker", how="left")
    bs = pd.read_csv(BASE_SUMMARY)
    bs = bs[["ticker", "fcf_margin_last", "capex_pct_base", "capex_pct_last",
             "ebit_margin_base", "ebit_margin_last", "wacc_last_ttm"]]
    df = df.merge(bs, on="ticker", how="left", validate="one_to_one")
    df["sbc_pct_rev"] = np.where(
        (df["sbc_ttm_usd_m"].notna()) & (df["base_revenue_ttm_usd_m"] > 0),
        df["sbc_ttm_usd_m"] / df["base_revenue_ttm_usd_m"],
        np.nan,
    )

    is_fcff = df["model"].eq("FCFF/EV (bestehend)")
    is_tm = df["model"].eq("Target-Margin FCFF/EV")
    has_sbc = df["sbc_ttm_usd_m"].notna()
    adj_base_all = df["base_fcff_usd_m"] - df["sbc_ttm_usd_m"]
    solved_fcff = is_fcff & has_sbc & (adj_base_all > 0)
    solved_tm = is_tm & has_sbc
    adjusted = solved_fcff | solved_tm
    unsolvable_fcff = is_fcff & has_sbc & (adj_base_all <= 0)

    adj_model = np.select(
        [solved_fcff, solved_tm, unsolvable_fcff],
        ["FCFF/EV ex SBC", "Target-Margin ex SBC", "nicht lösbar (FCF nach SBC <= 0)"],
        default="unverändert",
    )
    df["sbc_adj_applied"] = adjusted
    df["sbc_unsolvable_fcff"] = unsolvable_fcff
    df["adjusted_model"] = adj_model

    g5_adj = df["g_5y"].to_numpy(dtype=float).copy()
    g10_adj = df["g_10y"].to_numpy(dtype=float).copy()
    st5_adj = np.array(["UNCHANGED"] * len(df), dtype=object)
    st10_adj = np.array(["UNCHANGED"] * len(df), dtype=object)
    st5_adj[unsolvable_fcff.to_numpy()] = "NOT_SOLVABLE_FCF_LE_0"
    st10_adj[unsolvable_fcff.to_numpy()] = "NOT_SOLVABLE_FCF_LE_0"
    base_adj_fcff = np.full(len(df), np.nan)
    base_fcff_adj_margin = np.full(len(df), np.nan)
    validation_diffs = []

    for i, r in df.iterrows():
        ev = float(r["ev_usd_m"]) if pd.notna(r["ev_usd_m"]) else np.nan
        wacc = float(r["wacc"]) if pd.notna(r["wacc"]) else np.nan
        rev = float(r["base_revenue_ttm_usd_m"]) if pd.notna(r["base_revenue_ttm_usd_m"]) else np.nan
        m0 = float(r["fcf_margin_base"]) if pd.notna(r["fcf_margin_base"]) else np.nan
        sbc = float(r["sbc_ttm_usd_m"]) if pd.notna(r["sbc_ttm_usd_m"]) else np.nan
        tg = float(r["tg"]) if "tg" in r.index and pd.notna(r["tg"]) else hy.TG
        candidate = (is_fcff.iloc[i] or is_tm.iloc[i]) and has_sbc.iloc[i]
        if not (candidate and np.isfinite(ev) and ev > 0 and np.isfinite(wacc) and wacc > tg and np.isfinite(rev) and rev > 0):
            continue
        sbc = max(sbc, 0.0)

        # Baseline validation (sbc = 0).
        if is_fcff.iloc[i]:
            base0 = rev * m0
            f_base = lambda g, h: base0 * hy.pv_factor(g, wacc, h, tg) - ev
        else:
            mt0 = float(r["target_margin"])
            f_base = lambda g, h: hy.target_margin_pv(g, rev, m0, mt0, wacc, h, tg) - ev
        b5, s5 = hy.robust_solve(lambda x: f_base(x, 5))
        b10, s10 = hy.robust_solve(lambda x: f_base(x, 10))
        validation_diffs.append((abs(b5 - r["g_5y"]), abs(b10 - r["g_10y"])))

        if not adjusted.iloc[i]:
            # FCFF title with FCF <= 0 after SBC: no model switch, keep baseline.
            continue

        if solved_fcff.iloc[i]:
            adj_base = rev * m0 - sbc
            base_adj_fcff[i] = adj_base
            base_fcff_adj_margin[i] = adj_base / rev
            f_adj = lambda g, h: adj_base * hy.pv_factor(g, wacc, h, tg) - ev
        else:
            mt = float(r["target_margin"])
            m0_adj = m0 - sbc / rev
            base_fcff_adj_margin[i] = m0_adj
            f_adj = lambda g, h: hy.target_margin_pv(g, rev, m0_adj, mt, wacc, h, tg) - ev

        a5, sa5 = hy.robust_solve(lambda x: f_adj(x, 5))
        a10, sa10 = hy.robust_solve(lambda x: f_adj(x, 10))
        if np.isfinite(a5):
            g5_adj[i] = float(a5)
        if np.isfinite(a10):
            g10_adj[i] = float(a10)
        st5_adj[i] = sa5
        st10_adj[i] = sa10

    max_val_diff = max((max(a, b) for a, b in validation_diffs), default=np.nan)
    assert max_val_diff < 1e-4, f"Baseline re-solve mismatch: {max_val_diff}"

    df["base_fcff_adj_usd_m"] = base_adj_fcff
    df["fcf_margin_after_sbc"] = np.where(adjusted.to_numpy(), base_fcff_adj_margin, np.nan)
    df["g_5y_base"] = df["g_5y"]
    df["g_10y_base"] = df["g_10y"]
    df["g_5y_adj"] = g5_adj
    df["g_10y_adj"] = g10_adj
    df["delta_5y_adj_pp"] = (g5_adj - df["g_5y"]) * 100
    df["delta_10y_adj_pp"] = (g10_adj - df["g_10y"]) * 100
    df["solve_status_5y_adj"] = st5_adj
    df["solve_status_10y_adj"] = st10_adj

    sbc_cols = [
        "ticker", "company", "sector", "basket", "weight_pct", "model", "adjusted_model",
        "sbc_adj_applied", "sbc_unsolvable_fcff", "sbc_status", "sbc_n_quarters", "sbc_latest_date", "sbc_ttm_usd_m",
        "sbc_pct_rev", "base_revenue_ttm_usd_m", "fcf_margin_base", "base_fcff_usd_m",
        "base_fcff_adj_usd_m", "fcf_margin_after_sbc", "target_margin", "ev_usd_m", "wacc",
        "g_5y_base", "g_10y_base", "g_5y_adj", "g_10y_adj", "delta_5y_adj_pp",
        "delta_10y_adj_pp", "solve_status_5y_adj", "solve_status_10y_adj", "sbc_file",
    ]
    sbc_company = df[sbc_cols].copy()
    for col in ["weight_pct", "sbc_ttm_usd_m", "sbc_pct_rev", "base_revenue_ttm_usd_m",
                "fcf_margin_base", "base_fcff_usd_m", "base_fcff_adj_usd_m",
                "fcf_margin_after_sbc", "target_margin", "ev_usd_m", "wacc",
                "g_5y_base", "g_10y_base", "g_5y_adj", "g_10y_adj",
                "delta_5y_adj_pp", "delta_10y_adj_pp"]:
        sbc_company[col] = pd.to_numeric(sbc_company[col], errors="coerce").round(6)
    sbc_company.to_csv(OUT_DIR / "sp500_sbc_sensitivity.csv", index=False, encoding="utf-8-sig")

    summary_rows = []

    def sbc_summary_row(label, mask, sleeve=False):
        g = df.loc[mask]
        if len(g) == 0:
            return
        w = g["weight_pct"]
        if sleeve:
            w = w / w.sum() * 100.0
        row = {
            "group": label,
            "sleeve_only": bool(sleeve),
            "n_companies": int(len(g)),
            "weight_pct_of_parent": round(float(g["weight_pct"].sum()), 6),
            "weight_used_pct": round(float(w.sum()), 6),
            "n_sbc_available": int(g["sbc_ttm_usd_m"].notna().sum()),
            "weight_sbc_available_pct": round(float(g.loc[g["sbc_ttm_usd_m"].notna(), "weight_pct"].sum()), 6),
            "n_adjusted": int(g["sbc_adj_applied"].sum()),
            "weight_adjusted_pct": round(float(g.loc[g["sbc_adj_applied"], "weight_pct"].sum()), 6),
            "n_fcff_not_solvable": int(g["sbc_unsolvable_fcff"].sum()),
            "weight_fcff_not_solvable_pct": round(float(g.loc[g["sbc_unsolvable_fcff"], "weight_pct"].sum()), 6),
            "wavg_implied_5y_base": round(wavg(g["g_5y_base"], w) * 100, 6),
            "wavg_implied_10y_base": round(wavg(g["g_10y_base"], w) * 100, 6),
            "wavg_implied_5y_adj": round(wavg(g["g_5y_adj"], w) * 100, 6),
            "wavg_implied_10y_adj": round(wavg(g["g_10y_adj"], w) * 100, 6),
            "delta_5y_pp": round((wavg(g["g_5y_adj"], w) - wavg(g["g_5y_base"], w)) * 100, 6),
            "delta_10y_pp": round((wavg(g["g_10y_adj"], w) - wavg(g["g_10y_base"], w)) * 100, 6),
            "n_grid_fallback_5y_adj": int(g["solve_status_5y_adj"].astype(str).str.contains("GRID").sum()),
            "n_grid_fallback_10y_adj": int(g["solve_status_10y_adj"].astype(str).str.contains("GRID").sum()),
        }
        summary_rows.append(row)

    all_mask = pd.Series(True, index=df.index)
    not_amzn = df["ticker"].ne("AMZN")
    sbc_summary_row("S&P 500 (alle Titel, nicht abgedeckte/nicht lösbare unverändert)", all_mask)
    sbc_summary_row("S&P 500 ex AMZN (alle Titel, nicht abgedeckte/nicht lösbare unverändert)", all_mask & not_amzn)
    sbc_summary_row("S&P 500 – SBC-Sleeve (FCFF/Target-Margin, lösbar, renormalisiert)", df["sbc_adj_applied"], sleeve=True)
    sbc_summary_row("S&P 500 ex AMZN – SBC-Sleeve (renormalisiert)", df["sbc_adj_applied"] & not_amzn, sleeve=True)
    for b in ["B2B / Tech", "Konsum & Finanzen", "Andere"]:
        bm = df["basket"].eq(b)
        sbc_summary_row(f"{b} (alle Titel)", bm)
        sbc_summary_row(f"{b} – SBC-Sleeve", bm & df["sbc_adj_applied"], sleeve=True)
    sbc_summary = pd.DataFrame(summary_rows)
    sbc_summary.to_csv(OUT_DIR / "sp500_sbc_sensitivity_summary.csv", index=False, encoding="utf-8-sig")

    # --- Normalized FCF margin (negative latest TTM margin) -----------------
    nm_fcff = df["model"].eq("FCFF/EV (bestehend)")
    df["capex_ratio_last_base"] = df["capex_pct_last"] / df["capex_pct_base"].where(df["capex_pct_base"] > 0)
    norm_flag = (
        nm_fcff
        & df["fcf_margin_base"].gt(0)
        & df["fcf_margin_last"].le(0)
        & df["target_margin"].notna()
    )
    capex_flag = norm_flag & df["capex_ratio_last_base"].ge(CAPEX_RATIO_MIN)
    df["norm_margin_flag"] = norm_flag
    df["capex_depressed_flag"] = capex_flag

    g5_const = df["g_5y"].to_numpy(dtype=float).copy()
    g10_const = df["g_10y"].to_numpy(dtype=float).copy()
    g5_ramp = df["g_5y"].to_numpy(dtype=float).copy()
    g10_ramp = df["g_10y"].to_numpy(dtype=float).copy()
    st5_const = np.array(["UNCHANGED"] * len(df), dtype=object)
    st10_const = np.array(["UNCHANGED"] * len(df), dtype=object)
    st5_ramp = np.array(["UNCHANGED"] * len(df), dtype=object)
    st10_ramp = np.array(["UNCHANGED"] * len(df), dtype=object)

    for i, r in df.loc[norm_flag].iterrows():
        ev = float(r["ev_usd_m"])
        wacc = float(r["wacc"])
        rev = float(r["base_revenue_ttm_usd_m"])
        mt = float(r["target_margin"])
        m0 = float(r["fcf_margin_last"])
        tg = float(r["tg"]) if "tg" in r.index and pd.notna(r["tg"]) else hy.TG
        if not (np.isfinite(ev) and ev > 0 and np.isfinite(wacc) and wacc > tg
                and np.isfinite(rev) and rev > 0 and np.isfinite(mt) and mt > 0):
            continue
        base_norm = rev * mt
        for h in (5, 10):
            gc, sc = hy.robust_solve(lambda x, h=h: base_norm * hy.pv_factor(x, wacc, h, tg) - ev)
            gr, sr = hy.robust_solve(lambda x, h=h: hy.target_margin_pv(x, rev, m0, mt, wacc, h, tg) - ev)
            if h == 5:
                g5_const[i], st5_const[i] = gc, sc
                g5_ramp[i], st5_ramp[i] = gr, sr
            else:
                g10_const[i], st10_const[i] = gc, sc
                g10_ramp[i], st10_ramp[i] = gr, sr

    df["g_5y_norm_const"] = g5_const
    df["g_10y_norm_const"] = g10_const
    df["g_5y_norm_ramp"] = g5_ramp
    df["g_10y_norm_ramp"] = g10_ramp
    df["delta_5y_norm_const_pp"] = (g5_const - df["g_5y"].to_numpy(dtype=float)) * 100
    df["delta_10y_norm_const_pp"] = (g10_const - df["g_10y"].to_numpy(dtype=float)) * 100
    df["delta_5y_norm_ramp_pp"] = (g5_ramp - df["g_5y"].to_numpy(dtype=float)) * 100
    df["delta_10y_norm_ramp_pp"] = (g10_ramp - df["g_10y"].to_numpy(dtype=float)) * 100
    df["solve_status_5y_norm_const"] = st5_const
    df["solve_status_10y_norm_const"] = st10_const
    df["solve_status_5y_norm_ramp"] = st5_ramp
    df["solve_status_10y_norm_ramp"] = st10_ramp
    nm_pos = norm_flag.to_numpy()
    nm_ok = (np.isfinite(g5_const) & np.isfinite(g10_const) & np.isfinite(g5_ramp) & np.isfinite(g10_ramp)) & nm_pos
    nm_solved = int(nm_ok.sum())
    assert nm_solved == int(norm_flag.sum()), f"Normalized margin solve incomplete: {nm_solved}/{int(norm_flag.sum())}"

    nm_cols = [
        "ticker", "company", "sector", "basket", "weight_pct", "model", "capex_depressed_flag",
        "fcf_margin_base", "fcf_margin_last", "capex_pct_base", "capex_pct_last", "capex_ratio_last_base",
        "ebit_margin_base", "ebit_margin_last", "target_margin", "base_revenue_ttm_usd_m", "ev_usd_m", "wacc",
        "g_5y", "g_10y", "g_5y_norm_const", "g_10y_norm_const", "g_5y_norm_ramp", "g_10y_norm_ramp",
        "delta_5y_norm_const_pp", "delta_10y_norm_const_pp", "delta_5y_norm_ramp_pp", "delta_10y_norm_ramp_pp",
        "solve_status_5y_norm_const", "solve_status_10y_norm_const",
        "solve_status_5y_norm_ramp", "solve_status_10y_norm_ramp",
    ]
    nm_company = df.loc[norm_flag, nm_cols].sort_values("weight_pct", ascending=False).copy()
    nm_num_cols = [
        "weight_pct", "fcf_margin_base", "fcf_margin_last", "capex_pct_base", "capex_pct_last",
        "capex_ratio_last_base", "ebit_margin_base", "ebit_margin_last", "target_margin",
        "base_revenue_ttm_usd_m", "ev_usd_m", "wacc", "g_5y", "g_10y", "g_5y_norm_const", "g_10y_norm_const",
        "g_5y_norm_ramp", "g_10y_norm_ramp", "delta_5y_norm_const_pp", "delta_10y_norm_const_pp",
        "delta_5y_norm_ramp_pp", "delta_10y_norm_ramp_pp",
    ]
    for col in nm_num_cols:
        nm_company[col] = pd.to_numeric(nm_company[col], errors="coerce").round(6)
    nm_company.to_csv(OUT_DIR / "sp500_normalized_margin.csv", index=False, encoding="utf-8-sig")

    nm_g5_const_s = pd.Series(g5_const, index=df.index)
    nm_g10_const_s = pd.Series(g10_const, index=df.index)
    nm_g5_ramp_s = pd.Series(g5_ramp, index=df.index)
    nm_g10_ramp_s = pd.Series(g10_ramp, index=df.index)

    def nm_row(label, mask, renormalize=False):
        sub = df.loc[mask]
        w = sub["weight_pct"].to_numpy(dtype=float)
        if renormalize and w.sum() > 0:
            w = w / w.sum() * 100.0
        idx = sub.index
        flagged = norm_flag.loc[idx]
        row = {
            "group": label,
            "n_titles": int(len(sub)),
            "n_flagged": int(flagged.sum()),
            "weight_pct": round(float(sub["weight_pct"].sum()), 6),
            "weight_flagged_pct": round(float(sub.loc[flagged, "weight_pct"].sum()), 6),
            "wavg_implied_5y_base": round(wavg(sub["g_5y"], w) * 100, 6),
            "wavg_implied_5y_norm_const": round(wavg(nm_g5_const_s.loc[idx], w) * 100, 6),
            "wavg_implied_5y_norm_ramp": round(wavg(nm_g5_ramp_s.loc[idx], w) * 100, 6),
            "wavg_implied_10y_base": round(wavg(sub["g_10y"], w) * 100, 6),
            "wavg_implied_10y_norm_const": round(wavg(nm_g10_const_s.loc[idx], w) * 100, 6),
            "wavg_implied_10y_norm_ramp": round(wavg(nm_g10_ramp_s.loc[idx], w) * 100, 6),
        }
        for h in ("5y", "10y"):
            row[f"delta_{h}_const_pp"] = round(row[f"wavg_implied_{h}_norm_const"] - row[f"wavg_implied_{h}_base"], 6)
            row[f"delta_{h}_ramp_pp"] = round(row[f"wavg_implied_{h}_norm_ramp"] - row[f"wavg_implied_{h}_base"], 6)
        return row

    nm_summary = pd.DataFrame([
        nm_row("S&P 500", all_mask),
        nm_row("S&P 500 ex AMZN", all_mask & not_amzn),
        nm_row("AMZN", df["ticker"].eq("AMZN")),
        nm_row("S&P 500 – nur CapEx-getriebene Teilmenge normalisiert", capex_flag),
        nm_row("S&P 500 – Sleeve der normalisierten Titel (renormalisiert)", norm_flag, renormalize=True),
    ])
    nm_summary.to_csv(OUT_DIR / "sp500_normalized_margin_summary.csv", index=False, encoding="utf-8-sig")
    nm_amzn = df.loc[df["ticker"].eq("AMZN")].iloc[0]
    nm_index = nm_summary[nm_summary["group"].eq("S&P 500")].iloc[0]
    nm_cap = nm_summary[nm_summary["group"].str.startswith("S&P 500 – nur CapEx")].iloc[0]

    # --- Concentration / winsorizing -----------------------------------------
    conc_rows = []
    for scope_name, mask in [
        ("S&P 500", all_mask),
        ("B2B / Tech", df["basket"].eq("B2B / Tech")),
        ("Konsum & Finanzen", df["basket"].eq("Konsum & Finanzen")),
        ("Andere", df["basket"].eq("Andere")),
    ]:
        conc_rows.extend(scope_concentration(scope_name, df.loc[mask]))
    conc = pd.DataFrame(conc_rows)
    conc.to_csv(OUT_DIR / "sp500_concentration_winsorizing.csv", index=False, encoding="utf-8-sig")

    # --- Baskets -------------------------------------------------------------
    x = c.merge(
        mf[["ticker", "g_forecast", "g_forecast_5pct", "implied_5y", "implied_10y",
            "delta_5y", "delta_10y", "delta_5y_3pct", "delta_10y_3pct"]],
        on="ticker", how="left", suffixes=("", "_mf"), validate="one_to_one",
    )
    assert x["g_forecast"].notna().all(), "Missing multifactor rows"
    # Validate multifactor weighted aggregate.
    mf_w_implied5 = wavg(x["implied_5y"], x["weight_pct"]) * 100
    mf_w_implied10 = wavg(x["implied_10y"], x["weight_pct"]) * 100
    mf_w_forecast = wavg(x["g_forecast"], x["weight_pct"]) * 100
    mf_w_delta5 = wavg(x["delta_5y"], x["weight_pct"]) * 100
    mf_w_delta10 = wavg(x["delta_10y"], x["weight_pct"]) * 100
    row05 = mf_sum[(mf_sum["group"] == "S&P 500") & (mf_sum["scenario"].astype(str).str.startswith("5"))]
    assert len(row05) == 1, row05
    row05 = row05.iloc[0]
    assert abs(mf_w_implied5 - row05["weighted_implied_5y"] * 100) < 1e-4
    assert abs(mf_w_forecast - row05["weighted_g_forecast"] * 100) < 1e-4
    assert abs(mf_w_delta5 - row05["weighted_delta_5y"] * 100) < 1e-4
    assert abs(mf_w_delta10 - row05["weighted_delta_10y"] * 100) < 1e-4

    scopes = [
        ("S&P 500", all_mask),
        ("Pure Consumer (ex AMZN, TSLA)", x["sector"].isin(CONSUMER_SECTORS) & ~x["ticker"].isin(["AMZN", "TSLA"])),
        ("Consumer Discretionary + Staples (alle)", x["sector"].isin(CONSUMER_SECTORS)),
        ("Consumer Discretionary + Staples (ex AMZN)", x["sector"].isin(CONSUMER_SECTORS) & x["ticker"].ne("AMZN")),
        ("S&P 500 ex Magnificent 7", ~x["ticker"].isin(MAG7)),
        ("Industrials", x["sector"].eq("Industrials")),
        ("B2B / Tech", x["basket"].eq("B2B / Tech")),
        ("Konsum & Finanzen", x["basket"].eq("Konsum & Finanzen")),
    ]
    basket_rows = []
    index_weight = float(x["weight_pct"].sum())
    for name, mask in scopes:
        g = x.loc[mask]
        w = g["weight_pct"]
        idx = g["ticker"].tolist()
        pos = (g["delta_5y"] > 0)
        wpos = float(w[pos].sum() / w.sum() * 100) if w.sum() > 0 else np.nan
        basket_rows.append({
            "scope": name,
            "n_companies": int(len(g)),
            "weight_pct_of_index": round(float(w.sum() / index_weight * 100), 6),
            "weighted_implied_5y_pct": round(wavg(g["g_5y"], w) * 100, 6),
            "weighted_implied_10y_pct": round(wavg(g["g_10y"], w) * 100, 6),
            "weighted_macro_forecast_pct": round(wavg(g["g_forecast"], w) * 100, 6),
            "weighted_macro_delta_5y_pp": round(wavg(g["delta_5y"], w) * 100, 6),
            "weighted_macro_delta_10y_pp": round(wavg(g["delta_10y"], w) * 100, 6),
            "share_delta_positive_5y_unweighted_pct": round(float(pos.mean() * 100), 6),
            "share_delta_positive_5y_weighted_pct": round(wpos, 6),
            "top10_weight_share_pct": round(float(w.nlargest(10).sum() / w.sum() * 100), 6),
            "tickers": ";".join(idx) if len(idx) <= 25 else f"{len(idx)} Titel",
        })
    baskets = pd.DataFrame(basket_rows)
    baskets.to_csv(OUT_DIR / "sp500_gap_baskets.csv", index=False, encoding="utf-8-sig")

    # --- Validation / JSON report -------------------------------------------
    report = {
        "as_of": "2026-12-25",
        "inputs": {
            "company_csv": str(COMPANY.relative_to(ROOT)),
            "multifactor_company_csv": str(MF_COMPANY.relative_to(ROOT)),
        },
        "validation": {
            "headline_wavg_5y_pct": round(headline5 * 100, 6),
            "headline_wavg_10y_pct": round(headline10 * 100, 6),
            "recomputed_wavg_5y_pct": round(base5 * 100, 6),
            "recomputed_wavg_10y_pct": round(base10 * 100, 6),
            "max_abs_baseline_resolve_diff": float(max_val_diff),
            "multifactor_wavg_forecast_pct": round(mf_w_forecast, 6),
            "multifactor_wavg_delta_5y_pp": round(mf_w_delta5, 6),
            "multifactor_wavg_delta_10y_pp": round(mf_w_delta10, 6),
            "n_sbc_workbooks_ok": int((df["sbc_status"] == "OK").sum()),
            "sbc_status_counts": df["sbc_status"].value_counts(dropna=False).to_dict(),
            "sbc_coverage_weight_pct": round(float(df.loc[df["sbc_ttm_usd_m"].notna(), "weight_pct"].sum()), 6),
            "n_sbc_adjusted": int(adjusted.sum()),
            "sbc_adjusted_weight_pct": round(float(df.loc[adjusted, "weight_pct"].sum()), 6),
            "n_fcff_not_solvable": int(unsolvable_fcff.sum()),
            "weight_fcff_not_solvable_pct": round(float(df.loc[unsolvable_fcff, "weight_pct"].sum()), 6),
        },
        "normalized_margin": {
            "trigger": "Modell FCFF/EV (bestehend), fcf_margin_base > 0 und fcf_margin_last <= 0",
            "capex_subset_rule": f"Zusaetzlich capex_pct_last / capex_pct_base >= {CAPEX_RATIO_MIN}",
            "n_flagged": int(norm_flag.sum()),
            "weight_flagged_pct": round(float(df.loc[norm_flag, "weight_pct"].sum()), 6),
            "n_capex_depressed": int(capex_flag.sum()),
            "weight_capex_depressed_pct": round(float(df.loc[capex_flag, "weight_pct"].sum()), 6),
            "n_solved": nm_solved,
            "index_capex_subset_5y_base_pct": nm_cap["wavg_implied_5y_base"],
            "index_capex_subset_5y_norm_const_pct": nm_cap["wavg_implied_5y_norm_const"],
            "index_capex_subset_10y_base_pct": nm_cap["wavg_implied_10y_base"],
            "index_capex_subset_10y_norm_const_pct": nm_cap["wavg_implied_10y_norm_const"],
            "index_5y_base_pct": nm_index["wavg_implied_5y_base"],
            "index_5y_norm_const_pct": nm_index["wavg_implied_5y_norm_const"],
            "index_5y_norm_ramp_pct": nm_index["wavg_implied_5y_norm_ramp"],
            "index_10y_base_pct": nm_index["wavg_implied_10y_base"],
            "index_10y_norm_const_pct": nm_index["wavg_implied_10y_norm_const"],
            "index_10y_norm_ramp_pct": nm_index["wavg_implied_10y_norm_ramp"],
            "amzn": {
                "weight_pct": round(float(nm_amzn["weight_pct"]), 6),
                "fcf_margin_base_pct": round(float(nm_amzn["fcf_margin_base"]) * 100, 6),
                "fcf_margin_last_pct": round(float(nm_amzn["fcf_margin_last"]) * 100, 6),
                "capex_pct_base": round(float(nm_amzn["capex_pct_base"]) * 100, 6),
                "capex_pct_last": round(float(nm_amzn["capex_pct_last"]) * 100, 6),
                "target_margin_pct": round(float(nm_amzn["target_margin"]) * 100, 6),
                "g_5y_base_pct": round(float(nm_amzn["g_5y"]) * 100, 6),
                "g_5y_norm_const_pct": round(float(nm_amzn["g_5y_norm_const"]) * 100, 6),
                "g_5y_norm_ramp_pct": round(float(nm_amzn["g_5y_norm_ramp"]) * 100, 6),
                "g_10y_base_pct": round(float(nm_amzn["g_10y"]) * 100, 6),
                "g_10y_norm_const_pct": round(float(nm_amzn["g_10y_norm_const"]) * 100, 6),
                "g_10y_norm_ramp_pct": round(float(nm_amzn["g_10y_norm_ramp"]) * 100, 6),
            },
        },
        "definitions": {
            "sbc_ttm": "Summe der letzten 4 aufeinanderfolgenden Quartale 'Share-Based Compensation Expense' aus CASH_FLOW.",
            "sbc_adjustment": "FCFF/EV: base_fcff - sbc_ttm; Target-Margin: Startmarge - sbc/umsatz, Zielmarge unverändert. FCFF-Titel mit FCF <= 0 nach SBC werden nicht neu gelöst (kein Modellwechsel). FCFE/DDM unverändert.",
            "cap40": "Einzel-Implied je Titel auf maximal 40% gedeckelt.",
            "winsor_p1_p99": "Einzel-Implied je Titel auf 1. und 99. Perzentil (ungewichtet über Titel) geklippt.",
            "ex_top10": "Die 10 Titel mit dem höchsten Indexgewicht werden entfernt, Gewichte der übrigen renormalisiert.",
            "mag7": sorted(MAG7),
            "pure_consumer": "Consumer Discretionary + Consumer Staples ohne AMZN und TSLA.",
            "macro_delta": "implied_5y/implied_10y minus g_forecast (5%-Szenario) aus dem Multi-Faktor-Modul.",
            "normalized_margin_const": "FCFF/EV mit Basis-FCFF = TTM-Umsatz × Sektor-Zielmarge (Mittelwert positiver FCFF-Margen des Sektors, wie im Target-Margin-Modul); gleiche Formel, gleicher WACC, TG 2,5 %, Mid-Year-Discounting.",
            "normalized_margin_ramp": "Target-Margin-Formel: Marge steigt linear von der letzten TTM-Marge auf die Sektor-Zielmarge über H Jahre.",
        },
    }
    (OUT_DIR / "sp500_gap_checks_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # --- Markdown documentation ---------------------------------------------
    idx_all = sbc_summary[sbc_summary["group"].str.startswith("S&P 500 (alle")].iloc[0]
    idx_examzn = sbc_summary[sbc_summary["group"].str.startswith("S&P 500 ex AMZN (alle")].iloc[0]
    idx_sleeve = sbc_summary[sbc_summary["group"].str.startswith("S&P 500 – SBC-Sleeve")].iloc[0]
    idx_sleeve_examzn = sbc_summary[sbc_summary["group"].str.startswith("S&P 500 ex AMZN – SBC-Sleeve")].iloc[0]
    b2b_all = sbc_summary[sbc_summary["group"].str.startswith("B2B / Tech (alle")].iloc[0]
    b2b_sleeve = sbc_summary[sbc_summary["group"].str.startswith("B2B / Tech – SBC-Sleeve")].iloc[0]
    amzn = df.loc[df["ticker"].eq("AMZN")].iloc[0]
    df["_contrib5"] = df["weight_pct"] / 100.0 * df["delta_5y_adj_pp"]
    amzn = df.loc[df["ticker"].eq("AMZN")].iloc[0]
    top = df.sort_values("_contrib5", ascending=False).head(8)
    n_ok = int((df["sbc_status"] == "OK").sum())
    n_norow = int((df["sbc_status"] == "NO_ROW").sum())
    n_nonconsec = int((df["sbc_status"] == "NONCONSEC").sum())
    n_lt4 = int((df["sbc_status"] == "LT4").sum())
    n_unsolv = int(unsolvable_fcff.sum())
    w_unsolv = float(df.loc[unsolvable_fcff, "weight_pct"].sum())

    def c_row(scope, metric):
        v = conc[(conc["scope"] == scope) & (conc["metric"] == metric)]["value"]
        return float(v.iloc[0]) if len(v) else np.nan

    lines = []
    lines.append("# S&P 500: Zusatzchecks aus T21 (SBC, Konzentration, Körbe, normalisierte FCF-Marge)")
    lines.append("")
    lines.append(f"Stand: {AS_OF} · Datenstand: {DATA_AS_OF} · Keine Anlageberatung.")
    lines.append("")
    lines.append("Dieses Modul schließt die in T21 angefragten, in T22 zunächst zurückgestellten Robustheitschecks "
                 "für den S&P-500-Hybridindex (Terminal Growth: GICS-Level-2-Sektor-TG je Titel). Alle Zahlen sind aus den "
                 "vorhandenen Ergebnis- und Rohdaten reproduzierbar (`scripts/build_sp500_gap_checks.py`).")
    lines.append("")
    lines.append("## 1. SBC-Sensitivität (B2B/Tech)")
    lines.append("")
    lines.append("**Methode.** Für alle 503 Unternehmen wird in der `CASH_FLOW`-Sheet des Perplexity-Workbooks die Position "
                 "`Share-Based Compensation Expense` gelesen. Die TTM-Summe ist die Summe der letzten vier aufeinanderfolgenden "
                 "Quartale. Für FCFF-Titel wird die TTM-SBC vom Basis-FCFF abgezogen und die implizite 5J-/10J-Wachstumsrate "
                 "mit denselben Modellfunktionen wie im Hybridmodell neu gelöst (gleicher WACC, gleiche Terminal Growth, "
                 "Mid-Year-Discounting). Fällt der FCFF nach SBC auf null oder darunter, wird der Titel nicht neu gelöst "
                 "(kein Wechsel auf den Target-Margin-Ansatz, um den SBC-Effekt zu isolieren); in den All-Titel-Zeilen bleibt "
                 "er unverändert. Bei Target-Margin-Titeln wird die Startmarge um `SBC / Umsatz` reduziert (Zielmarge unverändert). "
                 "FCFE-/DDM-Finanzwerte bleiben unverändert.")
    lines.append("")
    lines.append(f"**Abdeckung.** SBC-Daten liegen für **{n_ok} von 503** Titeln vor "
                 f"(**{fmt_de(idx_all['weight_sbc_available_pct'])} %** des Indexgewichts). "
                 f"Für **{idx_all['n_adjusted']}** FCFF-/Target-Margin-Titel ({fmt_de(idx_all['weight_adjusted_pct'])} % Gewicht) "
                 f"wird der SBC-Abzug angewendet. {n_norow} Workbooks enthalten die Zeile nicht (z. B. WMT, XOM, JPM, CAT), "
                 f"{n_nonconsec} haben keine vier aufeinanderfolgenden Quartale und {n_lt4} weniger als vier Quartale. "
                 f"{n_unsolv} FCFF-Titel ({fmt_de(w_unsolv)} % Gewicht, u. a. TSLA, PLTR, ORCL) haben nach SBC einen FCF ≤ 0 "
                 "und werden nicht neu gelöst; in den All-Titel-Zeilen bleiben sie unverändert, die Sleeve-Zeilen renormalisieren "
                 "auf die lösbaren Titel.")
    lines.append("")
    lines.append("| Scope | n | Gewicht verwendet (%) | 5J Basis (%) | 5J ex SBC (%) | Δ 5J (pp) | 10J Basis (%) | 10J ex SBC (%) | Δ 10J (pp) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in sbc_summary.itertuples():
        lines.append(
            f"| {r.group} | {r.n_companies} | {fmt_de(r.weight_used_pct)} | "
            f"{fmt_de(r.wavg_implied_5y_base)} | {fmt_de(r.wavg_implied_5y_adj)} | {fmt_de(r.delta_5y_pp)} | "
            f"{fmt_de(r.wavg_implied_10y_base)} | {fmt_de(r.wavg_implied_10y_adj)} | {fmt_de(r.delta_10y_pp)} |"
        )
    lines.append("")
    lines.append("**Größte Beitragstreiber des SBC-Effekts (5J).** Beitrag = Indexgewicht × Δ 5J in Prozentpunkten des Gesamtdeltas.")
    lines.append("")
    lines.append("| Ticker | Unternehmen | Basket | Gewicht (%) | Δ 5J (pp) | Beitrag 5J (pp) |")
    lines.append("|---|---|---|---:|---:|---:|")
    for _, r in top.iterrows():
        lines.append(
            f"| {r['ticker']} | {r['company']} | {r['basket']} | {fmt_de(r['weight_pct'])} | "
            f"{fmt_de(r['delta_5y_adj_pp'])} | {fmt_de(r['_contrib5'])} |"
        )
    lines.append("")
    lines.append(f"**Lesart.** Im Gesamtindex steigt der gewichtete Implied unter der Annahme, dass SBC eine echte cash-wirksame "
                 f"Kostenposition ist, mechanisch von {fmt_de(idx_all['wavg_implied_5y_base'])} % auf {fmt_de(idx_all['wavg_implied_5y_adj'])} % (5J; Δ {fmt_de(idx_all['delta_5y_pp'])} pp) "
                 f"und von {fmt_de(idx_all['wavg_implied_10y_base'])} % auf {fmt_de(idx_all['wavg_implied_10y_adj'])} % (10J; Δ {fmt_de(idx_all['delta_10y_pp'])} pp). "
                 f"Der Anstieg wird von Titeln mit sehr niedriger FCF-Marge dominiert: AMZN kommt nach SBC auf eine FCF-Marge von "
                 f"{fmt_de(amzn['fcf_margin_after_sbc'] * 100)} %, sein Δ 5J liegt bei {fmt_de(amzn['delta_5y_adj_pp'])} pp "
                 f"(Beitrag {fmt_de(amzn['_contrib5'])} pp). Ohne AMZN steigt der 5J-Implied von "
                 f"{fmt_de(idx_examzn['wavg_implied_5y_base'])} % auf {fmt_de(idx_examzn['wavg_implied_5y_adj'])} % "
                 f"(Δ {fmt_de(idx_examzn['delta_5y_pp'])} pp), 10J von {fmt_de(idx_examzn['wavg_implied_10y_base'])} % auf "
                 f"{fmt_de(idx_examzn['wavg_implied_10y_adj'])} % (Δ {fmt_de(idx_examzn['delta_10y_pp'])} pp). "
                 f"Im SBC-Sleeve (nur lösbare Titel, Gewichte renormalisiert) steigt der 5J-Implied von "
                 f"{fmt_de(idx_sleeve['wavg_implied_5y_base'])} % auf {fmt_de(idx_sleeve['wavg_implied_5y_adj'])} % "
                 f"(Δ {fmt_de(idx_sleeve['delta_5y_pp'])} pp), ohne AMZN von {fmt_de(idx_sleeve_examzn['wavg_implied_5y_base'])} % "
                 f"auf {fmt_de(idx_sleeve_examzn['wavg_implied_5y_adj'])} % (Δ {fmt_de(idx_sleeve_examzn['delta_5y_pp'])} pp). "
                 f"Im B2B/Tech-Basket steigt der 5J-Implied von {fmt_de(b2b_all['wavg_implied_5y_base'])} % auf "
                 f"{fmt_de(b2b_all['wavg_implied_5y_adj'])} % (Δ {fmt_de(b2b_all['delta_5y_pp'])} pp; 10J Δ {fmt_de(b2b_all['delta_10y_pp'])} pp); "
                 f"im B2B/Tech-SBC-Sleeve von {fmt_de(b2b_sleeve['wavg_implied_5y_base'])} % auf {fmt_de(b2b_sleeve['wavg_implied_5y_adj'])} % "
                 f"(Δ {fmt_de(b2b_sleeve['delta_5y_pp'])} pp) bzw. 10J von {fmt_de(b2b_sleeve['wavg_implied_10y_base'])} % "
                 f"auf {fmt_de(b2b_sleeve['wavg_implied_10y_adj'])} % (Δ {fmt_de(b2b_sleeve['delta_10y_pp'])} pp). "
                 "Die Botschaft – der Markt preist im B2B/Tech-Basket sehr hohe Wachstumsraten ein – bleibt unverändert; "
                 "der Index-Durchschnitt reagiert wegen der niedrigen FCF-Margen einiger Schwergewichte überproportional.")
    lines.append("")
    lines.append("## 2. Konzentration, Winsorizing und Top-10")
    lines.append("")
    lines.append("**Methode.** Gewichteter Durchschnitt der Einzel-Implieds je Scope. *Ex Top-10* entfernt die zehn Titel mit dem "
                 "höchsten Indexgewicht und renormalisiert die Restgewichte. *Cap 40 %* deckelt jeden Einzel-Implied auf 40 %. "
                 "*Winsor p1/p99* klippt jeden Einzel-Implied auf das 1. und 99. ungewichtete Perzentil der Titel im Scope. "
                 "Beitragsanteile beziehen sich auf den gewichteten Wachstumsbeitrag `Σ w_i·g_i`; `contrib_to_wavg` ist der "
                 "Beitrag in Prozentpunkten zum gewichteten Durchschnitt.")
    lines.append("")
    lines.append("| Scope | 5J Basis (%) | 5J ex Top-10 (%) | 5J Cap 40 % (%) | 5J Winsor (%) | 10J Basis (%) | 10J ex Top-10 (%) | 10J Cap 40 % (%) | 10J Winsor (%) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for scope in ["S&P 500", "B2B / Tech", "Konsum & Finanzen", "Andere"]:
        lines.append(
            f"| {scope} | {fmt_de(c_row(scope, 'wavg_implied_5y_baseline'))} | "
            f"{fmt_de(c_row(scope, 'wavg_implied_5y_ex_top10'))} | {fmt_de(c_row(scope, 'wavg_implied_5y_cap40'))} | "
            f"{fmt_de(c_row(scope, 'wavg_implied_5y_winsor_p1_p99'))} | {fmt_de(c_row(scope, 'wavg_implied_10y_baseline'))} | "
            f"{fmt_de(c_row(scope, 'wavg_implied_10y_ex_top10'))} | {fmt_de(c_row(scope, 'wavg_implied_10y_cap40'))} | "
            f"{fmt_de(c_row(scope, 'wavg_implied_10y_winsor_p1_p99'))} |"
        )
    lines.append("")
    lines.append("| Scope | Top-10 Gewichtsanteil (%) | Top-10 Beitragsanteil 5J (%) | Top-10 Beitrag 5J (pp) | Top-10 Beitragsanteil 10J (%) | Top-10 Beitrag 10J (pp) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for scope in ["S&P 500", "B2B / Tech", "Konsum & Finanzen", "Andere"]:
        lines.append(
            f"| {scope} | {fmt_de(c_row(scope, 'top10_weight_share'))} | "
            f"{fmt_de(c_row(scope, 'top10_contribution_share_5y'))} | {fmt_de(c_row(scope, 'top10_contrib_to_wavg_5y'))} | "
            f"{fmt_de(c_row(scope, 'top10_contribution_share_10y'))} | {fmt_de(c_row(scope, 'top10_contrib_to_wavg_10y'))} |"
        )
    lines.append("")
    lines.append(f"**Lesart.** Die Top 10 Titel tragen {fmt_de(c_row('S&P 500', 'top10_weight_share'))} % des Indexgewichts, "
                 f"aber {fmt_de(c_row('S&P 500', 'top10_contribution_share_5y'))} % des gewichteten 5J-Wachstumsbeitrags "
                 f"({fmt_de(c_row('S&P 500', 'top10_contrib_to_wavg_5y'))} pp von "
                 f"{fmt_de(c_row('S&P 500', 'wavg_implied_5y_baseline'))} %). "
                 f"Der Ausschluss der Top 10 senkt den 5J-Durchschnitt auf {fmt_de(c_row('S&P 500', 'wavg_implied_5y_ex_top10'))} % "
                 f"(10J: {fmt_de(c_row('S&P 500', 'wavg_implied_10y_ex_top10'))} %). "
                 f"Eine 40-%-Deckelung senkt den Index-Durchschnitt auf {fmt_de(c_row('S&P 500', 'wavg_implied_5y_cap40'))} % (5J) "
                 f"bzw. {fmt_de(c_row('S&P 500', 'wavg_implied_10y_cap40'))} % (10J); die Ergebnisse sind also stark von "
                 "wenigen hohen Einzel-Implieds getrieben, bleiben aber auch nach Winsorizing deutlich über der Makro-Brücke.")
    lines.append("")
    lines.append("## 3. Körbe: Pure Consumer, ex-Mag-7, Industrials")
    lines.append("")
    lines.append("**Methode.** `Pure Consumer` = Consumer Discretionary + Consumer Staples ohne AMZN und TSLA. "
                 "`S&P 500 ex Magnificent 7` entfernt AAPL, MSFT, NVDA, AMZN, GOOGL, GOOG, META und TSLA. "
                 "Zusätzlich sind Consumer Discretionary + Staples (alle bzw. nur ohne AMZN) als Referenz ausgewiesen. "
                 "Der Makro-Forecast und das Makro-Delta stammen aus dem Multi-Faktor-Modul "
                 "(`g_forecast` im 5-%-Szenario; `delta = implied − forecast`, gleicher Forecast für 5J und 10J). "
                 "Die Gewichte sind Indexgewichte; die Spalte `Gewicht im Index` zeigt, wie viel Prozent des S&P 500 der Korb ausmacht.")
    lines.append("")
    lines.append("| Scope | n | Gewicht im Index (%) | Implied 5J (%) | Makro-Forecast (%) | Delta 5J (pp) | Implied 10J (%) | Delta 10J (pp) | Anteil Delta > 0 (gewichtet, %) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in baskets.itertuples():
        lines.append(
            f"| {r.scope} | {r.n_companies} | {fmt_de(r.weight_pct_of_index)} | "
            f"{fmt_de(r.weighted_implied_5y_pct)} | {fmt_de(r.weighted_macro_forecast_pct)} | "
            f"{fmt_de(r.weighted_macro_delta_5y_pp)} | {fmt_de(r.weighted_implied_10y_pct)} | "
            f"{fmt_de(r.weighted_macro_delta_10y_pp)} | {fmt_de(r.share_delta_positive_5y_weighted_pct)} |"
        )
    lines.append("")
    lines.append("## 4. Normalisierte FCF-Marge (negative letzte TTM-Marge, u. a. CapEx-getrieben)")
    lines.append("")
    lines.append("**Methode.** Das Target-Margin-Modell greift im Hybridmodell nur bei negativer durchschnittlicher FCFF-Marge. "
                 "Titel mit positiver Durchschnittsmarge, aber negativer letzter TTM-Marge bleiben im normalen FCFF/EV; ihre "
                 "implizite Hürde hängt dann stark an der aktuell gedrückten Basismarge (z. B. AMZN nach hohen KI-CapEx). "
                 "Für diese Titel wird die Marge zusätzlich normalisiert: (a) **konstant** = TTM-Umsatz × Sektor-Zielmarge "
                 "(Mittelwert der positiven FCFF-Margen des Sektors, dieselbe Zielmarge wie im Target-Margin-Modul), gelöst mit "
                 "derselben FCFF/EV-Formel, gleichem WACC, 2,5 % Terminalwachstum und Mid-Year-Discounting; (b) **Rampe** = "
                 "Marge steigt linear von der letzten TTM-Marge auf die Sektor-Zielmarge über H Jahre (Target-Margin-Formel). "
                 "Alle übrigen Titel und die Baseline bleiben unverändert; die Normalisierung ist eine Sensitivitätsrechnung, "
                 "kein neuer Hauptmodellwert (die Baseline für AMZN bleibt bei 77,4 % / 38,6 %).")
    lines.append("")
    lines.append(f"**Trigger.** Modell `FCFF/EV (bestehend)`, `fcf_margin_base > 0` und `fcf_margin_last <= 0`: "
                 f"**{int(norm_flag.sum())} Titel** mit **{fmt_de(df.loc[norm_flag, 'weight_pct'].sum())} %** Indexgewicht. "
                 f"Davon sind **{int(capex_flag.sum())} Titel** mit **{fmt_de(df.loc[capex_flag, 'weight_pct'].sum())} %** Gewicht "
                 f"CapEx-getrieben (`capex_pct_last / capex_pct_base >= {CAPEX_RATIO_MIN}`); der Rest hat sinkende oder flache "
                 "CapEx-Quote und eine negative Marge aus anderen Gründen.")
    lines.append("")
    lines.append("### 4.1 AMZN")
    lines.append("")
    lines.append(f"AMZN (Gewicht {fmt_de(nm_amzn['weight_pct'])} %): FCF-Marge Ø TTM {fmt_de(nm_amzn['fcf_margin_base'] * 100)} %, "
                 f"letztes TTM {fmt_de(nm_amzn['fcf_margin_last'] * 100)} %; CapEx/Umsatz {fmt_de(nm_amzn['capex_pct_base'] * 100)} % "
                 f"im Ø der TTM-Fenster vs. {fmt_de(nm_amzn['capex_pct_last'] * 100)} % im letzten TTM-Fenster; "
                 f"EBIT-Marge {fmt_de(nm_amzn['ebit_margin_base'] * 100)} % vs. {fmt_de(nm_amzn['ebit_margin_last'] * 100)} %.")
    lines.append("")
    lines.append("| Szenario | FCF-Marge | 5J Implied (%) | 10J Implied (%) | Δ 5J (pp) | Δ 10J (pp) |")
    lines.append("|---|---|---:|---:|---:|---:|")
    lines.append(f"| Basis (FCFF/EV, Ø-TTM-Marge) | {fmt_de(nm_amzn['fcf_margin_base'] * 100)} % | "
                 f"{fmt_de(nm_amzn['g_5y'] * 100)} | {fmt_de(nm_amzn['g_10y'] * 100)} | – | – |")
    lines.append(f"| Normalisiert konstant (Sektor-Zielmarge) | {fmt_de(nm_amzn['target_margin'] * 100)} % | "
                 f"{fmt_de(nm_amzn['g_5y_norm_const'] * 100)} | {fmt_de(nm_amzn['g_10y_norm_const'] * 100)} | "
                 f"{fmt_de(nm_amzn['delta_5y_norm_const_pp'])} | {fmt_de(nm_amzn['delta_10y_norm_const_pp'])} |")
    lines.append(f"| Normalisiert Rampe (letzte TTM-Marge → Zielmarge) | {fmt_de(nm_amzn['fcf_margin_last'] * 100)} % → {fmt_de(nm_amzn['target_margin'] * 100)} % | "
                 f"{fmt_de(nm_amzn['g_5y_norm_ramp'] * 100)} | {fmt_de(nm_amzn['g_10y_norm_ramp'] * 100)} | "
                 f"{fmt_de(nm_amzn['delta_5y_norm_ramp_pp'])} | {fmt_de(nm_amzn['delta_10y_norm_ramp_pp'])} |")
    lines.append("")
    lines.append("### 4.2 Alle Titel mit negativer letzter TTM-Marge")
    lines.append("")
    lines.append("| Ticker | Gewicht (%) | CapEx-getrieben | FCF-Marge Ø (%) | FCF-Marge letztes TTM (%) | CapEx/Umsatz Ø → letztes TTM (%) | Zielmarge (%) | 5J Basis (%) | 5J konst (%) | 5J Rampe (%) | 10J Basis (%) | 10J konst (%) | 10J Rampe (%) |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in nm_company.iterrows():
        lines.append(
            f"| {r['ticker']} | {fmt_de(r['weight_pct'])} | {'ja' if r['capex_depressed_flag'] else 'nein'} | "
            f"{fmt_de(r['fcf_margin_base'] * 100)} | "
            f"{fmt_de(r['fcf_margin_last'] * 100)} | {fmt_de(r['capex_pct_base'] * 100)} → {fmt_de(r['capex_pct_last'] * 100)} | "
            f"{fmt_de(r['target_margin'] * 100)} | {fmt_de(r['g_5y'] * 100)} | {fmt_de(r['g_5y_norm_const'] * 100)} | "
            f"{fmt_de(r['g_5y_norm_ramp'] * 100)} | {fmt_de(r['g_10y'] * 100)} | {fmt_de(r['g_10y_norm_const'] * 100)} | "
            f"{fmt_de(r['g_10y_norm_ramp'] * 100)} |"
        )
    lines.append("")
    lines.append("### 4.3 Indexwirkung")
    lines.append("")
    lines.append("| Scope | n | Gewicht (%) | 5J Basis (%) | 5J konst (%) | 5J Rampe (%) | Δ 5J konst (pp) | 10J Basis (%) | 10J konst (%) | 10J Rampe (%) | Δ 10J konst (pp) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in nm_summary.itertuples(index=False):
        lines.append(
            f"| {r.group} | {r.n_titles} | {fmt_de(r.weight_pct)} | {fmt_de(r.wavg_implied_5y_base)} | "
            f"{fmt_de(r.wavg_implied_5y_norm_const)} | {fmt_de(r.wavg_implied_5y_norm_ramp)} | {fmt_de(r.delta_5y_const_pp)} | "
            f"{fmt_de(r.wavg_implied_10y_base)} | {fmt_de(r.wavg_implied_10y_norm_const)} | {fmt_de(r.wavg_implied_10y_norm_ramp)} | "
            f"{fmt_de(r.delta_10y_const_pp)} |"
        )
    lines.append("")
    nm_other = nm_company[~nm_company["ticker"].eq("AMZN")].nsmallest(2, "delta_5y_norm_const_pp")
    nm_other_txt = ", ".join(f"{r['ticker']} ({fmt_de(r['delta_5y_norm_const_pp'])} pp)" for _, r in nm_other.iterrows())
    nm_cap_idx_d5 = nm_cap["wavg_implied_5y_norm_const"] - nm_index["wavg_implied_5y_base"]
    nm_cap_idx_d10 = nm_cap["wavg_implied_10y_norm_const"] - nm_index["wavg_implied_10y_base"]
    lines.append(f"**Lesart.** Die Normalisierung senkt den Index-Durchschnitt von {fmt_de(nm_index['wavg_implied_5y_base'])} % auf "
                 f"{fmt_de(nm_index['wavg_implied_5y_norm_const'])} % (5J, Δ {fmt_de(nm_index['delta_5y_const_pp'])} pp; Rampe "
                 f"{fmt_de(nm_index['wavg_implied_5y_norm_ramp'])} %) bzw. von {fmt_de(nm_index['wavg_implied_10y_base'])} % auf "
                 f"{fmt_de(nm_index['wavg_implied_10y_norm_const'])} % (10J, Δ {fmt_de(nm_index['delta_10y_const_pp'])} pp; Rampe "
                 f"{fmt_de(nm_index['wavg_implied_10y_norm_ramp'])} %). Nur die CapEx-getriebene Teilmenge normalisiert: "
                 f"S&P 500 dann {fmt_de(nm_cap['wavg_implied_5y_norm_const'])} % (5J, Δ {fmt_de(nm_cap_idx_d5)} pp ggü. Basis) bzw. "
                 f"{fmt_de(nm_cap['wavg_implied_10y_norm_const'])} % (10J, Δ {fmt_de(nm_cap_idx_d10)} pp); "
                 f"gewichteter Durchschnitt der Teilmenge selbst {fmt_de(nm_cap['wavg_implied_5y_base'])} → "
                 f"{fmt_de(nm_cap['wavg_implied_5y_norm_const'])} % (5J). "
                 f"Den größten Einzelbeitrag liefert AMZN: {fmt_de(nm_amzn['g_5y'] * 100)} % → {fmt_de(nm_amzn['g_5y_norm_const'] * 100)} % (5J) "
                 f"bzw. {fmt_de(nm_amzn['g_10y'] * 100)} % → {fmt_de(nm_amzn['g_10y_norm_const'] * 100)} % (10J); die größten "
                 f"weiteren Rückgänge: {nm_other_txt}. Die hohe Indexhürde bleibt auch nach der Normalisierung bestehen. "
                 "Grenzen: Zielmarge und Rampe sind Annahmen (Sektor-Mittel, lineare Anpassung); die letzte TTM-Marge ist ein "
                 "Quartalswert; künftige CapEx-Pfade werden nicht explizit modelliert.")
    lines.append("")
    lines.append("## 5. Datenabdeckung und Grenzen")
    lines.append("")
    lines.append(f"- **SBC:** {n_ok} von 503 Workbooks liefern eine TTM-SBC-Position ({fmt_de(idx_all['weight_sbc_available_pct'])} % Indexgewicht). "
                 f"{n_norow} Workbooks enthalten die Zeile `Share-Based Compensation Expense` nicht, {n_nonconsec} haben Lücken "
                 f"(keine vier aufeinanderfolgenden Quartale) und {n_lt4} weniger als vier gültige Quartale. "
                 f"{n_unsolv} FCFF-Titel ({fmt_de(w_unsolv)} % Indexgewicht) haben nach SBC einen FCF ≤ 0 und werden nicht neu gelöst; "
                 "in den All-Titel-Zeilen bleiben sie unverändert, die Sleeve-Zeilen enthalten nur lösbare Titel. "
                 "Die SBC-Sensitivität ist eine statische TTM-Betrachtung (SBC wird einmalig vom Basis-FCF abgezogen); "
                 "explizite SBC-Pfad-Varianten über den Prognosehorizont stehen in `docs/sp500_sbc_path.md`.")
    lines.append("- **Target-Margin:** Bei bestehenden Target-Margin-Titeln bleibt die Zielmarge unverändert; nur die Startmarge "
                 "wird um den SBC-Anteil am Umsatz reduziert.")
    lines.append("- **Finanzwerte:** FCFE/Ke- und Shareholder-Yield/DDM-Titel bleiben unverändert (SBC-Abzug ist dort nicht modelliert).")
    lines.append("- **Konzentration:** ex-Top-10, Cap und Winsorizing sind Sensitivitätsrechnungen auf demselben Universum, keine "
                 "investierbaren Indizes. Perzentile beim Winsorizing sind ungewichtet über Titel.")
    lines.append("- **Körbe:** Die Körbe sind Ex-post-Teilmengen des S&P 500; die Gewichte innerhalb des Korbs sind nicht auf "
                 "einen eigenständigen Korb-Index renormalisiert (Indexgewichte werden für die gewichteten Kennzahlen verwendet).")
    lines.append("")
    lines.append("## 6. Dateien")
    lines.append("")
    lines.append("- `scripts/build_sp500_gap_checks.py` – reproduzierbares Skript.")
    lines.append("- `results/sp500/gap_checks/sp500_sbc_sensitivity.csv` – unternehmensspezifische SBC- und Re-Solve-Werte.")
    lines.append("- `results/sp500/gap_checks/sp500_sbc_sensitivity_summary.csv` – aggregierte SBC-Sensitivität.")
    lines.append("- `results/sp500/gap_checks/sp500_concentration_winsorizing.csv` – Konzentrations-/Winsorizing-Kennzahlen.")
    lines.append("- `results/sp500/gap_checks/sp500_gap_baskets.csv` – Korb-Kennzahlen.")
    lines.append("- `results/sp500/gap_checks/sp500_normalized_margin.csv` – normalisierte Marge je betroffenem Titel (konstant und Rampe).")
    lines.append("- `results/sp500/gap_checks/sp500_normalized_margin_summary.csv` – Indexwirkung der Normalisierung.")
    lines.append("- `results/sp500/gap_checks/sp500_gap_checks_report.json` – Validierung und Definitionen.")
    lines.append("")
    lines.append("Keine Anlageberatung.")
    lines.append("")
    DOC.write_text("\n".join(lines), encoding="utf-8")

    print(f"Wrote {OUT_DIR}")
    print(f"Wrote {DOC}")
    print("Headline check:", round(base5 * 100, 4), round(base10 * 100, 4), "vs summary", round(headline5 * 100, 4), round(headline10 * 100, 4))
    print("Baseline re-solve max abs diff:", max_val_diff)
    print("\nSBC summary:\n", sbc_summary[["group", "n_companies", "weight_used_pct", "wavg_implied_5y_base", "wavg_implied_5y_adj", "delta_5y_pp", "wavg_implied_10y_base", "wavg_implied_10y_adj", "delta_10y_pp"]].to_string(index=False))
    print("\nConcentration (S&P 500):\n", conc[conc.scope == "S&P 500"][["metric", "value", "unit"]].to_string(index=False))
    print("\nBaskets:\n", baskets[["scope", "n_companies", "weight_pct_of_index", "weighted_implied_5y_pct", "weighted_macro_forecast_pct", "weighted_macro_delta_5y_pp", "weighted_implied_10y_pct", "weighted_macro_delta_10y_pp"]].to_string(index=False))
    print("\nNormalized margin summary:\n", nm_summary[["group", "n_titles", "n_flagged", "weight_flagged_pct", "wavg_implied_5y_base", "wavg_implied_5y_norm_const", "wavg_implied_5y_norm_ramp", "wavg_implied_10y_base", "wavg_implied_10y_norm_const", "wavg_implied_10y_norm_ramp"]].to_string(index=False))


if __name__ == "__main__":
    main()
