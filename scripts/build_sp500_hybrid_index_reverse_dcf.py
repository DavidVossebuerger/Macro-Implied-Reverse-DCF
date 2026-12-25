#!/usr/bin/env python3
"""Hybrid S&P 500 Reverse DCF: alle 503 Titel abdecken.

Modelle:
- Nicht-Financials mit positiver FCFF-Marge: bestehendes FCFF/EV-Modell.
- Nicht-Financials mit negativer FCFF-Marge: Target-Margin-FCFF/EV.
- Financials mit positiver FCFE-Marge: FCFE/Ke gegen Marktkapitalisierung.
- Financials ohne positive FCFE: Aktionärsrendite-/DDM-Modell (Dividenden + Netto-Buybacks).

Terminal Growth: Default ist die GICS-Level-2-Sektor-TG je Titel
(`results/gics_level2_tg/sp500_sector_tg_company.csv`, 25 Industriegruppen).
Die feste TG von 2,5 % wird zusätzlich als Sensitivität in den Spalten
`g_5y_fixed_tg` / `g_10y_fixed_tg` ausgegeben.

Erzeugt:
- sp500_hybrid_index_company.csv
- sp500_hybrid_index_summary.csv
- sp500_hybrid_missing_resolved.csv
- sp500_hybrid_index_aux.pkl
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from scipy.optimize import brentq

import build_reverse_dcf_models as b

ROOT = Path(__file__).resolve().parent.parent
SUMMARY = ROOT / "results/sp500/sp500_reverse_dcf_summary.csv"
WEIGHTS = ROOT / "data/market/sp500_weights.csv"
CONSTITUENTS = ROOT / "data/constituents/sp500_constituents.csv"
FCFE_CACHE = ROOT / "data/sp500/fcfe_margins.csv"
MANIFEST = ROOT / "data/sp500/financials_manifest.csv"
MACRO_METRICS = ROOT / "results/sp500/sp500_macro_metrics.csv"
OLD_SUMMARY = ROOT / "results/sp500/sp500_index_reverse_dcf_summary.csv"
SECTOR_TG = ROOT / "results/gics_level2_tg/sp500_sector_tg_company.csv"

OUT_COMPANY = ROOT / "results/sp500/sp500_hybrid_index_company.csv"
OUT_SUMMARY = ROOT / "results/sp500/sp500_hybrid_index_summary.csv"
OUT_MISSING = ROOT / "results/sp500/sp500_hybrid_missing_resolved.csv"
OUT_AUX = ROOT / "results/sp500/sp500_hybrid_index_aux.pkl"

TG = 0.025
ERP = 0.05
BRIDGES = (0.015, 0.020, 0.025)
BASKETS = {
    "Konsum & Finanzen": ["Consumer Discretionary", "Consumer Staples", "Financials", "Health Care"],
    "B2B / Tech": ["Information Technology", "Industrials", "Communication Services"],
    "Andere": ["Energy", "Materials", "Utilities", "Real Estate"],
}


def pv_factor(g: float, rate: float, horizon: int, tg: float = TG) -> float:
    t = np.arange(1, horizon + 1, dtype=float)
    s = np.sum((1.0 + g) ** t * (1.0 + rate) ** (-(t - 0.5)))
    tv = ((1.0 + g) ** horizon) * (1.0 + tg) / ((rate - tg) * (1.0 + rate) ** (horizon - 0.5))
    return float(s + tv)


def robust_solve(f, lo: float = -0.5, hi: float = 1.0):
    """Brent mit Bracket-Erweiterung; Grid-Fallback laut AI-Vorgabe."""
    flo, fhi = f(lo), f(hi)
    if flo == 0:
        return lo, "OK"
    if fhi == 0:
        return hi, "OK"
    if flo * fhi < 0:
        try:
            return float(brentq(f, lo, hi, xtol=1e-11, rtol=1e-11, maxiter=300)), "OK"
        except Exception:
            pass
    # Bracket nach oben/unten erweitern
    if fhi < 0:
        prev, fprev = hi, fhi
        for nxt in (1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0):
            fn = f(nxt)
            if fn >= 0:
                try:
                    return float(brentq(f, prev, nxt, xtol=1e-11, rtol=1e-11, maxiter=300)), "OK_ERWEITERT"
                except Exception:
                    break
            prev, fprev = nxt, fn
    elif flo > 0:
        prev, fprev = lo, flo
        for nxt in (-0.7, -0.85, -0.95, -0.99, -0.995):
            fn = f(nxt)
            if fn <= 0:
                try:
                    return float(brentq(f, nxt, prev, xtol=1e-11, rtol=1e-11, maxiter=300)), "OK_ERWEITERT"
                except Exception:
                    break
            prev, fprev = nxt, fn
    # Grid-Fallback von -50% bis +200%
    grid = np.linspace(-0.5, 2.0, 251)
    vals = np.array([f(x) for x in grid], dtype=float)
    if np.any(vals == 0):
        ix = int(np.where(vals == 0)[0][0])
        return float(grid[ix]), "GRID_FALLBACK"
    ix = int(np.nanargmin(np.abs(vals)))
    status = "GRID_BOUNDARY" if ix in (0, len(grid) - 1) else "GRID_FALLBACK"
    return float(grid[ix]), status


def target_margin_pv(g: float, rev: float, m0: float, mt: float, wacc: float, horizon: int,
                     tg: float = TG) -> float:
    pv = 0.0
    for t in range(1, horizon + 1):
        margin = m0 + (mt - m0) * t / horizon
        pv += rev * (1.0 + g) ** t * margin / (1.0 + wacc) ** (t - 0.5)
    rev_h = rev * (1.0 + g) ** horizon
    pv += rev_h * mt * (1.0 + tg) / ((wacc - tg) * (1.0 + wacc) ** (horizon - 0.5))
    return pv


def load_payout_fields(ticker: str, manifest: dict):
    m = manifest[ticker]
    wb = openpyxl.load_workbook(ROOT / m["file"], read_only=True, data_only=True)
    dcf, cf = b.read_sheet(wb, "CASH_FLOW")
    wb.close()
    div = b.get(cf, "Common Share Dividends Paid")
    netcr = b.get(cf, "Net Issuance / (Repurchases) of Common Shares")
    rep = b.get(cf, "Repurchases of Common Shares")
    iss = b.get(cf, "Issuance of Common Shares")
    alt = np.where(np.isfinite(rep) | np.isfinite(iss),
                   np.nan_to_num(rep, nan=0.0) + np.nan_to_num(iss, nan=0.0), np.nan)
    net = np.where(np.isfinite(netcr), netcr, alt)
    has = np.isfinite(div) | np.isfinite(net)
    payout_q = np.where(has, -(np.nan_to_num(div, nan=0.0) + np.nan_to_num(net, nan=0.0)), np.nan)
    payout_ttm = b.ttm(payout_q)
    valid = np.isfinite(payout_ttm) & (payout_ttm > 0)
    base = float(np.mean(payout_ttm[valid])) if valid.any() else np.nan
    latest = float(payout_ttm[valid][-1]) if valid.any() else np.nan
    return base, latest, int(valid.sum())


def macro_benchmarks():
    m = pd.read_csv(MACRO_METRICS)
    md = dict(zip(m["metric"], m["value"].astype(float)))
    rows = []
    for h in (5, 10):
        us = md[f"us_pce_ex_foreign_travel_{h}y"]
        foreign = md[f"foreign_consumption_usd_{h}y"]
        rev = 0.60 * us + 0.40 * foreign
        b2b_rev = 0.5 * (md[f"us_nonresidential_investment_{h}y"] + md[f"world_gfcf_usd_{h}y"])
        rows.append({
            "horizon": h, "us": us, "foreign": foreign, "consumer_rev": rev,
            "consumer_fcf_low": rev + 0.015, "consumer_fcf_base": rev + 0.020,
            "consumer_fcf_high": rev + 0.025,
            "b2b_rev": b2b_rev, "b2b_fcf_low": b2b_rev + 0.015,
            "b2b_fcf_base": b2b_rev + 0.020, "b2b_fcf_high": b2b_rev + 0.025,
        })
    return pd.DataFrame(rows), md


def wavg(g: pd.Series, weights: pd.Series) -> float:
    ok = g.notna() & weights.notna() & (weights > 0)
    return float(np.average(g[ok], weights=weights[ok])) if ok.any() else np.nan


def main():
    s = pd.read_csv(SUMMARY)
    w = pd.read_csv(WEIGHTS)
    c = pd.read_csv(CONSTITUENTS)
    fb = pd.read_csv(FCFE_CACHE)
    s = s.merge(fb, on="ticker", how="left")
    s = s.merge(w[["symbol", "weight_pct"]], left_on="ticker", right_on="symbol", how="left")
    s = s.merge(c[["ticker", "sector"]], on="ticker", how="left")
    gtg = pd.read_csv(SECTOR_TG)[["ticker", "industry_group", "g_sector_tg_pct"]]
    s = s.merge(gtg, on="ticker", how="left")
    s["tg_sector"] = pd.to_numeric(s["g_sector_tg_pct"], errors="coerce") / 100.0
    s["tg"] = s["tg_sector"].fillna(TG)
    s["tg_source"] = np.where(s["tg_sector"].notna(), "GICS Level 2 industry group", "Fallback 2.5%")
    assert s["tg"].notna().all(), "Missing TG for some tickers"
    s["ev_usd_m"] = s["market_cap_usd_m"] + s["net_debt_usd_m"]
    s["base_revenue_ttm_usd_m"] = s["base_revenue_ttm_usd_m"].astype(float)
    s["base_fcff_usd_m"] = s["base_revenue_ttm_usd_m"] * s["fcf_margin_base"]
    s["base_fcfe_usd_m"] = s["base_revenue_ttm_usd_m"] * s["fcfe_margin_base"]
    rf = float(s["rf"].dropna().iloc[0])
    erp = float(s["erp"].dropna().iloc[0])
    ke_uni = rf + erp
    manifest = pd.read_csv(MANIFEST).set_index("ticker").to_dict("index")

    pos = s[s["fcf_margin_base"] > 0]
    tm_mean = pos.groupby("sector")["fcf_margin_base"].mean()
    tm_med = pos.groupby("sector")["fcf_margin_base"].median()
    tm_p75 = pos.groupby("sector")["fcf_margin_base"].quantile(0.75)
    overall_mean = float(pos["fcf_margin_base"].mean())
    s["target_margin"] = s["sector"].map(tm_mean).fillna(overall_mean)
    s["target_margin_median"] = s["sector"].map(tm_med).fillna(overall_mean)
    s["target_margin_p75"] = s["sector"].map(tm_p75).fillna(overall_mean)

    isfin = s["sector"].eq("Financials")
    has_pos_fcff = s["fcf_margin_base"].gt(0) & s["base_revenue_ttm_usd_m"].gt(0)
    has_pos_fcfe = s["fcfe_margin_base"].gt(0) & s["base_revenue_ttm_usd_m"].gt(0)
    s["old_status"] = s["status"]
    s["model"] = np.select(
        [~isfin & has_pos_fcff, ~isfin & ~has_pos_fcff, isfin & has_pos_fcfe],
        ["FCFF/EV (bestehend)", "Target-Margin FCFF/EV", "FCFE/Ke (Financials)"],
        default="Shareholder Yield/DDM (Financials)",
    )
    for col in ["g_5y", "g_10y", "g_5y_fixed_tg", "g_10y_fixed_tg", "solve_status_5y", "solve_status_10y",
                "g5_tm_median", "g10_tm_median", "g5_tm_p75", "g10_tm_p75",
                "payout_base_usd_m", "payout_latest_usd_m", "payout_windows", "payout_yield", "model_note"]:
        s[col] = np.nan if col not in ("solve_status_5y", "solve_status_10y", "model_note") else ""

    target_rows = s["model"].eq("Target-Margin FCFF/EV")
    for i, r in s.iterrows():
        model = r["model"]
        tg = float(r["tg"])
        if model == "FCFF/EV (bestehend)":
            base, target, rate = r["base_fcff_usd_m"], r["ev_usd_m"], r["wacc"]
            for h in (5, 10):
                g, st = robust_solve(lambda x, h=h, base=base, target=target, rate=rate, tg=tg:
                                     base * pv_factor(x, rate, h, tg) - target)
                gf, _ = robust_solve(lambda x, h=h, base=base, target=target, rate=rate:
                                     base * pv_factor(x, rate, h, TG) - target)
                s.at[i, f"g_{h}y"], s.at[i, f"solve_status_{h}y"] = g, st
                s.at[i, f"g_{h}y_fixed_tg"] = gf
            s.at[i, "model_note"] = f"FCFF/EV, WACC {rate:.2%}, TG {tg:.2%} ({r['industry_group']})"
        elif model == "Target-Margin FCFF/EV":
            rev, m0, mt, wacc = r["base_revenue_ttm_usd_m"], r["fcf_margin_base"], r["target_margin"], r["wacc"]
            for h in (5, 10):
                g, st = robust_solve(lambda x, h=h, rev=rev, m0=m0, mt=mt, wacc=wacc, tg=tg:
                                     target_margin_pv(x, rev, m0, mt, wacc, h, tg) - r["ev_usd_m"])
                gf, _ = robust_solve(lambda x, h=h, rev=rev, m0=m0, mt=mt, wacc=wacc:
                                     target_margin_pv(x, rev, m0, mt, wacc, h, TG) - r["ev_usd_m"])
                s.at[i, f"g_{h}y"], s.at[i, f"solve_status_{h}y"] = g, st
                s.at[i, f"g_{h}y_fixed_tg"] = gf
                for scen, colg, colm in [("median", "g5_tm_median" if h == 5 else "g10_tm_median", "target_margin_median"),
                                         ("p75", "g5_tm_p75" if h == 5 else "g10_tm_p75", "target_margin_p75")]:
                    mt2 = r[colm]
                    g2, _ = robust_solve(lambda x, h=h, rev=rev, m0=m0, mt=mt2, wacc=wacc, tg=tg:
                                         target_margin_pv(x, rev, m0, mt2, wacc, h, tg) - r["ev_usd_m"])
                    s.at[i, colg] = g2
            s.at[i, "model_note"] = f"Zielmarge {mt:.2%} (Sektor-Durchschnitt positive FCFF-Marge); WACC {wacc:.2%}, TG {tg:.2%}"
        elif model == "FCFE/Ke (Financials)":
            base, target, rate = r["base_fcfe_usd_m"], r["market_cap_usd_m"], r["ke"]
            for h in (5, 10):
                g, st = robust_solve(lambda x, h=h, base=base, target=target, rate=rate, tg=tg:
                                     base * pv_factor(x, rate, h, tg) - target)
                gf, _ = robust_solve(lambda x, h=h, base=base, target=target, rate=rate:
                                     base * pv_factor(x, rate, h, TG) - target)
                s.at[i, f"g_{h}y"], s.at[i, f"solve_status_{h}y"] = g, st
                s.at[i, f"g_{h}y_fixed_tg"] = gf
            s.at[i, "model_note"] = f"FCFE/Ke {rate:.2%}; FCFE-Marge {r['fcfe_margin_base']:.2%}, TG {tg:.2%}"
        else:
            base, latest, nwin = load_payout_fields(r["ticker"], manifest)
            target, rate = r["market_cap_usd_m"], r["ke"]
            s.at[i, "payout_base_usd_m"] = base
            s.at[i, "payout_latest_usd_m"] = latest
            s.at[i, "payout_windows"] = nwin
            s.at[i, "payout_yield"] = base / target if target else np.nan
            for h in (5, 10):
                g, st = robust_solve(lambda x, h=h, base=base, target=target, rate=rate, tg=tg:
                                     base * pv_factor(x, rate, h, tg) - target if np.isfinite(base) and base > 0 else 1.0)
                gf, _ = robust_solve(lambda x, h=h, base=base, target=target, rate=rate:
                                     base * pv_factor(x, rate, h, TG) - target if np.isfinite(base) and base > 0 else 1.0)
                s.at[i, f"g_{h}y"], s.at[i, f"solve_status_{h}y"] = g, st
                s.at[i, f"g_{h}y_fixed_tg"] = gf
            s.at[i, "model_note"] = f"Aktionärsrendite/DDM: Dividenden + Netto-Buybacks, Ke {rate:.2%}, Yield {base/target:.2%}, TG {tg:.2%}" if np.isfinite(base) and target else "keine Aktionärsrendite"

    # aggregierte Kennzahlen
    macro, md = macro_benchmarks()
    summary = []
    def add(metric, value, unit="%", note=""):
        summary.append({"metric": metric, "value": value, "unit": unit, "note": note})

    add("n_titles", len(s), "count", "S&P 500 Universum")
    add("hybrid_weight_coverage_pct", s["weight_pct"].sum(), "%", "Hybrid-Abdeckung nach Indexgewicht")
    add("hybrid_solved_5y", int(s["g_5y"].notna().sum()), "count", "Titel mit 5J-Implied")
    add("hybrid_solved_10y", int(s["g_10y"].notna().sum()), "count", "Titel mit 10J-Implied")
    add("hybrid_wavg_5y", wavg(s["g_5y"], s["weight_pct"]), "%", "Marktkapitalisierungsgewichteter Hybrid-Durchschnitt")
    add("hybrid_wavg_10y", wavg(s["g_10y"], s["weight_pct"]), "%", "Marktkapitalisierungsgewichteter Hybrid-Durchschnitt")
    add("hybrid_median_5y", float(s["g_5y"].median()), "%", "Median der Einzel-Implieds")
    add("hybrid_median_10y", float(s["g_10y"].median()), "%", "Median der Einzel-Implieds")
    add("tg_weighted", wavg(s["tg"], s["weight_pct"]), "%", "Gewichtete Terminal Growth (GICS-Level-2-Sektor-TG, Default)")
    add("tg_min", float(s["tg"].min()), "%", "Minimum Sektor-TG")
    add("tg_max", float(s["tg"].max()), "%", "Maximum Sektor-TG")
    add("hybrid_wavg_5y_fixed_tg", wavg(s["g_5y_fixed_tg"], s["weight_pct"]), "%", "Sensitivität: feste TG 2,5 %")
    add("hybrid_wavg_10y_fixed_tg", wavg(s["g_10y_fixed_tg"], s["weight_pct"]), "%", "Sensitivität: feste TG 2,5 %")
    add("hybrid_median_5y_fixed_tg", float(s["g_5y_fixed_tg"].median()), "%", "Sensitivität: feste TG 2,5 %")
    add("hybrid_median_10y_fixed_tg", float(s["g_10y_fixed_tg"].median()), "%", "Sensitivität: feste TG 2,5 %")
    add("rf", rf, "%", "10Y US Treasury")
    add("erp", erp, "%", "Annahme")
    add("ke_uniform", ke_uni, "%", "rf + 1,0 × ERP")
    add("terminal_growth", TG, "%", "Perpetuity Growth, Mid-Year-Discounting")

    model_rows = []
    for model_name, g in s.groupby("model", sort=False):
        v5, v10 = g["g_5y"].dropna(), g["g_10y"].dropna()
        model_rows.append({
            "model": model_name, "n": len(g), "weight_pct": float(g["weight_pct"].sum()),
            "mcap_tn": float(g["market_cap_usd_m"].sum() / 1e6), "ev_tn": float(g["ev_usd_m"].sum() / 1e6),
            "solved_5y": int(g["g_5y"].notna().sum()), "solved_10y": int(g["g_10y"].notna().sum()),
            "wavg_5y": wavg(g["g_5y"], g["weight_pct"]), "wavg_10y": wavg(g["g_10y"], g["weight_pct"]),
            "median_5y": float(g["g_5y"].median()), "median_10y": float(g["g_10y"].median()),
            "min_10y": float(g["g_10y"].min()), "max_10y": float(g["g_10y"].max()),
            "grid_fallbacks": int(g["solve_status_10y"].astype(str).str.contains("GRID").sum()),
            "note": {
                "FCFF/EV (bestehend)": "Bestehende Einzelmodelle; positive FCFF-Marge; Ziel EV.",
                "Target-Margin FCFF/EV": "Negative FCFF-Marge; Marge rampt über H Jahre auf Sektor-Durchschnitt positiver FCFF-Margen; Ziel EV.",
                "FCFE/Ke (Financials)": "Finanzwerte mit positiver FCFE-Marge; CFO − CapEx; Ziel Marktkapitalisierung; Ke.",
                "Shareholder Yield/DDM (Financials)": "Finanzwerte ohne positive FCFE; TTM-Dividenden + Netto-Buybacks; Ziel Marktkapitalisierung; Ke.",
            }.get(model_name, ""),
        })
    models = pd.DataFrame(model_rows)
    for r in models.itertuples(index=False):
        add(f"model_{r.model}_n", r.n, "count", r.note)
        add(f"model_{r.model}_weight_pct", r.weight_pct, "%", r.note)
        add(f"model_{r.model}_wavg_5y", r.wavg_5y, "%", r.note)
        add(f"model_{r.model}_wavg_10y", r.wavg_10y, "%", r.note)

    # erweitertes FCFE-Index-Aggregat (alle positiven FCFE-Titel)
    fe_all = s[has_pos_fcfe].copy()
    base = fe_all["base_fcfe_usd_m"].to_numpy(float)
    tg_fe = fe_all["tg"].to_numpy(float)
    target = float(fe_all["market_cap_usd_m"].sum())
    def fe_f(g, h):
        return float(np.sum(base * np.array([pv_factor(g, ke_uni, h, t) for t in tg_fe]))) - target
    ext = {}
    for h in (5, 10):
        g, st = robust_solve(lambda x, h=h: fe_f(x, h))
        ext[h] = g
        add(f"ext_fcfe_uniform_ke_{h}y", g, "%", f"Alle positiven FCFE-Titel ({len(fe_all)}, {fe_all['weight_pct'].sum():.2f}% Gewicht); einheitliche Ke")
    add("ext_fcfe_n", len(fe_all), "count", "Positive FCFE-Marge")
    add("ext_fcfe_weight_pct", float(fe_all["weight_pct"].sum()), "%", "Gewicht")

    # Altvergleich
    old = pd.read_csv(OLD_SUMMARY) if OLD_SUMMARY.exists() else pd.DataFrame()
    old_d = dict(zip(old["metric"], old["value"])) if len(old) else {}
    old_ok = s["old_status"].eq("OK")
    old_fe = old_ok & has_pos_fcfe
    add("old_fcff_ok_n", int(old_ok.sum()), "count", "Baseline")
    add("old_fcff_ok_weight_pct", float(s.loc[old_ok, "weight_pct"].sum()), "%", "Baseline")
    add("old_fcfe_n", int(old_fe.sum()), "count", "Baseline (nur OK + positive FCFE)")
    add("old_fcfe_weight_pct", float(s.loc[old_fe, "weight_pct"].sum()), "%", "Baseline")
    add("new_missing_resolved_n", int(s["old_status"].ne("OK").sum()), "count", "Zuvor 76 Titel ohne FCFF-Lösung")
    add("new_missing_resolved_weight_pct", float(s.loc[s["old_status"].ne("OK"), "weight_pct"].sum()), "%", "Zuvor 9,20% Indexgewicht")
    add("new_missing_resolved_solved_10y", int(s.loc[s["old_status"].ne("OK"), "g_10y"].notna().sum()), "count", "Gelöste Titel der alten Lücke")

    # Makro-Lücken
    for h in (5, 10):
        mr = macro[macro.horizon == h].iloc[0]
        hg = wavg(s["g_5y" if h == 5 else "g_10y"], s["weight_pct"])
        add(f"macro_consumer_fcf_low_{h}y", mr.consumer_fcf_low, "%", "Makro-Brücke 60/40 +1,5%")
        add(f"macro_consumer_fcf_base_{h}y", mr.consumer_fcf_base, "%", "Makro-Brücke 60/40 +2,0%")
        add(f"macro_consumer_fcf_high_{h}y", mr.consumer_fcf_high, "%", "Makro-Brücke 60/40 +2,5%")
        add(f"gap_hybrid_vs_macro_low_{h}y", (hg - mr.consumer_fcf_low) * 100, "pp", "Hybrid minus Makro unten")
        add(f"gap_hybrid_vs_macro_base_{h}y", (hg - mr.consumer_fcf_base) * 100, "pp", "Hybrid minus Makro Basis")
        add(f"gap_hybrid_vs_macro_high_{h}y", (hg - mr.consumer_fcf_high) * 100, "pp", "Hybrid minus Makro oben")

    # Target-Margin-Sensitivität (gesamter Index und Target-Sleeve)
    tm_sens = []
    base_hybrid = {h: wavg(s["g_5y" if h == 5 else "g_10y"], s["weight_pct"]) for h in (5, 10)}
    for scen, c5, c10 in [("Sektor-Durchschnitt (Basis)", "g_5y", "g_10y"),
                          ("Sektor-Median", "g5_tm_median", "g10_tm_median"),
                          ("Sektor-75%-Quantil", "g5_tm_p75", "g10_tm_p75")]:
        t = s[target_rows]
        w5, w10 = wavg(t[c5], t["weight_pct"]), wavg(t[c10], t["weight_pct"])
        total5 = np.nansum(s["weight_pct"] * s["g_5y"].where(~target_rows, s[c5])) / s["weight_pct"].sum()
        total10 = np.nansum(s["weight_pct"] * s["g_10y"].where(~target_rows, s[c10])) / s["weight_pct"].sum()
        tm_sens.append({"scenario": scen, "target_wavg_5y": w5, "target_wavg_10y": w10,
                        "hybrid_wavg_5y": total5, "hybrid_wavg_10y": total10})
    tm_sens = pd.DataFrame(tm_sens)
    for row in tm_sens.itertuples(index=False):
        add(f"tm_sens_target_10y_{row.scenario}", row.target_wavg_10y, "%", "Target-Margin-Sleeve")
        add(f"tm_sens_hybrid_10y_{row.scenario}", row.hybrid_wavg_10y, "%", "Gesamter Hybrid-Index")

    # Baskets
    s["basket"] = ""
    for bname, secs in BASKETS.items():
        s.loc[s["sector"].isin(secs), "basket"] = bname
    basket_rows = []
    for bname in BASKETS:
        g = s[s["basket"] == bname]
        mr5 = macro[macro.horizon == 5].iloc[0]
        mr10 = macro[macro.horizon == 10].iloc[0]
        if bname == "Konsum & Finanzen":
            lo5, hi5, lo10, hi10 = mr5.consumer_fcf_low, mr5.consumer_fcf_high, mr10.consumer_fcf_low, mr10.consumer_fcf_high
        elif bname == "B2B / Tech":
            lo5, hi5, lo10, hi10 = mr5.b2b_fcf_low, mr5.b2b_fcf_high, mr10.b2b_fcf_low, mr10.b2b_fcf_high
        else:
            lo5 = hi5 = lo10 = hi10 = np.nan
        w5, w10 = wavg(g["g_5y"], g["weight_pct"]), wavg(g["g_10y"], g["weight_pct"])
        basket_rows.append({
            "basket": bname, "n": len(g), "weight_pct": float(g["weight_pct"].sum()),
            "mcap_tn": float(g["market_cap_usd_m"].sum() / 1e6),
            "hybrid_wavg_5y": w5, "hybrid_wavg_10y": w10,
            "macro_low_5y": lo5, "macro_high_5y": hi5, "macro_low_10y": lo10, "macro_high_10y": hi10,
            "gap_low_10y_pp": (w10 - lo10) * 100 if np.isfinite(lo10) else np.nan,
            "gap_high_10y_pp": (w10 - hi10) * 100 if np.isfinite(hi10) else np.nan,
        })
    baskets = pd.DataFrame(basket_rows)

    # Missing 76 aufgelöst
    miss = s[s["old_status"].ne("OK")].copy()
    miss_out = miss[["ticker", "company", "sector", "weight_pct", "old_status", "model", "model_note",
                     "fcf_margin_base", "fcfe_margin_base", "target_margin", "payout_base_usd_m", "payout_yield",
                     "g_5y", "g_10y", "solve_status_5y", "solve_status_10y"]].sort_values("weight_pct", ascending=False)

    company_cols = [
        "ticker", "company", "sector", "basket", "weight_pct", "market_cap_usd_m", "ev_usd_m", "status", "old_status",
        "model", "model_note", "fcf_margin_base", "fcfe_margin_base", "base_revenue_ttm_usd_m",
        "base_fcff_usd_m", "base_fcfe_usd_m", "target_margin", "payout_base_usd_m", "payout_yield", "payout_windows",
        "ke", "wacc", "implied_5y_cagr", "g_5y", "g_10y", "solve_status_5y", "solve_status_10y",
        "target_margin_median", "target_margin_p75", "g5_tm_median", "g10_tm_median", "g5_tm_p75", "g10_tm_p75",
        "industry_group", "g_sector_tg_pct", "tg", "tg_source", "g_5y_fixed_tg", "g_10y_fixed_tg",
        "notes", "file",
    ]
    s[company_cols].to_csv(OUT_COMPANY, index=False, encoding="utf-8-sig")
    pd.DataFrame(summary).to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
    miss_out.to_csv(OUT_MISSING, index=False, encoding="utf-8-sig")

    aux = {"models": models, "baskets": baskets, "macro": macro, "md": md, "tm_sens": tm_sens,
           "summary": pd.DataFrame(summary), "old": old_d, "rf": rf, "erp": erp, "ke_uni": ke_uni,
           "ext_fcfe": ext}
    with open(OUT_AUX, "wb") as f:
        pickle.dump(aux, f)

    print("Hybrid coverage:", len(s), f"{s['weight_pct'].sum():.2f}%")
    print("TG weighted (sector): %.4f%%" % (wavg(s['tg'], s['weight_pct']) * 100))
    print("Hybrid wavg 5y/10y (sector TG): %.4f%% / %.4f%%" % (wavg(s['g_5y'], s['weight_pct']) * 100, wavg(s['g_10y'], s['weight_pct']) * 100))
    print("Hybrid wavg 5y/10y (fixed TG 2.5%%): %.4f%% / %.4f%%" % (wavg(s['g_5y_fixed_tg'], s['weight_pct']) * 100, wavg(s['g_10y_fixed_tg'], s['weight_pct']) * 100))
    print("\nModelle:\n", models[['model', 'n', 'weight_pct', 'solved_5y', 'solved_10y', 'wavg_5y', 'wavg_10y', 'median_10y', 'min_10y', 'max_10y', 'grid_fallbacks']].to_string(index=False))
    print("\nAlte 76 Titel gelöst:", len(miss), f"{miss['weight_pct'].sum():.2f}%", "solved10", int(miss['g_10y'].notna().sum()))
    print("\nBaskets:\n", baskets[['basket', 'n', 'weight_pct', 'hybrid_wavg_5y', 'hybrid_wavg_10y', 'macro_low_10y', 'macro_high_10y']].to_string(index=False))
    print("\nTarget-Margin-Sensitivität:\n", tm_sens.to_string(index=False))
    print("Extended FCFE uniform Ke 5y/10y:", ext)
    print("Wrote:", OUT_COMPANY, OUT_SUMMARY, OUT_MISSING)


if __name__ == "__main__":
    main()
