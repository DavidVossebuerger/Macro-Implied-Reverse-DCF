#!/usr/bin/env python3
"""S&P 500: Index-level Reverse DCF (FCFE/FCFF) und Makro-Benchmark.

Erzeugt:
- sp500_index_reverse_dcf_company.csv
- sp500_index_reverse_dcf_summary.csv
- sp500_macro_metrics.csv
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from scipy.optimize import brentq

import build_reverse_dcf_models as b

ROOT = Path(__file__).resolve().parent
SUMMARY = ROOT / "sp500_reverse_dcf_summary.csv"
WEIGHTS = ROOT / "data/market/sp500_weights.csv"
CONSTITUENTS = ROOT / "sp500_constituents.csv"
FCFE_CACHE = ROOT / "data/sp500/fcfe_margins.csv"
MACRO = ROOT / "data/macro"
OUT_COMPANY = ROOT / "sp500_index_reverse_dcf_company.csv"
OUT_SUMMARY = ROOT / "sp500_index_reverse_dcf_summary.csv"
OUT_MACRO = ROOT / "sp500_macro_metrics.csv"

TG = 0.025
ERP = 0.05
BASE_W_US = 0.60
BRIDGE_LOW, BRIDGE_BASE, BRIDGE_HIGH = 0.015, 0.020, 0.025
SECTORS_BASKET = {
    "Konsum & Finanzen": ["Consumer Discretionary", "Consumer Staples", "Financials", "Health Care"],
    "B2B / Tech": ["Information Technology", "Industrials", "Communication Services"],
    "Andere": ["Energy", "Materials", "Utilities", "Real Estate"],
}


def cagr_series(series: pd.Series, years: int) -> float:
    s = series.dropna()
    if len(s) <= years or s.iloc[-1] <= 0 or s.iloc[-1 - years] <= 0:
        return np.nan
    return (s.iloc[-1] / s.iloc[-1 - years]) ** (1.0 / years) - 1.0


def cagr_bea(series, years_list, end_year: int, n: int) -> float:
    idx = {str(y): i for i, y in enumerate(years_list)}
    y0, y1 = str(end_year - n), str(end_year)
    if y0 not in idx or y1 not in idx:
        return np.nan
    v0, v1 = float(series[idx[y0]]), float(series[idx[y1]])
    if v0 <= 0 or v1 <= 0:
        return np.nan
    return (v1 / v0) ** (1.0 / n) - 1.0


def parse_bea_table(path: Path, sheet: str):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = list(wb[sheet].iter_rows(values_only=True))
    wb.close()
    hdr_i = next(i for i, r in enumerate(rows) if r and r[0] == "Line")
    hdr = rows[hdr_i]
    years = [str(x).strip() for x in hdr[3:] if x is not None]
    data, labels = {}, {}
    for r in rows[hdr_i + 1:]:
        if not r or r[0] is None:
            continue
        vals = []
        for v in r[3:3 + len(years)]:
            try:
                vals.append(float(v))
            except Exception:
                vals.append(np.nan)
        line = str(r[0]).strip()
        data[line] = np.array(vals)
        labels[line] = str(r[1]).strip() if r[1] else ""
    return years, data, labels


def compute_fcfe_margins():
    if FCFE_CACHE.exists():
        return pd.read_csv(FCFE_CACHE)
    manifest = list(pd.read_csv(ROOT / "data/sp500/financials_manifest.csv").to_dict("records"))
    rows = []
    for m in manifest:
        t = m["ticker"]
        wb = openpyxl.load_workbook(ROOT / m["file"], read_only=True, data_only=True)
        dcf, cf = b.read_sheet(wb, "CASH_FLOW")
        dinc, inc = b.read_sheet(wb, "INCOME_STATEMENT")
        wb.close()
        rev = b.get(inc, "Total Revenues")
        if not np.isfinite(rev).any():
            rev = b.get(inc, "Total Revenues Before Provision for Credit Losses")
        cfo = b.get(cf, "Cash from Operating Activities")
        cap = b.get(cf, "Capital Expenditure")
        cap = np.where(np.isfinite(cap), np.abs(cap), np.nan)
        fcfe = np.where(np.isfinite(cfo) & np.isfinite(cap), cfo - cap, np.nan)
        fcfe = b.align_to_dates(fcfe, dcf, dinc)
        rev_ttm, fcfe_ttm = b.ttm(rev), b.ttm(fcfe)
        valid = np.isfinite(rev_ttm) & np.isfinite(fcfe_ttm) & (rev_ttm > 0)
        margin = float(np.mean(fcfe_ttm[valid] / rev_ttm[valid])) if valid.any() else np.nan
        rows.append({"ticker": t, "fcfe_margin_base": margin, "n_fcfe_windows": int(valid.sum())})
    df = pd.DataFrame(rows)
    df.to_csv(FCFE_CACHE, index=False)
    return df


def pv_factor(g: float, rate: float, horizon: int, tg: float = TG) -> float:
    t = np.arange(1, horizon + 1, dtype=float)
    s = np.sum((1.0 + g) ** t * (1.0 + rate) ** (-(t - 0.5)))
    tv = ((1.0 + g) ** horizon) * (1.0 + tg) / ((rate - tg) * (1.0 + rate) ** (horizon - 0.5))
    return float(s + tv)


def solve_uniform(df: pd.DataFrame, base_col: str, target_col: str, rate_col: str,
                  horizon: int, tg: float = TG):
    df = df.dropna(subset=[base_col, target_col, rate_col])
    base = df[base_col].to_numpy(float)
    target = float(df[target_col].sum())
    rates = df[rate_col].to_numpy(float)
    if len(base) == 0 or target <= 0 or np.any(rates <= tg) or np.sum(base) <= 0:
        return np.nan

    def f(g):
        return float(np.sum([pv_factor(g, r, horizon, tg) * b for b, r in zip(base, rates)])) - target

    lo, hi = -0.99, 0.5
    flo = f(lo)
    fhi = f(hi)
    while fhi < 0 and hi < 20:
        hi *= 1.5
        fhi = f(hi)
    if flo > 0 or fhi < 0:
        return np.nan
    try:
        return float(brentq(f, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=300))
    except Exception:
        return np.nan


def solve_one(base_cf: float, target: float, rate: float, horizon: int, tg: float = TG):
    if not np.isfinite(base_cf) or not np.isfinite(target) or not np.isfinite(rate):
        return np.nan
    if base_cf <= 0 or target <= 0 or rate <= tg:
        return np.nan

    def f(g):
        return base_cf * pv_factor(g, rate, horizon, tg) - target

    lo, hi = -0.99, 0.5
    flo, fhi = f(lo), f(hi)
    while fhi < 0 and hi < 20:
        hi *= 1.5
        fhi = f(hi)
    if flo > 0 or fhi < 0:
        return np.nan
    try:
        return float(brentq(f, lo, hi, xtol=1e-10, rtol=1e-10, maxiter=200))
    except Exception:
        return np.nan


def load_macro():
    y1, d1, l1 = parse_bea_table(MACRO / "BEA_Section1All_xls.xlsx", "T10105-A")
    y2, d2, l2 = parse_bea_table(MACRO / "BEA_Section2All_xls.xlsx", "T20505-A")
    end_year = int(y2[-1])
    pce = pd.Series(d2["1"], index=[int(y) for y in y2])
    ftravel = pd.Series(d2["129"], index=[int(y) for y in y2])
    pce_ex_ft = pce - ftravel
    gdp = pd.Series(d1["1"], index=[int(y) for y in y1])
    nonres = pd.Series(d1["9"], index=[int(y) for y in y1])
    imports = pd.Series(d1["19"], index=[int(y) for y in y1])

    raw = json.load(open(MACRO / "worldbank_raw.json", encoding="utf-8"))

    def wb(key):
        j = raw[key]
        rows = [x for x in j[1] if x["value"] is not None]
        return pd.Series({int(x["date"]): float(x["value"]) for x in rows}).sort_index()

    world_cons = wb("WLD:NE.CON.PRVT.CD")
    us_cons = wb("USA:NE.CON.PRVT.CD")
    foreign_cons = (world_cons - us_cons).dropna()
    world_gfcf = wb("WLD:NE.GDI.FTOT.CD")
    world_gdp = wb("WLD:NY.GDP.MKTP.CD")

    dxy = pd.read_csv(MACRO / "dxy.csv", parse_dates=["Date"]).set_index("Date")["Close"].dropna()
    dxy_growth = {}
    for n in (5, 10):
        cutoff = dxy.index.max() - pd.Timedelta(days=365 * n)
        hist = dxy.loc[:cutoff]
        dxy_growth[n] = (dxy.iloc[-1] / hist.iloc[-1]) ** (1.0 / n) - 1.0 if len(hist) else np.nan

    metrics = []
    def add(name, value, unit, source, note=""):
        metrics.append({"metric": name, "value": value, "unit": unit, "source": source, "note": note})

    for n in (5, 10):
        add(f"us_pce_nominal_{n}y", cagr_bea(d2["1"], y2, end_year, n), "%", "BEA NIPA 2.5.5A",
            f"Annualisierte nominale PCE-Veränderung {end_year-n}–{end_year}")
        add(f"us_pce_ex_foreign_travel_{n}y", cagr_series(pce_ex_ft, n), "%", "BEA NIPA 2.5.5A",
            "Nominale PCE ohne 'Foreign travel by U.S. residents' (Linie 129)")
        add(f"foreign_consumption_usd_{n}y", cagr_series(foreign_cons, n), "%", "World Bank API",
            "Haushaltskonsum Welt ex USA in laufenden USD; enthält FX-Effekte")
        add(f"world_gfcf_usd_{n}y", cagr_series(world_gfcf, n), "%", "World Bank API",
            "Bruttoanlageinvestitionen Welt in laufenden USD")
        add(f"us_nonresidential_investment_{n}y", cagr_bea(d1["9"], y1, int(y1[-1]), n), "%", "BEA NIPA 1.1.5A",
            "Nominale private nonresidential fixed investment USA")
        add(f"us_imports_{n}y", cagr_bea(d1["19"], y1, int(y1[-1]), n), "%", "BEA NIPA 1.1.5A",
            "Nominale Importe Güter und Dienstleistungen USA")
        add(f"dxy_change_{n}y", dxy_growth[n], "%", "Yahoo Finance DX-Y.NYB",
            "Annualisierte USD-Index-Veränderung (positiv = starker Dollar)")
        add(f"world_gdp_usd_{n}y", cagr_series(world_gdp, n), "%", "World Bank API",
            "Welt-BIP in laufenden USD")

    add("us_foreign_travel_share_pce_latest", float(ftravel.iloc[-1] / pce.iloc[-1]), "%", "BEA NIPA 2.5.5A",
        f"Foreign travel by U.S. residents {end_year} / PCE")
    add("us_imports_share_pce_latest", float(imports.iloc[-1] / pce.iloc[-1]), "%", "BEA NIPA 1.1.5A/2.5.5A",
        "Importe Güter und Dienstleistungen / PCE; nur Diagnose, kein direkter Abzug wegen fehlender Consumer-Split")

    mdf = pd.DataFrame(metrics)
    # convenience dict
    md = {r.metric: r.value for r in mdf.itertuples(index=False)}
    source = pd.DataFrame([{"source": "BEA", "latest_year": end_year, "file": "data/macro/BEA_Section1All_xls.xlsx & Section2All_xls.xlsx"},
                           {"source": "World Bank", "latest_year": int(foreign_cons.index.max()), "file": "data/macro/worldbank_raw.json"},
                           {"source": "Yahoo Finance", "latest_year": int(dxy.index.max().year), "file": "data/macro/dxy.csv"}])
    return md, mdf, source


def macro_bridge(md, n, w_us=BASE_W_US, bridge=BRIDGE_BASE):
    us = md[f"us_pce_ex_foreign_travel_{n}y"]
    foreign = md[f"foreign_consumption_usd_{n}y"]
    rev = w_us * us + (1.0 - w_us) * foreign
    return rev, rev + bridge


def main():
    fb = compute_fcfe_margins()
    s = pd.read_csv(SUMMARY).merge(fb, on="ticker", how="left")
    w = pd.read_csv(WEIGHTS)
    c = pd.read_csv(CONSTITUENTS)
    s = s.merge(w[["symbol", "weight_pct"]], left_on="ticker", right_on="symbol", how="left")
    s = s.merge(c[["ticker", "sector"]], on="ticker", how="left")
    s["ev_usd_m"] = s["market_cap_usd_m"] + s["net_debt_usd_m"]
    s["base_fcff_usd_m"] = s["base_revenue_ttm_usd_m"] * s["fcf_margin_base"]
    s["base_fcfe_usd_m"] = s["base_revenue_ttm_usd_m"] * s["fcfe_margin_base"]
    ok = s[s["status"] == "OK"].copy()
    fe = ok[(ok["fcfe_margin_base"] > 0) & (ok["base_fcfe_usd_m"] > 0)].copy()
    rf = float(ok["rf"].iloc[0])
    erp = float(ok["erp"].iloc[0])
    ke_uni = rf + 1.0 * erp
    wacc_uni = float(np.average(ok["wacc"], weights=ok["ev_usd_m"]))
    s["ke_uni"] = ke_uni
    s["wacc_uni"] = wacc_uni
    ok["ke_uni"] = ke_uni
    ok["wacc_uni"] = wacc_uni
    fe["ke_uni"] = ke_uni
    fe["wacc_uni"] = wacc_uni

    # Individual implieds: FCFE and FCFF (5y/10y) for company table
    s["fcfe_in_subset"] = s["ticker"].isin(set(fe["ticker"]))
    for h in (5, 10):
        s[f"fcff_implied_{h}y"] = np.nan
        s[f"fcfe_implied_{h}y"] = np.nan
        mask = s["status"] == "OK"
        s.loc[mask, f"fcff_implied_{h}y"] = s.loc[mask].apply(
            lambda r: solve_one(r["base_fcff_usd_m"], r["ev_usd_m"], r["wacc"], h), axis=1)
        s.loc[s["fcfe_in_subset"], f"fcfe_implied_{h}y"] = s.loc[s["fcfe_in_subset"]].apply(
            lambda r: solve_one(r["base_fcfe_usd_m"], r["market_cap_usd_m"], r["ke"], h), axis=1)
    ok = s[s["status"] == "OK"].copy()
    fe = s[s["fcfe_in_subset"]].copy()
    ok["ke_uni"], ok["wacc_uni"] = ke_uni, wacc_uni
    fe["ke_uni"], fe["wacc_uni"] = ke_uni, wacc_uni

    vals = {}
    for h in (5, 10):
        vals[f"index_fcfe_uniform_ke_{h}y"] = solve_uniform(fe, "base_fcfe_usd_m", "market_cap_usd_m", "ke_uni", h)
        vals[f"index_fcfe_company_ke_{h}y"] = solve_uniform(fe, "base_fcfe_usd_m", "market_cap_usd_m", "ke", h)
        vals[f"index_fcff_ev_{h}y"] = solve_uniform(ok, "base_fcff_usd_m", "ev_usd_m", "wacc", h)
        vals[f"index_fcff_uniform_wacc_{h}y"] = solve_uniform(ok, "base_fcff_usd_m", "ev_usd_m", "wacc_uni", h)
        v = fe.dropna(subset=[f"fcfe_implied_{h}y"])
        vals[f"weighted_avg_fcfe_mcap_{h}y"] = float(np.average(v[f"fcfe_implied_{h}y"], weights=v["market_cap_usd_m"]))
        vals[f"weighted_avg_fcfe_ke_company_{h}y"] = float(np.average(v[f"fcfe_implied_{h}y"], weights=v["market_cap_usd_m"]))
        v2 = ok.dropna(subset=[f"fcff_implied_{h}y"])
        vals[f"weighted_avg_fcff_mcap_{h}y"] = float(np.average(v2[f"fcff_implied_{h}y"], weights=v2["market_cap_usd_m"]))
        vals[f"weighted_avg_fcff_ev_{h}y"] = float(np.average(v2[f"fcff_implied_{h}y"], weights=v2["ev_usd_m"]))

    md, mdf, src_df = load_macro()
    mdf.to_csv(OUT_MACRO, index=False, encoding="utf-8-sig")
    source_df = src_df

    macro_rows = []
    for n in (5, 10):
        rev, fcf_base = macro_bridge(md, n)
        _, fcf_low = macro_bridge(md, n, bridge=BRIDGE_LOW)
        _, fcf_high = macro_bridge(md, n, bridge=BRIDGE_HIGH)
        b2b_gfcf_world = md[f"world_gfcf_usd_{n}y"]
        b2b_us = md[f"us_nonresidential_investment_{n}y"]
        b2b_rev = 0.5 * (b2b_us + b2b_gfcf_world)
        macro_rows.append({
            "horizon_years": n,
            "consumer_macro_revenue": rev,
            "consumer_macro_fcf_base": fcf_base,
            "consumer_macro_fcf_low": fcf_low,
            "consumer_macro_fcf_high": fcf_high,
            "b2b_capex_blend_revenue": b2b_rev,
            "b2b_macro_fcf_base": b2b_rev + BRIDGE_BASE,
            "b2b_macro_fcf_low": b2b_rev + BRIDGE_LOW,
            "b2b_macro_fcf_high": b2b_rev + BRIDGE_HIGH,
        })
    macro_rows = pd.DataFrame(macro_rows)

    # Baskets
    basket_rows = []
    for name, sectors in SECTORS_BASKET.items():
        bfe = fe[fe["sector"].isin(sectors)]
        bok = ok[ok["sector"].isin(sectors)]
        row = {"basket": name, "n_fcfe": len(bfe), "weight_fcfe_pct": bfe["weight_pct"].sum(),
               "mcap_fcfe_tn": bfe["market_cap_usd_m"].sum() / 1e6,
               "n_fcff": len(bok), "weight_fcff_pct": bok["weight_pct"].sum()}
        for h in (5, 10):
            v = bfe.dropna(subset=[f"fcfe_implied_{h}y"])
            row[f"fcfe_weighted_avg_{h}y"] = float(np.average(v[f"fcfe_implied_{h}y"], weights=v["market_cap_usd_m"])) if len(v) else np.nan
            row[f"fcfe_index_uniform_ke_{h}y"] = solve_uniform(bfe, "base_fcfe_usd_m", "market_cap_usd_m", "ke_uni", h)
            row[f"fcfe_index_company_ke_{h}y"] = solve_uniform(bfe, "base_fcfe_usd_m", "market_cap_usd_m", "ke", h)
            row[f"fcff_index_ev_{h}y"] = solve_uniform(bok, "base_fcff_usd_m", "ev_usd_m", "wacc", h)
        basket_rows.append(row)
    baskets = pd.DataFrame(basket_rows)

    # Sensitivities
    sens = []
    for erp_i in (0.045, 0.05, 0.055):
        ke_i = rf + erp_i
        fe_i = fe.copy()
        fe_i["ke_uni"] = ke_i
        for h in (5, 10):
            sens.append({"type": "ERP", "param": "ERP", "value": erp_i, "horizon": h,
                         "result": solve_uniform(fe_i, "base_fcfe_usd_m", "market_cap_usd_m", "ke_uni", h)})
    for tg_i in (0.02, 0.025, 0.03):
        for h in (5, 10):
            sens.append({"type": "Terminal Growth", "param": "TG", "value": tg_i, "horizon": h,
                         "result": solve_uniform(fe, "base_fcfe_usd_m", "market_cap_usd_m", "ke_uni", h, tg=tg_i)})
    sens = pd.DataFrame(sens)

    macro_grid = []
    for n in (5, 10):
        for wus in (0.5, 0.6, 0.7):
            for bridge in (BRIDGE_LOW, BRIDGE_BASE, BRIDGE_HIGH):
                rev, fcf = macro_bridge(md, n, w_us=wus, bridge=bridge)
                macro_grid.append({"horizon": n, "w_us": wus, "bridge": bridge, "revenue_growth": rev, "fcf_growth": fcf})
    macro_grid = pd.DataFrame(macro_grid)

    # summary rows
    summary_rows = []

    def add_sum(metric, value, unit="%", note=""):
        summary_rows.append({"metric": metric, "value": value, "unit": unit, "note": note})

    add_sum("n_constituents", len(s), "count", "S&P 500 Universum")
    add_sum("n_ok_fcff", len(ok), "count", "Status OK im Einzel-Reverse-DCF")
    add_sum("weight_ok_fcff_pct", ok["weight_pct"].sum(), "%", "Indexgewicht mit FCFF-Lösung")
    add_sum("mcap_ok_fcff_tn", ok["market_cap_usd_m"].sum() / 1e6, "USD tn", "Marktkapitalisierung OK-Universe")
    add_sum("ev_ok_fcff_tn", ok["ev_usd_m"].sum() / 1e6, "USD tn", "Enterprise Value OK-Universe")
    add_sum("n_fcfe_subset", len(fe), "count", "OK + positive FCFE-Marge (CFO − CapEx)")
    add_sum("weight_fcfe_subset_pct", fe["weight_pct"].sum(), "%", "Indexgewicht FCFE-Subset")
    add_sum("mcap_fcfe_subset_tn", fe["market_cap_usd_m"].sum() / 1e6, "USD tn", "Marktkapitalisierung FCFE-Subset")
    add_sum("rf", rf, "%", "10Y US Treasury (TNX) am letzten Datenpunkt")
    add_sum("erp", erp, "%", "Annahme")
    add_sum("ke_uniform", ke_uni, "%", "rf + 1,0 × ERP")
    add_sum("uniform_wacc", wacc_uni, "%", "EV-gewichteter WACC der OK-Titel")
    add_sum("terminal_growth", TG, "%", "Perpetuity Growth, Mid-Year-Discounting")
    for k, v in vals.items():
        add_sum(k, v, "%", "Implied 5J/10J-Umsatz-CAGR (konstante Marge)")
    for r in macro_rows.itertuples(index=False):
        for col in ["consumer_macro_revenue", "consumer_macro_fcf_base", "consumer_macro_fcf_low",
                    "consumer_macro_fcf_high", "b2b_capex_blend_revenue", "b2b_macro_fcf_base",
                    "b2b_macro_fcf_low", "b2b_macro_fcf_high"]:
            add_sum(f"{col}_{r.horizon_years}y", getattr(r, col), "%", "Makro-Brücke")
    # gaps vs macro base
    for n in (5, 10):
        mr = macro_rows[macro_rows["horizon_years"] == n].iloc[0]
        for method in ["index_fcfe_uniform_ke", "index_fcfe_company_ke", "weighted_avg_fcfe_mcap",
                       "index_fcff_ev", "weighted_avg_fcff_mcap"]:
            val = vals.get(f"{method}_{n}y", np.nan)
            add_sum(f"gap_{method}_vs_macro_base_{n}y", (val - mr["consumer_macro_fcf_base"]) * 100 if np.isfinite(val) else np.nan,
                    "pp", "Implied minus Makro-Basis (60% US, 40% Ausland, +2,0% Bridge)")
            add_sum(f"gap_{method}_vs_macro_high_{n}y", (val - mr["consumer_macro_fcf_high"]) * 100 if np.isfinite(val) else np.nan,
                    "pp", "Implied minus Makro-Obergrenze (Bridge 2,5%)")
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")

    company_cols = [
        "ticker", "company", "sector", "weight_pct", "status", "implied_5y_cagr",
        "market_cap_usd_m", "ev_usd_m", "base_revenue_ttm_usd_m", "fcf_margin_base",
        "fcfe_margin_base", "n_fcfe_windows", "ke", "ke_uni", "wacc", "wacc_uni",
        "base_fcff_usd_m", "base_fcfe_usd_m", "fcff_in_ok", "fcfe_in_subset",
        "fcff_implied_5y", "fcff_implied_10y", "fcfe_implied_5y", "fcfe_implied_10y",
        "notes", "file",
    ]
    s["fcff_in_ok"] = s["status"] == "OK"
    s[company_cols].to_csv(OUT_COMPANY, index=False, encoding="utf-8-sig")

    # aux data for workbook script
    aux = {
        "macro_rows": macro_rows, "baskets": baskets, "sens": sens,
        "macro_grid": macro_grid, "md": md, "mdf": mdf, "src_df": src_df,
        "vals": vals, "rf": rf, "erp": erp, "ke_uni": ke_uni,
        "wacc_uni": wacc_uni, "tg": TG,
    }
    import pickle
    with open(ROOT / "sp500_index_reverse_dcf_aux.pkl", "wb") as f:
        pickle.dump(aux, f)

    print("Summary:")
    for k in ["index_fcfe_uniform_ke_5y", "index_fcfe_uniform_ke_10y",
              "index_fcfe_company_ke_5y", "index_fcfe_company_ke_10y",
              "weighted_avg_fcfe_mcap_5y", "weighted_avg_fcfe_mcap_10y",
              "index_fcff_ev_5y", "index_fcff_ev_10y",
              "weighted_avg_fcff_mcap_5y", "weighted_avg_fcff_mcap_10y"]:
        print(f"  {k}: {vals[k]:.4%}")
    print("Coverage OK:", len(ok), f"{ok['weight_pct'].sum():.2f}% | FCFE:", len(fe), f"{fe['weight_pct'].sum():.2f}%")
    print("Macro rows:\n", macro_rows.to_string(index=False))
    print("Baskets:\n", baskets.to_string(index=False))
    print("Wrote:", OUT_COMPANY, OUT_SUMMARY, OUT_MACRO)


if __name__ == "__main__":
    main()
