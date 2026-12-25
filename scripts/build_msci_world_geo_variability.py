#!/usr/bin/env python3
"""MSCI World: individuelle WACCs, Parameterraster, Sektor-Terminalwert und Robustheit.

Baut auf dem Geo-Modell (msci_world_geo_company.csv) auf und beantwortet die
Kritikpunkte aus dem Review:

1. Individuelle WACC je Titel: rf(Berichtswährung) + Beta_i * ERP,
   WACC_i = E/V*Ke_i + D/V*Kd_i*(1-t_i). Beta_i kommt aus 5J-Tagesrenditen
   (S&P-500-Reuse) bzw. 5J-Wochenrenditen gegen URTH (Ex-US, FX-adjustiert)
   (fetch_company_betas.py) bzw. für S&P-500-Reuse-Titel aus dem bestehenden
   S&P-500-Modell; fehlende Betas werden sektoral (S&P-Peers, unlevered/
   relevered) ersetzt. Kd_i, t_i, D/V stammen aus den Perplexity-XLSX
   (Zinsaufwand/TTM, Steuerquote, Debt, Marktkapitalisierung).
2. Parameterraster: ERP, rf ±100 bp, Beta (1,0 vs. individuell), Terminal
   Growth (2,5 % vs. Sektor), Terminalmarge (aktuell vs. Sektor-Median).
3. Alpha-Sensitivität und Horizont-Angleichung (Alpha = 0, Alpha-Fade,
   Prognosepfad mit Fade zum Terminalwert, realisiertes Umsatzwachstum).
4. Bootstrap-Konfidenzintervalle (Unternehmens-Cluster) und Fallback-Ausweis.
5. Geo-Umsatzgewichte für S&P-500-Titel als Ersatz der 60/40-Annahme
   (quantifizierter US-Export/Auslandsumsatzanteil).

Outputs unter results/msci_world/variability/ und docs/msci_world_geo_variability.md.
Keine Anlageberatung.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import build_msci_world_reverse_dcf as b  # noqa: E402

ROOT = SCRIPTS.parent
GEO_COMPANY = ROOT / "results/msci_world/msci_world_geo_company.csv"
SP_HYBRID = ROOT / "results/sp500/sp500_hybrid_index_company.csv"
SP_SUMMARY = ROOT / "results/sp500/sp500_reverse_dcf_summary.csv"
GEO_BLOCKS = ROOT / "results/msci_world/geo_macro_blocks.csv"
BLOCK_COUNTRIES = ROOT / "results/msci_world/geo_macro_block_countries.csv"
CCY_FX = ROOT / "results/msci_world/geo_reporting_ccy_fx.csv"
BETAS = ROOT / "data/msci_world/msci_world_betas.csv"
OUT_DIR = ROOT / "results/msci_world/variability"
DOC = ROOT / "docs/msci_world_geo_variability.md"

TG_BASE = 0.025
BLOCKS = ["USA", "EUROZONE", "JAPAN", "UK", "CANADA", "SWITZERLAND", "CHINA_APAC", "REST_WORLD"]
GEO_COLS = [f"geo_{b}" for b in BLOCKS]
FCFF_MODELS = {"FCFF/EV", "FCFF/EV (bestehend)"}
TARGET_MODELS = {"Target-Margin FCFF/EV"}
FCFE_MODELS = {"FCFE/Ke (Financials)", "FCFE/Ke (negativer EV)"}
DDM_MODELS = {"Shareholder Yield/DDM (Financials)", "Nettoertrag/Ke (Financials)"}


def pvf(g: float, r: float, h: int, tg: float) -> float:
    if not (np.isfinite(r) and np.isfinite(tg) and r > tg):
        return np.nan
    s = 0.0
    for t in range(1, h + 1):
        s += (1.0 + g) ** t / (1.0 + r) ** (t - 0.5)
    tv = (1.0 + g) ** h * (1.0 + tg) / ((r - tg) * (1.0 + r) ** (h - 0.5))
    return float(s + tv)


def tmpv(g: float, rev: float, m0: float, mt: float, r: float, h: int, tg: float) -> float:
    if not (np.isfinite(r) and np.isfinite(tg) and r > tg):
        return np.nan
    pv = 0.0
    for t in range(1, h + 1):
        m = m0 + (mt - m0) * t / h
        pv += rev * (1.0 + g) ** t * m / (1.0 + r) ** (t - 0.5)
    rev_h = rev * (1.0 + g) ** h
    pv += rev_h * mt * (1.0 + tg) / ((r - tg) * (1.0 + r) ** (h - 0.5))
    return float(pv)


def solve_pv(base_v, target, rate, horizon, tg):
    if not (np.isfinite(base_v) and base_v > 0 and np.isfinite(target) and target > 0
            and np.isfinite(rate) and np.isfinite(tg) and rate > tg):
        return np.nan, "NO_INPUT"
    g, st = b.robust_solve(lambda x: base_v * pvf(x, rate, horizon, tg) - target)
    return float(g), str(st)


def solve_tm(rev, m0, mt, target, rate, horizon, tg):
    if not (np.isfinite(rev) and rev > 0 and np.isfinite(m0) and np.isfinite(mt)
            and np.isfinite(target) and target > 0 and np.isfinite(rate)
            and np.isfinite(tg) and rate > tg):
        return np.nan, "NO_INPUT"
    g, st = b.robust_solve(lambda x: tmpv(x, rev, m0, mt, rate, horizon, tg) - target)
    return float(g), str(st)


def solve_row(r, rate, tg, margin_mode, sec_ff, sec_fcfe):
    """Solve implied 5J/10J growth for one company row dictionary."""
    model = r["model"]
    if not (np.isfinite(rate) and np.isfinite(tg) and rate > tg):
        return np.nan, np.nan, "NO_RATE", "NO_RATE"
    out = {}
    for h in (5, 10):
        if model in FCFF_MODELS:
            if margin_mode == "sector_median":
                if (np.isfinite(r["base_rev"]) and r["base_rev"] > 0
                        and np.isfinite(r["fcf_margin"]) and np.isfinite(sec_ff)):
                    g, st = solve_tm(r["base_rev"], r["fcf_margin"], sec_ff, r["ev"], rate, h, tg)
                else:
                    g, st = solve_pv(r["base_fcff"], r["ev"], rate, h, tg)
            else:
                g, st = solve_pv(r["base_fcff"], r["ev"], rate, h, tg)
        elif model in TARGET_MODELS:
            mt = r["target_margin"]
            if margin_mode == "sector_median" and np.isfinite(r["target_margin_median"]):
                mt = r["target_margin_median"]
            g, st = solve_tm(r["base_rev"], r["fcf_margin"], mt, r["ev"], rate, h, tg)
        elif model in FCFE_MODELS:
            if margin_mode == "sector_median":
                if (np.isfinite(r["base_rev"]) and r["base_rev"] > 0
                        and np.isfinite(r["fcfe_margin"]) and np.isfinite(sec_fcfe)):
                    g, st = solve_tm(r["base_rev"], r["fcfe_margin"], sec_fcfe, r["mcap"], rate, h, tg)
                else:
                    g, st = solve_pv(r["base_fcfe"], r["mcap"], rate, h, tg)
            else:
                g, st = solve_pv(r["base_fcfe"], r["mcap"], rate, h, tg)
        elif model in DDM_MODELS:
            base_v = r["payout_base"]
            if model == "Nettoertrag/Ke (Financials)" and not (np.isfinite(base_v) and base_v > 0):
                base_v = r["net_income"]
            g, st = solve_pv(base_v, r["mcap"], rate, h, tg)
        else:
            g, st = np.nan, "NO_MODEL"
        out[h] = (g, st)
    return out[5][0], out[10][0], out[5][1], out[10][1]


def wmean(vals, w):
    vals = np.asarray(vals, dtype=float)
    w = np.asarray(w, dtype=float)
    ok = np.isfinite(vals) & np.isfinite(w) & (w > 0)
    if not ok.any():
        return np.nan
    return float(np.sum(vals[ok] * w[ok]) / np.sum(w[ok]))


def weighted_quantile(vals, w, q):
    vals = np.asarray(vals, dtype=float)
    w = np.asarray(w, dtype=float)
    ok = np.isfinite(vals) & np.isfinite(w) & (w > 0)
    if not ok.any():
        return np.nan
    v, ww = vals[ok], w[ok]
    order = np.argsort(v)
    v, ww = v[order], ww[order]
    c = np.cumsum(ww) / np.sum(ww)
    return float(v[np.searchsorted(c, q)])


def gdp_block_growth():
    bc = pd.read_csv(BLOCK_COUNTRIES)
    bc["w"] = bc["gdp_usd_latest"].fillna(0.0)
    rows = {}
    for blk, g in bc.groupby("block"):
        if g["w"].sum() <= 0:
            continue
        rows[blk] = {
            "gdp_local_10y": float((g["other_local_10y"] * g["w"]).sum() / g["w"].sum()),
            "gdp_usd_10y": float((g["other_usd_10y"] * g["w"]).sum() / g["w"].sum()),
        }
    return rows


def build_unified():
    c = pd.read_csv(GEO_COMPANY, dtype={"xls_ticker": str, "symbol": str, "sp500_ticker": str})
    c["is_sp500"] = c["is_sp500"].astype(str).str.lower().isin(["true", "1"])
    c = c.reset_index(drop=True)
    h = pd.read_csv(SP_HYBRID, dtype={"ticker": str})
    s = pd.read_csv(SP_SUMMARY, dtype={"ticker": str})

    hm = h.rename(columns={k: f"sp_{k}" for k in h.columns if k != "ticker"})
    sm = s.rename(columns={k: f"ss_{k}" for k in s.columns if k != "ticker"})
    c = c.merge(hm, left_on="sp500_ticker", right_on="ticker", how="left")
    c = c.merge(sm, left_on="sp500_ticker", right_on="ticker", how="left")

    # Basis-Felder vereinheitlichen (Berichtswährung = USD bei S&P-Reuse)
    df = pd.DataFrame(index=c.index)
    for col in ["xls_row_id", "xls_ticker", "symbol", "sp500_ticker", "name", "sector", "region", "country_iso3",
                "is_sp500", "weight_pct", "reporting_ccy", "source_model", "model",
                "geo_method", "business_mix_source", "home_block",
                "geo_forecast_5y", "geo_forecast_10y", "geo_alpha_5y", "geo_alpha_10y",
                "hist_rev_cagr_5y", "hist_rev_cagr_10y", "forecast_5y", "forecast_10y",
                "implied_5y", "implied_10y", "ke", "wacc", "rf", "target_margin",
                "target_margin_median", "fcf_margin_base", "fcfe_margin_base",
                "base_revenue_report_m", "base_fcff_report_m", "base_fcfe_report_m",
                "payout_base_report_m", "net_income_ttm_report_m",
                "market_cap_report_m", "ev_report_m"] + GEO_COLS:
        df[col] = c[col] if col in c.columns else np.nan

    issp = c["is_sp500"].to_numpy()
    # S&P-Felder aus Hybrid/S&P-Summary nachziehen
    df["base_rev"] = np.where(issp, c["sp_base_revenue_ttm_usd_m"], c["base_revenue_report_m"])
    df["base_fcff"] = np.where(issp, c["sp_base_fcff_usd_m"], c["base_fcff_report_m"])
    df["base_fcfe"] = np.where(issp, c["sp_base_fcfe_usd_m"], c["base_fcfe_report_m"])
    df["payout_base"] = np.where(issp, c["sp_payout_base_usd_m"], c["payout_base_report_m"])
    df["net_income"] = c["net_income_ttm_report_m"]
    df["fcf_margin"] = np.where(issp, c["sp_fcf_margin_base"], c["fcf_margin_base"])
    df["fcfe_margin"] = np.where(issp, c["sp_fcfe_margin_base"], c["fcfe_margin_base"])
    df["target_margin"] = np.where(issp, c["sp_target_margin"], c["target_margin"])
    df["target_margin_median"] = np.where(issp, c["sp_target_margin_median"], c["target_margin_median"])
    df["mcap"] = np.where(issp, c["sp_market_cap_usd_m"], c["market_cap_report_m"])
    df["ev"] = np.where(issp, c["sp_ev_usd_m"], c["ev_report_m"])
    df["model"] = np.where(issp & c["sp_model"].notna(), c["sp_model"], c["model"])
    df["rf"] = np.where(issp, c["ss_rf"], c["rf"])
    df["kd"] = np.where(issp, c["ss_kd"], c["kd"])
    df["tax_rate"] = np.where(issp, c["ss_tax_rate_base"], c["tax_rate"])
    df["ke"] = np.where(issp, c["ss_ke"], c["ke"])
    df["wacc"] = np.where(issp, c["ss_wacc"], c["wacc"])
    df["beta_base_raw"] = np.where(issp, c["ss_beta"], np.nan)
    df["beta_obs"] = np.where(issp, c["ss_beta_obs"], np.nan)
    df["erp_base"] = np.where(issp, 0.05, 0.06)
    df["debt"] = np.where(issp, c["ss_total_debt_usd_m"], np.nan)

    # Payout-Fallback für Ex-US-DDM-Titel wie im Originalmodell:
    # Sektor-Median-Rendite (Payout/Marktkapitalisierung) x aktuelle Marktkapitalisierung.
    ns_nonan = (~df["is_sp500"]) & df["model"].ne("Keine Daten")
    pay_ok = ns_nonan & df["sector"].eq("Financials") & df["payout_base"].gt(0) & df["mcap"].gt(0)
    if pay_ok.any():
        py_vals = df.loc[pay_ok, "payout_base"] / df.loc[pay_ok, "mcap"]
        sec_y = py_vals.groupby(df.loc[pay_ok, "sector"]).median()
        all_y = float(py_vals.median())
    else:
        sec_y = pd.Series(dtype=float)
        all_y = np.nan
    ns_ddm = ns_nonan & df["model"].eq("Shareholder Yield/DDM (Financials)") & (~df["payout_base"].gt(0))
    for i in df.index[ns_ddm]:
        py = sec_y.get(df.at[i, "sector"], all_y)
        ni = df.at[i, "net_income"]
        mc = df.at[i, "mcap"]
        if np.isfinite(py) and np.isfinite(ni) and ni > 0 and np.isfinite(mc) and mc > 0:
            df.at[i, "payout_base"] = float(py * mc)

    # Realisiertes Umsatzwachstum für S&P-Reuse-Titel aus dem S&P-Langpanel nachfüllen.
    try:
        panel = pd.read_pickle(ROOT / "data/sp500/history_ttm_panel_long.pkl")
        panel["fiscal_date"] = pd.to_datetime(panel["fiscal_date"], errors="coerce")
        panel = panel[panel["fiscal_date"].notna() & panel["rev_ttm_usd_m"].notna() & (panel["rev_ttm_usd_m"] > 0)]
        real = {}
        for t, g in panel.groupby("ticker"):
            g = g.sort_values("fiscal_date")
            last_d, last_v = g["fiscal_date"].iloc[-1], float(g["rev_ttm_usd_m"].iloc[-1])
            rec = {}
            for h in (5, 10):
                target = last_d - pd.DateOffset(years=h)
                prev = g[g["fiscal_date"] <= target]
                if len(prev):
                    pd_, pv = prev["fiscal_date"].iloc[-1], float(prev["rev_ttm_usd_m"].iloc[-1])
                    yrs = (last_d - pd_).days / 365.25
                    rec[f"hist_rev_cagr_{h}y"] = (last_v / pv) ** (1.0 / yrs) - 1 if pv > 0 and yrs > 0 else np.nan
            real[str(t)] = rec
        for i in df.index[issp]:
            t = str(df.at[i, "sp500_ticker"])
            if t in real:
                for h in (5, 10):
                    col = f"hist_rev_cagr_{h}y"
                    if not np.isfinite(df.at[i, col]) and np.isfinite(real[t].get(col, np.nan)):
                        df.at[i, col] = real[t][col]
    except Exception as exc:
        print(f"   Warnung: S&P-Umsatzhistorie nicht geladen ({type(exc).__name__})", flush=True)

    # Dollar-Gewicht für S&P direkt; für Nicht-S&P aus WACC-Gleichung ableiten
    dw = np.full(len(df), np.nan)
    ew = np.full(len(df), np.nan)
    for i in df.index:
        ke, wacc, kd, tax = df.at[i, "ke"], df.at[i, "wacc"], df.at[i, "kd"], df.at[i, "tax_rate"]
        if issp[i]:
            mc, debt = df.at[i, "mcap"], df.at[i, "debt"]
            if np.isfinite(mc) and mc > 0 and np.isfinite(debt):
                d = max(debt, 0.0) / (max(debt, 0.0) + mc)
                # Kontrolle gegen gespeicherten WACC; bei Abweichung Gleichung nutzen
                if np.isfinite(kd) and np.isfinite(tax) and np.isfinite(ke) and np.isfinite(wacc):
                    w_calc = (1 - d) * ke + d * kd * (1 - tax)
                    if abs(w_calc - wacc) > 0.0025:
                        den = ke - kd * (1 - tax)
                        if np.isfinite(den) and abs(den) > 1e-9:
                            d = float(np.clip((ke - wacc) / den, 0.0, 1.0))
                dw[i], ew[i] = d, 1 - d
        else:
            if np.isfinite(ke) and np.isfinite(wacc) and np.isfinite(kd) and np.isfinite(tax):
                den = ke - kd * (1 - tax)
                if abs(den) > 1e-9:
                    d = float(np.clip((ke - wacc) / den, 0.0, 1.0))
                    dw[i], ew[i] = d, 1 - d
    df["dw"] = dw
    df["ew"] = ew
    df["tax_rate"] = pd.to_numeric(df["tax_rate"], errors="coerce").fillna(0.22)

    # Betas
    bdf = pd.read_csv(BETAS, dtype={"symbol": str, "xls_ticker": str})
    bmap = bdf.drop_duplicates("xls_row_id" if "xls_row_id" in bdf.columns else "xls_ticker")
    # merge per Position über xls_ticker + symbol (Dubletten identisch)
    bdf = bdf.drop_duplicates(subset=["xls_ticker", "symbol"])
    bkey = bdf.set_index(["xls_ticker", "symbol"]).to_dict("index")
    beta_raw = np.full(len(df), np.nan)
    beta_used = np.full(len(df), np.nan)
    beta_src = np.array([""] * len(df), dtype=object)
    beta_obs = np.full(len(df), np.nan)
    for i in df.index:
        key = (str(df.at[i, "xls_ticker"]), str(df.at[i, "symbol"]))
        if issp[i]:
            beta_raw[i] = df.at[i, "beta_base_raw"]
            beta_used[i] = df.at[i, "beta_base_raw"]
            beta_obs[i] = df.at[i, "beta_obs"]
            beta_src[i] = "sp500_model_5y_daily_vs_sp500"
        elif key in bkey:
            m = bkey[key]
            beta_raw[i] = m.get("beta_raw", np.nan)
            beta_used[i] = m.get("beta_adj", np.nan)
            beta_obs[i] = m.get("beta_obs", np.nan)
            beta_src[i] = str(m.get("beta_method", ""))
        else:
            beta_src[i] = "missing"
    df["beta_raw"] = beta_raw
    df["beta_used"] = beta_used
    df["beta_obs"] = beta_obs
    df["beta_source"] = beta_src

    # Bottom-up-Fallback: S&P-Peers sektoral unlevern, mit eigener D/E relevern
    sp_ok = issp & df["beta_used"].notna() & df["dw"].notna() & df["ew"].gt(0) & df["kd"].notna()
    tmp = pd.DataFrame({
        "sector": df.loc[sp_ok, "sector"],
        "beta_u": df.loc[sp_ok, "beta_used"] / (1.0 + (1.0 - df.loc[sp_ok, "tax_rate"]) * df.loc[sp_ok, "dw"] / df.loc[sp_ok, "ew"]),
    })
    sec_unlev = tmp.groupby("sector")["beta_u"].median()
    overall_unlev = float(tmp["beta_u"].median()) if len(tmp) else 1.0
    for i in df.index:
        if not np.isfinite(df.at[i, "beta_used"]) or df.at[i, "beta_used"] <= 0:
            bu = float(sec_unlev.get(df.at[i, "sector"], overall_unlev))
            d_e = (df.at[i, "dw"] / df.at[i, "ew"]) if (np.isfinite(df.at[i, "ew"]) and df.at[i, "ew"] > 0) else 0.0
            bf = bu * (1.0 + (1.0 - df.at[i, "tax_rate"]) * d_e)
            bf = float(np.clip(bf, 0.2, 2.5))
            df.at[i, "beta_used"] = bf
            df.at[i, "beta_source"] = "sector_bottomup_fallback"
    # Fehlende D/E oder Betas: konservativ Beta 1,0
    df["beta_used"] = pd.to_numeric(df["beta_used"], errors="coerce").fillna(1.0)
    df.loc[df["beta_source"].isin(["", "missing"]), "beta_source"] = "beta_1.0_fallback"
    df["beta_used"] = df["beta_used"].clip(0.2, 2.5)

    # Individuelle Ke/WACC (Basis-ERP je Region)
    ke_ind = df["rf"] + df["beta_used"] * df["erp_base"]
    wacc_ind = df["ew"] * ke_ind + df["dw"] * df["kd"] * (1.0 - df["tax_rate"])
    df["ke_ind"] = ke_ind
    df["wacc_ind"] = wacc_ind
    df["rate_base"] = np.where(df["model"].isin(FCFE_MODELS | DDM_MODELS), df["ke"], df["wacc"])
    df["rate_ind"] = np.where(df["model"].isin(FCFE_MODELS | DDM_MODELS), ke_ind, wacc_ind)
    # Rate-Basis der Modelle (S&P: bestehendes WACC; Ex-US: WACC/Ke)
    return df


def add_sector_terminal(df):
    """Sektor-Terminalwachstum und Sektor-Terminalmargen aus Daten ableiten."""
    block_g = gdp_block_growth()
    fx = pd.read_csv(CCY_FX).set_index("currency")["fx_drift_10y"].to_dict()
    gw = df[GEO_COLS].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    gw.columns = BLOCKS
    gw_sum = gw.sum(axis=1).replace(0, np.nan)
    gw = gw.div(gw_sum, axis=0).fillna(0.0)
    # fallback auf home_block
    zero = gw.sum(axis=1).le(0)
    for i in df.index[zero]:
        hb = df.at[i, "home_block"]
        if isinstance(hb, str) and hb in BLOCKS:
            gw.at[i, hb] = 1.0
    gdp_usd = np.zeros(len(df))
    for blk in BLOCKS:
        g = block_g.get(blk, {}).get("gdp_usd_10y", np.nan)
        if np.isfinite(g):
            gdp_usd += gw[blk].to_numpy(float) * g
    rep = df["reporting_ccy"].astype(str).str.upper().map(fx).fillna(0.0).to_numpy(float)
    # USD-Wachstum in Berichtswährung: (1+g_usd)/(1+fx_drift) - 1?
    # fx_drift ist hier Lokalwährung/USD-Drift; Berichtswährung = USD -> 0.
    # Für Berichtswährung X gilt: g_X = (1 + g_USD) / (1 + d_X) - 1 mit d_X = FX-Drift X/USD.
    gdp_rep = (1.0 + gdp_usd) * (1.0 + rep) - 1.0
    df["gdp_proxy_10y"] = gdp_rep
    spread_raw = pd.to_numeric(df["hist_rev_cagr_10y"], errors="coerce") - gdp_rep
    sec_spread = spread_raw.groupby(df["sector"]).median().clip(-0.015, 0.015)
    overall_spread = float(spread_raw.median()) if spread_raw.notna().any() else 0.0
    df["sector_rev_spread"] = df["sector"].map(sec_spread).fillna(overall_spread).clip(-0.015, 0.015)
    cap = np.minimum(0.035, np.maximum(0.005, df["rf"].astype(float) - 0.005))
    tg = np.clip(gdp_rep + df["sector_rev_spread"].to_numpy(float), 0.005, cap.to_numpy(float))
    df["tg_sector"] = tg

    # Sektor-Terminalmargen
    fcff_pos = df[~df["model"].isin(FCFE_MODELS | DDM_MODELS) & df["fcf_margin"].gt(0)]
    sec_ff_mean = fcff_pos.groupby("sector")["fcf_margin"].median()
    sec_ff_p75 = fcff_pos.groupby("sector")["fcf_margin"].quantile(0.75)
    fcfe_pos = df[df["model"].isin(FCFE_MODELS) & df["fcfe_margin"].gt(0)]
    sec_fcfe = fcfe_pos.groupby("sector")["fcfe_margin"].median()
    df["sec_margin_ff"] = df["sector"].map(sec_ff_mean).fillna(float(fcff_pos["fcf_margin"].median()))
    df["sec_margin_fcfe"] = df["sector"].map(sec_fcfe).fillna(float(fcfe_pos["fcfe_margin"].median()))
    df["sec_margin_ff_p75"] = df["sector"].map(sec_ff_p75).fillna(float(fcff_pos["fcf_margin"].quantile(0.75)))

    term = []
    for sec, g in df.groupby("sector"):
        ff = g.loc[~g["model"].isin(FCFE_MODELS | DDM_MODELS) & g["fcf_margin"].gt(0), "fcf_margin"]
        fcfe = g.loc[g["model"].isin(FCFE_MODELS) & g["fcfe_margin"].gt(0), "fcfe_margin"]
        term.append({
            "sector": sec, "n_titles": len(g),
            "n_ff_positive": int(len(ff)), "n_fcfe_positive": int(len(fcfe)),
            "sector_terminal_margin_ff": float(ff.median()) if len(ff) else np.nan,
            "sector_terminal_margin_ff_p75": float(ff.quantile(0.75)) if len(ff) else np.nan,
            "sector_terminal_margin_fcfe": float(fcfe.median()) if len(fcfe) else np.nan,
            "sector_rev_spread": float(g["sector_rev_spread"].iloc[0]),
            "tg_sector_min": float(g["tg_sector"].min()),
            "tg_sector_median": float(g["tg_sector"].median()),
            "tg_sector_max": float(g["tg_sector"].max()),
        })
    return df, pd.DataFrame(term).sort_values("sector")


def compute_baseline_and_individual(df):
    """Validierung Baseline und individuelles WACC-Szenario."""
    g5, g10, st5, st10 = [], [], [], []
    for _, r in df.iterrows():
        g5v, g10v, s5, s10 = solve_row(r, r["rate_base"], TG_BASE, "current",
                                       r["sec_margin_ff"], r["sec_margin_fcfe"])
        g5.append(g5v); g10.append(g10v); st5.append(s5); st10.append(s10)
    df["recomputed_base_5y"] = g5
    df["recomputed_base_10y"] = g10
    ok = df["implied_5y"].notna()
    diff5 = (df.loc[ok, "recomputed_base_5y"] - df.loc[ok, "implied_5y"]).abs()
    diff10 = (df.loc[ok & df["implied_10y"].notna(), "recomputed_base_10y"] - df.loc[ok & df["implied_10y"].notna(), "implied_10y"]).abs()
    print(f"Baseline-Reproduktion: max|diff5|={np.nanmax(diff5):.2e}, "
          f"max|diff10|={np.nanmax(diff10):.2e}, n>1e-4 5J={(diff5>1e-4).sum()}, 10J={(diff10>1e-4).sum()}", flush=True)

    g5, g10, s5s, s10s = [], [], [], []
    for _, r in df.iterrows():
        rate_i = r["rate_ind"]
        tg_use = TG_BASE
        # Terminalwachstum muss unter dem Diskontsatz liegen (z. B. japanische Finanzwerte).
        if np.isfinite(rate_i) and rate_i <= tg_use + 1e-6:
            tg_use = max(0.0, rate_i - 0.005) if rate_i > 0.005 else np.nan
        g5v, g10v, s5, s10 = solve_row(r, rate_i, tg_use, "current",
                                       r["sec_margin_ff"], r["sec_margin_fcfe"])
        g5.append(g5v); g10.append(g10v); s5s.append(s5); s10s.append(s10)
    df["implied_ind_5y"] = g5
    df["implied_ind_10y"] = g10
    df["solve_ind_5y"] = s5s
    df["solve_ind_10y"] = s10s
    df["geo_delta_base_5y"] = df["implied_5y"] - df["geo_forecast_5y"]
    df["geo_delta_base_10y"] = df["implied_10y"] - df["geo_forecast_10y"]
    df["geo_delta_ind_5y"] = df["implied_ind_5y"] - df["geo_forecast_5y"]
    df["geo_delta_ind_10y"] = df["implied_ind_10y"] - df["geo_forecast_10y"]
    return df


def run_grid(df):
    rows = []
    erp_opts = [None, 0.05, 0.06]
    rf_shifts = [-0.01, 0.0, 0.01]
    beta_opts = ["flat", "individual"]
    tg_opts = ["flat", "sector"]
    margin_opts = ["current", "sector_median"]

    def run_scenario(sid, desc, erp_mode, erp_val, rf_shift, beta_mode, tg_mode, margin_mode, base_rates=False):
        imp5 = np.full(len(df), np.nan)
        imp10 = np.full(len(df), np.nan)
        for i, r in df.iterrows():
            if base_rates:
                rate_base_use = r["rate_base"]
            else:
                if erp_mode == "base":
                    erp = r["erp_base"]
                else:
                    erp = erp_val
                rf = r["rf"] + rf_shift
                if beta_mode == "flat":
                    beta = 1.0
                elif beta_mode == "base":
                    beta = r["beta_used"] if bool(r["is_sp500"]) else 1.0
                else:
                    beta = r["beta_used"]
                ke = rf + beta * erp
                wacc = r["ew"] * ke + r["dw"] * r["kd"] * (1.0 - r["tax_rate"])
                rate_base_use = ke if r["model"] in (FCFE_MODELS | DDM_MODELS) else wacc
            tg = TG_BASE if tg_mode == "flat" else r["tg_sector"]
            if np.isfinite(rate_base_use) and rate_base_use <= tg + 1e-6:
                tg = max(0.0, rate_base_use - 0.005) if rate_base_use > 0.005 else np.nan
            if not (np.isfinite(rate_base_use) and np.isfinite(tg)):
                continue
            if not (r["model"] in FCFF_MODELS | TARGET_MODELS | FCFE_MODELS | DDM_MODELS):
                continue
            g5v, g10v, _, _ = solve_row(r, rate_base_use, tg, margin_mode,
                                        r["sec_margin_ff"], r["sec_margin_fcfe"])
            imp5[i] = g5v
            imp10[i] = g10v
        out = {"scenario_id": sid, "description": desc, "erp_mode": erp_mode,
               "erp_value": (erp_val if erp_val is not None else np.nan),
               "rf_shift_pp": rf_shift * 10000, "beta_mode": beta_mode,
               "tg_mode": tg_mode, "margin_mode": margin_mode}
        for h, imp in ((5, imp5), (10, imp10)):
            tmp = df.copy()
            tmp[f"_imp_{h}"] = imp
            tmp[f"_delta_{h}"] = imp - df[f"geo_forecast_{h}y"].to_numpy(float)
            # Gleiche Titelliste/Abdeckung wie das veröffentlichte Modell (1.207 gelöste Titel).
            base_ok = df[f"implied_{h}y"].notna() & df["weight_pct"].notna() & (df["weight_pct"] > 0)
            ok = base_ok & np.isfinite(imp)
            w = df.loc[ok, "weight_pct"]
            out[f"n_solved_{h}y"] = int(ok.sum())
            out[f"weight_solved_{h}y_pct"] = float(w.sum())
            out[f"weighted_implied_{h}y"] = wmean(imp[ok], w)
            out[f"weighted_delta_{h}y_pp"] = wmean(tmp.loc[ok, f"_delta_{h}"], w) * 100
            out[f"median_implied_{h}y"] = float(np.nanmedian(imp[ok])) if ok.any() else np.nan
            out[f"median_delta_{h}y_pp"] = float(np.nanmedian(tmp.loc[ok, f"_delta_{h}"])) * 100 if ok.any() else np.nan
            for reg in ("USA", "Ex-USA"):
                rm = ok & df["region"].eq(reg)
                out[f"weighted_implied_{h}y_{reg}"] = wmean(imp[rm], df.loc[rm, "weight_pct"])
                out[f"weighted_delta_{h}y_pp_{reg}"] = wmean(tmp.loc[rm, f"_delta_{h}"], df.loc[rm, "weight_pct"]) * 100
        rows.append(out)

    # Referenzfälle
    run_scenario("published_base", "Veröffentlichte Basis (S&P WACC, Ex-US Beta 1,0, 6 % ERP, tg 2,5 %, Marge aktuell)",
                 "base", np.nan, 0.0, "base", "flat", "current", base_rates=True)
    # Individuelles WACC (Basis-ERP, Beta individuell, tg 2,5, Marge aktuell)
    run_scenario("individual_wacc", "Individuelles Beta/WACC (S&P 5 % ERP, Ex-US 6 % ERP), tg 2,5 %, Marge aktuell",
                 "base", np.nan, 0.0, "individual", "flat", "current", base_rates=False)
    for erp_mode, erp_val in [("uniform", 0.05), ("uniform", 0.06)]:
        for rf_shift in rf_shifts:
            for beta_mode in beta_opts:
                for tg_mode in tg_opts:
                    for margin_mode in margin_opts:
                        sid = f"erp{int(erp_val*100)}_rf{int(rf_shift*100):+d}_b{beta_mode[:1]}_tg{tg_mode[:1]}_m{margin_mode[:1]}"
                        desc = (f"ERP {erp_val:.0%}, rf {rf_shift*100:+.0f} bp, Beta {beta_mode}, "
                                f"tg {tg_mode}, Marge {margin_mode}")
                        run_scenario(sid, desc, erp_mode, erp_val, rf_shift, beta_mode, tg_mode, margin_mode)
                        print(f"   grid {sid} fertig", flush=True)
    return pd.DataFrame(rows)


def alpha_sensitivity(df):
    out_rows = []
    for h in (5, 10):
        imp = pd.to_numeric(df[f"implied_{h}y"], errors="coerce")
        imp_ind = pd.to_numeric(df[f"implied_ind_{h}y"], errors="coerce")
        fc = pd.to_numeric(df[f"geo_forecast_{h}y"], errors="coerce")
        al = pd.to_numeric(df[f"geo_alpha_{h}y"], errors="coerce")
        macro = fc - al
        w = pd.to_numeric(df["weight_pct"], errors="coerce")
        base_ok = imp.notna() & fc.notna() & w.notna() & (w > 0)
        # Alpha = 0
        fc_a0 = macro
        # Alpha fadet über H linear auf 0: Jahr t Faktor (H-t)/H?
        # Start voll (t=1), Ende 0 (t=H): Faktor (H - t + 1)/H? -> t=1: 1, t=H: 1/H; glatter: (H-t)/(H-1) t=1..H-?
        # Definition: lineare Abnahme von 1 auf 0 über die H Jahre: f_t = 1 - (t-1)/H
        fade = []
        for i in df.index:
            if not (np.isfinite(macro[i]) and np.isfinite(al[i])):
                fade.append(np.nan); continue
            vals = []
            for t in range(1, h + 1):
                ft = max(0.0, 1.0 - (t - 1) / h)
                vals.append(max(-0.95, macro[i] + al[i] * ft))
            fade.append(float(np.prod([1.0 + x for x in vals]) ** (1.0 / h) - 1.0))
        fc_fade = np.array(fade)
        # Prognosepfad mit Fade von g_forecast auf tg 2,5 über H
        hz = []
        for i in df.index:
            if not np.isfinite(fc[i]):
                hz.append(np.nan); continue
            if h == 1:
                hz.append(fc[i]); continue
            vals = []
            for t in range(1, h + 1):
                gt = fc[i] + (TG_BASE - fc[i]) * (t - 1) / (h - 1)
                vals.append(max(-0.95, gt))
            hz.append(float(np.prod([1.0 + x for x in vals]) ** (1.0 / h) - 1.0))
        fc_hz = np.array(hz)
        realized = pd.to_numeric(df[f"hist_rev_cagr_{h}y"], errors="coerce")

        scenarios = [
            ("base_forecast", fc, "Basis-Prognose (Geo, Alpha kalibriert)"),
            ("alpha_zero", pd.Series(fc_a0, index=df.index), "Alpha = 0 (nur Makro)"),
            ("alpha_fade", pd.Series(fc_fade, index=df.index), "Alpha fadet linear über Horizont auf 0"),
            ("horizon_matched", pd.Series(fc_hz, index=df.index), "Prognosepfad fadet von g nach tg 2,5 %, CAGR über H"),
            ("realized_revenue", realized, "Realisierter Umsatz-CAGR (Historie)"),
        ]
        for sname, fvals, desc in scenarios:
            ok = base_ok & pd.Series(fvals, index=df.index).notna()
            delt = imp - fvals
            delt_ind = imp_ind - fvals
            out_rows.append({
                "horizon_years": h, "scenario": sname, "description": desc,
                "n_solved": int(ok.sum()), "weight_solved_pct": float(w[ok].sum()),
                "forecast_wavg": wmean(fvals[ok], w[ok]),
                "implied_wavg": wmean(imp[ok], w[ok]),
                "implied_ind_wacc_wavg": wmean(imp_ind[ok], w[ok]),
                "delta_wavg_pp": wmean(delt[ok], w[ok]) * 100,
                "delta_median_pp": float(delt[ok].median()) * 100 if ok.any() else np.nan,
                "delta_ind_wacc_wavg_pp": wmean(delt_ind[ok], w[ok]) * 100,
                "delta_weighted_median_pp": weighted_quantile(delt[ok], w[ok], 0.5) * 100 if ok.any() else np.nan,
                "share_weight_delta_pos_pct": float(w[ok & (delt > 0)].sum() / w[ok].sum() * 100) if w[ok].sum() > 0 else np.nan,
                "share_weight_delta_gt10pp_pct": float(w[ok & (delt > 0.10)].sum() / w[ok].sum() * 100) if w[ok].sum() > 0 else np.nan,
            })
    return pd.DataFrame(out_rows)


def bootstrap_ci(df, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    w_all = df["weight_pct"].to_numpy(float)
    for h in (5, 10):
        for label, col, fc_col in [
            ("implied_base", f"implied_{h}y", None),
            ("geo_delta_base", f"geo_delta_base_{h}y", None),
            ("implied_individual_wacc", f"implied_ind_{h}y", None),
            ("geo_delta_individual_wacc", f"geo_delta_ind_{h}y", None),
            ("geo_forecast", f"geo_forecast_{h}y", None),
        ]:
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
            ok = np.isfinite(vals) & np.isfinite(w_all) & (w_all > 0)
            v, w = vals[ok], w_all[ok]
            n = len(v)
            if n == 0:
                continue
            est = float(np.sum(v * w) / np.sum(w))
            boots = np.empty(n_boot)
            for bi in range(n_boot):
                idx = rng.integers(0, n, n)
                ww = w[idx]
                boots[bi] = float(np.sum(v[idx] * ww) / np.sum(ww)) if np.sum(ww) > 0 else np.nan
            rows.append({
                "horizon_years": h, "metric": label, "estimate": est,
                "ci_low_95": float(np.nanpercentile(boots, 2.5)),
                "ci_high_95": float(np.nanpercentile(boots, 97.5)),
                "boot_std": float(np.nanstd(boots, ddof=1)), "n_firms": n,
                "n_boot": n_boot, "unit": "decimal",
            })
    return pd.DataFrame(rows)


def fallback_sensitivity(df):
    rows = []
    w = df["weight_pct"].astype(float)
    base_geo_fb = df["geo_method"].eq("home_country_block_fallback")
    bus_fb = ~df["business_mix_source"].eq("tradingview_business")
    subsets = [
        ("all_solved", pd.Series(True, index=df.index), "Alle gelösten Titel (Basismodell)"),
        ("ex_geo_fallback", ~base_geo_fb, "Ohne Heimatland-Fallback (2 Titel)"),
        ("ex_business_fallback", ~bus_fb, "Ohne Business-Mix-Fallback (24 Titel)"),
        ("ex_both_fallbacks", ~(base_geo_fb | bus_fb), "Ohne Geo- und Business-Fallback"),
    ]
    for name, mask, desc in subsets:
        m = mask & df["implied_5y"].notna()
        for h in (5, 10):
            mh = mask & df[f"implied_{h}y"].notna()
            rows.append({
                "subset": name, "description": desc, "horizon_years": h,
                "n_titles": int(mh.sum()), "weight_pct": float(w[mh].sum()),
                "implied_wavg": wmean(df.loc[mh, f"implied_{h}y"], w[mh]),
                "implied_ind_wacc_wavg": wmean(df.loc[mh, f"implied_ind_{h}y"], w[mh]),
                "geo_forecast_wavg": wmean(df.loc[mh, f"geo_forecast_{h}y"], w[mh]),
                "geo_delta_base_wavg_pp": wmean(df.loc[mh, f"geo_delta_base_{h}y"], w[mh]) * 100,
                "geo_delta_ind_wacc_wavg_pp": wmean(df.loc[mh, f"geo_delta_ind_{h}y"], w[mh]) * 100,
                "implied_median": float(df.loc[mh, f"implied_{h}y"].median()),
                "geo_delta_median_pp": float(df.loc[mh, f"geo_delta_base_{h}y"].median() * 100),
            })
    # Konzentrations-/Winsor-Varianten auf Einzel-Delta
    for h in (5, 10):
        sub = df[df[f"implied_{h}y"].notna()].copy()
        dcol = f"geo_delta_base_{h}y"
        idx = sub["weight_pct"].sort_values(ascending=False).index
        top10 = idx[:10]
        ex_top = sub.drop(index=top10)
        vals = sub[dcol].astype(float)
        p1, p99 = np.nanpercentile(vals, 1), np.nanpercentile(vals, 99)
        ww = sub["weight_pct"]
        base_delta = wmean(vals, ww)
        rows.append({
            "subset": "cap_delta_100pct", "description": "Deckelung Delta je Titel auf 100 pp (5J/10J)",
            "horizon_years": h, "n_titles": int(len(sub)), "weight_pct": float(ww.sum()),
            "implied_wavg": np.nan, "implied_ind_wacc_wavg": np.nan,
            "geo_forecast_wavg": wmean(sub[f"geo_forecast_{h}y"], ww),
            "geo_delta_base_wavg_pp": wmean(vals.clip(upper=1.0), ww) * 100,
            "geo_delta_ind_wacc_wavg_pp": wmean(sub[f"geo_delta_ind_{h}y"].clip(upper=1.0), ww) * 100,
            "implied_median": np.nan, "geo_delta_median_pp": np.nan,
        })
        rows.append({
            "subset": "winsor_delta_p1p99", "description": "Winsorizing Delta je Titel auf p1/p99",
            "horizon_years": h, "n_titles": int(len(sub)), "weight_pct": float(ww.sum()),
            "implied_wavg": np.nan, "implied_ind_wacc_wavg": np.nan,
            "geo_forecast_wavg": wmean(sub[f"geo_forecast_{h}y"], ww),
            "geo_delta_base_wavg_pp": wmean(vals.clip(lower=p1, upper=p99), ww) * 100,
            "geo_delta_ind_wacc_wavg_pp": wmean(sub[f"geo_delta_ind_{h}y"].clip(lower=p1, upper=p99), ww) * 100,
            "implied_median": np.nan, "geo_delta_median_pp": np.nan,
        })
        rows.append({
            "subset": "ex_top10_weight", "description": "Ohne die 10 größten Indexgewichte",
            "horizon_years": h, "n_titles": int(len(ex_top)), "weight_pct": float(ex_top["weight_pct"].sum()),
            "implied_wavg": wmean(ex_top[f"implied_{h}y"], ex_top["weight_pct"]),
            "implied_ind_wacc_wavg": wmean(ex_top[f"implied_ind_{h}y"], ex_top["weight_pct"]),
            "geo_forecast_wavg": wmean(ex_top[f"geo_forecast_{h}y"], ex_top["weight_pct"]),
            "geo_delta_base_wavg_pp": wmean(ex_top[f"geo_delta_base_{h}y"], ex_top["weight_pct"]) * 100,
            "geo_delta_ind_wacc_wavg_pp": wmean(ex_top[f"geo_delta_ind_{h}y"], ex_top["weight_pct"]) * 100,
            "implied_median": float(ex_top[f"implied_{h}y"].median()),
            "geo_delta_median_pp": float(ex_top[f"geo_delta_base_{h}y"].median() * 100),
        })
    return pd.DataFrame(rows)


def geo_6040_quantification(df):
    """Ersetzt die 60/40-Annahme für S&P-500-Reuse-Titel durch echte Geo-Umsatzgewichte."""
    blocks = pd.read_csv(GEO_BLOCKS).set_index("block")
    sp = df[df["is_sp500"] & df["implied_5y"].notna()].copy()
    w = sp["weight_pct"].astype(float)
    gw = sp[GEO_COLS].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    gw = gw.div(gw.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    foreign = (1.0 - gw["geo_USA"]).clip(0.0, 1.0)
    out = {
        "universe": "MSCI-World-Positionen mit S&P-500-Reuse",
        "n_titles": int(len(sp)),
        "weight_pct": float(w.sum()),
        "weighted_foreign_revenue_share_pct": float(np.sum(foreign * w) / np.sum(w) * 100),
        "weighted_us_revenue_share_pct": float(np.sum(gw["geo_USA"] * w) / np.sum(w) * 100),
    }
    for h in (5, 10):
        # Konsumwachstum der Geo-Blöcke in USD (wie in der S&P-Makro-Brücke)
        cons = blocks["consumer_usd_5y" if h == 5 else "consumer_usd_10y"]
        # USA-nahe Entwicklung: 60/40-Brücke hat 60 % US + 40 % Ausland
        us_c = float(blocks.at["USA", "consumer_usd_5y" if h == 5 else "consumer_usd_10y"])
        # Gewichtetes Auslandskonsumwachstum der S&P-Titel (ohne US-Anteil)
        foreign_g = gw.drop(columns=["geo_USA"]).to_numpy() @ np.array([float(cons.get(b, np.nan)) for b in BLOCKS if b != "USA"])
        denom = gw.drop(columns=["geo_USA"]).sum(axis=1).replace(0, np.nan)
        foreign_g = foreign_g / denom.to_numpy()
        foreign_g = np.where(np.isfinite(foreign_g), foreign_g, np.nan)
        # Geo-gewichtetes Konsumwachstum je Titel inkl. USA
        geo_g = gw.to_numpy() @ np.array([float(cons.get(b, np.nan)) for b in BLOCKS])
        ok = np.isfinite(geo_g) & np.isfinite(foreign_g)
        out[f"foreign_consumer_growth_weighted_{h}y_pct"] = float(np.sum(foreign_g[ok] * w[ok]) / np.sum(w[ok]) * 100) if ok.any() else np.nan
        out[f"geo_consumer_growth_weighted_{h}y_pct"] = float(np.sum(geo_g[ok] * w[ok]) / np.sum(w[ok]) * 100) if ok.any() else np.nan
        out[f"us_consumer_growth_{h}y_pct"] = us_c * 100
        # 60/40-Revenue-Brücke ohne Margenaufschlag: 60 % US + 40 % gewichtetes Ausland
        out[f"bridge_6040_consumer_{h}y_pct"] = (0.60 * us_c + 0.40 * out[f"foreign_consumer_growth_weighted_{h}y_pct"] / 100) * 100
        out[f"difference_geo_vs_6040_{h}y_pp"] = out[f"geo_consumer_growth_weighted_{h}y_pct"] - out[f"bridge_6040_consumer_{h}y_pct"]
    return pd.DataFrame([out])


def write_report(df, grid, alpha, boot, fb, geo6040, term):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Reports
    report = {
        "stand": "2026-12-19",
        "methodik": {
            "individual_wacc": "Ke_i = rf_i + Beta_i * ERP_i; WACC_i = E/V*Ke_i + D/V*Kd_i*(1-t_i); Kd_i und t_i aus Perplexity-XLSX, Beta (S&P 500: bestehendes 5J-Tagesbeta; Ex-US: 5J-Wochenrenditen gegen URTH, FX-adjustiert, Blume-adjustiert) mit sektoralem Bottom-up-Fallback.",
            "terminal_growth_sector": "tg_i = clip(geo-gewichtetes nominales BIP-Wachstum 10J + Sektor-Spread (Median historischer Umsatz-CAGR minus BIP, +/-1,5 pp), 0,5 %, min(3,5 %, rf_i - 0,5 pp))",
            "terminal_margin_sector": "Sektor-Median positiver FCFF-/FCFE-Margen; FCFF/EV- und FCFE/Ke-Titel rampen von aktueller Marge auf Sektor-Median; Target-Margin nutzt Sektor-Median der Zielmarge.",
            "alpha_sensitivity": "Alpha = 0, linearer Alpha-Fade über H, Prognosepfad mit Fade auf tg 2,5 %, realisierter Umsatz-CAGR.",
            "horizon_matching": "Prognose-CAGR = geometrisches Mittel des Pfads g_t = g_forecast + (tg - g_forecast)*(t-1)/(H-1).",
            "bootstrap": "Gewichteter Unternehmens-Bootstrap (n=1.000, Seed 42, Resampling mit Zurücklegen; Gewichte der gezogenen Firmen).",
            "geo_6040": "S&P-500-Reuse-Titel: tatsächlicher Auslandsumsatzanteil aus TradingView-Regionen; geo-gewichtetes Konsumwachstum in USD vs. 60/40-Brücke (60 % US, 40 % Ausland).",
        },
        "baseline_validation": {
            "max_abs_diff_recomputed_5y": float(np.nanmax((df["recomputed_base_5y"] - df["implied_5y"]).abs())),
            "max_abs_diff_recomputed_10y": float(np.nanmax((df["recomputed_base_10y"] - df["implied_10y"]).abs())),
        },
        "beta_sources": df["beta_source"].value_counts(dropna=False).to_dict(),
        "beta_stats": {
            "n_finite": int(df["beta_used"].notna().sum()),
            "mean": float(df["beta_used"].mean()),
            "median": float(df["beta_used"].median()),
            "p10": float(df["beta_used"].quantile(0.1)),
            "p90": float(df["beta_used"].quantile(0.9)),
        },
        "wacc_base_stats": {
            "mean": float(df["wacc"].mean()), "median": float(df["wacc"].median()),
            "p10": float(df["wacc"].quantile(0.1)), "p90": float(df["wacc"].quantile(0.9)),
        },
        "wacc_individual_stats": {
            "mean": float(df["wacc_ind"].mean()), "median": float(df["wacc_ind"].median()),
            "p10": float(df["wacc_ind"].quantile(0.1)), "p90": float(df["wacc_ind"].quantile(0.9)),
            "mean_non_sp500": float(df.loc[~df["is_sp500"], "wacc_ind"].mean()),
            "median_non_sp500": float(df.loc[~df["is_sp500"], "wacc_ind"].median()),
            "mean_sp500": float(df.loc[df["is_sp500"], "wacc_ind"].mean()),
        },
        "terminal_stats": {
            "tg_sector_median": float(df["tg_sector"].median()),
            "tg_sector_p10": float(df["tg_sector"].quantile(0.1)),
            "tg_sector_p90": float(df["tg_sector"].quantile(0.9)),
            "sector_margin_ff_median": float(df["sec_margin_ff"].median()),
        },
        "grid": grid.to_dict("records"),
        "alpha": alpha.to_dict("records"),
        "bootstrap": boot.to_dict("records"),
        "fallback": fb.to_dict("records"),
        "geo_6040": geo6040.to_dict("records"),
        "sector_terminal": term.to_dict("records"),
    }
    (OUT_DIR / "msci_world_variability_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=True), encoding="utf-8")

    grid.to_csv(OUT_DIR / "msci_world_variability_grid.csv", index=False)
    alpha.to_csv(OUT_DIR / "msci_world_alpha_sensitivity.csv", index=False)
    boot.to_csv(OUT_DIR / "msci_world_bootstrap_ci.csv", index=False)
    fb.to_csv(OUT_DIR / "msci_world_fallback_sensitivity.csv", index=False)
    geo6040.to_csv(OUT_DIR / "msci_world_geo_6040_quantification.csv", index=False)
    term.to_csv(OUT_DIR / "msci_world_sector_terminal.csv", index=False)

    # Dokumentation
    base = grid[grid.scenario_id == "published_base"].iloc[0]
    ind = grid[grid.scenario_id == "individual_wacc"].iloc[0]
    md = []
    md.append("# MSCI World: Individuelle WACCs, Parameterraster und Robustheit\n")
    md.append("**Stand:** 19.12.2026 · **Keine Anlageberatung.**\n")
    md.append("Dieses Modul ergänzt das Geo-Modell (`docs/msci_world_geo_evaluation.md`) um individuelle "
              "Diskontsätze je Unternehmen, ein Parameterraster, Sektor-Terminalwerte, Alpha-Sensitivitäten, "
              "Bootstrap-Konfidenzintervalle und Fallback-Ausweise. Alle Zahlen sind aus den vorhandenen "
              "Perplexity-XLSX, MSCI-Holdings und dem Geo-Modell reproduzierbar.\n")
    md.append("## 1. Individuelle WACCs je Unternehmen\n")
    md.append("- **Formel:** `Ke_i = rf(Berichtswährung) + Beta_i × ERP_i`; `WACC_i = E/V × Ke_i + D/V × Kd_i × (1 − t_i)`.")
    md.append("- **Daten:** `Kd_i` = TTM-Zinsaufwand / Debt (Cap 35 %, Fallback rf + 1,5 %), `t_i` = average TTM-Steuerquote (Fallback 22 %), `D/V` und `E/V` aus Debt und Marktkapitalisierung; alles aus den Perplexity-XLSX.")
    md.append("- **Beta:** S&P-500-Reuse-Titel übernehmen das bestehende 5J-Tagesbeta gegen den S&P 500 aus `sp500_reverse_dcf_summary.csv`; Ex-US-Titel werden gegen den MSCI-World-ETF (URTH) über 5J-Wochenrenditen geschätzt, mit FX-Umrechnung in die Handelswährung und Blume-Adjustment (0,67 × raw + 0,33), geklemmt auf [0,2; 2,5]. Fehlende Betas erhalten ein sektorales Bottom-up-Beta (S&P-Peers unlevered, mit eigener D/E relevered).")
    md.append(f"- **Beta-Verteilung:** Median {report['beta_stats']['median']:.2f}, P10–P90 {report['beta_stats']['p10']:.2f}–{report['beta_stats']['p90']:.2f} (n={report['beta_stats']['n_finite']}). Quellen: {report['beta_sources']}.")
    md.append(f"- **WACC Basis (veröffentlicht):** Median {report['wacc_base_stats']['median']:.2%}, P10–P90 {report['wacc_base_stats']['p10']:.2%}–{report['wacc_base_stats']['p90']:.2%}.")
    md.append(f"- **WACC individuell:** Median {report['wacc_individual_stats']['median']:.2%}, P10–P90 {report['wacc_individual_stats']['p10']:.2%}–{report['wacc_individual_stats']['p90']:.2%}; Ex-US-Mittel {report['wacc_individual_stats']['mean_non_sp500']:.2%}, S&P-Mittel {report['wacc_individual_stats']['mean_sp500']:.2%}.\n")
    md.append("| Szenario | Implied 5J | Delta 5J | Implied 10J | Delta 10J |")
    md.append("|---|---:|---:|---:|---:|")
    md.append(f"| Veröffentlichte Basis | {base.weighted_implied_5y*100:.2f} % | +{base.weighted_delta_5y_pp:.2f} pp | {base.weighted_implied_10y*100:.2f} % | +{base.weighted_delta_10y_pp:.2f} pp |")
    md.append(f"| Individuelles Beta/WACC | {ind.weighted_implied_5y*100:.2f} % | +{ind.weighted_delta_5y_pp:.2f} pp | {ind.weighted_implied_10y*100:.2f} % | +{ind.weighted_delta_10y_pp:.2f} pp |\n")
    bm = df["implied_5y"].notna()
    im = df["implied_ind_5y"].notna()
    md.append(f"- **Abdeckung:** Basis löst {int(bm.sum())} von {len(df)} Titeln ({float(df.loc[bm, 'weight_pct'].sum()):.2f} % Gewicht; {int((bm & df['weight_pct'].gt(0)).sum())} positive Gewichte in der Rasteraggregation). "
              f"Individuelles WACC löst {int(im.sum())} Titel ({float(df.loc[im, 'weight_pct'].sum()):.2f} % Gewicht), weil niedrigere Diskontsätze zusätzliche Titel lösbar machen; der Vergleich im Raster nutzt die gemeinsame Basis-Titelliste.\n")
    md.append("## 2. Parameterraster\n")
    md.append("Das Raster variiert ERP (5 % / 6 %), rf (±100 bp), Beta (1,0 vs. individuell), Terminal Growth (2,5 % vs. Sektor) und Terminalmarge (aktuell vs. Sektor-Median). "
              "Ausgewiesen sind gewichtete Implieds und Deltas; Details in `msci_world_variability_grid.csv`.\n")
    md.append("| Szenario | ERP | rf-Shift | Beta | tg | Marge | Implied 5J | Delta 5J | Implied 10J | Delta 10J |")
    md.append("|---|---:|---:|---|---|---|---:|---:|---:|---:|")
    for _, r in grid.iterrows():
        erp_disp = "—" if pd.isna(r.erp_value) else f"{r.erp_value*100:.0f} %"
        md.append(f"| {r.scenario_id} | {erp_disp} | {r.rf_shift_pp:+.0f} bp | {r.beta_mode} | {r.tg_mode} | {r.margin_mode} | "
                  f"{r.weighted_implied_5y*100:.2f} % | {r.weighted_delta_5y_pp:+.2f} pp | {r.weighted_implied_10y*100:.2f} % | {r.weighted_delta_10y_pp:+.2f} pp |")
    md.append("\n**Bandbreite im Raster:**")
    md.append(f"- 5J-Delta: {grid.weighted_delta_5y_pp.min():+.2f} bis {grid.weighted_delta_5y_pp.max():+.2f} pp")
    md.append(f"- 10J-Delta: {grid.weighted_delta_10y_pp.min():+.2f} bis {grid.weighted_delta_10y_pp.max():+.2f} pp\n")
    md.append("## 3. Sektorale Terminalwerte\n")
    md.append(f"- Sektor-`tg`: Median {report['terminal_stats']['tg_sector_median']:.2%}, P10–P90 {report['terminal_stats']['tg_sector_p10']:.2%}–{report['terminal_stats']['tg_sector_p90']:.2%}.")
    md.append(f"- Sektor-Terminalmarge FCFF: Median {report['terminal_stats']['sector_margin_ff_median']:.2%}.")
    md.append("- Details je Sektor: `msci_world_sector_terminal.csv`.\n")
    md.append("## 4. Alpha-Sensitivität und Horizont-Angleichung\n")
    md.append("| Horizont | Szenario | Prognose | Implied | Delta gewichtet | Delta Median | Delta individuelles WACC |")
    md.append("|---:|---|---:|---:|---:|---:|---:|")
    for _, r in alpha.iterrows():
        md.append(f"| {int(r.horizon_years)}J | {r.scenario} | {r.forecast_wavg*100:.2f} % | {r.implied_wavg*100:.2f} % | "
                  f"{r.delta_wavg_pp:+.2f} pp | {r.delta_median_pp:+.2f} pp | {r.delta_ind_wacc_wavg_pp:+.2f} pp |")
    md.append("\n**Lesart:** `alpha_zero` entfernt den historisch kalibrierten unternehmenseigenen Alpha-Anteil; "
              "`alpha_fade` lässt ihn über den Horizont auf null auslaufen; `horizon_matched` vergleicht mit einem Prognosepfad, "
              "der von der Ein-Jahres-Rate auf 2,5 % Terminalwachstum fadet; `realized_revenue` vergleicht mit dem tatsächlich realisierten "
              "Umsatz-CAGR. Die Differenz zwischen Basis und Alpha = 0 zeigt, wie stark die Prognose Vergangenheit fortschreibt.\n")
    md.append("## 5. Bootstrap-Konfidenzintervalle (95 %)\n")
    md.append("| Horizont | Kennzahl | Schätzer | 95 %-KI unten | 95 %-KI oben |")
    md.append("|---:|---|---:|---:|---:|")
    for _, r in boot.iterrows():
        md.append(f"| {int(r.horizon_years)}J | {r.metric} | {r.estimate*100:.2f} % | {r.ci_low_95*100:.2f} % | {r.ci_high_95*100:.2f} % |")
    md.append("\n## 6. Fallback- und Konzentrationssensitivität\n")
    md.append("| Subset | Horizont | Titel | Gewicht | Implied gewichtet | Delta Basis | Delta indiv. WACC | Delta Median |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in fb.iterrows():
        md.append(f"| {r.subset} | {int(r.horizon_years)}J | {int(r.n_titles)} | {r.weight_pct:.2f} % | "
                  f"{r.implied_wavg*100:.2f} % | {r.geo_delta_base_wavg_pp:+.2f} pp | {r.geo_delta_ind_wacc_wavg_pp:+.2f} pp | {r.geo_delta_median_pp:+.2f} pp |")
    md.append("\n## 7. Geo-Umsatzgewichte statt 60/40 (US-Export quantifiziert)\n")
    r = geo6040.iloc[0]
    md.append(f"- S&P-500-Reuse-Titel im MSCI World: {int(r.n_titles)} Titel, {r.weight_pct:.2f} % MSCI-Gewicht.")
    md.append(f"- Gewichteter Auslandsumsatzanteil: **{r.weighted_foreign_revenue_share_pct:.2f} %** (US-Umsatzanteil {r.weighted_us_revenue_share_pct:.2f} %).")
    md.append(f"- 5J: Geo-gewichtetes Konsumwachstum {r.geo_consumer_growth_weighted_5y_pct:.2f} % vs. 60/40-Brücke {r.bridge_6040_consumer_5y_pct:.2f} % → Differenz {r.difference_geo_vs_6040_5y_pp:+.2f} pp.")
    md.append(f"- 10J: Geo-gewichtetes Konsumwachstum {r.geo_consumer_growth_weighted_10y_pct:.2f} % vs. 60/40-Brücke {r.bridge_6040_consumer_10y_pct:.2f} % → Differenz {r.difference_geo_vs_6040_10y_pp:+.2f} pp.\n")
    md.append("## 8. Grenzen\n")
    md.append("- Betas (S&P 500: 5J-Tagesrenditen; Ex-US: 5J-Wochenrenditen gegen URTH) sind statistisch unsicher (Standardfehler in `fetch_company_betas.py`); Blume-Adjustment und Kappung sind dokumentierte Stabilisierungen.")
    md.append("- S&P-500-Reuse-Titel behalten ihr US-RF/US-ERP-basiertes WACC; ein einheitliches globales ERP würde die S&P-Implieds leicht verändern.")
    md.append("- Sektor-`tg` ist an historisches 10J-BIP-Wachstum gekoppelt; die Sektor-Spreads sind aus realisierten Umsatz-CAGRs abgeleitet und damit backward-looking.")
    md.append("- Terminalmargen-Szenario ist ein zusätzlicher Datenpunkt, keine Prognose; bei Finanzwerten bleibt das DDM unverändert.")
    md.append("- Bootstrap-CIs berücksichtigen nur die Unsicherheit der Gewichtung/Stichprobe, nicht die Modellunsicherheit der Parameter (dafür ist das Raster da).")
    (DOC).write_text("\n".join(md), encoding="utf-8-sig")
    print("Wrote report:", DOC)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("1/7 Daten laden und WACC je Titel bauen ...", flush=True)
    df = build_unified()
    print(f"   Zeilen: {len(df)}, Beta-Quellen: {df['beta_source'].value_counts().to_dict()}", flush=True)
    df, term = add_sector_terminal(df)
    print("2/7 Baseline validieren und individuelles WACC rechnen ...", flush=True)
    df = compute_baseline_and_individual(df)
    # wichtigste Ausgabespalten
    out_cols = [
        "xls_ticker", "symbol", "name", "sector", "region", "country_iso3", "is_sp500",
        "weight_pct", "reporting_ccy", "source_model", "model", "geo_method",
        "business_mix_source", "beta_raw", "beta_used", "beta_source", "beta_obs",
        "rf", "kd", "tax_rate", "dw", "ew", "erp_base", "ke", "wacc", "ke_ind", "wacc_ind",
        "rate_base", "rate_ind", "implied_5y", "implied_10y", "recomputed_base_5y",
        "recomputed_base_10y", "implied_ind_5y", "implied_ind_10y",
        "geo_alpha_5y", "geo_alpha_10y", "geo_forecast_5y", "geo_forecast_10y",
        "geo_delta_base_5y", "geo_delta_base_10y", "geo_delta_ind_5y", "geo_delta_ind_10y",
        "geo_delta_base_5y" if False else "geo_delta_base_5y",
        "gdp_proxy_10y", "sector_rev_spread", "tg_sector",
        "sec_margin_ff", "sec_margin_fcfe", "hist_rev_cagr_5y", "hist_rev_cagr_10y",
    ]
    out_cols = list(dict.fromkeys(out_cols))
    df[out_cols].to_csv(OUT_DIR / "msci_world_individual_wacc_company.csv", index=False)
    print("3/7 Parameterraster ...", flush=True)
    grid = run_grid(df)
    print(f"   Raster: {len(grid)} Szenarien", flush=True)
    print("4/7 Alpha-Sensitivität ...", flush=True)
    alpha = alpha_sensitivity(df)
    print("5/7 Bootstrap ...", flush=True)
    boot = bootstrap_ci(df, n_boot=1000, seed=42)
    print("6/7 Fallback- und Geo-60/40-Auswertung ...", flush=True)
    fb = fallback_sensitivity(df)
    geo6040 = geo_6040_quantification(df)
    print("7/7 Report schreiben ...", flush=True)
    write_report(df, grid, alpha, boot, fb, geo6040, term)
    print("\nKernzahlen:")
    show = grid[grid.scenario_id.isin(["published_base", "individual_wacc"])][
        ["scenario_id", "weighted_implied_5y", "weighted_delta_5y_pp", "weighted_implied_10y", "weighted_delta_10y_pp"]
    ]
    print(show.to_string(index=False))
    print("\nAlpha:")
    print(alpha[["horizon_years", "scenario", "forecast_wavg", "delta_wavg_pp", "delta_median_pp"]].to_string(index=False))
    print("\nBootstrap:")
    print(boot[["horizon_years", "metric", "estimate", "ci_low_95", "ci_high_95"]].to_string(index=False))
    print("\nGrid range 5J/10J delta pp:", round(grid.weighted_delta_5y_pp.min(), 2), round(grid.weighted_delta_5y_pp.max(), 2),
          "|", round(grid.weighted_delta_10y_pp.min(), 2), round(grid.weighted_delta_10y_pp.max(), 2))
    print("\nGeo-60/40:", geo6040.to_dict("records")[0])


if __name__ == "__main__":
    main()
