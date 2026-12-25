#!/usr/bin/env python3
"""Reverse-DCF-Implied-FCF g vs. Forward-CapEx g: Delta = FCF g - CapEx g.

Das Modul veraendert keine Reverse-DCF- oder Makro-Prognose-Baseline.
Es liest:
- bestehende Reverse-DCF-Implieds (`implied_5y`, `implied_10y`): das sind die
  markt-implizierten Forward-FCF-Wachstumsraten (FCF g).
- neue Forward-CapEx-Pfade aus `results/msci_world/capex_trends/`:
  3J-Log-Trend, Decay 0.95 pro Quartal, Saisonfaktoren je Zielquartal,
  40 Quartale (2026Q3-2036Q2) fuer 5J-/10J-CAGR.
- bestehende Forward-Umsatzprognosen nur als Nebenvergleich (FCF-Proxy bei
  konstanter Marge); sie ersetzen nicht das Reverse-DCF-Implied.

Delta je Unternehmen und Horizont h in {5, 10}:
  Delta_scaled = Implied_FCF_g - w_b2b_tech * Forward_CapEx_g   (Hauptmethode)
  Delta_raw    = Implied_FCF_g - Forward_CapEx_g                (nur Diagnose)
Positive Werte: Markt preist mehr FCF-Wachstum ein als der CapEx-Trend
stuetzt. Negative Werte: CapEx-Trend liegt ueber der eingepreisten FCF-Huerde.
Der Forward-CapEx-Pfad fliesst NICHT in die Reverse-DCF-Gleichungen ein.

Geschaeftsmix-Gewichte (Summe je Titel = 1): w_consumer_pce, w_b2b_tech,
w_industrials_gfcf, w_other. Fuer das Delta wird standardmaessig w_b2b_tech
verwendet.

Annahmen: Financials (Margen, Reinvestitionsquote) bleiben annaehernd gleich;
unter dieser Annahme ist die FCF-g-Huerde direkt mit CapEx g vergleichbar.
Keine Anlageberatung.

Outputs unter results/msci_world/capex_fcf_delta/:
- capex_forecast_path.csv
- capex_forecast_drivers.csv
- capex_fcf_delta_company_sp500.csv
- capex_fcf_delta_company_msci_world.csv
- capex_fcf_delta_summary.csv
- capex_fcf_delta_by_block.csv
- capex_fcf_delta_report.json
Doku: docs/capex_fcf_delta.md

Run:
  python3 scripts/build_capex_fcf_delta.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CAPEX_Q = ROOT / "results/msci_world/capex_trends/capex_trends_quarterly.csv"
SP_COMPANY = ROOT / "results/multifactor_macro/sp500_multifactor_macro_company.csv"
SP_MAP = ROOT / "results/msci_world/msci_world_geo_company.csv"
MSCI_COMPANY = ROOT / "results/msci_world/msci_world_geo_company.csv"
MSCI_MIX = ROOT / "data/manifests/msci_world_tv_business_mix.csv"

OUT_DIR = ROOT / "results/msci_world/capex_fcf_delta"
DOC_PATH = ROOT / "docs/capex_fcf_delta.md"

START = pd.Period("2016Q3", freq="Q")
HORIZON = 40
DECAY = 0.95
B2B_THRESHOLD = 0.50


def qlabel(p: pd.Period) -> str:
    return f"{p.year}Q{p.quarter}"


def load_capex_history() -> pd.DataFrame:
    q = pd.read_csv(CAPEX_Q)
    q["period"] = pd.PeriodIndex(q["quarter_label"], freq="Q")
    return q.sort_values(["scope", "period"]).reset_index(drop=True)


def build_forecasts(q: pd.DataFrame):
    paths = []
    drivers = []
    for scope, g in q.groupby("scope", sort=False):
        g = g.sort_values("period").reset_index(drop=True)
        sa = g["sa_index"].to_numpy(float)
        raw = g["raw_index"].to_numpy(float)
        if len(sa) < 12:
            continue
        x = np.arange(12, dtype=float)
        slope = float(np.polyfit(x, np.log(sa[-12:]), 1)[0])
        fac_q = {
            int(qq): float(g.loc[g["period"].dt.quarter == qq, "seasonal_factor"].mean())
            for qq in (1, 2, 3, 4)
        }
        last_p = g["period"].iloc[-1]
        sa_f = float(sa[-1])
        raw_map = {p: float(v) for p, v in zip(g["period"], raw)}
        path_rows = []
        for k in range(1, HORIZON + 1):
            slope_k = slope * (DECAY ** (k - 1))
            sa_f *= float(np.exp(slope_k))
            p = last_p + k
            raw_f = sa_f * fac_q[p.quarter]
            prior_p = p - 4
            prior_raw = raw_map.get(prior_p)
            if prior_raw is None:
                prior_row = [r for r in path_rows if r["period"] == qlabel(prior_p)]
                prior_raw = prior_row[0]["raw_index_forecast"] if prior_row else np.nan
            yoy = raw_f / prior_raw - 1.0 if (prior_raw is not None and np.isfinite(prior_raw) and prior_raw > 0) else np.nan
            row = {
                "scope": scope,
                "period": qlabel(p),
                "horizon_k": k,
                "sa_index_forecast": sa_f,
                "raw_index_forecast": raw_f,
                "seasonal_factor": fac_q[p.quarter],
                "slope_quarterly_log": slope_k,
                "yoy_pct": yoy * 100.0 if np.isfinite(yoy) else np.nan,
            }
            path_rows.append(row)
            paths.append(row)
        f = pd.DataFrame(path_rows)
        raw_last = float(raw[-1])
        raw_5y = float(f["raw_index_forecast"].iloc[19])
        raw_10y = float(f["raw_index_forecast"].iloc[39])
        trailing4 = float(raw[-4:].sum())
        next4 = float(f["raw_index_forecast"].iloc[:4].sum())
        year2 = float(f["raw_index_forecast"].iloc[4:8].sum())
        yoy = f["yoy_pct"].to_numpy(float)
        hist = g[g["period"] >= START]["raw_index"].pct_change(4, fill_method=None).dropna()
        drivers.append({
            "scope": scope,
            "start_period": qlabel(g["period"].iloc[0]),
            "latest_complete": qlabel(last_p),
            "latest_raw_index": raw_last,
            "latest_hist_yoy_pct": float(hist.iloc[-1] * 100.0) if len(hist) else np.nan,
            "hist_mean_yoy_pct": float(hist.mean() * 100.0) if len(hist) else np.nan,
            "trend_3y_log_cagr_pct": float((np.exp(slope * 4.0) - 1.0) * 100.0),
            "decay_per_quarter": DECAY,
            "forecast_horizon_quarters": HORIZON,
            "driver_short_pct": float(np.nanmean(yoy[:4])),
            "driver_long_pct": float(np.nanmean(yoy[4:8])),
            "next4_ttm_yoy_pct": float((next4 / trailing4 - 1.0) * 100.0),
            "year2_ttm_yoy_pct": float((year2 / next4 - 1.0) * 100.0),
            "fwd_capex_5y_cagr_pct": float(((raw_5y / raw_last) ** (1.0 / 5.0) - 1.0) * 100.0),
            "fwd_capex_10y_cagr_pct": float(((raw_10y / raw_last) ** (1.0 / 10.0) - 1.0) * 100.0),
            "raw_forecast_5y": raw_5y,
            "raw_forecast_10y": raw_10y,
        })
    return pd.DataFrame(paths), pd.DataFrame(drivers)


def load_sp_universe() -> pd.DataFrame:
    comp = pd.read_csv(SP_COMPANY).rename(columns={"ticker": "company_id"})
    geo = pd.read_csv(SP_MAP, usecols=["sp500_ticker", "home_block"]).dropna()
    bmap = geo.drop_duplicates("sp500_ticker").set_index("sp500_ticker")["home_block"]
    comp["block"] = comp["company_id"].map(bmap).fillna("USA")
    out = pd.DataFrame({
        "company_id": comp["company_id"].astype(str),
        "name": comp["name"].astype(str),
        "sector": comp["gics_sector"].astype(str),
        "block": comp["block"],
        "weight_pct": pd.to_numeric(comp["weight_norm_pct"], errors="coerce"),
        "w_consumer_pce": pd.to_numeric(comp["w_consumer_pce"], errors="coerce").fillna(0.0),
        "w_b2b_tech": pd.to_numeric(comp["w_b2b_tech"], errors="coerce").fillna(0.0),
        "w_industrials_gfcf": pd.to_numeric(comp["w_industrials_gfcf"], errors="coerce").fillna(0.0),
        "w_other": pd.to_numeric(comp["w_other"], errors="coerce").fillna(0.0),
        "fcf_g_5y_pct": pd.to_numeric(comp["implied_5y"], errors="coerce") * 100.0,
        "fcf_g_10y_pct": pd.to_numeric(comp["implied_10y"], errors="coerce") * 100.0,
        "fcf_forecast_5y_pct": pd.to_numeric(comp["g_forecast"], errors="coerce") * 100.0,
        "fcf_forecast_10y_pct": pd.to_numeric(comp["g_forecast"], errors="coerce") * 100.0,
        "fcf_g_source": "S&P 500 Hybrid-Reverse-DCF (implizites Umsatz-/FCF-Wachstum)",
        "forecast_source": "S&P 500 Multi-Faktor 5%-Szenario (Umsatz; FCF-Proxy bei konstanter Marge)",
    })
    out["universe"] = "S&P 500"
    return out


def load_msci_universe() -> pd.DataFrame:
    comp = pd.read_csv(MSCI_COMPANY)
    comp = comp[comp["weight_pct"] > 0].copy()
    w_cols = ["w_consumer_pce", "w_b2b_tech", "w_industrials_gfcf", "w_other"]
    mix = pd.read_csv(MSCI_MIX)[["xls_row_id"] + w_cols]
    comp = comp.merge(mix, on="xls_row_id", how="left")
    for wc in w_cols:
        comp[wc] = pd.to_numeric(comp[wc], errors="coerce")
        ai_col = f"ai_{wc}"
        if ai_col in comp.columns:
            comp[wc] = comp[wc].fillna(pd.to_numeric(comp[ai_col], errors="coerce"))
        comp[wc] = comp[wc].fillna(0.0).clip(0.0, 1.0)
    comp["company_id"] = comp["symbol"].astype(str) + "|" + comp["xls_row_id"].astype(str)
    comp["block"] = comp["home_block"].fillna("REST_WORLD")
    out = pd.DataFrame({
        "company_id": comp["company_id"],
        "name": comp["name"].astype(str),
        "sector": comp["sector"].astype(str),
        "block": comp["block"],
        "weight_pct": pd.to_numeric(comp["weight_pct"], errors="coerce"),
        "w_consumer_pce": comp["w_consumer_pce"],
        "w_b2b_tech": comp["w_b2b_tech"],
        "w_industrials_gfcf": comp["w_industrials_gfcf"],
        "w_other": comp["w_other"],
        "fcf_g_5y_pct": pd.to_numeric(comp["implied_5y"], errors="coerce") * 100.0,
        "fcf_g_10y_pct": pd.to_numeric(comp["implied_10y"], errors="coerce") * 100.0,
        "fcf_forecast_5y_pct": pd.to_numeric(comp["geo_forecast_5y"], errors="coerce") * 100.0,
        "fcf_forecast_10y_pct": pd.to_numeric(comp["geo_forecast_10y"], errors="coerce") * 100.0,
        "fcf_g_source": "MSCI Reverse-DCF (implizites Umsatz-/FCF-Wachstum)",
        "forecast_source": "MSCI Geo-Modell mit TradingView-Business-Mix (Umsatz; FCF-Proxy bei konstanter Marge)",
    })
    out["universe"] = "MSCI World"
    return out


def add_deltas(comp: pd.DataFrame, drv_map: dict) -> pd.DataFrame:
    out = comp.copy()
    world5 = float(drv_map["WORLD"]["fwd_capex_5y_cagr_pct"])
    world10 = float(drv_map["WORLD"]["fwd_capex_10y_cagr_pct"])
    block5 = out["block"].map(lambda b: drv_map.get(b, drv_map["REST_WORLD"])["fwd_capex_5y_cagr_pct"]).fillna(world5)
    block10 = out["block"].map(lambda b: drv_map.get(b, drv_map["REST_WORLD"])["fwd_capex_10y_cagr_pct"]).fillna(world10)
    out["fwd_capex_5y_world_pct"] = world5
    out["fwd_capex_10y_world_pct"] = world10
    out["fwd_capex_5y_regional_pct"] = block5.astype(float)
    out["fwd_capex_10y_regional_pct"] = block10.astype(float)
    w = pd.to_numeric(out["w_b2b_tech"], errors="coerce").fillna(0.0)
    for variant in ("world", "regional"):
        for h in (5, 10):
            cap = out[f"fwd_capex_{h}y_{variant}_pct"]
            fcf = out[f"fcf_g_{h}y_pct"]
            fc = out[f"fcf_forecast_{h}y_pct"]
            out[f"delta_{h}y_{variant}_raw_pp"] = fcf - cap
            out[f"delta_{h}y_{variant}_scaled_pp"] = fcf - w * cap
            out[f"delta_forecast_{h}y_{variant}_raw_pp"] = fc - cap
            out[f"delta_forecast_{h}y_{variant}_scaled_pp"] = fc - w * cap
    return out


def summarize(df: pd.DataFrame, universe: str, group: str, variant: str,
              total_universe_weight: float) -> dict:
    weight = pd.to_numeric(df["weight_pct"], errors="coerce").fillna(0.0)
    valid = weight > 0

    def wavg(col):
        s = pd.to_numeric(df[col], errors="coerce")
        m = s.notna() & valid
        if not m.any():
            return np.nan
        return float(np.sum(s[m] * weight[m]) / np.sum(weight[m]))

    def med(col):
        s = pd.to_numeric(df[col], errors="coerce")
        return float(s.median()) if s.notna().any() else np.nan

    def mean(col):
        s = pd.to_numeric(df[col], errors="coerce")
        return float(s.mean()) if s.notna().any() else np.nan

    def pos_share_weight(col):
        s = pd.to_numeric(df[col], errors="coerce")
        m = s.notna() & valid
        if not m.any():
            return np.nan
        return float(weight[m & (s > 0)].sum() / weight[m].sum() * 100.0)

    def pos_share_count(col):
        s = pd.to_numeric(df[col], errors="coerce")
        m = s.notna()
        return float((s[m] > 0).mean() * 100.0) if m.any() else np.nan

    d_raw5 = f"delta_5y_{variant}_raw_pp"
    d_raw10 = f"delta_10y_{variant}_raw_pp"
    d_sc5 = f"delta_5y_{variant}_scaled_pp"
    d_sc10 = f"delta_10y_{variant}_scaled_pp"
    fc_raw5 = f"delta_forecast_5y_{variant}_raw_pp"
    fc_raw10 = f"delta_forecast_10y_{variant}_raw_pp"

    out = {
        "universe": universe,
        "group": group,
        "variant": variant,
        "n_companies": int(len(df)),
        "n_with_fcf_g": int(df["fcf_g_5y_pct"].notna().sum()),
        "n_with_fcf_forecast": int(df["fcf_forecast_5y_pct"].notna().sum()),
        "weight_sum_pct": float(weight[valid].sum()),
        "weight_share_of_universe_pct": float(weight[valid].sum() / total_universe_weight * 100.0) if total_universe_weight > 0 else np.nan,
        "weighted_w_b2b_tech_pct": float(wavg("w_b2b_tech") * 100.0),
        "weighted_fcf_g_5y_pct": wavg("fcf_g_5y_pct"),
        "weighted_fcf_g_10y_pct": wavg("fcf_g_10y_pct"),
        "weighted_fcf_forecast_5y_pct": wavg("fcf_forecast_5y_pct"),
        "weighted_fcf_forecast_10y_pct": wavg("fcf_forecast_10y_pct"),
        "weighted_fwd_capex_5y_pct": wavg(f"fwd_capex_5y_{variant}_pct"),
        "weighted_fwd_capex_10y_pct": wavg(f"fwd_capex_10y_{variant}_pct"),
        "weighted_delta_5y_raw_pp": wavg(d_raw5),
        "weighted_delta_10y_raw_pp": wavg(d_raw10),
        "equal_weight_delta_5y_raw_pp": mean(d_raw5),
        "median_delta_5y_raw_pp": med(d_raw5),
        "share_positive_delta_5y_raw_pct": pos_share_count(d_raw5),
        "weight_share_positive_delta_5y_raw_pct": pos_share_weight(d_raw5),
        "weighted_delta_5y_scaled_pp": wavg(d_sc5),
        "weighted_delta_10y_scaled_pp": wavg(d_sc10),
        "equal_weight_delta_5y_scaled_pp": mean(d_sc5),
        "median_delta_5y_scaled_pp": med(d_sc5),
        "weighted_delta_forecast_5y_raw_pp": wavg(fc_raw5),
        "weighted_delta_forecast_10y_raw_pp": wavg(fc_raw10),
    }
    out["fcf_g_source"] = str(df["fcf_g_source"].iloc[0]) if len(df) else ""
    out["forecast_source"] = str(df["forecast_source"].iloc[0]) if len(df) else ""
    return out


def signed(x: float, digits: int = 1) -> str:
    if not np.isfinite(x):
        return "n/a"
    return f"{x:+.{digits}f}"


def fnum(x: float, digits: int = 1) -> str:
    if not np.isfinite(x):
        return "n/a"
    return f"{x:.{digits}f}"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    q = load_capex_history()
    paths, drv = build_forecasts(q)
    paths.to_csv(OUT_DIR / "capex_forecast_path.csv", index=False, encoding="utf-8-sig")
    drv.to_csv(OUT_DIR / "capex_forecast_drivers.csv", index=False, encoding="utf-8-sig")
    drv_map = {
        r.scope: {
            "fwd_capex_5y_cagr_pct": float(r.fwd_capex_5y_cagr_pct),
            "fwd_capex_10y_cagr_pct": float(r.fwd_capex_10y_cagr_pct),
        }
        for r in drv.itertuples()
    }

    sp = add_deltas(load_sp_universe(), drv_map)
    ms = add_deltas(load_msci_universe(), drv_map)
    sp.to_csv(OUT_DIR / "capex_fcf_delta_company_sp500.csv", index=False, encoding="utf-8-sig")
    ms.to_csv(OUT_DIR / "capex_fcf_delta_company_msci_world.csv", index=False, encoding="utf-8-sig")

    summary_rows = []
    block_rows = []
    for universe, df in (("S&P 500", sp), ("MSCI World", ms)):
        total_w = float(pd.to_numeric(df["weight_pct"], errors="coerce").fillna(0.0).sum())
        groups = [("gesamt", df), ("B2B/Tech (w_b2b_tech >= 0.5)", df[df["w_b2b_tech"] >= B2B_THRESHOLD])]
        for gname, gdf in groups:
            for variant in ("world", "regional"):
                summary_rows.append(summarize(gdf, universe, gname, variant, total_w))
        b2b = df[df["w_b2b_tech"] >= B2B_THRESHOLD]
        for block, gdf in b2b.groupby("block", sort=True):
            if len(gdf) == 0:
                continue
            z = summarize(gdf, universe, "B2B/Tech (w_b2b_tech >= 0.5)", "regional", total_w)
            z["block"] = block
            block_rows.append(z)
    summary = pd.DataFrame(summary_rows)
    by_block = pd.DataFrame(block_rows)
    summary.to_csv(OUT_DIR / "capex_fcf_delta_summary.csv", index=False, encoding="utf-8-sig")
    by_block.to_csv(OUT_DIR / "capex_fcf_delta_by_block.csv", index=False, encoding="utf-8-sig")

    def srow(universe, group, variant):
        z = summary[(summary.universe == universe) & (summary.group == group) & (summary.variant == variant)]
        return z.iloc[0]

    world_drv = drv[drv.scope == "WORLD"].iloc[0]
    report = {
        "stand": "2026-12-20",
        "method": {
            "main_method": "scaled",
            "delta_fcf_scaled": "Reverse-DCF-Implied_FCF_g - w_b2b_tech * Forward_CapEx_g (Prozentpunkte; Hauptmethode)",
            "delta_fcf_raw": "Reverse-DCF-Implied_FCF_g - Forward_CapEx_g (Prozentpunkte; nur Diagnose)",
            "fcf_g": "Bestehende Reverse-DCF-Implieds (implied_5y, implied_10y), unveraendert; nicht neu geschaetzt.",
            "forecast_context": "Bestehende Forward-Umsatzprognose als FCF-Proxy bei konstanten Financials; nur Nebenvergleich, nicht Haupt-Delta.",
            "capex_forecast": f"3J-Log-Trend des saisonbereinigten MSCI-CapEx-Index, Decay {DECAY} pro Quartal, Saisonfaktoren je Zielquartal, 40 Quartale; 5J/10J-CAGR aus 2026Q2 bis 2031Q2/2036Q2.",
            "capex_not_in_reverse_dcf": True,
        },
        "latest_complete_quarter": str(world_drv.latest_complete),
        "world_forward_capex_5y_cagr_pct": float(world_drv.fwd_capex_5y_cagr_pct),
        "world_forward_capex_10y_cagr_pct": float(world_drv.fwd_capex_10y_cagr_pct),
        "world_next4q_avg_yoy_pct": float(world_drv.driver_short_pct),
        "world_year2_avg_yoy_pct": float(world_drv.driver_long_pct),
        "universes": {},
    }
    for universe in ("S&P 500", "MSCI World"):
        report["universes"][universe] = {}
        for group, key in (("gesamt", "all"), ("B2B/Tech (w_b2b_tech >= 0.5)", "b2b_tech")):
            report["universes"][universe][key] = {}
            for variant in ("world", "regional"):
                r = srow(universe, group, variant)
                report["universes"][universe][key][variant] = {
                    "n_companies": int(r.n_companies),
                    "weight_share_of_universe_pct": float(r.weight_share_of_universe_pct),
                    "weighted_w_b2b_tech_pct": float(r.weighted_w_b2b_tech_pct),
                    "fcf_g_5y_pct": float(r.weighted_fcf_g_5y_pct),
                    "fcf_g_10y_pct": float(r.weighted_fcf_g_10y_pct),
                    "fwd_capex_5y_pct": float(r.weighted_fwd_capex_5y_pct),
                    "fwd_capex_10y_pct": float(r.weighted_fwd_capex_10y_pct),
                    "delta_fcf_5y_raw_pp": float(r.weighted_delta_5y_raw_pp),
                    "delta_fcf_10y_raw_pp": float(r.weighted_delta_10y_raw_pp),
                    "delta_fcf_5y_scaled_pp": float(r.weighted_delta_5y_scaled_pp),
                    "delta_fcf_10y_scaled_pp": float(r.weighted_delta_10y_scaled_pp),
                    "median_delta_fcf_5y_raw_pp": float(r.median_delta_5y_raw_pp),
                    "fcf_forecast_5y_pct": float(r.weighted_fcf_forecast_5y_pct),
                    "fcf_forecast_10y_pct": float(r.weighted_fcf_forecast_10y_pct),
                    "delta_forecast_vs_capex_5y_raw_pp": float(r.weighted_delta_forecast_5y_raw_pp),
                    "delta_forecast_vs_capex_10y_raw_pp": float(r.weighted_delta_forecast_10y_raw_pp),
                }
    with open(OUT_DIR / "capex_fcf_delta_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # Doku
    L = []
    L.append("# Reverse-DCF-FCF g vs. Forward CapEx: Delta = FCF g − CapEx g")
    L.append("")
    L.append("**Stand:** 2026-12-20  ")
    L.append("**Skript:** `scripts/build_capex_fcf_delta.py`  ")
    L.append("**Outputs:** `results/msci_world/capex_fcf_delta/`  ")
    L.append("**Keine Anlageberatung.**")
    L.append("")
    L.append("## Kurzfazit")
    L.append("")
    for universe in ("S&P 500", "MSCI World"):
        rb = srow(universe, "B2B/Tech (w_b2b_tech >= 0.5)", "world")
        ra = srow(universe, "gesamt", "world")
        L.append(
            f"- **{universe} B2B/Tech (world, {int(rb.n_companies)} Titel, {rb.weight_share_of_universe_pct:.1f} % Indexgewicht):** "
            f"Reverse-DCF-FCF g {fnum(rb.weighted_fcf_g_5y_pct)} % (5J) / {fnum(rb.weighted_fcf_g_10y_pct)} % (10J) "
            f"vs. Forward-CapEx {fnum(rb.weighted_fwd_capex_5y_pct)} % / {fnum(rb.weighted_fwd_capex_10y_pct)} % → "
            f"**Delta skaliert {signed(rb.weighted_delta_5y_scaled_pp)} / {signed(rb.weighted_delta_10y_scaled_pp)} pp** "
            f"(raw als Diagnose {signed(rb.weighted_delta_5y_raw_pp)} / {signed(rb.weighted_delta_10y_raw_pp)} pp)."
        )
        L.append(
            f"- **{universe} gesamt:** FCF g {fnum(ra.weighted_fcf_g_5y_pct)} % / {fnum(ra.weighted_fcf_g_10y_pct)} % "
            f"vs. CapEx {fnum(ra.weighted_fwd_capex_5y_pct)} % / {fnum(ra.weighted_fwd_capex_10y_pct)} % → "
            f"Delta skaliert {signed(ra.weighted_delta_5y_scaled_pp)} / {signed(ra.weighted_delta_10y_scaled_pp)} pp "
            f"(raw als Diagnose {signed(ra.weighted_delta_5y_raw_pp)} / {signed(ra.weighted_delta_10y_raw_pp)} pp)."
        )
    L.append("")
    L.append("Lesart: **positiv** = markt-implizites FCF-Wachstum liegt über dem Forward-CapEx-Trend; **negativ** = CapEx-Trend liegt über der FCF-Hürde. "
             "**Standard ist `scaled`:** CapEx g wird vor der Subtraktion mit dem B2B/Tech-Anteil `w_b2b_tech` multipliziert. "
             "`raw` (ohne Skalierung) ist nur eine Diagnose. Der Forward-CapEx-Pfad fließt nicht in die Reverse-DCF-Gleichungen ein.")
    L.append("")
    L.append("## 1. Forward CapEx (gedämpfter Log-Trend + Saison)")
    L.append("")
    L.append("| Region | 3J-Log-Trend | nächste 4Q Ø YoY | Jahr 2 Ø YoY | Forward CapEx 5J CAGR | Forward CapEx 10J CAGR |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for r in drv.itertuples(index=False):
        L.append(f"| {r.scope} | {fnum(r.trend_3y_log_cagr_pct)} % | {signed(r.driver_short_pct)} % | {signed(r.driver_long_pct)} % | "
                 f"{signed(r.fwd_capex_5y_cagr_pct)} % | {signed(r.fwd_capex_10y_cagr_pct)} % |")
    L.append("")
    L.append(f"Letztes vollständiges CapEx-Quartal: **{world_drv.latest_complete}**. Decay {DECAY} pro Quartal; "
             f"40 Quartale Prognosepfad; Saisonfaktoren je Zielquartal.")
    L.append("")
    L.append("## 2. Delta je Universum und Gruppe (Variante world)")
    L.append("")
    L.append("| Universum | Gruppe | n | Indexgewicht | Ø w_b2b | FCF g 5J | FCF g 10J | CapEx g 5J | CapEx g 10J | Delta skaliert 5J | Delta skaliert 10J | Median skaliert 5J | Delta raw 10J (Diagnose) |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for universe in ("S&P 500", "MSCI World"):
        for group in ("gesamt", "B2B/Tech (w_b2b_tech >= 0.5)"):
            r = srow(universe, group, "world")
            L.append(
                f"| {universe} | {group} | {int(r.n_companies)} | {fnum(r.weight_share_of_universe_pct)} % | {fnum(r.weighted_w_b2b_tech_pct)} % | "
                f"{fnum(r.weighted_fcf_g_5y_pct)} % | {fnum(r.weighted_fcf_g_10y_pct)} % | "
                f"{fnum(r.weighted_fwd_capex_5y_pct)} % | {fnum(r.weighted_fwd_capex_10y_pct)} % | "
                f"{signed(r.weighted_delta_5y_scaled_pp)} pp | {signed(r.weighted_delta_10y_scaled_pp)} pp | "
                f"{signed(r.median_delta_5y_scaled_pp)} pp | {signed(r.weighted_delta_10y_raw_pp)} pp |"
            )
    L.append("")
    L.append("## 3. Regionale Variante (Heimatblock-CapEx)")
    L.append("")
    L.append("| Universum | Gruppe | FCF g 5J | CapEx g 5J | Delta skaliert 5J | Delta skaliert 10J | Delta raw 5J (Diagnose) | Delta raw 10J (Diagnose) |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for universe in ("S&P 500", "MSCI World"):
        for group in ("gesamt", "B2B/Tech (w_b2b_tech >= 0.5)"):
            r = srow(universe, group, "regional")
            L.append(
                f"| {universe} | {group} | {fnum(r.weighted_fcf_g_5y_pct)} % | {fnum(r.weighted_fwd_capex_5y_pct)} % | "
                f"{signed(r.weighted_delta_5y_scaled_pp)} pp | {signed(r.weighted_delta_10y_scaled_pp)} pp | "
                f"{signed(r.weighted_delta_5y_raw_pp)} pp | {signed(r.weighted_delta_10y_raw_pp)} pp |"
            )
    L.append("")
    L.append("## 4. B2B/Tech nach Heimatblock (regionale Variante)")
    L.append("")
    L.append("| Universum | Block | n | Indexgewicht | FCF g 5J | CapEx g 5J | CapEx g 10J | Delta skaliert 5J | Delta skaliert 10J | Delta raw 5J (Diagnose) |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in by_block.itertuples(index=False):
        L.append(f"| {r.universe} | {r.block} | {int(r.n_companies)} | {fnum(r.weight_share_of_universe_pct)} % | "
                 f"{fnum(r.weighted_fcf_g_5y_pct)} % | {fnum(r.weighted_fwd_capex_5y_pct)} % | {fnum(r.weighted_fwd_capex_10y_pct)} % | "
                 f"{signed(r.weighted_delta_5y_scaled_pp)} pp | {signed(r.weighted_delta_10y_scaled_pp)} pp | {signed(r.weighted_delta_5y_raw_pp)} pp |")
    L.append("")
    L.append("## 5. Nebenvergleich: bestehende Forward-Prognose vs. CapEx")
    L.append("")
    L.append("| Universum | Gruppe | Prognose 5J | Prognose 10J | Prognose − CapEx 5J (raw) | Prognose − CapEx 10J (raw) |")
    L.append("|---|---|---:|---:|---:|---:|")
    for universe in ("S&P 500", "MSCI World"):
        for group in ("gesamt", "B2B/Tech (w_b2b_tech >= 0.5)"):
            r = srow(universe, group, "world")
            L.append(f"| {universe} | {group} | {fnum(r.weighted_fcf_forecast_5y_pct)} % | {fnum(r.weighted_fcf_forecast_10y_pct)} % | "
                     f"{signed(r.weighted_delta_forecast_5y_raw_pp)} pp | {signed(r.weighted_delta_forecast_10y_raw_pp)} pp |")
    L.append("")
    L.append("Die bestehenden Forward-Prognosen (Umsatz; bei konstanter Marge FCF-Proxy) bleiben unverändert und dienen nur als Nebenvergleich. "
             "Haupt-Delta ist `Reverse-DCF-Implied-FCF-g − Forward-CapEx-g`.")
    L.append("")
    L.append("## 6. Methode und Grenzen")
    L.append("")
    L.append("- **FCF g:** bestehende Reverse-DCF-Implieds (`implied_5y`, `implied_10y`): S&P 500 Hybridmodell; MSCI World Reverse-DCF/Geo-Datensatz. "
             "Sie werden nicht neu geschätzt und nicht durch CapEx verändert.")
    L.append("- **CapEx g:** 3J-Log-Trend des saisonbereinigten MSCI-World-CapEx-Index, pro Quartal mit Faktor 0,95 gedämpft, Saisonfaktoren je Zielquartal; "
             "5J/10J-CAGR aus dem 40-Quartale-Pfad (Basis 2026Q2). `world` nutzt den globalen Pfad, `regional` den Heimatblock-Pfad.")
    L.append("- **Skalierung (Standard):** `scaled` multipliziert CapEx g je Firma mit `w_b2b_tech` (Anteil B2B/Tech am Geschäft). "
             "`raw` verzichtet auf diese Skalierung und ist nur Diagnose. "
             "Der Business-Mix enthält vier Gewichte (Summe je Titel = 1): `w_consumer_pce`, `w_b2b_tech`, `w_industrials_gfcf`, `w_other`; "
             "für das Delta wird `w_b2b_tech` verwendet. Alle vier Gewichte stehen in den Firmen-CSVs.")
    L.append("- **Annahme:** Financials (Margen, Reinvestitionsquote) bleiben einigermaßen gleich; daher ist die FCF-g-Hürde direkt mit dem CapEx-Trend vergleichbar. "
             "Der Forward-CapEx-Pfad fließt nicht in die Reverse-DCF-Gleichungen ein.")
    L.append("- **Datenqualität:** MSCI-Forward-Implieds fehlen bei 6 Titeln (nicht gelöst); S&P 500 ist vollständig. "
             "S&P-Blockzuordnung: 436 über MSCI, 67 fehlende auf USA gesetzt. Die CapEx-Prognose ist eine Trend-/Saison-Extrapolation, keine Prognose und keine Anlageberatung.")
    L.append("- **Grenzen:** Die Annahme konstanter Financials ist eine Näherung; Margen-, Working-Capital- und Steueränderungen sind nicht abgebildet. "
             "Das Delta ist eine Wachstumsdifferenz, keine Bewertungs- oder Kursprognose.")
    L.append("")
    L.append("## 7. Dateien")
    L.append("")
    L.append("- `scripts/build_capex_fcf_delta.py`")
    L.append("- `results/msci_world/capex_fcf_delta/capex_forecast_path.csv`")
    L.append("- `results/msci_world/capex_fcf_delta/capex_forecast_drivers.csv`")
    L.append("- `results/msci_world/capex_fcf_delta/capex_fcf_delta_company_sp500.csv`")
    L.append("- `results/msci_world/capex_fcf_delta/capex_fcf_delta_company_msci_world.csv`")
    L.append("- `results/msci_world/capex_fcf_delta/capex_fcf_delta_summary.csv`")
    L.append("- `results/msci_world/capex_fcf_delta/capex_fcf_delta_by_block.csv`")
    L.append("- `results/msci_world/capex_fcf_delta/capex_fcf_delta_report.json`")
    L.append("- `docs/capex_fcf_delta.md`")
    DOC_PATH.write_text("\n".join(L) + "\n", encoding="utf-8")

    print("Forward CapEx:")
    print(drv[["scope", "trend_3y_log_cagr_pct", "driver_short_pct", "driver_long_pct",
               "fwd_capex_5y_cagr_pct", "fwd_capex_10y_cagr_pct"]].round(1).to_string(index=False))
    cols = ["universe", "group", "n_companies", "weight_share_of_universe_pct",
            "weighted_fcf_g_5y_pct", "weighted_fcf_g_10y_pct",
            "weighted_fwd_capex_5y_pct", "weighted_fwd_capex_10y_pct",
            "weighted_delta_5y_raw_pp", "weighted_delta_10y_raw_pp",
            "weighted_delta_5y_scaled_pp", "weighted_delta_10y_scaled_pp"]
    print("\nDelta summary (world):")
    print(summary[summary.variant == "world"][cols].round(1).to_string(index=False))
    print("\nRegional:")
    print(summary[summary.variant == "regional"][cols].round(1).to_string(index=False))
    print(f"\nOutputs -> {OUT_DIR}")
    print(f"Doc -> {DOC_PATH}")


if __name__ == "__main__":
    main()
