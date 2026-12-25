#!/usr/bin/env python3
"""MSCI World: Länder-Makrobrücke in lokaler Währung + FX-Drift + Open-Economy.

Zeiträume:
- Lokaler Konsum/GFCF/BIP: IFS 2014->2024 (10J) und 2019->2024 (5J).
- USD-BIP / Welt-BIP: WDI 2013->2023 (10J) und 2018->2023 (5J), da WDI in
  DBnomics derzeit nur bis 2023 reicht.
- FX-Drift = (1 + lokales BIP-Wachstum) / (1 + USD-BIP-Wachstum) - 1
  (= Wachstum von Lokalwährung pro USD; positiv = Lokalwährung schwächt sich ab).
- Domestic Bridge je Sektor-Korb:
    Consumer/Financials/Health : 0,6*Konsum + 0,4*GFCF (Basket = Konsum)
    IT/Communication/Industrials: 0,6*Konsum + 0,4*GFCF (Basket = GFCF)
    Energy/Materials/Utilities/RE: 0,6*Konsum + 0,4*GFCF
  Die 60/40-Gewichte sind eine Annahme wie in der S&P-500-/Asien-Brücke.
- Open Economy: (1-w)*Basket + w*Welt-BIP in lokaler Währung,
  w = min(Exporte/BIP, 100 %), Welt-BIP lokal = (1+Welt-BIP USD)*(1+FX-Drift)-1.

Output: results/msci_world/msci_world_macro_bridge.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MACRO = ROOT / "data/msci_world"
OUT = ROOT / "results/msci_world/msci_world_macro_bridge.csv"

MSCI_ISO3 = [
    "AUS", "AUT", "BEL", "CAN", "DNK", "FIN", "FRA", "DEU", "HKG", "IRL", "ISR",
    "ITA", "JPN", "NLD", "NZL", "NOR", "PRT", "SGP", "ESP", "SWE", "CHE", "GBR", "USA",
]
COUNTRY_NAME = {
    "AUS": "Australia", "AUT": "Austria", "BEL": "Belgium", "CAN": "Canada", "DNK": "Denmark",
    "FIN": "Finland", "FRA": "France", "DEU": "Germany", "HKG": "Hong Kong", "IRL": "Ireland",
    "ISR": "Israel", "ITA": "Italy", "JPN": "Japan", "NLD": "Netherlands", "NZL": "New Zealand",
    "NOR": "Norway", "PRT": "Portugal", "SGP": "Singapore", "ESP": "Spain", "SWE": "Sweden",
    "CHE": "Switzerland", "GBR": "United Kingdom", "USA": "United States",
}
CURRENCY_BY_COUNTRY = {
    "AUS": "AUD", "AUT": "EUR", "BEL": "EUR", "CAN": "CAD", "DNK": "DKK", "FIN": "EUR",
    "FRA": "EUR", "DEU": "EUR", "HKG": "HKD", "IRL": "EUR", "ISR": "ILS", "ITA": "EUR",
    "JPN": "JPY", "NLD": "EUR", "NZL": "NZD", "NOR": "NOK", "PRT": "EUR", "SGP": "SGD",
    "ESP": "EUR", "SWE": "SEK", "CHE": "CHF", "GBR": "GBP", "USA": "USD",
}
LOCAL_BASE_10Y = 2014
LOCAL_BASE_5Y = 2019
LOCAL_END = 2024
USD_BASE_10Y = 2013
USD_BASE_5Y = 2018
USD_END = 2023


def cagr(a, b, years):
    if not (np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0 and years > 0):
        return np.nan
    return (b / a) ** (1.0 / years) - 1.0


def val(df: pd.DataFrame, year: int, col: str) -> float:
    if year not in df.index:
        return np.nan
    return float(df.at[year, col])


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ifs = pd.read_csv(MACRO / "msci_ifs_national_accounts.csv")
    gdp = pd.read_csv(MACRO / "msci_wdi_gdp_usd.csv")
    exp = pd.read_csv(MACRO / "msci_wdi_exports_gdp.csv")
    fx = pd.read_csv(MACRO / "msci_fx_rates.csv")

    wdi_wide = gdp.pivot_table(index="year", columns="country_iso3", values="gdp_usd", aggfunc="last").sort_index()
    exp_last = exp.dropna(subset=["exports_pct_gdp"]).sort_values("year").groupby("country_iso3").tail(1).set_index("country_iso3")

    if "WLD" not in wdi_wide.columns:
        raise RuntimeError("WLD-BIP fehlt in msci_wdi_gdp_usd.csv")
    world10 = cagr(val(wdi_wide, USD_BASE_10Y, "WLD"), val(wdi_wide, USD_END, "WLD"), USD_END - USD_BASE_10Y)
    world5 = cagr(val(wdi_wide, USD_BASE_5Y, "WLD"), val(wdi_wide, USD_END, "WLD"), USD_END - USD_BASE_5Y)

    rows = []
    for iso in MSCI_ISO3:
        sub = ifs[ifs["country_iso3"] == iso]
        loc = sub.pivot_table(index="year", columns="variable", values="value_local_mn", aggfunc="last").sort_index()
        for c in ("gdp_local_mn", "consumption_local_mn", "gfcf_local_mn"):
            if c not in loc.columns:
                loc[c] = np.nan

        cons10 = cagr(val(loc, LOCAL_BASE_10Y, "consumption_local_mn"), val(loc, LOCAL_END, "consumption_local_mn"), LOCAL_END - LOCAL_BASE_10Y)
        cons5 = cagr(val(loc, LOCAL_BASE_5Y, "consumption_local_mn"), val(loc, LOCAL_END, "consumption_local_mn"), LOCAL_END - LOCAL_BASE_5Y)
        gfcf10 = cagr(val(loc, LOCAL_BASE_10Y, "gfcf_local_mn"), val(loc, LOCAL_END, "gfcf_local_mn"), LOCAL_END - LOCAL_BASE_10Y)
        gfcf5 = cagr(val(loc, LOCAL_BASE_5Y, "gfcf_local_mn"), val(loc, LOCAL_END, "gfcf_local_mn"), LOCAL_END - LOCAL_BASE_5Y)
        lgdp10 = cagr(val(loc, LOCAL_BASE_10Y, "gdp_local_mn"), val(loc, LOCAL_END, "gdp_local_mn"), LOCAL_END - LOCAL_BASE_10Y)
        lgdp5 = cagr(val(loc, LOCAL_BASE_5Y, "gdp_local_mn"), val(loc, LOCAL_END, "gdp_local_mn"), LOCAL_END - LOCAL_BASE_5Y)

        ugdp10 = cagr(val(wdi_wide, USD_BASE_10Y, iso), val(wdi_wide, USD_END, iso), USD_END - USD_BASE_10Y)
        ugdp5 = cagr(val(wdi_wide, USD_BASE_5Y, iso), val(wdi_wide, USD_END, iso), USD_END - USD_BASE_5Y)
        fx_drift10 = (1 + lgdp10) / (1 + ugdp10) - 1 if np.isfinite(lgdp10) and np.isfinite(ugdp10) else np.nan
        fx_drift5 = (1 + lgdp5) / (1 + ugdp5) - 1 if np.isfinite(lgdp5) and np.isfinite(ugdp5) else np.nan

        # USD-Brücke (diagnostisch): lokale Wachstumsrate in USD umrechnen: (1+g_local)/(1+fx_drift)-1
        def to_usd(g, d):
            return (1 + g) / (1 + d) - 1 if np.isfinite(g) and np.isfinite(d) else np.nan

        world_local10 = (1 + world10) * (1 + fx_drift10) - 1 if np.isfinite(fx_drift10) else world10
        world_local5 = (1 + world5) * (1 + fx_drift5) - 1 if np.isfinite(fx_drift5) else world5

        if iso in exp_last.index:
            ex = float(exp_last.at[iso, "exports_pct_gdp"])
            ex_year = int(exp_last.at[iso, "year"])
        else:
            ex, ex_year = np.nan, 0
        w = float(np.clip(ex / 100.0, 0.0, 1.0)) if np.isfinite(ex) else 0.0

        dom10 = 0.6 * cons10 + 0.4 * gfcf10
        dom5 = 0.6 * cons5 + 0.4 * gfcf5
        cons_open10 = (1 - w) * cons10 + w * world_local10
        cons_open5 = (1 - w) * cons5 + w * world_local5
        gfcf_open10 = (1 - w) * gfcf10 + w * world_local10
        gfcf_open5 = (1 - w) * gfcf5 + w * world_local5
        dom_open10 = (1 - w) * dom10 + w * world_local10
        dom_open5 = (1 - w) * dom5 + w * world_local5

        fx_rate = fx[fx["currency"] == CURRENCY_BY_COUNTRY[iso]]
        usd_per_unit = float(fx_rate["usd_per_unit"].iloc[0]) if len(fx_rate) else np.nan

        rows.append({
            "country_iso3": iso,
            "country_name": COUNTRY_NAME.get(iso, iso),
            "currency": CURRENCY_BY_COUNTRY[iso],
            "local_base_10y": LOCAL_BASE_10Y, "local_base_5y": LOCAL_BASE_5Y, "local_end_year": LOCAL_END,
            "usd_base_10y": USD_BASE_10Y, "usd_base_5y": USD_BASE_5Y, "usd_end_year": USD_END,
            "local_gdp_cagr_10y": lgdp10, "local_gdp_cagr_5y": lgdp5,
            "usd_gdp_cagr_10y": ugdp10, "usd_gdp_cagr_5y": ugdp5,
            "fx_drift_10y": fx_drift10, "fx_drift_5y": fx_drift5,
            "cons_local_cagr_10y": cons10, "cons_local_cagr_5y": cons5,
            "gfcf_local_cagr_10y": gfcf10, "gfcf_local_cagr_5y": gfcf5,
            "cons_usd_cagr_10y": to_usd(cons10, fx_drift10), "cons_usd_cagr_5y": to_usd(cons5, fx_drift5),
            "gfcf_usd_cagr_10y": to_usd(gfcf10, fx_drift10), "gfcf_usd_cagr_5y": to_usd(gfcf5, fx_drift5),
            "domestic_local_10y": dom10, "domestic_local_5y": dom5,
            "domestic_usd_10y": to_usd(dom10, fx_drift10), "domestic_usd_5y": to_usd(dom5, fx_drift5),
            "world_gdp_usd_cagr_10y": world10, "world_gdp_usd_cagr_5y": world5,
            "world_local_10y": world_local10, "world_local_5y": world_local5,
            "cons_open_local_10y": cons_open10, "cons_open_local_5y": cons_open5,
            "gfcf_open_local_10y": gfcf_open10, "gfcf_open_local_5y": gfcf_open5,
            "domestic_open_local_10y": dom_open10, "domestic_open_local_5y": dom_open5,
            "exports_pct_gdp": ex, "exports_year": ex_year, "world_weight": w,
            "fx_usd_per_local_current": usd_per_unit,
            "ifs_latest_year": int(loc.index.max()) if len(loc) else 0,
            "wdi_gdp_latest_year": int(wdi_wide[iso].dropna().index.max()) if iso in wdi_wide.columns and wdi_wide[iso].notna().any() else 0,
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"Wrote {OUT} ({len(out)} Länder)")
    print(f"Welt-BIP USD: 10J {world10:.2%}, 5J {world5:.2%}")
    print(out[["country_iso3", "currency", "cons_local_cagr_10y", "gfcf_local_cagr_10y",
               "fx_drift_10y", "exports_pct_gdp", "world_weight"]].to_string(index=False,
              formatters={c: "{:.2%}".format for c in ["cons_local_cagr_10y", "gfcf_local_cagr_10y", "fx_drift_10y"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
