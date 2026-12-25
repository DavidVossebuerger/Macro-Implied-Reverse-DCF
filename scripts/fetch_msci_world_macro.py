#!/usr/bin/env python3
"""MSCI World: Makro-/FX-/Zinsdaten für alle 23 Developed Markets laden und cachen.

Quellen (ohne API-Key):
- DBnomics / IMF IFS: NCP_XDC (privater Konsum), NFI_XDC (GFCF), NGDP_XDC
  (nominales BIP) in lokaler Währung, jährlich, 23 MSCI-World-Länder.
- DBnomics / World Bank WDI: NY.GDP.MKTP.CD (BIP in USD) inkl. WLD sowie
  NE.EXP.GNFS.ZS (Exporte in % des BIP).
- open.er-api.com: aktuelle FX-Kurse (USD-Basis, 19.12.2026).
- Risikofreie 10J-Renditen: Web-Recherche 16.–18.12.2026 (fest dokumentiert).

Outputs in data/msci_world/:
- msci_ifs_national_accounts.csv
- msci_wdi_gdp_usd.csv
- msci_wdi_exports_gdp.csv
- msci_fx_rates.csv
- msci_rf_rates.csv
- msci_macro_sources.json
"""
from __future__ import annotations

import json
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data/msci_world"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MSCI_ISO3 = [
    "AUS", "AUT", "BEL", "CAN", "DNK", "FIN", "FRA", "DEU", "HKG", "IRL", "ISR",
    "ITA", "JPN", "NLD", "NZL", "NOR", "PRT", "SGP", "ESP", "SWE", "CHE", "GBR", "USA",
]
IFS_AREA = {
    "AUS": "AU", "AUT": "AT", "BEL": "BE", "CAN": "CA", "DNK": "DK", "FIN": "FI",
    "FRA": "FR", "DEU": "DE", "HKG": "HK", "IRL": "IE", "ISR": "IL", "ITA": "IT",
    "JPN": "JP", "NLD": "NL", "NZL": "NZ", "NOR": "NO", "PRT": "PT", "SGP": "SG",
    "ESP": "ES", "SWE": "SE", "CHE": "CH", "GBR": "GB", "USA": "US",
}
AREA_TO_ISO3 = {v: k for k, v in IFS_AREA.items()}
IFS_IND = {"NCP_XDC": "consumption_local_mn", "NFI_XDC": "gfcf_local_mn", "NGDP_XDC": "gdp_local_mn"}
CURRENCY_BY_COUNTRY = {
    "AUS": "AUD", "AUT": "EUR", "BEL": "EUR", "CAN": "CAD", "DNK": "DKK", "FIN": "EUR",
    "FRA": "EUR", "DEU": "EUR", "HKG": "HKD", "IRL": "EUR", "ISR": "ILS", "ITA": "EUR",
    "JPN": "JPY", "NLD": "EUR", "NZL": "NZD", "NOR": "NOK", "PRT": "EUR", "SGP": "SGD",
    "ESP": "EUR", "SWE": "SEK", "CHE": "CHF", "GBR": "GBP", "USA": "USD",
}
RF_10Y = {
    "USD": 0.0498, "EUR": 0.0318, "JPY": 0.0270, "GBP": 0.0502, "CHF": 0.0050,
    "CAD": 0.0368, "AUD": 0.0478, "SEK": 0.0303, "DKK": 0.0298, "NOK": 0.0420,
    "HKD": 0.0394, "SGD": 0.0215, "ILS": 0.0405, "NZD": 0.0473,
    # Berichtswährung eines Ex-US-Titels (Yangzijiang, BS6.SI); China 10J ca. 1,5 %
    "CNY": 0.0150,
}
RF_SOURCE = "10J-Staatsanleihen, Web-Recherche 16.-18.12.2026 (USD 4,98%, EUR/German Bund 3,18%, JPY 2,70%, GBP 5,02%, CHF 0,50%, CAD 3,68%, AUD 4,78%, SEK 3,03%, DKK 2,98%, NOK 4,20%, HKD 3,94%, SGD 2,15%, ILS 4,05%, NZD 4,73%, CNY ca. 1,50%)"
UA = {"User-Agent": "curl/8.5.0", "Accept": "*/*"}


def fetch_json(url: str, params: dict | None = None, tries: int = 4, timeout: float = 60.0):
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"Download fehlgeschlagen: {url}: {last}")


def fetch_ifs() -> pd.DataFrame:
    rows = []
    base = "https://api.db.nomics.world/v22/series/IMF/IFS"
    areas = list(IFS_AREA.values())
    for ind, col in IFS_IND.items():
        dims = json.dumps({"FREQ": ["A"], "REF_AREA": areas, "INDICATOR": [ind]})
        params = {"dimensions": dims, "observations": "1", "limit": "50"}
        d = fetch_json(base, params)
        docs = d.get("series", {}).get("docs", [])
        n_series = 0
        for s in docs:
            code = str(s.get("series_code", ""))
            parts = code.split(".")
            area = parts[1] if len(parts) > 1 else ""
            iso = AREA_TO_ISO3.get(area)
            if iso is None:
                continue
            n_series += 1
            for p, v in zip(s.get("period", []), s.get("value", [])):
                try:
                    if v is None or str(v).upper() in ("NA", "NAN", "N/A"):
                        continue
                    fv = float(v)
                    yr = int(str(p)[:4])
                except (TypeError, ValueError):
                    continue
                if not pd.notna(fv):
                    continue
                rows.append({"country_iso3": iso, "variable": col, "year": yr, "value_local_mn": fv})
        print(f"IFS {ind}: {n_series}/{len(areas)} Länderreihen, {len(docs)} docs", flush=True)
    df = pd.DataFrame(rows).drop_duplicates(["country_iso3", "variable", "year"])
    df.to_csv(OUT_DIR / "msci_ifs_national_accounts.csv", index=False, encoding="utf-8-sig")
    return df


def fetch_wdi_gdp() -> pd.DataFrame:
    rows = []
    base = "https://api.db.nomics.world/v22/series/WB/WDI"
    countries = MSCI_ISO3 + ["WLD"]
    dims = json.dumps({"frequency": ["A"], "indicator": ["NY.GDP.MKTP.CD"], "country": countries})
    d = fetch_json(base, {"dimensions": dims, "observations": "1", "limit": "50"})
    docs = d.get("series", {}).get("docs", [])
    for s in docs:
        code = str(s.get("series_code", ""))
        iso = code.split("-")[-1]
        if iso not in countries:
            continue
        for p, v in zip(s.get("period", []), s.get("value", [])):
            try:
                if v is None or str(v).upper() in ("NA", "NAN", "N/A"):
                    continue
                fv = float(v)
                yr = int(str(p)[:4])
            except (TypeError, ValueError):
                continue
            rows.append({"country_iso3": iso, "year": yr, "gdp_usd": fv})
    df = pd.DataFrame(rows).drop_duplicates(["country_iso3", "year"])
    df.to_csv(OUT_DIR / "msci_wdi_gdp_usd.csv", index=False, encoding="utf-8-sig")
    print(f"WDI BIP USD: {len(df)} Werte, Länder={df['country_iso3'].nunique()}, Jahre={df['year'].min()}-{df['year'].max()}", flush=True)
    return df


def fetch_wdi_exports() -> pd.DataFrame:
    rows = []
    base = "https://api.db.nomics.world/v22/series/WB/WDI"
    dims = json.dumps({"frequency": ["A"], "indicator": ["NE.EXP.GNFS.ZS"], "country": MSCI_ISO3})
    d = fetch_json(base, {"dimensions": dims, "observations": "1", "limit": "50"})
    docs = d.get("series", {}).get("docs", [])
    for s in docs:
        iso = str(s.get("series_code", "")).split("-")[-1]
        if iso not in MSCI_ISO3:
            continue
        for p, v in zip(s.get("period", []), s.get("value", [])):
            try:
                if v is None or str(v).upper() in ("NA", "NAN", "N/A"):
                    continue
                fv = float(v)
                yr = int(str(p)[:4])
            except (TypeError, ValueError):
                continue
            rows.append({"country_iso3": iso, "year": yr, "exports_pct_gdp": fv, "source": "World Bank WDI"})
    df = pd.DataFrame(rows).drop_duplicates(["country_iso3", "year"])
    df.to_csv(OUT_DIR / "msci_wdi_exports_gdp.csv", index=False, encoding="utf-8-sig")
    print(f"WDI Exporte: {len(df)} Werte, Länder={df['country_iso3'].nunique()}", flush=True)
    return df


def fetch_fx() -> pd.DataFrame:
    d = fetch_json("https://open.er-api.com/v6/latest/USD")
    rates = d.get("rates", {})
    rows = []
    # CNY ist keine MSCI-World-Marktwährung, aber Berichtswährung von BS6.SI
    for ccy in sorted(set(CURRENCY_BY_COUNTRY.values()) | {"CNY"}):
        if ccy == "USD":
            rows.append({"currency": "USD", "units_per_usd": 1.0, "usd_per_unit": 1.0,
                         "as_of_utc": d.get("time_last_update_utc", ""), "source": "open.er-api.com"})
            continue
        r = rates.get(ccy)
        if r is None:
            continue
        rows.append({"currency": ccy, "units_per_usd": float(r), "usd_per_unit": 1.0 / float(r),
                     "as_of_utc": d.get("time_last_update_utc", ""), "source": "open.er-api.com"})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "msci_fx_rates.csv", index=False, encoding="utf-8-sig")
    print(f"FX: {len(df)} Währungen, Stand {d.get('time_last_update_utc', '')}", flush=True)
    return df


def write_rf() -> pd.DataFrame:
    df = pd.DataFrame([
        {"currency": ccy, "rf_10y": rate, "source": RF_SOURCE} for ccy, rate in RF_10Y.items()
    ])
    df.to_csv(OUT_DIR / "msci_rf_rates.csv", index=False, encoding="utf-8-sig")
    return df


def main() -> int:
    ifs = fetch_ifs()
    gdp = fetch_wdi_gdp()
    exp = fetch_wdi_exports()
    fx = fetch_fx()
    rf = write_rf()

    # Abdeckungscheck der 23 Länder
    def latest_year(df):
        return int(df["year"].max()) if len(df) else None

    coverage = {}
    for iso in MSCI_ISO3:
        sub = ifs[ifs["country_iso3"] == iso]
        yrs = sorted(set(sub["year"]))
        cov = {}
        for var in IFS_IND.values():
            ys = set(sub.loc[sub["variable"] == var, "year"])
            cov[var] = {"2014": 2014 in ys, "2019": 2019 in ys, "2024": 2024 in ys}
        coverage[iso] = {
            "ifs_years": len(yrs), "ifs_max": max(yrs) if yrs else None,
            "has_2014_2019_2024": cov,
            "wdi_gdp_max": int(gdp.loc[gdp["country_iso3"] == iso, "year"].max()) if (gdp["country_iso3"] == iso).any() else None,
            "exports_max": int(exp.loc[exp["country_iso3"] == iso, "year"].max()) if (exp["country_iso3"] == iso).any() else None,
        }
    meta = {
        "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": {
            "ifs": "DBnomics IMF/IFS annual: NCP_XDC, NFI_XDC, NGDP_XDC (23 Länder)",
            "wdi_gdp": "DBnomics WB/WDI NY.GDP.MKTP.CD (23 Länder + WLD)",
            "wdi_exports": "DBnomics WB/WDI NE.EXP.GNFS.ZS",
            "fx": "https://open.er-api.com/v6/latest/USD",
            "rf": RF_SOURCE,
        },
        "rows": {"ifs": int(len(ifs)), "wdi_gdp": int(len(gdp)), "wdi_exports": int(len(exp)),
                 "fx": int(len(fx)), "rf": int(len(rf))},
        "ifs_latest_year": latest_year(ifs),
        "wdi_gdp_latest_year": latest_year(gdp),
        "wdi_exports_latest_year": latest_year(exp),
        "fx_as_of_utc": str(fx["as_of_utc"].iloc[0]) if len(fx) else "",
        "country_coverage": coverage,
    }
    (OUT_DIR / "msci_macro_sources.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    missing = [iso for iso, c in coverage.items()
               if not all(all(c["has_2014_2019_2024"][v].values()) for v in IFS_IND.values())]
    print("Länder mit fehlenden IFS-Jahren 2014/2019/2024:", missing)
    print(f"DONE: IFS={len(ifs)}, WDI_GDP={len(gdp)}, Exports={len(exp)}, FX={len(fx)}, RF={len(rf)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
