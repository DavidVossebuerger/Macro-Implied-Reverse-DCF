#!/usr/bin/env python3
"""Sektor-spezifische Makro-Proxys für Industrials, Banks, Utilities, Health Care.

Baut historische Proxy-Reihen und gedämpfte Forward-Pfade (5J/10J-CAGR) und
vergleicht sie mit den Reverse-DCF-Implieds der Sektoren im S&P 500 und MSCI World.
Bestehende Baselines/Manifeste werden nicht verändert.

Proxys (US-fokussiert, Daten aus TradingEconomics/Macrodata-Pipeline + BEA):
- Industrials: US Industrial Production (Primär); Manufacturing Production,
  Durable Goods Orders, ISM New Orders, Manufacturing PMI, Capacity Utilization.
  TE-Periodenreihen sind Monatsveränderungen in % und werden zu einem Index verkettet.
- Banks (GICS Financials): US Loans and Leases in Bank Credit (Primär);
  C&I Loans, Banks Balance Sheet, 10Y-2Y Treasury Spread.
- Utilities: BEA PCE Housing & Utilities (Primär, lange Historie);
  US GDP from Utilities (TE, kurze Historie), CPI Housing & Utilities.
  TE-US enthält keine Stromnachfrage-/Load-Serie; Rate Base ist nicht verfügbar.
- Health Care: BEA PCE Health Care (Primär, NHE-naher Proxy);
  US Health Care Payrolls, externer Anker CMS NHE 2025-2034 Ø 5,4 % p.a.
  Medizinische CPI ist in TE-US nicht verfügbar.

Forward-Methode je primärem Proxy (konsistent mit CapEx-Trends):
3J-Log-Trend der saisonbereinigten Quartalsreihe (12 Quartale), Dämpfung 0,95 je
Quartal, Saisonfaktoren je Zielquartal, 40 Quartale; 5J/10J-CAGR ab letztem
vollständigen Quartal.

Sektor-Delta (Standard = skaliert):
  Delta_scaled = FCF_g - exposure_weight * Proxy_g
  Delta_raw    = FCF_g - Proxy_g (nur Diagnose)
Exposure-Gewicht: Industrials -> w_industrials_gfcf; Financials/Utilities/Health Care
-> w_other (Geschäftsmix der jeweiligen Unternehmen).

Outputs unter results/sector_macro_proxies/:
- sector_macro_proxy_quarterly.csv
- sector_macro_proxy_forecast_path.csv
- sector_macro_proxy_summary.csv
- sector_macro_indicators.csv
- sector_macro_delta_company_sp500.csv
- sector_macro_delta_company_msci_world.csv
- sector_macro_delta_summary.csv
- sector_macro_proxies_report.json
Doku: docs/sector_macro_proxies.md

Run:
  python3 scripts/build_sector_macro_proxies.py
Optional fehlende TE-Serien nachladen:
  python3 scripts/build_sector_macro_proxies.py --fetch-missing
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MACRODATA = Path("/home/davidv/Dokumente/Infrastruktur/Macrodata-Dashbord")
OUT_DIR = ROOT / "results/sector_macro_proxies"
DOC_PATH = ROOT / "docs/sector_macro_proxies.md"
SP_COMPANY = ROOT / "results/multifactor_macro/sp500_multifactor_macro_company.csv"
MSCI_COMPANY = ROOT / "results/msci_world/msci_world_geo_company.csv"
MSCI_MIX = ROOT / "data/manifests/msci_world_tv_business_mix.csv"
BEA2 = ROOT / "data/macro/BEA_Section2All_xls.xlsx"

HORIZON = 40
DECAY = 0.95
TREND_Q = 12

# Sektor -> (Proxy-Key, Exposure-Gewicht)
SECTOR_MAP = {
    "Industrials": ("INDUSTRIALS", "w_industrials_gfcf"),
    "Financials": ("BANKS", "w_other"),
    "Utilities": ("UTILITIES", "w_other"),
    "Health Care": ("HEALTH_CARE", "w_other"),
}

PROXIES = {
    "INDUSTRIALS": {
        "sector": "Industrials",
        "primary": {
            "label": "US Industrial Production",
            "source": "TradingEconomics (Federal Reserve), via Macrodata",
            "kind": "te_yoy_index",
            "key": "united-states/industrial-production",
        },
        "supplements": [
            {"label": "US Manufacturing Production", "source": "TradingEconomics (Federal Reserve), via Macrodata",
             "kind": "te_yoy_index", "key": "united-states/manufacturing-production"},
            {"label": "US Durable Goods Orders", "source": "TradingEconomics (U.S. Census Bureau), via Macrodata",
             "kind": "te_mom_index", "key": "united-states/durable-goods-orders"},
            {"label": "ISM Manufacturing New Orders", "source": "TradingEconomics (ISM), via Macrodata",
             "kind": "te_level", "key": "united-states/ism-manufacturing-new-orders", "threshold": 50.0},
            {"label": "US Manufacturing PMI", "source": "TradingEconomics, via Macrodata",
             "kind": "te_level", "key": "united-states/manufacturing-pmi", "threshold": 50.0},
            {"label": "US Capacity Utilization", "source": "TradingEconomics (Federal Reserve), via Macrodata",
             "kind": "te_level", "key": "united-states/capacity-utilization", "unit": "%", "as_level": True},
        ],
    },
    "BANKS": {
        "sector": "Financials",
        "primary": {
            "label": "US Loans and Leases in Bank Credit",
            "source": "TradingEconomics (Federal Reserve), via Macrodata",
            "kind": "te_level",
            "key": "united-states/private-sector-credit",
        },
        "supplements": [
            {"label": "US Commercial and Industrial Loans", "source": "TradingEconomics (Federal Reserve), via Macrodata",
             "kind": "te_level", "key": "united-states/loans-to-private-sector"},
            {"label": "US Banks Balance Sheet", "source": "TradingEconomics (Federal Reserve), via Macrodata",
             "kind": "te_level", "key": "united-states/banks-balance-sheet"},
            {"label": "US 10Y-2Y Treasury Spread", "source": "Macrodata bond__us-10y + TradingEconomics 2Y via Macrodata",
             "kind": "yield_spread"},
        ],
    },
    "UTILITIES": {
        "sector": "Utilities",
        "primary": {
            "label": "BEA PCE Housing & Utilities (nominal, SAAR)",
            "source": "BEA NIPA T20305-Q, Linie 15",
            "kind": "bea_level",
            "bea_key": "pce_housing_utilities",
        },
        "supplements": [
            {"label": "US GDP from Utilities (BEA via TE)", "source": "TradingEconomics (BEA), via Macrodata",
             "kind": "te_level_quarterly", "key": "united-states/gdp-from-utilities"},
            {"label": "US CPI Housing & Utilities", "source": "TradingEconomics (BLS), via Macrodata",
             "kind": "te_level", "key": "united-states/cpi-housing-utilities", "short_history": True},
        ],
    },
    "HEALTH_CARE": {
        "sector": "Health Care",
        "primary": {
            "label": "BEA PCE Health Care (nominal, SAAR)",
            "source": "BEA NIPA T20305-Q, Linie 16",
            "kind": "bea_level",
            "bea_key": "pce_health_care",
        },
        "supplements": [
            {"label": "US Health Care Payrolls (monthly change, Tsd.)", "source": "TradingEconomics (BLS), via Macrodata",
             "kind": "te_flow", "key": "united-states/health-care-payrolls"},
            {"label": "CMS National Health Expenditures 2025-2034 (Ø p.a.)", "source": "CMS NHE Fact Sheet (Nutzerangabe)",
             "kind": "external", "value": 5.4, "unit": "%"},
        ],
    },
}


def qlabel(p: pd.Period) -> str:
    return f"{p.year}Q{p.quarter}"


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------
def ensure_te(key: str, fetch_missing: bool = False):
    path = MACRODATA / "data/series" / (key.replace("/", "__") + ".json")
    if not path.exists():
        if not fetch_missing:
            raise FileNotFoundError(
                f"TE-Serie fehlt: {path}\nLade sie mit: cd {MACRODATA} && "
                f"engine/tedata/.venv/bin/python pipeline/fetch_one.py --key {key}"
            )
        subprocess.run(
            [str(MACRODATA / "engine/tedata/.venv/bin/python"),
             str(MACRODATA / "pipeline/fetch_one.py"), "--key", key],
            cwd=str(MACRODATA), check=True,
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_te_monthly(key: str, fetch_missing: bool = False):
    d = ensure_te(key, fetch_missing)
    pts = d.get("points", [])
    if not pts:
        raise ValueError(f"Keine Punkte in TE-Serie {key}")
    df = pd.DataFrame(pts, columns=["ts", "value"])
    df["month"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.tz_localize(None).dt.to_period("M")
    s = df.groupby("month")["value"].last().astype(float).sort_index()
    meta = {
        "key": key,
        "title": d.get("title", key),
        "unit": d.get("unit", ""),
        "frequency": d.get("frequency", ""),
        "source": d.get("source", ""),
        "fetched_at": d.get("fetched_at", ""),
    }
    return s, meta


def load_market_monthly(key: str, fetch_missing: bool = False):
    path = MACRODATA / "data/markets" / f"{key}.json"
    if not path.exists():
        raise FileNotFoundError(f"Market-Datei fehlt: {path}")
    d = json.loads(path.read_text(encoding="utf-8"))
    pts = d.get("points", [])
    df = pd.DataFrame(pts, columns=["ts", "value"])
    df["month"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.tz_localize(None).dt.to_period("M")
    s = df.groupby("month")["value"].last().astype(float).sort_index()
    meta = {"key": key, "title": d.get("title", key), "unit": d.get("unit", ""),
            "frequency": d.get("frequency", ""), "source": d.get("source", "")}
    return s, meta


def load_bea_pce() -> dict[str, pd.Series]:
    wb = openpyxl.load_workbook(BEA2, read_only=True, data_only=True)
    ws = wb["T20305-Q"]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()
    header = rows[7]
    qcols = [(j, str(x).strip()) for j, x in enumerate(header)
             if isinstance(x, str) and re.fullmatch(r"\d{4}Q[1-4]", str(x).strip())]
    idx = pd.PeriodIndex([q for _, q in qcols], freq="Q")
    specs = {"1": "pce", "15": "pce_housing_utilities", "16": "pce_health_care"}
    out = {}
    for line, name in specs.items():
        for r in rows[8:]:
            if r and str(r[0]).strip() == line:
                vals = []
                for j, _ in qcols:
                    v = r[j] if j < len(r) else None
                    try:
                        vals.append(float(v))
                    except (TypeError, ValueError):
                        vals.append(np.nan)
                out[name] = pd.Series(vals, index=idx, name=name, dtype=float)
                break
        if name not in out:
            raise ValueError(f"BEA-Linie {line} nicht gefunden")
    return out


# ---------------------------------------------------------------------------
# Transformations
# ---------------------------------------------------------------------------
def mom_pct_to_index(s: pd.Series) -> pd.Series:
    """Monthly percent change -> index (first month = 100)."""
    vals = s.to_numpy(float)
    idx = np.empty(len(vals), dtype=float)
    idx[0] = 100.0
    for i in range(1, len(vals)):
        idx[i] = idx[i - 1] * (1.0 + vals[i] / 100.0)
    return pd.Series(idx, index=s.index, name=s.name)


def yoy_pct_to_index(s: pd.Series) -> pd.Series:
    """Monthly YoY percent -> index (first 12 months = 100, then chain from YoY)."""
    vals = s.to_numpy(float)
    idx = np.full(len(vals), 100.0, dtype=float)
    for i in range(12, len(vals)):
        idx[i] = idx[i - 12] * (1.0 + vals[i] / 100.0)
    return pd.Series(idx, index=s.index, name=s.name)


def complete_quarters(monthly: pd.Series) -> pd.Series:
    df = pd.DataFrame({"v": monthly.to_numpy(float)}, index=monthly.index)
    df["q"] = df.index.asfreq("Q")
    cnt = df.groupby("q")["v"].count()
    if float(cnt.median()) <= 1.0:
        # Quartalsreihe (ein Punkt je Quartal, z. B. TE GDP from Utilities)
        return df.groupby("q")["v"].mean().astype(float)
    full = set(cnt[cnt >= 3].index)
    df = df[df["q"].isin(full)]
    return df.groupby("q")["v"].mean().astype(float)


def yoy_monthly(s: pd.Series) -> pd.Series:
    return (s / s.shift(12) - 1.0) * 100.0


def yoy_quarterly(q: pd.Series) -> pd.Series:
    return (q / q.shift(4) - 1.0) * 100.0


def quarterly_series_for(spec: dict, bea: dict | None, fetch_missing: bool):
    """Return (quarterly level Series, monthly Series or None, meta dict, label, source)."""
    kind = spec["kind"]
    if kind in ("te_mom_index",):
        m, meta = load_te_monthly(spec["key"], fetch_missing)
        idx = mom_pct_to_index(m)
        q = complete_quarters(idx)
        return q, idx, meta, spec["label"], spec["source"]
    if kind in ("te_yoy_index",):
        m, meta = load_te_monthly(spec["key"], fetch_missing)
        idx = yoy_pct_to_index(m)
        q = complete_quarters(idx)
        # Grundreihe bleibt die YoY-Prozentreihe (für Kennzahlen), Trend nutzt den Index
        return q, m, meta, spec["label"], spec["source"]
    if kind == "te_level":
        m, meta = load_te_monthly(spec["key"], fetch_missing)
        q = complete_quarters(m)
        return q, m, meta, spec["label"], spec["source"]
    if kind == "te_level_quarterly":
        m, meta = load_te_monthly(spec["key"], fetch_missing)
        q = complete_quarters(m)
        return q, m, meta, spec["label"], spec["source"]
    if kind == "te_flow":
        m, meta = load_te_monthly(spec["key"], fetch_missing)
        q = complete_quarters(m)
        return q, m, meta, spec["label"], spec["source"]
    if kind == "bea_level":
        q = bea[spec["bea_key"]].dropna()
        meta = {"key": f"BEA:T20305-Q:{spec['bea_key']}", "title": spec["label"],
                "unit": "USD million SAAR", "frequency": "Q", "source": spec["source"]}
        return q, None, meta, spec["label"], spec["source"]
    raise ValueError(f"Unbekannter Serientyp: {kind}")


# ---------------------------------------------------------------------------
# Forecast: 3J log trend, damping 0.95/q, multiplicative seasonality, 40Q
# ---------------------------------------------------------------------------
def forecast_path(level_q: pd.Series, base_q: pd.Period, horizon: int = HORIZON, decay: float = DECAY):
    s = level_q.dropna()
    s = s[s.index <= base_q]
    if len(s) < TREND_Q:
        raise ValueError(f"Zu wenige Quartale für Trend: {len(s)}")
    hist = s.iloc[-40:] if len(s) >= 20 else s
    ratio = (hist / hist.rolling(4, center=True).mean()).dropna()
    sf = ratio.groupby([p.quarter for p in ratio.index]).mean().reindex([1, 2, 3, 4]).astype(float)
    sf = sf.fillna(1.0)
    sf = sf / sf.mean()
    sf.index = [1, 2, 3, 4]
    sf_map = {int(k): float(v) for k, v in sf.items()}
    sa = s / pd.Series([sf_map[p.quarter] for p in s.index], index=s.index)
    trend = sa.iloc[-TREND_Q:]
    x = np.arange(len(trend), dtype=float)
    slope = float(np.polyfit(x, np.log(trend.to_numpy(float)), 1)[0])
    base_sa = float(sa.loc[base_q])
    latest = float(s.loc[base_q])
    rows = []
    sa_val = base_sa
    for k in range(1, horizon + 1):
        slope_k = slope * (decay ** (k - 1))
        sa_val *= float(np.exp(slope_k))
        p = base_q + k
        raw = sa_val * sf_map[p.quarter]
        rows.append({
            "period": qlabel(p),
            "horizon_k": k,
            "seasonal_factor": sf_map[p.quarter],
            "slope_quarterly_log": slope_k,
            "forecast_level": raw,
            "yoy_pct": np.nan,
        })
    f = pd.DataFrame(rows)
    # YoY for forecast quarters using history or earlier forecast
    level_lookup = {p: float(v) for p, v in s.items()}
    level_lookup.update({base_q + int(r.horizon_k): float(r.forecast_level) for r in f.itertuples()})
    f["yoy_pct"] = [
        (float(r.forecast_level) / level_lookup[base_q + int(r.horizon_k) - 4] - 1.0) * 100.0
        if (base_q + int(r.horizon_k) - 4) in level_lookup else np.nan
        for r in f.itertuples()
    ]
    latest_yoy = float(yoy_quarterly(s).loc[base_q]) if base_q in yoy_quarterly(s).index else np.nan
    raw5 = float(f.loc[f["horizon_k"] == 20, "forecast_level"].iloc[0])
    raw10 = float(f.loc[f["horizon_k"] == 40, "forecast_level"].iloc[0])
    info = {
        "base_quarter": qlabel(base_q),
        "latest_level": latest,
        "latest_yoy_pct": latest_yoy,
        "slope_3y_quarterly_log": slope,
        "trend_3y_log_cagr_pct": (np.exp(slope * 4.0) - 1.0) * 100.0,
        "decay_per_quarter": decay,
        "forecast_horizon_quarters": horizon,
        "next4q_avg_yoy_pct": float(np.nanmean(f["yoy_pct"].to_numpy(float)[:4])),
        "year2_avg_yoy_pct": float(np.nanmean(f["yoy_pct"].to_numpy(float)[4:8])),
        "fwd_5y_cagr_pct": (raw5 / latest) ** (1.0 / 5.0) * 100.0 - 100.0,
        "fwd_10y_cagr_pct": (raw10 / latest) ** (1.0 / 10.0) * 100.0 - 100.0,
        "seasonal_factors": {str(k): v for k, v in sf_map.items()},
    }
    return f, info


# ---------------------------------------------------------------------------
# Indicator summary rows
# ---------------------------------------------------------------------------
def growth_stats_monthly(s: pd.Series) -> dict:
    y = yoy_monthly(s).dropna()
    return {
        "latest_period": str(s.index[-1]),
        "latest_value": float(s.iloc[-1]),
        "yoy_pct": float(y.iloc[-1]) if len(y) else np.nan,
        "avg_yoy_3y_pct": float(y.iloc[-36:].mean()) if len(y) else np.nan,
        "n_obs": int(len(s)),
        "start_period": str(s.index[0]),
        "frequency": "monthly",
    }


def yoy_series_stats_monthly(s: pd.Series) -> dict:
    """Series is already YoY in percent (e.g. TE Industrial Production)."""
    return {
        "latest_period": str(s.index[-1]),
        "latest_value": float(s.iloc[-1]),
        "yoy_pct": float(s.iloc[-1]),
        "avg_yoy_3y_pct": float(s.iloc[-36:].mean()) if len(s) >= 12 else np.nan,
        "n_obs": int(len(s)),
        "start_period": str(s.index[0]),
        "frequency": "monthly",
    }


def growth_stats_quarterly(q: pd.Series) -> dict:
    y = yoy_quarterly(q).dropna()
    return {
        "latest_period": qlabel(q.index[-1]),
        "latest_value": float(q.iloc[-1]),
        "yoy_pct": float(y.iloc[-1]) if len(y) else np.nan,
        "avg_yoy_3y_pct": float(y.iloc[-12:].mean()) if len(y) else np.nan,
        "n_obs": int(len(q)),
        "start_period": qlabel(q.index[0]),
        "frequency": "quarterly",
    }


def level_stats(s: pd.Series, threshold: float | None = None) -> dict:
    latest = float(s.iloc[-1])
    avg3 = float(s.iloc[-3:].mean())
    avg12 = float(s.iloc[-12:].mean()) if len(s) >= 12 else np.nan
    prev12 = float(s.iloc[-13]) if len(s) >= 13 else np.nan
    if threshold is not None:
        signal = "Expansion (>= 50)" if latest >= threshold else "Kontraktion (< 50)"
    else:
        signal = "Level"
    return {
        "latest_period": str(s.index[-1]),
        "latest_value": latest,
        "avg_3m": avg3,
        "avg_12m": avg12,
        "change_12m": latest - prev12 if np.isfinite(prev12) else np.nan,
        "n_obs": int(len(s)),
        "start_period": str(s.index[0]),
        "frequency": "monthly",
        "signal": signal,
    }


def flow_stats(s: pd.Series) -> dict:
    latest = float(s.iloc[-1])
    avg3 = float(s.iloc[-3:].mean())
    avg12 = float(s.iloc[-12:].mean()) if len(s) >= 12 else np.nan
    return {
        "latest_period": str(s.index[-1]),
        "latest_value": latest,
        "avg_3m": avg3,
        "avg_12m": avg12,
        "n_obs": int(len(s)),
        "start_period": str(s.index[0]),
        "frequency": "monthly",
        "signal": "Monatsveränderung (Tsd.)",
    }


def yield_spread(fetch_missing: bool = False) -> tuple[pd.Series, dict]:
    s10, m10 = load_market_monthly("bond__us-10y", fetch_missing)
    s2, m2 = load_te_monthly("united-states/2-year-note-yield", fetch_missing)
    df = pd.DataFrame({"y10": s10, "y2": s2}).dropna()
    spread = (df["y10"] - df["y2"]).rename("spread_10y_2y")
    meta = {
        "key": "bond__us-10y - united-states/2-year-note-yield",
        "title": "US 10Y-2Y Treasury Spread",
        "unit": "Prozentpunkte",
        "frequency": "monthly",
        "source": "Macrodata bond__us-10y + TradingEconomics 2Y via Macrodata",
    }
    return spread, meta


def indicator_row(sector: str, indicator: str, role: str, kind: str, source: str, series_key: str,
                  unit: str, stats: dict, note: str = "", **extra) -> dict:
    row = {
        "sector": sector,
        "indicator": indicator,
        "role": role,
        "data_type": kind,
        "source": source,
        "series_key": series_key,
        "unit": unit,
        "n_obs": stats.get("n_obs", np.nan),
        "start_period": stats.get("start_period", ""),
        "latest_period": stats.get("latest_period", ""),
        "latest_value": stats.get("latest_value", np.nan),
        "yoy_pct": stats.get("yoy_pct", np.nan),
        "avg_yoy_3y_pct": stats.get("avg_yoy_3y_pct", np.nan),
        "avg_3m": stats.get("avg_3m", np.nan),
        "avg_12m": stats.get("avg_12m", np.nan),
        "change_12m": stats.get("change_12m", np.nan),
        "signal": stats.get("signal", ""),
        "fwd_5y_cagr_pct": extra.get("fwd_5y_cagr_pct", np.nan),
        "fwd_10y_cagr_pct": extra.get("fwd_10y_cagr_pct", np.nan),
        "note": note,
    }
    return row


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Sektor-Makro-Proxys und skaliertes Sektor-Delta")
    ap.add_argument("--fetch-missing", action="store_true", help="Fehlende TE-Serien über die Macrodata-Pipeline laden")
    args = ap.parse_args(argv)
    fetch_missing = bool(args.fetch_missing)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bea = load_bea_pce()

    quarterly_rows = []
    path_rows = []
    indicator_rows = []
    summary_rows = []
    proxy_info = {}

    spread_series = None
    spread_meta = None

    for pkey, spec in PROXIES.items():
        sector = spec["sector"]
        p = spec["primary"]
        q, monthly, meta, label, source = quarterly_series_for(p, bea, fetch_missing)
        base_q = q.index[-1]
        fc, info = forecast_path(q, base_q)
        proxy_info[pkey] = {**info, "sector": sector, "label": label, "source": source,
                            "series_key": meta["key"], "unit": meta.get("unit", "")}
        # quarterly history for primary
        yq = yoy_quarterly(q)
        for per, val in q.items():
            quarterly_rows.append({
                "sector": sector, "proxy_key": pkey, "indicator": label, "role": "primary",
                "series_key": meta["key"], "source": source, "unit": meta.get("unit", ""),
                "quarter": qlabel(per), "level": float(val),
                "yoy_pct": float(yq.loc[per]) if per in yq.index and np.isfinite(yq.loc[per]) else np.nan,
            })
        for r in fc.itertuples(index=False):
            path_rows.append({
                "sector": sector, "proxy_key": pkey, "indicator": label,
                "period": r.period, "horizon_k": int(r.horizon_k),
                "forecast_level": float(r.forecast_level), "yoy_pct": float(r.yoy_pct),
                "slope_quarterly_log": float(r.slope_quarterly_log),
                "seasonal_factor": float(r.seasonal_factor),
            })
        # primary summary + indicator row
        if p["kind"] == "te_yoy_index":
            st = yoy_series_stats_monthly(monthly)
            st["frequency"] = "monthly→quarterly"
            note = "TE-Reihe in % (Jahresveränderung YoY); für den Trend zu einem Index verkettet, Quartalsschnitt."
        elif p["kind"] in ("te_mom_index", "te_level"):
            st = growth_stats_monthly(monthly)
            st["frequency"] = "monthly→quarterly"
            note = "TE-Reihe in % (Monatsveränderung), zu Index verkettet; Quartalsschnitt." if p["kind"] == "te_mom_index" \
                else "Monatsreihe, Quartalsschnitt für Trend."
        else:
            st = growth_stats_quarterly(q)
            note = "Quartalsreihe nominal, SAAR."
        st["latest_period"] = info["base_quarter"] if p["kind"] == "bea_level" else st["latest_period"]
        indicator_rows.append(indicator_row(
            sector, label, "primary", p["kind"], source, meta["key"], meta.get("unit", ""), st,
            note=note + f" Prognose: 3J-Log-Trend, Decay {DECAY}, {HORIZON}Q.",
            fwd_5y_cagr_pct=info["fwd_5y_cagr_pct"], fwd_10y_cagr_pct=info["fwd_10y_cagr_pct"],
        ))
        summary_rows.append({
            "sector": sector,
            "proxy_key": pkey,
            "primary_proxy": label,
            "primary_source": source,
            "primary_series_key": meta["key"],
            "base_quarter": info["base_quarter"],
            "latest_level": info["latest_level"],
            "latest_yoy_pct": info["latest_yoy_pct"],
            "trend_3y_log_cagr_pct": info["trend_3y_log_cagr_pct"],
            "next4q_avg_yoy_pct": info["next4q_avg_yoy_pct"],
            "year2_avg_yoy_pct": info["year2_avg_yoy_pct"],
            "fwd_5y_cagr_pct": info["fwd_5y_cagr_pct"],
            "fwd_10y_cagr_pct": info["fwd_10y_cagr_pct"],
            "decay_per_quarter": DECAY,
            "forecast_horizon_quarters": HORIZON,
        })

        # supplements
        for sup in spec["supplements"]:
            kind = sup["kind"]
            if kind == "external":
                indicator_rows.append({
                    "sector": sector, "indicator": sup["label"], "role": "supplement",
                    "data_type": "external_anchor", "source": sup["source"], "series_key": "",
                    "unit": sup.get("unit", ""), "n_obs": np.nan, "start_period": "", "latest_period": "2025-2034",
                    "latest_value": float(sup["value"]), "yoy_pct": np.nan, "avg_yoy_3y_pct": np.nan,
                    "avg_3m": np.nan, "avg_12m": np.nan, "change_12m": np.nan, "signal": "Externer Anker",
                    "fwd_5y_cagr_pct": np.nan, "fwd_10y_cagr_pct": np.nan,
                    "note": "CMS-Projektion 2025-2034: durchschnittlich 5,4 % p.a. (Nutzerangabe).",
                })
                continue
            if kind == "yield_spread":
                if spread_series is None:
                    spread_series, spread_meta = yield_spread(fetch_missing)
                st = level_stats(spread_series)
                st["signal"] = "positiv (steilere Kurve)" if st["latest_value"] > 0 else "negativ (invertiert)"
                indicator_rows.append(indicator_row(
                    sector, sup["label"], "supplement", kind, sup["source"], spread_meta["key"],
                    spread_meta["unit"], st, note="10Y-Rendite minus 2Y-Rendite; NIM-Umfeld, kein Mengentreiber.",
                ))
                continue
            qs, ms, smeta, slabel, ssource = quarterly_series_for(sup, bea, fetch_missing)
            yqs = yoy_quarterly(qs)
            for per, val in qs.items():
                quarterly_rows.append({
                    "sector": sector, "proxy_key": pkey, "indicator": slabel, "role": "supplement",
                    "series_key": smeta["key"], "source": ssource, "unit": smeta.get("unit", ""),
                    "quarter": qlabel(per), "level": float(val),
                    "yoy_pct": float(yqs.loc[per]) if per in yqs.index and np.isfinite(yqs.loc[per]) else np.nan,
                })
            if kind == "te_flow":
                st = flow_stats(ms)
                indicator_rows.append(indicator_row(
                    sector, slabel, "supplement", kind, ssource, smeta["key"], smeta.get("unit", ""), st,
                    note=f"Monatsveränderung der Beschäftigung; n={len(ms)} Monate.",
                ))
            elif kind == "te_level" and sup.get("threshold") is not None:
                st = level_stats(ms, threshold=float(sup["threshold"]))
                indicator_rows.append(indicator_row(
                    sector, slabel, "supplement", kind, ssource, smeta["key"], smeta.get("unit", ""), st,
                    note="Schwellenwert 50: über 50 Expansion, unter 50 Kontraktion.",
                ))
            elif kind == "te_level" and sup.get("short_history"):
                st = growth_stats_monthly(ms)
                st["signal"] = "kurze Historie"
                indicator_rows.append(indicator_row(
                    sector, slabel, "supplement", kind, ssource, smeta["key"], smeta.get("unit", ""), st,
                    note=f"Nur {len(ms)} Monate verfügbar; Änderung since start = "
                         f"{((ms.iloc[-1] / ms.iloc[0] - 1.0) * 100.0):.2f} %.",
                ))
            elif kind == "te_level" and sup.get("as_level"):
                st = level_stats(ms)
                indicator_rows.append(indicator_row(
                    sector, slabel, "supplement", kind, ssource, smeta["key"], smeta.get("unit", ""), st,
                    note="Auslastungsgrad in % (Level-Indikator).",
                ))
            elif kind == "te_level_quarterly":
                st = growth_stats_quarterly(qs)
                st["signal"] = "kurze Historie"
                indicator_rows.append(indicator_row(
                    sector, slabel, "supplement", kind, ssource, smeta["key"], smeta.get("unit", ""), st,
                    note=f"Nur {len(qs)} Quartale verfügbar (ab {qlabel(qs.index[0])}); BEA-Wertschöpfung Utilities.",
                ))
            elif kind == "te_yoy_index":
                st = yoy_series_stats_monthly(ms)
                indicator_rows.append(indicator_row(
                    sector, slabel, "supplement", kind, ssource, smeta["key"], smeta.get("unit", ""), st,
                    note="TE-Reihe in % (Jahresveränderung YoY).",
                ))
            elif kind in ("te_mom_index", "te_level", "bea_level"):
                st = growth_stats_monthly(ms) if ms is not None else growth_stats_quarterly(qs)
                if kind == "te_mom_index" and np.isfinite(st.get("yoy_pct", np.nan)):
                    # Indexstand nicht als Prozentwert anzeigen; aktueller YoY-Wert ist die Kennzahl
                    st["latest_value"] = st["yoy_pct"]
                if ms is not None and len(ms) >= 12:
                    st["latest_period"] = str(ms.index[-1])
                note = "TE-Reihe in % (Monatsveränderung), zu Index verkettet; YoY aus Index." if kind == "te_mom_index" \
                    else "Ergänzender Mengen-/Preisindikator."
                indicator_rows.append(indicator_row(
                    sector, slabel, "supplement", kind, ssource, smeta["key"], smeta.get("unit", ""), st,
                    note=note,
                ))

    quarterly_df = pd.DataFrame(quarterly_rows)
    path_df = pd.DataFrame(path_rows)
    indicator_df = pd.DataFrame(indicator_rows)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT_DIR / "sector_macro_proxy_summary.csv", index=False, encoding="utf-8-sig")
    quarterly_df.to_csv(OUT_DIR / "sector_macro_proxy_quarterly.csv", index=False, encoding="utf-8-sig")
    path_df.to_csv(OUT_DIR / "sector_macro_proxy_forecast_path.csv", index=False, encoding="utf-8-sig")
    indicator_df.to_csv(OUT_DIR / "sector_macro_indicators.csv", index=False, encoding="utf-8-sig")

    fwd = {r.proxy_key: (float(r.fwd_5y_cagr_pct), float(r.fwd_10y_cagr_pct)) for r in summary_df.itertuples()}

    # ------------------------------------------------------------------
    # Company-level scaled deltas (S&P 500 + MSCI World)
    # ------------------------------------------------------------------
    w4 = ["w_consumer_pce", "w_b2b_tech", "w_industrials_gfcf", "w_other"]

    def build_sp() -> pd.DataFrame:
        d = pd.read_csv(SP_COMPANY)
        out = pd.DataFrame({
            "company_id": d["ticker"].astype(str),
            "name": d["name"].astype(str),
            "sector": d["gics_sector"].astype(str),
            "weight_pct": pd.to_numeric(d["weight_norm_pct"], errors="coerce"),
            "fcf_g_5y_pct": pd.to_numeric(d["implied_5y"], errors="coerce") * 100.0,
            "fcf_g_10y_pct": pd.to_numeric(d["implied_10y"], errors="coerce") * 100.0,
        })
        for c in w4:
            out[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)
        out["universe"] = "S&P 500"
        return out

    def build_msci() -> pd.DataFrame:
        d = pd.read_csv(MSCI_COMPANY)
        d = d[d["weight_pct"] > 0].copy()
        mix = pd.read_csv(MSCI_MIX)[["xls_row_id", *w4]]
        d = d.merge(mix, on="xls_row_id", how="left")
        for c in w4:
            d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)
        out = pd.DataFrame({
            "company_id": d["symbol"].astype(str) + "|" + d["xls_row_id"].astype(str),
            "name": d["name"].astype(str),
            "sector": d["sector"].astype(str),
            "weight_pct": pd.to_numeric(d["weight_pct"], errors="coerce"),
            "fcf_g_5y_pct": pd.to_numeric(d["implied_5y"], errors="coerce") * 100.0,
            "fcf_g_10y_pct": pd.to_numeric(d["implied_10y"], errors="coerce") * 100.0,
        })
        for c in w4:
            out[c] = d[c].to_numpy(float)
        out["universe"] = "MSCI World"
        return out

    def add_company_deltas(df: pd.DataFrame) -> pd.DataFrame:
        out = df[df["sector"].isin(SECTOR_MAP)].copy()
        out["proxy_key"] = out["sector"].map(lambda s: SECTOR_MAP[s][0])
        out["exposure_weight_col"] = out["sector"].map(lambda s: SECTOR_MAP[s][1])
        out["exposure_weight"] = [float(row[col]) for (_, row), col in
                                  zip(out.iterrows(), out["exposure_weight_col"])]
        out["proxy_g_5y_pct"] = out["proxy_key"].map(lambda k: fwd[k][0])
        out["proxy_g_10y_pct"] = out["proxy_key"].map(lambda k: fwd[k][1])
        out["delta_5y_scaled_pp"] = out["fcf_g_5y_pct"] - out["exposure_weight"] * out["proxy_g_5y_pct"]
        out["delta_10y_scaled_pp"] = out["fcf_g_10y_pct"] - out["exposure_weight"] * out["proxy_g_10y_pct"]
        out["delta_5y_raw_pp"] = out["fcf_g_5y_pct"] - out["proxy_g_5y_pct"]
        out["delta_10y_raw_pp"] = out["fcf_g_10y_pct"] - out["proxy_g_10y_pct"]
        cols = ["company_id", "name", "sector", "weight_pct",
                *w4, "exposure_weight_col", "exposure_weight",
                "fcf_g_5y_pct", "fcf_g_10y_pct", "proxy_key", "proxy_g_5y_pct", "proxy_g_10y_pct",
                "delta_5y_scaled_pp", "delta_10y_scaled_pp",
                "delta_5y_raw_pp", "delta_10y_raw_pp", "universe"]
        return out[cols].sort_values(["sector", "weight_pct"], ascending=[True, False]).reset_index(drop=True)

    sp_all = build_sp()
    ms_all = build_msci()
    sp = add_company_deltas(sp_all)
    ms = add_company_deltas(ms_all)
    sp.to_csv(OUT_DIR / "sector_macro_delta_company_sp500.csv", index=False, encoding="utf-8-sig")
    ms.to_csv(OUT_DIR / "sector_macro_delta_company_msci_world.csv", index=False, encoding="utf-8-sig")

    def summarize_group(d: pd.DataFrame, universe: str, group: str, total_universe_weight: float) -> dict:
        w = pd.to_numeric(d["weight_pct"], errors="coerce").fillna(0.0)
        valid = w > 0

        def wavg(col):
            s = pd.to_numeric(d[col], errors="coerce")
            m = s.notna() & valid
            if not m.any():
                return np.nan
            return float(np.sum(s[m] * w[m]) / np.sum(w[m]))

        def med(col):
            s = pd.to_numeric(d[col], errors="coerce")
            return float(s.median()) if s.notna().any() else np.nan

        def pos_share_count(col):
            s = pd.to_numeric(d[col], errors="coerce")
            m = s.notna()
            return float((s[m] > 0).mean() * 100.0) if m.any() else np.nan

        def pos_share_weight(col):
            s = pd.to_numeric(d[col], errors="coerce")
            m = s.notna() & valid
            if not m.any():
                return np.nan
            return float(w[m & (s > 0)].sum() / w[m].sum() * 100.0)

        return {
            "universe": universe,
            "group": group,
            "n_companies": int(len(d)),
            "n_with_fcf_g": int(d["fcf_g_5y_pct"].notna().sum()),
            "weight_sum_pct": float(w[valid].sum()),
            "weight_share_of_universe_pct": float(w[valid].sum() / total_universe_weight * 100.0) if total_universe_weight > 0 else np.nan,
            "weighted_exposure_weight_pct": wavg("exposure_weight") * 100.0,
            "weighted_fcf_g_5y_pct": wavg("fcf_g_5y_pct"),
            "weighted_fcf_g_10y_pct": wavg("fcf_g_10y_pct"),
            "weighted_proxy_g_5y_pct": wavg("proxy_g_5y_pct"),
            "weighted_proxy_g_10y_pct": wavg("proxy_g_10y_pct"),
            "weighted_delta_5y_scaled_pp": wavg("delta_5y_scaled_pp"),
            "weighted_delta_10y_scaled_pp": wavg("delta_10y_scaled_pp"),
            "median_delta_5y_scaled_pp": med("delta_5y_scaled_pp"),
            "share_positive_delta_5y_scaled_pct": pos_share_count("delta_5y_scaled_pp"),
            "weight_share_positive_delta_5y_scaled_pct": pos_share_weight("delta_5y_scaled_pp"),
            "weighted_delta_5y_raw_pp": wavg("delta_5y_raw_pp"),
            "weighted_delta_10y_raw_pp": wavg("delta_10y_raw_pp"),
        }

    delta_summary_rows = []
    for universe, full, mapped in (("S&P 500", sp_all, sp), ("MSCI World", ms_all, ms)):
        total_w = float(pd.to_numeric(full["weight_pct"], errors="coerce").fillna(0.0).sum())
        for sector in SECTOR_MAP:
            g = mapped[mapped["sector"] == sector]
            if len(g) == 0:
                continue
            delta_summary_rows.append(summarize_group(g, universe, sector, total_w))
        delta_summary_rows.append(summarize_group(mapped, universe, "4 Sektoren gesamt", total_w))
    delta_summary = pd.DataFrame(delta_summary_rows)
    delta_summary.to_csv(OUT_DIR / "sector_macro_delta_summary.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # Report JSON
    # ------------------------------------------------------------------
    proxy_out = {}
    for pkey, spec in PROXIES.items():
        info = proxy_info[pkey]
        proxy_out[pkey] = {
            "sector": spec["sector"],
            "primary_proxy": info["label"],
            "primary_source": info["source"],
            "base_quarter": info["base_quarter"],
            "latest_yoy_pct": info["latest_yoy_pct"],
            "fwd_5y_cagr_pct": info["fwd_5y_cagr_pct"],
            "fwd_10y_cagr_pct": info["fwd_10y_cagr_pct"],
            "exposure_weight": SECTOR_MAP[spec["sector"]][1],
            "supplements": [s["label"] for s in spec["supplements"]],
        }
    report = {
        "stand": "2026-12-21",
        "method": {
            "main_method": "scaled",
            "delta_scaled": "FCF_g - exposure_weight * Proxy_g (Prozentpunkte; Hauptmethode)",
            "delta_raw": "FCF_g - Proxy_g (Prozentpunkte; nur Diagnose)",
            "proxy_forecast": f"3J-Log-Trend der saisonbereinigten Quartalsreihe (12Q), Decay {DECAY} pro Quartal, "
                              f"Saisonfaktoren je Zielquartal, {HORIZON} Quartale; 5J/10J-CAGR ab letztem vollständigen Quartal.",
            "exposure_weights": "Industrials -> w_industrials_gfcf; Financials/Utilities/Health Care -> w_other",
            "data_sources": "TradingEconomics via Macrodata-Pipeline (TE) + BEA NIPA T20305-Q + Macrodata bond__us-10y; CMS NHE als externer Anker",
        },
        "data_limitations": [
            "Proxys sind US-Indikatoren; Anwendung auf MSCI-World-Sektoren ist eine Näherung.",
            "TE-US enthält keine Stromnachfrage-/Load-Growth-Serie; Utilities nutzt BEA PCE Housing & Utilities (lang) + TE GDP from Utilities (kurz).",
            "Medizinische CPI ist in TE-US nicht verfügbar; Health Care nutzt BEA PCE Health Care + CMS-NHE-Anker 5,4 % p.a.",
            "Rate Base und NIM sind nicht direkt verfügbar; Yield Curve dient als NIM-Umfeld-Indikator.",
        ],
        "proxies": proxy_out,
        "universes": {},
    }
    for universe in ("S&P 500", "MSCI World"):
        report["universes"][universe] = {}
        for r in delta_summary[delta_summary["universe"] == universe].itertuples():
            report["universes"][universe][r.group] = {
                "n_companies": int(r.n_companies),
                "weight_share_of_universe_pct": float(r.weight_share_of_universe_pct),
                "weighted_exposure_weight_pct": float(r.weighted_exposure_weight_pct),
                "fcf_g_5y_pct": float(r.weighted_fcf_g_5y_pct),
                "fcf_g_10y_pct": float(r.weighted_fcf_g_10y_pct),
                "proxy_g_5y_pct": float(r.weighted_proxy_g_5y_pct),
                "proxy_g_10y_pct": float(r.weighted_proxy_g_10y_pct),
                "delta_5y_scaled_pp": float(r.weighted_delta_5y_scaled_pp),
                "delta_10y_scaled_pp": float(r.weighted_delta_10y_scaled_pp),
                "delta_5y_raw_pp": float(r.weighted_delta_5y_raw_pp),
                "delta_10y_raw_pp": float(r.weighted_delta_10y_raw_pp),
            }
    (OUT_DIR / "sector_macro_proxies_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------------
    # Documentation
    # ------------------------------------------------------------------
    def fnum(x, digits=1):
        return f"{x:.{digits}f}" if np.isfinite(x) else "n/a"

    def signed(x, digits=1):
        return f"{x:+.{digits}f}" if np.isfinite(x) else "n/a"

    L = []
    L.append("# Sektor-spezifische Makro-Proxys: Industrials, Banks, Utilities, Health Care")
    L.append("")
    L.append("**Stand:** 2026-12-21  ")
    L.append("**Skript:** `scripts/build_sector_macro_proxies.py`  ")
    L.append("**Outputs:** `results/sector_macro_proxies/`  ")
    L.append("**Keine Anlageberatung.**")
    L.append("")
    L.append("## 1. Proxys und Forward-Pfade")
    L.append("")
    L.append("Standard-Delta: `Delta skaliert = FCF g − Exposure-Gewicht × Proxy g`. "
             "`raw` ist nur Diagnose. Exposure-Gewicht: Industrials = `w_industrials_gfcf`, "
             "Financials/Utilities/Health Care = `w_other`.")
    L.append("")
    L.append("| Sektor | Primärer Proxy | Quelle | Basisquartal | Letzte YoY | 3J-Log-Trend | Forward 5J CAGR | Forward 10J CAGR | Exposure |")
    L.append("|---|---|---|---|---:|---:|---:|---:|---|")
    for r in summary_df.itertuples():
        expo = SECTOR_MAP[r.sector][1]
        L.append(f"| {r.sector} | {r.primary_proxy} | {r.primary_source} | {r.base_quarter} | "
                 f"{signed(r.latest_yoy_pct)} % | {signed(r.trend_3y_log_cagr_pct)} % | "
                 f"{signed(r.fwd_5y_cagr_pct)} % | {signed(r.fwd_10y_cagr_pct)} % | `{expo}` |")
    L.append("")
    L.append("## 2. Skaliertes Delta nach Sektor (world-unabhängig, Sektor-Proxy)")
    L.append("")
    for universe in ("S&P 500", "MSCI World"):
        L.append(f"### {universe}")
        L.append("")
        L.append("| Sektor | n | Indexgewicht | Ø Exposure | FCF g 5J | FCF g 10J | Proxy g 5J | Proxy g 10J | Delta skaliert 5J | Delta skaliert 10J | Delta raw 5J (Diagnose) |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        dd = delta_summary[delta_summary["universe"] == universe]
        for r in dd.itertuples():
            L.append(f"| {r.group} | {int(r.n_companies)} | {fnum(r.weight_share_of_universe_pct)} % | "
                     f"{fnum(r.weighted_exposure_weight_pct)} % | {fnum(r.weighted_fcf_g_5y_pct)} % | "
                     f"{fnum(r.weighted_fcf_g_10y_pct)} % | {fnum(r.weighted_proxy_g_5y_pct)} % | "
                     f"{fnum(r.weighted_proxy_g_10y_pct)} % | {signed(r.weighted_delta_5y_scaled_pp)} pp | "
                     f"{signed(r.weighted_delta_10y_scaled_pp)} pp | {signed(r.weighted_delta_5y_raw_pp)} pp |")
        L.append("")
    L.append("## 3. Indikatoren (Primär und Ergänzung)")
    L.append("")
    L.append("| Sektor | Indikator | Rolle | Letzter Wert | YoY | Ø 3J YoY | Ø 3M | Ø 12M | Signal / Hinweis |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---|")
    for r in indicator_df.itertuples():
        val = fnum(r.latest_value, 2) if np.isfinite(r.latest_value) else "n/a"
        unit = f" {r.unit}" if isinstance(r.unit, str) and r.unit else ""
        L.append(f"| {r.sector} | {r.indicator} | {r.role} | {val}{unit} | "
                 f"{signed(r.yoy_pct, 1) if np.isfinite(r.yoy_pct) else 'n/a'} | "
                 f"{signed(r.avg_yoy_3y_pct, 1) if np.isfinite(r.avg_yoy_3y_pct) else 'n/a'} | "
                 f"{fnum(r.avg_3m, 1) if np.isfinite(r.avg_3m) else 'n/a'} | "
                 f"{fnum(r.avg_12m, 1) if np.isfinite(r.avg_12m) else 'n/a'} | {r.signal} |")
    L.append("")
    L.append("## 4. Methode und Grenzen")
    L.append("")
    L.append("- **Forward-Pfad:** 3J-Log-Trend der saisonbereinigten Quartalsreihe (12 Quartale), Dämpfung 0,95 pro Quartal, "
             "Saisonfaktoren je Zielquartal, 40 Quartale; 5J/10J-CAGR ab letztem vollständigen Quartal. "
             "Für Periodenreihen in % (TE Industrial/Manufacturing Production, Durable Goods Orders) wird zuerst ein Index verkettet. "
             "Monatswerte werden zum Quartalsschnitt aggregiert.")
    L.append("- **Sektor-Delta:** standardmäßig skaliert (`FCF g − Exposure-Gewicht × Proxy g`); "
             "`raw` ohne Skalierung ist nur Diagnose. Die FCF-g-Werte sind die bestehenden Reverse-DCF-Implieds "
             "(`implied_5y/10y`) und werden nicht neu geschätzt.")
    L.append("- **Datenquellen:** TradingEconomics über die lokale Macrodata-Pipeline (`pipeline/fetch_one.py`), "
             "BEA NIPA T20305-Q (Linien 1, 15, 16), Macrodata `bond__us-10y`; CMS-NHE-Projektion als externer Anker (Nutzerangabe).")
    L.append("- **Grenzen:** Die Proxys sind US-Indikatoren; die Anwendung auf MSCI-World-Sektoren ist eine Näherung. "
             "TE-US hat keine Stromnachfrage-/Load-Growth-Serie; Utilities nutzt BEA PCE Housing & Utilities (nominal) "
             "und TE GDP from Utilities (nur 12 Quartale). Medizinische CPI, Rate Base und NIM sind nicht direkt verfügbar; "
             "die Yield Curve dient nur als NIM-Umfeld-Indikator. Das Delta ist eine Wachstumsdifferenz unter der Annahme "
             "konstanter Financials, keine Bewertungs- oder Kursprognose.")
    L.append("")
    L.append("## 5. Dateien")
    L.append("")
    for fn in ["sector_macro_proxy_quarterly.csv", "sector_macro_proxy_forecast_path.csv",
               "sector_macro_proxy_summary.csv", "sector_macro_indicators.csv",
               "sector_macro_delta_company_sp500.csv", "sector_macro_delta_company_msci_world.csv",
               "sector_macro_delta_summary.csv", "sector_macro_proxies_report.json"]:
        L.append(f"- `results/sector_macro_proxies/{fn}`")
    L.append("- `scripts/build_sector_macro_proxies.py`")
    DOC_PATH.write_text("\n".join(L) + "\n", encoding="utf-8")

    print("Proxys:")
    print(summary_df[["sector", "primary_proxy", "base_quarter", "latest_yoy_pct",
                      "trend_3y_log_cagr_pct", "fwd_5y_cagr_pct", "fwd_10y_cagr_pct"]].round(2).to_string(index=False))
    print("\nDelta skaliert (5J/10J) nach Sektor:")
    cols = ["universe", "group", "n_companies", "weight_share_of_universe_pct", "weighted_exposure_weight_pct",
            "weighted_fcf_g_5y_pct", "weighted_proxy_g_5y_pct", "weighted_delta_5y_scaled_pp",
            "weighted_delta_10y_scaled_pp", "weighted_delta_5y_raw_pp"]
    print(delta_summary[cols].round(1).to_string(index=False))
    print(f"\nOutputs -> {OUT_DIR}")
    print(f"Doc -> {DOC_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
