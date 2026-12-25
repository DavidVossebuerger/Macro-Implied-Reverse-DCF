#!/usr/bin/env python3
"""Standardisierte Mini-Pipeline für länder- und sektorspezifische Makro-Raten.

Erzeugt aus TradingEconomics-Reihen (über die lokale Macrodata-Pipeline) die
kanonische Tabelle ``data/macro/country_bucket_forward.csv`` mit 5J/10J-CAGR je
Land, Bucket und Horizont in lokaler Währung.

Ablauf:
1. Proxy-Map laden (``data/macro/country_proxy_map.csv``): 15 MSCI-Europe-Länder
   plus USA-Referenz; je Bucket TradingEconomics-Serie, Transformation,
   Preisbasis und Fallback-Stufe.
2. Rohreihen aus dem Projekt-Cache ``data/macro/te_country_series.csv`` lesen
   (oder mit ``--fetch`` fehlende Reihen über Macrodata nachladen und den Cache
   aktualisieren).
3. Monatswerte auf vollständige Quartale aggregieren; YoY-Prozentreihen zu
   Indizes verketten; reale Konsum-/Investitions-/Produktionsreihen mit lokaler
   CPI nominalisieren.
4. Einheitlicher 40Q-Forward-Pfad: 12Q-Log-Trend, Decay 0,95/q, Saisonfaktoren,
   5J/10J-CAGR, Plausibilitätsdeckel [-10 %, +15 %] mit Rohwert-Ausweis.
5. OTHER_BROAD je Land als gewichteter Mix der vier lokalen Other-Proxys.
6. QA-Report unter ``results/country_macro_proxies/``.

Die Pipeline ist offline wiederholbar: Ohne ``--fetch`` wird ausschließlich der
Projekt-Cache gelesen. ``--fetch`` nutzt die lokale Macrodata-Quelle
(Standardpfad ``/home/davidv/Dokumente/Infrastruktur/Macrodata-Dashbord``),
den vorhandenen ``pipeline/fetch_one.py``-Scraper und repariert kurze
Standard-Historien automatisch per nativem 10J-Klick (``scripts/te_fetch_10y.py``).

Run:
  python3 scripts/build_country_growth_rates.py
  python3 scripts/build_country_growth_rates.py --fetch
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
DASHBOARD = ROOT / "dashboard"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
if str(DASHBOARD) not in sys.path:
    sys.path.insert(0, str(DASHBOARD))

import macro_rates as mr  # noqa: E402

CONFIG_CSV = ROOT / "data" / "macro" / "country_proxy_map.csv"
RAW_CSV = ROOT / "data" / "macro" / "te_country_series.csv"
OUT_CSV = ROOT / "data" / "macro" / "country_bucket_forward.csv"
GEO_BRIDGE_CSV = ROOT / "results" / "msci_world" / "geo_macro_block_countries.csv"
OUT_DIR = ROOT / "results" / "country_macro_proxies"
REPORT_JSON = OUT_DIR / "country_proxy_report.json"
DEFAULT_MACRODATA = Path("/home/davidv/Dokumente/Infrastruktur/Macrodata-Dashbord")

RAW_COLUMNS = [
    "series_key", "country_slug", "indicator", "title", "unit", "frequency",
    "source", "fetched_at", "period", "value",
]
OUT_COLUMNS = [
    "country_iso3", "country_name", "currency", "bucket", "horizon_years",
    "growth_pct", "growth_raw_pct", "is_capped", "base_quarter", "history_quarters",
    "latest_yoy_pct", "trend_3y_log_cagr_pct", "price_basis",
    "source_key", "aux_key", "source_title", "source_org", "source_tier",
    "is_fallback", "seasonal_method", "notes", "method_version", "fetched_at",
]


def _log(msg: str) -> None:
    print(msg, flush=True)


def _te_keys(config: pd.DataFrame, include_us: bool = False) -> list[str]:
    keys: list[str] = []
    for col in ("series_key", "aux_key"):
        if col not in config.columns:
            continue
        for val in config[col].dropna().astype(str):
            k = val.strip()
            if "/" not in k:
                continue
            if not include_us and (k.startswith("us_proxy:") or k.startswith("geo_bridge:")):
                continue
            keys.append(k)
    return list(dict.fromkeys(keys))


def _fetch_one_series(key: str, macrodata: Path, refresh: bool = False, timeout: int = 115) -> tuple[str, str, float]:
    path = macrodata / "data" / "series" / (key.replace("/", "__") + ".json")
    if path.exists() and path.stat().st_size > 100 and not refresh:
        return key, "cached", 0.0
    py = macrodata / "engine" / "tedata" / ".venv" / "bin" / "python"
    fetch = macrodata / "pipeline" / "fetch_one.py"
    if not py.exists() or not fetch.exists():
        return key, f"FAILED: Macrodata-Fetcher fehlt ({py})", 0.0
    last = ""
    for attempt in range(1, 3):
        t0 = time.time()
        try:
            p = subprocess.run(
                [str(py), str(fetch), "--key", key, "--browser", "chrome", "--wait", "4"],
                cwd=str(macrodata), capture_output=True, text=True, timeout=timeout,
            )
            lines = p.stdout.strip().splitlines()
            last = lines[-1] if lines else (p.stderr or "")[-300:]
            if p.returncode == 0 and path.exists():
                return key, "ok", round(time.time() - t0, 1)
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
        _log(f"  [retry {attempt}] {key}: {last[:180]}")
    return key, f"FAILED: {last[:300]}", 0.0


def _series_history_ok(path: Path) -> bool:
    """Mindesthistorie für 12Q-Trend: >= 16 Quartale bzw. >= 48 Monatspunkte."""
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return False
    n = len(d.get("points") or [])
    freq = str(d.get("frequency") or "").strip().lower()
    if "quarter" in freq or freq.startswith("q") or "qs-" in freq:
        return n >= 16
    return n >= 48


def _repair_short_series(key: str, macrodata: Path, timeout: int = 130) -> tuple[str, str, float]:
    """Repariert kurze Standard-Historien per nativem 10Y-Klick (Macrodata-venv)."""
    path = macrodata / "data" / "series" / (key.replace("/", "__") + ".json")
    py = macrodata / "engine" / "tedata" / ".venv" / "bin" / "python"
    helper = SCRIPTS / "te_fetch_10y.py"
    if not py.exists() or not helper.exists():
        return key, f"FAILED: 10Y-Helper fehlt ({py})", 0.0
    t0 = time.time()
    try:
        p = subprocess.run(
            [str(py), str(helper), "--key", key, "--macrodata", str(macrodata)],
            cwd=str(macrodata), capture_output=True, text=True, timeout=timeout,
        )
        lines = p.stdout.strip().splitlines()
        if p.returncode == 0 and _series_history_ok(path):
            return key, "10y_ok", round(time.time() - t0, 1)
        last = lines[-1] if lines else (p.stderr or "")[-300:]
        return key, f"FAILED: kurze Historie nach 10Y-Reparatur: {last[:220]}", 0.0
    except Exception as exc:  # noqa: BLE001
        return key, f"FAILED: {type(exc).__name__}: {exc}", 0.0


def fetch_te_series(config: pd.DataFrame, macrodata: Path, workers: int = 3, refresh: bool = False) -> dict[str, str]:
    keys = _te_keys(config)
    status: dict[str, str] = {}
    _log(f"TradingEconomics-Abruf: {len(keys)} Reihen, {workers} parallele Abrufe, Quelle {macrodata}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(_fetch_one_series, k, macrodata, refresh): k for k in keys}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            key, st, secs = fut.result()
            status[key] = st
            done += 1
            _log(f"  [{done}/{len(keys)}] {key} -> {st} ({secs}s)")
    failed = {k: v for k, v in status.items() if str(v).startswith("FAILED")}
    if failed:
        raise RuntimeError(f"{len(failed)} TradingEconomics-Reihe(n) fehlgeschlagen: {failed}")
    short = [
        k for k in keys
        if not _series_history_ok(macrodata / "data" / "series" / (k.replace("/", "__") + ".json"))
    ]
    if short:
        _log(f"Kurze Historie bei {len(short)} Reihe(n); 10Y-Reparatur via nativem Klick: {', '.join(short)}")
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = {ex.submit(_repair_short_series, k, macrodata): k for k in short}
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                key, st, secs = fut.result()
                status[key] = st
                done += 1
                _log(f"  [repair {done}/{len(short)}] {key} -> {st} ({secs}s)")
        failed_short = [k for k in short if str(status.get(k, "")).startswith("FAILED")]
        if failed_short:
            raise RuntimeError(
                "TradingEconomics-Historie nach 10Y-Reparatur zu kurz: "
                f"{failed_short}. Für diese Reihen einen expliziten Fallback (region_fallback/static_geo_bridge) "
                "in country_proxy_map.csv hinterlegen."
            )
    return status


def import_macrodata_series(config: pd.DataFrame, macrodata: Path) -> pd.DataFrame:
    keys = _te_keys(config)
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for key in keys:
        path = macrodata / "data" / "series" / (key.replace("/", "__") + ".json")
        if not path.exists():
            missing.append(key)
            continue
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            missing.append(f"{key} ({type(exc).__name__})")
            continue
        country_slug, indicator = (key.split("/", 1) + [""])[:2]
        meta = {
            "series_key": key,
            "country_slug": country_slug,
            "indicator": indicator,
            "title": str(d.get("title") or ""),
            "unit": str(d.get("unit") or ""),
            "frequency": str(d.get("frequency") or ""),
            "source": str(d.get("source") or ""),
            "fetched_at": str(d.get("fetched_at") or ""),
        }
        pts = d.get("points") or []
        for ts, value in pts:
            try:
                v = float(value)
                if not math.isfinite(v):
                    continue
                dt = datetime.fromtimestamp(float(ts) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
            except (TypeError, ValueError, OSError):
                continue
            rows.append({**meta, "period": dt, "value": v})
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} TradingEconomics-Reihe(n) fehlen im Macrodata-Cache: "
            f"{missing[:8]}. Zuerst mit --fetch nachladen."
        )
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("Keine TradingEconomics-Rohdaten importiert.")
    df = df[RAW_COLUMNS].sort_values(["series_key", "period"]).reset_index(drop=True)
    return df


def _series_frame(raw: pd.DataFrame, key: str) -> tuple[pd.DataFrame, dict[str, str]]:
    sub = raw.loc[raw["series_key"].astype(str) == key].copy()
    if sub.empty:
        raise KeyError(f"Rohreihe fehlt im Cache: {key}")
    sub["dt"] = pd.to_datetime(sub["period"], errors="coerce")
    sub = sub.dropna(subset=["dt", "value"]).copy()
    sub["value"] = pd.to_numeric(sub["value"], errors="coerce")
    sub = sub.dropna(subset=["value"]).sort_values("dt")
    meta_cols = ["title", "unit", "frequency", "source", "fetched_at"]
    meta = {c: str(sub[c].iloc[-1] or "") for c in meta_cols if c in sub.columns}
    return sub, meta


def _is_quarterly(freq: str, dt: pd.Series) -> bool:
    f = str(freq or "").strip().lower()
    if any(tok in f for tok in ("quarter", "qs-")):
        return True
    if f.startswith("q"):
        return True
    if "month" in f or f.startswith("m"):
        return False
    dates = pd.Series(pd.to_datetime(dt)).drop_duplicates().sort_values()
    if len(dates) >= 3:
        gap = dates.diff().dt.days.dropna().median()
        return bool(gap > 60)
    return False


def _monthly_series(raw: pd.DataFrame, key: str) -> tuple[pd.Series, dict[str, str]]:
    sub, meta = _series_frame(raw, key)
    if _is_quarterly(meta.get("frequency", ""), sub["dt"]):
        # Unerwartete Quartalsreihe: auf Monatsraster verteilen wäre falsch.
        raise ValueError(f"{key}: erwartet Monatsreihe, erhalten {meta.get('frequency')}")
    idx = pd.PeriodIndex(sub["dt"], freq="M")
    s = pd.Series(sub["value"].to_numpy(float), index=idx).groupby(level=0).last().sort_index()
    return s, meta


def _monthly_to_complete_quarters(s: pd.Series) -> pd.Series:
    """Aggregate monthly values to quarterly means; keep only complete quarters."""
    if s.empty:
        return s
    months = pd.Series(s.index.month, index=s.index)
    quarters = pd.PeriodIndex(s.index, freq="Q")
    grp = pd.DataFrame({"q": quarters, "v": s.to_numpy(float), "m": months.to_numpy()})
    out: dict[pd.Period, float] = {}
    for q, g in grp.groupby("q", sort=True):
        if g["m"].nunique() == 3:
            out[q] = float(g["v"].mean())
    return pd.Series(out, dtype=float).sort_index()


def _quarterly_series(raw: pd.DataFrame, key: str) -> tuple[pd.Series, dict[str, str]]:
    sub, meta = _series_frame(raw, key)
    if _is_quarterly(meta.get("frequency", ""), sub["dt"]):
        idx = pd.PeriodIndex(sub["dt"], freq="Q")
        s = pd.Series(sub["value"].to_numpy(float), index=idx).groupby(level=0).last().sort_index()
        return s, meta
    monthly, _ = _monthly_series(raw, key)
    return _monthly_to_complete_quarters(monthly), meta


def _level_quarterly(raw: pd.DataFrame, key: str) -> tuple[pd.Series, dict[str, str]]:
    s, meta = _quarterly_series(raw, key)
    s = s.dropna().astype(float)
    s = s[s > 0]
    return s.sort_index(), meta


def _yoy_to_index(yoy: pd.Series, periods_per_year: int) -> pd.Series:
    """Convert a YoY-percent series to a chained index using the annual root.

    A YoY value of 3 % is one annual growth rate, not twelve monthly rates.
    The chained index uses (1 + yoy/100) ** (1/periods_per_year) per period so
    that the compounded growth over one year matches the reported YoY value.
    """
    y = pd.to_numeric(yoy, errors="coerce").dropna().astype(float).sort_index()
    y = y[y > -100.0]
    if y.empty:
        return y
    factor = (1.0 + y / 100.0) ** (1.0 / float(periods_per_year))
    return (100.0 * factor.cumprod()).astype(float)


def _cpi_quarterly_index(raw: pd.DataFrame, aux_key: str) -> tuple[pd.Series, dict[str, str]]:
    """Build a quarterly CPI index (complete quarters) from a monthly YoY % series."""
    cpi_yoy, cpi_meta = _monthly_series(raw, aux_key)
    cpi_idx_m = _yoy_to_index(cpi_yoy, 12)
    if cpi_idx_m.empty:
        raise ValueError(f"{aux_key}: keine gültigen CPI-Werte")
    cpi_q = _monthly_to_complete_quarters(cpi_idx_m)
    return cpi_q, cpi_meta


def _level_real_plus_cpi_quarterly(raw: pd.DataFrame, key: str, aux_key: str) -> tuple[pd.Series, dict[str, str]]:
    """Multiply a real volume level series with local CPI (from YoY %) to get a nominal index."""
    real_q, meta = _quarterly_series(raw, key)
    real_q = real_q.dropna().astype(float)
    real_q = real_q[real_q > 0].sort_index()
    cpi_q, cpi_meta = _cpi_quarterly_index(raw, aux_key)
    common = real_q.index.intersection(cpi_q.index)
    if len(common) < 12:
        raise ValueError(f"{key}: zu wenige gemeinsame Quartale mit {aux_key} ({len(common)})")
    nom_q = (real_q.loc[common] * cpi_q.loc[common] / 100.0).astype(float)
    meta = dict(meta)
    meta["title"] = f"{meta.get('title', key)} + {cpi_meta.get('title', aux_key)} (nominal)"
    meta["source"] = f"{meta.get('source', '')}; {cpi_meta.get('source', '')}".strip("; ")
    meta["fetched_at"] = max(str(meta.get("fetched_at", "")), str(cpi_meta.get("fetched_at", "")))
    return nom_q.sort_index(), meta


def _industrial_nominal_quarterly(raw: pd.DataFrame, key: str, aux_key: str) -> tuple[pd.Series, dict[str, str]]:
    """Chain real Industrial Production YoY + local CPI YoY to a nominal index."""
    ip_sub, ip_meta = _series_frame(raw, key)
    if _is_quarterly(ip_meta.get("frequency", ""), ip_sub["dt"]):
        # Quartalsweise YoY-Prozentreihe (z. B. Schweiz): direkt auf Quartalsraster verketten.
        cpi_q, cpi_meta = _cpi_quarterly_index(raw, aux_key)
        idx_q = pd.PeriodIndex(ip_sub["dt"], freq="Q")
        ip_yoy = pd.Series(ip_sub["value"].to_numpy(float), index=idx_q).groupby(level=0).last().sort_index()
        ip_idx_q = _yoy_to_index(ip_yoy, 4)
        common = ip_idx_q.index.intersection(cpi_q.index)
        if len(common) < 12:
            raise ValueError(f"{key}: zu wenige gemeinsame Quartale mit {aux_key} ({len(common)})")
        nom_q = (ip_idx_q.loc[common] * cpi_q.loc[common] / 100.0).astype(float)
    else:
        ip_yoy, _ = _monthly_series(raw, key)
        cpi_yoy, cpi_meta = _monthly_series(raw, aux_key)
        common_m = ip_yoy.index.intersection(cpi_yoy.index)
        if len(common_m) < 36:
            raise ValueError(f"{key}: zu wenige gemeinsame Monate mit {aux_key} ({len(common_m)})")
        ip_idx_m = _yoy_to_index(ip_yoy.loc[common_m], 12)
        cpi_idx_m = _yoy_to_index(cpi_yoy.loc[common_m], 12)
        nom_idx_m = (ip_idx_m * cpi_idx_m / 100.0).dropna()
        nom_q = _monthly_to_complete_quarters(nom_idx_m)
        if len(nom_q) < 12:
            raise ValueError(f"{key}: zu wenige gemeinsame Quartale mit {aux_key} ({len(nom_q)})")
    meta = dict(ip_meta)
    meta["title"] = f"{meta.get('title', key)} + {cpi_meta.get('title', aux_key)} (nominal)"
    meta["source"] = f"{meta.get('source', '')}; {cpi_meta.get('source', '')}".strip("; ")
    meta["fetched_at"] = max(str(meta.get("fetched_at", "")), str(cpi_meta.get("fetched_at", "")))
    return nom_q.sort_index(), meta


def _cap_rate(value: float) -> tuple[float, bool]:
    if not math.isfinite(value):
        return float("nan"), False
    capped = float(min(max(value, mr.RATE_CAP_LOW_PCT), mr.RATE_CAP_HIGH_PCT))
    return capped, abs(capped - value) > 1e-9


def _base_row(
    cfg: dict[str, Any],
    horizon: int,
    growth: float,
    growth_raw: float,
    is_capped: bool,
    base_quarter: str,
    history_quarters: Any,
    latest_yoy: float,
    trend: float,
    source_title: str,
    source_org: str,
    seasonal_method: str,
    fetched_at: str,
    source_key: str | None = None,
    source_tier: str | None = None,
    is_fallback: bool | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    return {
        "country_iso3": str(cfg.get("country_iso3", "")).upper().strip(),
        "country_name": str(cfg.get("country_name", "")).strip(),
        "currency": str(cfg.get("currency", "")).strip(),
        "bucket": str(cfg.get("bucket", "")).upper().strip(),
        "horizon_years": int(horizon),
        "growth_pct": round(float(growth), 6),
        "growth_raw_pct": round(float(growth_raw), 6),
        "is_capped": bool(is_capped),
        "base_quarter": str(base_quarter or ""),
        "history_quarters": int(history_quarters) if isinstance(history_quarters, (int, float)) and math.isfinite(float(history_quarters)) else history_quarters,
        "latest_yoy_pct": round(float(latest_yoy), 6) if isinstance(latest_yoy, (int, float)) and math.isfinite(float(latest_yoy)) else np.nan,
        "trend_3y_log_cagr_pct": round(float(trend), 6) if isinstance(trend, (int, float)) and math.isfinite(float(trend)) else np.nan,
        "price_basis": str(cfg.get("price_basis", "")).strip(),
        "source_key": source_key if source_key is not None else str(cfg.get("series_key", "")).strip(),
        "aux_key": str(cfg.get("aux_key", "")).strip(),
        "source_title": source_title,
        "source_org": source_org,
        "source_tier": source_tier if source_tier is not None else str(cfg.get("tier", "")).strip(),
        "is_fallback": bool(cfg.get("is_fallback", False)) if is_fallback is None else bool(is_fallback),
        "seasonal_method": seasonal_method,
        "notes": notes if notes is not None else str(cfg.get("notes", "")).strip(),
        "method_version": mr.MACRO_METHOD_VERSION,
        "fetched_at": fetched_at,
    }


def _static_geo_bridge_rates(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    key = str(cfg.get("series_key", ""))
    parts = key.split(":")
    if len(parts) != 3:
        raise ValueError(f"Ungültiger geo_bridge-Key: {key}")
    iso3, prefix = parts[1].upper(), parts[2]
    geo = pd.read_csv(GEO_BRIDGE_CSV, encoding="utf-8-sig")
    sub = geo.loc[geo["country_iso3"].astype(str).str.upper() == iso3]
    if sub.empty:
        raise ValueError(f"Kein Eintrag für {iso3} in {GEO_BRIDGE_CSV.relative_to(ROOT)}")
    row = sub.iloc[0]
    rows = []
    for h in (5, 10):
        col = f"{prefix}_{h}y"
        val = float(pd.to_numeric(row[col], errors="coerce")) * 100.0
        capped, is_capped = _cap_rate(val)
        rows.append(_base_row(
            cfg, h, capped, val, is_capped,
            base_quarter=str(row.get("local_end_year", "") or ""),
            history_quarters=0, latest_yoy=float("nan"), trend=float("nan"),
            source_title=f"{iso3} {col} (Geo-Makrobrücke)", source_org="WDI/IFS via bestehende Geo-Makrobrücke",
            seasonal_method="not_applicable", fetched_at="",
            source_key=f"geo_bridge:{iso3}:{prefix}", source_tier=str(cfg.get("tier", "")),
            is_fallback=True,
            notes=str(cfg.get("notes", "")) + " Statischer lokaler Fallback aus der bestehenden Geo-Makrobrücke; keine eigene Zeitreihenprognose.",
        ))
    return rows


def _us_existing_rates(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    key = str(cfg.get("series_key", ""))
    proxy_key = key.split(":", 1)[1].upper() if ":" in key else key.upper()
    proxies = pd.read_csv(mr.US_PROXY_CSV, encoding="utf-8-sig")
    proxies["proxy_key"] = proxies["proxy_key"].astype(str).str.upper().str.strip()
    sub = proxies.loc[proxies["proxy_key"] == proxy_key]
    if sub.empty:
        raise ValueError(f"US-Proxy {proxy_key} fehlt in {mr.US_PROXY_CSV.relative_to(ROOT)}")
    r = sub.iloc[0]
    rows = []
    for h in (5, 10):
        col = f"fwd_{h}y_cagr_pct"
        val = float(pd.to_numeric(r.get(col), errors="coerce"))
        capped, is_capped = _cap_rate(val)
        rows.append(_base_row(
            cfg, h, capped, val, is_capped,
            base_quarter=str(r.get("base_quarter", "")),
            history_quarters=np.nan,
            latest_yoy=float(pd.to_numeric(r.get("latest_yoy_pct"), errors="coerce")),
            trend=float(pd.to_numeric(r.get("trend_3y_log_cagr_pct"), errors="coerce")),
            source_title=str(r.get("label", "")), source_org=str(r.get("source", "")),
            seasonal_method="existing_us_proxy", fetched_at="",
            source_key=key.upper(), source_tier="us_existing_proxy", is_fallback=False,
            notes=str(cfg.get("notes", "")),
        ))
    return rows


def _forecast_cfg_row(cfg: dict[str, Any], raw: pd.DataFrame) -> list[dict[str, Any]]:
    transform = str(cfg.get("transform", "")).strip().lower()
    key = str(cfg.get("series_key", "")).strip()
    aux_key = str(cfg.get("aux_key", "") or "").strip()
    if transform == "level":
        q, meta = _level_quarterly(raw, key)
    elif transform == "level_real_plus_cpi":
        if not aux_key:
            raise ValueError(f"{key}: aux_key (CPI) fehlt für level_real_plus_cpi")
        q, meta = _level_real_plus_cpi_quarterly(raw, key, aux_key)
    elif transform == "yoy_real_plus_cpi":
        if not aux_key:
            raise ValueError(f"{key}: aux_key (CPI) fehlt für yoy_real_plus_cpi")
        q, meta = _industrial_nominal_quarterly(raw, key, aux_key)
    else:
        raise ValueError(f"Unbekannte Transformation: {transform} ({key})")
    _f, info = mr.forecast_proxy_path(q)
    rows = []
    for h, cagr_key in ((5, "fwd_5y_cagr_pct"), (10, "fwd_10y_cagr_pct")):
        raw_val = float(info[cagr_key])
        capped, is_capped = _cap_rate(raw_val)
        rows.append(_base_row(
            cfg, h, capped, raw_val, is_capped,
            base_quarter=str(info["base_quarter"]),
            history_quarters=int(info["history_quarters"]),
            latest_yoy=float(info.get("latest_yoy_pct", float("nan"))),
            trend=float(info.get("trend_3y_log_cagr_pct", float("nan"))),
            source_title=str(meta.get("title", key)),
            source_org=str(meta.get("source", "")),
            seasonal_method=str(info.get("seasonal_method", "")),
            fetched_at=str(meta.get("fetched_at", "")),
        ))
    return rows


def _add_other_broad(rows: list[dict[str, Any]], config: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute local OTHER_BROAD from the four local Other proxies per country."""
    base_meta = config.drop_duplicates("country_iso3").set_index(config.drop_duplicates("country_iso3")["country_iso3"].astype(str).str.upper())
    countries = sorted({str(r["country_iso3"]).upper() for r in rows if str(r["country_iso3"]).upper() != "USA"})
    out: list[dict[str, Any]] = []
    weights = mr.OTHER_BROAD_WEIGHTS
    for iso3 in countries:
        for h in (5, 10):
            parts = []
            for bucket in mr.OTHER_BUCKETS:
                match = [r for r in rows if str(r["country_iso3"]).upper() == iso3 and str(r["bucket"]).upper() == bucket and int(r["horizon_years"]) == h]
                if match:
                    parts.append((bucket, match[0]))
            if not parts:
                continue
            total_w = sum(weights.get(b, 0.0) for b, _ in parts)
            if total_w <= 0:
                total_w = float(len(parts))
                use_w = {b: 1.0 / total_w for b, _ in parts}
            else:
                use_w = {b: weights.get(b, 0.0) / total_w for b, _ in parts}
            raw_val = sum(use_w[b] * float(r["growth_raw_pct"]) for b, r in parts)
            capped_vals = sum(use_w[b] * float(r["growth_pct"]) for b, r in parts)
            capped, is_capped = _cap_rate(capped_vals)
            is_capped = bool(is_capped or any(bool(r.get("is_capped")) for _, r in parts))

            def _weighted_meta(col: str) -> float:
                pairs = [
                    (use_w[b], float(r[col])) for b, r in parts
                    if isinstance(r.get(col), (int, float)) and math.isfinite(float(r[col]))
                ]
                wsum = sum(w for w, _ in pairs)
                return sum(w * v for w, v in pairs) / wsum if wsum > 0 else float("nan")

            latest_val = _weighted_meta("latest_yoy_pct")
            trend_val = _weighted_meta("trend_3y_log_cagr_pct")
            bases = sorted({part.strip() for _, r in parts for part in str(r.get("base_quarter", "")).split(",") if part.strip()})
            hist = [int(r["history_quarters"]) for _, r in parts if isinstance(r.get("history_quarters"), (int, float)) and math.isfinite(float(r["history_quarters"]))]
            is_fb = any(bool(r.get("is_fallback")) for _, r in parts)
            tiers = [str(r.get("source_tier", "")) for _, r in parts]
            tier = "country_with_fallback" if is_fb or any(t in {"region_fallback", "country_broad_fallback", "us_fallback"} for t in tiers) else ("country_alt" if "country_alt" in tiers else "country")
            try:
                cm = base_meta.loc[iso3].to_dict()
            except Exception:
                cm = {"country_iso3": iso3, "country_name": mr.country_name(iso3), "currency": mr.country_currency(iso3)}
            cfg_like = {
                "country_iso3": iso3,
                "country_name": cm.get("country_name") or mr.country_name(iso3),
                "currency": cm.get("currency") or mr.country_currency(iso3),
                "bucket": "OTHER_BROAD",
                "series_key": "synthetic:OTHER_BROAD",
                "aux_key": "",
                "price_basis": "nominal local mix",
                "tier": tier,
                "is_fallback": is_fb,
                "notes": "Gewichteter Mix der vier lokalen Other-Proxys (Banken 44,58 %, Utilities 8,64 %, Health Care 40,43 %, Real Estate 6,34 %).",
            }
            row = _base_row(
                cfg_like, h, capped, raw_val, is_capped,
                base_quarter=", ".join(bases) if bases else "",
                history_quarters=min(hist) if hist else np.nan,
                latest_yoy=latest_val,
                trend=trend_val,
                source_title="Other-Broad-Mix (lokal)", source_org="Synthetisch aus lokalen Other-Proxys",
                seasonal_method="weighted_mix", fetched_at=max(str(r.get("fetched_at", "")) for _, r in parts),
                source_key="synthetic:OTHER_BROAD", source_tier=tier, is_fallback=is_fb,
                notes=cfg_like["notes"],
            )
            out.append(row)
    return out


def build_rates(config: pd.DataFrame, raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    for rec in config.to_dict("records"):
        transform = str(rec.get("transform", "")).strip().lower()
        try:
            if transform == "static_geo_bridge":
                rows.extend(_static_geo_bridge_rates(rec))
            elif transform == "us_existing_proxy":
                rows.extend(_us_existing_rates(rec))
            else:
                rows.extend(_forecast_cfg_row(rec, raw))
        except Exception as exc:  # noqa: BLE001
            skipped.append(f"{rec.get('country_iso3')}/{rec.get('bucket')}: {type(exc).__name__}: {exc}")
    if skipped:
        raise RuntimeError("Raten konnten nicht berechnet werden:\n" + "\n".join(skipped))
    rows.extend(_add_other_broad(rows, config))

    out = pd.DataFrame(rows)
    for c in OUT_COLUMNS:
        if c not in out.columns:
            out[c] = np.nan
    out = out[OUT_COLUMNS].copy()
    # Typen und Sortierung
    out["country_iso3"] = out["country_iso3"].astype(str).str.upper().str.strip()
    out["bucket"] = out["bucket"].astype(str).str.upper().str.strip()
    out["horizon_years"] = pd.to_numeric(out["horizon_years"], errors="coerce").astype(int)
    for c in ("growth_pct", "growth_raw_pct", "latest_yoy_pct", "trend_3y_log_cagr_pct"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    for c in ("is_capped", "is_fallback"):
        out[c] = out[c].astype(bool)
    out["history_quarters"] = pd.to_numeric(out["history_quarters"], errors="coerce")
    country_order = {iso: i for i, iso in enumerate(mr.COUNTRY_META)}
    bucket_order = {b: i for i, b in enumerate(mr.BUCKETS)}
    out["_co"] = out["country_iso3"].map(country_order).fillna(99)
    out["_bo"] = out["bucket"].map(bucket_order).fillna(99)
    out = out.sort_values(["_co", "_bo", "horizon_years"]).drop(columns=["_co", "_bo"]).reset_index(drop=True)

    # QA / Validierung
    issues: list[str] = []
    dup = out.duplicated(["country_iso3", "bucket", "horizon_years"], keep=False)
    if dup.any():
        issues.append(f"{int(dup.sum())} doppelte Länder/Bucket/Horizont-Schlüssel")
    bad = ~np.isfinite(out["growth_pct"]) | ~np.isfinite(out["growth_raw_pct"])
    if bad.any():
        issues.append(f"{int(bad.sum())} nicht-endliche Wachstumsraten")
    expected_countries = sorted(config["country_iso3"].astype(str).str.upper().unique())
    expected = {(c, b, h) for c in expected_countries for b in mr.BUCKETS for h in (5, 10)}
    present = set(zip(out["country_iso3"], out["bucket"], out["horizon_years"]))
    missing = sorted(expected - present)
    if missing:
        issues.append(f"{len(missing)} fehlende Länder/Bucket/Horizont-Kombinationen: {missing[:6]}")
    if abs(sum(mr.OTHER_BROAD_WEIGHTS.values()) - 1.0) > 1e-5:
        issues.append("OTHER_BROAD-Gewichte summieren nicht auf 1")
    if issues:
        raise RuntimeError("QA fehlgeschlagen: " + "; ".join(issues))

    # Report
    report = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "method_version": mr.MACRO_METHOD_VERSION,
        "method": "40Q-Pfad: 12Q-Log-Trend (saisonal bereinigt), Decay 0.95/q, 5J/10J-CAGR; Deckel [-10, +15] %; lokale nominale Währung.",
        "config_file": str(CONFIG_CSV.relative_to(ROOT)),
        "raw_file": str(RAW_CSV.relative_to(ROOT)),
        "output_file": str(OUT_CSV.relative_to(ROOT)),
        "n_countries": len(expected_countries),
        "countries": expected_countries,
        "n_buckets": len(mr.BUCKETS),
        "n_rows": int(len(out)),
        "n_rates_ok": int(len(out) - bad.sum()),
        "base_quarters": sorted({part.strip() for x in out["base_quarter"].dropna().unique() for part in str(x).split(",") if part.strip()}),
        "fallback_rows": int(out["is_fallback"].sum()),
        "fallback_examples": out.loc[out["is_fallback"], ["country_iso3", "bucket", "horizon_years", "source_key", "source_tier", "base_quarter"]].drop_duplicates().to_dict("records"),
        "capped_rows": out.loc[out["is_capped"], ["country_iso3", "bucket", "horizon_years", "growth_raw_pct", "growth_pct"]].to_dict("records"),
        "raw_growth_range_pct": {
            "min": float(out["growth_raw_pct"].min()),
            "max": float(out["growth_raw_pct"].max()),
        },
        "country_mix": {
            iso: {
                b: {
                    str(h): float(out.loc[(out["country_iso3"] == iso) & (out["bucket"] == b) & (out["horizon_years"] == h), "growth_pct"].iloc[0])
                    for h in (5, 10)
                }
                for b in mr.BUCKETS
            }
            for iso in expected_countries
        },
    }
    return out, report


def _write_outputs(out: pd.DataFrame, report: dict[str, Any]) -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    # Kompakte Qualitäts-/Übersichtstabelle zusätzlich zum Report
    qa = out[[
        "country_iso3", "country_name", "currency", "bucket", "horizon_years",
        "growth_pct", "growth_raw_pct", "is_capped", "base_quarter", "history_quarters",
        "source_key", "source_tier", "is_fallback",
    ]].copy()
    qa.to_csv(OUT_DIR / "country_proxy_rates.csv", index=False, encoding="utf-8-sig")


def main() -> int:
    global CONFIG_CSV, RAW_CSV, OUT_CSV
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch", action="store_true", help="Fehlende TE-Reihen über Macrodata nachladen und Rohcache aktualisieren")
    ap.add_argument("--refresh", action="store_true", help="Auch vorhandene Macrodata-Reihen neu abrufen (nur mit --fetch)")
    ap.add_argument("--workers", type=int, default=3, help="Parallele TE-Abrufe (nur mit --fetch)")
    ap.add_argument("--macrodata", default=str(DEFAULT_MACRODATA), help="Pfad zum Macrodata-Dashboard")
    ap.add_argument("--config", default=str(CONFIG_CSV))
    ap.add_argument("--raw", default=str(RAW_CSV))
    ap.add_argument("--out", default=str(OUT_CSV))
    args = ap.parse_args()

    CONFIG_CSV = Path(args.config).resolve()
    RAW_CSV = Path(args.raw).resolve()
    OUT_CSV = Path(args.out).resolve()
    config = mr.load_country_proxy_map(CONFIG_CSV)
    macrodata = Path(args.macrodata).expanduser()

    if args.fetch:
        fetch_te_series(config, macrodata, workers=args.workers, refresh=args.refresh)
        raw = import_macrodata_series(config, macrodata)
        RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
        raw.to_csv(RAW_CSV, index=False, encoding="utf-8-sig")
        _log(f"Rohcache geschrieben: {RAW_CSV.relative_to(ROOT)} ({len(raw)} Zeilen)")
    elif RAW_CSV.is_file():
        raw = pd.read_csv(RAW_CSV, encoding="utf-8-sig")
    else:
        # Fallback: einmalig aus lokalem Macrodata-Cache importieren, ohne Netzwerk.
        _log("Projekt-Rohcache fehlt; importiere aus lokalem Macrodata-Cache.")
        raw = import_macrodata_series(config, macrodata)
        RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
        raw.to_csv(RAW_CSV, index=False, encoding="utf-8-sig")

    out, report = build_rates(config, raw)
    _write_outputs(out, report)
    _log(f"Länder-Raten geschrieben: {OUT_CSV.relative_to(ROOT)} ({len(out)} Zeilen, {report['n_countries']} Länder)")
    _log(f"Basisquartale: {', '.join(report['base_quarters'])}; Fallbacks: {report['fallback_rows']}; gedeckelt: {len(report['capped_rows'])}")
    # Kompakte Vorschau
    print("\n5J/10J-CAGR je Land (%, lokal nominal):")
    for iso in report["countries"]:
        vals = []
        for b in ("CONSUMER_PCE", "B2B_TECH", "INDUSTRIALS", "BANKS", "UTILITIES", "HEALTH_CARE", "REAL_ESTATE", "OTHER_BROAD"):
            m5 = out.loc[(out.country_iso3 == iso) & (out.bucket == b) & (out.horizon_years == 5), "growth_pct"]
            m10 = out.loc[(out.country_iso3 == iso) & (out.bucket == b) & (out.horizon_years == 10), "growth_pct"]
            if len(m5) and len(m10):
                vals.append(f"{b[:4]} {m5.iloc[0]:.1f}/{m10.iloc[0]:.1f}")
        _log(f"  {iso}: " + " | ".join(vals))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
