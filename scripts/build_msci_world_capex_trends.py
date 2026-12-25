#!/usr/bin/env python3
"""MSCI World: globale und regionale CapEx-Trends aus Quartalsdaten + Saisonalität.

Baut auf dem bestehenden MSCI-World-Geo-/CapEx-Modul auf, überschreibt aber
keine Baselines. Neue Outputs liegen unter results/msci_world/capex_trends/.

Methodik (Kurzfassung):
- Unternehmen: alle eindeutigen MSCI-World-Firmen aus
  results/msci_world/geo_capex_company_raw.csv (1.211 eindeutige Dateien).
- CapEx je Quartal: Zeile "Capital Expenditures" (Fallback "PP&E Inv.") aus
  CASH_FLOW der *_QUARTER.xlsx; Betrag absolut in Berichtswaehrung (Mio.).
- Frequenz: US-Firmen berichten meist quartalsweise, Europa/UK/Asien haeufig
  halbjaehrlich. Halbjahreswerte werden gleichmaessig auf die beiden
  abgedeckten Kalenderquartale verteilt (als Schaetzung markiert); bei
  quartalsweisen Meldern wird nur das tatsaechliche Berichtsquartal verwendet.
- FX: Umrechnung in USD mit aktuellen Kursen (data/msci_world/msci_fx_rates.csv,
  Stand 19.12.2026), konstant ueber die Zeit. Damit sind Wechselkurs-
  veraenderungen nicht in den Wachstumsraten enthalten; die globale Summe ist
  ein aktuell gewichteter USD-Aggregatproxy.
- Ausreisser: offensichtliche Skalenfehler (Quartal > 5x Jahres-CapEx) und
  lokale Spitzen (>12x bzw. <1/12 des Medians der Nachbarquartale) werden
  entfernt und protokolliert.
- Aggregation: verketteter Matched-Pair-Index (gleiche Firmen in t und t-1,
  Summenverhaeltnis) je Region und global. Das kontrolliert Entry/Exit und
  fehlende Quartale; zusaetzlich Median der Firmen-TTM-YoY als Breite.
- Saisonalitaet: klassische multiplikative Faktoren aus 2x4-zentriertem
  gleitendem Durchschnitt des Index (Mittel der Quoten je Quartal, normiert
  auf Mittel 1); saisonbereinigter Index = Index / Faktor.
- Wachstum: letztes YoY (TTM), QoQ saisonbereinigt annualisiert, log-lineare
  Trend-CAGRs ueber 3/5/10 Jahre, sowie einfache 4-Quartals-Projektion mit
  Saisonfaktoren (3J-Trend als Basis, 5J-Trend als Alternative).

Run:
  python3 scripts/build_msci_world_capex_trends.py
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results/msci_world/geo_capex_company_raw.csv"
FX_CSV = ROOT / "data/msci_world/msci_fx_rates.csv"
OUT_DIR = ROOT / "results/msci_world/capex_trends"
DOC_PATH = ROOT / "docs/msci_world_capex_trends.md"

BLOCKS = [
    "USA", "EUROZONE", "JAPAN", "UK", "CANADA",
    "SWITZERLAND", "CHINA_APAC", "REST_WORLD",
]
SCOPES = ["WORLD"] + BLOCKS
ANALYSIS_START_Q = 2016 * 4  # 2016Q1 (quarter index = year*4 + (month-1)//3)

# Doppelnotierungen / Zweitklassen mit identischer Konzern-CapEx: nur eine Zeile
# zaehlen, sonst wird die Konzern-CapEx doppelt im Weltaggregat gezaehlt.
DEDUPE = {
    "GOOG": "Zweitklasse zu GOOGL (Alphabet)",
    "FOX": "Zweitklasse zu FOXA (Fox)",
    "LISP.SW": "Zweitklasse zu LISN.SW (Lindt & Spruengli)",
    "SCHP.SW": "Zweitklasse zu SCHN.SW (Schindler)",
    "MAERSK-A.CO": "Zweitklasse zu MAERSK-B.CO",
    "ATCO-A.ST": "Zweitklasse zu ATCO-B.ST (Atlas Copco)",
    "EPI-A.ST": "Zweitklasse zu EPI-B.ST (Epiroc)",
    "HEI-A": "Zweitklasse zu HEI (Heico)",
    "RIO.AX": "Doppelnotierung zu RIO.L (Rio Tinto)",
    "HEIO.AS": "Holding-Gesellschaft zu HEIA.AS (Heineken)",
    "MRK.PA": "Alte Doppelnotierung zu MRK (Merck & Co)",
}


def qidx(dt: pd.Timestamp) -> int:
    return int(dt.year) * 4 + (int(dt.month) - 1) // 3


def qlabel(q: int) -> str:
    return f"{q // 4}Q{q % 4 + 1}"


def norm_label(s) -> str:
    s = re.sub(r"[^a-z0-9 ]", " ", str(s).lower())
    return re.sub(r"\s+", " ", s).strip()


def parse_quarter_file(path: Path):
    """Liest CapEx-(Quartals-)Werte aus CASH_FLOW. Bevorzugt 'Capital Expenditures'."""
    if not path.exists():
        return None, None
    cf = pd.read_excel(path, sheet_name="CASH_FLOW", header=None, engine="openpyxl")
    row = None
    used = None
    for want in ("capital expenditures",):
        for i in range(1, len(cf)):
            if norm_label(cf.iat[i, 0]) == want:
                row, used = i, str(cf.iat[i, 0])
                break
        if row is not None:
            break
    if row is None:
        for want in ("pp e inv", "p p e inv", "purchases of property"):
            for i in range(1, len(cf)):
                if norm_label(cf.iat[i, 0]) == want:
                    row, used = i, str(cf.iat[i, 0])
                    break
            if row is not None:
                break
    if row is None:
        return None, None

    hdr = [str(x).strip() for x in cf.iloc[0].tolist()]
    by_date = {}
    for j in range(1, cf.shape[1]):
        dt = pd.to_datetime(hdr[j], errors="coerce")
        if pd.isna(dt):
            continue
        try:
            v = float(cf.iat[row, j])
        except (TypeError, ValueError):
            continue
        if np.isfinite(v) and abs(v) > 0:
            by_date[dt] = abs(v)
    recs = sorted(by_date.items())
    return recs, used


def classify_frequency(recs) -> str:
    dates = [d for d, _ in recs]
    if len(dates) <= 1:
        return "single"
    last_ord = dates[-1].toordinal()
    recent = [d for d in dates if d.toordinal() >= last_ord - 1460]
    use = recent if len(recent) >= 3 else dates
    gaps = np.diff([d.toordinal() for d in use])
    gaps = gaps[(gaps > 30) & (gaps <= 420)]
    if len(gaps) == 0:
        return "sparse"
    med = float(np.median(gaps))
    if med <= 130:
        return "quarterly"
    if med <= 260:
        return "semiannual"
    if med <= 420:
        return "annual"
    return "sparse"


def allocate_quarters(recs, freq: str):
    """Ordnet Berichtswerte Kalenderquartalen zu; Halbjahre werden 50/50 geteilt."""
    alloc = {}
    est = {}
    prev_q = None
    for dt, v in recs:
        q = qidx(dt)
        if prev_q is None:
            n = {"quarterly": 1, "semiannual": 2, "annual": 4}.get(freq, 1)
        else:
            gapq = q - prev_q
            if gapq <= 0:
                gapq = 1
            if freq == "quarterly":
                n = 1
            elif freq == "semiannual":
                n = gapq if gapq <= 2 else 1
            elif freq == "annual":
                n = gapq if gapq <= 4 else 1
            else:
                n = 1
        span = list(range(q - n + 1, q + 1))
        part = v / len(span)
        for qq in span:
            if qq in alloc:
                alloc[qq] += part
            else:
                alloc[qq] = part
            est[qq] = est.get(qq, False) or (len(span) > 1)
        prev_q = q
    return alloc, est


def flag_outliers(group: pd.DataFrame) -> pd.Series:
    vals = group["capex_local"].to_numpy(dtype=float)
    flags = np.zeros(len(vals), dtype=bool)
    for i in range(len(vals)):
        neigh = np.concatenate([vals[max(0, i - 2):i], vals[i + 1:i + 3]])
        if len(neigh) >= 2:
            med = float(np.median(neigh))
            if med > 0:
                ratio = vals[i] / med
                if ratio > 12.0 or ratio < 1.0 / 12.0:
                    flags[i] = True
    return pd.Series(flags, index=group.index)


def chain_index(panel: pd.DataFrame, start_q: int, end_q: int):
    """Verketteter Matched-Pair-Index (Basis 100 am ersten Quartal)."""
    qmap = {
        int(q): g.set_index("symbol")["capex_usd_m"].astype(float)
        for q, g in panel.groupby("quarter")
    }
    quarters = list(range(start_q, end_q + 1))
    idx = {}
    rows = []
    level = 100.0
    prev_cur = None
    for q in quarters:
        cur = qmap.get(q, pd.Series(dtype=float))
        if prev_cur is None:
            level = 100.0
            ratio = np.nan
            n_matched = 0
            matched_prev = np.nan
        else:
            common = cur.index.intersection(prev_cur.index)
            if len(common) >= 3:
                denom = float(prev_cur.loc[common].sum())
                if denom > 0:
                    ratio = float(cur.loc[common].sum()) / denom
                    n_matched = int(len(common))
                    matched_prev = denom
                    level *= ratio
                else:
                    ratio = 1.0
                    n_matched = int(len(common))
                    matched_prev = np.nan
            else:
                ratio = 1.0
                n_matched = int(len(common))
                matched_prev = np.nan
        idx[q] = level
        rows.append({
            "quarter": q,
            "quarter_label": qlabel(q),
            "raw_index": level,
            "matched_ratio": ratio,
            "n_matched": n_matched,
            "n_firms": int(len(cur)),
            "capex_sum_usd_m": float(cur.sum()) if len(cur) else np.nan,
            "matched_prev_capex_usd_m": matched_prev,
        })
        prev_cur = cur if len(cur) else pd.Series(dtype=float)
    return pd.DataFrame(rows).set_index("quarter")


def seasonal_factors(index_series: pd.Series):
    """Multiplikative Saisonfaktoren aus 2x4-CMA; Mittel der vier Faktoren = 1."""
    s = index_series.astype(float)
    cma = (
        0.5 * s.shift(2) + s.shift(1) + s + s.shift(-1) + 0.5 * s.shift(-2)
    ) / 4.0
    ratio = (s / cma).replace([np.inf, -np.inf], np.nan).dropna()
    qnums = pd.Series((ratio.index % 4) + 1, index=ratio.index)
    fac = ratio.groupby(qnums).mean().reindex([1, 2, 3, 4])
    counts = ratio.groupby(qnums).count().reindex([1, 2, 3, 4]).fillna(0).astype(int)
    if fac.isna().any() or fac.min() <= 0:
        return pd.Series(1.0, index=[1, 2, 3, 4]), counts
    fac = fac / fac.mean()
    return fac, counts


def log_trend(series: pd.Series, nq: int):
    y = series.iloc[-nq:].astype(float)
    if len(y) < nq or (y <= 0).any():
        return np.nan, np.nan, np.nan
    x = np.arange(len(y), dtype=float)
    ly = np.log(y.to_numpy())
    slope, intercept = np.polyfit(x, ly, 1)
    fitted = intercept + slope * x
    ss_res = float(np.sum((ly - fitted) ** 2))
    ss_tot = float(np.sum((ly - ly.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    cagr = float(np.exp(slope * 4.0) - 1.0)
    return cagr, float(slope), r2


def firm_breadth(panel: pd.DataFrame, end_q: int):
    """Median Firmen-TTM-YoY und Anteil positiver Firmen (nur vollstaendige 8Q)."""
    need = list(range(end_q - 7, end_q + 1))
    sub = panel[panel.quarter.isin(need)]
    piv = sub.pivot_table(index="symbol", columns="quarter", values="capex_usd_m", aggfunc="sum")
    cols = [q for q in need if q in piv.columns]
    if len(cols) < 8:
        return np.nan, np.nan, 0
    latest = piv[cols[-4:]].sum(axis=1, min_count=4)
    prior = piv[cols[:-4]].sum(axis=1, min_count=4)
    valid = (piv[cols[-4:]].notna().all(axis=1) & piv[cols[:-4]].notna().all(axis=1)
             & (prior > 0) & (latest > 0))
    if not valid.any():
        return np.nan, np.nan, 0
    yoy = latest[valid] / prior[valid] - 1.0
    return float(yoy.median()), float((yoy > 0).mean()), int(valid.sum())


def fmt_pct(x, digits=1):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.{digits}f}".replace(".", ",")


def fmt_num(x, digits=1):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(RAW)
    raw_unique = raw.drop_duplicates("file", keep="first").copy()
    fx = pd.read_csv(FX_CSV, encoding="utf-8-sig")
    fx_map = dict(zip(fx["currency"].astype(str).str.upper(), fx["usd_per_unit"].astype(float)))

    meta_rows = []
    long_rows = []
    label_counts = {}
    for k, r in raw_unique.iterrows():
        sym = str(r["symbol"])
        row = {
            "symbol": sym,
            "xls_ticker": r.get("xls_ticker"),
            "name": r.get("name"),
            "country_iso3": r.get("country_iso3"),
            "block": r.get("block"),
            "is_sp500": r.get("is_sp500"),
            "reporting_ccy": str(r.get("reporting_ccy", "")).upper() or None,
            "file_quarter": str(r.get("file", "")).replace("_ANNUAL.xlsx", "_QUARTER.xlsx"),
            "annual_status": r.get("status"),
            "annual_latest_fy": r.get("latest_fy"),
            "annual_capex_latest": r.get("capex_latest"),
            "annual_capex_cagr_5y_usd": r.get("capex_cagr_5y_usd"),
            "annual_capex_cagr_10y_usd": r.get("capex_cagr_10y_usd"),
            "included": False,
            "status": None,
            "exclusion_reason": None,
            "label_used": None,
            "freq": None,
            "median_gap_days": None,
            "n_reports": 0,
            "first_report": None,
            "last_report": None,
            "n_quarters_alloc": 0,
            "estimated_quarter_share": np.nan,
            "fx_usd_per_unit": fx_map.get(str(r.get("reporting_ccy", "")).upper()),
        }
        if sym in DEDUPE:
            row["status"] = "duplicate_excluded"
            row["exclusion_reason"] = DEDUPE[sym]
            meta_rows.append(row)
            continue
        qpath = ROOT / row["file_quarter"]
        recs, label = parse_quarter_file(qpath)
        if recs is None and label is None and not qpath.exists():
            row["status"] = "missing_quarter_file"
            meta_rows.append(row)
            continue
        if not recs:
            row["status"] = "empty_or_no_positive_capex"
            row["exclusion_reason"] = "keine positiven Quartals-CapEx-Werte"
            meta_rows.append(row)
            continue
        label_counts[str(label)] = label_counts.get(str(label), 0) + 1
        freq = classify_frequency(recs)
        alloc, est = allocate_quarters(recs, freq)
        dates = [d for d, _ in recs]
        gaps = np.diff([d.toordinal() for d in dates])
        ccy = str(r.get("reporting_ccy", "USD")).upper()
        row.update({
            "included": True,
            "status": "OK",
            "label_used": label,
            "freq": freq,
            "median_gap_days": float(np.median(gaps)) if len(gaps) else np.nan,
            "n_reports": len(recs),
            "first_report": dates[0].date().isoformat(),
            "last_report": dates[-1].date().isoformat(),
            "n_quarters_alloc": len(alloc),
            "estimated_quarter_share": float(np.mean(list(est.values()))) if est else np.nan,
        })
        meta_rows.append(row)
        for q, v in sorted(alloc.items()):
            long_rows.append({
                "symbol": sym,
                "block": r.get("block"),
                "reporting_ccy": ccy,
                "quarter": int(q),
                "capex_local": float(v),
                "is_estimated": bool(est.get(q, False)),
                "annual_capex_latest": r.get("capex_latest"),
                "annual_latest_fy": r.get("latest_fy"),
            })
        if (k + 1) % 200 == 0:
            print(f"read {k + 1}/{len(raw_unique)} ({time.time() - t0:.1f}s)", flush=True)

    meta = pd.DataFrame(meta_rows)
    qdf = pd.DataFrame(long_rows)
    print(
        f"read done: {len(meta)} unique companies, status={meta['status'].value_counts().to_dict()}, "
        f"freq={meta[meta.included]['freq'].value_counts().to_dict()}, labels={label_counts}, "
        f"elapsed={time.time() - t0:.1f}s",
        flush=True,
    )

    # --- Outlier-Filter (protokolliert) ------------------------------------
    qdf = qdf.sort_values(["symbol", "quarter"]).reset_index(drop=True)
    qdf["outlier_annual_scale"] = False
    qdf["outlier_local_spike"] = False
    ann_ok = (
        pd.to_numeric(qdf["annual_latest_fy"], errors="coerce").fillna(0) >= 2022
    ) & (pd.to_numeric(qdf["annual_capex_latest"], errors="coerce").fillna(0) > 0)
    ann_ref = pd.to_numeric(qdf["annual_capex_latest"], errors="coerce")
    qdf.loc[ann_ok, "outlier_annual_scale"] = (
        qdf.loc[ann_ok, "capex_local"] > 5.0 * ann_ref[ann_ok]
    )
    local_flags = qdf.groupby("symbol", group_keys=False).apply(flag_outliers, include_groups=False)
    qdf["outlier_local_spike"] = local_flags.reindex(qdf.index).fillna(False).astype(bool)
    qdf["is_outlier"] = qdf["outlier_annual_scale"] | qdf["outlier_local_spike"]
    outliers = qdf[qdf["is_outlier"]].copy()
    outliers.to_csv(OUT_DIR / "capex_outliers_removed.csv", index=False, encoding="utf-8-sig")
    qdf_clean = qdf[~qdf["is_outlier"]].copy()

    ccy_to_usd = meta.set_index("symbol")["fx_usd_per_unit"].to_dict()
    qdf_clean["fx_usd_per_unit"] = qdf_clean["symbol"].map(ccy_to_usd).astype(float)
    missing_fx = qdf_clean[qdf_clean["fx_usd_per_unit"].isna()]["reporting_ccy"].unique().tolist()
    if missing_fx:
        print("WARN missing FX, using 1.0:", missing_fx)
    qdf_clean["fx_usd_per_unit"] = qdf_clean["fx_usd_per_unit"].fillna(1.0)
    qdf_clean["capex_usd_m"] = qdf_clean["capex_local"] * qdf_clean["fx_usd_per_unit"]
    qdf_clean.to_csv(OUT_DIR / "capex_company_quarterly.csv", index=False, encoding="utf-8-sig")
    meta.to_csv(OUT_DIR / "capex_company_meta.csv", index=False, encoding="utf-8-sig")

    # --- Letztes vollstaendig abgedecktes Quartal bestimmen ----------------
    qcounts = qdf_clean.groupby("quarter")["symbol"].nunique()
    bcounts = qdf_clean.groupby(["block", "quarter"])["symbol"].nunique()
    all_q = sorted(qcounts.index)
    latest_complete = all_q[-1]
    excluded_partial = []
    for q in reversed(all_q):
        if q < ANALYSIS_START_Q + 8:
            break
        prev_qs = [qq for qq in all_q if q - 8 <= qq < q]
        if not prev_qs:
            continue
        base = max(qcounts.get(qq, 0) for qq in prev_qs)
        ok_global = base > 0 and qcounts.get(q, 0) >= 0.90 * base
        ok_blocks = True
        for b in BLOCKS:
            bbase = max(float(bcounts.get((b, qq), 0)) for qq in prev_qs)
            bcur = float(bcounts.get((b, q), 0))
            if bbase > 0 and bcur < 0.80 * bbase:
                ok_blocks = False
                break
        if ok_global and ok_blocks:
            latest_complete = q
            break
        excluded_partial.append(q)
    excluded_partial = sorted([q for q in excluded_partial if q > latest_complete])
    print(
        f"latest complete quarter={qlabel(latest_complete)} "
        f"(partial excluded={[qlabel(q) for q in excluded_partial]})",
        flush=True,
    )

    panel = qdf_clean[qdf_clean["quarter"] <= latest_complete].copy()
    meta_inc = meta[meta["included"]].copy()
    freq_map = meta_inc.set_index("symbol")["freq"].to_dict()
    panel["freq"] = panel["symbol"].map(freq_map)

    # --- Regionale / globale Zeitreihen + Saison + Trend + Prognose --------
    summary_rows = []
    quarterly_rows = []
    seasonality_rows = []
    forecast_rows = []
    world_ttm_usd_bn = np.nan
    world_res = None

    for scope in SCOPES:
        sub = panel if scope == "WORLD" else panel[panel["block"] == scope]
        if sub.empty:
            continue
        first_by_q = sub.groupby("quarter")["symbol"].nunique()
        start_q = ANALYSIS_START_Q
        for q in range(ANALYSIS_START_Q, latest_complete + 1):
            if first_by_q.get(q, 0) >= 3:
                start_q = q
                break
        idx_df = chain_index(sub, start_q, latest_complete)
        raw_idx = idx_df["raw_index"].astype(float)
        fac, fac_counts = seasonal_factors(raw_idx)
        qnum = pd.Series((raw_idx.index % 4) + 1, index=raw_idx.index)
        sa_idx = raw_idx / qnum.map(fac).astype(float)

        for q in raw_idx.index:
            qn = (q % 4) + 1
            quarterly_rows.append({
                "scope": scope,
                "quarter": int(q),
                "quarter_label": qlabel(q),
                "raw_index": float(raw_idx.loc[q]),
                "sa_index": float(sa_idx.loc[q]),
                "seasonal_factor": float(fac.loc[qn]),
                "n_firms": int(idx_df.loc[q, "n_firms"]),
                "n_matched": int(idx_df.loc[q, "n_matched"]),
                "matched_ratio": idx_df.loc[q, "matched_ratio"],
                "capex_sum_usd_m": idx_df.loc[q, "capex_sum_usd_m"],
            })

        for qn in [1, 2, 3, 4]:
            seasonality_rows.append({
                "scope": scope,
                "quarter_in_year": f"Q{qn}",
                "seasonal_factor": float(fac.loc[qn]),
                "seasonal_pct_deviation": float((fac.loc[qn] - 1.0) * 100.0),
                "n_years": int(fac_counts.loc[qn]),
            })

        last4 = raw_idx.iloc[-4:]
        prior4 = raw_idx.iloc[-8:-4]
        latest_ttm_idx = float(last4.sum())
        prior_ttm_idx = float(prior4.sum())
        yoy_ttm = latest_ttm_idx / prior_ttm_idx - 1.0 if prior_ttm_idx > 0 else np.nan
        yoy_latest_q = float(raw_idx.iloc[-1] / raw_idx.iloc[-5] - 1.0) if len(raw_idx) >= 5 else np.nan
        qoq_sa_ann = float((sa_idx.iloc[-1] / sa_idx.iloc[-2]) ** 4 - 1.0) if len(sa_idx) >= 2 else np.nan
        trend3, slope3, r2_3 = log_trend(sa_idx, 12)
        trend5, slope5, r2_5 = log_trend(sa_idx, 20)
        trend10, slope10, r2_10 = log_trend(sa_idx, 40)

        last_q_rows = sub[sub["quarter"] == latest_complete]
        n_firms_latest = int(last_q_rows["symbol"].nunique())
        firms_scope = meta_inc[meta_inc["block"] == scope] if scope != "WORLD" else meta_inc
        n_firms_total = int(firms_scope["symbol"].nunique())
        share_q_firms = float((firms_scope["freq"] == "quarterly").mean() * 100.0) if len(firms_scope) else np.nan
        latest_panel_scope = sub[sub["quarter"].isin(last4.index)]
        ttm_by_firm = latest_panel_scope.groupby("symbol")["capex_usd_m"].sum()
        latest_ttm_usd_m = float(ttm_by_firm.sum())
        latest_ttm_usd_bn = latest_ttm_usd_m / 1000.0
        q_freq_syms = set(meta_inc.loc[meta_inc["freq"] == "quarterly", "symbol"])
        share_q_capex = (
            float(ttm_by_firm[ttm_by_firm.index.isin(q_freq_syms)].sum() / latest_ttm_usd_m * 100.0)
            if latest_ttm_usd_m > 0 else np.nan
        )

        med_yoy, breadth, n_ttm = firm_breadth(sub, latest_complete)

        # 4-Quartals-Projektion (Basis: 3J-Trend; 5J-Variante zusaetzlich)
        scale_usd_per_idx = latest_ttm_usd_m / latest_ttm_idx if latest_ttm_idx > 0 else np.nan
        sa_last = float(sa_idx.iloc[-1])
        forecast_defs = [("3y", slope3), ("5y", slope5)]
        proj_summary = {}
        for label, slope in forecast_defs:
            if not np.isfinite(slope):
                proj_summary[label] = (np.nan, np.nan, np.nan, np.nan)
                continue
            f_sum = 0.0
            f_usd_sum = 0.0
            next_q_yoy = np.nan
            for k in range(1, 5):
                q_target = latest_complete + k
                qn = (q_target % 4) + 1
                sa_f = sa_last * float(np.exp(slope * k))
                raw_f = sa_f * float(fac.loc[qn])
                prev_y = raw_idx.get(q_target - 4, np.nan)
                yoy_q = raw_f / prev_y - 1.0 if np.isfinite(prev_y) and prev_y > 0 else np.nan
                if k == 1:
                    next_q_yoy = yoy_q
                f_sum += raw_f
                f_usd_sum += raw_f * scale_usd_per_idx if np.isfinite(scale_usd_per_idx) else np.nan
                forecast_rows.append({
                    "scope": scope,
                    "basis": f"{label}_trend",
                    "target_quarter": q_target,
                    "target_quarter_label": qlabel(q_target),
                    "forecast_raw_index": raw_f,
                    "forecast_sa_index": sa_f,
                    "seasonal_factor": float(fac.loc[qn]),
                    "forecast_yoy_pct": yoy_q * 100.0 if np.isfinite(yoy_q) else np.nan,
                    "forecast_capex_usd_bn": raw_f * scale_usd_per_idx / 1000.0 if np.isfinite(scale_usd_per_idx) else np.nan,
                })
            proj_4q_yoy = f_sum / latest_ttm_idx - 1.0 if latest_ttm_idx > 0 else np.nan
            proj_summary[label] = (
                proj_4q_yoy,
                next_q_yoy,
                f_usd_sum / 1000.0 if np.isfinite(scale_usd_per_idx) else np.nan,
                np.nan,
            )

        summary_rows.append({
            "scope": scope,
            "n_firms_total": n_firms_total,
            "n_firms_latest_q": n_firms_latest,
            "share_quarterly_firms_pct": share_q_firms,
            "share_quarterly_capex_pct": share_q_capex,
            "analysis_start": qlabel(start_q),
            "latest_complete_quarter": qlabel(latest_complete),
            "latest_ttm_capex_usd_bn": latest_ttm_usd_bn,
            "latest_ttm_share_pct": np.nan,
            "yoy_ttm_pct": yoy_ttm * 100.0 if np.isfinite(yoy_ttm) else np.nan,
            "yoy_latest_q_pct": yoy_latest_q * 100.0 if np.isfinite(yoy_latest_q) else np.nan,
            "qoq_sa_ann_pct": qoq_sa_ann * 100.0 if np.isfinite(qoq_sa_ann) else np.nan,
            "trend_3y_cagr_pct": trend3 * 100.0 if np.isfinite(trend3) else np.nan,
            "trend_5y_cagr_pct": trend5 * 100.0 if np.isfinite(trend5) else np.nan,
            "trend_10y_cagr_pct": trend10 * 100.0 if np.isfinite(trend10) else np.nan,
            "trend_3y_r2": r2_3,
            "trend_5y_r2": r2_5,
            "median_firm_ttm_yoy_pct": med_yoy * 100.0 if np.isfinite(med_yoy) else np.nan,
            "breadth_positive_pct": breadth * 100.0 if np.isfinite(breadth) else np.nan,
            "n_firms_ttm": n_ttm,
            "seasonal_factor_q1": float(fac.loc[1]),
            "seasonal_factor_q2": float(fac.loc[2]),
            "seasonal_factor_q3": float(fac.loc[3]),
            "seasonal_factor_q4": float(fac.loc[4]),
            "seasonal_pct_q1": float((fac.loc[1] - 1.0) * 100.0),
            "seasonal_pct_q2": float((fac.loc[2] - 1.0) * 100.0),
            "seasonal_pct_q3": float((fac.loc[3] - 1.0) * 100.0),
            "seasonal_pct_q4": float((fac.loc[4] - 1.0) * 100.0),
            "proj_next_4q_yoy_pct": proj_summary.get("3y", (np.nan,))[0] * 100.0 if np.isfinite(proj_summary.get("3y", (np.nan,))[0]) else np.nan,
            "proj_next_4q_yoy_5y_pct": proj_summary.get("5y", (np.nan,))[0] * 100.0 if np.isfinite(proj_summary.get("5y", (np.nan,))[0]) else np.nan,
            "proj_next_q_yoy_pct": proj_summary.get("3y", (np.nan, np.nan))[1] * 100.0 if np.isfinite(proj_summary.get("3y", (np.nan, np.nan))[1]) else np.nan,
            "proj_next_4q_capex_usd_bn": proj_summary.get("3y", (np.nan, np.nan, np.nan))[2],
        })
        if scope == "WORLD":
            world_ttm_usd_bn = latest_ttm_usd_bn
            world_res = {
                "start_q": start_q,
                "raw_idx": raw_idx,
                "sa_idx": sa_idx,
                "fac": fac,
                "trend": (trend3, trend5, trend10),
            }

    summary = pd.DataFrame(summary_rows)
    if np.isfinite(world_ttm_usd_bn) and world_ttm_usd_bn > 0:
        summary["latest_ttm_share_pct"] = summary["latest_ttm_capex_usd_bn"] / world_ttm_usd_bn * 100.0

    # --- Robuster Abstimmung: Saisonfaktoren nur aus echten Quartalsmeldern --
    q_only_meta = set(meta_inc.loc[meta_inc["freq"] == "quarterly", "symbol"])
    q_only_panel = panel[panel["symbol"].isin(q_only_meta)]
    q_only_fac = {}
    if not q_only_panel.empty and world_res is not None:
        q_only_idx = chain_index(q_only_panel, world_res["start_q"], latest_complete)["raw_index"].astype(float)
        qf, _ = seasonal_factors(q_only_idx)
        q_only_fac = {f"Q{i}": float(qf.loc[i]) for i in [1, 2, 3, 4]}

    summary.to_csv(OUT_DIR / "capex_trends_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(quarterly_rows).to_csv(OUT_DIR / "capex_trends_quarterly.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(seasonality_rows).to_csv(OUT_DIR / "capex_trends_seasonality.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(forecast_rows).to_csv(OUT_DIR / "capex_trends_forecast.csv", index=False, encoding="utf-8-sig")

    report = {
        "generated_date": pd.Timestamp.today().strftime("%Y-%m-%d"),
        "source": "results/msci_world/geo_capex_company_raw.csv + *_QUARTER.xlsx (CASH_FLOW)",
        "method": {
            "capex_row": "Capital Expenditures (Fallback PP&E Inv.)",
            "frequency": "quartalsweise direkt; halbjaehrliche Werte 50/50 auf zwei Kalenderquartale, Jahreswerte auf vier Quartale verteilt; Einzelwerte nur im Berichtsquartal",
            "fx": "konstante aktuelle FX-Kurse (msci_fx_rates.csv, 19.12.2026); keine historische FX-Zeitreihe",
            "aggregation": "verketteter Matched-Pair-Index (gleiche Firmen t vs t-1), Basis 100 am Analyse Start",
            "seasonality": "multiplikative 2x4-CMA-Faktoren, Mittel der vier Faktoren = 1",
            "trend": "OLS log(SA-Index) ueber 12/20/40 Quartale, annualisiert",
            "forecast": "4 Quartale ab latest_complete + 1; SA-Trend 3J (Basis) bzw. 5J (Alternative), Saisonfaktoren multipliziert",
        },
        "data_quality": {
            "raw_rows": int(len(raw)),
            "unique_company_files": int(len(raw_unique)),
            "status_counts": {str(k): int(v) for k, v in meta["status"].value_counts().items()},
            "included_companies": int(meta["included"].sum()),
            "frequency_counts_included": {str(k): int(v) for k, v in meta_inc["freq"].value_counts().items()},
            "label_counts": {str(k): int(v) for k, v in label_counts.items()},
            "outliers_removed": int(len(outliers)),
            "outliers_removed_annual_scale": int(outliers["outlier_annual_scale"].sum()),
            "outliers_removed_local_spike": int(outliers["outlier_local_spike"].sum()),
            "outlier_symbols": sorted(outliers["symbol"].unique().tolist()),
            "outlier_examples": outliers.sort_values("capex_local", ascending=False)["symbol"].drop_duplicates().head(8).tolist(),
            "dual_listing_excluded": DEDUPE,
        },
        "quarters": {
            "analysis_start": qlabel(ANALYSIS_START_Q),
            "latest_complete": qlabel(latest_complete),
            "partial_quarters_excluded": [qlabel(q) for q in excluded_partial],
        },
        "world_seasonality_quarterly_only": q_only_fac,
        "caveats": [
            "Keine historische FX-Zeitreihe vorhanden: Wachstum ist in lokaler Währung bzw. mit konstantem aktuellem FX gemessen; die globale USD-Summe ist ein aktuell gewichteter Proxy.",
            "Halbjahresberichter werden gleichmäßig auf zwei Quartale verteilt; dadurch ist die Intra-Halbjahres-Saisonalität geglättet, besonders in Europa/UK/Schweiz/Asien. Bei den wenigen Jahresberichtern wird auf vier Quartale verteilt.",
            "MSCI-World-Universum ist die aktuelle Zusammensetzung (Survivorship-Bias); Entry/Exit wird über den Matched-Pair-Index kontrolliert, nicht historisch rekonstruiert.",
            "Die 4Q-Projektion ist eine einfache Trend-/Saison-Extrapolation, keine Prognose und keine Anlageberatung.",
            "Letztes Quartal ist 2026Q2; 2026Q3 ist nur teilweise gemeldet (viele Halbjahresberichter fehlen noch) und wird ausgeschlossen.",
        ],
    }
    (OUT_DIR / "capex_trends_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # --- Markdown-Doku aus den Ergebnissen erzeugen -------------------------
    lines = []
    lines.append("# MSCI World: Globale und regionale CapEx-Trends mit Saisonalität")
    lines.append("")
    lines.append(f"**Stand:** {report['generated_date']}  ")
    lines.append("**Skript:** `scripts/build_msci_world_capex_trends.py`  ")
    lines.append(f"**Outputs:** `results/msci_world/capex_trends/`  ")
    lines.append(f"**Letztes vollständig abgedecktes Quartal:** {qlabel(latest_complete)} "
                 f"(2026Q3 ist nur teilweise gemeldet und wird ausgeschlossen)")
    lines.append("")
    lines.append("## Ergebnis in Kürze")
    lines.append("")
    world_row = summary[summary["scope"] == "WORLD"].iloc[0]
    lines.append(
        f"- **Globales CapEx-TTM:** {fmt_num(world_row['latest_ttm_capex_usd_bn'])} Mrd. USD "
        f"(letzte 4 Quartale, konstante FX) – YoY **{fmt_pct(world_row['yoy_ttm_pct'])} %**."
    )
    lines.append(
        f"- **Trend:** 3J **{fmt_pct(world_row['trend_3y_cagr_pct'])} %**, "
        f"5J **{fmt_pct(world_row['trend_5y_cagr_pct'])} %**, "
        f"10J **{fmt_pct(world_row['trend_10y_cagr_pct'])} %** p.a. (log-linear, saisonbereinigt)."
    )
    lines.append(
        f"- **Saisonalität global:** Q1 {fmt_pct(world_row['seasonal_pct_q1'])} %, "
        f"Q2 {fmt_pct(world_row['seasonal_pct_q2'])} %, Q3 {fmt_pct(world_row['seasonal_pct_q3'])} %, "
        f"Q4 {fmt_pct(world_row['seasonal_pct_q4'])} % (Abweichung vom Jahresmittel)."
    )
    lines.append(
        f"- **Einfache 4Q-Projektion:** nächste 4 Quartale **{fmt_pct(world_row['proj_next_4q_yoy_pct'])} %** "
        f"(3J-Trend; 5J-Variante {fmt_pct(world_row['proj_next_4q_yoy_5y_pct'])} %), "
        f"entspricht ca. {fmt_num(world_row['proj_next_4q_capex_usd_bn'])} Mrd. USD."
    )
    lines.append("")
    lines.append("## Globale und regionale Ergebnisse")
    lines.append("")
    lines.append("| Region | Firmen (Q-Anteil Firmen/CapEx) | letzte 4Q Mrd. USD | YoY TTM | Trend 3J | Trend 5J | Trend 10J | Median-Firma YoY | positive Breite |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in summary.iterrows():
        lines.append(
            f"| {r['scope']} | {int(r['n_firms_latest_q'])} ({fmt_pct(r['share_quarterly_firms_pct'])} / {fmt_pct(r['share_quarterly_capex_pct'])} %) | "
            f"{fmt_num(r['latest_ttm_capex_usd_bn'])} | {fmt_pct(r['yoy_ttm_pct'])} % | "
            f"{fmt_pct(r['trend_3y_cagr_pct'])} % | {fmt_pct(r['trend_5y_cagr_pct'])} % | "
            f"{fmt_pct(r['trend_10y_cagr_pct'])} % | {fmt_pct(r['median_firm_ttm_yoy_pct'])} % | "
            f"{fmt_pct(r['breadth_positive_pct'])} % |"
        )
    lines.append("")
    lines.append("`Q-Anteil` = Anteil quartalsweiser Berichterstattung an Firmen bzw. an der TTM-CapEx-Summe der Region; "
                 "bei den übrigen Firmen werden Halbjahreswerte gleichmäßig auf zwei Quartale verteilt (die wenigen "
                 "Jahreswerte auf vier Quartale). "
                 "`YoY TTM` = letzte 4 Quartale vs. vorherige 4 Quartale auf dem verketteten Index. "
                 "`Median-Firma YoY` und `positive Breite` = gleichgewichtete Firmen-TTM-Veränderung "
                 "(nur Firmen mit vollständigen 8 Quartalen).")
    lines.append("")
    lines.append("## Saisonfaktoren (Abweichung vom Jahresmittel, %)")
    lines.append("")
    lines.append("| Region | Q1 | Q2 | Q3 | Q4 |")
    lines.append("|---|---:|---:|---:|---:|")
    for _, r in summary.iterrows():
        lines.append(
            f"| {r['scope']} | {fmt_pct(r['seasonal_pct_q1'])} | {fmt_pct(r['seasonal_pct_q2'])} | "
            f"{fmt_pct(r['seasonal_pct_q3'])} | {fmt_pct(r['seasonal_pct_q4'])} |"
        )
    lines.append("")
    lines.append("## 4-Quartals-Projektion (einfache Trend-/Saison-Extrapolation)")
    lines.append("")
    lines.append("| Region | nächste 4Q YoY (3J-Trend) | nächste 4Q YoY (5J-Trend) | nächstes Q YoY | nächste 4Q Mrd. USD |")
    lines.append("|---|---:|---:|---:|---:|")
    for _, r in summary.iterrows():
        lines.append(
            f"| {r['scope']} | {fmt_pct(r['proj_next_4q_yoy_pct'])} % | "
            f"{fmt_pct(r['proj_next_4q_yoy_5y_pct'])} % | {fmt_pct(r['proj_next_q_yoy_pct'])} % | "
            f"{fmt_num(r['proj_next_4q_capex_usd_bn'])} |"
        )
    lines.append("")
    lines.append("## Methodik und Datenqualität")
    lines.append("")
    dq = report["data_quality"]
    lines.append(f"- **Universum:** {dq['raw_rows']} Zeilen in `geo_capex_company_raw.csv`, "
                 f"{dq['unique_company_files']} eindeutige Firmen-/Dateizuordnungen. "
                 f"{dq['status_counts'].get('OK', 0)} mit positiven Quartals-CapEx-Werten, "
                 f"{dq['status_counts'].get('empty_or_no_positive_capex', 0)} ohne positive CapEx "
                 f"(v. a. Finanzwerte), {len(DEDUPE)} Doppelnotierungen/Zweitklassen entfernt.")
    lines.append(f"- **Frequenz:** {dq['frequency_counts_included'].get('quarterly', 0)} quartalsweise, "
                 f"{dq['frequency_counts_included'].get('semiannual', 0)} halbjährlich, "
                 f"{dq['frequency_counts_included'].get('annual', 0)} jährlich, "
                 f"{dq['frequency_counts_included'].get('single', 0) + dq['frequency_counts_included'].get('sparse', 0)} einzeln/spärlich.")
    lines.append(f"- **CapEx-Zeile:** aus `CASH_FLOW` der `*_QUARTER.xlsx`, primär `Capital Expenditures` "
                 f"(Fallback `PP&E Inv.`; verwendet: {dq['label_counts']})."
                 )
    lines.append("- **Ausreißer:** offensichtliche Skalenfehler (> 5x Jahres-CapEx) und lokale Spitzen "
                 f"(> 12x bzw. < 1/12 des Medians der Nachbarquartale) entfernt: {dq['outliers_removed']} "
                 f"Firmen-Quartale, protokolliert in `capex_outliers_removed.csv`. "
                 f"Größte Beispiele: {', '.join(dq['outlier_examples'])}.")
    lines.append("- **FX:** Umrechnung in USD mit aktuellen Kursen (19.12.2026), konstant über die Zeit. "
                 "Es liegt keine historische FX-Zeitreihe im Projekt; Wechselkurseffekte sind daher nicht "
                 "enthalten. Die globale USD-Summe ist ein aktuell gewichteter Aggregatproxy.")
    lines.append("- **Aggregation:** verketteter Matched-Pair-Index je Region/global (Summenverhältnis der "
                 "Firmen, die in t und t-1 vorhanden sind). Das kontrolliert Firmen-Entry/Exit, "
                 "Datenlücken und unterschiedliche Coverage; die absolute USD-Summe (TTM) wird separat "
                 "aus allen verfügbaren Firmen berechnet.")
    lines.append("- **Saisonalität:** multiplikative Faktoren aus 2x4-zentriertem gleitendem Durchschnitt "
                 "des Index; Quoten je Kalenderquartal gemittelt und auf Mittel 1 normiert. "
                 f"Robustheitscheck nur mit quartalsweisen Meldern: {q_only_fac if q_only_fac else 'n/a'}.")
    lines.append("- **Trend:** OLS-Regression von log(saisonbereinigtem Index) über die letzten 12/20/40 "
                 "Quartale, annualisiert. **Projektion:** Extrapolation des saisonbereinigten Index mit "
                 "3J-Trend (Basis) bzw. 5J-Trend (Alternative), multipliziert mit den Saisonfaktoren.")
    lines.append("")
    lines.append("## Einschränkungen")
    lines.append("")
    for c in report["caveats"]:
        lines.append(f"- {c}")
    lines.append("")
    lines.append("Keine Anlageberatung. Die bestehenden Jahres-Baselines (`geo_capex_growth_by_block.csv`, "
                 "`geo_capex_growth_by_country.csv`) bleiben unverändert.")
    DOC_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Konsole ------------------------------------------------------------
    cols = ["scope", "latest_complete_quarter", "latest_ttm_capex_usd_bn", "yoy_ttm_pct",
            "trend_3y_cagr_pct", "trend_5y_cagr_pct", "trend_10y_cagr_pct",
            "seasonal_pct_q1", "seasonal_pct_q2", "seasonal_pct_q3", "seasonal_pct_q4",
            "proj_next_4q_yoy_pct", "proj_next_4q_yoy_5y_pct"]
    print("\nSUMMARY:")
    print(summary[cols].round(2).to_string(index=False))
    print(f"\nOutputs -> {OUT_DIR}")
    print(f"Doc -> {DOC_PATH}")
    print(f"Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
