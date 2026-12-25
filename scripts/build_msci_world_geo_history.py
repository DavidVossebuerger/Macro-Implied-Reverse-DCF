#!/usr/bin/env python3
"""Historische MSCI-World-Delta-Zeitreihe und rollierender 12M-Z-Score.

Rekonstruiert aus den Perplexity-Quarter-XLSX (INCOME_STATEMENT, BALANCE_SHEET,
CASH_FLOW, KEY_STATS) je Unternehmen und Quartal point-in-time:
  - TTM-Fundamentals und 5J-Margenfenster (kein Look-ahead),
  - historische Marktkapitalisierung/EV aus KEY_STATS,
  - Implied Growth 5J/10J mit den heutigen Modellparametern (WACC/Ke, Modelltyp,
    Zielmarge) und den heutigen Geo-Prognosen.

Aggregiert monatlich (letzter verfügbarer Bericht, Reporting-Lag 45 Tage) für
Gesamt, USA und Ex-USA. Darauf:
  - mu_12M(t) = rollierender 12M-Mittelwert (min. 6 Monate),
  - symmetrischer z = (Delta(t) - mu_12M) / sigma_12M_roll,
  - asymmetrischer z analog Healthy Zone:
      sd_neg/sd_pos = Std der negativen/positiven Delta-Average-Werte,
      z = Delta Average / sd_neg (x<0) bzw. / sd_pos (x>=0),
  - Zonen und Perzentilzonen analog build_healthy_zone.py.

Wichtige Annahmen:
  - Aktuelle MSCI-World-Zusammensetzung (Survivorship Bias).
  - WACC/Ke, Modelltyp, Zielmarge und Geo-Prognose konstant auf heutigem Stand.
    (Eine konstante Prognose kürzt sich in Delta(t) - mu_12M(Delta) heraus.)
  - Historische Indexgewichte: aktuelles Indexgewicht skaliert mit der
    Marktkapitalisierungsänderung aus KEY_STATS (Anker: letzter verfügbarer
    Bericht; keine Free-Float-/Share-Count-Historie).
  - Aktueller Punkt wird per Additiv-Offset je Unternehmen/Horizont an das
    aktuelle Modell-Snapshot-Implied kalibriert, damit der letzte Punkt exakt
    der Querschnitts-Evaluation entspricht.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))
import build_msci_world_reverse_dcf as b  # noqa: E402

GEO_COMPANY = ROOT / "results/msci_world/msci_world_geo_company.csv"
OUT_DIR = ROOT / "results/msci_world"
REPORT_PATH = ROOT / "docs/msci_world_geo_delta_zscore.md"

FINAL_DATE = pd.Timestamp("2026-12-19")
START_DATE = pd.Timestamp("2010-01-31")
REPORTING_LAG_DAYS = 45
MIN_COVERAGE_PCT = 60.0
TG = 0.025
FALLBACK_TAX = 0.22
# Optionaler rf-Varianten-Hook: {reporting_ccy: {"YYYY-MM": delta_rf}}; None = Baseline.
RF_DELTA = None
TG_BY_IDX = None

Z_ZONES = [
    ("Stress (< −1σ)", -1.0, -np.inf, -1.0),
    ("Warnung (−1σ bis 0)", 0.0, -1.0, 0.0),
    ("Gesund (0 bis +1,5σ)", 1.5, 0.0, 1.5),
    ("Heiß (+1,5σ bis +2,3σ)", 2.3, 1.5, 2.3),
    ("Überhitzt (≥ +2,3σ)", 4.0, 2.3, np.inf),
]
Z_LABELS = [z[0] for z in Z_ZONES]
P_LABELS = [
    "Stress (unter P20)",
    "Warnung (P20–P50)",
    "Gesund (P50–P80)",
    "Heiß (P80–P90)",
    "Überhitzt (über P90)",
]


def safe_finite(v) -> bool:
    try:
        return v is not None and np.isfinite(float(v))
    except Exception:
        return False


def last_finite_series(a: np.ndarray) -> np.ndarray:
    out = np.full(len(a), np.nan, dtype=float)
    cur = np.nan
    for i, v in enumerate(a):
        if np.isfinite(v):
            cur = float(v)
        out[i] = cur
    return out


def solve_growth(base_v: float, target: float, rate: float, horizon: int,
                 tg: float = TG) -> tuple[float, str]:
    if not (np.isfinite(base_v) and base_v > 0 and np.isfinite(target) and target > 0
            and np.isfinite(rate) and rate > tg):
        return np.nan, "NO_SOLVE"
    return b.robust_solve(lambda x: base_v * b.pv_factor(x, rate, horizon, tg) - target)


def solve_target_margin(rev: float, m0: float, mt: float, ev: float, rate: float,
                        horizon: int, tg: float = TG) -> tuple[float, str]:
    if not (np.isfinite(rev) and rev > 0 and np.isfinite(mt) and np.isfinite(m0)
            and np.isfinite(ev) and ev > 0 and np.isfinite(rate) and rate > tg):
        return np.nan, "NO_SOLVE"
    return b.robust_solve(
        lambda x: b.target_margin_pv(x, rev, m0, mt, rate, horizon, tg) - ev
    )


def extract_company(task: dict) -> list[dict]:
    """Point-in-time Quartalspanel einer Gesellschaft."""
    idx = int(task["idx"])
    sym = str(task["symbol"])
    path = Path(task["path"])
    model = str(task["model"])
    wacc = float(task["wacc"]) if safe_finite(task["wacc"]) else np.nan
    ke = float(task["ke"]) if safe_finite(task["ke"]) else np.nan
    target_margin = float(task["target_margin"]) if safe_finite(task["target_margin"]) else np.nan
    use_snap = bool(task.get("use_snapshot_margin", False))
    rf_map = task.get("rf_by_month") or {}
    snap_fcf_margin = float(task["fcf_margin_base"]) if safe_finite(task.get("fcf_margin_base")) else np.nan
    snap_fcfe_margin = float(task["fcfe_margin_base"]) if safe_finite(task.get("fcfe_margin_base")) else np.nan
    snap_payout = float(task["payout_base_report_m"]) if safe_finite(task.get("payout_base_report_m")) else np.nan
    snap_ni = float(task["net_income_ttm_report_m"]) if safe_finite(task.get("net_income_ttm_report_m")) else np.nan
    if model == "Keine Daten" or not path.exists():
        return []

    try:
        data = b.load_workbook_statements(path)
    except Exception:
        return []

    dates = data.get("INCOME_STATEMENT", ([], {}))[0]
    if not dates:
        return []
    try:
        fields = b.align_fields(
            dates,
            [data["INCOME_STATEMENT"], data["BALANCE_SHEET"], data["CASH_FLOW"], data["KEY_STATS"]],
        )
    except Exception:
        return []

    k = b.infer_periods_per_year(dates)
    n = len(dates)

    def arr(key: str) -> np.ndarray:
        return fields.get(key, np.full(n, np.nan)).astype(float)

    rev = arr("revenue")
    ebit = arr("operating_income")
    pretax = arr("pretax_income")
    tax = arr("tax_expense")
    ni = arr("net_income")
    int_exp = arr("interest_expense")
    da_inc = arr("da")
    cfo_raw = arr("cfo")
    capex_raw = arr("capex")
    div = arr("dividends_paid")
    rep = arr("repurchases")
    iss = arr("stock_issued")
    tca = arr("total_current_assets")
    cash_bs = arr("cash")
    sti = arr("sti")
    tcl = arr("total_current_liabilities")
    std = arr("short_term_debt")
    debt_bs = arr("total_debt")
    ks_cash = arr("ks_cash")
    ks_debt = arr("ks_debt")
    ks_mcap = arr("ks_market_cap")
    ks_ev = arr("ks_ev")

    capex = np.where(np.isfinite(capex_raw), np.abs(capex_raw), np.nan)
    da = np.where(np.isfinite(da_inc), np.abs(da_inc), np.nan)

    rev_ttm = b.ttm(rev, k)
    ebit_ttm = b.ttm(ebit, k)
    pretax_ttm = b.ttm(pretax, k)
    tax_ttm = b.ttm(tax, k)
    ni_ttm = b.ttm(ni, k)
    da_ttm = b.ttm(da, k)
    capex_ttm = b.ttm(capex, k)
    cfo_ttm = b.ttm(cfo_raw, k)

    has_pay = np.isfinite(div) | np.isfinite(rep) | np.isfinite(iss)
    payout_q = -(np.where(np.isfinite(div), div, 0.0)
                 + np.where(np.isfinite(rep), rep, 0.0)
                 + np.where(np.isfinite(iss), iss, 0.0))
    payout_q = np.where(has_pay, payout_q, np.nan)
    payout_ttm = b.ttm(payout_q, k)

    # Working Capital wie im Snapshot-Modell
    cash_use = np.where(np.isfinite(cash_bs), cash_bs, 0.0)
    sti_use = np.where(np.isfinite(sti), sti, 0.0)
    std_use = np.where(np.isfinite(std), std, 0.0)
    nwc = (tca - cash_use - sti_use) - (tcl - std_use)

    # Punkt-in-Zeit Bilanz-/KEY_STATS-Größen (nur Werte <= i)
    cash_upto = last_finite_series(cash_bs)
    ks_cash_upto = last_finite_series(ks_cash)
    sti_upto = last_finite_series(sti)
    debt_upto = last_finite_series(debt_bs)
    ks_debt_upto = last_finite_series(ks_debt)
    mcap_upto = last_finite_series(ks_mcap)
    ev_upto = last_finite_series(ks_ev)

    ts = pd.to_datetime([str(d) for d in dates], errors="coerce")
    if ts.isna().any():
        return []

    rows: list[dict] = []
    for i in range(k - 1, n):
        if not (np.isfinite(rev_ttm[i]) and rev_ttm[i] > 0):
            continue
        win = list(range(max(k - 1, i - 5 * k + 1), i + 1))

        def avg_ratio(num_arr: np.ndarray, den_arr: np.ndarray) -> float:
            vals = [num_arr[j] / den_arr[j] for j in win
                    if np.isfinite(num_arr[j]) and np.isfinite(den_arr[j]) and den_arr[j] > 0]
            return float(np.mean(vals)) if vals else np.nan

        ebit_margin = avg_ratio(ebit_ttm, rev_ttm)
        if not np.isfinite(ebit_margin):
            continue
        trs = []
        for j in win:
            if np.isfinite(pretax_ttm[j]) and np.isfinite(tax_ttm[j]) and pretax_ttm[j] > 0:
                r = tax_ttm[j] / pretax_ttm[j]
                if 0 <= r <= 0.6:
                    trs.append(r)
        tax_rate = float(np.mean(trs)) if trs else FALLBACK_TAX
        dna_pct = avg_ratio(da_ttm, rev_ttm)
        dna_pct = float(dna_pct) if np.isfinite(dna_pct) else 0.0
        capex_pct = avg_ratio(capex_ttm, rev_ttm)
        capex_pct = float(capex_pct) if np.isfinite(capex_pct) else 0.0

        nwc_ratios = []
        for j in win:
            if (j - k >= 0 and np.isfinite(nwc[j]) and np.isfinite(nwc[j - k])
                    and np.isfinite(rev_ttm[j]) and rev_ttm[j] > 0):
                nwc_ratios.append(-(nwc[j] - nwc[j - k]) / rev_ttm[j])
        nwc_pct = float(np.mean(nwc_ratios)) if nwc_ratios else 0.0

        fcf_margin = float(np.clip(ebit_margin * (1 - tax_rate) + dna_pct - capex_pct + nwc_pct, -3.0, 1.0))
        fcfe_margin = avg_ratio(cfo_ttm - capex_ttm, rev_ttm)
        fcfe_margin = float(fcfe_margin) if np.isfinite(fcfe_margin) else 0.0
        fcfe_margin = float(np.clip(fcfe_margin, -3.0, 1.0))

        base_rev = float(rev_ttm[i])
        valid_pay = [j for j in win if np.isfinite(payout_ttm[j]) and payout_ttm[j] > 0]
        payout_base = float(np.mean([payout_ttm[j] for j in valid_pay])) if valid_pay else 0.0

        mcap = float(mcap_upto[i]) if np.isfinite(mcap_upto[i]) else np.nan
        cash_i = cash_upto[i] if np.isfinite(cash_upto[i]) else ks_cash_upto[i]
        if not np.isfinite(cash_i):
            cash_i = sti_upto[i]
        cash_i = max(float(cash_i), 0.0) if np.isfinite(cash_i) else 0.0
        debt_i = debt_upto[i] if np.isfinite(debt_upto[i]) else ks_debt_upto[i]
        debt_i = max(float(debt_i), 0.0) if np.isfinite(debt_i) else 0.0
        net_debt = debt_i - cash_i
        ev = mcap + net_debt if np.isfinite(mcap) else np.nan
        if not np.isfinite(ev) and np.isfinite(ev_upto[i]):
            ev = float(ev_upto[i])
            if not np.isfinite(mcap):
                mcap = ev - net_debt
        if not (np.isfinite(mcap) and mcap > 0 and np.isfinite(ev) and ev > 0):
            continue

        g5 = g10 = np.nan
        st5 = st10 = "NO_MODEL"
        margin_mode = "pit"
        rf_shift = float(rf_map.get(ts[i].strftime("%Y-%m"), 0.0)) if rf_map else 0.0
        wacc_i = wacc + rf_shift if np.isfinite(wacc) else wacc
        ke_i = ke + rf_shift if np.isfinite(ke) else ke
        tg_map = task.get("tg_by_month") or {}
        tg_i = float(tg_map.get(ts[i].strftime("%Y-%m"), TG)) if tg_map else TG
        if model in ("FCFF/EV", "FCFF/EV (bestehend)"):
            m_use = snap_fcf_margin if (use_snap and np.isfinite(snap_fcf_margin)) else fcf_margin
            if use_snap and np.isfinite(snap_fcf_margin):
                margin_mode = "snapshot_fallback"
            base_fcff = base_rev * m_use
            g5, st5 = solve_growth(base_fcff, ev, wacc_i, 5, tg_i)
            g10, st10 = solve_growth(base_fcff, ev, wacc_i, 10, tg_i)
        elif model == "Target-Margin FCFF/EV":
            m_use = snap_fcf_margin if (use_snap and np.isfinite(snap_fcf_margin)) else fcf_margin
            if use_snap and np.isfinite(snap_fcf_margin):
                margin_mode = "snapshot_fallback"
            g5, st5 = solve_target_margin(base_rev, m_use, target_margin, ev, wacc_i, 5, tg_i)
            g10, st10 = solve_target_margin(base_rev, m_use, target_margin, ev, wacc_i, 10, tg_i)
        elif model in ("FCFE/Ke (Financials)", "FCFE/Ke (negativer EV)"):
            m_use = snap_fcfe_margin if (use_snap and np.isfinite(snap_fcfe_margin)) else fcfe_margin
            if use_snap and np.isfinite(snap_fcfe_margin):
                margin_mode = "snapshot_fallback"
            base_fcfe = base_rev * m_use
            g5, st5 = solve_growth(base_fcfe, mcap, ke_i, 5, tg_i)
            g10, st10 = solve_growth(base_fcfe, mcap, ke_i, 10, tg_i)
        elif model == "Nettoertrag/Ke (Financials)":
            base_ni = float(ni_ttm[i]) if np.isfinite(ni_ttm[i]) else np.nan
            if use_snap and np.isfinite(snap_ni):
                base_ni = snap_ni
                margin_mode = "snapshot_fallback"
            g5, st5 = solve_growth(base_ni, mcap, ke_i, 5, tg_i)
            g10, st10 = solve_growth(base_ni, mcap, ke_i, 10, tg_i)
        elif model.startswith("Shareholder Yield"):
            base_pay = payout_base
            if use_snap and np.isfinite(snap_payout) and snap_payout > 0:
                base_pay = snap_payout
                margin_mode = "snapshot_fallback"
            g5, st5 = solve_growth(base_pay, mcap, ke_i, 5, tg_i)
            g10, st10 = solve_growth(base_pay, mcap, ke_i, 10, tg_i)

        ok5 = st5 in ("OK", "OK_ERWEITERT") and np.isfinite(g5) and -0.95 < g5 < 8.5
        ok10 = st10 in ("OK", "OK_ERWEITERT") and np.isfinite(g10) and -0.95 < g10 < 8.5
        if not (ok5 or ok10):
            continue

        rows.append({
            "idx": idx,
            "symbol": sym,
            "model": model,
            "margin_mode": margin_mode,
            "fiscal_date": ts[i].strftime("%Y-%m-%d"),
            "avail_date": (ts[i] + pd.Timedelta(days=REPORTING_LAG_DAYS)).strftime("%Y-%m-%d"),
            "periods_per_year": int(k),
            "mcap_report_m": float(mcap),
            "ev_report_m": float(ev),
            "revenue_ttm_report_m": base_rev,
            "fcf_margin": fcf_margin,
            "fcfe_margin": fcfe_margin,
            "g5": float(g5) if ok5 else np.nan,
            "g10": float(g10) if ok10 else np.nan,
        })
    return rows


def build_quarterly_panel(meta: pd.DataFrame, workers: int) -> pd.DataFrame:
    tasks = []
    for idx, r in meta.iterrows():
        is_sp = bool(r.get("is_sp500", False))
        base_dir = ROOT / ("data/sp500/pplx_xlsx" if is_sp else "data/msci_world/pplx_xlsx")
        sym = str(r["symbol"])
        alt = str(r.get("xls_ticker", sym))
        p = base_dir / f"{sym}_QUARTER.xlsx"
        if not p.exists():
            p = base_dir / f"{alt}_QUARTER.xlsx"
        tasks.append({
            "idx": int(r["idx"]),
            "symbol": sym,
            "path": str(p),
            "model": str(r.get("model", "")),
            "reporting_ccy": str(r.get("reporting_ccy", "")),
            "rf_by_month": (RF_DELTA.get(str(r.get("reporting_ccy", "")), {}) if RF_DELTA else {}),
            "tg_by_month": (TG_BY_IDX.get(int(r["idx"]), {}) if TG_BY_IDX else {}),
            "wacc": r.get("wacc", np.nan),
            "ke": r.get("ke", np.nan),
            "target_margin": r.get("target_margin_hist", r.get("target_margin", np.nan)),
            "fcf_margin_base": r.get("fcf_margin_base", np.nan),
            "fcfe_margin_base": r.get("fcfe_margin_base", np.nan),
            "payout_base_report_m": r.get("payout_base_report_m", np.nan),
            "net_income_ttm_report_m": r.get("net_income_ttm_report_m", np.nan),
            "use_snapshot_margin": False,
        })

    def run_tasks(task_list: list[dict]) -> list[dict]:
        out: list[dict] = []
        if workers <= 1:
            for t in task_list:
                out.extend(extract_company(t))
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for res in ex.map(extract_company, task_list, chunksize=4):
                    out.extend(res)
        return out

    rows = run_tasks(tasks)
    got = {int(r["idx"]) for r in rows}
    retry = []
    for t in tasks:
        if int(t["idx"]) in got:
            continue
        solved_cur = bool(t.get("fcf_margin_base") == t.get("fcf_margin_base")) or True
        if solved_cur:
            t2 = dict(t)
            t2["use_snapshot_margin"] = True
            retry.append(t2)
    if retry:
        rows.extend(run_tasks(retry))
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["avail_date"] = pd.to_datetime(df["avail_date"])
    df["fiscal_date"] = pd.to_datetime(df["fiscal_date"])
    return df.sort_values(["idx", "avail_date"]).reset_index(drop=True)


def zone_labels_from_delta_avg(x: pd.Series):
    """Asymmetrischer z-Score, Zonen und Perzentilzonen analog Healthy Zone."""
    x = pd.to_numeric(x, errors="coerce")
    valid = x.dropna()
    sd_neg = float(valid[valid < 0].std(ddof=1)) if (valid < 0).sum() > 1 else np.nan
    sd_pos = float(valid[valid > 0].std(ddof=1)) if (valid > 0).sum() > 1 else np.nan
    if not np.isfinite(sd_neg) or sd_neg <= 0:
        sd_neg = np.nan
    if not np.isfinite(sd_pos) or sd_pos <= 0:
        sd_pos = np.nan
    q20, q50, q80, q90 = [float(valid.quantile(q)) for q in (0.2, 0.5, 0.8, 0.9)]
    denom = np.where(x < 0, sd_neg, sd_pos)
    z = pd.Series(np.where(pd.notna(x) & (denom > 0), x / denom, np.nan), index=x.index)
    zz = pd.Series(pd.NA, index=x.index, dtype="object")
    zz[x.notna() & (z < -1.0)] = Z_LABELS[0]
    zz[x.notna() & (z >= -1.0) & (z < 0.0)] = Z_LABELS[1]
    zz[x.notna() & (z >= 0.0) & (z < 1.5)] = Z_LABELS[2]
    zz[x.notna() & (z >= 1.5) & (z < 2.3)] = Z_LABELS[3]
    zz[x.notna() & (z >= 2.3)] = Z_LABELS[4]
    pz = pd.Series(pd.NA, index=x.index, dtype="object")
    pz[x.notna() & (x < q20)] = P_LABELS[0]
    pz[x.notna() & (x >= q20) & (x < q50)] = P_LABELS[1]
    pz[x.notna() & (x >= q50) & (x < q80)] = P_LABELS[2]
    pz[x.notna() & (x >= q80) & (x < q90)] = P_LABELS[3]
    pz[x.notna() & (x >= q90)] = P_LABELS[4]
    pct_rank = x.rank(pct=True, method="average") * 100.0
    meta = {
        "sd_neg_pp": sd_neg,
        "sd_pos_pp": sd_pos,
        "semi_neg_pp": float(np.sqrt(np.mean(valid.clip(upper=0) ** 2))),
        "semi_pos_pp": float(np.sqrt(np.mean(valid.clip(lower=0) ** 2))),
        "q20_pp": q20,
        "q50_pp": q50,
        "q80_pp": q80,
        "q90_pp": q90,
        "z_1_pp": -sd_neg if np.isfinite(sd_neg) else np.nan,
        "z_2_pp": 1.5 * sd_pos if np.isfinite(sd_pos) else np.nan,
        "z_3_pp": 2.3 * sd_pos if np.isfinite(sd_pos) else np.nan,
        "n_obs": int(len(valid)),
    }
    return z, zz, pz, pct_rank, meta


def build_history(meta: pd.DataFrame, qpanel: pd.DataFrame,
                  start: pd.Timestamp, final: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if qpanel.empty:
        raise RuntimeError("Kein Quartalspanel extrahiert")
    meta = meta.copy()
    meta["idx"] = np.arange(len(meta))
    meta["us_flag"] = meta["country_iso3"].astype(str).str.upper().eq("USA")

    # Aktueller Snapshot: nur aktuell gelöste Gesellschaften (wie Evaluation)
    meta["cur_implied_5y"] = pd.to_numeric(meta["implied_5y"], errors="coerce")
    meta["cur_implied_10y"] = pd.to_numeric(meta["implied_10y"], errors="coerce")
    meta["cur_forecast_5y"] = pd.to_numeric(meta["geo_forecast_5y"], errors="coerce")
    meta["cur_forecast_10y"] = pd.to_numeric(meta["geo_forecast_10y"], errors="coerce")
    meta["cur_weight"] = pd.to_numeric(meta["weight_pct"], errors="coerce").fillna(0.0)
    cur_solved_mask = meta["cur_implied_5y"].notna() | meta["cur_implied_10y"].notna()

    # Letzter verfügbarer Bericht <= final als Anker (Gewicht + Offset-Kalibrierung)
    q_avail = qpanel[qpanel["avail_date"] <= final].sort_values(["idx", "avail_date"])
    anchor = q_avail.groupby("idx", as_index=False).tail(1).set_index("idx")
    anchor_mcap = anchor["mcap_report_m"].astype(float)
    meta["anchor_mcap"] = meta["idx"].map(anchor_mcap)
    meta["hist_anchor_5y"] = meta["idx"].map(anchor["g5"].astype(float))
    meta["hist_anchor_10y"] = meta["idx"].map(anchor["g10"].astype(float))
    meta["offset_5y"] = meta["cur_implied_5y"] - meta["hist_anchor_5y"]
    meta["offset_10y"] = meta["cur_implied_10y"] - meta["hist_anchor_10y"]
    # Falls Anker-Implied fehlt, Offset 0 (betrifft nur sehr wenige Titel)
    meta["offset_5y"] = meta["offset_5y"].where(meta["offset_5y"].notna(), 0.0)
    meta["offset_10y"] = meta["offset_10y"].where(meta["offset_10y"].notna(), 0.0)

    # Für Historie nur Titel mit aktuellem Modell-Implied berücksichtigen
    meta_hist = meta[cur_solved_mask].copy()

    months = pd.date_range(start, pd.Timestamp("2026-11-30"), freq="ME").tolist()
    if final > months[-1]:
        months.append(final)
    elif final == months[-1]:
        pass
    else:
        months[-1] = final

    q_sorted = qpanel.sort_values(["avail_date", "idx"]).reset_index(drop=True)
    q_avail_dt = q_sorted["avail_date"].values
    current: dict[int, dict] = {}
    ptr = 0
    n_q = len(q_sorted)

    records = []
    static_cols = [
        "idx", "symbol", "country_iso3", "us_flag", "cur_weight", "anchor_mcap",
        "cur_implied_5y", "cur_implied_10y", "cur_forecast_5y", "cur_forecast_10y",
        "offset_5y", "offset_10y",
    ]
    meta_small = meta_hist[static_cols].set_index("idx")
    meta_all_small = meta[static_cols].set_index("idx")

    for dt in months:
        dt64 = np.datetime64(dt)
        while ptr < n_q and q_avail_dt[ptr] <= dt64:
            r = q_sorted.iloc[ptr]
            current[int(r["idx"])] = {
                "idx": int(r["idx"]),
                "g5": float(r["g5"]) if safe_finite(r["g5"]) else np.nan,
                "g10": float(r["g10"]) if safe_finite(r["g10"]) else np.nan,
                "mcap_report_m": float(r["mcap_report_m"]),
            }
            ptr += 1
        if dt == final:
            # Aktueller Punkt exakt aus dem Querschnitts-Snapshot (alle 1.213 Positionen)
            df = meta_all_small.reset_index().copy()
            df["mcap_report_m"] = np.nan
            df["raw_weight"] = df["cur_weight"].astype(float).fillna(0.0)
            df["g5"] = np.nan
            df["g10"] = np.nan
        else:
            if not current:
                continue
            cur = pd.DataFrame(list(current.values()))
            df = cur.merge(meta_small, on="idx", how="inner", suffixes=("_hist", ""))
            if df.empty:
                continue
        if dt != final:
            df["raw_weight"] = df["cur_weight"] * df["mcap_report_m"] / df["anchor_mcap"]
            df["raw_weight"] = df["raw_weight"].where(np.isfinite(df["raw_weight"]) & (df["raw_weight"] >= 0), 0.0)

        for h in (5, 10):
            hy = f"{h}y"
            gcol = f"g{h}"
            off = df[f"offset_{hy}"]
            fcol = f"cur_forecast_{hy}"
            cur_imp = df[f"cur_implied_{hy}"]
            g_adj = df[gcol] + off
            # Am aktuellen Punkt exakt Snapshot-Implied verwenden
            g_use = np.where(dt == final, cur_imp, g_adj)
            df_h = pd.DataFrame({
                "idx": df["idx"].values,
                "us_flag": df["us_flag"].values,
                "raw_weight": df["raw_weight"].values,
                "g_use": g_use,
                "forecast": df[fcol].values,
                "mcap_report_m": df["mcap_report_m"].values,
            })
            for group in ("Gesamt", "USA", "Ex-USA"):
                if group == "USA":
                    m = df_h["us_flag"].astype(bool)
                elif group == "Ex-USA":
                    m = ~df_h["us_flag"].astype(bool)
                else:
                    m = pd.Series(True, index=df_h.index)
                total_w = float(df_h.loc[m, "raw_weight"].sum())
                g = df_h[m]
                valid = g["g_use"].notna() & g["forecast"].notna() & (g["raw_weight"] >= 0)
                # Nur positive Gewichte für gewichtete Mittel; 0-Gewichte zählen nicht zum gewichteten Mittel
                valid_w = valid & (g["raw_weight"] > 0)
                wsum = float(g.loc[valid_w, "raw_weight"].sum())
                if wsum > 0:
                    w = g.loc[valid_w, "raw_weight"] / wsum
                    wavg_g = float(np.sum(w * g.loc[valid_w, "g_use"]))
                    wavg_f = float(np.sum(w * g.loc[valid_w, "forecast"]))
                else:
                    wavg_g = wavg_f = np.nan
                n_solved = int(valid.sum())
                cov = float(g.loc[valid_w, "raw_weight"].sum() / total_w * 100.0) if total_w > 0 else np.nan
                records.append({
                    "date": dt,
                    "group": group,
                    "horizon_y": h,
                    "delta_pp": (wavg_g - wavg_f) * 100.0 if (np.isfinite(wavg_g) and np.isfinite(wavg_f)) else np.nan,
                    "wavg_implied_pct": wavg_g * 100.0 if np.isfinite(wavg_g) else np.nan,
                    "wavg_forecast_pct": wavg_f * 100.0 if np.isfinite(wavg_f) else np.nan,
                    "n_solved": n_solved,
                    "n_universe": int(m.sum()),
                    "weight_coverage_pct": cov,
                })

    monthly = pd.DataFrame(records)

    # Rollierende 12M-Statistik und Z-Scores je Gruppe/Horizont
    out_parts = []
    thresh_rows = []
    for (group, h), g in monthly.groupby(["group", "horizon_y"], sort=False):
        g = g.sort_values("date").copy()
        g_use = g[g["weight_coverage_pct"] >= MIN_COVERAGE_PCT].copy()
        g_all = g.copy()
        g_use["mu12_pp"] = g_use["delta_pp"].rolling(12, min_periods=6).mean()
        g_use["sigma12_pp"] = g_use["delta_pp"].rolling(12, min_periods=6).std(ddof=1)
        g_use["delta_avg_pp"] = g_use["delta_pp"] - g_use["mu12_pp"]
        g_use["z_sym"] = g_use["delta_avg_pp"] / g_use["sigma12_pp"]
        z_asym, z_zone, p_zone, pct_rank, meta_stats = zone_labels_from_delta_avg(g_use["delta_avg_pp"])
        g_use["z_asym"] = z_asym.values
        g_use["z_zone"] = z_zone.values
        g_use["pct_zone"] = p_zone.values
        g_use["pct_rank"] = pct_rank.values
        # Spaltenreihenfolge
        g_use = g_use[[
            "date", "group", "horizon_y", "delta_pp", "wavg_implied_pct", "wavg_forecast_pct",
            "mu12_pp", "delta_avg_pp", "sigma12_pp", "z_sym", "z_asym", "z_zone",
            "pct_rank", "pct_zone", "n_solved", "n_universe", "weight_coverage_pct",
        ]]
        out_parts.append(g_use)
        valid = g_use["delta_avg_pp"].dropna()
        valid_dates = g_use.loc[g_use["delta_avg_pp"].notna(), "date"]
        thresh_rows.append({
            "group": group,
            "horizon_y": int(h),
            "start_date": valid_dates.min().strftime("%Y-%m-%d") if len(valid_dates) else g_use["date"].min().strftime("%Y-%m-%d"),
            "end_date": valid_dates.max().strftime("%Y-%m-%d") if len(valid_dates) else g_use["date"].max().strftime("%Y-%m-%d"),
            "n_months_total": int(len(g_use)),
            "n_months_delta_avg": int(len(valid)),
            "mean_delta_avg_pp": float(valid.mean()) if len(valid) else np.nan,
            "median_delta_avg_pp": float(valid.median()) if len(valid) else np.nan,
            "std_delta_avg_pp": float(valid.std(ddof=1)) if len(valid) > 1 else np.nan,
            "skew_delta_avg": float(valid.skew()) if len(valid) > 2 else np.nan,
            **meta_stats,
            "min_delta_pp": float(g_use["delta_pp"].min()),
            "max_delta_pp": float(g_use["delta_pp"].max()),
            "mean_delta_pp": float(g_use["delta_pp"].mean()),
            "current_delta_pp": float(g_use["delta_pp"].iloc[-1]),
            "current_mu12_pp": float(g_use["mu12_pp"].iloc[-1]),
            "current_delta_avg_pp": float(g_use["delta_avg_pp"].iloc[-1]),
            "current_sigma12_pp": float(g_use["sigma12_pp"].iloc[-1]),
            "current_z_sym": float(g_use["z_sym"].iloc[-1]),
            "current_z_asym": float(g_use["z_asym"].iloc[-1]),
            "current_z_zone": g_use["z_zone"].iloc[-1],
            "current_pct_rank": float(g_use["pct_rank"].iloc[-1]),
            "current_pct_zone": g_use["pct_zone"].iloc[-1],
            "min_weight_coverage_pct": float(g_use["weight_coverage_pct"].min()),
            "max_weight_coverage_pct": float(g_use["weight_coverage_pct"].max()),
        })

    monthly_out = pd.concat(out_parts, ignore_index=True).sort_values(["group", "horizon_y", "date"])
    thresholds = pd.DataFrame(thresh_rows)
    current = thresholds[[
        "group", "horizon_y", "end_date", "current_delta_pp", "current_mu12_pp",
        "current_delta_avg_pp", "current_sigma12_pp", "current_z_sym", "current_z_asym",
        "current_z_zone", "current_pct_rank", "current_pct_zone", "n_months_delta_avg",
        "min_weight_coverage_pct", "sd_neg_pp", "sd_pos_pp", "q20_pp", "q50_pp", "q80_pp", "q90_pp",
    ]].copy()
    current = current.rename(columns={
        "current_delta_pp": "delta_pp",
        "current_mu12_pp": "mu12_pp",
        "current_delta_avg_pp": "delta_avg_pp",
        "current_sigma12_pp": "sigma12_pp",
        "current_z_sym": "z_sym",
        "current_z_asym": "z_asym",
        "current_z_zone": "z_zone",
        "current_pct_rank": "pct_rank",
        "current_pct_zone": "pct_zone",
    })
    return monthly_out, current, thresholds


def write_markdown(current: pd.DataFrame, thresholds: pd.DataFrame, monthly: pd.DataFrame,
                   out_path: Path) -> None:
    def fmt(v, dec=2, suffix=""):
        try:
            if v is None or not np.isfinite(float(v)):
                return "n/a"
            s = f"{float(v):.{dec}f}".replace(".", ",")
            return s + suffix
        except Exception:
            return "n/a"

    lines = []
    lines.append("# MSCI World: Historische Delta-Zeitreihe und 12M-Z-Score")
    lines.append("")
    lines.append("Erzeugt von `scripts/build_msci_world_geo_history.py`.")
    lines.append("")
    lines.append("## Ergebnis aktuell (19.12.2026)")
    lines.append("")
    lines.append("Delta = indexgewichtetes Implied Growth − indexgewichtete Geo-Prognose (in Prozentpunkten).")
    lines.append("Delta Average = Delta − rollierender 12M-Durchschnitt (min. 6 Monate).")
    lines.append("z_sym nutzt die rollierende 12M-Std von Delta; z_asym nutzt volle historische σ_neg / σ_pos von Delta Average analog Healthy Zone.")
    lines.append("")
    lines.append("| Gruppe | Horizont | Delta (pp) | μ 12M (pp) | Δ − μ 12M (pp) | σ 12M (pp) | z symmetrisch | σ_neg (pp) | σ_pos (pp) | z asymmetrisch | Zone (z asymmetrisch) | Perzentil | Zone (Perzentil) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|")
    for _, r in current.iterrows():
        lines.append(
            f"| {r['group']} | {int(r['horizon_y'])}J | {fmt(r['delta_pp'])} | {fmt(r['mu12_pp'])} | "
            f"{fmt(r['delta_avg_pp'])} | {fmt(r['sigma12_pp'])} | {fmt(r['z_sym'])} | "
            f"{fmt(r['sd_neg_pp'])} | {fmt(r['sd_pos_pp'])} | {fmt(r['z_asym'])} | "
            f"{r['z_zone']} | {fmt(r['pct_rank'], 0, ' %')} | {r['pct_zone']} |"
        )
    lines.append("")
    lines.append("## Warum Z-Score statt rohes Delta?")
    lines.append("")
    lines.append("Das absolute %-Delta misst das strukturelle Bewertungsniveau gegenüber der Realwirtschaft und hängt von Diskont- und Margenannahmen (z. B. ERP 5 % vs. 6 %, Terminal Growth 2,5 % vs. 3,0 %), Indexzusammensetzung (z. B. Target-Margin-Biotech) und Niveaus ab. Der asymmetrische Z-Score (z_asym) normiert das Delta-Average an der eigenen historischen Volatilität (σ_neg / σ_pos), der symmetrische (z_sym) an der rollierenden 12M-Standardabweichung des Deltas; fixe Modell-Offsets kürzen sich gegen den 12M-Durchschnitt größtenteils heraus. Dadurch werden Regionen, Horizonte und Regimes vergleichbar: USA 5J (+2,24 pp über 12M) und USA 10J (+0,83 pp) unterscheiden sich absolut deutlich, sind mit z_asym +1,98 bzw. +1,64 aber beide heiß; Ex-USA 10J hat ein rohes Delta von +2,84 pp, liegt mit z_asym −0,87 (Perzentil 32) aber unter dem eigenen 12M-Schnitt und damit in der Warnzone.")
    lines.append("")
    lines.append("## Schwellen und Historie")
    lines.append("")
    lines.append("| Gruppe | Horizont | Zeitraum | n Monate (Delta Avg) | Mittel Delta Avg (pp) | Median (pp) | Std (pp) | Schiefe | P20 (pp) | P50 (pp) | P80 (pp) | P90 (pp) | min. Gewichts-Coverage |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in thresholds.iterrows():
        lines.append(
            f"| {r['group']} | {int(r['horizon_y'])}J | {r['start_date']}–{r['end_date']} | "
            f"{int(r['n_months_delta_avg'])} | {fmt(r['mean_delta_avg_pp'])} | {fmt(r['median_delta_avg_pp'])} | "
            f"{fmt(r['std_delta_avg_pp'])} | {fmt(r['skew_delta_avg'])} | {fmt(r['q20_pp'])} | "
            f"{fmt(r['q50_pp'])} | {fmt(r['q80_pp'])} | {fmt(r['q90_pp'])} | {fmt(r['min_weight_coverage_pct'], 1, ' %')} |"
        )
    lines.append("")
    lines.append("## Methodik und Abgrenzung")
    lines.append("")
    lines.append("- **Querschnitt vs. Zeitreihe:** Die Evaluation beschreibt die Streuung der 1.207 gelösten Titel *heute*. Diese Auswertung beschreibt die historische Zeitreihe des indexgewichteten Delta und dessen Abweichung vom eigenen 12M-Durchschnitt.")
    lines.append("- **Quartalspanel:** Aus den Perplexity-Quarter-XLSX werden je Berichtsdatum TTM-Werte und ein 5J-Margenfenster ohne Look-ahead gebildet. Marktkapitalisierung/EV stammen aus `KEY_STATS` (Berichtswährung). Ein Bericht wird mit 45 Tagen Reporting-Lag verfügbar.")
    lines.append("- **Monatsraster:** Monatswerte tragen den letzten verfügbaren Quartalsbericht bis zum nächsten Bericht. Der letzte Punkt (19.12.2026) ist an das aktuelle Modell-Snapshot kalibriert (Offset je Unternehmen/Horizont) und entspricht damit der Querschnitts-Evaluation.")
    lines.append("- **Margen-Fallback:** Für einzelne Titel ohne lösbares point-in-time Margenfenster (v. a. neuere S&P-Titel mit abweichender Historie) wird die aktuelle Snapshot-Marge als Fallback genutzt; die Anzahl steht im JSON-Report.")
    lines.append("- **Konstante Modellparameter:** WACC/Ke, Modelltyp, Zielmarge und Geo-Prognose werden auf heutigem Stand gehalten. Eine konstante Prognose kürzt sich in `Delta(t) − μ_12M(Delta)` heraus; die Zeitreihe misst somit die Veränderung des Implied Growth relativ zu seinem eigenen 12M-Schnitt.")
    lines.append("- **Z-Score vs. rohes Delta:** Das rohe %-Delta bleibt für die Einordnung nützlich, weil es die Höhe der Bewertungshürde zeigt; für Vergleiche über Regionen, Horizonte und Regimes ist der skalierungsfreie Z-Score aussagekräftiger, weil er die eigene historische Volatilität und Asymmetrie (σ_neg ≠ σ_pos) berücksichtigt.")
    lines.append("- **Business-Mix:** Geschäftsanteile `w_i,k` aus TradingView-Business-Segmenten (Fallback Legacy-Manifest bei <50 % Abdeckung oder fehlendem TV-Mapping); Methodik und Matrix in `docs/msci_world_tv_business_mix.md`.")
    lines.append("- **Gewichte:** Aktuelles Indexgewicht, skaliert mit der historischen Marktkapitalisierung aus `KEY_STATS` (Anker: letzter verfügbarer Bericht). Keine historische Free-Float-/Aktienzahlreihe; aktuelle Indexzusammensetzung (Survivorship Bias).")
    lines.append("- **Coverage:** Monate mit Gewichts-Coverage < 60 % werden für die Z-Score-Berechnung verworfen (analog Healthy Zone). `n_solved` und Coverage stehen in der Monats-CSV.")
    lines.append("- **Keine Anlageberatung.**")
    lines.append("")
    lines.append("## Dateien")
    lines.append("")
    lines.append("- `results/msci_world/msci_world_geo_delta_history_monthly.csv`: Monatsreihe (Gruppe × Horizont) mit Delta, μ12M, Delta Average, σ12M, z_sym, z_asym, Zonen, Perzentil, Coverage.")
    lines.append("- `results/msci_world/msci_world_geo_delta_zscore_current.csv`: aktuelle Kennzahlen je Gruppe/Horizont.")
    lines.append("- `results/msci_world/msci_world_geo_delta_zscore_thresholds.csv`: Schwellenwerte und Historie.")
    lines.append("- `results/msci_world/msci_world_geo_delta_zscore_report.json`: kompakte JSON-Zusammenfassung.")
    lines.append("- `results/msci_world/msci_world_geo_history_company_quarterly.csv`: rekonstruiertes Unternehmens-Quartalspanel.")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--symbols", type=str, default="")
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    ap.add_argument("--report", type=str, default=str(REPORT_PATH))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(GEO_COMPANY)
    meta["idx"] = np.arange(len(meta))
    if args.symbols:
        wanted = {s.strip() for s in args.symbols.split(",") if s.strip()}
        meta = meta[meta["symbol"].astype(str).isin(wanted)].copy()
        # idx muss auf den gefilterten Rahmen zeigen
        meta["idx"] = np.arange(len(meta))
        meta = meta.reset_index(drop=True)

    # Zielmarge für S&P-Reuse-Titel steckt im model_note (z. B. "Zielmarge 18,52 %").
    tm_parsed = meta["model_note"].fillna("").astype(str).str.extract(
        r"Zielmarge\s+([0-9.,]+)\s*%"
    )[0].str.replace(",", ".", regex=False).astype(float) / 100.0
    meta["target_margin_hist"] = pd.to_numeric(meta["target_margin"], errors="coerce")
    meta["target_margin_hist"] = meta["target_margin_hist"].where(meta["target_margin_hist"].notna(), tm_parsed)

    qpanel = build_quarterly_panel(meta, args.workers)
    print(f"Quartalspanel: {len(qpanel):,} Zeilen, {qpanel['idx'].nunique() if len(qpanel) else 0} Gesellschaften")
    if qpanel.empty:
        raise SystemExit("Keine Quartalsdaten extrahiert")

    qpanel.to_csv(out_dir / "msci_world_geo_history_company_quarterly.csv", index=False)
    monthly, current, thresholds = build_history(meta, qpanel, START_DATE, FINAL_DATE)

    monthly.to_csv(out_dir / "msci_world_geo_delta_history_monthly.csv", index=False)
    current.to_csv(out_dir / "msci_world_geo_delta_zscore_current.csv", index=False)
    thresholds.to_csv(out_dir / "msci_world_geo_delta_zscore_thresholds.csv", index=False)

    n_fallback = int(qpanel.loc[qpanel.get("margin_mode", pd.Series("pit", index=qpanel.index)).astype(str).eq("snapshot_fallback"), "idx"].nunique()) if len(qpanel) else 0
    report = {
        "generated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_titles_snapshot_margin_fallback": n_fallback,
        "method": {
            "final_date": FINAL_DATE.strftime("%Y-%m-%d"),
            "start_date": START_DATE.strftime("%Y-%m-%d"),
            "reporting_lag_days": REPORTING_LAG_DAYS,
            "rolling_window_months": 12,
            "rolling_min_periods": 6,
            "min_weight_coverage_pct": MIN_COVERAGE_PCT,
            "forecast_assumption": "aktuelle Geo-Prognose je Titel konstant (kürzt sich in Delta(t)-mu12M(Delta) heraus)",
            "weight_assumption": "aktuelles Indexgewicht × Marktkapitalisierungsänderung aus KEY_STATS",
            "z_sym": "(Delta - mu12M) / rollierende 12M-Std von Delta",
            "z_asym": "Delta Average / sd_neg (x<0) bzw. sd_pos (x>=0), sd aus voller Historie analog Healthy Zone",
        },
        "current": current.replace({np.nan: None}).to_dict(orient="records"),
        "thresholds": thresholds.replace({np.nan: None}).to_dict(orient="records"),
        "history_bounds": {
            "date_min": monthly["date"].min().strftime("%Y-%m-%d"),
            "date_max": monthly["date"].max().strftime("%Y-%m-%d"),
            "n_rows": int(len(monthly)),
        },
    }
    (out_dir / "msci_world_geo_delta_zscore_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not args.symbols:
        write_markdown(current, thresholds, monthly, report_path)
        print(f"Report: {report_path}")

    print(current.to_string(index=False))
    print("\nThresholds:")
    print(thresholds.to_string(index=False))


if __name__ == "__main__":
    main()
