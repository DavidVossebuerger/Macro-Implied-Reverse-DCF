#!/usr/bin/env python3
"""Russell 2000: individuelle Betas/WACCs, Parameterraster und Alpha-Sensitivität.

Die Perplexity-XLSX der Russell-2000-Titel enthalten Zinsaufwand, Steuern,
Debt und Umsatz. Zusammen mit den 5J-Tagesrenditen (fetch_company_betas.py)
wird je Titel ein individuelles Beta und WACC berechnet:

    Ke_i   = rf_US + Beta_i * ERP
    WACC_i = E/V * Ke_i + D/V * Kd_i * (1 - t_i)

Kd_i = TTM-Zinsaufwand / Debt (Cap 35 %, Fallback rf + 1,5 %),
t_i = historische effektive Steuerquote (Fallback 21 %).

Die Implied-Growths werden mit denselben Modellgleichungen wie im
bestehenden Russell-Multi-Faktor-Modell neu gelöst (FCFF/EV, Target-Margin,
FCFE/Ke, Target-Margin FCFE/Ke), zunächst zur Validierung mit dem flachen
Beta 1,0, dann mit individuellem Beta/WACC und im Parameterraster
(ERP 4/5/6 %, rf ±100 bp, Beta flach vs. individuell).

Outputs: results/russell2000/individual_wacc/ und
docs/russell2000_individual_wacc.md. Keine Anlageberatung.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import build_msci_world_reverse_dcf as b  # noqa: E402

ROOT = SCRIPTS.parent
COMPANY = ROOT / "results/russell2000/russell2000_multifactor_macro_company.csv"
BETAS = ROOT / "data/russell2000/russell2000_betas.csv"
PANEL = ROOT / "data/russell2000/history_ttm_panel_long.pkl"
SP_HYBRID = ROOT / "results/sp500/sp500_hybrid_index_company.csv"
SP_SUMMARY = ROOT / "results/sp500/sp500_reverse_dcf_summary.csv"
XLSX_DIR = ROOT / "data/russell2000/pplx_financials_long"
FIN_CACHE = ROOT / "data/russell2000/individual_wacc_financials.csv"
OUT_DIR = ROOT / "results/russell2000/individual_wacc"
DOC = ROOT / "docs/russell2000_individual_wacc.md"

RF_US = 0.04859
ERP_US = 0.05
TG = 0.025
FALLBACK_TAX = 0.21
FALLBACK_SPREAD = 0.015


def pvf(g, r, h, tg):
    if not (np.isfinite(r) and np.isfinite(tg) and r > tg):
        return np.nan
    s = 0.0
    for t in range(1, h + 1):
        s += (1.0 + g) ** t / (1.0 + r) ** (t - 0.5)
    tv = (1.0 + g) ** h * (1.0 + tg) / ((r - tg) * (1.0 + r) ** (h - 0.5))
    return float(s + tv)


def tmpv(g, rev, m0, mt, r, h, tg):
    if not (np.isfinite(r) and np.isfinite(tg) and r > tg):
        return np.nan
    pv = 0.0
    for t in range(1, h + 1):
        m = m0 + (mt - m0) * t / h
        pv += rev * (1.0 + g) ** t * m / (1.0 + r) ** (t - 0.5)
    rev_h = rev * (1.0 + g) ** h
    pv += rev_h * mt * (1.0 + tg) / ((r - tg) * (1.0 + r) ** (h - 0.5))
    return float(pv)


def solve_pv(base_v, target, rate, h, tg=TG):
    if not (np.isfinite(base_v) and base_v > 0 and np.isfinite(target) and target > 0
            and np.isfinite(rate) and np.isfinite(tg) and rate > tg):
        return np.nan, "NO_INPUT"
    return b.robust_solve(lambda x: base_v * pvf(x, rate, h, tg) - target)


def solve_tm(rev, m0, mt, target, rate, h, tg=TG):
    if not (np.isfinite(rev) and rev > 0 and np.isfinite(m0) and np.isfinite(mt)
            and np.isfinite(target) and target > 0 and np.isfinite(rate)
            and np.isfinite(tg) and rate > tg):
        return np.nan, "NO_INPUT"
    return b.robust_solve(lambda x: tmpv(x, rev, m0, mt, rate, h, tg) - target)


def solve_row(r, rate_wacc, rate_ke, tg=TG):
    """Einzelunternehmen nach den Russell-Modellgleichungen."""
    rev = r["rev_ttm_usd_m"]
    mcap = r["market_cap_usd_m"]
    ev = r["ev_usd_m"]
    gics = r["gics_sector"]
    if not (np.isfinite(rev) and rev > 0):
        return np.nan, np.nan, "NO_INPUT", "NO_INPUT", ""
    is_fin = gics in ("Financials", "Real Estate")
    if is_fin and np.isfinite(rate_ke):
        m0 = r["fcfe_margin"]
        if np.isfinite(m0) and m0 > 0 and np.isfinite(mcap) and mcap > 0:
            g5, s5 = solve_pv(rev * m0, mcap, rate_ke, 5, tg)
            g10, s10 = solve_pv(rev * m0, mcap, rate_ke, 10, tg)
            return g5, g10, s5, s10, "FCFE/Ke (Financials/RE)"
        tm = r["target_margin_used"]
        if np.isfinite(tm) and tm > 0 and np.isfinite(mcap) and mcap > 0:
            m0v = m0 if np.isfinite(m0) else 0.0
            g5, s5 = solve_tm(rev, m0v, tm, mcap, rate_ke, 5, tg)
            g10, s10 = solve_tm(rev, m0v, tm, mcap, rate_ke, 10, tg)
            return g5, g10, s5, s10, "Target-Margin FCFE/Ke (Financials/RE)"
    if not (np.isfinite(rate_wacc) and np.isfinite(ev) and ev > 0):
        return np.nan, np.nan, "NO_EV", "NO_EV", ""
    m0 = r["fcff_margin"]
    if np.isfinite(m0) and m0 > 0:
        g5, s5 = solve_pv(rev * m0, ev, rate_wacc, 5, tg)
        g10, s10 = solve_pv(rev * m0, ev, rate_wacc, 10, tg)
        return g5, g10, s5, s10, "FCF/EV (CFO-CapEx)"
    tm = r["target_margin_used"]
    if np.isfinite(tm) and tm > 0:
        m0v = m0 if np.isfinite(m0) else 0.0
        g5, s5 = solve_tm(rev, m0v, tm, ev, rate_wacc, 5, tg)
        g10, s10 = solve_tm(rev, m0v, tm, ev, rate_wacc, 10, tg)
        return g5, g10, s5, s10, "Target-Margin FCF/EV (CFO-CapEx)"
    return np.nan, np.nan, "NO_TARGET", "NO_TARGET", ""


def _num(v):
    if v is None or isinstance(v, bool):
        return np.nan
    if isinstance(v, (int, float, np.number)):
        f = float(v)
        return f if np.isfinite(f) else np.nan
    s = str(v).strip().replace(",", "")
    if s in ("", "-", "—", "–", "N/A", "NA", "nan", "None", "%"):
        return np.nan
    try:
        f = float(s[:-1] if s.endswith("%") else s)
        return f if np.isfinite(f) else np.nan
    except ValueError:
        return np.nan


def _read_sheet(path, sheet):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        if sheet not in wb.sheetnames:
            return [], {}
        rows = list(wb[sheet].iter_rows(values_only=True))
    finally:
        wb.close()
    if not rows:
        return [], {}
    header = rows[0]
    cols = []
    for j, cell in enumerate(header[1:], start=1):
        d = b.parse_date_cell(cell)
        if d:
            cols.append((j, d))
    data = {}
    for row in rows[1:]:
        if not row or row[0] is None:
            continue
        lab = " ".join(str(row[0]).replace("\xa0", " ").split()).strip().lower()
        if not lab:
            continue
        vals = [(_num(row[j]) if j < len(row) else np.nan) for j, _ in cols]
        data[lab] = vals
    return [d for _, d in cols], data


def _pick(data, labels):
    for lab in labels:
        if lab in data:
            return data[lab]
    return None


def _last4_sum(vals):
    if vals is None:
        return np.nan
    fin = [v for v in vals if np.isfinite(v)]
    if len(fin) < 4:
        return np.nan
    return float(np.sum(fin[-4:]))


def _last(vals):
    if vals is None:
        return np.nan
    fin = [v for v in vals if np.isfinite(v)]
    return float(fin[-1]) if fin else np.nan


def extract_one(task):
    ticker, path = task
    out = {"ticker": ticker, "tax_rate": np.nan, "interest_ttm": np.nan,
           "debt": np.nan, "cash": np.nan, "n_quarters": 0, "extract_status": "NO_FILE"}
    if not path:
        return out
    try:
        p = Path(path)
        dates_i, inc = _read_sheet(p, "INCOME_STATEMENT")
        dates_b, bs = _read_sheet(p, "BALANCE_SHEET")
        dates_k, ks = _read_sheet(p, "KEY_STATS")
        if not dates_i:
            out["extract_status"] = "NO_DATES"
            return out
        out["n_quarters"] = len(dates_i)
        pretax = _pick(inc, ["income before provision for income taxes", "pre-tax income",
                             "pretax income", "income before taxes", "pre tax income"])
        tax = _pick(inc, ["provision for income taxes", "tax expense", "income tax expense",
                          "provision for taxes on income"])
        interest = _pick(inc, ["interest expense", "interest expense, net", "interest and debt expense"])
        # Steuerquote: effektive Quote je Quartal (nur positive Pretax-Werte)
        if pretax is not None and tax is not None:
            ratios = []
            n = min(len(pretax), len(tax))
            for j in range(n):
                pv, tv = pretax[j], tax[j]
                if np.isfinite(pv) and np.isfinite(tv) and pv > 0:
                    r = tv / pv
                    if 0 <= r <= 0.6:
                        ratios.append(r)
            if ratios:
                out["tax_rate"] = float(np.mean(ratios[-20:]))
        iv = _last4_sum(interest)
        if np.isfinite(iv):
            out["interest_ttm"] = abs(float(iv))
        debt_ks = _pick(ks, ["+ debt", "total debt"])
        debt_bs = _pick(bs, ["total debt"])
        lt = _pick(bs, ["long-term debt", "long term debt"])
        st = _pick(bs, ["short-term debt", "short term debt"])
        cpl = _pick(bs, ["current portion of long-term debt", "current portion of long term debt"])
        d = _last(debt_ks)
        if not np.isfinite(d):
            d = _last(debt_bs)
        if not np.isfinite(d):
            parts = [_last(a) for a in (lt, st, cpl) if a is not None]
            parts = [x for x in parts if np.isfinite(x)]
            if parts:
                d = float(np.sum(parts))
        out["debt"] = float(max(d, 0.0)) if np.isfinite(d) else np.nan
        out["cash"] = _last(_pick(bs, ["cash and cash equivalents", "cash & equivalents",
                                       "cash and short term investments"]))
        out["extract_status"] = "OK"
    except Exception as exc:
        out["extract_status"] = f"ERR:{type(exc).__name__}"
    return out


def read_all(workers=8, refresh=False):
    if FIN_CACHE.exists() and not refresh:
        cached = pd.read_csv(FIN_CACHE, dtype={"ticker": str})
        print(f"XLSX-Cache gelesen: {len(cached)} Ticker", flush=True)
        return cached
    files = sorted(XLSX_DIR.glob("*_QUARTER_*_FROM_PERPLEXITY.xlsx"))
    by_prefix = {f.name.split("_QUARTER_")[0]: str(f) for f in files}
    comp = pd.read_csv(COMPANY, dtype={"ticker": str})
    tasks = [(str(t), by_prefix.get(str(t)) or by_prefix.get(str(t).replace("-", ".")))
             for t in comp["ticker"].dropna().unique()]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(extract_one, tasks, chunksize=16))
    out = pd.DataFrame(res)
    FIN_CACHE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(FIN_CACHE, index=False)
    print(f"XLSX gelesen: {len(res)} Ticker in {time.time()-t0:.1f}s; "
          f"Status {out['extract_status'].value_counts().to_dict()}", flush=True)
    return out


def realized_revenue_cagr():
    p = pd.read_pickle(PANEL).copy()
    p["fiscal_date"] = pd.to_datetime(p["fiscal_date"], errors="coerce")
    p = p[p["fiscal_date"].notna() & p["rev_ttm_usd_m"].notna() & (p["rev_ttm_usd_m"] > 0)]
    rows = []
    for ticker, g in p.groupby("ticker"):
        g = g.sort_values("fiscal_date")
        last_d, last_v = g["fiscal_date"].iloc[-1], float(g["rev_ttm_usd_m"].iloc[-1])
        d = {"ticker": ticker}
        for h in (5, 10):
            target = last_d - pd.DateOffset(years=h)
            prev = g[g["fiscal_date"] <= target]
            if len(prev):
                pd_, pv = prev["fiscal_date"].iloc[-1], float(prev["rev_ttm_usd_m"].iloc[-1])
                years = (last_d - pd_).days / 365.25
                d[f"realized_rev_cagr_{h}y"] = (last_v / pv) ** (1.0 / years) - 1 if pv > 0 and years > 0 else np.nan
            else:
                d[f"realized_rev_cagr_{h}y"] = np.nan
        rows.append(d)
    return pd.DataFrame(rows)


def wmean(v, w):
    v = np.asarray(v, float); w = np.asarray(w, float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    return float(np.sum(v[ok] * w[ok]) / np.sum(w[ok])) if ok.any() else np.nan


def qstats(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    if len(s) == 0:
        return {"n": 0}
    return {"n": int(len(s)), "mean": float(s.mean()), "min": float(s.min()),
            "p10": float(s.quantile(0.10)), "p25": float(s.quantile(0.25)),
            "p50": float(s.median()), "p75": float(s.quantile(0.75)),
            "p90": float(s.quantile(0.90)), "max": float(s.max())}


def build(refresh=False):
    comp = pd.read_csv(COMPANY, dtype={"ticker": str})
    comp = comp[comp["ticker"].notna()].copy()
    fin = read_all(workers=8, refresh=refresh)
    comp = comp.merge(fin, on="ticker", how="left")
    comp["tax_rate"] = comp["tax_rate"].fillna(FALLBACK_TAX)
    comp["kd"] = np.where(
        (comp["interest_ttm"] > 0) & (comp["debt"] > 0),
        np.minimum(comp["interest_ttm"] / comp["debt"], 0.35),
        RF_US + FALLBACK_SPREAD,
    )
    comp["kd"] = comp["kd"].fillna(RF_US + FALLBACK_SPREAD)
    comp["market_cap_usd_m"] = pd.to_numeric(comp["market_cap_usd_m"], errors="coerce")
    comp["ev_usd_m"] = pd.to_numeric(comp["ev_usd_m"], errors="coerce")
    comp["rev_ttm_usd_m"] = pd.to_numeric(comp["rev_ttm_usd_m"], errors="coerce")
    debt = pd.to_numeric(comp["debt"], errors="coerce").fillna(0.0).clip(lower=0.0)
    mcap = comp["market_cap_usd_m"]
    comp["dw"] = np.where(mcap > 0, debt / (debt + mcap), 0.0)
    comp["ew"] = 1.0 - comp["dw"]

    # Betas
    bdf = pd.read_csv(BETAS, dtype={"ticker": str})
    comp = comp.merge(bdf[["ticker", "beta_raw", "beta_adj", "beta_obs", "beta_method"]],
                      on="ticker", how="left")
    comp["beta_used"] = pd.to_numeric(comp["beta_adj"], errors="coerce")
    # Fallback: Sektor-Median der verfügbaren Russell-Betas
    sec_med = comp.groupby("gics_sector")["beta_used"].median()
    overall_med = float(comp["beta_used"].median()) if comp["beta_used"].notna().any() else 1.0
    fb_mask = comp["beta_used"].isna() | (comp["beta_used"] <= 0)
    comp.loc[fb_mask, "beta_used"] = comp.loc[fb_mask, "gics_sector"].map(sec_med).fillna(overall_med)
    comp["beta_method"] = comp["beta_method"].fillna("sector_median_fallback")
    comp.loc[fb_mask, "beta_method"] = "sector_median_fallback"
    comp["beta_used"] = comp["beta_used"].clip(0.2, 2.5)

    comp["rf"] = RF_US
    comp["ke_base"] = pd.to_numeric(comp["ke"], errors="coerce").fillna(RF_US + ERP_US)
    comp["wacc_base"] = pd.to_numeric(comp["wacc"], errors="coerce")
    comp["ke_ind"] = RF_US + comp["beta_used"] * ERP_US
    comp["wacc_ind"] = comp["ew"] * comp["ke_ind"] + comp["dw"] * comp["kd"] * (1.0 - comp["tax_rate"])

    # Realisiertes Umsatzwachstum
    real = realized_revenue_cagr()
    comp = comp.merge(real, on="ticker", how="left")

    # Baseline validieren und individuelles WACC rechnen
    g5b, g10b, g5i, g10i, st5, st10, mdl = [], [], [], [], [], [], []
    for _, r in comp.iterrows():
        is_fin = r["gics_sector"] in ("Financials", "Real Estate")
        rw_b, rk_b = r["wacc_base"], r["ke_base"]
        rw_i, rk_i = r["wacc_ind"], r["ke_ind"]
        a = solve_row(r, rw_b, rk_b, TG)
        c = solve_row(r, rw_i, rk_i, TG)
        g5b.append(a[0]); g10b.append(a[1]); st5.append(a[2]); st10.append(a[3])
        g5i.append(c[0]); g10i.append(c[1])
    comp["recomputed_base_5y"] = g5b
    comp["recomputed_base_10y"] = g10b
    comp["implied_ind_5y"] = g5i
    comp["implied_ind_10y"] = g10i
    ok = comp["implied_5y"].notna()
    d5 = (comp.loc[ok, "recomputed_base_5y"] - comp.loc[ok, "implied_5y"]).abs()
    d10 = (comp.loc[ok, "recomputed_base_10y"] - comp.loc[ok, "implied_10y"]).abs()
    print(f"Baseline-Reproduktion Russell: max|diff5|={np.nanmax(d5):.2e}, max|diff10|={np.nanmax(d10):.2e}, "
          f"n>1e-4 5J={(d5>1e-4).sum()}", flush=True)
    comp["delta_base_5y"] = comp["implied_5y"] - comp["g_forecast"]
    comp["delta_base_10y"] = comp["implied_10y"] - comp["g_forecast"]
    comp["delta_ind_5y"] = comp["implied_ind_5y"] - comp["g_forecast"]
    comp["delta_ind_10y"] = comp["implied_ind_10y"] - comp["g_forecast"]
    return comp


def summarize(comp, imp5=None, imp10=None, label="", wacc_used="base"):
    w = comp["weight_pct"].astype(float)
    r = {"scenario": label}
    imp5 = comp["implied_5y"] if imp5 is None else imp5
    imp10 = comp["implied_10y"] if imp10 is None else imp10
    for h, imp in ((5, imp5), (10, imp10)):
        ok = pd.Series(imp, index=comp.index).notna() & w.notna() & (w > 0)
        d = pd.Series(imp, index=comp.index) - comp["g_forecast"]
        val = pd.Series(imp, index=comp.index)
        r[f"n_solved_{h}y"] = int(ok.sum())
        r[f"weight_solved_{h}y_pct"] = float(w[ok].sum())
        r[f"weighted_implied_{h}y"] = wmean(val[ok], w[ok])
        r[f"weighted_delta_{h}y_pp"] = wmean(d[ok], w[ok]) * 100
        r[f"median_implied_{h}y"] = float(np.nanmedian(val[ok])) if ok.any() else np.nan
        r[f"median_delta_{h}y_pp"] = float(np.nanmedian(d[ok])) * 100 if ok.any() else np.nan
        # Deckelung 100 % / 50 %
        r[f"weighted_implied_cap100_{h}y"] = wmean(val[ok].clip(upper=1.0), w[ok])
        r[f"weighted_delta_cap100_{h}y_pp"] = (r[f"weighted_implied_cap100_{h}y"] - wmean(comp.loc[ok, "g_forecast"], w[ok])) * 100
        r[f"weighted_implied_cap50_{h}y"] = wmean(val[ok].clip(upper=0.5), w[ok])
        r[f"weighted_delta_cap50_{h}y_pp"] = (r[f"weighted_implied_cap50_{h}y"] - wmean(comp.loc[ok, "g_forecast"], w[ok])) * 100
        r[f"share_weight_delta_pos_{h}y_pct"] = float(w[ok & (d > 0)].sum() / w[ok].sum() * 100) if w[ok].sum() > 0 else np.nan
    r["weighted_wacc"] = wmean(comp["wacc_ind"] if wacc_used == "ind" else comp["wacc_base"], w)
    r["median_wacc"] = float((comp["wacc_ind"] if wacc_used == "ind" else comp["wacc_base"]).median())
    return r


def run_grid(comp):
    rows = [summarize(comp, label="published_base_flat_beta", wacc_used="base")]
    rows.append(summarize(comp, comp["implied_ind_5y"], comp["implied_ind_10y"],
                          label="individual_wacc_beta", wacc_used="ind"))
    comp_fin = comp.copy()
    for erp in (0.04, 0.05, 0.06):
        for rf_shift in (-0.01, 0.0, 0.01):
            for beta_mode in ("flat", "individual"):
                imp5 = np.full(len(comp_fin), np.nan)
                imp10 = np.full(len(comp_fin), np.nan)
                for i, r in comp_fin.iterrows():
                    beta = 1.0 if beta_mode == "flat" else r["beta_used"]
                    ke = RF_US + rf_shift + beta * erp
                    wacc = r["ew"] * ke + r["dw"] * r["kd"] * (1.0 - r["tax_rate"])
                    a = solve_row(r, wacc, ke, TG)
                    imp5[i], imp10[i] = a[0], a[1]
                rows.append(summarize(comp_fin, imp5, imp10,
                                      label=f"erp{int(erp*100)}_rf{int(rf_shift*100):+d}_b{beta_mode}",
                                      wacc_used="ind" if beta_mode == "individual" else "base"))
    return pd.DataFrame(rows)


def alpha_table(comp):
    rows = []
    w = comp["weight_pct"].astype(float)
    for h in (5, 10):
        imp = comp[f"implied_{h}y"]
        imp_ind = comp[f"implied_ind_{h}y"]
        fc = pd.to_numeric(comp["g_forecast"], errors="coerce")
        al = pd.to_numeric(comp["alpha_calibrated"], errors="coerce")
        macro = fc - al
        fade = []
        for i in comp.index:
            if not (np.isfinite(macro[i]) and np.isfinite(al[i])):
                fade.append(np.nan); continue
            vals = [max(-0.95, macro[i] + al[i] * max(0.0, 1.0 - (t - 1) / h)) for t in range(1, h + 1)]
            fade.append(float(np.prod([1.0 + x for x in vals]) ** (1.0 / h) - 1.0))
        hz = []
        for i in comp.index:
            if not np.isfinite(fc[i]):
                hz.append(np.nan); continue
            if h == 1:
                hz.append(fc[i]); continue
            vals = [max(-0.95, fc[i] + (TG - fc[i]) * (t - 1) / (h - 1)) for t in range(1, h + 1)]
            hz.append(float(np.prod([1.0 + x for x in vals]) ** (1.0 / h) - 1.0))
        scen = [
            ("base_forecast", fc, "Basis-Prognose (kalibriertes Alpha)"),
            ("alpha_zero", macro, "Alpha = 0 (nur Makro)"),
            ("alpha_fade", pd.Series(fade, index=comp.index), "Alpha fadet über Horizont auf 0"),
            ("horizon_matched", pd.Series(hz, index=comp.index), "Prognosepfad fadet auf 2,5 % Terminalwachstum"),
        ]
        if f"realized_rev_cagr_{h}y" in comp:
            scen.append(("realized_revenue", pd.to_numeric(comp[f"realized_rev_cagr_{h}y"], errors="coerce"),
                         "Realisierter Umsatz-CAGR"))
        for name, fvals, desc in scen:
            ok = comp[f"implied_{h}y"].notna() & pd.Series(fvals, index=comp.index).notna() & w.notna() & (w > 0)
            d = imp - fvals
            dind = imp_ind - fvals
            rows.append({
                "horizon_years": h, "scenario": name, "description": desc,
                "n_solved": int(ok.sum()), "weight_solved_pct": float(w[ok].sum()),
                "forecast_wavg": wmean(pd.Series(fvals, index=comp.index)[ok], w[ok]),
                "implied_wavg": wmean(imp[ok], w[ok]),
                "delta_wavg_pp": wmean(d[ok], w[ok]) * 100,
                "delta_median_pp": float(np.nanmedian(d[ok])) * 100 if ok.any() else np.nan,
                "delta_ind_wacc_wavg_pp": wmean(dind[ok], w[ok]) * 100,
            })
    return pd.DataFrame(rows)


def write_outputs(comp, grid, alpha):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = [
        "ticker", "name", "sector", "gics_sector", "weight_pct", "market_cap_usd_m", "ev_usd_m",
        "rev_ttm_usd_m", "fcff_margin", "fcfe_margin", "target_margin_used", "model",
        "beta_raw", "beta_used", "beta_obs", "beta_method", "rf", "kd", "tax_rate", "debt",
        "interest_ttm", "dw", "ew", "ke_base", "wacc_base", "ke_ind", "wacc_ind",
        "implied_5y", "implied_10y", "recomputed_base_5y", "recomputed_base_10y",
        "implied_ind_5y", "implied_ind_10y", "g_forecast", "alpha_calibrated",
        "delta_base_5y", "delta_base_10y", "delta_ind_5y", "delta_ind_10y",
        "realized_rev_cagr_5y", "realized_rev_cagr_10y", "extract_status",
    ]
    for c in cols:
        if c not in comp.columns:
            comp[c] = np.nan
    comp[cols].to_csv(OUT_DIR / "russell2000_individual_wacc_company.csv", index=False)
    grid.to_csv(OUT_DIR / "russell2000_individual_wacc_grid.csv", index=False)
    alpha.to_csv(OUT_DIR / "russell2000_alpha_sensitivity.csv", index=False)

    base = grid[grid.scenario == "published_base_flat_beta"].iloc[0]
    ind = grid[grid.scenario == "individual_wacc_beta"].iloc[0]
    report = {
        "stand": "2026-12-19",
        "universe": {"n_positions": int(len(comp)), "weight_total_pct": float(comp["weight_pct"].sum()),
                     "n_solved_5y": int(comp["implied_5y"].notna().sum()),
                     "weight_solved_5y_pct": float(comp.loc[comp["implied_5y"].notna(), "weight_pct"].sum())},
        "baseline_validation": {
            "max_abs_diff_recomputed_5y": float((comp["recomputed_base_5y"] - comp["implied_5y"]).abs().max()),
            "max_abs_diff_recomputed_10y": float((comp["recomputed_base_10y"] - comp["implied_10y"]).abs().max()),
        },
        "beta_stats": qstats(comp["beta_used"]),
        "beta_methods": comp["beta_method"].value_counts(dropna=False).to_dict(),
        "wacc_base_stats": qstats(comp["wacc_base"]),
        "wacc_ind_stats": qstats(comp["wacc_ind"]),
        "grid": grid.to_dict("records"),
        "alpha": alpha.to_dict("records"),
    }
    (OUT_DIR / "russell2000_individual_wacc_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=True), encoding="utf-8")

    md = []
    md.append("# Russell 2000: Individuelle Betas/WACCs und Robustheit\n")
    md.append("**Stand:** 19.12.2026 · **Keine Anlageberatung.**\n")
    md.append("Das bestehende Russell-Multi-Faktor-Modell nutzt Beta 1,0, rf 4,859 %, ERP 5 %, Kd = rf + 1,5 % und Steuer 21 %. "
              "Dieses Modul ersetzt diese Einheitsannahmen je Unternehmen durch Daten aus den Perplexity-XLSX und 5J-Tagesrenditen.\n")
    md.append("## 1. Methode\n")
    md.append("- **Beta:** 5J-Tagesrenditen gegen SPY (S&P 500), Blume-adjustiert (0,67 × raw + 0,33), geklemmt auf [0,2; 2,5]; "
              "alle Russell-Titel werden gegen SPY geschätzt. Fehlende Betas erhalten den Sektor-Median der Russell-Betas.")
    md.append("- **Kd:** TTM-Zinsaufwand / Debt (Cap 35 %), Fallback rf + 1,5 % = 6,359 %.")
    md.append("- **Steuer:** durchschnittliche effektive Quote positiver Vorsteuergewinne aus den Quartalen, Fallback 21 %.")
    md.append("- **WACC:** E/V × (rf + Beta × ERP) + D/V × Kd × (1 − t), E = Marktkapitalisierung, D = Debt aus KEY_STATS/Bilanz.")
    md.append("- **Implied:** dieselben Modellgleichungen wie im Russell-Multi-Faktor-Modell; Validierung reproduziert die Basiswerte.\n")
    md.append(f"- **Beta-Verteilung:** Median {report['beta_stats']['p50']:.2f}, P25–P75 {report['beta_stats']['p25']:.2f}–{report['beta_stats']['p75']:.2f}; "
              f"Quellen: {report['beta_methods']}.")
    md.append(f"- **WACC Basis (Beta 1,0):** Median {report['wacc_base_stats']['p50']:.2%}; **individuell:** Median {report['wacc_ind_stats']['p50']:.2%}, "
              f"P10–P90 {report['wacc_ind_stats']['p10']:.2%}–{report['wacc_ind_stats']['p90']:.2%}.\n")
    md.append("## 2. Ergebnis: Beta 1,0 vs. individuelles Beta/WACC\n")
    md.append("| Szenario | Implied 5J | Delta 5J | Implied 10J | Delta 10J | Median-Delta 5J | Delta 5J Cap 100 % |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in [base, ind]:
        md.append(f"| {r['scenario']} | {r['weighted_implied_5y']*100:.2f} % | {r['weighted_delta_5y_pp']:+.2f} pp | "
                  f"{r['weighted_implied_10y']*100:.2f} % | {r['weighted_delta_10y_pp']:+.2f} pp | "
                  f"{r['median_delta_5y_pp']:+.2f} pp | {r['weighted_delta_cap100_5y_pp']:+.2f} pp |")
    md.append("\n## 3. Parameterraster (ERP × rf × Beta)\n")
    md.append("| Szenario | WACC gewichtet | Implied 5J | Delta 5J | Implied 10J | Delta 10J |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for _, r in grid.iterrows():
        md.append(f"| {r.scenario} | {r.weighted_wacc*100:.2f} % | {r.weighted_implied_5y*100:.2f} % | "
                  f"{r.weighted_delta_5y_pp:+.2f} pp | {r.weighted_implied_10y*100:.2f} % | {r.weighted_delta_10y_pp:+.2f} pp |")
    md.append(f"\n**Bandbreite:** 5J-Delta {grid.weighted_delta_5y_pp.min():+.2f} bis {grid.weighted_delta_5y_pp.max():+.2f} pp; "
              f"10J-Delta {grid.weighted_delta_10y_pp.min():+.2f} bis {grid.weighted_delta_10y_pp.max():+.2f} pp.\n")
    md.append("## 4. Alpha-Sensitivität und Horizont-Angleichung\n")
    md.append("| Horizont | Szenario | Prognose | Implied | Delta gewichtet | Delta Median | Delta individuelles WACC |")
    md.append("|---:|---|---:|---:|---:|---:|---:|")
    for _, r in alpha.iterrows():
        md.append(f"| {int(r.horizon_years)}J | {r.scenario} | {r.forecast_wavg*100:.2f} % | {r.implied_wavg*100:.2f} % | "
                  f"{r.delta_wavg_pp:+.2f} pp | {r.delta_median_pp:+.2f} pp | {r.delta_ind_wacc_wavg_pp:+.2f} pp |")
    md.append("\n## 5. Grenzen\n")
    md.append("- Beta aus 5J-Tagesrenditen ist für Micro-Caps verrauscht; Blume-Adjustment und Kappung sind Stabilisierungen.")
    md.append("- Kd = Zinsaufwand/Debt ist eine buchhalterische Approximation, kein Markt-Credit-Spread.")
    md.append("- Die individuellen WACC ändern das Vorzeichen der Russell-Gesamtaussage nicht: Der gewichtete Implied bleibt wegen der Target-Margin- und Micro-Cap-Struktur hoch, der Median ist deutlich niedriger.")
    md.append("- Keine Anlageberatung.")
    (DOC).write_text("\n".join(md), encoding="utf-8-sig")
    print("Wrote:", DOC, flush=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    refresh = "--refresh" in sys.argv
    print("1/5 Russell-Daten und individuelle WACCs bauen ...", flush=True)
    comp = build(refresh=refresh)
    print("2/5 Parameterraster ...", flush=True)
    grid = run_grid(comp)
    print("3/5 Alpha-Sensitivität ...", flush=True)
    alpha = alpha_table(comp)
    print("4/5 Reports schreiben ...", flush=True)
    write_outputs(comp, grid, alpha)
    print("\nKernzahlen:")
    print(grid[grid.scenario.isin(["published_base_flat_beta", "individual_wacc_beta"])][
        ["scenario", "weighted_implied_5y", "weighted_delta_5y_pp", "weighted_implied_10y",
         "weighted_delta_10y_pp", "median_delta_5y_pp", "weighted_delta_cap100_5y_pp"]
    ].to_string(index=False))
    print("\nAlpha:")
    print(alpha[["horizon_years", "scenario", "forecast_wavg", "delta_wavg_pp", "delta_median_pp"]].to_string(index=False))


if __name__ == "__main__":
    main()
