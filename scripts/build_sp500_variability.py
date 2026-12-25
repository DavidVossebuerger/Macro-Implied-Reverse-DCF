#!/usr/bin/env python3
"""S&P 500: Alpha-Sensitivität, Horizont-Angleichung und Parameterraster.

Nutzt das bestehende S&P-500-Hybridmodell (individuelle Betas/WACCs sind dort
bereits enthalten) und das Multi-Faktor-Modell. Neu berechnet werden:
- Alpha = 0 / Alpha-Fade / Horizont-gewichtete Prognose / realisierter
  Umsatz-CAGR im Vergleich zum Implied;
- Parameterraster über ERP (4/5/6 %), rf (±100 bp), Beta (1,0 vs. individuell),
  Terminal Growth (2,5 % vs. Sektor) und Terminalmarge (aktuell vs. Sektor-
  Median);
- Bootstrap-Konfidenzintervalle und Fallback-Ausweis (GICS-Fallback).

Outputs: results/sp500/variability/ und docs/sp500_variability.md.
Keine Anlageberatung.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import build_msci_world_geo_variability as mv  # noqa: E402

ROOT = SCRIPTS.parent
HYBRID = ROOT / "results/sp500/sp500_hybrid_index_company.csv"
SUMMARY = ROOT / "results/sp500/sp500_reverse_dcf_summary.csv"
MF = ROOT / "results/multifactor_macro/sp500_multifactor_macro_company.csv"
HYB_SUMMARY = ROOT / "results/sp500/sp500_hybrid_index_summary.csv"
PANEL = ROOT / "data/sp500/history_ttm_panel_long.pkl"
MSCI_TERMINAL = ROOT / "results/msci_world/variability/msci_world_individual_wacc_company.csv"
OUT_DIR = ROOT / "results/sp500/variability"
DOC = ROOT / "docs/sp500_variability.md"
TG = 0.025
RF_US = 0.04859


def build():
    h = pd.read_csv(HYBRID, dtype={"ticker": str})
    s = pd.read_csv(SUMMARY, dtype={"ticker": str})
    mf = pd.read_csv(MF, dtype={"ticker": str})
    h = h.merge(s[["ticker", "beta", "beta_obs", "rf", "erp", "ke", "kd", "tax_rate_base",
                   "total_debt_usd_m", "market_cap_usd_m"]].rename(columns={
                       "ke": "ke_sum", "market_cap_usd_m": "mcap_sum"}),
                on="ticker", how="left")
    h = h.merge(mf[["ticker", "g_forecast", "alpha_calibrated", "method", "gics_fallback_share",
                     "w_consumer_pce", "w_b2b_tech", "w_industrials_gfcf", "w_other"]],
                on="ticker", how="left")

    df = pd.DataFrame(index=h.index)
    df["ticker"] = h["ticker"]
    df["company"] = h["company"]
    df["sector"] = h["sector"]
    df["weight_pct"] = pd.to_numeric(h["weight_pct"], errors="coerce")
    df["model"] = h["model"]
    df["base_rev"] = pd.to_numeric(h["base_revenue_ttm_usd_m"], errors="coerce")
    df["base_fcff"] = pd.to_numeric(h["base_fcff_usd_m"], errors="coerce")
    df["base_fcfe"] = pd.to_numeric(h["base_fcfe_usd_m"], errors="coerce")
    df["payout_base"] = pd.to_numeric(h["payout_base_usd_m"], errors="coerce")
    df["net_income"] = np.nan
    df["fcf_margin"] = pd.to_numeric(h["fcf_margin_base"], errors="coerce")
    df["fcfe_margin"] = pd.to_numeric(h["fcfe_margin_base"], errors="coerce")
    df["target_margin"] = pd.to_numeric(h["target_margin"], errors="coerce")
    df["target_margin_median"] = pd.to_numeric(h["target_margin_median"], errors="coerce")
    df["mcap"] = pd.to_numeric(h["market_cap_usd_m"], errors="coerce")
    df["ev"] = pd.to_numeric(h["ev_usd_m"], errors="coerce")
    df["implied_5y"] = pd.to_numeric(h["g_5y"], errors="coerce")
    df["implied_10y"] = pd.to_numeric(h["g_10y"], errors="coerce")
    df["ke"] = pd.to_numeric(h["ke"], errors="coerce")
    df["wacc"] = pd.to_numeric(h["wacc"], errors="coerce")
    df["rate_base"] = np.where(df["model"].isin(mv.FCFE_MODELS | mv.DDM_MODELS), df["ke"], df["wacc"])
    df["beta_used"] = pd.to_numeric(h["beta"], errors="coerce").fillna(1.0).clip(0.2, 2.5)
    df["beta_raw"] = pd.to_numeric(h["beta"], errors="coerce")
    df["beta_obs"] = pd.to_numeric(h["beta_obs"], errors="coerce")
    df["rf"] = pd.to_numeric(h["rf"], errors="coerce").fillna(RF_US)
    df["kd"] = pd.to_numeric(h["kd"], errors="coerce").fillna(RF_US + 0.015).clip(0.0, 0.35)
    df["tax_rate"] = pd.to_numeric(h["tax_rate_base"], errors="coerce").fillna(0.21)
    df["debt"] = pd.to_numeric(h["total_debt_usd_m"], errors="coerce").fillna(0.0).clip(lower=0.0)
    df["erp_base"] = 0.05
    df["is_sp500"] = True
    df["g_forecast"] = pd.to_numeric(h["g_forecast"], errors="coerce")
    df["alpha_calibrated"] = pd.to_numeric(h["alpha_calibrated"], errors="coerce")
    df["mf_method"] = h["method"]
    df["gics_fallback_share"] = pd.to_numeric(h["gics_fallback_share"], errors="coerce")

    dw = np.full(len(df), np.nan)
    for i in df.index:
        mc, debt = df.at[i, "mcap"], df.at[i, "debt"]
        ke, kd, tax, wacc = df.at[i, "ke"], df.at[i, "kd"], df.at[i, "tax_rate"], df.at[i, "wacc"]
        if np.isfinite(mc) and mc > 0 and np.isfinite(debt):
            d = max(debt, 0.0) / (max(debt, 0.0) + mc)
            if np.isfinite(kd) and np.isfinite(tax) and np.isfinite(ke) and np.isfinite(wacc):
                if abs((1 - d) * ke + d * kd * (1 - tax) - wacc) > 0.0025:
                    den = ke - kd * (1 - tax)
                    if abs(den) > 1e-9:
                        d = float(np.clip((ke - wacc) / den, 0.0, 1.0))
            dw[i] = d
    df["dw"] = dw
    df["ew"] = 1.0 - df["dw"]
    df["ke_ind"] = df["rf"] + df["beta_used"] * df["erp_base"]
    df["wacc_ind"] = df["ew"] * df["ke_ind"] + df["dw"] * df["kd"] * (1.0 - df["tax_rate"])
    df["rate_ind"] = np.where(df["model"].isin(mv.FCFE_MODELS | mv.DDM_MODELS), df["ke_ind"], df["wacc_ind"])

    # Sektor-Terminalmarge
    ff_pos = df[~df["model"].isin(mv.FCFE_MODELS | mv.DDM_MODELS) & df["fcf_margin"].gt(0)]
    sec_ff = ff_pos.groupby("sector")["fcf_margin"].median()
    fcfe_pos = df[df["model"].isin(mv.FCFE_MODELS) & df["fcfe_margin"].gt(0)]
    sec_fcfe = fcfe_pos.groupby("sector")["fcfe_margin"].median()
    df["sec_margin_ff"] = df["sector"].map(sec_ff).fillna(float(ff_pos["fcf_margin"].median()))
    df["sec_margin_fcfe"] = df["sector"].map(sec_fcfe).fillna(float(fcfe_pos["fcfe_margin"].median()))

    # Sektor-tg aus MSCI-Sektor-Tabelle (falls vorhanden), sonst 2,5 %
    tg_map = {}
    if MSCI_TERMINAL.exists():
        m = pd.read_csv(MSCI_TERMINAL)
        if "tg_sector" in m.columns and "sector" in m.columns:
            tg_map = m.groupby("sector")["tg_sector"].median().to_dict()
    df["tg_sector"] = df["sector"].map(tg_map).fillna(TG)
    cap = np.minimum(0.035, np.maximum(0.005, df["rf"] - 0.005))
    df["tg_sector"] = np.clip(df["tg_sector"].to_numpy(float), 0.005, cap.to_numpy(float))

    # Realisiertes Umsatzwachstum aus dem S&P-Langpanel
    panel = pd.read_pickle(PANEL).copy()
    panel["fiscal_date"] = pd.to_datetime(panel["fiscal_date"], errors="coerce")
    panel = panel[panel["fiscal_date"].notna() & panel["rev_ttm_usd_m"].notna() & (panel["rev_ttm_usd_m"] > 0)]
    real = {}
    for t, g in panel.groupby("ticker"):
        g = g.sort_values("fiscal_date")
        last_d, last_v = g["fiscal_date"].iloc[-1], float(g["rev_ttm_usd_m"].iloc[-1])
        rec = {}
        for hh in (5, 10):
            target = last_d - pd.DateOffset(years=hh)
            prev = g[g["fiscal_date"] <= target]
            if len(prev):
                pd_, pv = prev["fiscal_date"].iloc[-1], float(prev["rev_ttm_usd_m"].iloc[-1])
                yrs = (last_d - pd_).days / 365.25
                rec[f"hist_rev_cagr_{hh}y"] = (last_v / pv) ** (1.0 / yrs) - 1 if pv > 0 and yrs > 0 else np.nan
        real[str(t)] = rec
    for hh in (5, 10):
        df[f"hist_rev_cagr_{hh}y"] = df["ticker"].map(lambda t: real.get(str(t), {}).get(f"hist_rev_cagr_{hh}y", np.nan))
    return df


def run_solve(df, rate_col, tg_mode, margin_mode):
    imp5 = np.full(len(df), np.nan)
    imp10 = np.full(len(df), np.nan)
    for i, r in df.iterrows():
        rate = r[rate_col]
        tg = TG if tg_mode == "flat" else r["tg_sector"]
        if np.isfinite(rate) and rate <= tg + 1e-6:
            tg = max(0.0, rate - 0.005) if rate > 0.005 else np.nan
        g5, g10, _, _ = mv.solve_row(r, rate, tg, margin_mode, r["sec_margin_ff"], r["sec_margin_fcfe"])
        imp5[i], imp10[i] = g5, g10
    return imp5, imp10


def metrics(df, imp5, imp10, label, extra=None):
    out = {"scenario": label}
    if extra:
        out.update(extra)
    w = pd.to_numeric(df["weight_pct"], errors="coerce")
    for h, imp in ((5, imp5), (10, imp10)):
        imp = pd.Series(imp, index=df.index)
        fc = pd.to_numeric(df["g_forecast"], errors="coerce")
        base_ok = df[f"implied_{h}y"].notna() & w.notna() & (w > 0)
        ok = base_ok & imp.notna()
        d = imp - fc
        out[f"n_solved_{h}y"] = int(ok.sum())
        out[f"weight_solved_{h}y_pct"] = float(w[ok].sum())
        out[f"weighted_implied_{h}y"] = mv.wmean(imp[ok], w[ok])
        out[f"weighted_delta_{h}y_pp"] = mv.wmean(d[ok], w[ok]) * 100
        out[f"weighted_forecast_{h}y"] = mv.wmean(fc[ok], w[ok])
        out[f"median_implied_{h}y"] = float(np.nanmedian(imp[ok])) if ok.any() else np.nan
        out[f"median_delta_{h}y_pp"] = float(np.nanmedian(d[ok])) * 100 if ok.any() else np.nan
        out[f"share_weight_delta_pos_{h}y_pct"] = float(w[ok & (d > 0)].sum() / w[ok].sum() * 100) if w[ok].sum() > 0 else np.nan
    out["weighted_wacc"] = mv.wmean(df["wacc_ind"], w)
    return out


def run_grid(df):
    rows = []
    b5, b10 = run_solve(df, "rate_base", "flat", "current")
    rows.append(metrics(df, b5, b10, "published_base",
                        {"erp_value": 0.05, "rf_shift_pp": 0.0, "beta_mode": "individual",
                         "tg_mode": "flat", "margin_mode": "current"}))
    for erp in (0.04, 0.05, 0.06):
        for rf_shift in (-0.01, 0.0, 0.01):
            for beta_mode in ("flat", "individual"):
                for tg_mode in ("flat", "sector"):
                    for margin_mode in ("current", "sector_median"):
                        tmp = df.copy()
                        beta = 1.0 if beta_mode == "flat" else tmp["beta_used"]
                        ke = tmp["rf"] + rf_shift + beta * erp
                        wacc = tmp["ew"] * ke + tmp["dw"] * tmp["kd"] * (1.0 - tmp["tax_rate"])
                        tmp["rate_grid"] = np.where(tmp["model"].isin(mv.FCFE_MODELS | mv.DDM_MODELS), ke, wacc)
                        i5, i10 = run_solve(tmp, "rate_grid", tg_mode, margin_mode)
                        label = f"erp{int(erp*100)}_rf{int(rf_shift*100):+d}_b{beta_mode[:1]}_tg{tg_mode[:1]}_m{margin_mode[:1]}"
                        rows.append(metrics(tmp, i5, i10, label,
                                            {                                             "erp_value": erp, "rf_shift_pp": rf_shift * 10000,
                                             "beta_mode": beta_mode, "tg_mode": tg_mode,
                                             "margin_mode": margin_mode}))
                        print(f"   grid {label} fertig", flush=True)
    return pd.DataFrame(rows)


def alpha_table(df):
    rows = []
    w = pd.to_numeric(df["weight_pct"], errors="coerce")
    for h in (5, 10):
        imp = df[f"implied_{h}y"]
        fc = pd.to_numeric(df["g_forecast"], errors="coerce")
        al = pd.to_numeric(df["alpha_calibrated"], errors="coerce")
        macro = fc - al
        fade = []
        for i in df.index:
            if not (np.isfinite(macro[i]) and np.isfinite(al[i])):
                fade.append(np.nan); continue
            vals = [max(-0.95, macro[i] + al[i] * max(0.0, 1.0 - (t - 1) / h)) for t in range(1, h + 1)]
            fade.append(float(np.prod([1.0 + x for x in vals]) ** (1.0 / h) - 1.0))
        hz = []
        for i in df.index:
            if not np.isfinite(fc[i]):
                hz.append(np.nan); continue
            vals = [max(-0.95, fc[i] + (TG - fc[i]) * (t - 1) / (h - 1)) for t in range(1, h + 1)]
            hz.append(float(np.prod([1.0 + x for x in vals]) ** (1.0 / h) - 1.0))
        scen = [
            ("base_forecast", fc, "Basis-Prognose Multi-Faktor (Alpha kalibriert)"),
            ("alpha_zero", macro, "Alpha = 0 (nur Makro)"),
            ("alpha_fade", pd.Series(fade, index=df.index), "Alpha fadet über Horizont auf 0"),
            ("horizon_matched", pd.Series(hz, index=df.index), "Prognosepfad fadet auf 2,5 % Terminalwachstum"),
            ("realized_revenue", pd.to_numeric(df[f"hist_rev_cagr_{h}y"], errors="coerce"),
             "Realisierter Umsatz-CAGR"),
        ]
        for name, fvals, desc in scen:
            fv = pd.Series(fvals, index=df.index)
            ok = imp.notna() & fv.notna() & w.notna() & (w > 0)
            d = imp - fv
            rows.append({
                "horizon_years": h, "scenario": name, "description": desc,
                "n_solved": int(ok.sum()), "weight_solved_pct": float(w[ok].sum()),
                "forecast_wavg": mv.wmean(fv[ok], w[ok]),
                "implied_wavg": mv.wmean(imp[ok], w[ok]),
                "delta_wavg_pp": mv.wmean(d[ok], w[ok]) * 100,
                "delta_median_pp": float(np.nanmedian(d[ok])) * 100 if ok.any() else np.nan,
                "share_weight_delta_pos_pct": float(w[ok & (d > 0)].sum() / w[ok].sum() * 100) if w[ok].sum() > 0 else np.nan,
            })
    return pd.DataFrame(rows)


def bootstrap(df, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    w_all = pd.to_numeric(df["weight_pct"], errors="coerce").to_numpy(float)
    for h in (5, 10):
        imp = pd.to_numeric(df[f"implied_{h}y"], errors="coerce").to_numpy(float)
        fc = pd.to_numeric(df["g_forecast"], errors="coerce").to_numpy(float)
        for label, vals in (("implied", imp), ("delta_vs_multifactor", imp - fc)):
            ok = np.isfinite(vals) & np.isfinite(w_all) & (w_all > 0)
            v, w = vals[ok], w_all[ok]
            n = len(v)
            est = float(np.sum(v * w) / np.sum(w))
            boots = np.empty(n_boot)
            for bi in range(n_boot):
                idx = rng.integers(0, n, n)
                ww = w[idx]
                boots[bi] = float(np.sum(v[idx] * ww) / np.sum(ww)) if np.sum(ww) > 0 else np.nan
            rows.append({"horizon_years": h, "metric": label, "estimate": est,
                         "ci_low_95": float(np.nanpercentile(boots, 2.5)),
                         "ci_high_95": float(np.nanpercentile(boots, 97.5)),
                         "boot_std": float(np.nanstd(boots, ddof=1)),
                         "n_firms": n, "n_boot": n_boot})
    return pd.DataFrame(rows)


def fallback_table(df, grid):
    w = pd.to_numeric(df["weight_pct"], errors="coerce")
    rows = []
    for name, mask, desc in [
        ("all", pd.Series(True, index=df.index), "Alle 503 Titel"),
        ("ex_gics_fallback", df["mf_method"].ne("gics_fallback"), "Ohne 52 GICS-Fallback-Titel"),
        ("segment_api_only", df["mf_method"].eq("segments_api"), "Nur segmentbasierte Klassifikation (451 Titel)"),
    ]:
        for h in (5, 10):
            sub = df[mask & df[f"implied_{h}y"].notna()]
            ww = w[sub.index]
            rows.append({
                "subset": name, "description": desc, "horizon_years": h,
                "n_titles": int(len(sub)), "weight_pct": float(ww.sum()),
                "implied_wavg": mv.wmean(sub[f"implied_{h}y"], ww),
                "delta_vs_multifactor_wavg_pp": mv.wmean(sub[f"implied_{h}y"] - sub["g_forecast"], ww) * 100,
                "implied_median": float(sub[f"implied_{h}y"].median()),
                "delta_median_pp": float((sub[f"implied_{h}y"] - sub["g_forecast"]).median() * 100),
            })
    return pd.DataFrame(rows)


def write_outputs(df, grid, alpha, boot, fb):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Unternehmensdatei
    cols = ["ticker", "company", "sector", "weight_pct", "model", "base_rev", "base_fcff",
            "base_fcfe", "payout_base", "fcf_margin", "fcfe_margin", "target_margin",
            "target_margin_median", "mcap", "ev", "beta_raw", "beta_used", "beta_obs", "rf",
            "kd", "tax_rate", "debt", "dw", "ew", "ke", "wacc", "ke_ind", "wacc_ind",
            "implied_5y", "implied_10y", "g_forecast", "alpha_calibrated", "mf_method",
            "gics_fallback_share", "hist_rev_cagr_5y", "hist_rev_cagr_10y",
            "sec_margin_ff", "sec_margin_fcfe", "tg_sector"]
    df[cols].to_csv(OUT_DIR / "sp500_variability_company.csv", index=False)
    grid.to_csv(OUT_DIR / "sp500_variability_grid.csv", index=False)
    alpha.to_csv(OUT_DIR / "sp500_alpha_sensitivity.csv", index=False)
    boot.to_csv(OUT_DIR / "sp500_bootstrap_ci.csv", index=False)
    fb.to_csv(OUT_DIR / "sp500_fallback_sensitivity.csv", index=False)

    base = grid[grid.scenario.eq("published_base")].iloc[0]
    hs = pd.read_csv(HYB_SUMMARY)
    md_ = dict(zip(hs["metric"], hs["value"]))
    report = {
        "stand": "2026-12-19",
        "universe": {"n_titles": int(len(df)), "weight_total_pct": float(df["weight_pct"].sum()),
                     "n_solved_5y": int(df["implied_5y"].notna().sum()),
                     "n_solved_10y": int(df["implied_10y"].notna().sum())},
        "baseline_validation": {
            "weighted_implied_5y": float(base["weighted_implied_5y"]),
            "weighted_implied_10y": float(base["weighted_implied_10y"]),
            "delta_vs_multifactor_5y_pp": float(base["weighted_delta_5y_pp"]),
            "delta_vs_multifactor_10y_pp": float(base["weighted_delta_10y_pp"]),
            "macro_bridge_60_40_5y": float(md_.get("macro_consumer_fcf_base_5y", np.nan)),
            "macro_bridge_60_40_10y": float(md_.get("macro_consumer_fcf_base_10y", np.nan)),
            "delta_vs_macro_bridge_5y_pp": float(md_.get("gap_hybrid_vs_macro_base_5y", np.nan)),
            "delta_vs_macro_bridge_10y_pp": float(md_.get("gap_hybrid_vs_macro_base_10y", np.nan)),
        },
        "beta_stats": mv.wmean(df["beta_used"], df["weight_pct"]),
        "grid": grid.to_dict("records"),
        "alpha": alpha.to_dict("records"),
        "bootstrap": boot.to_dict("records"),
        "fallback": fb.to_dict("records"),
    }
    (OUT_DIR / "sp500_variability_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=True), encoding="utf-8")

    md = []
    md.append("# S&P 500: Alpha-Sensitivität, Horizont-Angleichung und Parameterraster\n")
    md.append("**Stand:** 19.12.2026 · **Keine Anlageberatung.**\n")
    md.append("Das S&P-500-Hybridmodell verwendet bereits individuelle Betas (5J-Tagesrenditen gegen S&P 500) und individuelle WACCs. "
              "Dieses Modul quantifiziert die Kritikpunkte Alpha-Kalibrierung, Horizont-Mismatch und Parameterannahmen.\n")
    md.append("## 1. Basiszahlen\n")
    md.append(f"- Gewichtetes Implied: **{base['weighted_implied_5y']*100:.2f} %** (5J) / **{base['weighted_implied_10y']*100:.2f} %** (10J).")
    md.append(f"- Multi-Faktor-Prognose: **{base['weighted_forecast_5y']*100:.2f} %**; Delta: **{base['weighted_delta_5y_pp']:+.2f} pp** (5J) / **{base['weighted_delta_10y_pp']:+.2f} pp** (10J).")
    md.append(f"- Makro-Brücke 60/40: {md_.get('macro_consumer_fcf_base_5y', np.nan)*100:.2f} % (5J) / {md_.get('macro_consumer_fcf_base_10y', np.nan)*100:.2f} % (10J); "
              f"Lücke {md_.get('gap_hybrid_vs_macro_base_5y', np.nan):+.2f} / {md_.get('gap_hybrid_vs_macro_base_10y', np.nan):+.2f} pp.\n")
    md.append("## 2. Alpha-Sensitivität und Horizont-Angleichung\n")
    md.append("| Horizont | Szenario | Prognose | Implied | Delta gewichtet | Delta Median |")
    md.append("|---:|---|---:|---:|---:|---:|")
    for _, r in alpha.iterrows():
        md.append(f"| {int(r.horizon_years)}J | {r.scenario} | {r.forecast_wavg*100:.2f} % | {r.implied_wavg*100:.2f} % | "
                  f"{r.delta_wavg_pp:+.2f} pp | {r.delta_median_pp:+.2f} pp |")
    md.append("\n**Lesart:** `alpha_zero` zeigt die Prognose ohne historisch kalibrierten Firmen-Anteil; "
              "`horizon_matched` vergleicht mit einem Pfad, der auf 2,5 % Terminalwachstum fadet; "
              "`realized_revenue` vergleicht mit dem realisierten Umsatz-CAGR.\n")
    md.append("## 3. Parameterraster\n")
    md.append("| Szenario | ERP | rf-Shift | Beta | tg | Marge | Implied 5J | Delta 5J | Implied 10J | Delta 10J |")
    md.append("|---|---:|---:|---|---|---|---:|---:|---:|---:|")
    for _, r in grid.iterrows():
        erp_disp = "—" if pd.isna(r.erp_value) else f"{r.erp_value*100:.0f} %"
        md.append(f"| {r.scenario} | {erp_disp} | {r.rf_shift_pp:+.0f} bp | {r.beta_mode} | {r.tg_mode} | {r.margin_mode} | "
                  f"{r.weighted_implied_5y*100:.2f} % | {r.weighted_delta_5y_pp:+.2f} pp | "
                  f"{r.weighted_implied_10y*100:.2f} % | {r.weighted_delta_10y_pp:+.2f} pp |")
    md.append(f"\n**Bandbreite:** 5J-Delta {grid.weighted_delta_5y_pp.min():+.2f} bis {grid.weighted_delta_5y_pp.max():+.2f} pp; "
              f"10J-Delta {grid.weighted_delta_10y_pp.min():+.2f} bis {grid.weighted_delta_10y_pp.max():+.2f} pp.\n")
    md.append("## 4. Bootstrap-Konfidenzintervalle (95 %)\n")
    md.append("| Horizont | Kennzahl | Schätzer | 95 %-KI unten | 95 %-KI oben |")
    md.append("|---:|---|---:|---:|---:|")
    for _, r in boot.iterrows():
        md.append(f"| {int(r.horizon_years)}J | {r.metric} | {r.estimate*100:.2f} % | {r.ci_low_95*100:.2f} % | {r.ci_high_95*100:.2f} % |")
    md.append("\n## 5. Fallback-Ausweis (KI-Klassifikation)\n")
    md.append("| Subset | Horizont | Titel | Gewicht | Implied gewichtet | Delta Multi-Faktor | Delta Median |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for _, r in fb.iterrows():
        md.append(f"| {r.subset} | {int(r.horizon_years)}J | {int(r.n_titles)} | {r.weight_pct:.2f} % | "
                  f"{r.implied_wavg*100:.2f} % | {r.delta_vs_multifactor_wavg_pp:+.2f} pp | {r.delta_median_pp:+.2f} pp |")
    md.append("\n## 6. Grenzen\n")
    md.append("- Sektor-`tg` wird aus der MSCI-Sektor-Tabelle übernommen (BIP-basiert, gedeckelt auf rf − 0,5 pp).")
    md.append("- Terminalmargen-Szenario ist ein Datenpunkt, keine Prognose; bei Finanzwerten bleibt das DDM unverändert.")
    md.append("- Betas/WACCs sind bereits im bestehenden Hybridmodell individuell; das Raster variiert sie nur als Sensitivität. Kd ist im Raster auf 35 % gedeckelt (ein Ausreißer: Zinsaufwand/Debt > 300 %).")
    md.append("- Keine Anlageberatung.")
    DOC.write_text("\n".join(md), encoding="utf-8-sig")
    print("Wrote:", DOC, flush=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("1/5 S&P-Daten bauen ...", flush=True)
    df = build()
    b5 = b10 = None
    tmp5 = np.full(len(df), np.nan); tmp10 = np.full(len(df), np.nan)
    for i, r in df.iterrows():
        g5, g10, _, _ = mv.solve_row(r, r["rate_base"], TG, "current", r["sec_margin_ff"], r["sec_margin_fcfe"])
        tmp5[i], tmp10[i] = g5, g10
    d5 = np.abs(pd.Series(tmp5, index=df.index) - df["implied_5y"])
    d10 = np.abs(pd.Series(tmp10, index=df.index) - df["implied_10y"])
    print(f"Baseline-Reproduktion S&P: max|diff5|={np.nanmax(d5):.2e}, max|diff10|={np.nanmax(d10):.2e}, "
          f"n>1e-4 5J={(d5 > 1e-4).sum()}, 10J={(d10 > 1e-4).sum()}", flush=True)
    print("2/5 Parameterraster ...", flush=True)
    grid = run_grid(df)
    print("3/5 Alpha-Sensitivität ...", flush=True)
    alpha = alpha_table(df)
    print("4/5 Bootstrap und Fallback ...", flush=True)
    boot = bootstrap(df)
    fb = fallback_table(df, grid)
    print("5/5 Reports schreiben ...", flush=True)
    write_outputs(df, grid, alpha, boot, fb)
    print("\nKernzahlen:")
    print(grid[grid.scenario.eq("published_base")][
        ["scenario", "weighted_implied_5y", "weighted_delta_5y_pp", "weighted_implied_10y", "weighted_delta_10y_pp"]
    ].to_string(index=False))
    print("\nAlpha:")
    print(alpha[["horizon_years", "scenario", "forecast_wavg", "delta_wavg_pp", "delta_median_pp"]].to_string(index=False))
    print("\nBootstrap:")
    print(boot.to_string(index=False))
    print("\nFallback:")
    print(fb.to_string(index=False))


if __name__ == "__main__":
    main()
