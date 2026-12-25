#!/usr/bin/env python3
"""S&P 500 Multi-Faktor-Makro-Prognose und kalibriertes Delta.

Schätzt ergänzend zum Consumer-Modul gepoolte Sektor-Betas (Fixed Effects,
cluster-robuste SE nach Unternehmen, Spezifikation trim_abs_50, 2016Q3–2026Q3):
- PCE: BEA T20305-Q Linie 1 vs. Consumer-Unternehmen (GICS Consumer Disc. + Staples)
- B2B Tech: BEA T10505-Q Linie 37 (IP Products) vs. Unternehmen mit w_b2b_tech >= 0.5
- Industrials/GFCF: BEA T10505-Q Linie 28 (Nonresidential Fixed Investment) vs.
  Unternehmen mit w_industrials_gfcf >= 0.5
Robustheitsvarianten: Software (Linie 38), Equipment (Linie 30), GICS-Sektorkörbe,
Schwelle 0.6.

Je Unternehmen i:
  alpha_i = mean_rev_yoy_i - [w_PCE,i*beta_PCE*mean_PCE_i
                             + w_B2B,i*beta_B2B*mean_IP_i
                             + w_Ind,i*beta_Ind*mean_GFCF_i]
  g_forecast_i = alpha_i + w_PCE,i*beta_PCE*g_PCE
                        + w_B2B,i*beta_B2B*g_IP
                        + w_Ind,i*beta_Ind*g_GFCF
  delta_h,i = implied_h,i - g_forecast_i

Szenarien: einheitlich 3 %, 5 % (Hauptszenario) und 7 % nominales YoY-Wachstum
für alle drei Makro-Treiber. w_other hat keinen eigenen Makro-Treiber (Beta 0);
der Anteil steckt in alpha_i. Alpha-Fallback bei <8 Beobachtungen: GICS-Sektor-
Median des Umsatzwachstums plus historische Treibermittel 2016Q3–2026Q3.

Outputs in results/multifactor_macro/:
- multifactor_macro_betas.csv
- macro_drivers_quarterly.csv
- sp500_multifactor_macro_company.csv
- sp500_multifactor_macro_summary.csv
- sp500_multifactor_macro_attribution.csv
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from scipy import stats

MODEL_LABEL = "Multi-Faktor-Makro (PCE + B2B IP + GFCF)"
START = pd.Period("2016Q3", freq="Q")
END = pd.Period("2026Q3", freq="Q")
TRIM_ABS = 0.50
MIN_OBS = 8
SCENARIOS = [0.03, 0.05, 0.07]
MAIN_SCENARIO = 0.05
CONSUMER_SECTORS = ["Consumer Discretionary", "Consumer Staples"]
B2B_GICS_SECTORS = ["Information Technology", "Communication Services"]
IND_GICS_SECTORS = ["Industrials", "Energy", "Materials"]
WEIGHT_COLS = ["w_consumer_pce", "w_b2b_tech", "w_industrials_gfcf", "w_other"]
WEIGHT_LABELS = {
    "w_consumer_pce": "Consumer PCE",
    "w_b2b_tech": "B2B Tech/IP",
    "w_industrials_gfcf": "Industrials/GFCF",
    "w_other": "Other (Fin/RE/Util/HC)",
}


def infer_root() -> Path:
    here = Path(__file__).resolve().parent
    candidates = [Path.cwd(), *here.parents]
    for cand in candidates:
        if (cand / "data" / "sp500" / "history_ttm_panel_long.pkl").exists():
            return cand
        if (cand / "data" / "macro" / "BEA_Section1All_xls.xlsx").exists():
            return cand
    return here


ROOT = infer_root()
OUT_DIR = ROOT / "results" / "multifactor_macro"
HYBRID_COMPANY_CANDIDATES = [
    ROOT / "Macro-Implied-Reverse-DCF" / "results" / "sp500" / "sp500_hybrid_index_company.csv",
    ROOT / "results" / "sp500" / "sp500_hybrid_index_company.csv",
    ROOT / "sp500_hybrid_index_company.csv",
]
WEIGHTS_CANDIDATES = [
    ROOT / "data" / "manifests" / "sp500_segment_macro_weights.csv",
    ROOT / "Macro-Implied-Reverse-DCF" / "data" / "manifests" / "sp500_segment_macro_weights.csv",
]
PANEL_CANDIDATES = [
    ROOT / "data" / "sp500" / "history_ttm_panel_long.pkl",
    ROOT / "data" / "sp500" / "history_ttm_panel.pkl",
]
BEA1 = ROOT / "data" / "macro" / "BEA_Section1All_xls.xlsx"
BEA2 = ROOT / "data" / "macro" / "BEA_Section2All_xls.xlsx"


def first_existing(paths):
    for p in paths:
        if p.exists():
            return p
    raise FileNotFoundError(f"Nicht gefunden: {[str(p) for p in paths]}")


# ---------------------------------------------------------------------------
# BEA macro series
# ---------------------------------------------------------------------------

def parse_bea_sheet(path: Path, sheet: str, line_names: dict[str, str]) -> tuple[pd.DataFrame, dict[str, str]]:
    """Return DataFrame indexed by quarterly Period with raw levels and raw BEA labels."""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    if sheet not in wb.sheetnames:
        wb.close()
        raise ValueError(f"BEA-Sheet fehlt: {sheet}")
    rows = list(wb[sheet].iter_rows(values_only=True))
    wb.close()
    header = rows[7]
    qcols = [
        (j, str(x).strip()) for j, x in enumerate(header)
        if isinstance(x, str) and re.fullmatch(r"\d{4}Q[1-4]", x.strip())
    ]
    if not qcols:
        raise ValueError(f"Keine Quartalsspalten in {sheet}")
    out = {}
    labels = {}
    for line, name in line_names.items():
        found = False
        for r in rows[8:]:
            if r and str(r[0]).strip() == str(line):
                vals = []
                for j, _ in qcols:
                    v = r[j] if j < len(r) else None
                    try:
                        vals.append(float(v))
                    except Exception:
                        vals.append(np.nan)
                out[name] = pd.Series(vals, index=pd.PeriodIndex([q for _, q in qcols], freq="Q"))
                labels[name] = str(r[1]).strip() if len(r) > 1 and r[1] is not None else ""
                found = True
                break
        if not found:
            raise ValueError(f"BEA-Linie nicht gefunden: {sheet}:{line}")
    df = pd.DataFrame(out).sort_index()
    return df, labels


def load_macro_drivers() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict]]:
    s1, lab1 = parse_bea_sheet(BEA1, "T10505-Q", {
        "28": "nonres_inv", "30": "equipment", "37": "ip_products",
        "38": "software", "39": "rd",
    })
    s2, lab2 = parse_bea_sheet(BEA2, "T20305-Q", {"1": "pce"})
    levels = s1.join(s2)
    for c in list(levels.columns):
        levels[c + "_yoy"] = levels[c] / levels[c].shift(4) - 1.0
    driver_cols = ["pce", "nonres_inv", "equipment", "ip_products", "software", "rd"]
    yoy = levels[[c + "_yoy" for c in driver_cols]].copy()
    yoy.index.name = "quarter"
    yoy = yoy.reset_index()
    yoy["quarter"] = yoy["quarter"].astype(str)
    meta = {
        "pce": {"table": "T20305-Q", "line": "1", "raw_label": lab2["pce"], "col": "pce_yoy"},
        "ip_products": {"table": "T10505-Q", "line": "37", "raw_label": lab1["ip_products"], "col": "ip_products_yoy"},
        "software": {"table": "T10505-Q", "line": "38", "raw_label": lab1["software"], "col": "software_yoy"},
        "rd": {"table": "T10505-Q", "line": "39", "raw_label": lab1["rd"], "col": "rd_yoy"},
        "nonres_inv": {"table": "T10505-Q", "line": "28", "raw_label": lab1["nonres_inv"], "col": "nonres_inv_yoy"},
        "equipment": {"table": "T10505-Q", "line": "30", "raw_label": lab1["equipment"], "col": "equipment_yoy"},
    }
    q_all = levels.copy()
    q_all.index.name = "quarter"
    q_all = q_all.reset_index()
    q_all["quarter"] = q_all["quarter"].astype(str)
    return q_all, yoy, meta


# ---------------------------------------------------------------------------
# Revenue panel / panel construction
# ---------------------------------------------------------------------------

def nearest_quarter(date) -> pd.Period:
    d = pd.Timestamp(date)
    best = None
    best_days = None
    for y in (d.year - 1, d.year, d.year + 1):
        for month, day, q in ((3, 31, 1), (6, 30, 2), (9, 30, 3), (12, 31, 4)):
            end = pd.Timestamp(year=y, month=month, day=day)
            days = abs((d - end).days)
            if best_days is None or days < best_days:
                best_days = days
                best = pd.Period(year=y, quarter=q, freq="Q")
    return best


def load_revenue_panel(panel_path: Path) -> pd.DataFrame:
    panel = pd.read_pickle(panel_path)
    for col in ("ticker", "fiscal_date", "rev_ttm_usd_m"):
        if col not in panel.columns:
            raise ValueError(f"Spalte {col} fehlt in {panel_path}")
    panel = panel.copy()
    panel["fiscal_date"] = pd.to_datetime(panel["fiscal_date"])
    panel["rev_ttm_usd_m"] = pd.to_numeric(panel["rev_ttm_usd_m"], errors="coerce")
    panel = panel[panel["fiscal_date"].notna() & (panel["rev_ttm_usd_m"] > 0)].copy()
    panel["quarter"] = panel["fiscal_date"].map(nearest_quarter)
    panel = panel.sort_values(["ticker", "fiscal_date"]).drop_duplicates(["ticker", "quarter"], keep="last")
    pivot = panel.pivot_table(index="quarter", columns="ticker", values="rev_ttm_usd_m", aggfunc="last").sort_index()
    yoy = (pivot / pivot.shift(4) - 1.0).loc[START:END]
    long = yoy.stack().rename("rev_yoy").reset_index()
    long = long[np.isfinite(long["rev_yoy"])].copy()
    long["quarter"] = long["quarter"].astype(str)
    long = long[np.abs(long["rev_yoy"]) <= TRIM_ABS].copy()
    return long


# ---------------------------------------------------------------------------
# Pooled FE regression (identical logic to Consumer module)
# ---------------------------------------------------------------------------

def pooled_fe(df: pd.DataFrame, xcol: str, ycol: str = "rev_yoy") -> dict:
    d = df[["ticker", ycol, xcol]].dropna().copy()
    n = len(d)
    firms = d["ticker"].nunique()
    out = {
        "n_obs": int(n), "n_firms": int(firms), "companies": int(firms),
        "beta_fe": np.nan, "se_cluster": np.nan, "t_stat": np.nan, "p_value": np.nan,
        "ci_low": np.nan, "ci_high": np.nan, "r2_within": np.nan,
        "mean_rev_yoy": np.nan, "mean_driver_yoy": np.nan,
        "median_company_beta": np.nan, "p10_company_beta": np.nan, "p90_company_beta": np.nan,
    }
    if n == 0:
        return out
    out["mean_rev_yoy"] = float(d[ycol].mean())
    out["mean_driver_yoy"] = float(d[xcol].mean())
    company_betas = []
    for _, g in d.groupby("ticker"):
        if len(g) >= MIN_OBS and g[xcol].std() > 1e-12:
            Xg = np.column_stack([np.ones(len(g)), g[xcol].to_numpy(float)])
            coef, *_ = np.linalg.lstsq(Xg, g[ycol].to_numpy(float), rcond=None)
            company_betas.append(float(coef[1]))
    if company_betas:
        out["median_company_beta"] = float(np.median(company_betas))
        out["p10_company_beta"] = float(np.percentile(company_betas, 10))
        out["p90_company_beta"] = float(np.percentile(company_betas, 90))

    if firms < 2 or d[xcol].std() <= 1e-12:
        if firms == 1 and len(d) >= 3:
            X = np.column_stack([np.ones(n), d[xcol].to_numpy(float)])
            coef, *_ = np.linalg.lstsq(X, d[ycol].to_numpy(float), rcond=None)
            out["beta_fe"] = float(coef[1])
        return out

    cat = pd.Categorical(d["ticker"])
    dummies = pd.get_dummies(cat, drop_first=True, dtype=float).to_numpy()
    X = np.column_stack([np.ones(n), dummies, d[xcol].to_numpy(float)])
    y = d[ycol].to_numpy(float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    beta = float(coef[-1])
    resid = y - X @ coef
    k = X.shape[1]

    dm = d.groupby("ticker")[[ycol, xcol]].transform("mean")
    yy = (d[ycol] - dm[ycol]).to_numpy(float)
    xx = (d[xcol] - dm[xcol]).to_numpy(float)
    within_resid = yy - beta * xx
    ss_tot_within = float(np.sum(yy ** 2))
    out["beta_fe"] = beta
    out["r2_within"] = float(1.0 - np.sum(within_resid ** 2) / ss_tot_within) if ss_tot_within > 0 else np.nan

    XtX_inv = np.linalg.pinv(X.T @ X)
    meat = np.zeros((k, k))
    for _, idx in d.groupby("ticker").groups.items():
        ii = d.index.get_indexer(idx)
        Xg = X[ii]
        eg = resid[ii]
        score = Xg.T @ eg
        meat += np.outer(score, score)
    factor = (firms / (firms - 1)) * ((n - 1) / max(n - k, 1))
    V = XtX_inv @ meat @ XtX_inv * factor
    se = float(np.sqrt(max(float(V[-1, -1]), 0.0)))
    out["se_cluster"] = se
    if se > 0:
        t_val = beta / se
        dfree = max(firms - 1, 1)
        crit = float(stats.t.ppf(0.975, df=dfree))
        out["t_stat"] = float(t_val)
        out["p_value"] = float(2.0 * stats.t.sf(abs(t_val), df=dfree))
        out["ci_low"] = float(beta - crit * se)
        out["ci_high"] = float(beta + crit * se)
    return out


def beta_row(macro_factor, driver, sample_name, sample_rule, d, meta, primary, used):
    r = pooled_fe(d, meta[driver]["col"])
    return {
        "macro_factor": macro_factor,
        "driver": driver,
        "bea_table": meta[driver]["table"],
        "bea_line": meta[driver]["line"],
        "bea_raw_label": meta[driver]["raw_label"],
        "sample": sample_name,
        "sample_rule": sample_rule,
        "companies_in_sample": int(d["ticker"].nunique()),
        **r,
        "spec": "trim_abs_50",
        "start_quarter": str(START),
        "end_quarter": str(END),
        "primary": bool(primary),
        "used_in_model": bool(used),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="S&P 500 Multi-Faktor-Makro-Delta")
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--weights-manifest", type=str, default=None,
                    help="Alternatives Segmentgewichts-Manifest (Baseline bleibt Default)")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir) if args.out_dir else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    hybrid_path = first_existing(HYBRID_COMPANY_CANDIDATES)
    weights_path = Path(args.weights_manifest) if args.weights_manifest else first_existing(WEIGHTS_CANDIDATES)
    panel_path = first_existing(PANEL_CANDIDATES)

    q_all, yoy, meta = load_macro_drivers()
    rev = load_revenue_panel(panel_path)
    company = pd.read_csv(hybrid_path)
    weights = pd.read_csv(weights_path)

    company = company[[
        "ticker", "company", "sector", "weight_pct", "market_cap_usd_m",
        "implied_5y_cagr", "g_5y", "g_10y", "model", "status",
    ]].copy()
    company = company.rename(columns={"company": "name", "sector": "gics_sector", "g_5y": "implied_5y", "g_10y": "implied_10y"})
    company["ticker"] = company["ticker"].astype(str)
    weights["ticker"] = weights["ticker"].astype(str)
    wkeep = ["ticker", "gics_sub_industry", "method", "fallback_reason", "n_segments",
             "latest_quarter", "gics_fallback_share", *WEIGHT_COLS]
    df = company.merge(weights[wkeep], on="ticker", how="left", validate="one_to_one")
    if len(df) != len(company) or df[WEIGHT_COLS].isna().any().any():
        raise ValueError("Ticker-Abgleich zwischen Hybridmodell und Segmentgewichten fehlgeschlagen")
    if df["implied_5y"].isna().any() or df["implied_10y"].isna().any():
        raise ValueError("Implied-Wachstumsraten fehlen")

    # Merge revenue YoY with macro drivers; revenue panel already trimmed |YoY|<=50%.
    panel = rev.merge(yoy, on="quarter", how="inner")
    panel = panel.merge(df[["ticker", "gics_sector", *WEIGHT_COLS]], on="ticker", how="left")

    # ------------------------------------------------------------------
    # Pooled betas
    # ------------------------------------------------------------------
    cons_sample = panel[panel["gics_sector"].isin(CONSUMER_SECTORS)]
    b2b_sample = panel[panel["w_b2b_tech"] >= 0.50]
    b2b_sample_06 = panel[panel["w_b2b_tech"] >= 0.60]
    b2b_gics = panel[panel["gics_sector"].isin(B2B_GICS_SECTORS)]
    ind_sample = panel[panel["w_industrials_gfcf"] >= 0.50]
    ind_sample_06 = panel[panel["w_industrials_gfcf"] >= 0.60]
    ind_gics = panel[panel["gics_sector"].isin(IND_GICS_SECTORS)]

    beta_rows = [
        beta_row("CONSUMER_PCE", "pce", "GICS Consumer Discretionary + Staples",
                 "gics_sector in Consumer Discretionary, Consumer Staples", cons_sample, meta, True, True),
        beta_row("B2B_TECH_IP", "ip_products", "Macro weight B2B >= 50%",
                 "w_b2b_tech >= 0.50", b2b_sample, meta, True, True),
        beta_row("B2B_TECH_IP", "software", "Macro weight B2B >= 50%",
                 "w_b2b_tech >= 0.50", b2b_sample, meta, False, False),
        beta_row("B2B_TECH_IP", "ip_products", "Macro weight B2B >= 60%",
                 "w_b2b_tech >= 0.60", b2b_sample_06, meta, False, False),
        beta_row("B2B_TECH_IP", "ip_products", "GICS Information Technology + Communication Services",
                 "gics_sector in Information Technology, Communication Services", b2b_gics, meta, False, False),
        beta_row("INDUSTRIALS_GFCF", "nonres_inv", "Macro weight Industrials >= 50%",
                 "w_industrials_gfcf >= 0.50", ind_sample, meta, True, True),
        beta_row("INDUSTRIALS_GFCF", "equipment", "Macro weight Industrials >= 50%",
                 "w_industrials_gfcf >= 0.50", ind_sample, meta, False, False),
        beta_row("INDUSTRIALS_GFCF", "nonres_inv", "Macro weight Industrials >= 60%",
                 "w_industrials_gfcf >= 0.60", ind_sample_06, meta, False, False),
        beta_row("INDUSTRIALS_GFCF", "nonres_inv", "GICS Industrials + Energy + Materials",
                 "gics_sector in Industrials, Energy, Materials", ind_gics, meta, False, False),
    ]
    beta_df = pd.DataFrame(beta_rows)
    primary = beta_df[beta_df["used_in_model"]].set_index("macro_factor")
    beta_pce = float(primary.loc["CONSUMER_PCE", "beta_fe"])
    beta_b2b = float(primary.loc["B2B_TECH_IP", "beta_fe"])
    beta_ind = float(primary.loc["INDUSTRIALS_GFCF", "beta_fe"])
    driver_cols = {"pce": "pce_yoy", "ip": "ip_products_yoy", "gfcf": "nonres_inv_yoy"}

    # ------------------------------------------------------------------
    # Company-level means and alpha calibration
    # ------------------------------------------------------------------
    # Company observed means in the trimmed panel (all three drivers available).
    comp_means = (
        panel.groupby("ticker")
        .agg(
            n_obs=("rev_yoy", "size"),
            start_quarter=("quarter", "min"),
            end_quarter=("quarter", "max"),
            mean_rev_yoy=("rev_yoy", "mean"),
            mean_pce_yoy=("pce_yoy", "mean"),
            mean_ip_yoy=("ip_products_yoy", "mean"),
            mean_gfcf_yoy=("nonres_inv_yoy", "mean"),
        )
        .reset_index()
    )
    # Full-window driver means for fallback alpha calibration.
    macro_window = yoy[(yoy["quarter"] >= str(START)) & (yoy["quarter"] <= str(END))]
    full_means = {
        "pce": float(macro_window["pce_yoy"].mean()),
        "ip": float(macro_window["ip_products_yoy"].mean()),
        "gfcf": float(macro_window["nonres_inv_yoy"].mean()),
    }
    # Sector medians of company mean revenue growth (only companies with >=8 obs).
    long_means = comp_means[comp_means["n_obs"] >= MIN_OBS].merge(
        df[["ticker", "gics_sector"]], on="ticker", how="left"
    )
    sector_med = long_means.groupby("gics_sector")["mean_rev_yoy"].median().to_dict()
    overall_med = float(long_means["mean_rev_yoy"].median())

    out = df.merge(comp_means, on="ticker", how="left")
    out["n_obs"] = out["n_obs"].fillna(0).astype(int)
    out["alpha_source"] = np.where(out["n_obs"] >= MIN_OBS, "company_mean", "gics_sector_median_proxy")
    use_fallback = out["n_obs"] < MIN_OBS
    # Fill fallback mean values (sector median growth; full-window driver means).
    if use_fallback.any():
        sec_med_vals = out.loc[use_fallback, "gics_sector"].map(sector_med).fillna(overall_med)
        out.loc[use_fallback, "mean_rev_yoy"] = sec_med_vals.to_numpy(float)
        out.loc[use_fallback, "mean_pce_yoy"] = full_means["pce"]
        out.loc[use_fallback, "mean_ip_yoy"] = full_means["ip"]
        out.loc[use_fallback, "mean_gfcf_yoy"] = full_means["gfcf"]
        out.loc[use_fallback, "start_quarter"] = str(START)
        out.loc[use_fallback, "end_quarter"] = str(END)

    # Exposure coefficients (w * beta) and calibrated alpha.
    out["exposure_beta_pce"] = out["w_consumer_pce"] * beta_pce
    out["exposure_beta_b2b"] = out["w_b2b_tech"] * beta_b2b
    out["exposure_beta_gfcf"] = out["w_industrials_gfcf"] * beta_ind
    macro_at_mean = (
        out["exposure_beta_pce"] * out["mean_pce_yoy"]
        + out["exposure_beta_b2b"] * out["mean_ip_yoy"]
        + out["exposure_beta_gfcf"] * out["mean_gfcf_yoy"]
    )
    out["alpha_calibrated"] = out["mean_rev_yoy"] - macro_at_mean

    # Scenarios: uniform 3/5/7% YoY growth for all three drivers.
    for s in SCENARIOS:
        key = f"{int(round(s * 100))}pct"
        out[f"g_forecast_{key}"] = (
            out["alpha_calibrated"]
            + out["exposure_beta_pce"] * s
            + out["exposure_beta_b2b"] * s
            + out["exposure_beta_gfcf"] * s
        )
    # Decomposition columns for the main scenario.
    out["contrib_pce_main"] = out["exposure_beta_pce"] * MAIN_SCENARIO
    out["contrib_b2b_main"] = out["exposure_beta_b2b"] * MAIN_SCENARIO
    out["contrib_gfcf_main"] = out["exposure_beta_gfcf"] * MAIN_SCENARIO
    out["g_forecast"] = out["g_forecast_5pct"]

    out["delta_5y"] = out["implied_5y"] - out["g_forecast"]
    out["delta_10y"] = out["implied_10y"] - out["g_forecast"]
    for s in (0.03, 0.07):
        key = f"{int(round(s * 100))}pct"
        out[f"delta_5y_{key}"] = out["implied_5y"] - out[f"g_forecast_{key}"]
        out[f"delta_10y_{key}"] = out["implied_10y"] - out[f"g_forecast_{key}"]

    out["weight_sum_pct"] = float(out["weight_pct"].sum())
    out["weight_frac"] = out["weight_pct"] / out["weight_sum_pct"]
    out["weight_norm_pct"] = out["weight_frac"] * 100.0
    out["contribution_5y_pp"] = out["weight_norm_pct"] * out["delta_5y"]
    out["contribution_10y_pp"] = out["weight_norm_pct"] * out["delta_10y"]
    # Dominant macro bucket for group summaries.
    out["dominant_bucket"] = out[WEIGHT_COLS].idxmax(axis=1).map(WEIGHT_LABELS)

    out = out.sort_values("ticker").reset_index(drop=True)
    company_out = out[[
        "ticker", "name", "gics_sector", "gics_sub_industry", "weight_pct", "weight_norm_pct",
        "method", "fallback_reason", "n_segments", "latest_quarter", "gics_fallback_share",
        *WEIGHT_COLS,
        "n_obs", "start_quarter", "end_quarter", "alpha_source",
        "mean_rev_yoy", "mean_pce_yoy", "mean_ip_yoy", "mean_gfcf_yoy",
        "alpha_calibrated",
        "exposure_beta_pce", "exposure_beta_b2b", "exposure_beta_gfcf",
        "g_forecast_3pct", "g_forecast_5pct", "g_forecast_7pct",
        "g_forecast", "contrib_pce_main", "contrib_b2b_main", "contrib_gfcf_main",
        "implied_5y", "implied_10y",
        "delta_5y_3pct", "delta_5y", "delta_5y_7pct",
        "delta_10y_3pct", "delta_10y", "delta_10y_7pct",
        "contribution_5y_pp", "contribution_10y_pp",
        "dominant_bucket", "model", "status",
    ]].copy()
    for col, val in [("beta_pce", beta_pce), ("beta_b2b", beta_b2b), ("beta_industrials", beta_ind)]:
        company_out.insert(company_out.columns.get_loc("exposure_beta_pce"), col, val)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    groups = ["S&P 500"] + list(WEIGHT_LABELS.values())
    summary_rows = []
    for s in SCENARIOS:
        key = f"{int(round(s * 100))}pct"
        for group in groups:
            if group == "S&P 500":
                d = out.copy()
            else:
                d = out[out["dominant_bucket"] == group].copy()
            if d.empty:
                continue
            w = d["weight_norm_pct"].to_numpy(float)
            wsum = float(np.sum(w))
            if wsum <= 0:
                continue

            def wavg(col):
                v = d[col].to_numpy(float)
                mask = np.isfinite(v)
                return float(np.sum(v[mask] * w[mask]) / np.sum(w[mask])) if mask.any() else np.nan

            gkey = f"g_forecast_{key}"
            d5col = "delta_5y" if key == "5pct" else f"delta_5y_{key}"
            d10col = "delta_10y" if key == "5pct" else f"delta_10y_{key}"
            d5 = d[d5col].to_numpy(float)
            d10 = d[d10col].to_numpy(float)
            imp5 = d["implied_5y"].to_numpy(float)
            imp10 = d["implied_10y"].to_numpy(float)
            gpred = d[gkey].to_numpy(float)
            c5 = w / wsum * d5 * 100.0  # contribution in pp with group weights normalized to 100
            c10 = w / wsum * d10 * 100.0
            order5 = np.argsort(-np.abs(c5))
            order10 = np.argsort(-np.abs(c10))
            top10_5 = float(np.sum(c5[order5[:10]]))
            top10_10 = float(np.sum(c10[order10[:10]]))
            # For overall S&P 500 use global index weights already normalized to 100.
            w_d5 = wavg(d5col)
            w_d10 = wavg(d10col)
            summary_rows.append({
                "scenario_driver_growth": s,
                "scenario": key,
                "group": group,
                "n_companies": int(len(d)),
                "weight_sum_pct": wsum,
                "weighted_implied_5y": wavg("implied_5y"),
                "weighted_g_forecast": wavg(gkey),
                "weighted_delta_5y": w_d5,
                "weighted_implied_10y": wavg("implied_10y"),
                "weighted_delta_10y": w_d10,
                "median_implied_5y": float(np.median(imp5)),
                "median_g_forecast": float(np.median(gpred)),
                "median_delta_5y": float(np.median(d5)),
                "median_delta_10y": float(np.median(d10)),
                "share_delta_positive_5y": float(np.mean(d5 > 0)),
                "weighted_share_delta_positive_5y": float(np.sum(w[d5 > 0]) / wsum),
                "share_delta_positive_10y": float(np.mean(d10 > 0)),
                "weighted_share_delta_positive_10y": float(np.sum(w[d10 > 0]) / wsum),
                "top1_contrib_5y_pp": float(np.sum(c5[order5[:1]])),
                "top3_contrib_5y_pp": float(np.sum(c5[order5[:3]])),
                "top5_contrib_5y_pp": float(np.sum(c5[order5[:5]])),
                "top10_contrib_5y_pp": top10_5,
                "top1_contrib_10y_pp": float(np.sum(c10[order10[:1]])),
                "top3_contrib_10y_pp": float(np.sum(c10[order10[:3]])),
                "top5_contrib_10y_pp": float(np.sum(c10[order10[:5]])),
                "top10_contrib_10y_pp": top10_10,
                "top5_share_of_weighted_delta_5y": (float(np.sum(c5[order5[:5]]) / 100.0 / w_d5) if np.isfinite(w_d5) and w_d5 > 0.02 else np.nan),
                "top5_share_of_weighted_delta_10y": (float(np.sum(c10[order10[:5]]) / 100.0 / w_d10) if np.isfinite(w_d10) and w_d10 > 0.02 else np.nan),
                "weighted_contrib_pce_5pct": wavg("contrib_pce_main") if key == "5pct" else np.nan,
                "weighted_contrib_b2b_5pct": wavg("contrib_b2b_main") if key == "5pct" else np.nan,
                "weighted_contrib_gfcf_5pct": wavg("contrib_gfcf_main") if key == "5pct" else np.nan,
                "weighted_macro_contrib_total_5pct": (
                    wavg("contrib_pce_main") + wavg("contrib_b2b_main") + wavg("contrib_gfcf_main")
                    if key == "5pct" else np.nan
                ),
            })
    summary_df = pd.DataFrame(summary_rows)

    # ------------------------------------------------------------------
    # Top-10 attribution across the entire index
    # ------------------------------------------------------------------
    attr_rows = []
    for s in SCENARIOS:
        key = f"{int(round(s * 100))}pct"
        for h in (5, 10):
            delta_col = f"delta_{h}y_{key}" if key != "5pct" else f"delta_{h}y"
            if delta_col not in out.columns:
                delta_col = f"delta_{h}y_{key}"
            d = out.copy()
            d["_contrib"] = d["weight_norm_pct"] * d[delta_col]
            d["_abs_contrib"] = d["_contrib"].abs()
            valid = d[np.isfinite(d["_contrib"])].copy()
            order = valid.sort_values("_abs_contrib", ascending=False).head(10).index
            abs_total = float(valid["_abs_contrib"].sum())
            cum = 0.0
            for rank, idx in enumerate(order, start=1):
                row = valid.loc[idx]
                c_pp = float(row["_contrib"])
                cum += c_pp
                attr_rows.append({
                    "scenario_driver_growth": s,
                    "scenario": key,
                    "horizon_years": h,
                    "rank": rank,
                    "ticker": row["ticker"],
                    "name": row["name"],
                    "gics_sector": row["gics_sector"],
                    "dominant_bucket": row["dominant_bucket"],
                    "weight_pct": float(row["weight_pct"]),
                    "weight_norm_pct": float(row["weight_norm_pct"]),
                    "implied_rate": float(row[f"implied_{h}y"]),
                    "g_forecast": float(row[f"g_forecast_{key}"]),
                    "delta": float(row[delta_col]),
                    "contribution_pp": c_pp,
                    "cumulative_contribution_pp": cum,
                    "abs_contribution_share": float(row["_abs_contrib"] / abs_total) if abs_total > 0 else np.nan,
                })
    attr_df = pd.DataFrame(attr_rows)

    # ------------------------------------------------------------------
    # Write outputs
    # ------------------------------------------------------------------
    beta_df.to_csv(out_dir / "multifactor_macro_betas.csv", index=False)
    q_all.to_csv(out_dir / "macro_drivers_quarterly.csv", index=False)
    company_out.to_csv(out_dir / "sp500_multifactor_macro_company.csv", index=False)
    summary_df.to_csv(out_dir / "sp500_multifactor_macro_summary.csv", index=False)
    attr_df.to_csv(out_dir / "sp500_multifactor_macro_attribution.csv", index=False)

    # ------------------------------------------------------------------
    # Console summary
    # ------------------------------------------------------------------
    fb_mask = out["alpha_source"] != "company_mean"
    print(f"Unternehmen: {len(out)} | Alpha-Fallback (Sektor-Median): {int(fb_mask.sum())}")
    if fb_mask.any():
        print("Alpha-Fallback-Ticker:", ", ".join(out.loc[fb_mask, "ticker"].astype(str).tolist()))
    print("\nPrimäre Betas (Pooled FE, cluster-robuste SE):")
    cols = ["macro_factor", "driver", "sample", "companies_in_sample", "n_obs", "beta_fe", "se_cluster", "t_stat", "p_value", "r2_within"]
    print(beta_df[beta_df["used_in_model"]][cols].to_string(index=False))
    print("\nRobustheits-Betas:")
    print(beta_df[~beta_df["used_in_model"]][cols].to_string(index=False))
    print("\nIndexergebnis (Hauptszenario 5 %):")
    main_row = summary_df[(summary_df["group"] == "S&P 500") & (summary_df["scenario"] == "5pct")].iloc[0]
    for col in [
        "n_companies", "weight_sum_pct", "weighted_implied_5y", "weighted_g_forecast", "weighted_delta_5y",
        "weighted_implied_10y", "weighted_delta_10y", "median_implied_5y", "median_g_forecast",
        "median_delta_5y", "median_delta_10y", "share_delta_positive_5y", "weighted_share_delta_positive_5y",
        "top1_contrib_5y_pp", "top3_contrib_5y_pp", "top5_contrib_5y_pp", "top10_contrib_5y_pp",
        "top1_contrib_10y_pp", "top3_contrib_10y_pp", "top5_contrib_10y_pp", "top10_contrib_10y_pp",
    ]:
        print(f"  {col}: {main_row[col]}")
    print("\nTop-10-Attribution 5J, 5%-Szenario:")
    a5 = attr_df[(attr_df["scenario"] == "5pct") & (attr_df["horizon_years"] == 5)]
    print(a5[["rank", "ticker", "name", "gics_sector", "weight_pct", "implied_rate", "g_forecast", "delta", "contribution_pp", "cumulative_contribution_pp"]].to_string(index=False))
    print("\nTop-10-Attribution 10J, 5%-Szenario:")
    a10 = attr_df[(attr_df["scenario"] == "5pct") & (attr_df["horizon_years"] == 10)]
    print(a10[["rank", "ticker", "name", "gics_sector", "weight_pct", "implied_rate", "g_forecast", "delta", "contribution_pp", "cumulative_contribution_pp"]].to_string(index=False))
    print(f"\nWrote outputs to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
