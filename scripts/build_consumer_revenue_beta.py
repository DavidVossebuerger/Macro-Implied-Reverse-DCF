#!/usr/bin/env python3
"""Consumer Revenue Beta: PCE-Wachstum, Umsatzwachstum und Sensitivität.

Schätzt für Consumer-nahe Unternehmen (GICS Consumer Discretionary + Staples):
    Revenue Growth_i,t = alpha_i + beta_i * PCE Growth_t + eps_i,t
auf Basis von nominalem PCE-Wachstum (BEA NIPA Tabelle 2.3.5, quartalsweise
im Vorjahresvergleich) und TTM-Umsatzwachstum im Vorjahresvergleich.

Daten:
- Dow Jones Consumer-Titel: Projektfenster 2009–2026, auswertbar 2010Q1–2026Q3 (7 Unternehmen)
- S&P 500 Consumer-Titel: Perplexity-Langhistorie (maximal 2015Q1–2026Q4 geladen),
  TTM/YoY-Panel auswertbar 2016Q3–2026Q3 (80 von 81 Unternehmen)
- Russell 2000 Consumer-Titel: Perplexity-Langhistorie (maximal 2015Q1–2026Q4 geladen),
  TTM/YoY-Panel auswertbar 2016Q3–2026Q3 (257 von 261 Unternehmen mit Historie);
  Implieds aus vereinfachtem Reverse-DCF-Proxy (CFO−CapEx-Marge, Beta 1,0)

Methodik:
- Firmen-OLS: unternehmensspezifisches alpha/beta, R², t-Wert.
- Gepooltes Sektor-beta: Fixed-Effects-Regression mit Firmen-Dummies,
  cluster-robuste Standardfehler nach Unternehmen.
- Sensitivität: alpha wird so kalibriert, dass bei historischem mittleren PCE-
  Wachstum das historische mittlere Umsatzwachstum prognostiziert wird:
      alpha_cal = mean(Revenue Growth) - beta_sector * mean(PCE Growth)
  Prognose bei Szenario s: alpha_cal + beta_sector * s.
- Vergleich mit den impliziten 5J/10J-CAGRs aus dem bestehenden Reverse-DCF-
  Modell; zusätzlich "Required PCE" = PCE-Wachstum, das die Hürde gerade deckt.

Erzeugt (im Output-Ordner):
- consumer_revenue_beta_company.csv
- consumer_revenue_beta_sector.csv
- consumer_spending_sensitivity_matrix.csv
- consumer_spending_sensitivity_summary.csv
- consumer_revenue_beta_coverage.csv
- consumer_revenue_beta_summary.xlsx
- consumer_revenue_beta_dow.png
- consumer_revenue_beta_sensitivity.png
- consumer_revenue_beta.md
sowie data/macro/pce_quarterly.csv
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from matplotlib.ticker import FuncFormatter
from scipy import stats
from openpyxl.styles import Alignment, Font, PatternFill

CONSUMER_SECTORS = ["Consumer Discretionary", "Consumer Staples"]
SCENARIOS = [0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08]
MAIN_SCENARIOS = [0.03, 0.05, 0.07]
GROUPS = ["All Consumer", "Consumer Discretionary", "Consumer Staples"]
WINSOR_Q = (0.01, 0.99)
PRIMARY_SPEC = "trim_abs_50"
TRIM_ABS = 0.50
MIN_OBS_COMPANY = 8
COVD_START = pd.Period("2020Q1", freq="Q")
COVD_END = pd.Period("2021Q4", freq="Q")


def infer_root() -> Path:
    here = Path(__file__).resolve().parent
    if (here / "data").exists():
        return here
    if (here.parent / "data").exists():
        return here.parent
    return Path.cwd()


ROOT = infer_root()
OUT_DIR = ROOT / "results" / "consumer_revenue_beta" if (ROOT / "results").exists() else ROOT
PCE_XLSX = ROOT / "data" / "macro" / "BEA_Section2All_xls.xlsx"
PCE_CSV = ROOT / "data" / "macro" / "pce_quarterly.csv"
DOW_PANEL = ROOT / "data" / "dow" / "history_ttm_panel.pkl"
SP_PANEL_LONG = ROOT / "data" / "sp500" / "history_ttm_panel_long.pkl"
SP_PANEL_SHORT = ROOT / "data" / "sp500" / "history_ttm_panel.pkl"
SP_PANEL = SP_PANEL_LONG if SP_PANEL_LONG.exists() else SP_PANEL_SHORT
DOW_COMPANY_CANDIDATES = [
    ROOT / "results" / "dow" / "dow_reverse_dcf_latest_company.csv",
    ROOT / "dow_reverse_dcf_latest_company.csv",
]
SP_COMPANY_CANDIDATES = [
    ROOT / "results" / "sp500" / "sp500_hybrid_index_company.csv",
    ROOT / "sp500_hybrid_index_company.csv",
]
DOW_COMPANY = next((p for p in DOW_COMPANY_CANDIDATES if p.exists()), DOW_COMPANY_CANDIDATES[0])
SP_COMPANY = next((p for p in SP_COMPANY_CANDIDATES if p.exists()), SP_COMPANY_CANDIDATES[0])
RUSSELL_PANEL_LONG = ROOT / "data" / "russell2000" / "history_ttm_panel_long.pkl"
RUSSELL_CONS_CANDIDATES = [
    ROOT / "russell2000_constituents.csv",
    ROOT / "data" / "constituents" / "russell2000_constituents.csv",
]
RUSSELL_VALUATION_CANDIDATES = [
    ROOT / "russell2000_consumer_valuation.csv",
    ROOT / "results" / "russell2000" / "russell2000_consumer_reverse_dcf.csv",
    ROOT / "results" / "consumer_revenue_beta" / "russell2000_consumer_valuation.csv",
]


# ---------------------------------------------------------------------------
# Formatierung
# ---------------------------------------------------------------------------

def fp(x, digits: float = 1, signed: bool = False) -> str:
    if x is None or pd.isna(x) or not np.isfinite(float(x)):
        return "n/a"
    fmt = f"{{:+.{digits}f}}" if signed else f"{{:.{digits}f}}"
    return fmt.format(float(x) * 100).replace(".", ",") + " %"


def fnum(x, digits: int = 2, signed: bool = False) -> str:
    if x is None or pd.isna(x) or not np.isfinite(float(x)):
        return "n/a"
    fmt = f"{{:+.{digits}f}}" if signed else f"{{:.{digits}f}}"
    return fmt.format(float(x)).replace(".", ",")


def fpp(x, digits: int = 1) -> str:
    """Prozentpunkte; Eingabe in Prozentpunkten."""
    if x is None or pd.isna(x) or not np.isfinite(float(x)):
        return "n/a"
    return f"{float(x):+.{digits}f}".replace(".", ",").replace("+-", "-") + " pp"


# ---------------------------------------------------------------------------
# Daten laden
# ---------------------------------------------------------------------------

def load_pce(xlsx_path: Path) -> pd.DataFrame:
    """Liest nominale PCE (Tabelle 2.3.5, Linie 1 / DPCERC) und YoY."""
    if not xlsx_path.exists():
        raise FileNotFoundError(f"BEA-Datei nicht gefunden: {xlsx_path}")
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    if "T20305-Q" not in wb.sheetnames:
        wb.close()
        raise ValueError("BEA-Tabelle T20305-Q fehlt")
    ws = wb["T20305-Q"]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()
    header = rows[7]
    quarter_cols = [
        (j, str(x)) for j, x in enumerate(header)
        if isinstance(x, str) and re.fullmatch(r"\d{4}Q[1-4]", x.strip())
    ]
    if not quarter_cols:
        raise ValueError("Keine Quartalsspalten in T20305-Q gefunden")
    values = None
    for row in rows[8:]:
        if row and str(row[0]).strip() == "1":
            values = [row[j] for j, _ in quarter_cols]
            break
    if values is None:
        raise ValueError("PCE-Linie 1 in T20305-Q nicht gefunden")
    pce = pd.Series(
        [float(v) if v is not None else np.nan for v in values],
        index=pd.PeriodIndex([q for _, q in quarter_cols], freq="Q"),
        name="pce_nominal_usd_m",
    ).sort_index()
    pce = pce[pce > 0]
    yoy = pce / pce.shift(4) - 1.0
    out = pd.DataFrame({
        "quarter": pce.index.astype(str),
        "pce_nominal_usd_m": pce.values,
        "pce_yoy": yoy.values,
    })
    return out


def nearest_quarter(date) -> pd.Period:
    """Ordnet ein Geschäftsquartalsdatum dem nächsten Kalenderquartalsende zu."""
    d = pd.Timestamp(date)
    best_days = None
    best = None
    for y in (d.year - 1, d.year, d.year + 1):
        for month, day, q in ((3, 31, 1), (6, 30, 2), (9, 30, 3), (12, 31, 4)):
            end = pd.Timestamp(year=y, month=month, day=day)
            days = abs((d - end).days)
            if best_days is None or days < best_days:
                best_days = days
                best = pd.Period(year=y, quarter=q, freq="Q")
    return best


def load_revenue_yoy(panel_path: Path, tickers: set[str], start: pd.Period, end: pd.Period) -> pd.DataFrame:
    if not panel_path.exists():
        raise FileNotFoundError(f"Panel nicht gefunden: {panel_path}")
    panel = pd.read_pickle(panel_path)
    for col in ("ticker", "fiscal_date", "rev_ttm_usd_m"):
        if col not in panel.columns:
            raise ValueError(f"Spalte {col} fehlt in {panel_path}")
    panel = panel[panel["ticker"].isin(tickers)].copy()
    panel["fiscal_date"] = pd.to_datetime(panel["fiscal_date"])
    date_map = {d: nearest_quarter(d) for d in panel["fiscal_date"].unique()}
    panel["quarter"] = panel["fiscal_date"].map(date_map)
    panel["rev_ttm_usd_m"] = pd.to_numeric(panel["rev_ttm_usd_m"], errors="coerce")
    panel = panel[(panel["rev_ttm_usd_m"] > 0) & panel["fiscal_date"].notna()]
    panel = panel.sort_values(["ticker", "fiscal_date"]).drop_duplicates(["ticker", "quarter"], keep="last")
    pivot = panel.pivot_table(index="quarter", columns="ticker", values="rev_ttm_usd_m", aggfunc="last")
    pivot = pivot.sort_index()
    yoy = pivot / pivot.shift(4) - 1.0
    yoy = yoy.loc[(yoy.index >= start) & (yoy.index <= end)]
    try:
        stacked = yoy.stack(future_stack=True)
    except TypeError:
        stacked = yoy.stack()
    long = stacked.dropna().rename("rev_yoy").reset_index()
    long = long[np.isfinite(long["rev_yoy"])]
    long["quarter"] = pd.PeriodIndex(long["quarter"], freq="Q")
    return long[["ticker", "quarter", "rev_yoy"]]


def classify() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dow = pd.read_csv(DOW_COMPANY)
    dow = dow[dow["sector"].isin(CONSUMER_SECTORS)].copy()
    dow = dow[["ticker", "name", "sector", "w_dow_all", "g5", "g10", "model"]].copy()
    dow = dow.rename(columns={"w_dow_all": "weight_frac", "g5": "implied_5y", "g10": "implied_10y"})
    dow["weight_pct"] = dow["weight_frac"] * 100.0

    sp = pd.read_csv(SP_COMPANY)
    sp = sp[sp["sector"].isin(CONSUMER_SECTORS)].copy()
    sp = sp[["ticker", "company", "sector", "weight_pct", "g_5y", "g_10y", "model"]].copy()
    sp = sp.rename(columns={"company": "name", "g_5y": "implied_5y", "g_10y": "implied_10y"})
    sp["weight_frac"] = sp["weight_pct"] / 100.0

    cons_path = next((p for p in RUSSELL_CONS_CANDIDATES if p.exists()), None)
    val_path = next((p for p in RUSSELL_VALUATION_CANDIDATES if p.exists()), None)
    if cons_path is not None and val_path is not None:
        cons = pd.read_csv(cons_path)
        cons = cons[cons["sector"].isin(CONSUMER_SECTORS)].copy()
        val = pd.read_csv(val_path)
        keep = val[val["implied_5y"].notna() & val["implied_10y"].notna()].copy()
        russ = cons[["ticker", "name", "sector", "weight_pct"]].merge(
            keep[["ticker", "implied_5y", "implied_10y", "model"]], on="ticker", how="inner"
        )
        russ["weight_frac"] = russ["weight_pct"] / 100.0
    else:
        russ = pd.DataFrame(columns=["ticker", "name", "sector", "weight_pct", "weight_frac",
                                     "implied_5y", "implied_10y", "model"])
    return dow, sp, russ


def build_dataset(
    dataset: str,
    dataset_label: str,
    companies: pd.DataFrame,
    panel_path: Path,
    start: pd.Period,
    end: pd.Period,
    pce: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tickers = set(companies["ticker"].astype(str))
    rev = load_revenue_yoy(panel_path, tickers, start, end)
    pce_map = pce.copy()
    pce_map["quarter"] = pd.PeriodIndex(pce_map["quarter"], freq="Q")
    pce_map = pce_map[["quarter", "pce_yoy"]].dropna()
    data = rev.merge(pce_map, on="quarter", how="inner")
    data = data.merge(
        companies[["ticker", "name", "sector", "weight_pct", "weight_frac", "implied_5y", "implied_10y", "model"]],
        on="ticker",
        how="left",
    )
    data["dataset"] = dataset
    data["dataset_label"] = dataset_label
    data = data.dropna(subset=["rev_yoy", "pce_yoy"]).sort_values(["ticker", "quarter"]).reset_index(drop=True)
    return data, companies


# ---------------------------------------------------------------------------
# Schätzung
# ---------------------------------------------------------------------------

def estimate_company(df: pd.DataFrame) -> dict:
    y = df["rev_yoy"].to_numpy(dtype=float)
    x = df["pce_yoy"].to_numpy(dtype=float)
    n = len(y)
    out = {
        "n_obs": n, "start_quarter": str(df["quarter"].min()), "end_quarter": str(df["quarter"].max()),
        "mean_rev_yoy": float(np.mean(y)), "mean_pce_yoy": float(np.mean(x)),
        "beta_company": np.nan, "alpha_company": np.nan, "se_company": np.nan,
        "t_company": np.nan, "p_company": np.nan, "r2_company": np.nan,
        "simple_ratio": np.nan,
    }
    if n >= MIN_OBS_COMPANY and np.std(x) > 1e-12:
        X = np.column_stack([np.ones(n), x])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        fitted = X @ coef
        ss_res = float(np.sum((y - fitted) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        out["alpha_company"] = float(coef[0])
        out["beta_company"] = float(coef[1])
        out["r2_company"] = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan
        if n > 2:
            sxx = float(np.sum((x - np.mean(x)) ** 2))
            se = np.sqrt((ss_res / (n - 2)) / sxx) if sxx > 0 else np.nan
            if np.isfinite(se) and se > 0:
                t_val = out["beta_company"] / se
                out["se_company"] = float(se)
                out["t_company"] = float(t_val)
                out["p_company"] = float(2.0 * stats.t.sf(abs(t_val), df=n - 2))
    if out["mean_pce_yoy"] > 0:
        out["simple_ratio"] = float(out["mean_rev_yoy"] / out["mean_pce_yoy"])
    return out


def pooled_fe(df: pd.DataFrame) -> dict:
    """Fixed-Effects-beta (Firmen-Dummies) mit cluster-robusten SE nach Firma."""
    d = df[["ticker", "rev_yoy", "pce_yoy"]].dropna().copy()
    n = len(d)
    firms = d["ticker"].nunique()
    out = {
        "n_obs": n, "n_firms": int(firms), "beta_fe": np.nan, "se_cluster": np.nan,
        "t_stat": np.nan, "p_value": np.nan, "ci_low": np.nan, "ci_high": np.nan,
        "r2_within": np.nan, "mean_rev_yoy": np.nan, "mean_pce_yoy": np.nan,
        "median_company_beta": np.nan, "p10_company_beta": np.nan, "p90_company_beta": np.nan,
    }
    if n == 0:
        return out
    out["mean_rev_yoy"] = float(d["rev_yoy"].mean())
    out["mean_pce_yoy"] = float(d["pce_yoy"].mean())
    company_betas = []
    for _, g in d.groupby("ticker"):
        if len(g) >= MIN_OBS_COMPANY and g["pce_yoy"].std() > 1e-12:
            Xg = np.column_stack([np.ones(len(g)), g["pce_yoy"].to_numpy(float)])
            coef, *_ = np.linalg.lstsq(Xg, g["rev_yoy"].to_numpy(float), rcond=None)
            company_betas.append(float(coef[1]))
    if company_betas:
        out["median_company_beta"] = float(np.median(company_betas))
        out["p10_company_beta"] = float(np.percentile(company_betas, 10))
        out["p90_company_beta"] = float(np.percentile(company_betas, 90))

    if firms < 2 or d["pce_yoy"].std() <= 1e-12:
        if firms == 1 and len(d) >= 3:
            X = np.column_stack([np.ones(n), d["pce_yoy"].to_numpy(float)])
            coef, *_ = np.linalg.lstsq(X, d["rev_yoy"].to_numpy(float), rcond=None)
            out["beta_fe"] = float(coef[1])
            out["se_cluster"] = np.nan
        return out

    cat = pd.Categorical(d["ticker"])
    dummies = pd.get_dummies(cat, drop_first=True, dtype=float).to_numpy()
    X = np.column_stack([np.ones(n), dummies, d["pce_yoy"].to_numpy(float)])
    y = d["rev_yoy"].to_numpy(float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    beta = float(coef[-1])
    resid = y - X @ coef
    k = X.shape[1]

    # Within-R²
    dm = d.groupby("ticker")[["rev_yoy", "pce_yoy"]].transform("mean")
    yy = (d["rev_yoy"] - dm["rev_yoy"]).to_numpy(float)
    xx = (d["pce_yoy"] - dm["pce_yoy"]).to_numpy(float)
    within_resid = yy - beta * xx
    ss_tot_within = float(np.sum(yy ** 2))
    out["beta_fe"] = beta
    out["r2_within"] = float(1.0 - np.sum(within_resid ** 2) / ss_tot_within) if ss_tot_within > 0 else np.nan

    # Cluster-robuste Kovarianz (Cluster = Firma)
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
    var_beta = max(float(V[-1, -1]), 0.0)
    se = float(np.sqrt(var_beta))
    out["se_cluster"] = se
    if se > 0:
        t_val = beta / se
        df = max(firms - 1, 1)
        crit = float(stats.t.ppf(0.975, df=df))
        out["t_stat"] = float(t_val)
        out["p_value"] = float(2.0 * stats.t.sf(abs(t_val), df=df))
        out["ci_low"] = float(beta - crit * se)
        out["ci_high"] = float(beta + crit * se)
    return out


def spec_data(base: pd.DataFrame, spec: str) -> pd.DataFrame:
    if spec == "full":
        return base.copy()
    if spec == "winsor_1_99":
        d = base.copy()
        lo, hi = d["rev_yoy"].quantile(WINSOR_Q[0]), d["rev_yoy"].quantile(WINSOR_Q[1])
        d["rev_yoy"] = d["rev_yoy"].clip(lo, hi)
        return d
    if spec == "trim_abs_50":
        return base[base["rev_yoy"].abs() <= TRIM_ABS].copy()
    if spec == "ex_covid":
        return base[~base["quarter"].between(COVD_START, COVD_END)].copy()
    raise ValueError(spec)


def group_mask(df: pd.DataFrame, group: str) -> pd.Series:
    if group == "All Consumer":
        return pd.Series(True, index=df.index)
    return df["sector"] == group


def build_sector_table(data: pd.DataFrame, dataset: str, label: str) -> pd.DataFrame:
    rows = []
    specs = ["full", "winsor_1_99", "trim_abs_50", "ex_covid"]
    for group in GROUPS:
        base = data[group_mask(data, group)].copy()
        if base.empty:
            continue
        for spec in specs:
            d = spec_data(base, spec)
            if len(d) == 0:
                continue
            res = pooled_fe(d)
            res.update({
                "dataset": dataset, "dataset_label": label, "spec": spec, "group": group,
                "primary": spec == PRIMARY_SPEC,
            })
            rows.append(res)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Sensitivität
# ---------------------------------------------------------------------------

def build_company_and_sensitivity(
    data: pd.DataFrame,
    companies: pd.DataFrame,
    dataset: str,
    label: str,
    sector_table: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sector_beta = {}
    for _, r in sector_table[sector_table["primary"]].iterrows():
        sector_beta[(str(r["dataset"]), r["group"])] = (float(r["beta_fe"]), float(r["se_cluster"]))
    fallback = sector_beta.get((dataset, "All Consumer"), (np.nan, np.nan))

    estimates = []
    data_est = spec_data(data, PRIMARY_SPEC)
    for ticker, g in data_est.groupby("ticker"):
        est = estimate_company(g)
        meta = companies.loc[companies["ticker"] == ticker].iloc[0]
        beta_sec, se_sec = sector_beta.get((dataset, meta["sector"]), fallback)
        est.update({
            "dataset": dataset, "dataset_label": label, "ticker": ticker,
            "name": meta["name"], "sector": meta["sector"],
            "weight_pct": float(meta["weight_pct"]),
            "beta_sector": beta_sec, "beta_sector_se": se_sec,
            "implied_5y": float(meta["implied_5y"]),
            "implied_10y": float(meta["implied_10y"]),
            "model": meta.get("model", ""),
        })
        alpha_cal = est["mean_rev_yoy"] - beta_sec * est["mean_pce_yoy"]
        est["alpha_calibrated"] = float(alpha_cal)
        for s in SCENARIOS:
            key = f"{int(round(s * 100))}pct"
            est[f"pred_growth_{key}"] = float(alpha_cal + beta_sec * s)
        for h in (5, 10):
            imp = est[f"implied_{h}y"]
            est[f"gap_{h}y_5pct"] = float(est["pred_growth_5pct"] - imp)
            est[f"required_pce_{h}y"] = (
                float((imp - alpha_cal) / beta_sec) if beta_sec is not None and beta_sec > 1e-9 else np.nan
            )
        for s in MAIN_SCENARIOS:
            key = f"{int(round(s * 100))}pct"
            est[f"delta_5y_{key}"] = float(est["implied_5y"] - est[f"pred_growth_{key}"])
            est[f"delta_10y_{key}"] = float(est["implied_10y"] - est[f"pred_growth_{key}"])
        # Alternative nur als Diagnose: Prognose mit rohem Firmen-beta
        est["pred_growth_5pct_company_beta"] = (
            float(est["alpha_company"] + est["beta_company"] * 0.05)
            if np.isfinite(est["beta_company"]) and np.isfinite(est["alpha_company"]) else np.nan
        )
        est["gap_5y_5pct_company_beta"] = est["pred_growth_5pct_company_beta"] - est["implied_5y"]
        est["gap_10y_5pct_company_beta"] = est["pred_growth_5pct_company_beta"] - est["implied_10y"]
        estimates.append(est)

    company_df = pd.DataFrame(estimates).sort_values(
        ["sector", "weight_pct"], ascending=[True, False]
    ).reset_index(drop=True)
    # Spaltenreihenfolge
    first = [
        "dataset", "dataset_label", "ticker", "name", "sector", "weight_pct",
        "n_obs", "start_quarter", "end_quarter", "mean_rev_yoy", "mean_pce_yoy",
        "beta_company", "alpha_company", "se_company", "t_company", "p_company", "r2_company",
        "simple_ratio", "beta_sector", "beta_sector_se", "alpha_calibrated",
        "implied_5y", "implied_10y", "model",
    ]
    pred_cols = [f"pred_growth_{int(round(s * 100))}pct" for s in SCENARIOS]
    delta_cols = (
        [f"delta_{h}y_{int(round(s * 100))}pct" for s in MAIN_SCENARIOS for h in (5, 10)]
    )
    extra = [
        "pred_growth_5pct_company_beta", "gap_5y_5pct_company_beta", "gap_10y_5pct_company_beta",
        "gap_5y_5pct", "gap_10y_5pct", "required_pce_5y", "required_pce_10y",
    ] + delta_cols
    company_df = company_df[first + pred_cols + extra]

    matrix_cols = (
        ["dataset", "dataset_label", "ticker", "name", "sector", "weight_pct",
         "beta_sector", "beta_sector_se", "alpha_calibrated"]
        + pred_cols
        + ["implied_5y", "implied_10y", "gap_5y_5pct", "gap_10y_5pct", "required_pce_5y", "required_pce_10y"]
    )
    matrix = company_df[matrix_cols].rename(
        columns={f"pred_growth_{int(round(s * 100))}pct": f"growth_{int(round(s * 100))}pct" for s in SCENARIOS}
    )
    return company_df, matrix


def build_summary(company_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    datasets = list(company_df["dataset"].drop_duplicates())
    for dataset in datasets:
        dset = company_df[company_df["dataset"] == dataset]
        label = dset["dataset_label"].iloc[0]
        for group in GROUPS:
            d = dset[group_mask(dset, group)].copy()
            if d.empty:
                continue
            for s in MAIN_SCENARIOS:
                key = f"{int(round(s * 100))}pct"
                pred_col = f"pred_growth_{key}"
                dvalid = d[d[pred_col].notna() & d["weight_pct"].notna() & (d["weight_pct"] > 0)].copy()
                if dvalid.empty:
                    continue
                w = dvalid["weight_pct"].to_numpy(float)
                wsum = float(np.sum(w))

                def wavg(col):
                    v = dvalid[col].to_numpy(float)
                    mask = np.isfinite(v)
                    if not mask.any() or np.sum(w[mask]) == 0:
                        return np.nan
                    return float(np.sum(v[mask] * w[mask]) / np.sum(w[mask]))

                weighted_pred = wavg(pred_col)
                weighted_imp5 = wavg("implied_5y")
                weighted_imp10 = wavg("implied_10y")
                pred = dvalid[pred_col].to_numpy(float)
                imp5 = dvalid["implied_5y"].to_numpy(float)
                imp10 = dvalid["implied_10y"].to_numpy(float)
                req5 = dvalid["required_pce_5y"].to_numpy(float)
                req10 = dvalid["required_pce_10y"].to_numpy(float)
                above5 = imp5 > pred
                above10 = imp10 > pred
                req5_valid = np.isfinite(req5)
                req10_valid = np.isfinite(req10)
                rows.append({
                    "dataset": dataset, "dataset_label": label, "group": group,
                    "scenario_pce_growth": float(s),
                    "n_companies": int(len(dvalid)),
                    "weight_sum_pct": wsum,
                    "weighted_pred_growth": weighted_pred,
                    "weighted_implied_5y": weighted_imp5,
                    "weighted_implied_10y": weighted_imp10,
                    "weighted_gap_5y": weighted_pred - weighted_imp5,
                    "weighted_gap_10y": weighted_pred - weighted_imp10,
                    "median_pred_growth": float(np.median(pred)),
                    "median_implied_5y": float(np.median(imp5)),
                    "median_implied_10y": float(np.median(imp10)),
                    "median_gap_5y": float(np.median(pred - imp5)),
                    "median_gap_10y": float(np.median(pred - imp10)),
                    "share_implied_above_pred_5y": float(np.mean(above5)),
                    "weighted_share_implied_above_pred_5y": float(np.sum(w[above5]) / wsum),
                    "share_implied_above_pred_10y": float(np.mean(above10)),
                    "weighted_share_implied_above_pred_10y": float(np.sum(w[above10]) / wsum),
                    "median_required_pce_5y": float(np.median(req5[req5_valid])) if req5_valid.any() else np.nan,
                    "share_required_pce_gt_10pct_5y": float(np.mean(req5[req5_valid] > 0.10)) if req5_valid.any() else np.nan,
                    "share_required_pce_gt_10pct_10y": float(np.mean(req10[req10_valid] > 0.10)) if req10_valid.any() else np.nan,
                })
    return pd.DataFrame(rows)




def build_calibrated_delta(company_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Bottom-up kalibrierte Deltas: Delta_i = Implied_i - (alpha_cal_i + beta_sector * PCE).

    Positive Werte = eingepreiste Wachstumshuerde liegt ueber der makro-kalibrierten Prognose.
    Gewichtung: Indexgewichte innerhalb der Gruppe (auf 100 % normalisiert).
    """
    company_rows = []
    summary_rows = []
    attrib_rows = []
    for dataset in list(company_df["dataset"].drop_duplicates()):
        dset = company_df[company_df["dataset"] == dataset].copy()
        label = dset["dataset_label"].iloc[0]
        # Alle Unternehmen mit Prognose (inkl. Gewicht 0, Beitrag dann 0)
        dall = dset[dset["pred_growth_5pct"].notna()].copy()
        wsum_all = float(dall.loc[dall["weight_pct"] > 0, "weight_pct"].sum())
        dall["weight_norm_pct"] = np.where(
            (dall["weight_pct"] > 0) & (wsum_all > 0), dall["weight_pct"] / wsum_all * 100.0, 0.0
        )
        pred_main = [f"pred_growth_{int(round(s * 100))}pct" for s in MAIN_SCENARIOS]
        delta_cols = [f"delta_{h}y_{int(round(s * 100))}pct" for s in MAIN_SCENARIOS for h in (5, 10)]
        contrib_cols = []
        for s in MAIN_SCENARIOS:
            key = f"{int(round(s * 100))}pct"
            for h in (5, 10):
                c = f"contribution_{h}y_{key}_pp"
                dall[c] = dall["weight_norm_pct"] * dall[f"delta_{h}y_{key}"]
                contrib_cols.append(c)
        out_cols = (
            ["dataset", "dataset_label", "ticker", "name", "sector", "weight_pct", "weight_norm_pct",
             "n_obs", "beta_sector", "alpha_calibrated", "mean_rev_yoy", "implied_5y", "implied_10y"]
            + pred_main + delta_cols + contrib_cols
            + ["required_pce_5y", "required_pce_10y", "model"]
        )
        company_rows.append(dall[out_cols].sort_values("weight_pct", ascending=False))

        for group in GROUPS:
            d = dset[group_mask(dset, group)].copy()
            if d.empty:
                continue
            for s in MAIN_SCENARIOS:
                key = f"{int(round(s * 100))}pct"
                pred_col = f"pred_growth_{key}"
                dv = d[d[pred_col].notna() & d["weight_pct"].notna() & (d["weight_pct"] > 0)].copy()
                if dv.empty:
                    continue
                w = dv["weight_pct"].to_numpy(float)
                wsum = float(np.sum(w))
                if wsum <= 0:
                    continue
                wn = w / wsum
                d5 = dv[f"delta_5y_{key}"].to_numpy(float)
                d10 = dv[f"delta_10y_{key}"].to_numpy(float)
                pred = dv[pred_col].to_numpy(float)
                imp5 = dv["implied_5y"].to_numpy(float)
                imp10 = dv["implied_10y"].to_numpy(float)
                m5 = np.isfinite(d5) & np.isfinite(pred) & np.isfinite(imp5)
                m10 = np.isfinite(d10) & np.isfinite(pred) & np.isfinite(imp10)

                def wavg_vals(v, mask):
                    mm = mask & np.isfinite(v)
                    if not mm.any() or np.sum(w[mm]) <= 0:
                        return np.nan
                    return float(np.sum(v[mm] * w[mm]) / np.sum(w[mm]))

                w_d5 = wavg_vals(d5, m5)
                w_d10 = wavg_vals(d10, m10)
                contrib5 = np.where(m5, wn * d5, np.nan)
                contrib10 = np.where(m10, wn * d10, np.nan)
                c5 = np.sort(contrib5[np.isfinite(contrib5)])[::-1] if np.isfinite(contrib5).any() else np.array([])
                c10 = np.sort(contrib10[np.isfinite(contrib10)])[::-1] if np.isfinite(contrib10).any() else np.array([])

                def top_sum(c, k):
                    return float(np.sum(c[:k]) * 100.0) if len(c) else np.nan

                rows = {
                    "dataset": dataset, "dataset_label": label, "group": group,
                    "scenario_pce_growth": float(s),
                    "n_companies": int(len(dv)),
                    "weight_sum_pct": wsum,
                    "weighted_implied_5y": wavg_vals(imp5, m5),
                    "weighted_pred_growth": wavg_vals(pred, m5 & m10),
                    "weighted_delta_5y": w_d5,
                    "weighted_implied_10y": wavg_vals(imp10, m10),
                    "weighted_delta_10y": w_d10,
                    "median_implied_5y": float(np.median(imp5[m5])) if m5.any() else np.nan,
                    "median_pred_growth": float(np.median(pred[m5 & m10])) if (m5 & m10).any() else np.nan,
                    "median_delta_5y": float(np.median(d5[m5])) if m5.any() else np.nan,
                    "median_delta_10y": float(np.median(d10[m10])) if m10.any() else np.nan,
                    "share_delta_positive_5y": float(np.mean(d5[m5] > 0)) if m5.any() else np.nan,
                    "weighted_share_delta_positive_5y": float(np.sum(w[m5 & (d5 > 0)]) / np.sum(w[m5])) if m5.any() else np.nan,
                    "share_delta_positive_10y": float(np.mean(d10[m10] > 0)) if m10.any() else np.nan,
                    "weighted_share_delta_positive_10y": float(np.sum(w[m10 & (d10 > 0)]) / np.sum(w[m10])) if m10.any() else np.nan,
                    "top1_contrib_5y_pp": top_sum(c5, 1), "top3_contrib_5y_pp": top_sum(c5, 3),
                    "top5_contrib_5y_pp": top_sum(c5, 5), "top10_contrib_5y_pp": top_sum(c5, 10),
                    "top5_share_of_weighted_delta_5y": (top_sum(c5, 5) / 100.0 / w_d5) if (np.isfinite(w_d5) and w_d5 > 0.02) else np.nan,
                    "top1_contrib_10y_pp": top_sum(c10, 1), "top3_contrib_10y_pp": top_sum(c10, 3),
                    "top5_contrib_10y_pp": top_sum(c10, 5), "top10_contrib_10y_pp": top_sum(c10, 10),
                    "top5_share_of_weighted_delta_10y": (top_sum(c10, 5) / 100.0 / w_d10) if (np.isfinite(w_d10) and w_d10 > 0.02) else np.nan,
                }
                summary_rows.append(rows)

                if group == "All Consumer":
                    for h in (5, 10):
                        delta_col = f"delta_{h}y_{key}"
                        imp_col = f"implied_{h}y"
                        contrib_dec = wn * dv[delta_col].to_numpy(float)
                        m = np.isfinite(contrib_dec) & np.isfinite(dv[delta_col].to_numpy(float))
                        if not m.any():
                            continue
                        valid_idx = np.where(m)[0]
                        order = valid_idx[np.argsort(-np.abs(contrib_dec[valid_idx]))][:10]
                        abs_total = float(np.sum(np.abs(contrib_dec[valid_idx])))
                        cum = 0.0
                        for rank, idx in enumerate(order, start=1):
                            row = dv.iloc[idx]
                            c_pp = float(contrib_dec[idx] * 100.0)
                            cum += c_pp
                            attrib_rows.append({
                                "dataset": dataset, "dataset_label": label, "group": group,
                                "scenario_pce_growth": float(s), "horizon_years": int(h), "rank": rank,
                                "ticker": row["ticker"], "name": row["name"], "sector": row["sector"],
                                "weight_pct": float(row["weight_pct"]),
                                "weight_norm_pct": float(wn[idx] * 100.0),
                                "implied_rate": float(row[imp_col]),
                                "pred_growth": float(row[pred_col]),
                                "delta": float(row[delta_col]),
                                "contribution_pp": c_pp,
                                "cumulative_contribution_pp": cum,
                                "abs_contribution_share": float(abs(contrib_dec[idx]) / abs_total) if abs_total > 0 else np.nan,
                            })

    delta_company = pd.concat(company_rows, ignore_index=True) if company_rows else pd.DataFrame()
    delta_summary = pd.DataFrame(summary_rows)
    delta_attribution = pd.DataFrame(attrib_rows)
    return delta_company, delta_summary, delta_attribution


def build_coverage(dataset: str, label: str, all_companies: pd.DataFrame, company_df: pd.DataFrame, data: pd.DataFrame) -> dict:
    total = len(all_companies)
    est = company_df[company_df["dataset"] == dataset]
    tickets_est = set(est["ticker"])
    excluded = all_companies[~all_companies["ticker"].isin(tickets_est)]
    weight_total = float(all_companies["weight_pct"].sum())
    weight_est = float(all_companies.loc[all_companies["ticker"].isin(tickets_est), "weight_pct"].sum())
    return {
        "dataset": dataset, "dataset_label": label,
        "companies_total": int(total), "companies_estimated": int(len(est)),
        "companies_excluded": int(len(excluded)),
        "excluded_tickers": ", ".join(excluded["ticker"].astype(str)),
        "weight_total_pct": weight_total, "weight_estimated_pct": weight_est,
        "coverage_weight_pct": (weight_est / weight_total * 100.0) if weight_total > 0 else np.nan,
        "n_obs": int(len(data)), "start_quarter": str(data["quarter"].min()), "end_quarter": str(data["quarter"].max()),
    }


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def style_axes(ax):
    ax.grid(axis="both", color="#E5E5E5", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors="#555555", labelsize=9)


def make_charts(dow_data: pd.DataFrame, dow_company: pd.DataFrame, summary: pd.DataFrame, out_dir: Path):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#BFBFBF",
        "axes.linewidth": 0.8, "axes.labelcolor": "#333333", "xtick.color": "#555555",
        "ytick.color": "#555555", "figure.facecolor": "white", "axes.facecolor": "white",
    })
    navy, orange, teal, grey = "#1F3864", "#C55A11", "#2F75B5", "#7F7F7F"
    sector_colors = {"Consumer Discretionary": orange, "Consumer Staples": teal}

    # Chart 1: Streuung PCE vs Umsatzwachstum + Firmen-Betas Dow
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.28})
    ax = axes[0]
    for sec in CONSUMER_SECTORS:
        d = dow_data[dow_data["sector"] == sec]
        ax.scatter(d["pce_yoy"] * 100, d["rev_yoy"] * 100, s=18, alpha=0.45,
                   color=sector_colors[sec], label=sec)
        # Pooled-FE-Linie durch Gruppenmittel (nur zur Visualisierung)
        if len(d):
            dm = d.groupby("ticker")[["rev_yoy", "pce_yoy"]].transform("mean")
            xx = d["pce_yoy"] - dm["pce_yoy"]
            yy = d["rev_yoy"] - dm["rev_yoy"]
            beta = float((xx * yy).sum() / (xx * xx).sum()) if (xx * xx).sum() > 0 else np.nan
            if np.isfinite(beta):
                xs = np.linspace(d["pce_yoy"].min(), d["pce_yoy"].max(), 20)
                ys = d["rev_yoy"].mean() + beta * (xs - d["pce_yoy"].mean())
                ax.plot(xs * 100, ys * 100, color=sector_colors[sec], lw=2.2)
                ax.text(0.02, 0.95 if sec == "Consumer Discretionary" else 0.88,
                        f"{sec}: β_FE = {beta:.2f}".replace(".", ","),
                        transform=ax.transAxes, color=sector_colors[sec], fontsize=9.5)
    ax.axhline(0, color="#999999", lw=0.7)
    ax.axvline(0, color="#999999", lw=0.7)
    ax.set_xlabel("Nominales PCE-Wachstum YoY (%)")
    ax.set_ylabel("TTM-Umsatzwachstum YoY (%)")
    title_window = f"{dow_data['quarter'].min()}–{dow_data['quarter'].max()}"
    ax.set_title(f"Dow-Consumer: PCE- vs Umsatzwachstum ({title_window})",
                 loc="left", fontsize=11.5, fontweight="bold", color=navy)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")

    ax = axes[1]
    d = dow_company.sort_values("beta_company")
    colors = [sector_colors.get(s, grey) for s in d["sector"]]
    y_pos = np.arange(len(d))
    err_low = np.maximum(0, d["beta_company"] - (d["beta_company"] - 1.96 * d["se_company"]))
    err_high = np.maximum(0, (d["beta_company"] + 1.96 * d["se_company"]) - d["beta_company"])
    ax.barh(y_pos, d["beta_company"], color=colors, height=0.62, alpha=0.85)
    ax.errorbar(d["beta_company"], y_pos, xerr=[err_low, err_high], fmt="none",
                ecolor="#333333", elinewidth=1.2, capsize=3)
    ax.axvline(0, color="#333333", lw=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(d["ticker"], fontsize=9)
    lows = (d["beta_company"] - 1.96 * d["se_company"]).min()
    highs = (d["beta_company"] + 1.96 * d["se_company"]).max()
    ax.set_xlim(min(float(lows) - 0.35, -0.5), float(highs) + 0.30)
    ax.set_xlabel("Revenue-Beta (OLS, 95%-KI)")
    ax.set_title("Firmen-Betas Dow-Consumer", loc="left", fontsize=11.5, fontweight="bold", color=navy)
    style_axes(ax)
    for yi, (_, row) in enumerate(d.iterrows()):
        if row["beta_company"] >= 0:
            xpos = max(row["beta_company"], row["beta_company"] + 1.96 * row["se_company"]) + 0.05
            ha = "left"
        else:
            xpos = min(row["beta_company"], row["beta_company"] - 1.96 * row["se_company"]) - 0.06
            ha = "right"
        ax.text(xpos, yi, f"{row['beta_company']:.2f}".replace(".", ","),
                va="center", ha=ha, fontsize=8.5, color="#222222")
    fig.text(0.02, -0.02, "PCE = nominale Personal Consumption Expenditures (BEA, Tabelle 2.3.5), Quartal im Vorjahresvergleich. "
             "Umsatz = TTM-Umsatz, Geschäftsquartal dem nächsten Kalenderquartalsende zugeordnet. Linie = Fixed-Effects-Steigung durch Gruppenmittel.",
             fontsize=7.5, color="#666666")
    fig.subplots_adjust(left=0.075, right=0.99, top=0.88, bottom=0.17, wspace=0.28)
    fig.savefig(out_dir / "consumer_revenue_beta_dow.png", dpi=200, bbox_inches="tight")
    plt.close(fig)



def make_chart_sensitivity(company_df: pd.DataFrame, summary: pd.DataFrame, out_dir: Path):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#BFBFBF",
        "axes.linewidth": 0.8, "axes.labelcolor": "#333333", "xtick.color": "#555555",
        "ytick.color": "#555555", "figure.facecolor": "white", "axes.facecolor": "white",
    })
    navy, orange = "#1F3864", "#C55A11"
    grid = np.linspace(0.02, 0.08, 25)
    label_map = {
        ds: str(company_df.loc[company_df["dataset"] == ds, "dataset_label"].iloc[0])
        for ds in company_df["dataset"].drop_duplicates()
    }
    dataset_order = [ds for ds in ("dow", "sp500", "russell") if ds in label_map]
    datasets = [(ds, label_map[ds]) for ds in dataset_order]
    ncols = max(len(datasets), 1)
    fig, axes = plt.subplots(2, ncols, figsize=(5.2 * ncols + 1.0, 8.8), gridspec_kw={"hspace": 0.42, "wspace": 0.22}, squeeze=False)
    for col, (dataset, title) in enumerate(datasets):
        dset = company_df[(company_df["dataset"] == dataset) & (company_df["weight_pct"] > 0)].copy()
        if dset.empty:
            continue
        w = dset["weight_pct"].to_numpy(float)
        pred_weighted = []
        pred_median = []
        for s in grid:
            pred = dset["alpha_calibrated"].to_numpy(float) + dset["beta_sector"].to_numpy(float) * s
            pred_weighted.append(float(np.sum(pred * w) / np.sum(w)))
            pred_median.append(float(np.median(pred)))
        for row, agg in enumerate(("weighted", "median")):
            ax = axes[row, col]
            if agg == "weighted":
                curve = np.array(pred_weighted)
                imp5 = float(np.sum(dset["implied_5y"].to_numpy(float) * w) / np.sum(w))
                imp10 = float(np.sum(dset["implied_10y"].to_numpy(float) * w) / np.sum(w))
                label_agg = "gewichtet"
            else:
                curve = np.array(pred_median)
                imp5 = float(np.median(dset["implied_5y"]))
                imp10 = float(np.median(dset["implied_10y"]))
                label_agg = "Median"
            ax.plot(grid * 100, curve * 100, color=orange, lw=2.5, label=f"Prognose ({label_agg})")
            ax.axhline(imp5 * 100, color=navy, lw=1.8, label=f"Implied 5J ({label_agg}): {imp5 * 100:.1f} %")
            ax.axhline(imp10 * 100, color=navy, lw=1.4, ls="--", label=f"Implied 10J ({label_agg}): {imp10 * 100:.1f} %")
            ax.axvline(5.0, color="#999999", lw=0.8, ls=":")
            ax.set_xlim(2, 8)
            ax.set_xticks([2, 3, 4, 5, 6, 7, 8])
            ax.set_xlabel("Nominales PCE-Wachstum p.a. (%)")
            ax.set_ylabel("Umsatzwachstum p.a. (%)")
            ax.set_title(f"{label_agg} · {title}", loc="left", fontsize=10.5, fontweight="bold", color=navy)
            ax.grid(axis="both", color="#E5E5E5", lw=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f} %"))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f} %"))
            ylo = min(0.0, float(np.min(curve)) * 100, imp10 * 100, imp5 * 100)
            yhi = max(float(np.max(curve)) * 100, imp10 * 100, imp5 * 100)
            pad = max((yhi - ylo) * 0.14, 1.0)
            ax.set_ylim(ylo - 0.5, yhi + pad)
            ax.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
    fig.suptitle("Consumer-Sensitivität: PCE-Szenarien vs. implizite 5J/10J-Wachstumshürden",
                 x=0.02, y=0.985, ha="left", fontsize=14, fontweight="bold", color=navy)
    fig.text(0.02, 0.015,
             "Prognose = alpha_cal + beta_sector × PCE-Wachstum; alpha_cal so kalibriert, dass bei historischem mittleren PCE-Wachstum "
             "das historische mittlere Umsatzwachstum gilt. Gewichtet mit Indexgewichten. S&P-500- und Russell-2000-Historie ab 2015Q1 (Perplexity-Maximum).",
             fontsize=7.8, color="#666666")
    fig.subplots_adjust(top=0.88, bottom=0.11, left=0.07, right=0.985, hspace=0.45, wspace=0.20)
    fig.savefig(out_dir / "consumer_revenue_beta_sensitivity.png", dpi=200, bbox_inches="tight")
    plt.close(fig)



def make_chart_calibrated_delta(delta_summary: pd.DataFrame, delta_attribution: pd.DataFrame, out_dir: Path):
    targets = [ds for ds in ("sp500", "russell") if (delta_summary["dataset"] == ds).any()]
    if not targets:
        targets = list(delta_summary["dataset"].drop_duplicates())
    n = max(len(targets), 1)
    fig, axes = plt.subplots(1, n, figsize=(6.4 * n, 5.6), squeeze=False)
    pos_col, neg_col = "#C0392B", "#2E86AB"
    for ax, ds in zip(axes[0], targets):
        lab = delta_summary.loc[delta_summary["dataset"] == ds, "dataset_label"].iloc[0]
        summ = delta_summary[(delta_summary["dataset"] == ds) & (delta_summary["group"] == "All Consumer")
                             & (np.isclose(delta_summary["scenario_pce_growth"], 0.05))]
        att = delta_attribution[(delta_attribution["dataset"] == ds)
                                & (np.isclose(delta_attribution["scenario_pce_growth"], 0.05))
                                & (delta_attribution["horizon_years"] == 5)].copy()
        att = att.sort_values("contribution_pp", ascending=True)
        y = np.arange(len(att))
        vals = att["contribution_pp"].to_numpy(float)
        ax.barh(y, vals, color=[pos_col if v > 0 else neg_col for v in vals], height=0.68)
        ax.axvline(0, color="#333333", lw=0.9)
        ax.set_yticks(y)
        ax.set_yticklabels(att["ticker"].astype(str), fontsize=8.5)
        ax.set_xlabel("Beitrag zum 5J-Delta bei 5 % PCE (Prozentpunkte)", fontsize=9)
        title = "Top-Beiträge zum kalibrierten 5J-Delta · " + ("S&P 500 Consumer" if ds == "sp500" else "Russell 2000 Consumer")
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color="#1F3864", pad=24)
        ax.grid(axis="x", color="#E5E5E5", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        if not summ.empty:
            r = summ.iloc[0]
            ax.text(0.0, 1.005,
                    f"Index-Delta 5J gewichtet: {r['weighted_delta_5y'] * 100:+.1f} pp · Median: {r['median_delta_5y'] * 100:+.1f} pp · "
                    f"Top 5: {r['top5_contrib_5y_pp']:+.1f} pp",
                    transform=ax.transAxes, fontsize=8.0, color="#444444", va="bottom")
        # labels at bar ends
        xmin, xmax = min(0.0, vals.min()) if len(vals) else 0.0, max(0.0, vals.max()) if len(vals) else 1.0
        span = max(xmax - xmin, 1e-6)
        ax.set_xlim(xmin - 0.28 * span, xmax + 0.28 * span)
        for yi, v in zip(y, vals):
            ha = "left" if v >= 0 else "right"
            off = 0.015 * span if v >= 0 else -0.015 * span
            ax.text(v + off, yi, f"{v:+.1f}", va="center", ha=ha, fontsize=7.5, color="#333333")
    fig.suptitle("Kalibriertes Consumer-Delta: Implied-Wachstum minus makro-kalibrierte Prognose (5 % PCE, 5J)",
                 x=0.02, y=1.01, ha="left", fontsize=14, fontweight="bold", color="#1F3864")
    fig.text(0.02, -0.03,
             "Delta_i = Implied_i − (alpha_cal_i + beta_sector × 5 % PCE). Positiv = eingepreiste Hürde über Prognose (Überbewertung), negativ = Prognose über Hürde. "
             "Beitrag = normiertes Indexgewicht innerhalb der Consumer-Gruppe × Delta; Top 10 nach absolutem Beitrag. Keine Anlageberatung.",
             fontsize=7.8, color="#666666")
    fig.subplots_adjust(top=0.84, bottom=0.18, left=0.08, right=0.985, wspace=0.28)
    fig.savefig(out_dir / "consumer_calibrated_delta.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Excel / Markdown
# ---------------------------------------------------------------------------

def style_workbook(path: Path):
    wb = openpyxl.load_workbook(path)
    rate_markers = ("rev_yoy", "implied_", "alpha_", "pred_growth", "gap_", "required_pce",
                    "growth_", "scenario_pce_growth", "share_", "weighted_pred", "weighted_implied",
                    "weighted_gap", "median_pred", "median_implied", "median_gap", "median_required",
                    "delta_", "weighted_delta", "median_delta", "implied_rate")
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        headers = [str(c.value or "") for c in ws[1]]
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F3864")
            cell.alignment = Alignment(wrap_text=True, vertical="center")
        ws.row_dimensions[1].height = 30
        for j, h in enumerate(headers, start=1):
            max_len = max(
                [len(h)] + [
                    len(str(ws.cell(row=ri, column=j).value)) if ws.cell(row=ri, column=j).value is not None else 0
                    for ri in range(2, min(ws.max_row, 80) + 1)
                ]
            )
            ws.column_dimensions[openpyxl.utils.get_column_letter(j)].width = min(max(11, max_len + 2), 46)
            hl = h.lower()
            for ri in range(2, ws.max_row + 1):
                cell = ws.cell(row=ri, column=j)
                if isinstance(cell.value, (int, float)) and not isinstance(cell.value, bool):
                    if hl in ("p_value", "p_company"):
                        cell.number_format = "0.000"
                    elif any(k in hl for k in rate_markers):
                        cell.number_format = "0.0%"
                    elif "beta" in hl or hl.startswith("se_") or hl.startswith("t_") or "r2" in hl or "ratio" in hl or "ci_" in hl:
                        cell.number_format = "0.00"
                    elif "weight" in hl:
                        cell.number_format = "0.00"
                    elif "n_" in hl or "companies" in hl:
                        cell.number_format = "0"
                    else:
                        cell.number_format = "#,##0.00"
    wb.save(path)


def write_workbook(
    out_path: Path,
    coverage: pd.DataFrame,
    overview: pd.DataFrame,
    sector_table: pd.DataFrame,
    company_df: pd.DataFrame,
    matrix: pd.DataFrame,
    summary: pd.DataFrame,
    notes: list[tuple[str, str]],
    delta_company: pd.DataFrame | None = None,
    delta_summary: pd.DataFrame | None = None,
    delta_attribution: pd.DataFrame | None = None,
):
    with pd.ExcelWriter(out_path, engine="openpyxl") as xw:
        overview.to_excel(xw, sheet_name="Overview", index=False)
        summary.to_excel(xw, sheet_name="Summary", index=False)
        company_df.to_excel(xw, sheet_name="Company Beta", index=False)
        if delta_company is not None:
            delta_company.to_excel(xw, sheet_name="Calibrated Delta", index=False)
        if delta_summary is not None:
            delta_summary.to_excel(xw, sheet_name="Delta Summary", index=False)
        if delta_attribution is not None:
            delta_attribution.to_excel(xw, sheet_name="Delta Attribution", index=False)
        matrix.to_excel(xw, sheet_name="Matrix 2-8pct", index=False)
        sector_table.to_excel(xw, sheet_name="Sector Beta", index=False)
        coverage.to_excel(xw, sheet_name="Coverage", index=False)
        method = pd.DataFrame(notes, columns=["Thema", "Methode / Annahme"])
        method.to_excel(xw, sheet_name="Methodik", index=False)
    style_workbook(out_path)
    # Methodik-Spalten breiter
    wb = openpyxl.load_workbook(out_path)
    ws = wb["Methodik"]
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 120
    for row in ws.iter_rows(min_row=2):
        row[1].alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(out_path)


def make_overview(
    coverage: pd.DataFrame,
    sector_table: pd.DataFrame,
    company_df: pd.DataFrame,
    summary: pd.DataFrame,
    delta_summary: pd.DataFrame | None = None,
) -> pd.DataFrame:
    rows = []
    for _, r in coverage.iterrows():
        rows.append((
            f"Abdeckung {r['dataset_label']}",
            f"{r['companies_estimated']}/{r['companies_total']} Titel",
            f"{r['n_obs']} Unternehmensquartale, {r['start_quarter']}–{r['end_quarter']}; "
            f"{r['weight_estimated_pct']:.2f} % von {r['weight_total_pct']:.2f} % Indexgewicht"
            + (f"; ausgeschlossen: {r['excluded_tickers']}" if r["excluded_tickers"] else ""),
        ))
    prim = sector_table[sector_table["primary"]]
    for _, r in prim.iterrows():
        if r["group"] != "All Consumer":
            rows.append((
                f"Beta {r['dataset_label']} · {r['group']}",
                f"{r['beta_fe']:.2f}",
                f"Fixed Effects (primär |Umsatzwachstum| ≤ 50 %), cluster-robuste SE {r['se_cluster']:.2f}, n={r['n_obs']}, Firmen={r['n_firms']}; "
                f"Median Firmen-Beta {r['median_company_beta']:.2f}, R²_within {r['r2_within']:.2f}",
            ))
    for _, r in summary[summary["scenario_pce_growth"] == 0.05].iterrows():
        if r["group"] == "All Consumer":
            rows.append((
                f"5-%-PCE-Szenario · {r['dataset_label']}",
                f"Prognose {fp(r['weighted_pred_growth'])} gew. / {fp(r['median_pred_growth'])} Median",
                f"Implied 5J {fp(r['weighted_implied_5y'])} gew. / {fp(r['median_implied_5y'])} Median; "
                f"Gap 5J {fpp(r['weighted_gap_5y'] * 100)} gew. / {fpp(r['median_gap_5y'] * 100)} Median; "
                f"10J Gap {fpp(r['weighted_gap_10y'] * 100)} gew. / {fpp(r['median_gap_10y'] * 100)} Median",
            ))
    if delta_summary is not None:
        for _, r in delta_summary[(delta_summary["group"] == "All Consumer") & (np.isclose(delta_summary["scenario_pce_growth"], 0.05))].iterrows():
            rows.append((
                f"Kalibriertes Delta 5 % PCE · {r['dataset_label']}",
                f"5J {fpp(r['weighted_delta_5y'] * 100)} gew. / {fpp(r['median_delta_5y'] * 100)} Median",
                f"Delta = Implied − Prognose; 10J {fpp(r['weighted_delta_10y'] * 100)} gew. / {fpp(r['median_delta_10y'] * 100)} Median; "
                f"Top-5-Beitrag 5J {fpp(r['top5_contrib_5y_pp'])} (Anteil {fnum(r['top5_share_of_weighted_delta_5y'] * 100, 1)} %)" if np.isfinite(r['top5_share_of_weighted_delta_5y']) else
                f"Delta = Implied − Prognose; 10J {fpp(r['weighted_delta_10y'] * 100)} gew. / {fpp(r['median_delta_10y'] * 100)} Median; Top-5-Beitrag 5J {fpp(r['top5_contrib_5y_pp'])}",
            ))
    rows.append((
        "Hinweis",
        "Keine Anlageberatung",
        "Implied-Hürden und Szenario-Prognosen sind modellabhängig; Revenue-Betas sind historische Assoziationen, keine Kausalität.",
    ))
    return pd.DataFrame(rows, columns=["Kennzahl", "Wert", "Hinweis"])


def write_markdown(
    out_path: Path,
    coverage: pd.DataFrame,
    sector_table: pd.DataFrame,
    company_df: pd.DataFrame,
    summary: pd.DataFrame,
    pce: pd.DataFrame,
    notes: list[tuple[str, str]],
    delta_summary: pd.DataFrame | None = None,
    delta_attribution: pd.DataFrame | None = None,
):
    dow_cov = coverage[coverage["dataset"] == "dow"].iloc[0]
    sp_cov = coverage[coverage["dataset"] == "sp500"].iloc[0]
    has_russ = (coverage["dataset"] == "russell").any()
    russ_cov = coverage[coverage["dataset"] == "russell"].iloc[0] if has_russ else None
    pce_valid = pce.dropna(subset=["pce_yoy"])
    latest_pce = pce_valid.iloc[-1]
    prim = sector_table[sector_table["primary"]]
    dow_prim = prim[prim["dataset"] == "dow"].set_index("group")
    sp_prim = prim[prim["dataset"] == "sp500"].set_index("group")
    russ_prim = prim[prim["dataset"] == "russell"].set_index("group") if has_russ else pd.DataFrame()

    def spec_row(dataset, group, spec):
        r = sector_table[(sector_table["dataset"] == dataset)
                         & (sector_table["group"] == group)
                         & (sector_table["spec"] == spec)]
        return r.iloc[0] if len(r) else None

    sp_all_full = spec_row("sp500", "All Consumer", "full")
    sp_all_win = spec_row("sp500", "All Consumer", "winsor_1_99")
    dow_all_full = spec_row("dow", "All Consumer", "full")
    dow_all_trim = spec_row("dow", "All Consumer", "trim_abs_50")
    sp_all_trim = spec_row("sp500", "All Consumer", "trim_abs_50")
    sp_trimmed_away = int(sp_cov["n_obs"] - sp_all_trim["n_obs"]) if sp_all_trim is not None else 0
    dow_trimmed_away = int(dow_cov["n_obs"] - dow_all_trim["n_obs"]) if dow_all_trim is not None else 0
    russ_all_full = spec_row("russell", "All Consumer", "full") if has_russ else None
    russ_all_win = spec_row("russell", "All Consumer", "winsor_1_99") if has_russ else None
    russ_all_trim = spec_row("russell", "All Consumer", "trim_abs_50") if has_russ else None
    russ_all_excov = spec_row("russell", "All Consumer", "ex_covid") if has_russ else None
    russ_trimmed_away = int(russ_cov["n_obs"] - russ_all_trim["n_obs"]) if (has_russ and russ_all_trim is not None) else 0
    s5 = summary[summary["scenario_pce_growth"] == 0.05]
    dowsum = s5[(s5["dataset"] == "dow") & (s5["group"] == "All Consumer")].iloc[0]
    spsum = s5[(s5["dataset"] == "sp500") & (s5["group"] == "All Consumer")].iloc[0]
    dowco = company_df[company_df["dataset"] == "dow"].copy().sort_values("weight_pct", ascending=False)
    spco = company_df[company_df["dataset"] == "sp500"].copy().sort_values("weight_pct", ascending=False)
    russco = company_df[company_df["dataset"] == "russell"].copy().sort_values("weight_pct", ascending=False) if has_russ else pd.DataFrame()
    russum = s5[(s5["dataset"] == "russell") & (s5["group"] == "All Consumer")].iloc[0] if has_russ else None
    has_delta = delta_summary is not None and not delta_summary.empty
    dsum = delta_summary if has_delta else pd.DataFrame()
    datt = delta_attribution if delta_attribution is not None else pd.DataFrame()

    def delta_row(dataset, group, s=0.05):
        if not has_delta:
            return None
        r = dsum[(dsum["dataset"] == dataset) & (dsum["group"] == group)
                 & np.isclose(dsum["scenario_pce_growth"], s)]
        return r.iloc[0] if len(r) else None

    sp_d5 = delta_row("sp500", "All Consumer", 0.05)
    russ_d5 = delta_row("russell", "All Consumer", 0.05) if has_russ else None

    def sec_beta_line(d, group):
        if group not in d.index:
            return "n/a"
        r = d.loc[group]
        return f"{fnum(r['beta_fe'], 2)} (SE {fnum(r['se_cluster'], 2)}; n={int(r['n_obs'])}, Firmen={int(r['n_firms'])})"

    L = []
    L.append("# Consumer Revenue Beta: PCE-Wachstum, Umsatzwachstum und Sensitivität")
    L.append("")
    L.append("Stand: 19.12.2026 · Modell-Snapshot: 18.12.2026 · BEA-PCE bis " + str(latest_pce["quarter"]) + " · Keine Anlageberatung.")
    L.append("")
    L.append("## Kurzfazit")
    L.append("")
    L.append(
        f"1. **Revenue-Betas bleiben moderat und unsicher.** Primär werden extreme Quartale mit |Umsatzwachstum| > 50 % "
        f"ausgeschlossen (Dow: {dow_trimmed_away} von {int(dow_cov['n_obs'])} Beobachtungen, S&P 500: {sp_trimmed_away} von "
        f"{int(sp_cov['n_obs'])}); das entfernt vor allem Post-COVID-Basiseffekte. Auf der langen Dow-Historie "
        f"({dow_cov['start_quarter']}–{dow_cov['end_quarter']}) liegt das gepoolte "
        f"Fixed-Effects-Beta bei {sec_beta_line(dow_prim, 'Consumer Discretionary')} für Discretionary und "
        f"{sec_beta_line(dow_prim, 'Consumer Staples')} für Staples; das All-Consumer-Beta beträgt "
        f"{sec_beta_line(dow_prim, 'All Consumer')}. Die Firmen-Betas streuen stark (Dow-Median "
        f"{fnum(dow_prim.loc['All Consumer', 'median_company_beta'], 2)}), und die R²-Werte sind niedrig. "
        "US-Konsumausgaben erklären nur einen kleinen Teil des Umsatzwachstums."
    )
    L.append(
        f"2. **Die lange S&P-500-Historie liefert nach Ausreißerbereinigung plausible Betas; die Rohschätzung wird von "
        f"Post-COVID-Basiseffekten dominiert.** Im Fenster {sp_cov['start_quarter']}–{sp_cov['end_quarter']} "
        f"({sp_cov['n_obs']} Unternehmensquartale, {sp_cov['companies_estimated']} von {sp_cov['companies_total']} Titeln) "
        f"liegt Discretionary bei {sec_beta_line(sp_prim, 'Consumer Discretionary')}, Staples bei "
        f"{sec_beta_line(sp_prim, 'Consumer Staples')} und All Consumer bei {sec_beta_line(sp_prim, 'All Consumer')} "
        f"(jeweils |Umsatzwachstum| ≤ 50 %). Unbereinigt steigt das All-Beta auf "
        f"{fnum(sp_all_full['beta_fe'], 2)} (SE {fnum(sp_all_full['se_cluster'], 2)}), weil einzelne "
        "Kreuzfahrt- und Reiseunternehmen 2022 Umsatzsprünge von mehr als +1.000 % YoY meldeten; Winsor 1/99 ergibt "
        f"{fnum(sp_all_win['beta_fe'], 2)} (SE {fnum(sp_all_win['se_cluster'], 2)}). Die R²-Werte bleiben niedrig; "
        "die Schätzung ist eine robuste Szenario-Steigung, keine präzise Prognose."
    )
    L.append(
        f"3. **Im 5-%-PCE-Szenario liegt die gewichtete Implied-Hürde deutlich über der historisch ableitbaren Umsatzprognose.** "
        f"Dow Consumer: Implied 5J {fp(dowsum['weighted_implied_5y'])} vs. Prognose {fp(dowsum['weighted_pred_growth'])} "
        f"(Gap {fpp(dowsum['weighted_gap_5y'] * 100)}), 10J {fp(dowsum['weighted_implied_10y'])} vs. {fp(dowsum['weighted_pred_growth'])} "
        f"(Gap {fpp(dowsum['weighted_gap_10y'] * 100)}). S&P 500 Consumer: Implied 5J {fp(spsum['weighted_implied_5y'])} vs. "
        f"{fp(spsum['weighted_pred_growth'])} (Gap {fpp(spsum['weighted_gap_5y'] * 100)}), 10J {fp(spsum['weighted_implied_10y'])} "
        f"(Gap {fpp(spsum['weighted_gap_10y'] * 100)})."
    )
    L.append(
        f"4. **Der Median zeigt ein anderes Bild als der gewichtete Index.** Der Median-Titel hat deutlich niedrigere Hürden "
        f"(Dow 5J {fp(dowsum['median_implied_5y'])}, S&P 500 5J {fp(spsum['median_implied_5y'])}); im 5-%-Szenario liegt die "
        f"Median-Prognose bei {fp(dowsum['median_pred_growth'])} (Dow) bzw. {fp(spsum['median_pred_growth'])} (S&P 500). "
        f"Der Anteil der Titel, deren Implied-Hürde über der Prognose liegt, beträgt {fp(dowsum['share_implied_above_pred_5y'])} (Dow) "
        f"bzw. {fp(spsum['share_implied_above_pred_5y'])} (S&P 500). Die gewichteten Hürden werden von wenigen Titeln mit extremen "
        "Implieds dominiert."
    )
    L.append(
        f"5. **Für die höchsten Hürden ist das benötigte PCE-Wachstum oft unrealistisch.** Im S&P 500 benötigen "
        f"{fp(spsum['share_required_pce_gt_10pct_5y'])} der Titel im 5J-Horizont mehr als 10 % nominales PCE-Wachstum p.a., "
        f"im 10J-Horizont {fp(spsum['share_required_pce_gt_10pct_10y'])}; im Dow sind es {fp(dowsum['share_required_pce_gt_10pct_5y'])} "
        f"(5J) bzw. {fp(dowsum['share_required_pce_gt_10pct_10y'])} (10J). Der historische Mittelwert des nominalen PCE-Wachstums "
        f"seit 2009Q4 liegt bei {fp(pce_valid.loc[pce_valid['quarter'] >= '2009Q4', 'pce_yoy'].mean())}; zuletzt "
        f"({latest_pce['quarter']}) bei {fp(latest_pce['pce_yoy'])}."
    )
    if has_russ and russum is not None:
        L.append(
            f"6. **Russell 2000 Consumer: nach Ausreißerbereinigung ähnlich hohes Beta wie der S&P 500, aber sehr kleine Titel und schwächere Datenqualität.** "
            f"Im Fenster {russ_cov['start_quarter']}–{russ_cov['end_quarter']} ({russ_cov['n_obs']} Unternehmensquartale, "
            f"{russ_cov['companies_estimated']} von {russ_cov['companies_total']} Titeln) liegt Discretionary bei "
            f"{sec_beta_line(russ_prim, 'Consumer Discretionary')}, Staples bei {sec_beta_line(russ_prim, 'Consumer Staples')} "
            f"und All Consumer bei {sec_beta_line(russ_prim, 'All Consumer')} (|Umsatzwachstum| ≤ 50 %; {russ_trimmed_away} von "
            f"{int(russ_cov['n_obs'])} Quartale entfernt). Unbereinigt ergibt sich {fnum(russ_all_full['beta_fe'], 2)} "
            f"(SE {fnum(russ_all_full['se_cluster'], 2)}), Winsor 1/99 {fnum(russ_all_win['beta_fe'], 2)}. "
            f"Im 5-%-PCE-Szenario liegt die gewichtete Prognose bei {fp(russum['weighted_pred_growth'])} vs. Implied 5J "
            f"{fp(russum['weighted_implied_5y'])} (Gap {fpp(russum['weighted_gap_5y'] * 100)}); der Median-Titel hat "
            f"Implied 5J {fp(russum['median_implied_5y'])} vs. Prognose {fp(russum['median_pred_growth'])} "
            f"(Gap {fpp(russum['median_gap_5y'] * 100)}). Die Russell-Implieds sind ein vereinfachter Reverse-DCF-Proxy "
            "(CFO−CapEx-Marge, Beta 1,0) und entsprechend unsicher; 36 der 257 Titel haben ein auf 0,00 % gerundetes IWM-Gewicht."
        )
    if has_delta and sp_d5 is not None:
        sp_att = datt[(datt["dataset"] == "sp500") & (datt["group"] == "All Consumer")
                      & np.isclose(datt["scenario_pce_growth"], 0.05) & (datt["horizon_years"] == 5)].sort_values("rank")
        sp_top2 = float(sp_att[sp_att["rank"] <= 2]["contribution_pp"].sum()) if len(sp_att) else np.nan
        sp_row3 = delta_row("sp500", "All Consumer", 0.03)
        sp_row7 = delta_row("sp500", "All Consumer", 0.07)
        sp_top_txt = ", ".join(f"{r['ticker']} ({fpp(r['contribution_pp'])})" for _, r in sp_att.head(5).iterrows())
        russ_txt = ""
        if russ_d5 is not None:
            russ_row3 = delta_row("russell", "All Consumer", 0.03)
            russ_row7 = delta_row("russell", "All Consumer", 0.07)
            russ_att = datt[(datt["dataset"] == "russell") & (datt["group"] == "All Consumer")
                            & np.isclose(datt["scenario_pce_growth"], 0.05) & (datt["horizon_years"] == 5)]
            russ_neg = russ_att[russ_att["contribution_pp"] < 0].sort_values("contribution_pp").head(3)
            russ_txt = (
                f" Im Russell 2000 ist das gewichtete Delta mit {fpp(russ_d5['weighted_delta_5y'] * 100)} (5J) nahe null "
                f"(Median {fpp(russ_d5['median_delta_5y'] * 100)}), obwohl die Top-5-Positivbeiträge "
                f"{fpp(russ_d5['top5_contrib_5y_pp'])} erreichen; negative Gegenbeiträge (u. a. "
                + ", ".join(f"{r['ticker']} ({fpp(r['contribution_pp'])})" for _, r in russ_neg.iterrows())
                + f") heben das Netto-Delta fast auf. Skala 3–7 % PCE: Russell "
                f"{fpp(russ_row3['weighted_delta_5y'] * 100)} bis {fpp(russ_row7['weighted_delta_5y'] * 100)}."
            )
        L.append(
            f"7. **Bottom-up kalibrierte Deltas: Die S&P-500-Consumer-Lücke wird fast vollständig von zwei Titeln getragen; im Russell 2000 hebt sie sich fast auf.** "
            f"Mit Delta_i = Implied_i − (alpha_cal_i + beta_sector × PCE) ergibt sich im 5-%-PCE-Fall für den S&P-500-Consumer-Korb "
            f"ein gewichtetes Delta von {fpp(sp_d5['weighted_delta_5y'] * 100)} (5J) bzw. {fpp(sp_d5['weighted_delta_10y'] * 100)} (10J), "
            f"aber ein Median von {fpp(sp_d5['median_delta_5y'] * 100)} (5J) / {fpp(sp_d5['median_delta_10y'] * 100)} (10J). "
            f"Allein TSLA und AMZN tragen zusammen {fpp(sp_top2)} bei; die Top 5 ({sp_top_txt}) kommen auf "
            f"{fpp(sp_d5['top5_contrib_5y_pp'])}"
            + (f", also {fnum(sp_d5['top5_share_of_weighted_delta_5y'] * 100, 1)} % des gewichteten Index-Deltas." if np.isfinite(sp_d5['top5_share_of_weighted_delta_5y']) else ".")
            + f" Skala 3–7 % PCE: S&P 500 {fpp(sp_row3['weighted_delta_5y'] * 100)} bis {fpp(sp_row7['weighted_delta_5y'] * 100)}."
            + russ_txt
        )
    L.append("")
    L.append("## 1. Methode")
    L.append("")
    L.append("**Gleichung:**")
    L.append("")
    L.append("```text")
    L.append("Revenue Growth_i,t = alpha_i + beta_i * PCE Growth_t + epsilon_i,t")
    L.append("PCE Growth_t = nominale Personal Consumption Expenditures, Quartal t vs. Quartal t-4 (BEA NIPA 2.3.5, Linie 1)")
    L.append("Revenue Growth_i,t = TTM-Umsatz, Geschäftsquartal t vs. t-4 (Dow-/S&P-/Russell-TTM-Panels)")
    L.append("```")
    L.append("")
    L.append("- **Consumer-Universum:** GICS-Sektoren Consumer Discretionary und Consumer Staples. Das Geschäftsquartal wird dem nächsten Kalenderquartalsende zugeordnet (52/53-Wochen-Kalender).")
    L.append("- **Firmen-OLS:** unternehmensspezifisches Beta, Alpha, R² und t-Wert auf derselben getrimmten Stichprobe wie die Hauptschätzung, mit mindestens 8 Beobachtungen.")
    L.append("- **Gepooltes Sektor-Beta:** Fixed-Effects-Regression mit Firmen-Dummies; Standardfehler cluster-robust nach Unternehmen. Primäres Beta ist die Schätzung auf der um |Umsatzwachstum| > 50 % getrimmten Stichprobe; die unbereinigte Regression steht als Robustheitscheck daneben.")
    L.append("- **Alpha-Kalibrierung:** `alpha_cal = mean(Revenue Growth_i) - beta_sector * mean(PCE Growth)`. Damit gilt: Bei historischem mittleren PCE-Wachstum prognostiziert das Modell das historische mittlere Umsatzwachstum des Unternehmens.")
    L.append("- **Sensitivität:** `Prognose(s) = alpha_cal + beta_sector * s` für PCE-Wachstum s = 2 % bis 8 % p.a.; Hauptszenarien 3 %, 5 %, 7 %.")
    L.append("- **Required PCE:** `(Implied CAGR - alpha_cal) / beta_sector` — das PCE-Wachstum, das die eingepreiste 5J-/10J-Hürde gerade rechtfertigt. Negative Werte bedeuten: Die Hürde liegt bereits bei 0 % PCE-Wachstum unter der Prognose.")
    L.append("- **Vergleich:** Implied 5J/10J-CAGRs aus `dow_reverse_dcf_latest_company.csv` (Dow), `sp500_hybrid_index_company.csv` (S&P 500) und `russell2000_consumer_reverse_dcf.csv` (Russell 2000). Die S&P-Gewichte sind Indexgewichte in Prozent, Russell-Gewichte IWM-Holdings-Gewichte, Dow-Gewichte die preisgewichteten DJIA-Anteile.")
    L.append("- **Russell-2000-Bewertung:** Vereinfachter Reverse-DCF-Proxy auf dem TTM-Panel: FCF-Marge = (CFO − CapEx)/Umsatz des letzten TTM-Fensters (auf −50 % bis +50 % geklammert), Ziel = EV (Marktkapitalisierung aus Perplexity KEY_STATS + Net Debt); WACC-Proxy mit Beta = 1,0 (rf 4,859 %, ERP 5,0 %), Kd = rf + 1,5 %, Steuer 21 %, Terminalwachstum 2,5 %; bei negativer Marge Target-Margin-Modell mit Sektor-Durchschnitt positiver FCF-Margen. Das ist ein Näherungsmodell, nicht das vollständige Einzelmodell des S&P 500.")
    L.append("- **Robustheit:** Primär werden Quartale mit |Umsatzwachstum| > 50 % entfernt (Basiseffekt-/Ausreißerbereinigung); zusätzlich volles Fenster, Winsorisierung auf 1 %/99 % und Ausschluss von 2020Q1–2021Q4.")
    L.append("")
    L.append("## 2. Datenabdeckung")
    L.append("")
    L.append("| Datensatz | Titel | davon geschätzt | ausgeschlossen | Gewichtsabdeckung | Beobachtungen | Fenster |")
    L.append("|---|---:|---:|---|---:|---:|---|")
    for _, r in coverage.iterrows():
        L.append(
            f"| {r['dataset_label']} | {r['companies_total']} | {r['companies_estimated']} | "
            f"{r['excluded_tickers'] if r['excluded_tickers'] else '—'} | {fnum(r['coverage_weight_pct'], 1)} % | "
            f"{r['n_obs']} | {r['start_quarter']}–{r['end_quarter']} |"
        )
    L.append("")
    L.append("Hinweis: Der S&P-500-Titel VYLR hat keine verwertbare Umsatzhistorie im TTM-Panel und ist ausgeschlossen. "
             "Die Dow-Historie umfasst 7 Consumer-Titel; die S&P-500-Historie 80 von 81 Consumer-Titeln. "
             "Die Abdeckung zeigt alle verfügbaren TTM-Quartale; die primäre Schätzung nutzt nach Trimmen von |Umsatzwachstum| > 50 % "
             f"{int(round(dowco['n_obs'].sum() / max(dowco['ticker'].nunique(), 1)))} Quartale je Dow-Titel (insgesamt {int(dowco['n_obs'].sum())}) "
             f"und {int(round(spco['n_obs'].sum() / max(spco['ticker'].nunique(), 1)))} je S&P-Titel (insgesamt {int(spco['n_obs'].sum())})."
             + (f" Russell 2000: 261 Consumer-Titel mit Perplexity-Workbook, 257 mit auswertbarer Umsatzhistorie; "
                f"{russco['n_obs'].sum()} getrimmte Beobachtungen in der Hauptschätzung, 36 Titel mit IWM-Gewicht 0,00 % "
                f"(daher im gewichteten 5-%-Szenario {int(russum['n_companies'])} von 257 Titeln). "
                if has_russ and russ_cov is not None and russum is not None else ""))
    L.append("")
    L.append("## 3. Geschätzte Revenue-Betas")
    L.append("")
    L.append("### 3.1 Gepoolte Sektor-Betas (primär, |Umsatzwachstum| ≤ 50 %)")
    L.append("")
    L.append("| Datensatz | Gruppe | Beta_FE | Cluster-SE | 95-%-KI | t | R²_within | n | Firmen | Median Firmen-Beta |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in prim.iterrows():
        L.append(
            f"| {r['dataset_label']} | {r['group']} | {fnum(r['beta_fe'], 2)} | {fnum(r['se_cluster'], 2)} | "
            f"[{fnum(r['ci_low'], 2)}; {fnum(r['ci_high'], 2)}] | {fnum(r['t_stat'], 2)} | {fnum(r['r2_within'], 2)} | "
            f"{int(r['n_obs'])} | {int(r['n_firms'])} | {fnum(r['median_company_beta'], 2)} |"
        )
    L.append("")
    L.append("### 3.2 Robustheit der Sektor-Betas")
    L.append("")
    L.append("| Datensatz | Gruppe | Spezifikation | Beta_FE | SE | n | Firmen |")
    L.append("|---|---|---|---:|---:|---:|---:|")
    for _, r in sector_table.iterrows():
        spec_label = {"full": "voll", "winsor_1_99": "winsor 1/99 %", "trim_abs_50": "|y| ≤ 50 %", "ex_covid": "ohne 2020–21"}.get(r["spec"], r["spec"])
        L.append(
            f"| {r['dataset_label']} | {r['group']} | {spec_label} | {fnum(r['beta_fe'], 2)} | "
            f"{fnum(r['se_cluster'], 2)} | {int(r['n_obs'])} | {int(r['n_firms'])} |"
        )
    L.append("")
    sp_excov = spec_row("sp500", "All Consumer", "ex_covid")
    L.append("Die Robustheit zeigt die eigentliche Unsicherheit: Auf S&P-500-Ebene (All Consumer) schwankt das Beta zwischen "
             f"{fnum(sp_all_full['beta_fe'], 2)} (voll, durch Kreuzfahrt-Basiseffekte dominiert), "
             f"{fnum(sp_all_win['beta_fe'], 2)} (Winsor 1/99), {fnum(sp_all_trim['beta_fe'], 2)} (getrimmt) und "
             f"{fnum(sp_excov['beta_fe'], 2)} (ohne 2020–21; die Cruise-Erholung 2022 bleibt dabei erhalten). "
             "Im Dow ändert die Trimmung praktisch nichts; ohne 2020–21 dreht Discretionary dagegen ins Negative. "
             + (f"Auf Russell-2000-Ebene (All Consumer) liegt das getrimmte Beta bei {fnum(russ_all_trim['beta_fe'], 2)}, "
                f"winsorisiert bei {fnum(russ_all_win['beta_fe'], 2)}, voll bei {fnum(russ_all_full['beta_fe'], 2)} und ohne "
                f"2020–21 bei {fnum(russ_all_excov['beta_fe'], 2)} (SE {fnum(russ_all_excov['se_cluster'], 2)}; sehr instabil, "
                "weil die Within-Variation dann fast nur aus der Post-COVID-Erholung und wenigen Ausreißern kommt). "
                if has_russ and russ_all_trim is not None else "")
             + "Ein einzelnes Beta ist daher kein präziser Prognoseparameter, sondern eine Szenario-Steigung mit breitem Konfidenzintervall.")
    L.append("")
    L.append(f"### 3.3 Dow-Consumer-Unternehmen ({dow_cov['start_quarter']}–{dow_cov['end_quarter']})")
    L.append("")
    L.append("| Ticker | Unternehmen | Sektor | n | Beta_Firma | R² | Beta_Sektor | Ø Umsatzwachstum | Implied 5J | Implied 10J | Prognose 5 % PCE | Gap 5J @5 % | Gap 10J @5 % | Required PCE 5J | Required PCE 10J |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in dowco.iterrows():
        L.append(
            f"| {r['ticker']} | {r['name']} | {r['sector']} | {int(r['n_obs'])} | {fnum(r['beta_company'], 2)} | "
            f"{fnum(r['r2_company'], 2)} | {fnum(r['beta_sector'], 2)} | {fp(r['mean_rev_yoy'])} | "
            f"{fp(r['implied_5y'])} | {fp(r['implied_10y'])} | {fp(r['pred_growth_5pct'])} | "
            f"{fpp(r['gap_5y_5pct'] * 100)} | {fpp(r['gap_10y_5pct'] * 100)} | "
            f"{fp(r['required_pce_5y'])} | {fp(r['required_pce_10y'])} |"
        )
    L.append("")
    L.append("Prognose/Gap/Required PCE nutzen das gepoolte Sektor-Beta und das kalibrierte Alpha; das Firmen-Beta steht als Diagnose daneben. "
             "AMZN hat ein negatives, statistisch insignifikantes Firmen-Beta; das hohe Umsatzwachstum steckt im Alpha (Marktanteilsgewinne), "
             "nicht im PCE-Beta.")
    L.append("")
    L.append(f"### 3.4 S&P-500-Consumer-Unternehmen ({sp_cov['start_quarter']}–{sp_cov['end_quarter']})")
    L.append("")
    L.append("Die vollständige Einzeltabelle mit 80 Titeln (Firmen-Betas auf der getrimmten Stichprobe) liegt in "
             "`consumer_revenue_beta_company.csv` und im Workbook. Die größten zehn Consumer-Titel nach Indexgewicht:")
    L.append("")
    L.append("| Ticker | Unternehmen | Sektor | Gewicht | n | Beta_Firma | R² | Beta_Sektor | Implied 5J | Implied 10J | Prognose 5 % PCE | Gap 5J @5 % | Gap 10J @5 % | Required PCE 5J | Required PCE 10J |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in spco.head(10).iterrows():
        L.append(
            f"| {r['ticker']} | {r['name']} | {r['sector']} | {fnum(r['weight_pct'], 2)} % | {int(r['n_obs'])} | "
            f"{fnum(r['beta_company'], 2)} | {fnum(r['r2_company'], 2)} | {fnum(r['beta_sector'], 2)} | "
            f"{fp(r['implied_5y'])} | {fp(r['implied_10y'])} | {fp(r['pred_growth_5pct'])} | "
            f"{fpp(r['gap_5y_5pct'] * 100)} | {fpp(r['gap_10y_5pct'] * 100)} | "
            f"{fp(r['required_pce_5y'])} | {fp(r['required_pce_10y'])} |"
        )
    L.append("")
    if has_russ and russ_cov is not None:
        L.append(f"### 3.5 Russell-2000-Consumer-Unternehmen ({russ_cov['start_quarter']}–{russ_cov['end_quarter']})")
        L.append("")
        L.append("Die vollständige Einzeltabelle mit 257 Titeln (Firmen-Betas auf der getrimmten Stichprobe) liegt in "
                 "`consumer_revenue_beta_company.csv` und im Workbook. Die größten zehn Consumer-Titel nach IWM-Gewicht:")
        L.append("")
        L.append("| Ticker | Unternehmen | Sektor | Gewicht | n | Beta_Firma | R² | Beta_Sektor | Implied 5J | Implied 10J | Prognose 5 % PCE | Gap 5J @5 % | Gap 10J @5 % | Required PCE 5J | Required PCE 10J |")
        L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for _, r in russco.head(10).iterrows():
            L.append(
                f"| {r['ticker']} | {r['name']} | {r['sector']} | {fnum(r['weight_pct'], 2)} % | {int(r['n_obs'])} | "
                f"{fnum(r['beta_company'], 2)} | {fnum(r['r2_company'], 2)} | {fnum(r['beta_sector'], 2)} | "
                f"{fp(r['implied_5y'])} | {fp(r['implied_10y'])} | {fp(r['pred_growth_5pct'])} | "
                f"{fpp(r['gap_5y_5pct'] * 100)} | {fpp(r['gap_10y_5pct'] * 100)} | "
                f"{fp(r['required_pce_5y'])} | {fp(r['required_pce_10y'])} |"
            )
        L.append("")
        L.append("Die Russell-Implieds basieren auf dem vereinfachten Reverse-DCF-Proxy (CFO−CapEx-Marge, einheitlicher WACC-Proxy) "
                 "und sind nicht mit den S&P-500-Einzelmodellen (CAPM-Beta, detaillierte Treiber) identisch. "
                 "Einzelne Mikro-Caps haben extreme Implieds; der Median ist daher aussagekräftiger als der gewichtete Mittelwert.")
        L.append("")
    L.append("### 3.6 Sensitivitätsmatrix: PCE-Wachstum 3 %, 5 %, 7 %")
    L.append("")
    L.append("Aggregierte Ergebnisse je Datensatz und Gruppe (gewichtete Indexwerte und Median der Unternehmen):")
    L.append("")
    for dataset in [d for d in ("dow", "sp500", "russell") if (company_df["dataset"] == d).any()]:
        label = company_df.loc[company_df["dataset"] == dataset, "dataset_label"].iloc[0]
        L.append(f"**{label}**")
        L.append("")
        L.append("| Gruppe | PCE-Szenario | n | Gewicht | Prognose gew. | Implied 5J gew. | Gap 5J gew. | Implied 10J gew. | Gap 10J gew. | Prognose Median | Implied 5J Median | Gap 5J Median | Anteil Implied 5J > Prognose | Anteil Required PCE > 10 % (5J) |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        sub = summary[summary["dataset"] == dataset]
        for group in GROUPS:
            g = sub[sub["group"] == group]
            for _, r in g.iterrows():
                L.append(
                    f"| {group} | {fp(r['scenario_pce_growth'])} | {int(r['n_companies'])} | {fnum(r['weight_sum_pct'], 2)} % | "
                    f"{fp(r['weighted_pred_growth'])} | {fp(r['weighted_implied_5y'])} | {fpp(r['weighted_gap_5y'] * 100)} | "
                    f"{fp(r['weighted_implied_10y'])} | {fpp(r['weighted_gap_10y'] * 100)} | "
                    f"{fp(r['median_pred_growth'])} | {fp(r['median_implied_5y'])} | {fpp(r['median_gap_5y'] * 100)} | "
                    f"{fp(r['share_implied_above_pred_5y'])} | {fp(r['share_required_pce_gt_10pct_5y'])} |"
                )
        L.append("")
    L.append("Die vollständige 2–8-%-Matrix je Unternehmen steht in `consumer_spending_sensitivity_matrix.csv` und im Workbook (`Matrix 2-8pct`). "
             "Die 3/5/7-%-Fälle sind in `consumer_revenue_beta_company.csv` bzw. `consumer_spending_sensitivity_summary.csv` enthalten.")
    L.append("")
    if has_delta:
        L.append("### 3.7 Kalibrierte Deltas: Implied minus alpha_cal + Sektor-Beta × PCE (S&P 500 & Russell 2000)")
        L.append("")
        L.append("**Definition:** `Delta_i = Implied_i − (alpha_cal_i + beta_sector_i × g_PCE)`. Für jedes Unternehmen wird das individuelle "
                 "kalibrierte Alpha (`alpha_cal`, historischer mittlerer Umsatzwachstumsvorsprung) und das gepoolte Sektor-Beta verwendet. "
                 "Ein **positives Delta** bedeutet: Die eingepreiste Wachstumshürde liegt über der makro-kalibrierten Prognose (zu viel eingepreist); "
                 "ein **negatives Delta** bedeutet: Die Prognose liegt über der Hürde. Das Vorzeichen ist damit umgekehrt zum bisherigen `gap` (Prognose − Implied).")
        L.append("")
        L.append("**Index-Aggregation:** `Delta_Index = Σ_i w_norm,i × Delta_i` mit normierten Indexgewichten innerhalb des Consumer-Korbs "
                 "(S&P 500: Marktkapitalisierungsgewichte der 80 Consumer-Titel; Russell 2000: IWM-Gewichte der 221 Titel mit Gewicht > 0; "
                 "36 Russell-Titel haben ein auf 0,00 % gerundetes Gewicht). Der Beitrag eines Titels in Prozentpunkten ist `w_norm,i × Delta_i × 100`. "
                 "Der Median ist der ungewichtete Median der Unternehmens-Deltas. Die Top-Beiträge ranken nach absolutem Beitrag; negative Beiträge sind Gegenbeiträge.")
        L.append("")
        L.append("| Datensatz | PCE-Szenario | Delta 5J gewichtet | Delta 5J Median | Delta 10J gewichtet | Delta 10J Median | Top-5-Beitrag 5J | Top-5-Anteil 5J |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for ds_key, ds_label in (("sp500", "S&P 500 Consumer"), ("russell", "Russell 2000 Consumer")):
            for s in MAIN_SCENARIOS:
                rr = delta_row(ds_key, "All Consumer", s)
                if rr is None:
                    continue
                share_txt = f"{fnum(rr['top5_share_of_weighted_delta_5y'] * 100, 1)} %" if np.isfinite(rr['top5_share_of_weighted_delta_5y']) else "n. a. (Netto-Delta nahe 0)"
                L.append(
                    f"| {ds_label} | {fp(s)} | {fpp(rr['weighted_delta_5y'] * 100)} | {fpp(rr['median_delta_5y'] * 100)} | "
                    f"{fpp(rr['weighted_delta_10y'] * 100)} | {fpp(rr['median_delta_10y'] * 100)} | "
                    f"{fpp(rr['top5_contrib_5y_pp'])} | {share_txt} |"
                )
        L.append("")
        d_sp_disc = delta_row("sp500", "Consumer Discretionary", 0.05)
        d_sp_stap = delta_row("sp500", "Consumer Staples", 0.05)
        d_ru_disc = delta_row("russell", "Consumer Discretionary", 0.05)
        d_ru_stap = delta_row("russell", "Consumer Staples", 0.05)
        parts = []
        if d_sp_disc is not None:
            parts.append(f"S&P 500: Discretionary {fpp(d_sp_disc['weighted_delta_5y'] * 100)}, Staples {fpp(d_sp_stap['weighted_delta_5y'] * 100)}")
        if d_ru_disc is not None:
            parts.append(f"Russell 2000: Discretionary {fpp(d_ru_disc['weighted_delta_5y'] * 100)}, Staples {fpp(d_ru_stap['weighted_delta_5y'] * 100)}")
        if parts:
            L.append("Sektoraufteilung bei 5 % PCE (5J, gewichtet): " + "; ".join(parts) + ". Die vollständige Aufstellung mit Medianen, "
                     "10J-Werten und Top-5-Beiträgen je Gruppe steht in `consumer_calibrated_delta_summary.csv`.")
            L.append("")
        for ds_key, ds_label in (("sp500", "S&P 500 Consumer"), ("russell", "Russell 2000 Consumer")):
            a5 = datt[(datt["dataset"] == ds_key) & (datt["group"] == "All Consumer")
                      & np.isclose(datt["scenario_pce_growth"], 0.05) & (datt["horizon_years"] == 5)].sort_values("rank")
            a10 = datt[(datt["dataset"] == ds_key) & (datt["group"] == "All Consumer")
                       & np.isclose(datt["scenario_pce_growth"], 0.05) & (datt["horizon_years"] == 10)].set_index("ticker")
            if a5.empty:
                continue
            L.append(f"**Top-10-Beiträge zum kalibrierten Delta bei 5 % PCE · {ds_label} (5J, sortiert nach absolutem Beitrag)**")
            L.append("")
            L.append("| Rang | Ticker | Unternehmen | Sektor | Gewicht norm. | Implied 5J | Prognose 5 % | Delta 5J | Beitrag 5J | Beitrag 10J | Kumuliert 5J |")
            L.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
            for _, r in a5.iterrows():
                c10 = a10.loc[r["ticker"], "contribution_pp"] if r["ticker"] in a10.index else np.nan
                L.append(
                    f"| {int(r['rank'])} | {r['ticker']} | {r['name']} | {r['sector']} | {fnum(r['weight_norm_pct'], 2)} % | "
                    f"{fp(r['implied_rate'])} | {fp(r['pred_growth'])} | {fpp(r['delta'] * 100)} | "
                    f"{fpp(r['contribution_pp'], 2)} | {fpp(c10, 2)} | {fpp(r['cumulative_contribution_pp'], 2)} |"
                )
            L.append("")
        L.append("Hinweis: Der Top-5-Anteil am gewichteten Delta ist nur bei einem nennenswerten positiven Netto-Delta sinnvoll. Im Russell 2000 liegt das "
                 "gewichtete 5J-Delta nahe null; positive und negative Titelbeiträge heben sich fast auf. Die Top-Beiträge und die vollständige Unternehmensliste "
                 "stehen in `consumer_calibrated_delta_attribution.csv` bzw. `consumer_calibrated_delta_company.csv` und im Workbook.")
        L.append("")
    L.append("## 4. Interpretation")
    L.append("")
    L.append("- **Kein starker gemeinsamer Konsum-Faktor:** Die niedrigen R²-Werte und breiten KI zeigen, dass Umsatzwachstum von Konsumunternehmen stark von unternehmensspezifischen Faktoren (Marktanteil, Pricing, Mix, Globalität, M&A) getrieben wird. Ein einziges `x * Consumer Spending` ist eine nützliche Stress-/Szenario-Brücke, aber keine präzise Prognose.")
    L.append(f"- **Dow und S&P 500 liefern nach Ausreißerbereinigung konsistente Größenordnungen:** Die getrimmten S&P-500-Betas "
             f"(All {fnum(sp_prim.loc['All Consumer','beta_fe'], 2)}, Discretionary {fnum(sp_prim.loc['Consumer Discretionary','beta_fe'], 2)}, "
             f"Staples {fnum(sp_prim.loc['Consumer Staples','beta_fe'], 2)}) liegen in einer plausiblen Spanne um das Dow-Beta "
             f"({fnum(dow_prim.loc['All Consumer','beta_fe'], 2)}). Die extremen unbereinigten Werte entstehen fast vollständig durch "
             "Post-COVID-Basiseffekte (Kreuzfahrt-/Reise-Rebound) und sind kein struktureller Konsum-Hebel. Die S&P-Historie ab 2015Q1 "
             f"(auswertbar {sp_cov['start_quarter']}–{sp_cov['end_quarter']}) umfasst Expansion, COVID-Schock, Inflationsschub und Zinswende, "
             "bleibt aber kürzer als die Dow-Historie.")
    if has_russ and russum is not None:
        L.append(f"- **Russell 2000 Consumer:** Das getrimmte All-Consumer-Beta ({fnum(russ_prim.loc['All Consumer','beta_fe'], 2)}) liegt "
                 f"nahe am S&P 500 ({fnum(sp_prim.loc['All Consumer','beta_fe'], 2)}) und über dem Dow ({fnum(dow_prim.loc['All Consumer','beta_fe'], 2)}); "
                 f"Discretionary ist mit {fnum(russ_prim.loc['Consumer Discretionary','beta_fe'], 2)} zyklischer, Staples mit "
                 f"{fnum(russ_prim.loc['Consumer Staples','beta_fe'], 2)} defensiver. Die Russell-Bewertungshürden sind im gewichteten Mittel "
                 f"nahe an der Prognose (5J Implied {fp(russum['weighted_implied_5y'])} vs. {fp(russum['weighted_pred_growth'])}), "
                 f"während der Median-Titel deutlich niedrigere Hürden hat ({fp(russum['median_implied_5y'])} vs. {fp(russum['median_pred_growth'])}). "
                 "Wegen der kleinen Titel, der vereinfachten Reverse-DCF-Annahmen und der Datenqualität ist das ein Querschnittscheck, keine präzise Bewertung.")
    L.append("- **Hürden vs. Szenario:** Im Dow und S&P 500 liegen die gewichteten Implied-Hürden im 5-%-PCE-Szenario weit über der ableitbaren Prognose; im Russell 2000 sind sie im gewichteten Mittel nahe dran. Der Median-Titel liegt dagegen oft unter oder nahe der Prognose. Die viel diskutierte „hohe Bewertung“ ist also stark von wenigen Titeln mit extremen Implieds getrieben.")
    if has_delta and sp_d5 is not None:
        L.append(f"- **Bottom-up kalibrierte Deltas trennen Struktur von Bewertung:** Das S&P-500-Consumer-Delta ist mit {fpp(sp_d5['weighted_delta_5y'] * 100)} (5J, 5 % PCE) "
                 f"stark positiv, aber der Median liegt bei {fpp(sp_d5['median_delta_5y'] * 100)}. Die Lücke ist also ein Mega-Cap-Phänomen: TSLA und AMZN "
                 f"allein tragen {fpp(float(datt[(datt['dataset']=='sp500')&(datt['group']=='All Consumer')&np.isclose(datt['scenario_pce_growth'],0.05)&(datt['horizon_years']==5)&(datt['rank']<=2)]['contribution_pp'].sum()))} bei. "
                 "Im Russell 2000 ist das gewichtete Delta nahe null und der Median negativ; die einzelne Mikro-Cap-Streuung ist groß. Die kalibrierten Deltas sind "
                 "damit eine bessere Bottom-up-Brücke als pauschale Implied-minus-PCE-Vergleiche, bleiben aber modell- und datenabhängig.")
    L.append("- **Required PCE als Sanity-Check:** Für Titel mit sehr hohen Hürden (z. B. AMZN im Dow, mehrere Wachstumswerte im S&P 500) ist das benötigte PCE-Wachstum so hoch, dass es historisch nicht plausibel ist. Das ist ein direktes Warnsignal aus der Sensitivität, unabhängig von der genauen Beta-Höhe.")
    L.append("- **Alpha bleibt wichtig:** Das kalibrierte Alpha misst den historischen Wachstumsvorsprung bei durchschnittlichem PCE-Wachstum. Es ist nicht in die Zukunft übertragbar, wenn Marktanteilsgewinne endlich sind. Die Sensitivität sollte zusammen mit dem Alpha und dem Beta-Intervall gelesen werden.")
    L.append("")
    L.append("## 5. Grenzen und nächste Schritte")
    L.append("")
    L.append("- **Nominal vs. real:** Die Regression nutzt nominales PCE-Wachstum, weil Unternehmensumsätze nominal sind. Ein Teil des Zusammenhangs ist Inflation/Pricing; reales PCE-Wachstum wäre ein separater Test.")
    L.append(f"- **Kleines Universum / Historie:** Dow-Consumer umfasst nur 7 Titel; die Sektor-Fixed-Effects-Betas haben entsprechend breite Konfidenzintervalle. Die S&P-500-Historie beginnt 2015Q1 (Perplexity-Maximum) und ist nach TTM/YoY ab {sp_cov['start_quarter']} auswertbar; sie umfasst damit rund zehn Jahre mit mehreren PCE-Regimen, aber nur einem COVID-Schock.")
    L.append("- **Globalität und FX:** Viele Consumer-Unternehmen erzielen einen großen Teil des Umsatzes außerhalb der USA. US-PCE erklärt nur den US-Konsum; FX- und Auslandskonsum-Effekte stecken im Rauschen.")
    if has_russ:
        L.append("- **Russell 2000:** Die Perplexity-Maximalhistorie wurde für 1.957 von 1.978 Russell-2000-Titeln geladen (21 Fehlschläge, überwiegend Finanz-/Mikro-Caps); 1.836 Titel haben ein TTM-Panel (63.787 Beobachtungen). Alle 261 Consumer-Titel (11,42 % IWM-Gewicht) haben Workbooks, 257 eine auswertbare Umsatzhistorie. Die Russell-Implieds sind ein vereinfachter Reverse-DCF-Proxy (CFO−CapEx-Marge, Beta 1,0, WACC-Proxy), keine vollständigen Einzelmodelle; Mikro-Cap-Datenqualität, 52/53-Wochen-Kalender und extreme Einzelwerte begrenzen die Aussagekraft.")
    L.append("- **Datenqualität:** TTM-Umsätze aus EDGAR-/Perplexity-Workbooks können durch Tag-Wechsel, Restatements und 52/53-Wochen-Kalender verzerrt sein; Ausreißer sind in den Robustheitsspalten sichtbar.")
    L.append("- **B2B/Tech-Erweiterung:** Die gleiche Architektur ist auf B2B/Tech mit GFCF-/CapEx-Wachstum als Treiber übertragbar. Diese Version implementiert bewusst nur den Consumer-Spending-Block.")
    L.append("- **Keine Anlageberatung.**")
    L.append("")
    L.append("## 6. Dateien")
    L.append("")
    L.append("- `consumer_revenue_beta_company.csv` — Unternehmens-Betas, Sektor-Betas, Implieds, 5-%-Prognose, Gaps, Required PCE")
    L.append("- `consumer_revenue_beta_sector.csv` — gepoolte Sektor-Betas inkl. Robustheitsspezifikationen")
    L.append("- `consumer_spending_sensitivity_matrix.csv` — Prognose je Unternehmen für PCE-Wachstum 2–8 % p.a.")
    L.append("- `consumer_spending_sensitivity_summary.csv` — aggregierte Sensitivität (3/5/7 %, gewichtet und Median)")
    L.append("- `consumer_revenue_beta_coverage.csv` — Datenabdeckung und Ausschlüsse")
    L.append("- `consumer_calibrated_delta_company.csv` — kalibrierte Deltas je Unternehmen (5J/10J, 3/5/7 % PCE), normierte Gewichte und Beiträge")
    L.append("- `consumer_calibrated_delta_summary.csv` — indexgewichtete und Median-Deltas je Datensatz/Gruppe/Szenario inkl. Top-5-Beiträge")
    L.append("- `consumer_calibrated_delta_attribution.csv` — Top-10-Beiträge je Datensatz/Szenario/Horizont")
    L.append("- `consumer_revenue_beta_summary.xlsx` — Workbook mit allen Sheets und Methodik")
    L.append("- `consumer_revenue_beta_dow.png`, `consumer_revenue_beta_sensitivity.png`, `consumer_calibrated_delta.png` — Abbildungen")
    L.append("- `pce_quarterly.csv` — extrahierte nominale PCE-Quartalsreihe und YoY-Wachstum (BEA NIPA 2.3.5)")
    L.append("- `../russell2000/russell2000_consumer_reverse_dcf.csv` — Russell-2000-Consumer-Snapshot (261 Titel, Implied 5J/10J, Annahmen)")
    L.append("- `../../data/manifests/russell2000_financials_manifest_long.csv` — Manifest der Russell-2000-Langhistorie (1.978 Titel, Status, Datenabdeckung)")
    L.append("")
    out_path.write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Consumer Revenue Beta und PCE-Sensitivität")
    parser.add_argument("--out-dir", type=Path, default=None, help=f"Output-Ordner (Default: {OUT_DIR})")
    args = parser.parse_args(argv)
    out_dir = args.out_dir.resolve() if args.out_dir else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    if PCE_XLSX.exists():
        pce = load_pce(PCE_XLSX)
        PCE_CSV.parent.mkdir(parents=True, exist_ok=True)
        pce.to_csv(PCE_CSV, index=False)
    elif PCE_CSV.exists():
        pce = pd.read_csv(PCE_CSV)
    else:
        raise FileNotFoundError(f"Weder {PCE_XLSX} noch {PCE_CSV} gefunden")

    dow_companies, sp_companies, russ_companies = classify()
    dow_all = dow_companies.copy()
    sp_all = sp_companies.copy()
    russ_all = russ_companies.copy()

    dow_data, _ = build_dataset(
        "dow", "Dow Jones Consumer", dow_companies, DOW_PANEL,
        pd.Period("2009Q4", freq="Q"), pd.Period("2026Q3", freq="Q"), pce,
    )
    sp_data, _ = build_dataset(
        "sp500", "S&P 500 Consumer", sp_companies, SP_PANEL,
        pd.Period("2015Q1", freq="Q"), pd.Period("2026Q3", freq="Q"), pce,
    )
    dow_label = f"Dow Jones Consumer ({dow_data['quarter'].min()}–{dow_data['quarter'].max()})"
    sp_label = f"S&P 500 Consumer ({sp_data['quarter'].min()}–{sp_data['quarter'].max()})"
    dow_data["dataset_label"] = dow_label
    sp_data["dataset_label"] = sp_label

    dow_sector = build_sector_table(dow_data, "dow", dow_label)
    sp_sector = build_sector_table(sp_data, "sp500", sp_label)
    sector_table = pd.concat([dow_sector, sp_sector], ignore_index=True)

    dow_company, dow_matrix = build_company_and_sensitivity(
        dow_data, dow_companies, "dow", dow_label, sector_table
    )
    sp_company, sp_matrix = build_company_and_sensitivity(
        sp_data, sp_companies, "sp500", sp_label, sector_table
    )
    companies_parts = [dow_company, sp_company]
    matrix_parts = [dow_matrix, sp_matrix]
    coverage_rows = [
        build_coverage("dow", dow_label, dow_all, dow_company, dow_data),
        build_coverage("sp500", sp_label, sp_all, sp_company, sp_data),
    ]
    if not russ_companies.empty and RUSSELL_PANEL_LONG.exists():
        russ_data, _ = build_dataset(
            "russell", "Russell 2000 Consumer", russ_companies, RUSSELL_PANEL_LONG,
            pd.Period("2015Q1", freq="Q"), pd.Period("2026Q3", freq="Q"), pce,
        )
        russ_label = f"Russell 2000 Consumer ({russ_data['quarter'].min()}–{russ_data['quarter'].max()})"
        russ_data["dataset_label"] = russ_label
        russ_sector = build_sector_table(russ_data, "russell", russ_label)
        sector_table = pd.concat([sector_table, russ_sector], ignore_index=True)
        russ_company, russ_matrix = build_company_and_sensitivity(
            russ_data, russ_companies, "russell", russ_label, sector_table
        )
        companies_parts.append(russ_company)
        matrix_parts.append(russ_matrix)
        coverage_rows.append(build_coverage("russell", russ_label, russ_all, russ_company, russ_data))
    else:
        print("WARN: Russell 2000 Panel/Valuation nicht gefunden; Russell wird übersprungen.", flush=True)
    company_df = pd.concat(companies_parts, ignore_index=True)
    matrix = pd.concat(matrix_parts, ignore_index=True)
    summary = build_summary(company_df)
    delta_company, delta_summary, delta_attribution = build_calibrated_delta(company_df)
    coverage = pd.DataFrame(coverage_rows)

    notes = [
        ("Revenue-Beta", "Revenue Growth_i,t = alpha_i + beta_i × PCE Growth_t + epsilon_i,t. PCE = nominale Personal Consumption Expenditures, BEA NIPA Tabelle 2.3.5, Linie 1 (DPCERC), Quartal t vs. t-4. Umsatz = TTM-Umsatz aus den bestehenden Dow-/S&P-Panels, Geschäftsquartal vs. gleiches Quartal ein Jahr zuvor."),
        ("Quartalszuordnung", "Geschäftsquartalsenden (inkl. 52/53-Wochen-Kalender) werden dem nächsten Kalenderquartalsende zugeordnet (max. ca. 45 Tage Abstand)."),
        ("Universum", "GICS Consumer Discretionary und Consumer Staples. Dow: 7 Titel. S&P 500: 81 Titel, davon 80 mit TTM-Historie (VYLR ausgeschlossen). S&P-Langhistorie: Perplexity-Workbooks für alle 503 S&P-500-Titel mit maximaler Historie ab 2015Q1 geladen; daraus TTM-Panel 2015–2026 (21.390 Beobachtungen, 503 Titel). Russell 2000: 1.978 Titel, davon 261 Consumer-Titel; Perplexity-Maximalhistorie für 1.957 Titel geladen (21 Fehlschläge), TTM-Panel 2015–2026 mit 1.836 Titeln und 63.787 Beobachtungen; 257 Consumer-Titel in der Hauptschätzung."),
        ("Firmen-OLS", "Einfache Regression je Unternehmen auf der getrimmten Hauptstichprobe (|Umsatzwachstum| ≤ 50 %) mit mindestens 8 Quartalsbeobachtungen: Alpha, Beta, SE, t-Wert, p-Wert, R². Die Firmen-Betas dienen als Diagnose und streuen stark."),
        ("Gepooltes Sektor-Beta", "Fixed-Effects-Regression mit Unternehmens-Dummies; Beta aus Within-Variation; cluster-robuste Standardfehler nach Unternehmen (t-Verteilung mit G-1 Freiheitsgraden). Primäres Beta ist die Schätzung auf der um |Umsatzwachstum| > 50 % getrimmten Stichprobe (Basiseffekt-/Ausreißerbereinigung); die unbereinigte Regression steht als Robustheitscheck daneben."),
        ("Alpha-Kalibrierung", "alpha_cal = mean(Rev Growth_i) - beta_sector × mean(PCE Growth). Prognose bei PCE-Szenario s: alpha_cal + beta_sector × s. Dadurch stimmt die Prognose am historischen mittleren PCE-Wachstum mit dem historischen mittleren Umsatzwachstum überein."),
        ("Szenarien", "2 % bis 8 % p.a. in 1-%-Schritten; Hauptszenarien 3 %, 5 %, 7 %. Prognosen sind nominale Umsatz-CAGRs, keine Kursziele."),
        ("Required PCE", "(Implied CAGR - alpha_cal) / beta_sector. Zeigt, welches nominale PCE-Wachstum die eingepreiste 5J-/10J-Hürde gerade deckt. Negative Werte: Hürde bereits bei 0 % PCE gedeckt. Bei beta_sector <= 0 nicht definiert."),
        ("Aggregation", "Gewichtet mit Indexgewichten (Dow: DJIA-Preisgewichte, S&P 500: Marktkapitalisierungsgewichte, Russell 2000: IWM-Holdings-Gewichte) innerhalb der Gruppe; zusätzlich ungewichteter Median der Unternehmen. Einzelne extreme Implieds dominieren den gewichteten Wert."),
        ("Robustheit", "Primär Trimmen von |Umsatzwachstum| > 50 % (Basiseffekt-/Ausreißerbereinigung); zusätzlich volles Fenster (S&P durch Post-COVID-Cruise-Basiseffekte dominiert), Winsorisierung des Umsatzwachstums auf 1 %/99 % je Gruppe und Ausschluss 2020Q1–2021Q4."),
        ("Russell-2000-Bewertung", "Vereinfachter Reverse-DCF-Proxy: Basisumsatz TTM aus dem Russell-Langpanel, FCF-Marge = (CFO − CapEx)/Umsatz des letzten TTM-Fensters (auf −50 % bis +50 % geklammert), Ziel = EV (Marktkapitalisierung aus Perplexity KEY_STATS + Net Debt). WACC-Proxy: Beta 1,0, rf 4,859 %, ERP 5,0 %, Kd = rf + 1,5 %, Steuer 21 %, Terminalwachstum 2,5 %; bei negativer Marge Target-Margin-Modell mit Sektor-Durchschnitt positiver FCF-Margen. 195 Titel FCF/EV, 66 Target-Margin."),
        ("Kalibriertes Delta", "Delta_i = Implied_i − (alpha_cal_i + beta_sector × PCE-Szenario), mit Firmen-Alpha (alpha_cal) und gepooltem Sektor-Beta. Positiv = eingepreiste Hürde liegt über der makro-kalibrierten Prognose (Überbewertung), negativ = Prognose über Hürde. Aggregation: Delta_Index = Summe(normiertes Indexgewicht_i × Delta_i), Gewichte innerhalb der Consumer-Gruppe auf 100 % normalisiert; zusätzlich Median und Top-1/3/5/10-Beiträge (pp). Top-Beiträge ranken nach absolutem Beitrag, Beitrag = Gewicht × Delta."),
        ("Grenzen", "S&P-500- und Russell-2000-Historie ab 2015Q1 (Perplexity-Maximum; nach TTM/YoY ca. 2016Q3–2026Q3), Dow-Consumer-Universum nur 7 Titel, US-PCE als Proxy für global tätige Konzerne, TTM-Datenqualität, Ausreißer/Post-COVID-Basiseffekte, Russell-Implieds als vereinfachter Proxy, keine Kausalität. Keine Anlageberatung."),
    ]

    dow_data_out = dow_data.copy()
    dow_data_out["quarter"] = dow_data_out["quarter"].astype(str)
    # (Panel wird nicht separat gespeichert; nur die Ergebnis-CSVs.)

    company_df.to_csv(out_dir / "consumer_revenue_beta_company.csv", index=False)
    sector_table.to_csv(out_dir / "consumer_revenue_beta_sector.csv", index=False)
    matrix.to_csv(out_dir / "consumer_spending_sensitivity_matrix.csv", index=False)
    summary.to_csv(out_dir / "consumer_spending_sensitivity_summary.csv", index=False)
    delta_company.to_csv(out_dir / "consumer_calibrated_delta_company.csv", index=False)
    delta_summary.to_csv(out_dir / "consumer_calibrated_delta_summary.csv", index=False)
    delta_attribution.to_csv(out_dir / "consumer_calibrated_delta_attribution.csv", index=False)
    coverage.to_csv(out_dir / "consumer_revenue_beta_coverage.csv", index=False)

    overview = make_overview(coverage, sector_table, company_df, summary, delta_summary)
    write_workbook(
        out_dir / "consumer_revenue_beta_summary.xlsx",
        coverage, overview, sector_table, company_df, matrix, summary, notes,
        delta_company, delta_summary, delta_attribution,
    )
    make_charts(dow_data, dow_company, summary, out_dir)
    make_chart_sensitivity(company_df, summary, out_dir)
    make_chart_calibrated_delta(delta_summary, delta_attribution, out_dir)
    write_markdown(
        out_dir / "consumer_revenue_beta.md",
        coverage, sector_table, company_df, summary, pce, notes,
        delta_summary, delta_attribution,
    )

    print(f"PCE: {len(pce)} Quartale, {pce['quarter'].iloc[0]} bis {pce['quarter'].iloc[-1]}")
    print(f"Dow Consumer: {len(dow_data)} Beobachtungen, {dow_company['ticker'].nunique()} Firmen")
    print(f"S&P 500 Consumer: {len(sp_data)} Beobachtungen, {sp_company['ticker'].nunique()} Firmen")
    if (company_df["dataset"] == "russell").any():
        rc = company_df[company_df["dataset"] == "russell"]
        cl = coverage[coverage["dataset"] == "russell"].iloc[0]
        print(f"Russell 2000 Consumer: {cl['n_obs']} verfügbare Beobachtungen, {rc['ticker'].nunique()} Firmen")
    preview = sector_table[sector_table["primary"]][
        ["dataset_label", "group", "beta_fe", "se_cluster", "n_obs", "n_firms"]
    ]
    print(preview.to_string(index=False))
    print(f"Output: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
