#!/usr/bin/env python3
"""Asymmetrische Delta-Average-z-Scores, Perzentile und Signifikanztests fuer die Dow-Familie.

Indizes: DJIA, DJTA, DJUA, DJCA (Punkt-in-Zeit, siehe build_dow_family_history.py) sowie SPX
(kurze bestehende Hybrid-Historie als Referenz).

Outputs in results/dow_family/:
- zscore_monthly.csv (inkl. fwd_12m_sharpe, fwd_12m_sharpe_10y, fwd_3y_sharpe, rf_3m, rf_10y)
- zscore_thresholds.csv
- zscore_stats.csv
- zscore_current.csv
- zscore_significance.csv
- zscore_zone_tests.csv
- zscore_return_joint.csv (Rendite-Zerlegung rf + Sharpe*Vola je Zone)
- zscore_return_high_rest.csv (Hoch-z vs. Rest inkl. Block-Bootstrap)
- zscore_summary.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/dow_family"
MARKET = ROOT / "data/dow_family/market"
RF_3M_FILE = MARKET / "IRX.csv"
RF_10Y_FILE = ROOT / "data/macro/rf_10y_monthly.csv"

Z_LABELS = [
    "Stress (< −1σ)",
    "Warnung (−1σ bis 0)",
    "Gesund (0 bis +1,5σ)",
    "Heiß (+1,5σ bis +2,3σ)",
    "Überhitzt (≥ +2,3σ)",
]
P_LABELS = ["Stress (unter P20)", "Warnung (P20–P50)", "Gesund (P50–P80)", "Heiß (P80–P90)", "Überhitzt (über P90)"]

RETURN_GROUPS = {
    "DJIA": ["DJIA"],
    "DJTA": ["DJTA"],
    "DJUA": ["DJUA"],
    "DJCA": ["DJCA"],
    "Dow-Familie (DJIA+DJTA+DJUA)": ["DJIA", "DJTA", "DJUA"],
    "Dow-Familie (alle 4)": ["DJIA", "DJTA", "DJUA", "DJCA"],
}

DOW = {
    "DJIA": ("djia_reverse_dcf_history.csv", MARKET / "DJI.csv", "index_close"),
    "DJTA": ("djta_reverse_dcf_history.csv", MARKET / "DJT.csv", "index_close"),
    "DJUA": ("djua_reverse_dcf_history.csv", MARKET / "DJU.csv", "index_close"),
    "DJCA": ("djca_reverse_dcf_history.csv", MARKET / "DJA.csv", "index_close"),
}
SPX = ("sp500_hybrid_index_history.csv", ROOT / "data/market/SP500.csv", "sp500_close")


def load_histories() -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for index, (fname, _, close_col) in DOW.items():
        path = RES / fname
        if not path.exists():
            print(f"MISSING {path}")
            continue
        df = pd.read_csv(path, parse_dates=["date"])
        df["close"] = df[close_col]
        out[index] = df
    spx_path = ROOT / "results/sp500" / SPX[0]
    if spx_path.exists():
        spx = pd.read_csv(spx_path, parse_dates=["date"])
        spx = spx[spx["weight_coverage_pct"] >= 60.0].copy().reset_index(drop=True)
        for hz in (5, 10):
            spx[f"ma12_wavg_{hz}y"] = spx[f"wavg_{hz}y"].rolling(12, min_periods=6).mean()
            spx[f"delta_avg_{hz}y"] = spx[f"wavg_{hz}y"] - spx[f"ma12_wavg_{hz}y"]
        spx["close"] = spx[SPX[2]]
        out["SPX"] = spx
    return out


def _load_rf_3m() -> dict[str, float]:
    """Monatsendwert der 13-Wochen-T-Bill-Rendite (^IRX, Dezimal) aus IRX.csv."""
    if not RF_3M_FILE.exists():
        raise FileNotFoundError(f"3M-T-Bill-Reihe fehlt: {RF_3M_FILE}")
    d = pd.read_csv(RF_3M_FILE, parse_dates=["Date"]).sort_values("Date").set_index("Date")
    monthly = d["Close"].resample("ME").last().dropna()
    return {dt.strftime("%Y-%m"): float(v) / 100.0 for dt, v in monthly.items()}


def _load_rf_10y() -> dict[str, float]:
    """Monatliche US-10J-Treasury-Rendite (Dezimal) aus data/macro/rf_10y_monthly.csv (Sensitivitaet)."""
    if not RF_10Y_FILE.exists():
        raise FileNotFoundError(f"Risikofreier Zins fehlt: {RF_10Y_FILE}")
    rf = pd.read_csv(RF_10Y_FILE)
    return {str(m): float(v) / 100.0 for m, v in zip(rf["month"], rf["USD"]) if pd.notna(v)}


def add_outcomes(df: pd.DataFrame, daily_path: Path,
                 rf3_map: dict[str, float], rf10_map: dict[str, float]) -> pd.DataFrame:
    d = pd.read_csv(daily_path, parse_dates=["Date"]).sort_values("Date").set_index("Date")
    d["ret"] = np.log(d["Adj Close"]).diff()
    idx = d.index.values
    vols3, vols12, vols36 = [], [], []
    for dt in df["date"]:
        j = np.searchsorted(idx, dt.to_datetime64(), side="right") - 1
        # 3M/12M/3J-Fenster: naechste 63/252/756 Handelstage.
        vols3.append(float(d["ret"].iloc[j + 1:j + 64].std() * np.sqrt(252))
                     if j >= 0 and j + 1 + 63 <= len(d) else np.nan)
        vols12.append(float(d["ret"].iloc[j + 1:j + 253].std() * np.sqrt(252))
                      if j >= 0 and j + 1 + 252 <= len(d) else np.nan)
        vols36.append(float(d["ret"].iloc[j + 1:j + 757].std() * np.sqrt(252))
                      if j >= 0 and j + 1 + 756 <= len(d) else np.nan)
    df = df.copy()
    df = df.sort_values("date").reset_index(drop=True)
    df["fwd_3m_vol"] = vols3
    df["fwd_12m_vol"] = vols12
    df["fwd_3y_vol"] = vols36
    df["fwd_12m_ret"] = df["close"].shift(-12) / df["close"] - 1.0
    df["fwd_3y_total"] = df["close"].shift(-36) / df["close"] - 1.0
    df["fwd_3y_cagr"] = np.where(df["fwd_3y_total"] > -1, (1.0 + df["fwd_3y_total"]) ** (1.0 / 3.0) - 1.0, np.nan)
    df["rf_3m"] = df["date"].dt.strftime("%Y-%m").map(rf3_map)
    df["rf_10y"] = df["date"].dt.strftime("%Y-%m").map(rf10_map)
    # Forward-Sharpe: Ueberschussrendite / annualisierte Volatilitaet des gleichen Fensters.
    df["fwd_12m_sharpe"] = np.where(
        df["fwd_12m_vol"].gt(0) & df["fwd_12m_ret"].notna() & df["rf_3m"].notna(),
        (df["fwd_12m_ret"] - df["rf_3m"]) / df["fwd_12m_vol"], np.nan)
    df["fwd_12m_sharpe_10y"] = np.where(
        df["fwd_12m_vol"].gt(0) & df["fwd_12m_ret"].notna() & df["rf_10y"].notna(),
        (df["fwd_12m_ret"] - df["rf_10y"]) / df["fwd_12m_vol"], np.nan)
    df["fwd_3y_sharpe"] = np.where(
        df["fwd_3y_vol"].gt(0) & df["fwd_3y_cagr"].notna() & df["rf_3m"].notna(),
        (df["fwd_3y_cagr"] - df["rf_3m"]) / df["fwd_3y_vol"], np.nan)
    return df


def zone_assign(x: pd.Series):
    x = pd.to_numeric(x, errors="coerce")
    valid = x.dropna()
    sd_neg = float(valid[valid < 0].std(ddof=1))
    sd_pos = float(valid[valid > 0].std(ddof=1))
    q20, q50, q80, q90 = [float(valid.quantile(q)) for q in (0.2, 0.5, 0.8, 0.9)]
    z = pd.Series(np.where(x < 0, x / sd_neg, x / sd_pos), index=x.index)
    z = z.where(x.notna())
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
        "sd_neg": sd_neg, "sd_pos": sd_pos,
        "semi_neg": float(np.sqrt(np.mean(valid.clip(upper=0) ** 2))),
        "semi_pos": float(np.sqrt(np.mean(valid.clip(lower=0) ** 2))),
        "q20": q20, "q50": q50, "q80": q80, "q90": q90,
        "z_1": -sd_neg, "z_2": 1.5 * sd_pos, "z_3": 2.3 * sd_pos,
    }
    return z, zz, pz, pct_rank, meta


def aggregate_stats(d: pd.DataFrame, index: str, horizon: int, scheme: str, labels: list[str]) -> list[dict]:
    rows = []
    for order, lab in enumerate(labels):
        col = f"{'z' if scheme == 'z' else 'pct'}_zone_{horizon}y"
        g = d[d[col] == lab]
        if len(g) == 0:
            continue
        r12 = g["fwd_12m_ret"].dropna()
        r3 = g["fwd_3y_cagr"].dropna()
        vol = g["fwd_3m_vol"].dropna()
        shp = g["fwd_12m_sharpe"].dropna()
        shp10 = g["fwd_12m_sharpe_10y"].dropna()
        shp3y = g["fwd_3y_sharpe"].dropna()
        delta = g[f"delta_avg_{horizon}y"].dropna() * 100.0
        rows.append({
            "index": index, "horizon_y": horizon,
            "scheme": "z_asym" if scheme == "z" else "percentile",
            "zone_order": order, "zone": lab, "n": int(len(g)),
            "mean_delta_pp": float(delta.mean()) if len(delta) else np.nan,
            "median_delta_pp": float(delta.median()) if len(delta) else np.nan,
            "n_12m": int(len(r12)), "mean_12m_ret": float(r12.mean()) if len(r12) else np.nan,
            "median_12m_ret": float(r12.median()) if len(r12) else np.nan,
            "hit_rate_12m": float((r12 > 0).mean()) if len(r12) else np.nan,
            "n_sharpe": int(len(shp)), "mean_12m_sharpe": float(shp.mean()) if len(shp) else np.nan,
            "median_12m_sharpe": float(shp.median()) if len(shp) else np.nan,
            "hit_rate_sharpe": float((shp > 0).mean()) if len(shp) else np.nan,
            "mean_12m_sharpe_10y": float(shp10.mean()) if len(shp10) else np.nan,
            "n_3y": int(len(r3)), "mean_3y_cagr": float(r3.mean()) if len(r3) else np.nan,
            "median_3y_cagr": float(r3.median()) if len(r3) else np.nan,
            "n_sharpe_3y": int(len(shp3y)), "mean_3y_sharpe": float(shp3y.mean()) if len(shp3y) else np.nan,
            "median_3y_sharpe": float(shp3y.median()) if len(shp3y) else np.nan,
            "hit_rate_3y_sharpe": float((shp3y > 0).mean()) if len(shp3y) else np.nan,
            "n_vol": int(len(vol)), "mean_3m_vol": float(vol.mean()) if len(vol) else np.nan,
            "median_3m_vol": float(vol.median()) if len(vol) else np.nan,
        })
    return rows


def corr_row(df: pd.DataFrame, xcol: str, ycol: str, subset: str, horizon: int,
             outcome: str, overlap: str) -> dict:
    d = df[[xcol, ycol]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < 5 or d[xcol].nunique() < 2 or d[ycol].nunique() < 2:
        return {"subset": subset, "horizon_y": horizon, "outcome": outcome, "overlap": overlap,
                "n": int(len(d)), "spearman_rho": np.nan, "p_value": np.nan, "significant_5pct": ""}
    rho, p = stats.spearmanr(d[xcol], d[ycol])
    return {"subset": subset, "horizon_y": horizon, "outcome": outcome, "overlap": overlap,
            "n": int(len(d)), "spearman_rho": float(rho), "p_value": float(p),
            "significant_5pct": "ja" if p < 0.05 else "nein"}


def run_significance(monthly: pd.DataFrame, horizons: tuple[int, ...]) -> pd.DataFrame:
    indices = [i for i in ("DJIA", "DJTA", "DJUA", "DJCA", "SPX") if i in set(monthly["index"])]
    pools = {
        "Dow-Familie (DJIA+DJTA+DJUA)": [i for i in ("DJIA", "DJTA", "DJUA") if i in indices],
        "Dow-Familie (alle 4)": [i for i in ("DJIA", "DJTA", "DJUA", "DJCA") if i in indices],
        "Dow-Familie + SPX": [i for i in ("DJIA", "DJTA", "DJUA", "DJCA", "SPX") if i in indices],
    }
    outcomes = {
        "fwd_12m_ret": ("12M-Rendite", 12),
        "fwd_12m_sharpe": ("12M-Sharpe", 12),
        "fwd_12m_sharpe_10y": ("12M-Sharpe (10J-Zins)", 12),
        "fwd_3y_cagr": ("3J-CAGR", 36),
        "fwd_3y_sharpe": ("3J-Sharpe", 36),
        "fwd_3m_vol": ("3M-Vola", 3),
    }
    rows = []
    for hz in horizons:
        xcol = f"delta_avg_{hz}y"
        for ycol, (label, stride) in outcomes.items():
            # Einzelindizes
            for idx in indices:
                d = monthly[monthly["index"] == idx]
                rows.append(corr_row(d, xcol, ycol, idx, hz, label, "überlappend (Monatswerte)"))
                dl = d.sort_values("date").iloc[::stride]
                rows.append(corr_row(dl, xcol, ycol, idx, hz, label, f"nicht-überlappend (jede/r {stride}. Monat)"))
            # Pools
            for pname, members in pools.items():
                d = monthly[monthly["index"].isin(members)]
                rows.append(corr_row(d, xcol, ycol, pname, hz, label, "überlappend (Monatswerte)"))
                dl = pd.concat([monthly[monthly["index"] == m].sort_values("date").iloc[::stride] for m in members])
                rows.append(corr_row(dl, xcol, ycol, pname, hz, label, f"nicht-überlappend (jede/r {stride}. Monat)"))
    return pd.DataFrame(rows)


def run_zone_tests(monthly: pd.DataFrame, horizons: tuple[int, ...]) -> pd.DataFrame:
    """Mann-Whitney: heisse/ueberhitzte Zone (z >= 1.5) vs. Rest."""
    indices = [i for i in ("DJIA", "DJTA", "DJUA", "DJCA", "SPX") if i in set(monthly["index"])]
    groups = [(i, monthly[monthly["index"] == i]) for i in indices]
    groups.append(("Dow-Familie (DJIA+DJTA+DJUA)",
                   monthly[monthly["index"].isin(["DJIA", "DJTA", "DJUA"])]))
    groups.append(("Dow-Familie (alle 4)",
                   monthly[monthly["index"].isin(["DJIA", "DJTA", "DJUA", "DJCA"])]))
    rows = []
    for hz in horizons:
        zcol = f"z_asym_{hz}y"
        for gname, d in groups:
            heat = d[d[zcol] >= 1.5]
            rest = d[d[zcol] < 1.5]
            for ycol, label in (("fwd_12m_ret", "12M-Rendite"), ("fwd_12m_sharpe", "12M-Sharpe"),
                                ("fwd_3y_sharpe", "3J-Sharpe"), ("fwd_3m_vol", "3M-Vola")):
                a = heat[ycol].dropna()
                b_ = rest[ycol].dropna()
                if len(a) >= 3 and len(b_) >= 3:
                    p = float(stats.mannwhitneyu(a, b_, alternative="two-sided").pvalue)
                else:
                    p = np.nan
                rows.append({
                    "subset": gname, "horizon_y": hz, "outcome": label,
                    "n_heat": int(len(a)), "n_rest": int(len(b_)),
                    "mean_heat": float(a.mean()) if len(a) else np.nan,
                    "mean_rest": float(b_.mean()) if len(b_) else np.nan,
                    "diff_heat_minus_rest": float(a.mean() - b_.mean()) if len(a) and len(b_) else np.nan,
                    "mannwhitney_p": p,
                    "significant_5pct": ("ja" if p < 0.05 else "nein") if np.isfinite(p) else "",
                })
    return pd.DataFrame(rows)


BOOTSTRAP_B = 2000
BOOTSTRAP_BLOCK = 12
BOOTSTRAP_SEED = 11


def _rf_now() -> tuple[float, str]:
    """Aktueller 3M-T-Bill-Zins (letzter ^IRX-Schluss, Dezimal) und dessen Datum."""
    irx = pd.read_csv(RF_3M_FILE, parse_dates=["Date"]).sort_values("Date")
    last = irx.dropna(subset=["Close"]).iloc[-1]
    return float(last["Close"]) / 100.0, str(pd.Timestamp(last["Date"]).date())


def _calendar_block_bootstrap(base: pd.DataFrame, zcol: str, zonecol: str, rf_now: float,
                              B: int = BOOTSTRAP_B, block: int = BOOTSTRAP_BLOCK,
                              seed: int = BOOTSTRAP_SEED) -> dict:
    """Kalender-synchronisierter Block-Bootstrap (12 Monatsblöcke) über gemeinsame Monate.

    Ein gezogener Kalendermonat nimmt alle an diesem Monat verfügbaren Indizes mit; das
    erhält die Cross-Index-Korrelation in Pools. Respektiert überlappende 12M-Fenster und
    liefert KIs für Zonenmittel/-mediane, Hoch-z vs. Rest und die rf-Indikation."""
    use = base.dropna(subset=[zcol, zonecol, "exact_ret"]).sort_values(["date", "index"])
    if use.empty:
        return {}
    dates = pd.DatetimeIndex(sorted(use["date"].unique()))
    n_months = len(dates)
    z_by_date, r_by_date, zone_by_date = [], [], []
    for dt in dates:
        sub = use[use["date"] == dt]
        z_by_date.append(sub[zcol].to_numpy(dtype=float))
        r_by_date.append(sub["exact_ret"].to_numpy(dtype=float))
        zone_by_date.append(sub[zonecol].to_numpy(dtype=object))

    rng = np.random.default_rng(seed)
    zone_means = {lab: [] for lab in Z_LABELS}
    zone_medians = {lab: [] for lab in Z_LABELS}
    high_means, rest_means, diffs = [], [], []
    starts = np.arange(0, max(1, n_months - block + 1))
    for _ in range(B):
        draw = []
        while len(draw) < n_months:
            st = int(rng.choice(starts))
            draw.extend(range(st, min(st + block, n_months)))
        pos = draw[:n_months]
        z = np.concatenate([z_by_date[i] for i in pos])
        r = np.concatenate([r_by_date[i] for i in pos])
        zz = np.concatenate([zone_by_date[i] for i in pos])
        hi = z >= 1.5
        if hi.any() and (~hi).any():
            high_means.append(float(r[hi].mean()))
            rest_means.append(float(r[~hi].mean()))
            diffs.append(float(r[hi].mean() - r[~hi].mean()))
        for lab in Z_LABELS:
            sel = r[zz == lab]
            if len(sel):
                zone_means[lab].append(float(sel.mean()))
                zone_medians[lab].append(float(np.median(sel)))

    def _ci(vals: list[float], prefix: str) -> dict:
        if not vals:
            return {f"{prefix}_ci_low_pct": np.nan, f"{prefix}_ci_high_pct": np.nan}
        a = np.asarray(vals) * 100.0
        return {f"{prefix}_ci_low_pct": float(np.percentile(a, 2.5)),
                f"{prefix}_ci_high_pct": float(np.percentile(a, 97.5))}

    out: dict = {
        "zones": {lab: {**_ci(zone_means[lab], "exact_mean"),
                        **_ci(zone_medians[lab], "median")} for lab in Z_LABELS},
        "rf_now_pct": rf_now * 100.0,
    }
    if diffs:
        h = np.asarray(high_means) * 100.0
        lo = np.asarray(rest_means) * 100.0
        dd = np.asarray(diffs) * 100.0
        out["high_rest"] = {
            "boot_high_mean_ci_low_pct": float(np.percentile(h, 2.5)),
            "boot_high_mean_ci_high_pct": float(np.percentile(h, 97.5)),
            "boot_rest_mean_ci_low_pct": float(np.percentile(lo, 2.5)),
            "boot_rest_mean_ci_high_pct": float(np.percentile(lo, 97.5)),
            "boot_diff_ci_low_pp": float(np.percentile(dd, 2.5)),
            "boot_diff_ci_high_pp": float(np.percentile(dd, 97.5)),
            "boot_p_diff_gt0": float(np.mean(dd > 0)),
        }
    return out


def run_joint_return(monthly: pd.DataFrame, rf_now: float, rf_date: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Rendite-Zerlegung mit gemeinsamer Sharpe-Vola-Verteilung je z-Zone.

    R_i = rf_i + Sharpe_i * Vola_i exakt je Beobachtung. Die Produkt-der-Mittelwerte-
    Schaetzung rf_mean + mean(Sharpe)*mean(Vola) unterscheidet sich um den
    Kovarianz-Term mean(Sharpe)*mean(Vola) - mean(Sharpe*Vola)."""
    d = monthly.dropna(subset=["fwd_12m_ret", "fwd_12m_sharpe", "fwd_12m_vol", "rf_3m"]).copy()
    d["exact_ret"] = d["rf_3m"] + d["fwd_12m_sharpe"] * d["fwd_12m_vol"]
    max_gap = float((d["exact_ret"] - d["fwd_12m_ret"]).abs().max() * 100.0)

    zone_rows, hr_rows = [], []
    for gname, members in RETURN_GROUPS.items():
        base_all = d[d["index"].isin(members)]
        for hz in (5, 10):
            zcol = f"z_zone_{hz}y"
            xcol = f"z_asym_{hz}y"
            boot = _calendar_block_bootstrap(base_all, xcol, zcol, rf_now)
            for order, lab in enumerate(Z_LABELS):
                g = base_all[base_all[zcol] == lab]
                if len(g) == 0:
                    continue
                sh, vol, rf = g["fwd_12m_sharpe"], g["fwd_12m_vol"], g["rf_3m"]
                exact = rf + sh * vol
                prod_mean = rf.mean() + sh.mean() * vol.mean()
                joint_mean = rf.mean() + (sh * vol).mean()
                cov_adj = sh.mean() * vol.mean() - (sh * vol).mean()
                zb = boot.get("zones", {}).get(lab, {})
                ind_now = (rf_now + (sh * vol).mean()) * 100.0
                shift = rf_now * 100.0 - rf.mean() * 100.0
                zone_rows.append({
                    "group": gname, "horizon_y": hz, "zone_order": order, "zone": lab,
                    "n": int(len(g)), "mean_rf_pct": float(rf.mean() * 100),
                    "mean_sharpe": float(sh.mean()), "mean_vol_12m_pct": float(vol.mean() * 100),
                    "product_mean_return_pct": float(prod_mean * 100),
                    "covariance_adjustment_pp": float(cov_adj * 100),
                    "exact_mean_return_pct": float(joint_mean * 100),
                    "realized_mean_return_pct": float(g["fwd_12m_ret"].mean() * 100),
                    "median_return_pct": float(exact.median() * 100),
                    "p10_return_pct": float(exact.quantile(0.10) * 100),
                    "p25_return_pct": float(exact.quantile(0.25) * 100),
                    "p75_return_pct": float(exact.quantile(0.75) * 100),
                    "p90_return_pct": float(exact.quantile(0.90) * 100),
                    "mean_excess_return_pct": float((sh * vol).mean() * 100),
                    "current_rf_indication_pct": float(ind_now),
                    "exact_mean_ci_low_pct": zb.get("exact_mean_ci_low_pct", np.nan),
                    "exact_mean_ci_high_pct": zb.get("exact_mean_ci_high_pct", np.nan),
                    "median_ci_low_pct": zb.get("median_ci_low_pct", np.nan),
                    "median_ci_high_pct": zb.get("median_ci_high_pct", np.nan),
                    "current_rf_indication_ci_low_pct": float(zb["exact_mean_ci_low_pct"] + shift) if np.isfinite(zb.get("exact_mean_ci_low_pct", np.nan)) else np.nan,
                    "current_rf_indication_ci_high_pct": float(zb["exact_mean_ci_high_pct"] + shift) if np.isfinite(zb.get("exact_mean_ci_high_pct", np.nan)) else np.nan,
                    "corr_sharpe_vol": float(sh.corr(vol)) if len(g) > 1 else np.nan,
                })

            hi = base_all[base_all[xcol] >= 1.5]
            lo = base_all[base_all[xcol] < 1.5]
            if len(hi) and len(lo):
                boot_hr = boot.get("high_rest", {})
                hi_ex = hi["exact_ret"]
                lo_ex = lo["exact_ret"]
                member_first = base_all.groupby("index")["date"].min()
                common_start = member_first.max()
                common = base_all[base_all["date"] >= common_start]
                chi = common[common[xcol] >= 1.5]
                clo = common[common[xcol] < 1.5]
                common_diff = ((chi["exact_ret"].mean() - clo["exact_ret"].mean()) * 100.0
                               if len(chi) and len(clo) else np.nan)
                hr_rows.append({
                    "group": gname, "horizon_y": hz,
                    "n_high": int(len(hi)), "n_rest": int(len(lo)),
                    "high_mean_sharpe": float(hi["fwd_12m_sharpe"].mean()),
                    "high_mean_vol_12m_pct": float(hi["fwd_12m_vol"].mean() * 100),
                    "rest_mean_sharpe": float(lo["fwd_12m_sharpe"].mean()),
                    "rest_mean_vol_12m_pct": float(lo["fwd_12m_vol"].mean() * 100),
                    "high_exact_mean_return_pct": float(hi_ex.mean() * 100),
                    "high_exact_median_return_pct": float(hi_ex.median() * 100),
                    "rest_exact_mean_return_pct": float(lo_ex.mean() * 100),
                    "rest_exact_median_return_pct": float(lo_ex.median() * 100),
                    "diff_exact_mean_pp": float((hi_ex.mean() - lo_ex.mean()) * 100),
                    "high_excess_return_pct": float((hi["fwd_12m_sharpe"] * hi["fwd_12m_vol"]).mean() * 100),
                    "rest_excess_return_pct": float((lo["fwd_12m_sharpe"] * lo["fwd_12m_vol"]).mean() * 100),
                    "high_current_rf_indication_pct": float((rf_now + (hi["fwd_12m_sharpe"] * hi["fwd_12m_vol"]).mean()) * 100),
                    "rest_current_rf_indication_pct": float((rf_now + (lo["fwd_12m_sharpe"] * lo["fwd_12m_vol"]).mean()) * 100),
                    "common_panel_start": str(pd.Timestamp(common_start).date()),
                    "common_n_high": int(len(chi)), "common_n_rest": int(len(clo)),
                    "common_diff_exact_mean_pp": float(common_diff),
                    **boot_hr,
                })
    meta = {
        "rf_now_pct": rf_now * 100.0,
        "rf_now_date": rf_date,
        "rf_now_source": "^IRX Close (data/dow_family/market/IRX.csv), letzter Schluss",
        "max_identity_gap_pp": max_gap,
        "bootstrap": {"B": BOOTSTRAP_B, "block_months": BOOTSTRAP_BLOCK, "seed": BOOTSTRAP_SEED,
                      "method": "kalender-synchronisiert; gemeinsame Monate werden je Index gemeinsam gezogen"},
        "n_valid_by_group": {g: int(d[d["index"].isin(m)].shape[0]) for g, m in RETURN_GROUPS.items()},
    }
    return pd.DataFrame(zone_rows), pd.DataFrame(hr_rows), meta


def main() -> None:
    histories = load_histories()
    rf3_map = _load_rf_3m()
    rf10_map = _load_rf_10y()
    monthly_parts, thr_rows, stats_rows = [], [], []
    for index, df in histories.items():
        daily_path = SPX[1] if index == "SPX" else DOW[index][1]
        df = add_outcomes(df, daily_path, rf3_map, rf10_map)
        out = df[["date", "close", "fwd_12m_ret", "fwd_12m_vol", "fwd_12m_sharpe", "fwd_12m_sharpe_10y",
                  "rf_3m", "rf_10y", "fwd_3y_total", "fwd_3y_cagr", "fwd_3y_vol", "fwd_3y_sharpe",
                  "fwd_3m_vol"]].copy()
        for hz in (5, 10):
            delta = df[f"delta_avg_{hz}y"]
            out[f"delta_avg_{hz}y"] = delta
            z, zz, pz, pct_rank, meta = zone_assign(delta)
            out[f"z_asym_{hz}y"] = z
            out[f"z_zone_{hz}y"] = zz
            out[f"pct_rank_{hz}y"] = pct_rank
            out[f"pct_zone_{hz}y"] = pz
            valid = delta.dropna()
            thr_rows.append({
                "index": index, "horizon_y": hz,
                "start_date": df.loc[valid.index[0], "date"], "end_date": df.loc[valid.index[-1], "date"],
                "n_obs": int(len(valid)),
                "mean_pp": float(valid.mean() * 100), "median_pp": float(valid.median() * 100),
                "std_pp": float(valid.std(ddof=1) * 100), "skew": float(stats.skew(valid)),
                "p10_pp": float(valid.quantile(0.10) * 100), "p20_pp": float(valid.quantile(0.20) * 100),
                "p50_pp": float(valid.quantile(0.50) * 100), "p80_pp": float(valid.quantile(0.80) * 100),
                "p90_pp": float(valid.quantile(0.90) * 100),
                "sd_neg_pp": meta["sd_neg"] * 100, "sd_pos_pp": meta["sd_pos"] * 100,
                "semi_neg_pp": meta["semi_neg"] * 100, "semi_pos_pp": meta["semi_pos"] * 100,
                "n_neg": int((valid < 0).sum()), "n_pos": int((valid > 0).sum()),
                "pct_neg": float((valid < 0).mean() * 100),
                "z_1_pp": meta["z_1"] * 100, "z_2_pp": meta["z_2"] * 100, "z_3_pp": meta["z_3"] * 100,
            })
        out["index"] = index
        for hz in (5, 10):
            stats_rows += aggregate_stats(out, index, hz, "z", Z_LABELS)
            stats_rows += aggregate_stats(out, index, hz, "percentile", P_LABELS)
        monthly_parts.append(out)

    monthly = pd.concat(monthly_parts, ignore_index=True)
    monthly_cols = ["index", "date", "close", "delta_avg_5y", "z_asym_5y", "z_zone_5y", "pct_rank_5y", "pct_zone_5y",
                    "delta_avg_10y", "z_asym_10y", "z_zone_10y", "pct_rank_10y", "pct_zone_10y",
                    "fwd_12m_ret", "fwd_12m_vol", "fwd_12m_sharpe", "fwd_12m_sharpe_10y", "rf_3m", "rf_10y",
                    "fwd_3y_total", "fwd_3y_cagr", "fwd_3y_vol", "fwd_3y_sharpe", "fwd_3m_vol"]
    monthly = monthly[monthly_cols].sort_values(["index", "date"]).reset_index(drop=True)
    thresholds = pd.DataFrame(thr_rows)
    stats_df = pd.DataFrame(stats_rows)
    monthly.to_csv(RES / "zscore_monthly.csv", index=False, encoding="utf-8-sig")
    stats_df.to_csv(RES / "zscore_stats.csv", index=False, encoding="utf-8-sig")
    thresholds.to_csv(RES / "zscore_thresholds.csv", index=False, encoding="utf-8-sig")

    sig = run_significance(monthly, (5, 10))
    sig.to_csv(RES / "zscore_significance.csv", index=False, encoding="utf-8-sig")
    zt = run_zone_tests(monthly, (5, 10))
    zt.to_csv(RES / "zscore_zone_tests.csv", index=False, encoding="utf-8-sig")

    rf_now, rf_date = _rf_now()
    joint, high_rest, joint_meta = run_joint_return(monthly, rf_now, rf_date)
    joint.to_csv(RES / "zscore_return_joint.csv", index=False, encoding="utf-8-sig")
    high_rest.to_csv(RES / "zscore_return_high_rest.csv", index=False, encoding="utf-8-sig")

    cur_rows = []
    for index in [i for i in ("DJIA", "DJTA", "DJUA", "DJCA", "SPX") if i in set(monthly["index"])]:
        last = monthly[monthly["index"] == index].sort_values("date").iloc[-1]
        for hz in (5, 10):
            cur_rows.append({
                "index": index, "horizon_y": hz, "date": last["date"],
                "delta_pp": last[f"delta_avg_{hz}y"] * 100,
                "z_asym": last[f"z_asym_{hz}y"], "z_zone": last[f"z_zone_{hz}y"],
                "pct_rank": last[f"pct_rank_{hz}y"], "pct_zone": last[f"pct_zone_{hz}y"],
                "index_close": last["close"],
            })
    cur = pd.DataFrame(cur_rows)
    cur.to_csv(RES / "zscore_current.csv", index=False, encoding="utf-8-sig")

    summary = {
        "indices": {idx: {"n_months": int((monthly["index"] == idx).sum()),
                          "first_date": str(monthly.loc[monthly["index"] == idx, "date"].min().date()),
                          "last_date": str(monthly.loc[monthly["index"] == idx, "date"].max().date())}
                    for idx in monthly["index"].unique()},
        "notes": [
            "In-sample-Schwellen je Index/Horizont; überlappende 12M/3J-Fenster (auch 12M-Sharpe nutzt 12M-Fenster).",
            "Spearman-p-Werte sind deskriptiv; benachbarte Monate und Indizes sind nicht unabhängig.",
            "DJCA enthält DJIA, DJTA und DJUA; 'alle 4' zählt diese Monate mehrfach.",
            "SPX-Historie ist kurz (Delta-Werte ab 2022-11) und nicht Teil der Dow-Familie.",
            "12M-Sharpe = (12M-Preisrendite - 3M-T-Bill-Rendite im Beobachtungsmonat) / annualisierte Tagesvolatilitaet der naechsten 252 Handelstage; 3J-Sharpe analog mit 3J-CAGR und 756 Handelstagen; 10J-Zins-Variante (fwd_12m_sharpe_10y) als Sensitivitaet.",
            "Indizes sind Preisindizes ohne Dividenden; Spearman-p-Werte ohne Korrektur fuer multiples Testen (nominell).",
            "Rendite exakt je Beobachtung: R = rf_3m + fwd_12m_sharpe * fwd_12m_vol; Produkt-der-Mittelwerte weicht um den Kovarianz-Term mean(Sharpe)*mean(Vola)-mean(Sharpe*Vola) ab.",
            "zscore_return_joint.csv / zscore_return_high_rest.csv: kalender-synchronisierter Block-Bootstrap mit 12-Monats-Blöcken, 2000 Ziehungen, Seed 11; aktuelle rf-Indikation nutzt den letzten ^IRX-Schluss als rf und historische Sharpe*Vola-Paare.",
            "Pool-Differenzen gewichten Index-Monate, nicht Indizes gleich; common_diff_exact_mean_pp wiederholt Hoch-z vs. Rest auf dem gemeinsamen Panel ab dem spätesten Index-Start.",
        ],
        "joint_return": joint_meta,
    }
    with open(RES / "zscore_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("HISTORIEN:")
    print(monthly.groupby("index")["date"].agg(["min", "max", "count"]).to_string())
    print("\nSCHWELLEN (5J):")
    print(thresholds[thresholds.horizon_y == 5][["index", "n_obs", "mean_pp", "median_pp", "std_pp", "skew",
                                                 "sd_neg_pp", "sd_pos_pp", "z_1_pp", "z_2_pp", "z_3_pp"]].round(2).to_string(index=False))
    print("\nSHARPE (Auszug):")
    print(stats_df[(stats_df.scheme == "z_asym") & (stats_df.horizon_y == 5)][["index", "zone", "n_sharpe", "mean_12m_sharpe", "median_12m_sharpe", "hit_rate_sharpe"]].round(3).to_string(index=False))
    print("\nSIGNIFIKANZ (ausgewählt):")
    sel = sig[(sig.overlap.str.startswith("überlappend")) & (sig.subset.isin(
        ["DJIA", "DJTA", "DJUA", "DJCA", "SPX", "Dow-Familie (DJIA+DJTA+DJUA)", "Dow-Familie (alle 4)"]))]
    print(sel.pivot_table(index=["horizon_y", "outcome"], columns="subset", values="spearman_rho").round(3).to_string())
    print(sel.pivot_table(index=["horizon_y", "outcome"], columns="subset", values="p_value").map(lambda x: f"{x:.1e}").to_string())
    print("\nNICHT-ÜBERLAPPEND (Pools):")
    sel2 = sig[(~sig.overlap.str.startswith("überlappend")) & (sig.subset.str.startswith("Dow-Familie"))]
    print(sel2[["subset", "horizon_y", "outcome", "n", "spearman_rho", "p_value"]].round(4).to_string(index=False))
    print("\nAKTUELL:")
    print(cur.round(3).to_string(index=False))
    print("\nZONEN-TESTS (Auszug):")
    print(zt[zt.subset.str.startswith("Dow-Familie")].round(4).to_string(index=False))
    print("\nRENDITE-ZERLEGUNG (Auszug, Pool DJIA+DJTA+DJUA, 5J):")
    show = joint[(joint.group == "Dow-Familie (DJIA+DJTA+DJUA)") & (joint.horizon_y == 5)]
    print(show[["zone", "n", "mean_rf_pct", "mean_sharpe", "mean_vol_12m_pct", "product_mean_return_pct",
               "covariance_adjustment_pp", "exact_mean_return_pct", "median_return_pct",
               "current_rf_indication_pct"]].round(2).to_string(index=False))
    print("\nHOCH-Z VS. REST (exakte 12M-Rendite, Block-Bootstrap):")
    hr_show = high_rest[high_rest.group.str.startswith("Dow-Familie")]
    print(hr_show[["group", "horizon_y", "n_high", "n_rest", "high_exact_mean_return_pct",
                   "rest_exact_mean_return_pct", "diff_exact_mean_pp", "boot_diff_ci_low_pp",
                   "boot_diff_ci_high_pp", "boot_p_diff_gt0"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
