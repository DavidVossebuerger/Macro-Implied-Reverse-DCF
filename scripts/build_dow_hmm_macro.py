#!/usr/bin/env python3
"""4-Zustands-HMM auf US-Makrodaten (FRED) mit geglaetteten Zustaenden.

Features (monatlich, keine Kurs-/Vola-Daten):
  CPI YoY, Core-CPI YoY, BIP YoY, Industrie-Produktion YoY,
  Arbeitslosenquote, 12M-Veraenderung der Arbeitslosenquote,
  Fed Funds Rate, Zinsstruktur (10J - Fed Funds).

Der HMM-Posterior (Forward-Backward) wird zusaetzlich ueber einen
3-Monats-zentrierten gleitenden Durchschnitt geglaettet; die Zustaende
werden anhand ihrer Makro-Eigenschaften benannt (nicht nach Events).
"""
from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/dow_family"
FRED = ROOT.parent / "MC-Regime/mc_regime/outputs/data/fred/fred_panel_levels.parquet"
MONTHLY = RES / "macro_regime_monthly.csv"
OUT_M = RES / "hmm_macro_monthly.csv"
OUT_S = RES / "hmm_macro_state_summary.csv"
OUT_SH = RES / "hmm_macro_sharpe_stats.csv"

B = 5000
SEED = 42


def build_features() -> pd.DataFrame:
    d = pd.read_parquet(FRED)
    cols = ["USD_CPI", "USD_Core CPI", "USD_Unemployment", "USD_10Y Treasury",
            "USD_Industrial Production", "USD_Fed Funds", "USD_GDP"]
    m = d[cols].resample("ME").last().ffill()
    f = pd.DataFrame(index=m.index)
    f["cpi_yoy"] = m["USD_CPI"].pct_change(12) * 100
    f["core_cpi_yoy"] = m["USD_Core CPI"].pct_change(12) * 100
    f["gdp_yoy"] = m["USD_GDP"].pct_change(12) * 100
    f["indpro_yoy"] = m["USD_Industrial Production"].pct_change(12) * 100
    f["unemp"] = m["USD_Unemployment"]
    f["unemp_chg12"] = m["USD_Unemployment"].diff(12)
    f["fed_funds"] = m["USD_Fed Funds"]
    f["term_spread"] = m["USD_10Y Treasury"] - m["USD_Fed Funds"]
    return f.loc["2004-01-31":"2026-04-30"].dropna()


def label_states(means: pd.DataFrame) -> dict[int, str]:
    """Ökonomische Namen aus den Zustands-Mittelwerten (keine Event-Namen)."""
    labels = {}
    infl = means["cpi_yoy"].idxmax()
    labels[infl] = "Inflationsboom"
    rest = [s for s in means.index if s != infl]
    rec = means.loc[rest, "gdp_yoy"].idxmin()
    labels[rec] = "Rezession"
    rest = [s for s in rest if s != rec]
    # Niedrige Zinsen + hohe Arbeitslosigkeit = Lockerung/Erholung
    recov = means.loc[rest, "fed_funds"].idxmin()
    labels[recov] = "Lockerung/Erholung"
    for s in rest:
        if s not in labels:
            labels[s] = "Normalisierung/Expansion"
    return labels


def nonoverlap(df: pd.DataFrame, months: int) -> pd.DataFrame:
    df = df.sort_values("date")
    keep, nxt = [], None
    for i, r in df.iterrows():
        if nxt is None or r["date"] >= nxt:
            keep.append(i)
            nxt = r["date"] + pd.DateOffset(months=months)
    return df.loc[keep]


def boot_ci(x: np.ndarray, rng):
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    draws = rng.choice(x, size=(B, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def main() -> None:
    f = build_features()
    X = StandardScaler().fit_transform(f)

    best = None
    for seed in range(20):
        h = GaussianHMM(n_components=4, covariance_type="full", n_iter=500,
                        random_state=seed, tol=1e-3)
        h.fit(X)
        ll = h.score(X)
        if best is None or ll > best[0]:
            best = (ll, seed, h)
    ll, seed, h = best
    P = pd.DataFrame(h.predict_proba(X), index=f.index)
    f["state"] = h.predict(X)
    pen = f.copy()
    for s in range(4):
        pen[f"p{s}"] = P[s].values
    pen["mdate"] = pen.index
    means = pen.groupby("state")[["cpi_yoy", "core_cpi_yoy", "gdp_yoy", "indpro_yoy",
                                  "unemp", "unemp_chg12", "fed_funds", "term_spread"]].mean()
    labels = label_states(means)

    # Glaettung: Posterior zusaetzlich 3 Monate zentriert mitteln
    S = P.rolling(3, center=True, min_periods=1).mean()
    f["state_smoothed"] = S.values.argmax(1)
    f["regime"] = f["state"].map(labels)
    f["regime_smoothed"] = f["state_smoothed"].map(labels)
    for s in range(4):
        f[f"p{s}"] = P[s].values
    f.index.name = "date"
    f.to_csv(OUT_M, index=True, encoding="utf-8-sig", float_format="%.6f")

    summ = means.copy()
    summ["regime"] = [labels[s] for s in summ.index]
    summ["n_months"] = pen.groupby("state").size()
    summ["start"] = pen.groupby("state")["mdate"].min().dt.strftime("%Y-%m")
    summ["end"] = pen.groupby("state")["mdate"].max().dt.strftime("%Y-%m")
    summ["share_pct"] = summ["n_months"] / len(pen) * 100
    summ.to_csv(OUT_S, index=True, encoding="utf-8-sig", float_format="%.4f")

    # Forward-Sharpe je HMM-Zustand (geglaettet), nicht-ueberlappend
    mm = pd.read_csv(MONTHLY, parse_dates=["date"])
    mm["mdate"] = mm["date"].dt.to_period("M").dt.to_timestamp("M")
    hm = f[["state_smoothed", "regime_smoothed"]].copy()
    hm["mdate"] = hm.index
    mm = mm.drop(columns=[c for c in ["state_smoothed", "regime_smoothed"] if c in mm.columns], errors="ignore")
    mm = mm.merge(hm, on="mdate", how="left")
    rng = np.random.default_rng(SEED)
    rows = []
    for months in (3, 6):
        for (idx, model), g in mm.groupby(["index", "model"]):
            base = g.dropna(subset=[f"fwd_{months}m_sharpe", "regime_smoothed"])
            s = nonoverlap(base, months)
            for reg, gg in s.groupby("regime_smoothed", sort=False):
                sh = gg[f"fwd_{months}m_sharpe"].to_numpy(dtype=float)
                lo, hi = boot_ci(sh, rng)
                rows.append({
                    "index": idx, "model": model, "fwd_months": months, "regime": reg,
                    "n": len(sh), "mean_sharpe": float(np.mean(sh)), "median_sharpe": float(np.median(sh)),
                    "std_sharpe": float(np.std(sh, ddof=1)) if len(sh) > 1 else np.nan,
                    "ci95_mean_low": lo, "ci95_mean_high": hi,
                    "positive_pct": float((sh > 0).mean() * 100),
                    "mean_ret_pct": float(gg[f"fwd_{months}m_ret"].mean() * 100),
                    "mean_vol_pct": float(gg[f"fwd_{months}m_vol"].mean() * 100),
                })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_SH, index=False, encoding="utf-8-sig", float_format="%.6f")

    print(f"HMM: loglik={ll:.1f}, seed={seed}, Rohwechsel={(f.state != f.state.shift()).sum() - 1}, "
          f"Wechsel geglaettet={(f.state_smoothed != f.state_smoothed.shift()).sum() - 1}")
    print("\nZustaende (Mittelwerte):")
    print(summ[["regime", "n_months", "share_pct", "start", "end", "cpi_yoy", "core_cpi_yoy",
                "gdp_yoy", "indpro_yoy", "unemp", "unemp_chg12", "fed_funds", "term_spread"]]
          .round(2).to_string())
    print("\nAktuell (letzter Monat):", f.index[-1].date(), f["regime_smoothed"].iloc[-1])
    print("\nSharpe je HMM-Regime (geglaettet, 3M, 5J Sektor-TG):")
    s = out[(out.fwd_months == 3) & (out.model == "Sektor-TG")]
    print(s[["index", "regime", "n", "mean_sharpe", "ci95_mean_low", "ci95_mean_high"]]
          .round(2).to_string(index=False))
    print("Wrote:", OUT_M, OUT_S, OUT_SH)


if __name__ == "__main__":
    main()
