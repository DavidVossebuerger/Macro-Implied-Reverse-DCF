#!/usr/bin/env python3
"""HMM-Regime (2 Zustaende: niedrige/hohe Vola) fuer die Dow-Familie und
Forward-Sharpe 3M/6M je Regime.

Walk-forward: HMM wird jaehrlich nur mit Daten bis zum Vorjahresende gefittet,
die Zustaende fuer das Folgejahr werden vorhergesagt. Zustandslabels werden
ueber die Varianz geordnet (low_vol / high_vol).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.stats import kruskal

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/dow_family"
MKT = ROOT / "data/dow_family/market"
OUT_M = RES / "hmm_regime_monthly.csv"
OUT_S = RES / "hmm_regime_sharpe_stats.csv"
OUT_C = RES / "hmm_current.csv"

INDICES = {
    "DJIA": ("djia", "DJI.csv", "2009-08-31"),
    "DJTA": ("djta", "DJT.csv", "2014-10-31"),
    "DJUA": ("djua", "DJU.csv", "2014-10-31"),
    "DJCA": ("djca", "DJA.csv", "2014-10-31"),
}
MODELS = {"sector": "Sektor-TG", "4stage": "4-Stufen Base"}


def fit_predict_regimes(px: pd.Series, rf: pd.Series, start: pd.Timestamp) -> pd.DataFrame:
    lr = np.log(px / px.shift(1)).dropna()
    years = range(start.year + 1, px.index[-1].year + 1)
    # Startjahr: Modell mit Daten bis Startjahr-1, sonst ab Beginn des Index
    chunks = []
    first_end = pd.Timestamp(f"{start.year}-01-01")
    for y_end in [first_end] + [pd.Timestamp(f"{y}-01-01") for y in years]:
        train = lr[lr.index < y_end]
        if len(train) < 500:
            continue
        X = train.values.reshape(-1, 1)
        m = GaussianHMM(n_components=2, covariance_type="diag", n_iter=300, random_state=42)
        m.fit(X)
        # Zustand mit kleinerer Varianz = low_vol
        variances = m.covars_.reshape(-1)
        low_state = int(np.argmin(variances))
        y0, y1 = y_end, y_end + pd.DateOffset(years=1)
        test = lr[(lr.index >= y0) & (lr.index < y1)]
        if test.empty:
            continue
        post = m.predict_proba(test.values.reshape(-1, 1))
        prob_low = post[:, low_state]
        chunks.append(pd.DataFrame({"date": test.index, "ret": test.values,
                                    "prob_low": prob_low, "prob_high": 1.0 - prob_low}))
    d = pd.concat(chunks, ignore_index=True).sort_values("date").reset_index(drop=True)
    d["regime"] = np.where(d["prob_low"] >= 0.5, "low_vol", "high_vol")
    d["rf_daily"] = rf.reindex(d["date"]).ffill().fillna(0.0).to_numpy() / 100.0 / 252.0
    return d


def forward_sharpe(daily: pd.DataFrame, d0: pd.Timestamp, months: int) -> tuple[float, float, float, float]:
    end = d0 + pd.DateOffset(months=months)
    sub = daily[(daily["date"] > d0) & (daily["date"] <= end)]
    if len(sub) < 10 or daily["date"].max() < end:
        return np.nan, np.nan, np.nan, np.nan
    r = sub["ret"].values
    rf = sub["rf_daily"].values
    vol = float(np.std(r, ddof=1) * np.sqrt(252.0))
    ret = float(np.prod(1.0 + r) - 1.0)
    excess = float(np.mean(r - rf) * 252.0)
    sharpe = float(np.mean(r - rf) / np.std(r, ddof=1) * np.sqrt(252.0)) if np.std(r, ddof=1) > 0 else np.nan
    return ret, vol, excess, sharpe


def main() -> None:
    irx = pd.read_csv(MKT / "IRX.csv", parse_dates=["Date"]).set_index("Date")["Close"].sort_index()
    monthly_rows, stat_rows, cur_rows = [], [], []

    for key, (hist, fname, start_str) in INDICES.items():
        px = pd.read_csv(MKT / fname, parse_dates=["Date"]).set_index("Date")["Close"].sort_index()
        daily = fit_predict_regimes(px, irx, pd.Timestamp(start_str))
        # Monatsendwerte
        daily["ym"] = daily["date"].dt.to_period("M")
        mon = daily.sort_values("date").groupby("ym").tail(1).copy()
        mon_dates = sorted(mon["date"].unique())
        # Forward-Sharpes je Monat (Tagesbasis inside window)
        for dt in mon_dates:
            idx = mon.index[mon["date"] == dt][0]
            for m in (3, 6):
                ret, vol, excess, sh = forward_sharpe(daily, pd.Timestamp(dt), m)
                mon.loc[idx, f"fwd_{m}m_ret"] = ret
                mon.loc[idx, f"fwd_{m}m_vol"] = vol
                mon.loc[idx, f"fwd_{m}m_excess"] = excess
                mon.loc[idx, f"fwd_{m}m_sharpe"] = sh
        # Modell-Delta/Zonen mergen (5J)
        for mode, label in MODELS.items():
            suffix = "" if mode == "sector" else "_4stage"
            h = pd.read_csv(RES / f"{hist}_reverse_dcf_history{suffix}.csv", parse_dates=["date"])
            h = h[["date", "wavg_5y", "wavg_10y", "delta_avg_5y", "delta_avg_10y"]]
            # Monatsend-Datum auf Handelstag mappen
            mon["mdate"] = mon["date"].dt.to_period("M").dt.to_timestamp("M")
            h["mdate"] = h["date"].dt.to_period("M").dt.to_timestamp("M")
            mm = mon.merge(h[["mdate", "delta_avg_5y", "delta_avg_10y"]], on="mdate", how="left")
            # z und Zone aus Modellhistorie
            x = h["delta_avg_5y"].dropna()
            sd_neg = x[x < 0].std(ddof=1)
            sd_pos = x[x > 0].std(ddof=1)
            mm["z5"] = np.where(mm["delta_avg_5y"] < 0, mm["delta_avg_5y"] / sd_neg,
                                mm["delta_avg_5y"] / sd_pos)
            mm["zone5"] = pd.cut(mm["z5"], [-np.inf, -1, 0, 1.5, 2.3, np.inf],
                                 labels=["Stress", "Warnung", "Gesund", "Heiß", "Überhitzt"])
            mm["index"] = key
            mm["model"] = label
            monthly_rows.append(mm)
            # Regime-Statistik je Horizont
            for m in (3, 6):
                for reg, g in mm.dropna(subset=[f"fwd_{m}m_sharpe"]).groupby("regime"):
                    sh = g[f"fwd_{m}m_sharpe"]
                    stat_rows.append({
                        "index": key, "model": label, "fwd_months": m, "regime": reg, "n": len(g),
                        "mean_sharpe": sh.mean(), "median_sharpe": sh.median(), "std_sharpe": sh.std(ddof=1),
                        "positive_pct": (sh > 0).mean() * 100,
                        "mean_ret_pct": g[f"fwd_{m}m_ret"].mean() * 100,
                        "mean_vol_pct": g[f"fwd_{m}m_vol"].mean() * 100,
                    })
                # Test low vs high (nur Sektor-TG, gleiche Daten)
                if mode == "sector":
                    a = mm[mm.regime.eq("low_vol")][f"fwd_{m}m_sharpe"].dropna()
                    b = mm[mm.regime.eq("high_vol")][f"fwd_{m}m_sharpe"].dropna()
                    p = kruskal(a, b).pvalue if len(a) > 2 and len(b) > 2 else np.nan
                    stat_rows.append({"index": key, "model": label, "fwd_months": m, "regime": "diff_test_p",
                                      "n": len(a) + len(b), "mean_sharpe": np.nan, "median_sharpe": np.nan,
                                      "std_sharpe": np.nan, "positive_pct": np.nan, "mean_ret_pct": np.nan,
                                      "mean_vol_pct": np.nan, "p_value": p})
            last = mm.dropna(subset=["z5"]).iloc[-1]
            cur_rows.append({"index": key, "model": label, "date": last["date"], "regime": last["regime"],
                             "prob_low": last["prob_low"], "z5": last["z5"], "zone5": last["zone5"],
                             "delta5_pp": last["delta_avg_5y"] * 100})

    pd.concat(monthly_rows, ignore_index=True).to_csv(OUT_M, index=False, encoding="utf-8-sig", float_format="%.6f")
    pd.DataFrame(stat_rows).to_csv(OUT_S, index=False, encoding="utf-8-sig", float_format="%.6f")
    pd.DataFrame(cur_rows).to_csv(OUT_C, index=False, encoding="utf-8-sig", float_format="%.6f")
    print("Sharpe je HMM-Regime (5J-Modell Sektor-TG):")
    s = pd.DataFrame(stat_rows)
    print(s[s.model.eq("Sektor-TG") & s.regime.isin(["low_vol", "high_vol"])]
          .round(2).to_string(index=False))
    print("\nDiff-Tests (Kruskal low vs high):")
    print(s[s.regime.eq("diff_test_p")][["index", "fwd_months", "p_value"]].round(3).to_string(index=False))
    print("\nAktuell:")
    print(pd.DataFrame(cur_rows).round(2).to_string(index=False))
    print("Wrote:", OUT_M, OUT_S, OUT_C)


if __name__ == "__main__":
    main()
