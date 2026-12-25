#!/usr/bin/env python3
"""Makro-/Geldpolitik-Regime fuer die Dow-Familie (ohne Vola-/Kursdaten) und
Forward-Sharpe 3M/6M.

Taxonomie in Anlehnung an das MC-Regime-Paper (Fed/ECB-Politikfenster,
rein datumsbasiert, ex ante bekannt):
  EURO_CRISIS_ERA  2009-07..2012-08
  TAPER_TRANSITION 2012-09..2014-05
  NIRP_DOVISH      2014-06..2019-12
  COVID            2020-01..2021-12
  INFLATION_SHOCK  2022-01..2023-09
  DISINFLATION     2023-10..heute
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/dow_family"
MKT = ROOT / "data/dow_family/market"
OUT_M = RES / "macro_regime_monthly.csv"
OUT_S = RES / "macro_regime_sharpe_stats.csv"
OUT_C = RES / "macro_current.csv"

INDICES = {"DJIA": ("djia", "DJI.csv"), "DJTA": ("djta", "DJT.csv"),
           "DJUA": ("djua", "DJU.csv"), "DJCA": ("djca", "DJA.csv")}
MODELS = {"sector": "Sektor-TG", "4stage": "4-Stufen Base"}

REGIMES = [
    ("EURO_CRISIS_ERA", "2009-07-01", "2012-08-31"),
    ("TAPER_TRANSITION", "2012-09-01", "2014-05-31"),
    ("NIRP_DOVISH", "2014-06-01", "2019-12-31"),
    ("COVID", "2020-01-01", "2021-12-31"),
    ("INFLATION_SHOCK", "2022-01-01", "2023-09-30"),
    ("DISINFLATION", "2023-10-01", "2099-12-31"),
]


def regime_of(ts: pd.Timestamp) -> str:
    for name, a, b in REGIMES:
        if pd.Timestamp(a) <= ts <= pd.Timestamp(b):
            return name
    return "VOR_REGIME"


def forward_stats(px: pd.Series, daily: pd.DataFrame, d0: pd.Timestamp, months: int):
    end = d0 + pd.DateOffset(months=months)
    sub = daily[(daily["date"] > d0) & (daily["date"] <= end)]
    if len(sub) < 10 or daily["date"].max() < end:
        return np.nan, np.nan, np.nan
    r = sub["ret"].values
    rf = sub["rf_daily"].values
    vol = float(np.std(r, ddof=1) * np.sqrt(252.0))
    ret = float(np.prod(1.0 + r) - 1.0)
    sh = float(np.mean(r - rf) / np.std(r, ddof=1) * np.sqrt(252.0)) if np.std(r, ddof=1) > 0 else np.nan
    return ret, vol, sh


def nonoverlap(df: pd.DataFrame, months: int) -> pd.DataFrame:
    df = df.sort_values("date")
    keep, nxt = [], None
    for i, r in df.iterrows():
        if nxt is None or r["date"] >= nxt:
            keep.append(i)
            nxt = r["date"] + pd.DateOffset(months=months)
    return df.loc[keep]


def main() -> None:
    irx = pd.read_csv(MKT / "IRX.csv", parse_dates=["Date"]).set_index("Date")["Close"].sort_index()
    monthly_rows, stat_rows, cur_rows = [], [], []

    for key, (hist, fname) in INDICES.items():
        px = pd.read_csv(MKT / fname, parse_dates=["Date"]).set_index("Date")["Close"].sort_index()
        daily = pd.DataFrame({"date": px.index, "ret": np.log(px / px.shift(1)).values})
        daily = daily.dropna().reset_index(drop=True)
        daily["rf_daily"] = irx.reindex(daily["date"]).ffill().fillna(0.0).to_numpy() / 100.0 / 252.0
        daily["ym"] = daily["date"].dt.to_period("M")
        mon = daily.sort_values("date").groupby("ym").tail(1).copy()
        mon["regime"] = mon["date"].apply(regime_of)
        mon = mon[mon["regime"].ne("VOR_REGIME")].copy()
        for i, r in mon.iterrows():
            for m in (3, 6):
                ret, vol, sh = forward_stats(px, daily, r["date"], m)
                mon.loc[i, f"fwd_{m}m_ret"] = ret
                mon.loc[i, f"fwd_{m}m_vol"] = vol
                mon.loc[i, f"fwd_{m}m_sharpe"] = sh

        for mode, label in MODELS.items():
            suffix = "" if mode == "sector" else "_4stage"
            h = pd.read_csv(RES / f"{hist}_reverse_dcf_history{suffix}.csv", parse_dates=["date"])
            h["mdate"] = h["date"].dt.to_period("M").dt.to_timestamp("M")
            mon["mdate"] = mon["date"].dt.to_period("M").dt.to_timestamp("M")
            mm = mon.merge(h[["mdate", "delta_avg_5y", "delta_avg_10y"]], on="mdate", how="left")
            x = h["delta_avg_5y"].dropna()
            sd_neg, sd_pos = x[x < 0].std(ddof=1), x[x > 0].std(ddof=1)
            mm["z5"] = np.where(mm["delta_avg_5y"] < 0, mm["delta_avg_5y"] / sd_neg,
                                mm["delta_avg_5y"] / sd_pos)
            mm["zone5"] = pd.cut(mm["z5"], [-np.inf, -1, 0, 1.5, 2.3, np.inf],
                                 labels=["Stress", "Warnung", "Gesund", "Heiß", "Überhitzt"])
            mm["index"] = key
            mm["model"] = label
            monthly_rows.append(mm)

            for m in (3, 6):
                base = mm.dropna(subset=[f"fwd_{m}m_sharpe"])
                s = nonoverlap(base, m)
                for reg, g in s.groupby("regime", sort=False):
                    sh = g[f"fwd_{m}m_sharpe"]
                    stat_rows.append({
                        "index": key, "model": label, "fwd_months": m, "regime": reg, "n": len(g),
                        "mean_sharpe": sh.mean(), "median_sharpe": sh.median(), "std_sharpe": sh.std(ddof=1),
                        "positive_pct": (sh > 0).mean() * 100,
                        "mean_ret_pct": g[f"fwd_{m}m_ret"].mean() * 100,
                        "mean_vol_pct": g[f"fwd_{m}m_vol"].mean() * 100,
                    })
            last = mm.dropna(subset=["z5"]).iloc[-1]
            cur_rows.append({"index": key, "model": label, "date": last["date"], "regime": last["regime"],
                             "z5": last["z5"], "zone5": last["zone5"], "delta5_pp": last["delta_avg_5y"] * 100})

    pd.concat(monthly_rows, ignore_index=True).to_csv(OUT_M, index=False, encoding="utf-8-sig", float_format="%.6f")
    pd.DataFrame(stat_rows).to_csv(OUT_S, index=False, encoding="utf-8-sig", float_format="%.6f")
    pd.DataFrame(cur_rows).to_csv(OUT_C, index=False, encoding="utf-8-sig", float_format="%.6f")

    s = pd.DataFrame(stat_rows)
    print("Forward-Sharpe je Makro-Regime (nicht-ueberlappend, 5J Sektor-TG):")
    print(s[s.model.eq("Sektor-TG")].round(2).to_string(index=False))
    print("\nAktuell:")
    print(pd.DataFrame(cur_rows).round(2).to_string(index=False))
    print("Wrote:", OUT_M, OUT_S, OUT_C)


if __name__ == "__main__":
    main()
