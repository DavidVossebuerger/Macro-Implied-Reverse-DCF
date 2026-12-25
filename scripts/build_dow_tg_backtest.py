#!/usr/bin/env python3
"""Backtest der Dow-Familien-Historien mit Sektor-TG und 4-Stufen-KI-TG.

Liest results/dow_family/{djia,djta,djua,djca}_reverse_dcf_history[_4stage].csv
und testet Delta Average (5J/10J) gegen realisierte Indexrendite, Volatilitaet
und maximalen Drawdown der naechsten 3/6/12 Monate.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/dow_family"
MARKET = ROOT / "data/dow_family/market"
OUT = RES / "backtest_tg_models.csv"
OUT_ZONES = RES / "backtest_tg_zones.csv"

INDICES = {
    "DJIA": ("djia", "DJI.csv"),
    "DJTA": ("djta", "DJT.csv"),
    "DJUA": ("djua", "DJU.csv"),
    "DJCA": ("djca", "DJA.csv"),
}
MODELS = {"sector": "Sektor-TG", "4stage": "4-Stufen Base"}


def zone(z: float) -> str:
    if z < -1:
        return "Stress"
    if z < 0:
        return "Warnung"
    if z < 1.5:
        return "Gesund"
    if z < 2.3:
        return "Heiß"
    return "Überhitzt"


def add_z(h: pd.DataFrame) -> pd.DataFrame:
    h = h.sort_values("date").reset_index(drop=True)
    for hz in (5, 10):
        x = h[f"delta_avg_{hz}y"].dropna()
        neg, pos = x[x < 0], x[x > 0]
        sd_neg = float(neg.std(ddof=1)) if len(neg) > 1 else np.nan
        sd_pos = float(pos.std(ddof=1)) if len(pos) > 1 else np.nan
        h[f"sd_neg_{hz}"] = sd_neg
        h[f"sd_pos_{hz}"] = sd_pos
        h[f"z_{hz}"] = np.where(h[f"delta_avg_{hz}y"] < 0,
                                h[f"delta_avg_{hz}y"] / sd_neg,
                                h[f"delta_avg_{hz}y"] / sd_pos)
        h[f"zone_{hz}"] = h[f"z_{hz}"].apply(lambda v: zone(v) if np.isfinite(v) else np.nan)
    return h


def main() -> None:
    rows, zrows = [], []
    for key, (hist, fname) in INDICES.items():
        px = pd.read_csv(MARKET / fname, parse_dates=["Date"]).set_index("Date")["Close"].sort_index()
        rets = px.pct_change()
        last = px.index[-1]

        def fwd(d0):
            d0 = px.index[px.index >= d0][0] if (px.index >= d0).any() else pd.NaT
            out = {}
            for m in (3, 6, 12):
                end = d0 + pd.DateOffset(months=m) if pd.notna(d0) else pd.NaT
                if pd.isna(end) or last < end:
                    out[m] = (np.nan, np.nan, np.nan)
                    continue
                sub = px[(px.index > d0) & (px.index <= end)]
                if len(sub) < 10:
                    out[m] = (np.nan, np.nan, np.nan)
                    continue
                r = rets.loc[sub.index].dropna()
                out[m] = (sub.iloc[-1] / px.loc[d0] - 1.0,
                          float(r.std() * np.sqrt(252.0)),
                          float((sub / sub.cummax() - 1.0).min()))
            return out

        for mode, label in MODELS.items():
            suffix = "" if mode == "sector" else "_4stage"
            path = RES / f"{hist}_reverse_dcf_history{suffix}.csv"
            h = add_z(pd.read_csv(path, parse_dates=["date"]))
            stats = h["date"].apply(fwd)
            for m in (3, 6, 12):
                h[f"fwd_{m}m_ret"] = [s[m][0] for s in stats]
                h[f"fwd_{m}m_vol"] = [s[m][1] for s in stats]
                h[f"fwd_{m}m_mdd"] = [s[m][2] for s in stats]
            for hz in (5, 10):
                for m in (3, 6, 12):
                    base = h.dropna(subset=[f"delta_avg_{hz}y", f"fwd_{m}m_ret"]).sort_values("date")
                    # Nicht-ueberlappend: naechster Start erst nach Ende des laufenden Fensters
                    keep, next_ok = [], None
                    for idx, row in base.iterrows():
                        if next_ok is None or row["date"] >= next_ok:
                            keep.append(idx)
                            next_ok = row["date"] + pd.DateOffset(months=m)
                    nonoverlap = base.loc[keep]
                    for sample, dd in (("overlapping", base), ("non_overlapping", nonoverlap)):
                        if len(dd) < 4:
                            rr = pr = rv = pv = np.nan
                        else:
                            rr, pr = spearmanr(dd[f"delta_avg_{hz}y"], dd[f"fwd_{m}m_ret"])
                            rv, pv = spearmanr(dd[f"delta_avg_{hz}y"], dd[f"fwd_{m}m_vol"])
                        rows.append({
                            "index": key, "model": label, "sample": sample, "horizon_y": hz, "fwd_months": m,
                            "n": len(dd), "rho_ret": rr, "p_ret": pr, "rho_vol": rv, "p_vol": pv,
                            "mean_ret_pct": dd[f"fwd_{m}m_ret"].mean() * 100,
                            "mean_vol_pct": dd[f"fwd_{m}m_vol"].mean() * 100,
                            "mean_mdd_pct": dd[f"fwd_{m}m_mdd"].mean() * 100,
                        })
            # Zonenstatistik 5J und 12M-Folgerendite
            dd = h.dropna(subset=["zone_5", "fwd_12m_ret"])
            for zn, g in dd.groupby("zone_5"):
                zrows.append({"index": key, "model": label, "zone": zn, "n": len(g),
                              "mean_ret_pct": g["fwd_12m_ret"].mean() * 100,
                              "median_ret_pct": g["fwd_12m_ret"].median() * 100,
                              "mean_vol_pct": g["fwd_12m_vol"].mean() * 100,
                              "mean_mdd_pct": g["fwd_12m_mdd"].mean() * 100})
            lastz = h.dropna(subset=["z_5", "z_10"]).iloc[-1]
            zrows.append({"index": key, "model": label, "zone": "AKTUELL",
                          "n": 1, "delta5_pp": lastz["delta_avg_5y"] * 100,
                          "delta10_pp": lastz["delta_avg_10y"] * 100,
                          "z5": lastz["z_5"], "z10": lastz["z_10"],
                          "zone5": lastz["zone_5"], "zone10": lastz["zone_10"],
                          "pct_rank5": float((h["delta_avg_5y"].dropna() <= lastz["delta_avg_5y"]).mean() * 100)})

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False, encoding="utf-8-sig", float_format="%.6f")
    pd.DataFrame(zrows).to_csv(OUT_ZONES, index=False, encoding="utf-8-sig", float_format="%.6f")
    print("Backtest (Spearman):")
    show = out[out["horizon_y"].eq(5)].copy()
    print(show[["index", "model", "sample", "fwd_months", "n", "rho_ret", "p_ret", "rho_vol", "p_vol"]]
          .round(3).to_string(index=False))
    print("\nZonen / aktuell:")
    print(pd.DataFrame(zrows).round(2).to_string(index=False))
    print("Wrote:", OUT, OUT_ZONES)


if __name__ == "__main__":
    main()
