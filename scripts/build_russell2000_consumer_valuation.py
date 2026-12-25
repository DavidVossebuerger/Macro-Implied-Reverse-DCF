#!/usr/bin/env python3
"""Build Russell 2000 consumer Reverse-DCF snapshot (5J/10J implied growth).

Uses the long TTM panel (Perplexity max history) and latest KEY_STATS market cap,
debt and cash. Model logic mirrors the S&P 500 hybrid model:
- FCFF/EV for positive FCFF margin
- Target-Margin FCFF/EV for non-positive FCFF margin (target = sector mean positive margin)
Discount rate proxy: beta = 1.0 (rf + ERP), Kd = rf + 1.5%, tax = 21%.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

import build_sp500_hybrid_index_reverse_dcf as hy

ROOT = Path(__file__).resolve().parent
CONS = ROOT / "russell2000_constituents.csv"
PANEL = ROOT / "data/russell2000/history_ttm_panel_long.pkl"
KSTATS = ROOT / "data/russell2000/consumer_kstats_latest.csv"
DRIVERS = ROOT / "data/russell2000/consumer_ttm_drivers.csv"
OUT = ROOT / "russell2000_consumer_valuation.csv"

RF = 0.04859
ERP = 0.05
BETA = 1.0
KD_SPREAD = 0.015
TAX = 0.21
TG = hy.TG


def solve_row(row, target_margin):
    rev = row["rev_ttm_usd_m"]
    m0 = row["fcff_margin"]
    wacc = row["wacc"]
    ev = row["ev_usd_m"]
    if not (np.isfinite(rev) and rev > 0 and np.isfinite(ev) and ev > 0 and np.isfinite(wacc) and wacc > TG):
        return np.nan, np.nan, "", "", np.nan
    if np.isfinite(m0) and m0 > 0:
        base = rev * m0
        def f5(x, h=5):
            return base * hy.pv_factor(x, wacc, h, TG) - ev
        g5, s5 = hy.robust_solve(f5, -0.5, 1.0)
        g10, s10 = hy.robust_solve(lambda x: f5(x, 10), -0.5, 1.0)
        model = "FCF/EV (CFO-CapEx)"
        note = f"FCFF-Marge {m0:.2%}, WACC {wacc:.2%}"
    else:
        mt = target_margin
        if not (np.isfinite(mt) and mt > 0):
            return np.nan, np.nan, "", "", np.nan
        def f5(x, h=5):
            return hy.target_margin_pv(x, rev, m0 if np.isfinite(m0) else 0.0, mt, wacc, h, TG) - ev
        g5, s5 = hy.robust_solve(f5, -0.5, 1.0)
        g10, s10 = hy.robust_solve(lambda x: f5(x, 10), -0.5, 1.0)
        model = "Target-Margin FCF/EV (CFO-CapEx)"
        note = f"FCFF-Marge {m0:.2%} -> Zielmarge {mt:.2%}, WACC {wacc:.2%}"
    return float(g5), float(g10), s5, s10, model, note


def main():
    cons = pd.read_csv(CONS)
    cons = cons[cons["sector"].isin(["Consumer Discretionary", "Consumer Staples"])].copy()
    ks = pd.read_csv(KSTATS)
    panel = pd.read_pickle(PANEL).copy()
    panel["fiscal_date"] = pd.to_datetime(panel["fiscal_date"])
    panel = panel[panel["rev_ttm_usd_m"].notna() & (panel["rev_ttm_usd_m"] > 0)]
    latest = panel.sort_values(["ticker", "fiscal_date"]).groupby("ticker", as_index=False).tail(1)
    df = cons.merge(ks.drop(columns=["name", "sector", "weight_pct"], errors="ignore"), on="ticker", how="left", suffixes=("", "_ks"))
    drv = pd.read_csv(DRIVERS)
    drv["fcff_margin_latest_ttm"] = pd.to_numeric(drv["fcf_cfo_margin_last"], errors="coerce").clip(-0.5, 0.5)
    df = df.merge(latest[["ticker", "fiscal_date", "rev_ttm_usd_m", "fcff_margin", "fcfe_margin", "net_debt_usd_m", "payout_avg_usd_m"]],
                  on="ticker", how="left")
    df = df.merge(drv[["ticker", "fcff_margin_latest_ttm", "fcf_cfo_margin_last", "fcf_cfo_margin_recent_mean", "fcff_margin_last", "ttm_windows"]],
                  on="ticker", how="left")
    df["fcff_margin_panel_avg"] = df["fcff_margin"]
    df["fcff_margin"] = df["fcff_margin_latest_ttm"].where(df["fcff_margin_latest_ttm"].notna(), df["fcff_margin_panel_avg"])
    df["latest_fiscal_date"] = df["fiscal_date"].dt.date.astype(str)
    # valuation inputs
    df["market_cap_usd_m"] = pd.to_numeric(df["market_cap_usd_m"], errors="coerce")
    df["debt_usd_m"] = pd.to_numeric(df["debt_usd_m"], errors="coerce")
    df["cash_usd_m"] = pd.to_numeric(df["cash_usd_m"], errors="coerce")
    df["net_debt_calc"] = df["debt_usd_m"] - df["cash_usd_m"]
    df["net_debt_usd_m"] = np.where(np.isfinite(df["net_debt_calc"]), df["net_debt_calc"], df["net_debt_usd_m"])
    df["ev_usd_m"] = df["market_cap_usd_m"] + df["net_debt_usd_m"]
    df["ke"] = RF + BETA * ERP
    df["kd"] = RF + KD_SPREAD
    d = df["debt_usd_m"].where(df["debt_usd_m"].notna(), np.maximum(df["net_debt_usd_m"], 0.0))
    d = np.maximum(d, 0.0)
    df["_d"] = d
    total_cap = df["market_cap_usd_m"] + df["_d"]
    df["e_weight"] = np.where(total_cap > 0, df["market_cap_usd_m"] / total_cap, np.nan)
    df["d_weight"] = np.where(total_cap > 0, df["_d"] / total_cap, np.nan)
    df["wacc"] = df["e_weight"] * df["ke"] + df["d_weight"] * df["kd"] * (1.0 - TAX)
    # target margins by sector (positive FCFF margins)
    pos = df[df["fcff_margin"] > 0]
    tm_mean = pos.groupby("sector")["fcff_margin"].mean()
    overall = float(pos["fcff_margin"].mean()) if len(pos) else np.nan
    df["target_margin"] = df["sector"].map(tm_mean).fillna(overall)

    out_rows = []
    for r in df.itertuples(index=False):
        row = r._asdict()
        mt = row["target_margin"]
        res = solve_row(row, mt)
        if len(res) == 6:
            g5, g10, s5, s10, model, note = res
        else:
            g5, g10, s5, s10, model, note = np.nan, np.nan, "", "", "", ""
        row.update({"implied_5y": g5, "implied_10y": g10, "solve_status_5y": s5,
                    "solve_status_10y": s10, "model": model, "model_note": note})
        out_rows.append(row)
    out = pd.DataFrame(out_rows)
    out["status"] = np.where(out["implied_5y"].notna() & out["implied_10y"].notna(), "OK", "NO_SOLUTION")
    out.to_csv(OUT, index=False)
    print("Wrote", OUT, out.shape)
    print("status", out["status"].value_counts().to_dict())
    print("solved weight", round(out.loc[out.status == "OK", "weight_pct"].sum(), 2), "of", round(out["weight_pct"].sum(), 2))
    print("models", out.loc[out.status == "OK", "model"].value_counts().to_dict())
    print("solve status 10y", out["solve_status_10y"].value_counts().to_dict())
    print("missing mcap", int(out["market_cap_usd_m"].isna().sum()), "missing rev", int(out["rev_ttm_usd_m"].isna().sum()),
          "missing fcff", int(out["fcff_margin"].isna().sum()))
    print("implied 5y quantiles", out.loc[out.status == "OK", "implied_5y"].quantile([.05, .25, .5, .75, .95]).round(3).to_dict())
    print("implied 10y quantiles", out.loc[out.status == "OK", "implied_10y"].quantile([.05, .25, .5, .75, .95]).round(3).to_dict())
    print(out.loc[out.status != "OK", ["ticker", "sector", "weight_pct", "rev_ttm_usd_m", "fcff_margin", "market_cap_usd_m", "ev_usd_m", "wacc"]].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
