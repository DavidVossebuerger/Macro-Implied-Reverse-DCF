#!/usr/bin/env python3
"""Zeitvariabler risikofreier Zins (rf) in den Reverse-DCF-Historien.

Bisher halten die Historie-Modelle Ke/WACC konstant auf dem heutigen Stand
(rf = 4,859 % für USD, lokale rf je Berichtswährung im MSCI-Modell). Diese
Variante verschiebt Ke und WACC je Monat/Quartal um Delta_rf(t) der lokalen
10Y-Staatsanleiherendite (Monatsende) und rechnet die Implied-Growth-Historien
für Dow Jones, S&P 500 und MSCI World neu.

Datenquelle rf:
  - US 10Y täglich: Macrodata-Dashboard (data/markets/bond__us-10y.json, ^TNX)
    + data/market/TNX.csv für die letzten Dezember-Tage
  - lokale 10Y: TradingEconomics über die Macrodata-Pipeline
    (data/series/<country>__government-bond-yield.json)
  - Fallback: data/macro/rf_10y_monthly.csv (im Projekt gespeicherte Monatstabelle)

Anker: Delta_rf(t) = Rendite(t) - Rendite(letzter Monat). Damit entspricht der
letzte Monat exakt der Baseline; alle Unterschiede sind reine Zeitvariation.
Vor dem ersten verfügbaren lokalen Renditepunkt (v. a. 2010–2016 bei Ex-US)
wird der früheste verfügbare Wert fortgeschrieben.

Outputs unter results/time_varying_rf/ und Report docs/time_varying_rf_history.md.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import build_sp500_hybrid_index_history as sph  # noqa: E402
import build_dow_hybrid_history as dh  # noqa: E402
import build_msci_world_geo_history as mh  # noqa: E402
from build_sp500_hybrid_index_reverse_dcf import robust_solve, target_margin_pv, pv_factor, TG  # noqa: E402

MACRODATA = Path("/home/davidv/Dokumente/Infrastruktur/Macrodata-Dashbord")
OUT = ROOT / "results/time_varying_rf"
RF_CSV = ROOT / "data/macro/rf_10y_monthly.csv"
REPORT = ROOT / "docs/time_varying_rf_history.md"

CCY_TE = {
    "EUR": "germany/government-bond-yield",
    "JPY": "japan/government-bond-yield",
    "GBP": "united-kingdom/government-bond-yield",
    "CAD": "canada/government-bond-yield",
    "CHF": "switzerland/government-bond-yield",
    "AUD": "australia/government-bond-yield",
    "HKD": "hong-kong/government-bond-yield",
    "SEK": "sweden/government-bond-yield",
    "DKK": "denmark/government-bond-yield",
    "NOK": "norway/government-bond-yield",
    "SGD": "singapore/government-bond-yield",
    "NZD": "new-zealand/government-bond-yield",
    "ILS": "israel/government-bond-yield",
    "CNY": "china/government-bond-yield",
}
MONTHS = pd.period_range("2009-01", "2026-12", freq="M")


def _monthly_last(points: list[list[float]], name: str) -> pd.Series:
    """Punkte [ms, value] -> Monatswerte (letzter verfügbarer Wert je Monat)."""
    if not points:
        return pd.Series(dtype=float, name=name)
    df = pd.DataFrame(points, columns=["ts", "value"])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.tz_convert(None)
    df = df.dropna(subset=["value"]).sort_values("ts")
    df["month"] = df["ts"].dt.to_period("M")
    s = df.groupby("month")["value"].last()
    return s


def build_rf_table() -> pd.DataFrame:
    """Baut die Monatstabelle der 10Y-Renditen und Delta_rf je Währung."""
    if MACRODATA.exists():
        parts = {}
        # US: Macrodata (^TNX) + Projekt-TNX.csv (letzte Dezember-Tage)
        us_pts = json.loads((MACRODATA / "data/markets/bond__us-10y.json").read_text())["points"]
        us = _monthly_last(us_pts, "USD")
        tnx_path = ROOT / "data/market/TNX.csv"
        if tnx_path.exists():
            t = pd.read_csv(tnx_path, parse_dates=["Date"])
            t["month"] = t["Date"].dt.to_period("M")
            t_month = t.groupby("month")["Close"].last()
            # Projekt-Tage haben Vorrang, wo vorhanden (v. a. Dezember 2026)
            us = t_month.combine_first(us)
        parts["USD"] = us
        for ccy, key in CCY_TE.items():
            p = MACRODATA / "data/series" / (key.replace("/", "__") + ".json")
            if p.exists():
                try:
                    pts = json.loads(p.read_text())["points"]
                    parts[ccy] = _monthly_last(pts, ccy)
                except Exception as exc:  # noqa: BLE001
                    print(f"WARN rf {ccy}: {exc}")
            else:
                print(f"WARN rf {ccy}: {p} fehlt")
        yields = pd.DataFrame({c: s.reindex(MONTHS) for c, s in parts.items()})
        # Führende Lücken: frühester verfügbarer Wert (fortgeschrieben)
        yields = yields.ffill().bfill()
        yields.index.name = "month"
        yields = yields.reset_index()
        yields["month"] = yields["month"].astype(str)
        delta = pd.DataFrame({"month": yields["month"]})
        for c in [col for col in yields.columns if col != "month"]:
            delta[f"delta_{c}"] = yields[c] - yields[c].iloc[-1]
        out = yields.merge(delta, on="month")
        RF_CSV.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(RF_CSV, index=False, float_format="%.4f")
        return out
    if RF_CSV.exists():
        return pd.read_csv(RF_CSV)
    raise SystemExit("Weder Macrodata-Pfad noch data/macro/rf_10y_monthly.csv vorhanden")


def rf_delta_map(rf_tab: pd.DataFrame) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for c in rf_tab.columns:
        if c.startswith("delta_"):
            ccy = c[len("delta_"):]
            out[ccy] = dict(zip(rf_tab["month"].astype(str), rf_tab[c].astype(float)))
    return out


def _zone_labels(x: pd.Series):
    valid = x.dropna()
    sd_neg = float(valid[valid < 0].std(ddof=1)) if (valid < 0).sum() > 1 else np.nan
    sd_pos = float(valid[valid > 0].std(ddof=1)) if (valid > 0).sum() > 1 else np.nan
    z = np.where(x < 0, x / sd_neg, x / sd_pos)
    z = pd.Series(z, index=x.index).where(x.notna())
    labels = np.full(len(x), "", dtype=object)
    for i, (xi, zi) in enumerate(zip(x, z)):
        if not np.isfinite(xi):
            continue
        if zi < -1:
            labels[i] = "Stress"
        elif zi < 0:
            labels[i] = "Warnung"
        elif zi < 1.5:
            labels[i] = "Gesund"
        elif zi < 2.3:
            labels[i] = "Heiß"
        else:
            labels[i] = "Überhitzt"
    return pd.Series(labels, index=x.index), z


def run_sp500(rf_us: dict[str, float]) -> pd.DataFrame:
    comp = pd.read_csv(ROOT / "results/sp500/sp500_hybrid_index_company.csv")
    w = pd.read_csv(ROOT / "data/market/sp500_weights.csv")
    comp = comp.merge(w[["symbol", "price_usd"]], left_on="ticker", right_on="symbol", how="left")
    comp["shares_m"] = comp["market_cap_usd_m"] / comp["price_usd"]
    comp["index_shares"] = comp["weight_pct"] / comp["price_usd"]
    meta = comp[["ticker", "company", "sector", "weight_pct", "ke", "wacc", "shares_m", "index_shares"]].copy()

    with open(ROOT / "data/sp500/history_ttm_panel.pkl", "rb") as fh:
        panel = pickle.load(fh)
    sph.OHLC_DIR = ROOT / "data/sp500/yfinance_ohlc"
    px = sph.load_prices(comp["ticker"].tolist())
    sp = pd.read_csv(ROOT / "data/market/SP500.csv", parse_dates=["Date"]).set_index("Date")["Close"].sort_index()
    ohlc_dates = pd.read_csv(sph.OHLC_DIR / "AAPL.csv", parse_dates=["Date"])["Date"]
    cal = pd.DatetimeIndex(sorted(set(sp.index) | set(ohlc_dates)))
    month_ends = pd.Series(cal, index=cal).groupby([cal.year, cal.month]).max().values
    month_ends = pd.DatetimeIndex(sorted(set(pd.to_datetime(month_ends)) | {ohlc_dates.max()}))
    grid = [d for d in month_ends if d >= pd.Timestamp("2022-06-30")]

    rows = []
    for d in grid:
        avail = panel[panel["avail_date"] <= d]
        if avail.empty:
            continue
        cs = avail.sort_values("avail_date").groupby("ticker", as_index=False).tail(1)
        cs = cs.merge(meta, on="ticker", how="left")
        pdate = d if d in px.index else px.index[px.index <= d].max()
        if pd.isna(pdate):
            continue
        prices = px.loc[pdate]
        cs["price"] = cs["ticker"].map(prices)
        cs = cs[cs["price"].notna() & (cs["price"] > 0)].copy()
        if cs.empty:
            continue
        cs["mcap_usd_m"] = cs["price"] * cs["shares_m"]
        cs["ev_usd_m"] = cs["mcap_usd_m"] + cs["net_debt_usd_m"]
        cs["w_mcap"] = cs["price"] * cs["index_shares"]
        isfin = cs["sector"].eq("Financials")
        has_fcff = cs["fcff_margin"].gt(0) & cs["rev_ttm_usd_m"].gt(0)
        has_fcfe = cs["fcfe_margin"].gt(0) & cs["rev_ttm_usd_m"].gt(0)
        cs["model"] = np.select(
            [~isfin & has_fcff, ~isfin & ~has_fcff, isfin & has_fcfe],
            ["FCFF/EV (bestehend)", "Target-Margin FCFF/EV", "FCFE/Ke (Financials)"],
            default="Shareholder Yield/DDM (Financials)",
        )
        pos = cs[cs["fcff_margin"] > 0]
        tm = pos.groupby("sector")["fcff_margin"].mean().to_dict()
        overall = float(pos["fcff_margin"].mean()) if len(pos) else 0.0
        cs["target_margin"] = cs["sector"].map(tm).fillna(overall)
        shift = float(rf_us.get(d.strftime("%Y-%m"), 0.0)) / 100.0

        g5 = np.full(len(cs), np.nan)
        g10 = np.full(len(cs), np.nan)
        for k, r in enumerate(cs.itertuples(index=False)):
            try:
                if r.model == "FCFF/EV (bestehend)":
                    base, target, rate = r.rev_ttm_usd_m * r.fcff_margin, r.ev_usd_m, r.wacc + shift
                    if not (np.isfinite(base) and base > 0 and np.isfinite(rate) and rate > TG):
                        continue
                    for h in (5, 10):
                        g, st = robust_solve(lambda x, h=h, base=base, target=target, rate=rate:
                                             base * pv_factor(x, rate, h, TG) - target)
                        if st.startswith("OK"):
                            if h == 5:
                                g5[k] = g
                            else:
                                g10[k] = g
                elif r.model == "Target-Margin FCFF/EV":
                    rev, m0, mt, rate = r.rev_ttm_usd_m, r.fcff_margin, r.target_margin, r.wacc + shift
                    if not (np.isfinite(rev) and rev > 0 and np.isfinite(mt) and np.isfinite(rate) and rate > TG):
                        continue
                    for h in (5, 10):
                        g, st = robust_solve(lambda x, h=h, rev=rev, m0=m0, mt=mt, rate=rate:
                                             target_margin_pv(x, rev, m0, mt, rate, h, TG) - r.ev_usd_m)
                        if st.startswith("OK"):
                            if h == 5:
                                g5[k] = g
                            else:
                                g10[k] = g
                elif r.model == "FCFE/Ke (Financials)":
                    base, target, rate = r.rev_ttm_usd_m * r.fcfe_margin, r.mcap_usd_m, r.ke + shift
                    if not (np.isfinite(base) and base > 0 and np.isfinite(rate) and rate > TG):
                        continue
                    for h in (5, 10):
                        g, st = robust_solve(lambda x, h=h, base=base, target=target, rate=rate:
                                             base * pv_factor(x, rate, h, TG) - target)
                        if st.startswith("OK"):
                            if h == 5:
                                g5[k] = g
                            else:
                                g10[k] = g
                else:
                    base, target, rate = r.payout_avg_usd_m, r.mcap_usd_m, r.ke + shift
                    if not (np.isfinite(base) and base > 0 and np.isfinite(rate) and rate > TG):
                        continue
                    for h in (5, 10):
                        g, st = robust_solve(lambda x, h=h, base=base, target=target, rate=rate:
                                             base * pv_factor(x, rate, h, TG) - target)
                        if st.startswith("OK"):
                            if h == 5:
                                g5[k] = g
                            else:
                                g10[k] = g
            except Exception:
                continue
        cs["g5"], cs["g10"] = g5, g10
        solved = cs[cs["g5"].notna() & cs["g10"].notna()].copy()
        if solved.empty:
            continue
        solved["w"] = solved["w_mcap"] / solved["w_mcap"].sum()
        rows.append({
            "date": d,
            "n_solved": len(solved),
            "weight_coverage_pct": float(solved["weight_pct"].sum()),
            "wavg_5y": float((solved["w"] * solved["g5"]).sum()),
            "wavg_10y": float((solved["w"] * solved["g10"]).sum()),
        })
    return pd.DataFrame(rows)


def run_dow(rf_us: dict[str, float]) -> pd.DataFrame:
    meta = pd.read_csv(ROOT / "results/dow/dow_reverse_dcf_latest_company.csv")
    meta["wacc"] = meta["wacc"].fillna(meta["ke"])
    meta = meta[["ticker", "name", "sector", "price_usd", "shares_m", "ke", "wacc"]].copy()
    with open(ROOT / "data/dow/history_ttm_panel.pkl", "rb") as fh:
        panel = pickle.load(fh)
    dh.OHLC_DIR = ROOT / "data/dow/yfinance_ohlc"
    dh.SPLITS_FILE = ROOT / "data/dow/splits.csv"
    px = dh.load_prices(meta["ticker"].tolist())
    px_weight = dh.actual_price_matrix(px)
    dji = pd.read_csv(ROOT / "data/market/DJI.csv", parse_dates=["Date"]).set_index("Date")["Close"].sort_index()
    cal = pd.DatetimeIndex(sorted(set(dji.index) | set(px.index)))
    month_ends = pd.Series(cal, index=cal).groupby([cal.year, cal.month]).max().values
    month_ends = pd.DatetimeIndex(sorted(set(pd.to_datetime(month_ends)) | {px.index.max()}))
    grid = [d for d in month_ends if d >= pd.Timestamp("2009-01-31")]

    rows = []
    for d in grid:
        avail = panel[panel["avail_date"] <= d]
        if avail.empty:
            continue
        pdate = px.index[px.index <= d].max()
        if pd.isna(pdate):
            continue
        universe = meta.copy()
        universe["price"] = universe["ticker"].map(px.loc[pdate])
        universe["price_weight_units"] = universe["ticker"].map(px_weight.loc[pdate])
        universe = universe[universe["price"].notna() & (universe["price"] > 0)
                            & universe["price_weight_units"].notna()].copy()
        if universe.empty:
            continue
        universe["w_dow_all"] = universe["price_weight_units"] / universe["price_weight_units"].sum()
        latest_fund = avail.sort_values("avail_date").groupby("ticker", as_index=False).tail(1)
        cs = universe.merge(latest_fund, on="ticker", how="inner")
        if cs.empty:
            continue
        cs["mcap_usd_m"] = cs["price"] * cs["shares_m"]
        cs["ev_usd_m"] = cs["mcap_usd_m"] + cs["net_debt_usd_m"]
        isfin = cs["sector"].eq("Financials")
        has_fcff = cs["fcff_margin"].ge(0.02) & cs["rev_ttm_usd_m"].gt(0)
        has_fcfe = cs["fcfe_margin"].gt(0) & cs["rev_ttm_usd_m"].gt(0)
        cs["model"] = np.select(
            [~isfin & has_fcff, ~isfin & ~has_fcff, isfin & has_fcfe],
            ["FCFF/EV (bestehend)", "Target-Margin FCFF/EV", "FCFE/Ke (Financials)"],
            default="Shareholder Yield/DDM (Financials)",
        )
        stable = cs[~isfin & cs["fcff_margin"].ge(0.02)]
        tm = stable.groupby("sector")["fcff_margin"].mean().to_dict()
        overall = float(stable["fcff_margin"].mean()) if len(stable) else 0.10
        cs["target_margin"] = cs["sector"].map(tm).fillna(overall)
        shift = float(rf_us.get(d.strftime("%Y-%m"), 0.0)) / 100.0

        g5 = np.full(len(cs), np.nan)
        g10 = np.full(len(cs), np.nan)
        for k, r in enumerate(cs.itertuples(index=False)):
            try:
                if r.model == "FCFF/EV (bestehend)":
                    base, target, rate = r.rev_ttm_usd_m * r.fcff_margin, r.ev_usd_m, r.wacc + shift
                    if not (np.isfinite(base) and base > 0 and np.isfinite(rate) and rate > TG):
                        continue
                    for h in (5, 10):
                        g, st = robust_solve(lambda x, h=h, base=base, target=target, rate=rate:
                                             base * pv_factor(x, rate, h, TG) - target)
                        if st.startswith("OK"):
                            if h == 5:
                                g5[k] = g
                            else:
                                g10[k] = g
                elif r.model == "Target-Margin FCFF/EV":
                    rev, m0, mt, rate = r.rev_ttm_usd_m, r.fcff_margin, r.target_margin, r.wacc + shift
                    if not (np.isfinite(rev) and rev > 0 and np.isfinite(mt) and np.isfinite(rate) and rate > TG):
                        continue
                    for h in (5, 10):
                        g, st = robust_solve(lambda x, h=h, rev=rev, m0=m0, mt=mt, rate=rate:
                                             target_margin_pv(x, rev, m0, mt, rate, h, TG) - r.ev_usd_m)
                        if st.startswith("OK"):
                            if h == 5:
                                g5[k] = g
                            else:
                                g10[k] = g
                elif r.model == "FCFE/Ke (Financials)":
                    base, target, rate = r.rev_ttm_usd_m * r.fcfe_margin, r.mcap_usd_m, r.ke + shift
                    if not (np.isfinite(base) and base > 0 and np.isfinite(rate) and rate > TG):
                        continue
                    for h in (5, 10):
                        g, st = robust_solve(lambda x, h=h, base=base, target=target, rate=rate:
                                             base * pv_factor(x, rate, h, TG) - target)
                        if st.startswith("OK"):
                            if h == 5:
                                g5[k] = g
                            else:
                                g10[k] = g
                else:
                    base, target, rate = r.payout_avg_usd_m, r.mcap_usd_m, r.ke + shift
                    if not (np.isfinite(base) and base > 0 and np.isfinite(rate) and rate > TG):
                        continue
                    for h in (5, 10):
                        g, st = robust_solve(lambda x, h=h, base=base, target=target, rate=rate:
                                             base * pv_factor(x, rate, h, TG) - target)
                        if st.startswith("OK"):
                            if h == 5:
                                g5[k] = g
                            else:
                                g10[k] = g
            except Exception:
                continue
        cs["g5"], cs["g10"] = g5, g10
        solved = cs[cs["g5"].notna() & cs["g10"].notna()].copy()
        if solved.empty:
            continue
        solved["w"] = solved["w_dow_all"] / solved["w_dow_all"].sum()
        rows.append({
            "date": d,
            "n_solved": len(solved),
            "weight_coverage_pct": float(solved["w_dow_all"].sum() * 100.0),
            "wavg_5y": float((solved["w"] * solved["g5"]).sum()),
            "wavg_10y": float((solved["w"] * solved["g10"]).sum()),
        })
    return pd.DataFrame(rows)


def summarize_pair(ds: str, grp: str, h: int, base: pd.DataFrame, var: pd.DataFrame,
                   base_col: str = "wavg", var_col: str = "wavg") -> dict:
    """base/var: Spalten date, value."""
    m = base.merge(var, on="date", how="inner", suffixes=("_base", "_rf"))
    m = m[m[f"{base_col}_base"].notna() & m[f"{var_col}_rf"].notna()].sort_values("date")
    if m.empty:
        return {"dataset": ds, "group": grp, "horizon_y": h, "n_months": 0}
    d = (m[f"{var_col}_rf"] - m[f"{base_col}_base"]) * 100.0
    return {
        "dataset": ds, "group": grp, "horizon_y": h, "n_months": int(len(m)),
        "start": m["date"].min().strftime("%Y-%m-%d"), "end": m["date"].max().strftime("%Y-%m-%d"),
        "current_base_pct": round(float(m[f"{base_col}_base"].iloc[-1]) * 100, 3),
        "current_rf_pct": round(float(m[f"{var_col}_rf"].iloc[-1]) * 100, 3),
        "current_diff_pp": round(float(d.iloc[-1]), 3),
        "mean_diff_pp": round(float(d.mean()), 3),
        "mean_abs_diff_pp": round(float(d.abs().mean()), 3),
        "max_abs_diff_pp": round(float(d.abs().max()), 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--skip-msci", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    rf_tab = build_rf_table()
    deltas = rf_delta_map(rf_tab)
    rf_us = deltas["USD"]
    print("rf-Tabelle:", rf_tab.shape, "Monate", rf_tab["month"].iloc[0], "-", rf_tab["month"].iloc[-1])
    for c in ["USD", "EUR", "JPY", "GBP", "CHF"]:
        if c in deltas:
            s = pd.Series(deltas[c])
            print(f"  {c}: Δrf min {s.min():+.2f} pp, max {s.max():+.2f} pp, letzter Monat {s.iloc[-1]:+.3f} pp")

    # ---------------- S&P 500 ----------------
    sp_var = run_sp500(rf_us)
    sp_var.to_csv(OUT / "sp500_history_rf.csv", index=False)
    sp_base = pd.read_csv(ROOT / "results/sp500/sp500_hybrid_index_history.csv", parse_dates=["date"])
    sp_compare = summarize_pair("sp500", "SPX", 5, sp_base[["date", "wavg_5y"]].rename(columns={"wavg_5y": "wavg"}),
                                sp_var[["date", "wavg_5y"]].rename(columns={"wavg_5y": "wavg"}))
    sp_compare10 = summarize_pair("sp500", "SPX", 10, sp_base[["date", "wavg_10y"]].rename(columns={"wavg_10y": "wavg"}),
                                  sp_var[["date", "wavg_10y"]].rename(columns={"wavg_10y": "wavg"}))

    # ---------------- Dow Jones ----------------
    dow_var = run_dow(rf_us)
    dow_var.to_csv(OUT / "dow_history_rf.csv", index=False)
    dow_base = pd.read_csv(ROOT / "results/dow/dow_reverse_dcf_history.csv", parse_dates=["date"])
    dow_compare = summarize_pair("dow", "DJIA", 5, dow_base[["date", "wavg_5y"]].rename(columns={"wavg_5y": "wavg"}),
                                 dow_var[["date", "wavg_5y"]].rename(columns={"wavg_5y": "wavg"}))
    dow_compare10 = summarize_pair("dow", "DJIA", 10, dow_base[["date", "wavg_10y"]].rename(columns={"wavg_10y": "wavg"}),
                                   dow_var[["date", "wavg_10y"]].rename(columns={"wavg_10y": "wavg"}))

    summary_rows = [sp_compare, sp_compare10, dow_compare, dow_compare10]

    # ---------------- MSCI World ----------------
    msci_ok = False
    if not args.skip_msci:
        meta = pd.read_csv(mh.GEO_COMPANY)
        meta["idx"] = np.arange(len(meta))
        tm_parsed = meta["model_note"].fillna("").astype(str).str.extract(r"Zielmarge\s+([0-9.,]+)\s*%")[0]
        tm_parsed = tm_parsed.str.replace(",", ".", regex=False).astype(float) / 100.0
        meta["target_margin_hist"] = pd.to_numeric(meta["target_margin"], errors="coerce")
        meta["target_margin_hist"] = meta["target_margin_hist"].where(meta["target_margin_hist"].notna(), tm_parsed)
        mh.RF_DELTA = {ccy: {m: v / 100.0 for m, v in dmap.items()} for ccy, dmap in deltas.items()}
        qpanel = mh.build_quarterly_panel(meta, args.workers)
        qpanel.to_csv(OUT / "msci_world_history_company_quarterly_rf.csv", index=False)
        monthly_rf, current_rf, thresholds_rf = mh.build_history(meta, qpanel, mh.START_DATE, mh.FINAL_DATE)
        monthly_rf.to_csv(OUT / "msci_world_geo_delta_history_monthly_rf.csv", index=False)
        current_rf.to_csv(OUT / "msci_world_geo_delta_zscore_current_rf.csv", index=False)
        thresholds_rf.to_csv(OUT / "msci_world_geo_delta_zscore_thresholds_rf.csv", index=False)
        msci_ok = True

        msci_base = pd.read_csv(ROOT / "results/msci_world/msci_world_geo_delta_history_monthly.csv", parse_dates=["date"])
        m = msci_base.merge(monthly_rf, on=["date", "group", "horizon_y"], how="inner", suffixes=("_base", "_rf"))
        for (sg, hh), g in m.groupby(["group", "horizon_y"]):
            g = g.sort_values("date")
            ok = g["delta_pp_base"].notna() & g["delta_pp_rf"].notna()
            d = (g.loc[ok, "delta_pp_rf"] - g.loc[ok, "delta_pp_base"])
            da = (g.loc[ok, "delta_avg_pp_rf"] - g.loc[ok, "delta_avg_pp_base"])
            zone_changes = float((g.loc[ok, "z_zone_rf"] != g.loc[ok, "z_zone_base"]).mean() * 100)
            summary_rows.append({
                "dataset": "msci_world", "group": sg, "horizon_y": int(hh), "n_months": int(ok.sum()),
                "start": g.loc[ok, "date"].min().strftime("%Y-%m-%d"), "end": g.loc[ok, "date"].max().strftime("%Y-%m-%d"),
                "current_base_pct": round(float(g.loc[ok, "wavg_implied_pct_base"].iloc[-1]), 3),
                "current_rf_pct": round(float(g.loc[ok, "wavg_implied_pct_rf"].iloc[-1]), 3),
                "current_diff_pp": round(float(g.loc[ok, "delta_pp_rf"].iloc[-1] - g.loc[ok, "delta_pp_base"].iloc[-1]), 3),
                "mean_diff_pp": round(float(d.mean()), 3),
                "mean_abs_diff_pp": round(float(d.abs().mean()), 3),
                "max_abs_diff_pp": round(float(d.abs().max()), 3),
                "current_delta_avg_base_pp": round(float(g.loc[ok, "delta_avg_pp_base"].iloc[-1]), 3),
                "current_delta_avg_rf_pp": round(float(g.loc[ok, "delta_avg_pp_rf"].iloc[-1]), 3),
                "current_delta_avg_diff_pp": round(float(da.iloc[-1]), 3),
                "zone_changes_pct": round(zone_changes, 1),
                "current_zone_base": str(g.loc[ok, "z_zone_base"].iloc[-1]),
                "current_zone_rf": str(g.loc[ok, "z_zone_rf"].iloc[-1]),
            })
        m.to_csv(OUT / "msci_world_history_compare.csv", index=False)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "impact_summary.csv", index=False)

    # Delta-Average inkl. Zonen für Dow/S&P (Healthy-Zone-Logik)
    for name, var_df, base_df, cov_col in [
        ("sp500", sp_var, sp_base, "weight_coverage_pct"),
        ("dow", dow_var, dow_base, "weight_coverage_pct"),
    ]:
        out_parts = []
        for label, df in (("base", base_df), ("rf", var_df)):
            d = df.copy()
            if cov_col in d.columns:
                d = d[d[cov_col] >= 60.0].reset_index(drop=True)
            for h in (5, 10):
                w = d[f"wavg_{h}y"]
                d[f"ma12_{h}y"] = w.rolling(12, min_periods=6).mean()
                d[f"delta_avg_{h}y"] = w - d[f"ma12_{h}y"]
            out_parts.append((label, d))
        b, r = out_parts[0][1], out_parts[1][1]
        for h in (5, 10):
            for label, df in (("base", b), ("rf", r)):
                z, zval = _zone_labels(df[f"delta_avg_{h}y"] * 100.0)
                df[f"zone_{h}y_{label}"] = z.values
                df[f"z_{h}y_{label}"] = zval.values
        mm = b.merge(r, on="date", suffixes=("_base", "_rf"))
        rows = []
        for h in (5, 10):
            v = mm[["date", f"delta_avg_{h}y_base", f"delta_avg_{h}y_rf", f"zone_{h}y_base", f"zone_{h}y_rf"]].dropna(subset=[f"delta_avg_{h}y_base", f"delta_avg_{h}y_rf"])
            rows.append({
                "series": name, "horizon_y": h, "n_months": len(v),
                "current_date": v["date"].iloc[-1].strftime("%Y-%m-%d"),
                "delta_avg_base_pp": round(float(v[f"delta_avg_{h}y_base"].iloc[-1] * 100), 3),
                "delta_avg_rf_pp": round(float(v[f"delta_avg_{h}y_rf"].iloc[-1] * 100), 3),
                "delta_avg_diff_pp": round(float((v[f"delta_avg_{h}y_rf"].iloc[-1] - v[f"delta_avg_{h}y_base"].iloc[-1]) * 100), 3),
                "mean_abs_delta_avg_diff_pp": round(float((v[f"delta_avg_{h}y_rf"] - v[f"delta_avg_{h}y_base"]).abs().mean() * 100), 3),
                "max_abs_delta_avg_diff_pp": round(float((v[f"delta_avg_{h}y_rf"] - v[f"delta_avg_{h}y_base"]).abs().max() * 100), 3),
                "zone_changes_pct": round(float((v[f"zone_{h}y_rf"] != v[f"zone_{h}y_base"]).mean() * 100), 1),
                "current_zone_base": str(v[f"zone_{h}y_base"].iloc[-1]),
                "current_zone_rf": str(v[f"zone_{h}y_rf"].iloc[-1]),
            })
        pd.DataFrame(rows).to_csv(OUT / f"{name}_delta_avg_compare.csv", index=False)

    print(summary.to_string(index=False))
    report = {
        "method": "Ke/WACC shifted by local 10Y yield delta vs final month; anchor final month = baseline",
        "rf_table": str(RF_CSV.relative_to(ROOT)),
        "rf_sources": {
            "USD": "Macrodata bond__us-10y (^TNX) + data/market/TNX.csv",
            "other": "TradingEconomics government-bond-yield via Macrodata pipeline",
        },
        "msci_done": msci_ok,
        "summary": summary.where(pd.notna(summary), None).to_dict(orient="records"),
    }
    (OUT / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
