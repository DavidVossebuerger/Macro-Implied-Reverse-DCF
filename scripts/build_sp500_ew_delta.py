#!/usr/bin/env python3
"""S&P 500: Equal-Weight Delta-Analyse mit Standardabweichungen, z-Scores,
Signifikanztests und Backtest.

Die bestehende SPX-Historie (`sp500_hybrid_index_history.csv`) ist
marktkapitalisierungsgewichtet und speichert nur Index-Aggregate. Dieses Skript
rechnet dieselbe Hybrid-Reverse-DCF-Historie (2022-11 bis 2026-12, 50 Monate,
monatlicher 45-Tage-Meldeverzug, Sektor-TG, gleiche Modelle) erneut auf
Unternehmensebene und aggregiert **gleichgewichtet** (jeder geloeste Titel zaehlt
1/N):

  EW-Mittel g_h = mean_i(g_i,h)
  EW-Streuung    = Std(g_i,h, ddof=1), P10/P25/P75/P90, IQR
  Delta-Level    = EW-Mittel g_h - Konsum-Benchmark_h (60 % US-PCE + 40 % Ausland)
  Delta-Average  = Delta-Level - 12M-Durchschnitt(Delta-Level) (min. 6 Monate)
  z_asym         = Delta-Average / sd_neg (wenn < 0) bzw. / sd_pos (wenn > 0)

Backtest:
1. Signal-Backtest: nicht-ueberlappende 3M-Fenster, Long/Cash nach Delta-Signal
   (Delta-Average > 0, z >= 1.5, z < -1) auf dem Equal-Weight-SPX-Preisindex.
2. OOS-Return-Range-Backtest (gleiche Methodik wie Dow-Familie: kausaler Makro-HMM,
   Sharpe-CI x erwartete Vola + rf, 3M/6M, kein Lookahead) fuer SPX equal weight
   und als Referenz SPX marktkapitalisierungsgewichtet.

Outputs in results/sp500/ew_delta/:
- sp500_ew_monthly.csv
- sp500_ew_company_monthly.csv
- sp500_ew_thresholds.csv
- sp500_ew_current.csv
- sp500_ew_significance.csv
- sp500_ew_zone_stats.csv
- sp500_ew_signal_backtest.csv
- sp500_ew_oos_range_backtest.csv
- sp500_ew_oos_range_summary.csv
- sp500_ew_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from build_sp500_hybrid_index_reverse_dcf import robust_solve, target_margin_pv, pv_factor, TG  # noqa: E402
from build_dow_family_zscore import zone_assign, Z_LABELS, P_LABELS  # noqa: E402
from build_dow_oos_range_backtest import (  # noqa: E402
    realize_sharpe, t_ci, nonoverlap_flags, LABELS, VOL_SHRINK,
)

OUT_DIR = ROOT / "results/sp500/ew_delta"
COMPANY = ROOT / "results/sp500/sp500_hybrid_index_company.csv"
WEIGHTS = ROOT / "data/market/sp500_weights.csv"
SECTOR_TG = ROOT / "results/gics_level2_tg/sp500_sector_tg_company.csv"
PANEL = ROOT / "data/sp500/history_ttm_panel.pkl"
OHLC_DIR = ROOT / "data/sp500/yfinance_ohlc"
SP500_FILE = ROOT / "data/market/SP500.csv"
GSPC_FILE = ROOT / "data/dow_family/market/GSPC.csv"
IRX_FILE = ROOT / "data/dow_family/market/IRX.csv"
MACRO_METRICS = ROOT / "results/sp500/sp500_macro_metrics.csv"
HMM_SIGNAL = ROOT / "results/dow_family/oos_hmm_macro_monthly.csv"

START_DATE = pd.Timestamp("2022-06-30")
MIN_WEIGHT_COVERAGE = 60.0
BENCH_W_US = 0.60
MODEL_ORDER = [
    "FCFF/EV (bestehend)",
    "Target-Margin FCFF/EV",
    "FCFE/Ke (Financials)",
    "Shareholder Yield/DDM (Financials)",
]


def consumer_benchmark() -> dict[int, float]:
    m = pd.read_csv(MACRO_METRICS)
    md = dict(zip(m["metric"], m["value"].astype(float)))
    return {
        h: BENCH_W_US * md[f"us_pce_ex_foreign_travel_{h}y"]
        + (1.0 - BENCH_W_US) * md[f"foreign_consumption_usd_{h}y"]
        for h in (5, 10)
    }


def load_prices(tickers: list[str]) -> pd.DataFrame:
    series = {}
    for t in tickers:
        p = OHLC_DIR / f"{t}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p, parse_dates=["Date"]).dropna(subset=["Close"])
        if len(df):
            series[t] = df.set_index("Date")["Close"]
    return pd.DataFrame(series).sort_index().ffill()


def load_adj_close(tickers: list[str]) -> pd.DataFrame:
    series = {}
    for t in tickers:
        p = OHLC_DIR / f"{t}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p, parse_dates=["Date"]).dropna(subset=["Adj Close"])
        if len(df):
            series[t] = df.set_index("Date")["Adj Close"]
    return pd.DataFrame(series).sort_index()


def build_ew_index(adj: pd.DataFrame) -> pd.Series:
    """Tagesgleichgewichtet (taegliches Rebalancing), Preisindex = 1 am ersten Tag."""
    rets = adj.pct_change(fill_method=None)
    ew_ret = rets.mean(axis=1, skipna=True)
    ew_ret = ew_ret.where(rets.notna().sum(axis=1) >= 50)
    ew = (1.0 + ew_ret.fillna(0.0)).cumprod()
    ew[ew_ret.isna()] = np.nan
    return ew.dropna()


def solve_month(d: pd.Timestamp, panel: pd.DataFrame, meta: pd.DataFrame,
                px: pd.DataFrame) -> tuple[pd.DataFrame, float, int]:
    avail = panel[panel["avail_date"] <= d]
    if avail.empty:
        return pd.DataFrame(), np.nan, 0
    cs = avail.sort_values("avail_date").groupby("ticker", as_index=False).tail(1)
    cs = cs.merge(meta, on="ticker", how="left")
    if d in px.index:
        prices = px.loc[d]
    else:
        pdate = px.index[px.index <= d].max()
        if pd.isna(pdate):
            return pd.DataFrame(), np.nan, 0
        prices = px.loc[pdate]
    cs["price"] = cs["ticker"].map(prices)
    cs = cs[cs["price"].notna() & (cs["price"] > 0)].copy()
    if cs.empty:
        return pd.DataFrame(), np.nan, 0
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

    g5 = np.full(len(cs), np.nan)
    g10 = np.full(len(cs), np.nan)
    for k, r in enumerate(cs.itertuples(index=False)):
        model = r.model
        tg = float(r.tg) if np.isfinite(r.tg) else TG
        try:
            if model == "FCFF/EV (bestehend)":
                base = r.rev_ttm_usd_m * r.fcff_margin
                target, rate = r.ev_usd_m, r.wacc
                if not (np.isfinite(base) and base > 0 and np.isfinite(rate) and rate > tg):
                    continue
                for h in (5, 10):
                    g, st = robust_solve(lambda x, h=h, base=base, target=target, rate=rate, tg=tg:
                                         base * pv_factor(x, rate, h, tg) - target)
                    if st.startswith("OK"):
                        if h == 5:
                            g5[k] = g
                        else:
                            g10[k] = g
            elif model == "Target-Margin FCFF/EV":
                rev, m0, mt, rate = r.rev_ttm_usd_m, r.fcff_margin, r.target_margin, r.wacc
                if not (np.isfinite(rev) and rev > 0 and np.isfinite(mt) and np.isfinite(rate) and rate > tg):
                    continue
                for h in (5, 10):
                    g, st = robust_solve(lambda x, h=h, rev=rev, m0=m0, mt=mt, rate=rate, tg=tg:
                                         target_margin_pv(x, rev, m0, mt, rate, h, tg) - r.ev_usd_m)
                    if st.startswith("OK"):
                        if h == 5:
                            g5[k] = g
                        else:
                            g10[k] = g
            elif model == "FCFE/Ke (Financials)":
                base = r.rev_ttm_usd_m * r.fcfe_margin
                target, rate = r.mcap_usd_m, r.ke
                if not (np.isfinite(base) and base > 0 and np.isfinite(rate) and rate > tg):
                    continue
                for h in (5, 10):
                    g, st = robust_solve(lambda x, h=h, base=base, target=target, rate=rate, tg=tg:
                                         base * pv_factor(x, rate, h, tg) - target)
                    if st.startswith("OK"):
                        if h == 5:
                            g5[k] = g
                        else:
                            g10[k] = g
            else:
                base = r.payout_avg_usd_m
                target, rate = r.mcap_usd_m, r.ke
                if not (np.isfinite(base) and base > 0 and np.isfinite(rate) and rate > tg):
                    continue
                for h in (5, 10):
                    g, st = robust_solve(lambda x, h=h, base=base, target=target, rate=rate, tg=tg:
                                         base * pv_factor(x, rate, h, tg) - target)
                    if st.startswith("OK"):
                        if h == 5:
                            g5[k] = g
                        else:
                            g10[k] = g
        except Exception:
            continue
    cs["g5"] = g5
    cs["g10"] = g10
    cs["date"] = d
    solved = cs[cs["g5"].notna() & cs["g10"].notna()].copy()
    weight_cov = float(solved["weight_pct"].sum()) if len(solved) else np.nan
    cols = ["date", "ticker", "sector", "model", "price", "mcap_usd_m", "weight_pct",
            "w_mcap", "g5", "g10"]
    return solved[cols], weight_cov, len(cs)


def agg_month(d: pd.Timestamp, solved: pd.DataFrame, weight_cov: float, n_priced: int,
              bench: dict[int, float]) -> dict:
    row = {"date": d, "n_priced": n_priced, "n_solved": len(solved),
           "weight_coverage_pct": weight_cov,
           "ew_coverage_pct": len(solved) / 503.0 * 100.0}
    if solved.empty:
        return row
    w = solved["w_mcap"].to_numpy(float)
    wsum = float(w.sum())
    for hz, col in ((5, "g5"), (10, "g10")):
        x = solved[col].to_numpy(float)
        row[f"ew_mean_{hz}y"] = float(np.mean(x))
        row[f"ew_median_{hz}y"] = float(np.median(x))
        row[f"ew_std_{hz}y"] = float(np.std(x, ddof=1)) if len(x) > 1 else np.nan
        for q in (10, 25, 75, 90):
            row[f"ew_p{q}_{hz}y"] = float(np.percentile(x, q))
        row[f"ew_iqr_{hz}y"] = row[f"ew_p75_{hz}y"] - row[f"ew_p25_{hz}y"]
        row[f"ew_min_{hz}y"] = float(np.min(x))
        row[f"ew_max_{hz}y"] = float(np.max(x))
        row[f"share_above_bench_{hz}y"] = float(np.mean(x > bench[hz]))
        row[f"share_positive_delta_{hz}y"] = float(np.mean(x - bench[hz] > 0))
        row[f"cw_mean_{hz}y"] = float(np.sum(w * x) / wsum) if wsum > 0 else np.nan
        row[f"ew_delta_level_{hz}y"] = row[f"ew_mean_{hz}y"] - bench[hz]
        row[f"ew_median_delta_level_{hz}y"] = row[f"ew_median_{hz}y"] - bench[hz]
    return row


def add_forward_outcomes(monthly: pd.DataFrame, prices_m: pd.Series, daily: pd.Series,
                         rf_map: dict[str, float], prefix: str) -> pd.DataFrame:
    """Forward-Rendite/Vola/Sharpe ab Monatsende (Preisindex ohne Dividendenabzug)."""
    d = monthly.copy()
    s = prices_m.sort_index()
    m_dates = s.index.values
    dret = daily.sort_index().pct_change(fill_method=None)
    d_dates = dret.index.values
    for m, steps in ((3, 63), (6, 126), (12, 252)):
        fwd_idx, vols = [], []
        for dt in d["date"]:
            # Monatsend-Forward-Rendite ueber m Monate
            j = int(np.searchsorted(m_dates, np.datetime64(dt), side="left"))
            j2 = j + m
            fwd_idx.append(float(s.iloc[j2] / s.iloc[j] - 1.0) if j2 < len(s) else np.nan)
            # realisierte Vola der naechsten Handelstage nach t
            k = int(np.searchsorted(d_dates, np.datetime64(dt), side="right"))
            seg = dret.iloc[k:k + steps].dropna()
            vols.append(float(seg.std(ddof=1) * np.sqrt(252.0))
                        if len(seg) >= max(10, steps // 3) else np.nan)
        d[f"{prefix}_fwd_{m}m_ret"] = fwd_idx
        d[f"{prefix}_fwd_{m}m_vol"] = vols
        rf = d["date"].dt.strftime("%Y-%m").map(rf_map)
        d[f"{prefix}_fwd_{m}m_sharpe"] = np.where(
            d[f"{prefix}_fwd_{m}m_vol"] > 0,
            (d[f"{prefix}_fwd_{m}m_ret"] - rf) / d[f"{prefix}_fwd_{m}m_vol"], np.nan)
    return d


def load_rf_map() -> dict[str, float]:
    d = pd.read_csv(IRX_FILE, parse_dates=["Date"]).sort_values("Date").set_index("Date")
    monthly = d["Close"].resample("ME").last().dropna()
    return {dt.strftime("%Y-%m"): float(v) / 100.0 for dt, v in monthly.items()}


def signal_backtest(monthly: pd.DataFrame, price_m: pd.Series, rf_map: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nicht-ueberlappende 3M-Signaltests (Long/Cash) auf dem EW-Preisindex."""
    s = price_m.sort_index()
    rets = pd.DataFrame(index=s.index)
    rets["ret_3m"] = s.shift(-3) / s - 1.0
    x = monthly.sort_values("date").reset_index(drop=True).copy()
    x["ret_3m"] = pd.Series(s.reindex(x["date"]).to_numpy(), index=x.index).pipe(
        lambda v: s.shift(-3).reindex(x["date"]).to_numpy() / v.to_numpy() - 1.0)
    x["rf_3m"] = x["date"].dt.strftime("%Y-%m").map(rf_map)
    x["excess_3m"] = (1.0 + x["ret_3m"]) / (1.0 + (1.0 + x["rf_3m"]) ** 0.25 - 1.0) - 1.0
    base = x.dropna(subset=["delta_avg_5y", "ret_3m", "rf_3m"]).copy()
    keep, nxt = [], None
    for i, row in base.iterrows():
        if nxt is None or row["date"] >= nxt:
            keep.append(i)
            nxt = row["date"] + pd.DateOffset(months=3)
    nb = base.loc[keep].copy().reset_index(drop=True)

    def rule(name: str, mask: pd.Series) -> dict:
        sel = nb[mask.to_numpy()]
        if len(sel) < 2:
            return {"strategy": name, "n_periods": int(len(sel)), "n_long": int(mask.sum()),
                    "mean_3m_ret_pct": np.nan, "mean_3m_excess_pct": np.nan,
                    "ann_vol_pct": np.nan, "ann_sharpe": np.nan, "hit_rate_pct": np.nan,
                    "cum_return_pct": np.nan, "max_drawdown_pct": np.nan}
        ex = sel["excess_3m"].to_numpy(float)
        ann = (1.0 + ex.mean()) ** 4 - 1.0
        vol = float(np.std(ex, ddof=1) * 2.0)
        cum = float(np.prod(1.0 + ex) - 1.0)
        eq = np.cumprod(1.0 + ex)
        mdd = float((eq / np.maximum.accumulate(eq) - 1.0).min())
        return {
            "strategy": name, "n_periods": int(len(sel)), "n_long": int(mask.sum()),
            "mean_3m_ret_pct": float(sel["ret_3m"].mean() * 100.0),
            "mean_3m_excess_pct": float(ex.mean() * 100.0),
            "ann_vol_pct": vol * 100.0,
            "ann_sharpe": float(ann / vol) if vol > 0 else np.nan,
            "hit_rate_pct": float((ex > 0).mean() * 100.0),
            "cum_return_pct": cum * 100.0,
            "max_drawdown_pct": mdd * 100.0,
        }

    strategies = [
        ("Always long EW", pd.Series(True, index=nb.index)),
        ("Long if delta_avg_5y > 0", nb["delta_avg_5y"] > 0),
        ("Long if delta_avg_5y <= 0", nb["delta_avg_5y"] <= 0),
        ("Long if z_asym_5y >= 1.5 (Hot+)", nb["z_asym_5y"] >= 1.5),
        ("Long if z_asym_5y < 1.5 (Rest)", nb["z_asym_5y"] < 1.5),
        ("Long if z_asym_5y < -1 (Stress)", nb["z_asym_5y"] < -1.0),
        ("Long if z_asym_5y >= -1 (Rest)", nb["z_asym_5y"] >= -1.0),
        ("Long if delta_level_5y > 0", nb["ew_delta_level_5y"] > 0),
    ]
    bt = pd.DataFrame([rule(name, mask) for name, mask in strategies])
    periods = nb[["date", "ew_mean_5y", "ew_median_5y", "ew_std_5y", "ew_delta_level_5y",
                  "delta_avg_5y", "z_asym_5y", "z_zone_5y", "ret_3m", "rf_3m", "excess_3m"]].copy()
    return bt, periods


def zone_stats(monthly: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for hz in (5, 10):
        zcol = f"z_zone_{hz}y"
        for order, lab in enumerate(Z_LABELS):
            g = monthly[monthly[zcol] == lab]
            rows.append({
                "horizon_y": hz, "zone_order": order, "zone": lab, "n": int(len(g)),
                "mean_ew_delta_level_pp": float(g[f"ew_delta_level_{hz}y"].mean() * 100.0) if len(g) else np.nan,
                "mean_ew_delta_avg_pp": float(g[f"delta_avg_{hz}y"].mean() * 100.0) if len(g) else np.nan,
                "mean_ew_std_pp": float(g[f"ew_std_{hz}y"].mean() * 100.0) if len(g) else np.nan,
                "mean_fwd_3m_ret_pct": float(g["ew_fwd_3m_ret"].mean() * 100.0) if len(g) else np.nan,
                "mean_fwd_3m_vol_pct": float(g["ew_fwd_3m_vol"].mean() * 100.0) if len(g) else np.nan,
                "mean_fwd_12m_ret_pct": float(g["ew_fwd_12m_ret"].mean() * 100.0) if len(g) else np.nan,
                "mean_fwd_12m_sharpe": float(g["ew_fwd_12m_sharpe"].mean()) if len(g) else np.nan,
                "share_fwd_3m_ret_pos_pct": float((g["ew_fwd_3m_ret"] > 0).mean() * 100.0) if len(g) else np.nan,
            })
    return pd.DataFrame(rows)


def significance(monthly: pd.DataFrame) -> pd.DataFrame:
    rows = []
    outcomes = [
        ("fwd_3m_ret", 3), ("fwd_3m_vol", 3), ("fwd_6m_ret", 6), ("fwd_6m_vol", 6),
        ("fwd_12m_ret", 12), ("fwd_12m_sharpe", 12),
    ]
    for hz in (5, 10):
        xcol = f"delta_avg_{hz}y"
        for idx_name, prefix in (("SPX_EW", "ew"), ("SPX", "cw")):
            for out, m in outcomes:
                ycol = f"{prefix}_{out}"
                if ycol not in monthly.columns:
                    continue
                d = monthly[[xcol, ycol]].replace([np.inf, -np.inf], np.nan).dropna()
                for sample, dd in (("overlapping", d),):
                    if len(dd) >= 5 and dd[xcol].nunique() > 1 and dd[ycol].nunique() > 1:
                        rho, p = spearmanr(dd[xcol], dd[ycol])
                    else:
                        rho, p = np.nan, np.nan
                    rows.append({"series": idx_name, "horizon_y": hz, "outcome": out,
                                 "sample": sample, "n": int(len(dd)),
                                 "spearman_rho": float(rho) if np.isfinite(rho) else np.nan,
                                 "p_value": float(p) if np.isfinite(p) else np.nan,
                                 "significant_5pct": "yes" if (np.isfinite(p) and p < 0.05) else "no"})
                # nicht-ueberlappend: jede m-te Beobachtung (stride m)
                dsort = d.copy()
                dsort["_date"] = monthly.loc[d.index, "date"]
                dsort = dsort.sort_values("_date")
                nl = dsort.iloc[::max(1, m)].drop(columns=["_date"])
                if len(nl) >= 4 and nl[xcol].nunique() > 1 and nl[ycol].nunique() > 1:
                    rho, p = spearmanr(nl[xcol], nl[ycol])
                else:
                    rho, p = np.nan, np.nan
                rows.append({"series": idx_name, "horizon_y": hz, "outcome": out,
                             "sample": f"non_overlapping_{m}m", "n": int(len(nl)),
                             "spearman_rho": float(rho) if np.isfinite(rho) else np.nan,
                             "p_value": float(p) if np.isfinite(p) else np.nan,
                             "significant_5pct": "yes" if (np.isfinite(p) and p < 0.05) else "no"})
    return pd.DataFrame(rows)


def oos_range_backtest(ew_daily: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """OOS-Range-Backtest mit kausalem Makro-HMM (Signal aus Dow-Skript) fuer SPX EW und SPX cap-weighted."""
    sig = pd.read_csv(HMM_SIGNAL, parse_dates=["date"]).set_index("date")
    smooth_prob = sig[[f"p_{c}" for c in LABELS]].copy()
    smooth_prob.columns = LABELS
    smooth_prob = smooth_prob.div(smooth_prob.sum(axis=1), axis=0)
    reg_s = smooth_prob.idxmax(axis=1)

    irx = pd.read_csv(IRX_FILE, parse_dates=["Date"]).set_index("Date")["Close"].sort_index()
    gspc = pd.read_csv(GSPC_FILE, parse_dates=["Date"]).set_index("Date")["Close"].sort_index()
    indices = {
        "SPX": (gspc, pd.Timestamp("2010-01-31")),
        "SPX_EW": (ew_daily, pd.Timestamp("2022-06-30")),
    }
    all_rows, summary = [], []
    for key, (px, start) in indices.items():
        mpx = px.resample("ME").last().ffill()
        rows = []
        for dt in mpx.index:
            d0s = px.index[px.index >= dt]
            if not len(d0s):
                continue
            d0 = d0s[0]
            for m in (3, 6):
                ret, vol, sh = realize_sharpe(px, irx, d0, m)
                rows.append({"date": dt, "fwd_months": m, "d0": d0,
                             "end": d0 + pd.DateOffset(months=m),
                             "ret": ret, "vol": vol, "sharpe": sh})
        rdf = pd.DataFrame(rows)
        rdf["regime"] = rdf["date"].map(reg_s)
        rdf["rf"] = [irx.loc[:d].iloc[-1] if (irx.index <= d).any() else np.nan for d in rdf["date"]]

        bt_rows = []
        for m in (3, 6):
            sub = rdf[(rdf.fwd_months == m) & rdf.date.ge(start)].dropna(subset=["ret"]).copy()
            sub = sub.sort_values("date").reset_index(drop=True)
            keep = nonoverlap_flags(sub["date"], m, start)
            sub = sub[keep].reset_index(drop=True)
            for _, r in sub.iterrows():
                t = r["date"]
                hist_rows = rdf[(rdf.fwd_months == m) & (rdf.end <= t)].dropna(
                    subset=["sharpe", "ret", "vol"])
                if len(hist_rows) > 1:
                    hk = nonoverlap_flags(hist_rows["date"].reset_index(drop=True), m,
                                          hist_rows["date"].min())
                    hist_rows = hist_rows.reset_index(drop=True)[hk]
                p_now = smooth_prob.loc[:t].iloc[-1].reindex(LABELS).fillna(0.0)
                p_now = p_now / p_now.sum() if p_now.sum() > 0 else pd.Series(1 / len(LABELS), index=LABELS)
                vol_all = float(hist_rows["vol"].mean()) if len(hist_rows) else np.nan
                lo_mix = hi_mix = vol_mix = 0.0
                valid = True
                fallback_w = 0.0
                nci_min = 999
                for lab in LABELS:
                    w = float(p_now[lab])
                    if w <= 0:
                        continue
                    same = hist_rows[hist_rows.regime == lab]
                    if len(same) >= 4:
                        lo_k, hi_k, n_k = t_ci(same["sharpe"].to_numpy())
                        vol_reg = float(same["vol"].mean())
                        vol_k = vol_all + VOL_SHRINK * (vol_reg - vol_all)
                    else:
                        lo_k, hi_k, n_k = t_ci(hist_rows["sharpe"].to_numpy())
                        vol_k = vol_all
                        fallback_w += w
                    if not (np.isfinite(lo_k) and np.isfinite(hi_k) and np.isfinite(vol_k)):
                        valid = False
                        break
                    lo_mix += w * lo_k
                    hi_mix += w * hi_k
                    vol_mix += w * vol_k
                    nci_min = min(nci_min, n_k)
                if not valid:
                    continue
                rf_p = (1.0 + r["rf"] / 100.0) ** (m / 12.0) - 1.0
                rl = rf_p + lo_mix * vol_mix * (m / 12.0)
                rh = rf_p + hi_mix * vol_mix * (m / 12.0)
                mid = (rl + rh) / 2
                bt_rows.append({
                    "index": key, "fwd_months": m, "date": t, "regime": r["regime"],
                    "ci_source": "soft_mix", "fallback_weight": fallback_w,
                    "n_ci_min": nci_min, "rf_ann_pct": r["rf"], "vol_hat_pct": vol_mix * 100,
                    "sharpe_lo": lo_mix, "sharpe_hi": hi_mix,
                    "range_low_pct": rl * 100, "range_high_pct": rh * 100,
                    "range_width_pp": (rh - rl) * 100,
                    "realized_ret_pct": r["ret"] * 100, "realized_vol_pct": r["vol"] * 100,
                    "inside": bool(rl <= r["ret"] <= rh),
                    "error_mid_pp": (r["ret"] - mid) * 100,
                    "vol_error_pp": (r["vol"] - vol_mix) * 100,
                    "vol_ratio": r["vol"] / vol_mix if vol_mix > 0 else np.nan,
                    "p_inflation": p_now["Inflationsboom"], "p_recession": p_now["Rezession"],
                    "p_easing": p_now["Lockerung/Erholung"], "p_expansion": p_now["Normalisierung/Expansion"],
                })
        bt = pd.DataFrame(bt_rows)
        all_rows.append(bt)
        for m in (3, 6):
            x = bt[bt.fwd_months == m]
            if x.empty:
                continue
            srt = x.sort_values("date")
            summary.append({
                "index": key, "fwd_months": m, "n": len(x),
                "first_date": str(x["date"].min().date()), "last_date": str(x["date"].max().date()),
                "coverage_pct": x["inside"].mean() * 100,
                "avg_width_pp": x["range_width_pp"].mean(),
                "median_width_pp": x["range_width_pp"].median(),
                "rmse_mid_pct": np.sqrt((x["error_mid_pp"] ** 2).mean()),
                "bias_mid_pct": x["error_mid_pp"].mean(),
                "vol_bias_pp": x["vol_error_pp"].mean(),
                "vol_mae_pp": x["vol_error_pp"].abs().mean(),
                "vol_ratio_mean": x["vol_ratio"].mean(),
                "vol_ratio_std": x["vol_ratio"].std(ddof=1),
                "vol_under_pct": (x["vol_ratio"] > 1).mean() * 100,
                "vol_corr_err_hat": x["vol_error_pp"].corr(x["vol_hat_pct"]),
                "vol_corr_err_time": np.corrcoef(srt["vol_error_pp"].to_numpy(), np.arange(len(srt)))[0, 1],
                "fallback_weight_mean_pct": x["fallback_weight"].mean() * 100,
            })
    return pd.concat(all_rows, ignore_index=True), pd.DataFrame(summary)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    comp = pd.read_csv(COMPANY)
    w = pd.read_csv(WEIGHTS)
    comp = comp.merge(w[["symbol", "price_usd"]], left_on="ticker", right_on="symbol", how="left")
    comp["shares_m"] = comp["market_cap_usd_m"] / comp["price_usd"]
    comp["index_shares"] = comp["weight_pct"] / comp["price_usd"]
    gtg = pd.read_csv(SECTOR_TG)[["ticker", "g_sector_tg_pct"]].rename(
        columns={"g_sector_tg_pct": "tg_sector_pct"})
    comp = comp.merge(gtg, on="ticker", how="left")
    comp["tg"] = pd.to_numeric(comp["tg_sector_pct"], errors="coerce") / 100.0
    meta = comp[["ticker", "company", "sector", "weight_pct", "ke", "wacc", "shares_m",
                 "index_shares", "tg"]].copy()
    panel = pd.read_pickle(PANEL)
    panel["avail_date"] = pd.to_datetime(panel["avail_date"])
    panel["fiscal_date"] = pd.to_datetime(panel["fiscal_date"])
    print(f"TTM-Panel: {len(panel):,} Zeilen, {panel.ticker.nunique()} Titel, "
          f"{panel.avail_date.min():%Y-%m-%d}..{panel.avail_date.max():%Y-%m-%d}")

    tickers = comp["ticker"].tolist()
    px = load_prices(tickers)
    adj = load_adj_close(tickers)
    ew_daily = build_ew_index(adj)
    print(f"EW-Tagesindex: {len(ew_daily)} Tage {ew_daily.index[0]:%Y-%m-%d}..{ew_daily.index[-1]:%Y-%m-%d}")

    sp = pd.read_csv(SP500_FILE, parse_dates=["Date"]).set_index("Date")["Close"].sort_index()
    ohlc_dates = pd.read_csv(OHLC_DIR / "AAPL.csv", parse_dates=["Date"])["Date"]
    cal = pd.DatetimeIndex(sorted(set(sp.index) | set(ohlc_dates)))
    month_ends = pd.Series(cal, index=cal).groupby([cal.year, cal.month]).max().values
    month_ends = pd.DatetimeIndex(sorted(set(pd.to_datetime(month_ends)) | {ohlc_dates.max()}))
    grid = [d for d in month_ends if d >= START_DATE]
    bench = consumer_benchmark()

    rows, company_parts = [], []
    for d in grid:
        solved, weight_cov, n_priced = solve_month(d, panel, meta, px)
        if solved.empty:
            continue
        row = agg_month(d, solved, weight_cov, n_priced, bench)
        rows.append(row)
        company_parts.append(solved.assign(ew_weight=1.0 / len(solved)))
        print(f"{d:%Y-%m-%d}: solved {len(solved):3d} | weight cov {weight_cov:6.2f} % | "
              f"EW mean 5Y {row['ew_mean_5y']*100:6.2f} % | std 5Y {row['ew_std_5y']*100:5.2f} pp", flush=True)

    monthly = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    company = pd.concat(company_parts, ignore_index=True)
    monthly = monthly[monthly["weight_coverage_pct"] >= MIN_WEIGHT_COVERAGE].reset_index(drop=True)
    company = company[company["date"].isin(set(monthly["date"]))].reset_index(drop=True)

    for hz in (5, 10):
        x = monthly[f"ew_delta_level_{hz}y"]
        monthly[f"delta_avg_{hz}y"] = x - x.rolling(12, min_periods=6).mean()
        z, zz, pz, pct_rank, _ = zone_assign(monthly[f"delta_avg_{hz}y"])
        monthly[f"z_asym_{hz}y"] = z
        monthly[f"z_zone_{hz}y"] = zz
        monthly[f"pct_rank_{hz}y"] = pct_rank
        monthly[f"pct_zone_{hz}y"] = pz

    # Forward outcomes: EW-Index und SPX (cap-weighted) als Referenz
    rf_map = load_rf_map()
    ew_m = ew_daily.resample("ME").last()
    sp_long = pd.read_csv(GSPC_FILE, parse_dates=["Date"]).set_index("Date")["Close"].sort_index()
    gspc_m = sp_long.resample("ME").last()
    monthly = add_forward_outcomes(monthly, ew_m, ew_daily, rf_map, "ew")
    monthly = add_forward_outcomes(monthly, gspc_m, sp_long, rf_map, "cw")

    # Thresholds
    thr_rows = []
    for hz in (5, 10):
        delta = monthly[f"delta_avg_{hz}y"]
        _, _, _, _, meta_z = zone_assign(delta)
        valid = delta.dropna()
        thr_rows.append({
            "horizon_y": hz, "start_date": str(monthly.loc[valid.index[0], "date"].date()),
            "end_date": str(monthly.loc[valid.index[-1], "date"].date()),
            "n_obs": int(len(valid)),
            "mean_pp": float(valid.mean() * 100), "median_pp": float(valid.median() * 100),
            "std_pp": float(valid.std(ddof=1) * 100), "skew": float(valid.skew()),
            "p10_pp": float(valid.quantile(0.10) * 100), "p20_pp": float(valid.quantile(0.20) * 100),
            "p50_pp": float(valid.quantile(0.50) * 100), "p80_pp": float(valid.quantile(0.80) * 100),
            "p90_pp": float(valid.quantile(0.90) * 100),
            "sd_neg_pp": meta_z["sd_neg"] * 100, "sd_pos_pp": meta_z["sd_pos"] * 100,
            "semi_neg_pp": meta_z["semi_neg"] * 100, "semi_pos_pp": meta_z["semi_pos"] * 100,
            "n_neg": int((valid < 0).sum()), "n_pos": int((valid > 0).sum()),
            "pct_neg": float((valid < 0).mean() * 100),
            "z_1_pp": meta_z["z_1"] * 100, "z_2_pp": meta_z["z_2"] * 100, "z_3_pp": meta_z["z_3"] * 100,
            "mean_cs_std_pp": float(monthly[f"ew_std_{hz}y"].mean() * 100),
            "median_cs_std_pp": float(monthly[f"ew_std_{hz}y"].median() * 100),
            "mean_cs_iqr_pp": float(monthly[f"ew_iqr_{hz}y"].mean() * 100),
            "mean_share_above_bench_pct": float(monthly[f"share_above_bench_{hz}y"].mean() * 100),
            "latest_share_above_bench_pct": float(monthly[f"share_above_bench_{hz}y"].iloc[-1] * 100),
        })
    thresholds = pd.DataFrame(thr_rows)

    # Current snapshot
    last = monthly.sort_values("date").iloc[-1]
    cur_rows = []
    for hz in (5, 10):
        cur_rows.append({
            "index": "SPX_EW", "horizon_y": hz, "date": last["date"],
            "ew_mean_pp": last[f"ew_mean_{hz}y"] * 100,
            "ew_median_pp": last[f"ew_median_{hz}y"] * 100,
            "ew_std_pp": last[f"ew_std_{hz}y"] * 100,
            "ew_iqr_pp": last[f"ew_iqr_{hz}y"] * 100,
            "benchmark_pct": bench[hz] * 100,
            "delta_level_pp": last[f"ew_delta_level_{hz}y"] * 100,
            "delta_avg_pp": last[f"delta_avg_{hz}y"] * 100,
            "z_asym": last[f"z_asym_{hz}y"],
            "z_zone": last[f"z_zone_{hz}y"],
            "pct_rank": last[f"pct_rank_{hz}y"],
            "pct_zone": last[f"pct_zone_{hz}y"],
            "cw_mean_pp": last[f"cw_mean_{hz}y"] * 100,
            "ew_minus_cw_pp": (last[f"ew_mean_{hz}y"] - last[f"cw_mean_{hz}y"]) * 100,
            "share_above_bench_pct": last[f"share_above_bench_{hz}y"] * 100,
            "n_solved": int(last["n_solved"]),
            "weight_coverage_pct": last["weight_coverage_pct"],
        })
    current = pd.DataFrame(cur_rows)

    sig = significance(monthly)
    zs = zone_stats(monthly)
    bt, periods = signal_backtest(monthly, ew_m, rf_map)
    oos_bt, oos_sum = oos_range_backtest(ew_daily)

    # Write outputs
    company_out = company[["date", "ticker", "sector", "model", "ew_weight", "g5", "g10"]].copy()
    company_out.to_csv(OUT_DIR / "sp500_ew_company_monthly.csv", index=False, encoding="utf-8-sig",
                       float_format="%.6f")
    monthly.to_csv(OUT_DIR / "sp500_ew_monthly.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    thresholds.to_csv(OUT_DIR / "sp500_ew_thresholds.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    current.to_csv(OUT_DIR / "sp500_ew_current.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    sig.to_csv(OUT_DIR / "sp500_ew_significance.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    zs.to_csv(OUT_DIR / "sp500_ew_zone_stats.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    bt.to_csv(OUT_DIR / "sp500_ew_signal_backtest.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    periods.to_csv(OUT_DIR / "sp500_ew_signal_backtest_periods.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    oos_bt.to_csv(OUT_DIR / "sp500_ew_oos_range_backtest.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    oos_sum.to_csv(OUT_DIR / "sp500_ew_oos_range_summary.csv", index=False, encoding="utf-8-sig", float_format="%.6f")

    report = {
        "generated": "2026-12-25",
        "method": {
            "universe": "S&P 500 current 503 constituents (survivorship bias remains)",
            "sample": "monthly 2022-11..2026-12 (weight coverage >= 60 %), 50 months max",
            "aggregation": "equal weight: each solved company counts 1/N",
            "dispersion": "cross-sectional std (ddof=1), P10/P25/P75/P90, IQR per month",
            "delta_level": "EW mean implied growth - consumer benchmark (60 % US PCE ex foreign travel + 40 % foreign consumption)",
            "delta_avg": "delta_level - trailing 12M mean of delta_level (min 6 months)",
            "z_asym": "asymmetric z-score of delta_avg: divided by std of negative or positive delta_avg values",
            "backtest_1": "non-overlapping 3M long/cash signal test on equal-weight price index (Adj Close, daily rebalanced)",
            "backtest_2": "OOS return-range backtest with causal 4-state macro HMM (same as Dow family), Sharpe-CI x vol + rf, 3M/6M, training end <= t",
            "benchmark": {str(k): float(v) for k, v in bench.items()},
        },
        "thresholds": thr_rows,
        "current": cur_rows,
        "signal_backtest": bt.to_dict(orient="records"),
        "oos_range_summary": oos_sum.to_dict(orient="records"),
        "notes": [
            "Short sample: 50 monthly observations, delta_avg valid from ~2023-05; 12M forward outcomes only to 2025-12.",
            "All significance tests are descriptive and nominal; overlapping windows are not independent.",
            "Cap-weighted comparison uses current index weights x historical price (free float constant), like the existing hybrid history.",
            "S&P 500 membership is current, so the EW series has survivorship bias and static model/discount-rate parameters.",
        ],
    }
    (OUT_DIR / "sp500_ew_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str),
                                                   encoding="utf-8")

    print("\nEW-Monatsreihe (Auszug):")
    show_cols = ["date", "n_solved", "weight_coverage_pct", "ew_mean_5y", "ew_median_5y", "ew_std_5y",
                 "cw_mean_5y", "ew_delta_level_5y", "delta_avg_5y", "z_asym_5y", "z_zone_5y"]
    print(monthly[show_cols].tail(8).to_string(index=False))
    print("\nThresholds:")
    print(thresholds.round(2).to_string(index=False))
    print("\nCurrent:")
    print(current.round(2).to_string(index=False))
    print("\nSignificance (EW):")
    print(sig[sig.series == "SPX_EW"].round(3).to_string(index=False))
    print("\nZone stats (5Y):")
    print(zs[zs.horizon_y == 5].round(2).to_string(index=False))
    print("\nSignal backtest:")
    print(bt.round(2).to_string(index=False))
    print("\nOOS range summary:")
    print(oos_sum.round(1).to_string(index=False))
    print(f"\nOutputs -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
