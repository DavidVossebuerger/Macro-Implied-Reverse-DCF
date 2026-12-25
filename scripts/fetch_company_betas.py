#!/usr/bin/env python3
"""Unternehmens-Betas für MSCI World (Nicht-S&P) und Russell 2000 aus 5J-Tagesrenditen.

- MSCI World: Nicht-S&P-Titel (Yahoo-Symbol) gegen MSCI-World-ETF (URTH, USD);
  nicht-USD-Währungen werden über den FX-Pfad in die Handelswährung des Titels
  umgerechnet. S&P-500-Titel übernehmen das bestehende 5J-Beta aus dem
  S&P-500-Modell (sp500_reverse_dcf_summary.csv).
- Russell 2000: alle Workbooks-Ticker gegen SPY (USD, 5J-Tagesrenditen).
- Beta_adj = 0,67 * Beta_raw + 0,33 (Blume-Adjustment), geklemmt auf [0,2; 2,5].
  Titel mit < 250 gemeinsamen Tagesrenditen erhalten kein Beta; das Modell
  nutzt dann ein sektorales Bottom-up-Beta (S&P-Peers, unlevered/ relevered).

Outputs:
- data/msci_world/msci_world_betas.csv (eine Zeile je MSCI-Position, 1.213)
- data/russell2000/russell2000_betas.csv (eine Zeile je Russell-Titel)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
MSCI_CONST = ROOT / "data/constituents/msci_world_constituents.csv"
SP500_SUMMARY = ROOT / "results/sp500/sp500_reverse_dcf_summary.csv"
RUSSELL_COMPANY = ROOT / "results/russell2000/russell2000_multifactor_macro_company.csv"
OUT_MSCI = ROOT / "data/msci_world/msci_world_betas.csv"
OUT_RUSSELL = ROOT / "data/russell2000/russell2000_betas.csv"


def _close_matrix(data, tickers):
    if data is None or len(data) == 0:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        fields = data.columns.get_level_values(0)
        if "Close" not in fields:
            return pd.DataFrame()
        close = data["Close"].copy()
    else:
        close = data[["Close"]].copy()
        if len(tickers) == 1:
            close.columns = [tickers[0]]
    keep = [t for t in tickers if t in close.columns]
    return close[keep]


def download_close(tickers, period="5y", chunk=50, sleep=0.4):
    frames = []
    tickers = list(dict.fromkeys([str(t) for t in tickers if str(t).strip() and str(t) != "-"]))
    n = len(tickers)
    for k in range(0, n, chunk):
        part = tickers[k:k + chunk]
        try:
            data = yf.download(part, period=period, interval="1d", progress=False,
                               auto_adjust=True, threads=True, group_by="column")
            close = _close_matrix(data, part)
        except Exception as exc:
            print(f"  chunk {k}-{k+len(part)} Fehler: {type(exc).__name__}: {exc}", flush=True)
            close = pd.DataFrame()
        if not close.empty:
            frames.append(close)
        got = len(close.columns) if not close.empty else 0
        print(f"  close {k+got}/{n} (chunk {len(part)}, erhalten {got})", flush=True)
        if sleep:
            time.sleep(sleep)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, axis=1)
    out = out.loc[:, ~out.columns.duplicated()]
    return out


def download_fx(currencies, period="5y"):
    pairs = [f"{c}USD=X" for c in sorted(set(currencies)) if c and c.upper() != "USD"]
    if not pairs:
        return {}
    print(f"FX laden: {pairs}", flush=True)
    data = yf.download(pairs, period=period, interval="1d", progress=False,
                       auto_adjust=True, threads=True, group_by="column")
    close = _close_matrix(data, pairs)
    out = {}
    for c in sorted(set(currencies)):
        if not c or c.upper() == "USD":
            out[c] = None
            continue
        pair = f"{c}USD=X"
        out[c] = close[pair].dropna() if pair in close.columns else None
        print(f"  FX {pair}: {0 if out[c] is None else len(out[c])}", flush=True)
    return out


def estimate_betas(close, benchmark_close, market_ccy=None, fx_map=None, weekly=False, min_obs=250):
    tickers = list(close.columns)
    rows = []
    bench = pd.to_numeric(benchmark_close, errors="coerce").dropna()
    if weekly:
        bench = bench.resample("W-FRI").last().dropna()
    bench_ret = bench.pct_change(fill_method=None)
    for t in tickers:
        s = pd.to_numeric(close[t], errors="coerce").dropna()
        if weekly:
            s = s.resample("W-FRI").last().dropna()
        if len(s) < 60 or len(bench) < 60:
            rows.append({"ticker": t, "beta_raw": np.nan, "beta_adj": np.nan,
                         "beta_obs": 0, "beta_se": np.nan, "beta_method": "no_data"})
            continue
        s_ret = s.pct_change(fill_method=None)
        ccy = (market_ccy or {}).get(t, "USD") or "USD"
        fx = (fx_map or {}).get(ccy) if fx_map else None
        df = pd.concat([s_ret.rename("s"), bench_ret.rename("m")], axis=1, join="inner")
        if ccy.upper() != "USD" and fx is not None and len(fx) > 0:
            fx_use = fx.resample("W-FRI").last().dropna() if weekly else fx
            fx_s = fx_use.reindex(df.index).ffill(limit=5 if weekly else 7)
            r_fx = fx_s.pct_change(fill_method=None)
            # FX = USD je lokaler Währung; lokale Benchmark-Rendite:
            # (1+r_USD) / (1+r_FX) - 1
            df["m"] = (1.0 + df["m"]) / (1.0 + r_fx) - 1.0
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        n = len(df)
        if n < min_obs:
            rows.append({"ticker": t, "beta_raw": np.nan, "beta_adj": np.nan,
                         "beta_obs": int(n), "beta_se": np.nan, "beta_method": "insufficient_obs"})
            continue
        var_m = float(df["m"].var(ddof=1))
        if not np.isfinite(var_m) or var_m <= 0:
            rows.append({"ticker": t, "beta_raw": np.nan, "beta_adj": np.nan,
                         "beta_obs": int(n), "beta_se": np.nan, "beta_method": "zero_market_var"})
            continue
        beta = float(df["s"].cov(df["m"]) / var_m)
        resid = df["s"] - df["s"].mean() - beta * (df["m"] - df["m"].mean())
        se = float(np.sqrt((resid.var(ddof=2) / var_m) / max(n - 2, 1))) if n > 2 else np.nan
        beta_adj = float(np.clip(0.67 * beta + 0.33, 0.2, 2.5))
        rows.append({"ticker": t, "beta_raw": beta, "beta_adj": beta_adj,
                     "beta_obs": int(n), "beta_se": se,
                     "beta_method": "company_regression_5y_weekly" if weekly else "company_regression_5y_daily"})
    return pd.DataFrame(rows)


def fetch_msci(chunk=50, sleep=0.4, refresh=False):
    if OUT_MSCI.exists() and not refresh:
        print(f"Cache vorhanden: {OUT_MSCI}", flush=True)
        return pd.read_csv(OUT_MSCI)
    const = pd.read_csv(MSCI_CONST, dtype={"xls_ticker": str, "symbol": str, "sp500_ticker": str})
    const["is_sp500"] = const["is_sp500"].astype(str).str.lower().isin(["true", "1"])
    sp = pd.read_csv(SP500_SUMMARY)
    sp_map = sp.set_index("ticker")[["beta", "beta_obs"]].to_dict("index")

    ns = const[~const["is_sp500"]].copy()
    ns = ns[ns["symbol"].notna() & (ns["symbol"].astype(str).str.strip() != "")]
    symbols = ns["symbol"].astype(str).tolist()
    market_ccy = dict(zip(symbols, ns["market_ccy"].astype(str).str.upper()))
    print(f"MSCI: {len(symbols)} Nicht-S&P-Symbole, {len(const[const.is_sp500])} S&P-Reuse", flush=True)
    close = download_close(symbols, chunk=chunk, sleep=sleep)
    bench = yf.download("URTH", period="5y", interval="1d", progress=False,
                        auto_adjust=True)["Close"]
    if isinstance(bench, pd.DataFrame):
        bench = bench.iloc[:, 0]
    fx_map = download_fx(sorted(set(market_ccy.values())))
    # Wochendrenditen für nicht-US-Titel: vermeidet Zeitzonen-/Close-Lags
    # zwischen lokaler Börse und US-gelistetem MSCI-World-ETF.
    betas = estimate_betas(close, bench, market_ccy=market_ccy, fx_map=fx_map, weekly=True, min_obs=100)
    betas = betas.rename(columns={"ticker": "symbol"})
    print("MSCI Beta-Methoden:\n", betas["beta_method"].value_counts().to_string(), flush=True)

    rows = []
    bmap = betas.set_index("symbol").to_dict("index")
    for _, r in const.iterrows():
        d = {"xls_ticker": r["xls_ticker"], "symbol": r["symbol"], "name": r["name"],
             "is_sp500": bool(r["is_sp500"]), "market_ccy": r["market_ccy"],
             "beta_raw": np.nan, "beta_adj": np.nan, "beta_obs": 0,
             "beta_se": np.nan, "beta_method": "", "source": ""}
        if bool(r["is_sp500"]) and str(r.get("sp500_ticker", "")) in sp_map:
            m = sp_map[str(r["sp500_ticker"])]
            b = float(m["beta"])
            d.update({"beta_raw": b, "beta_adj": b, "beta_obs": int(m["beta_obs"] or 0),
                      "beta_method": "sp500_model_5y_daily_vs_sp500",
                      "source": "results/sp500/sp500_reverse_dcf_summary.csv"})
        elif str(r["symbol"]) in bmap:
            b = bmap[str(r["symbol"])]
            d.update({"beta_raw": b["beta_raw"], "beta_adj": b["beta_adj"],
                      "beta_obs": int(b["beta_obs"]), "beta_se": b["beta_se"],
                      "beta_method": b["beta_method"],
                      "source": "yfinance 5y daily vs URTH (FX-adjustiert)"})
        rows.append(d)
    out = pd.DataFrame(rows)
    OUT_MSCI.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_MSCI, index=False)
    print("geschrieben:", OUT_MSCI, out.shape, flush=True)
    return out


def fetch_russell(chunk=50, sleep=0.4, refresh=False):
    if OUT_RUSSELL.exists() and not refresh:
        print(f"Cache vorhanden: {OUT_RUSSELL}", flush=True)
        return pd.read_csv(OUT_RUSSELL)
    comp = pd.read_csv(RUSSELL_COMPANY)
    comp = comp[comp["has_workbook"].astype(str).str.lower().isin(["true", "1"])]
    tickers = [str(t) for t in comp["ticker"].dropna().unique() if str(t).strip() not in ("", "-", "nan")]
    print(f"Russell 2000: {len(tickers)} Ticker; lade 5J-Kurse ...", flush=True)
    close = download_close(tickers, chunk=chunk, sleep=sleep)
    bench = yf.download("SPY", period="5y", interval="1d", progress=False,
                        auto_adjust=True)["Close"]
    if isinstance(bench, pd.DataFrame):
        bench = bench.iloc[:, 0]
    betas = estimate_betas(close, bench, market_ccy=None, fx_map=None)
    print("Russell Beta-Methoden:\n", betas["beta_method"].value_counts().to_string(), flush=True)
    betas["source"] = "yfinance 5y daily vs SPY"
    OUT_RUSSELL.parent.mkdir(parents=True, exist_ok=True)
    betas.to_csv(OUT_RUSSELL, index=False)
    print("geschrieben:", OUT_RUSSELL, betas.shape, flush=True)
    return betas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", choices=["msci", "russell", "all"], default="all")
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--sleep", type=float, default=0.4)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    if args.universe in ("msci", "all"):
        fetch_msci(args.chunk, args.sleep, args.refresh)
    if args.universe in ("russell", "all"):
        fetch_russell(args.chunk, args.sleep, args.refresh)


if __name__ == "__main__":
    main()
