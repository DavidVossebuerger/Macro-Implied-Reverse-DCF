#!/usr/bin/env python3
"""Punkt-in-Zeit-Historie fuer Dow Jones Industrial, Transportation, Utility und Composite.

Inputs (aus scripts/prepare_dow_family.py):
- data/dow_family/edgar/{ticker}.json
- data/dow_family/yfinance_ohlc/*.csv, splits.csv, market/*.csv
- data/dow_family/ticker_master.csv, membership_monthly.csv
- data/dow_family/pplx_financials/*.xlsx, history_ttm_panel.pkl (werden hier gebaut)

Outputs:
- results/dow_family/{djia,djta,djua,djca}_reverse_dcf_history.csv
- results/dow_family/{djia,djta,djua,djca}_latest_company.csv
- results/dow_family/wacc_table.csv
- results/dow_family/history_validation.csv
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

import build_dow_financials as dfin
import build_dow_hybrid_history as dh
import build_reverse_dcf_models as b
from build_sp500_hybrid_index_reverse_dcf import robust_solve, target_margin_pv, pv_factor, TG
from build_sp500_tg_4stage import pv_fcff_kvd, target_margin_pv_kvd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/dow_family"
RES = ROOT / "results/dow_family"
MARKET = OUT / "market"
OHLC = OUT / "yfinance_ohlc"
EDGAR = OUT / "edgar"
PPHX = OUT / "pplx_financials"

SUMMARY_SP = ROOT / "results/sp500/sp500_reverse_dcf_summary.csv"
CONST_SP = ROOT / "data/constituents/sp500_constituents.csv"

MIN_COVERAGE = 60.0
MIN_FCFF_MARGIN = 0.02
RF_DEFAULT = 0.04859
ERP_DEFAULT = 0.05
FALLBACK_TAX = 0.21
FALLBACK_SPREAD = 0.015

INDEX_SPECS = {
    "DJIA": {"label": "Dow Jones Industrial Average", "file": "DJI.csv", "hist": "djia"},
    "DJTA": {"label": "Dow Jones Transportation Average", "file": "DJT.csv", "hist": "djta"},
    "DJUA": {"label": "Dow Jones Utility Average", "file": "DJU.csv", "hist": "djua"},
    "DJCA": {"label": "Dow Jones Composite Average", "file": "DJA.csv", "hist": "djca"},
}
MODEL_ORDER = [
    "FCFF/EV (bestehend)",
    "Target-Margin FCFF/EV",
    "FCFE/Ke (Financials)",
    "Shareholder Yield/DDM (Financials)",
]
# Titel, deren Kennzahlen nicht aus der aktuellen S&P-500-Modellzeile passen.
FORCE_WACC = {"AA", "DD", "DWDP", "KFT", "WBA", "AES", "CNW", "KSU", "CAR", "GATX", "JBLU", "AAL"}
# Laut 10-Q/10-K ohne Zins-/Finanzschulden (keine Debt-Tags in EDGAR-companyfacts);
# Net Debt = -Cash.
DEBT_ZERO_OVERRIDE = {"EXPD"}


# ---------------------------------------------------------------------------
# Mitgliedschaft (Punkt-in-Zeit)
# ---------------------------------------------------------------------------

def load_membership_inputs():
    from prepare_dow_family import START, INDEX_FULL, build_membership, load_changes, load_current
    changes = load_changes()
    current, current_info = load_current()
    return changes, current, current_info, START, INDEX_FULL, build_membership


class Membership:
    def __init__(self, changes: pd.DataFrame, current: dict[str, list[str]]):
        from prepare_dow_family import START, INDEX_FULL
        self.changes = changes
        self.initial: dict[str, set[str]] = {}
        self.events: dict[str, list[tuple[pd.Timestamp, str, str]]] = {}
        for key in ("DJIA", "DJTA", "DJUA"):
            start = START[key]
            m = set(current[key])
            ev = changes[(changes["Teilindex"] == INDEX_FULL[key]) & (changes["Datum"] > start)].copy()
            for _, r in ev.sort_values("Datum", ascending=False).iterrows():
                m.remove(r["new_ticker"])
                m.add(r["old_ticker"])
            self.initial[key] = m
            self.events[key] = [
                (r.Datum, r.old_ticker, r.new_ticker)
                for r in ev.sort_values("Datum").itertuples(index=False)
            ]
        # Validierung wie in prepare_dow_family.build_membership (Counts + Endmenge).
        for key, expected in (("DJIA", 30), ("DJTA", 20), ("DJUA", 15)):
            if len(self.initial[key]) != expected:
                raise RuntimeError(f"{key}: {len(self.initial[key])} statt {expected} Mitglieder am Start")
            m = set(self.initial[key])
            for d, old, new in self.events[key]:
                if new in m or old not in m:
                    raise RuntimeError(f"{key}: inkonsistenter Tausch am {d.date()}: {old}->{new}")
                m.remove(old)
                m.add(new)
            if m != set(current[key]):
                raise RuntimeError(f"{key}: Endmitglieder weichen von der aktuellen Liste ab")
        self.start = START
        self._cache: dict[tuple[str, pd.Timestamp], set[str]] = {}

    def at(self, key: str, date: pd.Timestamp) -> set[str]:
        date = pd.Timestamp(date).normalize()
        if key == "DJCA":
            if date < pd.Timestamp("2014-10-01"):
                return set()
            return self.at("DJIA", date) | self.at("DJTA", date) | self.at("DJUA", date)
        if date < self.start[key]:
            return set()
        ck = (key, date)
        if ck in self._cache:
            return self._cache[ck]
        m = set(self.initial[key])
        for d, old, new in self.events[key]:
            if d <= date:
                m.discard(old)
                m.add(new)
            else:
                break
        self._cache[ck] = m
        return m


# ---------------------------------------------------------------------------
# Workbooks, Panel, WACC
# ---------------------------------------------------------------------------

def build_workbooks(master: pd.DataFrame) -> pd.DataFrame:
    PPHX.mkdir(parents=True, exist_ok=True)
    dfin.ROOT = ROOT
    dfin.EDGAR_DIR = EDGAR
    dfin.OUT_DIR = PPHX
    dfin.MANIFEST = OUT / "financials_manifest.csv"
    dfin.FCFE_CACHE = OUT / "fcfe_margins.csv"
    infos, fcfe_rows, errors = [], [], []
    for t in master["ticker"]:
        try:
            info, margin = dfin.build_ticker(t)
            infos.append(info)
            fcfe_rows.append({"ticker": t, "fcfe_margin_base": margin, "n_fcfe_windows": ""})
        except Exception as exc:
            errors.append({"ticker": t, "error": str(exc)})
            print(f"WORKBOOK FAIL {t}: {exc}", flush=True)
    mf = pd.DataFrame(infos)
    mf.to_csv(dfin.MANIFEST, index=False, encoding="utf-8-sig")
    pd.DataFrame(fcfe_rows).to_csv(dfin.FCFE_CACHE, index=False, encoding="utf-8-sig")
    print(f"Workbooks: {len(infos)} OK, {len(errors)} Fehler", flush=True)
    if errors:
        print(pd.DataFrame(errors).to_string(index=False), flush=True)
    return mf


def build_panel(mf: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    dh.ROOT = ROOT
    ok = mf[mf["status"] == "OK"]
    rows = []
    for r in ok.itertuples(index=False):
        try:
            rows.extend(dh.extract_one((r.ticker, r.file, cutoff)))
        except Exception as exc:
            print(f"PANEL FAIL {r.ticker}: {exc}", flush=True)
    panel = pd.DataFrame(rows)
    panel["fiscal_date"] = pd.to_datetime(panel["fiscal_date"])
    panel["avail_date"] = pd.to_datetime(panel["avail_date"])

    # Net Debt robust aus EDGAR-Tags neu bilden (LongTermDebtAndCapitalLeaseObligations
    # + kurzfristige Tranchen minus Cash). Fehlende Debt-Tags -> NaN (Titel wird nicht geloest).
    missing_debt = []
    for t, grp in panel.groupby("ticker"):
        try:
            wb = openpyxl.load_workbook(PPHX / f"{t}_QUARTER_2009Q1_TO_2026Q4_FROM_EDGAR.xlsx",
                                        read_only=True, data_only=True)
            kd, ks = b.read_sheet(wb, "KEY_STATS")
            wb.close()
            # Cash je fiscal_date: letzter gueltiger KS-Wert <= fiscal_date
            ks_cash = pd.Series(b.get(ks, "- Cash"), index=pd.DatetimeIndex(kd)).dropna()
            cash_vals = []
            for fd in grp["fiscal_date"]:
                p = ks_cash[ks_cash.index <= fd]
                cash_vals.append(float(p.iloc[-1]) if len(p) and (fd - p.index[-1]).days <= 550 else np.nan)
            debt_vals = [_robust_debt_at(t, fd) for fd in grp["fiscal_date"]]
            nd = np.array(debt_vals, dtype=float) - np.array(cash_vals, dtype=float)
            nd = np.where(np.isfinite(nd), nd, np.nan)
            panel.loc[grp.index, "net_debt_usd_m"] = nd
            if not np.isfinite(debt_vals).any():
                missing_debt.append(t)
            elif not np.isfinite(debt_vals[-1]):
                missing_debt.append(t)
        except Exception as exc:
            print(f"NETDEBT FAIL {t}: {exc}", flush=True)
            panel.loc[grp.index, "net_debt_usd_m"] = np.nan
            missing_debt.append(t)
    with open(OUT / "history_ttm_panel.pkl", "wb") as f:
        pickle.dump(panel, f)
    print(f"Panel: {len(panel):,} Zeilen, {panel.ticker.nunique()} Ticker, "
          f"{panel.avail_date.min():%Y-%m-%d}..{panel.avail_date.max():%Y-%m-%d}", flush=True)
    print(f"Net Debt ohne robuste Debt-Tags (nicht geloest): {sorted(set(missing_debt))}", flush=True)
    return panel


# Bilanz-Tags, die in EDGAR-companyfacts als Instant-Groessen vorliegen.
_DEBT_TAGS = [
    "LongTermDebtAndCapitalLeaseObligations",
    "LongTermDebtAndCapitalLeaseObligationsCurrent",
    "LongTermDebtCurrent",
    "DebtCurrent",
    "ShortTermBorrowings",
    "CommercialPaper",
    "LongTermDebt",
    "LongTermDebtNoncurrent",
    "DebtLongtermAndShorttermCombinedAmount",
]
_DEBT_CACHE: dict[str, dict[str, pd.Series]] = {}


def _instant_series(ticker: str) -> dict[str, pd.Series]:
    """Nicht-dimensionale Instant-USD-Serien (ohne Startdatum) aus companyfacts."""
    if ticker in _DEBT_CACHE:
        return _DEBT_CACHE[ticker]
    with open(EDGAR / f"{ticker}.json", encoding="utf-8") as f:
        j = json.load(f)
    gaap = j.get("facts", {}).get("us-gaap", {})
    out: dict[str, pd.Series] = {}
    for tag in _DEBT_TAGS:
        if tag not in gaap:
            continue
        units = gaap[tag].get("units", {})
        usd = units.get("USD", [])
        vals: dict[pd.Timestamp, tuple[str, float]] = {}
        for e in usd:
            if e.get("start") is not None or e.get("end") is None or e.get("val") is None:
                continue
            if e.get("form") not in ("10-Q", "10-K", "10-Q/A", "10-K/A"):
                continue
            end = pd.to_datetime(e["end"], errors="coerce")
            if pd.isna(end) or end < pd.Timestamp("2007-01-01") or end > pd.Timestamp("2026-12-31"):
                continue
            filed = str(e.get("filed", ""))
            val = float(e["val"])
            if end not in vals or filed >= vals[end][0]:
                vals[end] = (filed, val)
        if vals:
            out[tag] = pd.Series({k: v[1] for k, v in sorted(vals.items())}, dtype=float)
    _DEBT_CACHE[ticker] = out
    return out


def _last_at(series: pd.Series | None, date: pd.Timestamp, max_age_days: int = 550) -> float:
    if series is None or series.empty:
        return np.nan
    p = series[series.index <= date]
    if p.empty:
        return np.nan
    if (date - p.index[-1]).days > max_age_days:
        return np.nan
    return float(p.iloc[-1])


def _robust_debt_at(ticker: str, date: pd.Timestamp) -> float:
    """Gesamtverschuldung in Mio. USD; ergaenzt LongTermDebtAndCapitalLeaseObligations um
    kurzfristige Tranchen. Gibt NaN zurueck, wenn keine Debt-Tags vorhanden sind (z. B. AES)."""
    if ticker in DEBT_ZERO_OVERRIDE:
        return 0.0
    s = _instant_series(ticker)
    ltcl = _last_at(s.get("LongTermDebtAndCapitalLeaseObligations"), date)
    ltd = _last_at(s.get("LongTermDebt"), date)
    ltd_nc = _last_at(s.get("LongTermDebtNoncurrent"), date)
    combined = _last_at(s.get("DebtLongtermAndShorttermCombinedAmount"), date)
    cur = np.nan
    for tag in ("LongTermDebtAndCapitalLeaseObligationsCurrent", "LongTermDebtCurrent", "DebtCurrent"):
        cur = _last_at(s.get(tag), date)
        if np.isfinite(cur):
            break
    stb = np.nan
    for tag in ("ShortTermBorrowings", "CommercialPaper"):
        stb = _last_at(s.get(tag), date)
        if np.isfinite(stb):
            break
    base = np.nan
    if np.isfinite(ltcl):
        base = ltcl
    elif np.isfinite(ltd):
        base = ltd
    elif np.isfinite(ltd_nc):
        base = ltd_nc
    elif np.isfinite(combined):
        base = combined
    if not np.isfinite(base):
        return np.nan
    total = base + (cur if np.isfinite(cur) else 0.0) + (stb if np.isfinite(stb) else 0.0)
    return float(total / 1e6) if total >= 0 else np.nan


def _latest_workbook_info(ticker: str, asof: pd.Timestamp | None = None) -> dict:
    wb = openpyxl.load_workbook(PPHX / f"{ticker}_QUARTER_2009Q1_TO_2026Q4_FROM_EDGAR.xlsx",
                                read_only=True, data_only=True)
    d, inc = b.read_sheet(wb, "INCOME_STATEMENT")
    cd, cf = b.read_sheet(wb, "CASH_FLOW")
    bd, bs = b.read_sheet(wb, "BALANCE_SHEET")
    kd, ks = b.read_sheet(wb, "KEY_STATS")
    wb.close()
    n = len(d)
    if n == 0:
        raise RuntimeError(f"{ticker}: leeres Workbook")
    dts = pd.DatetimeIndex(d)
    mask = np.ones(n, dtype=bool) if asof is None else (dts <= pd.Timestamp(asof))
    if not mask.any():
        mask[:] = False
    last_ok = int(np.where(mask)[0][-1]) if mask.any() else 0
    asof_date = dts[last_ok]
    rev = b.get(inc, "Total Revenues")
    if not np.isfinite(rev).any():
        rev = b.get(inc, "Total Revenue")
    pre = b.get(inc, "Income Before Provision for Income Taxes")
    tax = b.get(inc, "Provision for Income Taxes")
    intexp = b.get(inc, "Interest Expense")
    sh = b.get(inc, "Diluted Weighted Average Shares Outstanding")
    sh_ok = np.where(mask & np.isfinite(sh) & (sh > 50e6))[0]
    if not len(sh_ok):
        sh_ok = np.where(mask & np.isfinite(sh) & (sh > 0))[0]
    shares_m = float(sh[sh_ok[-1]] / 1e6) if len(sh_ok) else np.nan
    ks_cash = b.align_to_dates(b.get(ks, "- Cash"), kd, d)
    ks_debt = b.align_to_dates(b.get(ks, "+ Debt"), kd, d)
    ic = np.where(mask & np.isfinite(ks_cash) & ((asof_date - dts).days <= 550))[0]
    idd = np.where(mask & np.isfinite(ks_debt) & ((asof_date - dts).days <= 550))[0]
    cash = float(ks_cash[ic[-1]]) if len(ic) else 0.0
    debt = _robust_debt_at(ticker, asof_date)
    if not np.isfinite(debt):
        debt = float(ks_debt[idd[-1]]) if len(idd) else 0.0

    rev_ttm = b.ttm(rev)
    pre_ttm = b.ttm(pre)
    tax_ttm = b.ttm(tax)
    rates = []
    for j in range(3, n):
        if mask[j] and np.isfinite(pre_ttm[j]) and pre_ttm[j] > 0 and np.isfinite(tax_ttm[j]):
            rr = tax_ttm[j] / pre_ttm[j]
            if 0 <= rr <= 0.6:
                rates.append(rr)
    tax_rate = float(np.mean(rates[-8:])) if rates else FALLBACK_TAX
    intexp_ttm = b.ttm(np.abs(intexp))
    ii = np.where(mask & np.isfinite(intexp_ttm) & (intexp_ttm > 0) & ((asof_date - dts).days <= 550))[0]
    interest_ttm = float(intexp_ttm[ii[-1]]) if len(ii) else 0.0
    idx_rev = np.where(mask & np.isfinite(rev_ttm) & (rev_ttm > 0))[0]
    rev_ttm_last = float(rev_ttm[idx_rev[-1]]) if len(idx_rev) else np.nan
    return {
        "shares_m": shares_m, "cash": cash, "debt": debt, "tax_rate": tax_rate,
        "interest_ttm": interest_ttm, "rev_ttm": rev_ttm_last,
    }


def _load_price_series(ticker: str) -> tuple[pd.Series, str]:
    path = OHLC / f"{ticker}.csv"
    if not path.exists():
        return pd.Series(dtype=float), "daily"
    df = pd.read_csv(path, parse_dates=["Date"]).sort_values("Date")
    if len(df) < 2:
        return pd.Series(dtype=float), "daily"
    step = df["Date"].diff().dt.days.dropna().median()
    kind = "monthly" if step > 20 else "daily"
    col = "Adj Close" if "Adj Close" in df.columns and df["Adj Close"].notna().any() else "Close"
    return df.set_index("Date")[col].astype(float), kind


def _actual_price_at(price_ticker: str, anchor: pd.Timestamp | None) -> float:
    """Unbereinigter Preis am Ankerdatum (Split-Faktoren nach dem Datum rueckgaengig)."""
    path = OHLC / f"{price_ticker}.csv"
    if not path.exists():
        return np.nan
    df = pd.read_csv(path, parse_dates=["Date"]).sort_values("Date")
    if df.empty:
        return np.nan
    use = df[df["Date"] <= anchor] if anchor is not None else df
    if use.empty:
        return np.nan
    row = use.iloc[-1]
    price = float(row["Close"])
    if not np.isfinite(price):
        return np.nan
    sp_path = OUT / "splits.csv"
    if sp_path.exists():
        sp = pd.read_csv(sp_path, parse_dates=["date"])
        st = sp[(sp["ticker"] == price_ticker) & (sp["date"] > row["Date"])]
        for factor in st["split"]:
            price *= float(factor)
    return price


def _beta_vs_market(px: pd.Series, kind: str, anchor: pd.Timestamp | None) -> tuple[float, str]:
    g_path = MARKET / "GSPC.csv"
    if not len(px) or not g_path.exists():
        return np.nan, "no price"
    g = pd.read_csv(g_path, parse_dates=["Date"]).set_index("Date")["Adj Close"].astype(float)
    if anchor is not None:
        px = px[px.index <= anchor]
        g = g[g.index <= anchor]
    if kind == "monthly":
        px = px.groupby([px.index.year, px.index.month]).last()
        px.index = pd.to_datetime([f"{y}-{m:02d}-01" for y, m in px.index])
        g = g.groupby([g.index.year, g.index.month]).last()
        g.index = pd.to_datetime([f"{y}-{m:02d}-01" for y, m in g.index])
        min_obs = 36
    else:
        min_obs = 60
    df = pd.concat([px.rename("s"), g.rename("m")], axis=1).dropna()
    # maximal 5 Jahre Historie (bzw. alles bei monatlichen Reihen)
    if kind != "monthly" and len(df) > 1260:
        df = df.iloc[-1260:]
    ret = df.pct_change().dropna()
    if len(ret) < min_obs:
        return np.nan, f"zu wenige Renditen ({len(ret)})"
    var = ret["m"].var(ddof=1)
    if not np.isfinite(var) or var <= 0:
        return np.nan, "Marktvarianz 0"
    beta = float(ret["s"].cov(ret["m"]) / var)
    if not np.isfinite(beta):
        return np.nan, "beta nan"
    return beta, f"{kind}, n={len(ret)}"


def build_wacc_table(master: pd.DataFrame, price_avail: pd.DataFrame) -> pd.DataFrame:
    sp = pd.read_csv(SUMMARY_SP)
    rf = float(sp["rf"].iloc[0]) if len(sp) else RF_DEFAULT
    erp = float(sp["erp"].iloc[0]) if len(sp) else ERP_DEFAULT
    # Peers fuer Beta-Fallback (KSU/CNW ohne Preishistorie)
    sp_const = pd.read_csv(CONST_SP)[["ticker", "sub_industry"]]
    sp_merge = sp[["ticker", "beta"]].merge(sp_const, on="ticker", how="left")
    rail = sp[sp["ticker"].isin(["UNP", "NSC", "CSX"])]["beta"].dropna()
    truck = sp_merge[sp_merge["sub_industry"].isin(["Trucking", "Air Freight & Logistics", "Marine Shipping"])]["beta"].dropna()
    beta_rail = float(rail.median()) if len(rail) else 1.0
    beta_truck = float(truck.median()) if len(truck) else 1.0
    print(f"Peer-Beta Railroads={beta_rail:.3f} (n={len(rail)}), Trucking/Logistics={beta_truck:.3f} (n={len(truck)})", flush=True)

    rows = []
    for r in master.itertuples(index=False):
        t = r.ticker
        in_sp = sp[sp["ticker"] == t]
        if len(in_sp) and t not in FORCE_WACC:
            row = in_sp.iloc[0]
            rows.append({"ticker": t, "beta": float(row["beta"]), "rf": float(row["rf"]), "erp": float(row["erp"]),
                         "ke": float(row["ke"]), "wacc": float(row["wacc"]), "source": "S&P-500-Modell",
                         "beta_note": "", "price_anchor": ""})
            continue
        anchor = pd.Timestamp(r.wacc_anchor) if isinstance(r.wacc_anchor, str) and r.wacc_anchor else None
        pt = str(r.price_ticker)
        px, kind = _load_price_series(pt)
        beta, note = _beta_vs_market(px, kind, anchor)
        if not np.isfinite(beta):
            beta = beta_rail if t == "KSU" else beta_truck
            note = f"Peer-Median-Fallback ({note})"
        beta = float(np.clip(beta, 0.0, 3.0))
        info = _latest_workbook_info(t, asof=anchor)
        price = _actual_price_at(pt, anchor)
        if not np.isfinite(price):
            price = float(px.iloc[-1]) if len(px) else float("nan")
        if not np.isfinite(price) or not np.isfinite(info["shares_m"]):
            price = float(r.current_price) if np.isfinite(r.current_price) else float("nan")
        shares_m = info["shares_m"]
        mcap = price * shares_m if np.isfinite(price) and np.isfinite(shares_m) else float("nan")
        debt, cash = info["debt"], info["cash"]
        ke = rf + beta * erp
        if debt > 0 and info["interest_ttm"] > 0 and np.isfinite(mcap) and mcap > 0:
            kd = min(info["interest_ttm"] / debt, 0.25)
        else:
            kd = rf + FALLBACK_SPREAD
        v = mcap + debt
        if np.isfinite(v) and v > 0 and np.isfinite(mcap):
            wacc = (mcap / v) * ke + (debt / v) * kd * (1.0 - info["tax_rate"])
        else:
            wacc = ke
        wacc = float(max(wacc, TG + 0.005))
        ke = float(max(ke, TG + 0.005))
        rows.append({"ticker": t, "beta": beta, "rf": rf, "erp": erp, "ke": ke, "wacc": wacc,
                     "source": "berechnet (EDGAR + CAPM)", "beta_note": note,
                     "price_anchor": f"{price:.2f}" if np.isfinite(price) else ""})
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "wacc_table.csv", index=False, encoding="utf-8-sig")
    print(tab[tab.source != "S&P-500-Modell"][["ticker", "beta", "ke", "wacc", "beta_note", "price_anchor"]].round(4).to_string(index=False))
    return tab


# ---------------------------------------------------------------------------
# Historie
# ---------------------------------------------------------------------------

def month_end_grid() -> pd.DatetimeIndex:
    cal = pd.read_csv(MARKET / "DJI.csv", parse_dates=["Date"])["Date"].sort_values()
    cal = pd.DatetimeIndex(cal)
    s = pd.Series(cal, index=cal)
    me = s.groupby([cal.year, cal.month]).max().values
    me = pd.DatetimeIndex(sorted(set(pd.to_datetime(me))))
    return me[me >= pd.Timestamp("2009-08-31")]


def _price_shares_table(master: pd.DataFrame, membership: pd.DataFrame) -> dict[str, float]:
    """Aktienzahl (Mio.) je Ticker: aktueller Stand fuer aktive Titel, sonst EDGAR-Quartal
    zum WACC-Anker bzw. zum letzten Mitgliedschaftsmonat (historische Titel)."""
    last_mem = membership.groupby("ticker")["date"].max()
    out = {}
    for r in master.itertuples(index=False):
        cs = r.current_shares
        if isinstance(cs, (int, float)) and np.isfinite(cs) and cs > 0:
            out[r.ticker] = float(cs) / 1e6
            continue
        anchor = pd.Timestamp(r.wacc_anchor) if isinstance(r.wacc_anchor, str) and r.wacc_anchor else None
        if anchor is None and r.ticker in last_mem.index:
            anchor = pd.Timestamp(last_mem[r.ticker])
        try:
            info = _latest_workbook_info(r.ticker, asof=anchor)
            out[r.ticker] = float(info["shares_m"])
        except Exception as exc:
            print(f"SHARES FAIL {r.ticker}: {exc}", flush=True)
            out[r.ticker] = np.nan
    return out


def _solve_company(row, kvd: bool = False) -> tuple[float, float]:
    """Loest 5J- und 10J-Implied fuer die Modellzeile (ein gemeinsamer Horizont-Loop)."""
    def solve_pair(f) -> tuple[float, float]:
        out = []
        for h in (5, 10):
            try:
                g, st = robust_solve(lambda x, h=h: f(x, h))
                out.append(float(g) if st.startswith("OK") else np.nan)
            except Exception:
                out.append(np.nan)
        return out[0], out[1]

    try:
        model = row.model
        tg = float(row.tg_used) if np.isfinite(row.tg_used) else TG
        if model in ("FCFF/EV (bestehend)", "Target-Margin FCFF/EV"):
            if not (np.isfinite(row.ev_usd_m) and row.ev_usd_m > 0):
                return np.nan, np.nan
        if kvd and model == "FCFF/EV (bestehend)":
            rev, fcfm, target, rate = row.rev_ttm_usd_m, row.fcff_margin, row.ev_usd_m, row.wacc
            if not (np.isfinite(rev) and rev > 0 and np.isfinite(fcfm) and fcfm > 0
                    and np.isfinite(rate) and rate > tg):
                return np.nan, np.nan
            roic_tv = float(row.roic_tv) if np.isfinite(row.roic_tv) and row.roic_tv > 0 else rate
            npm = float(row.nopat_margin) if np.isfinite(row.nopat_margin) and row.nopat_margin > 0 else np.nan
            if not np.isfinite(npm):
                npm = fcfm / max(1.0 - tg / roic_tv, 0.05)
            drag = float(row.j_drag) if np.isfinite(row.j_drag) else 0.0
            return solve_pair(lambda x, h: pv_fcff_kvd(x, rev, fcfm, rate, h, tg, drag, npm, roic_tv) - target)
        if kvd and model == "Target-Margin FCFF/EV":
            rev, m0, mt, rate = row.rev_ttm_usd_m, row.fcff_margin, row.target_margin, row.wacc
            if not (np.isfinite(rev) and rev > 0 and np.isfinite(mt) and np.isfinite(rate) and rate > tg):
                return np.nan, np.nan
            roic_tv = float(row.roic_tv) if np.isfinite(row.roic_tv) and row.roic_tv > 0 else rate
            npm = float(row.nopat_margin) if np.isfinite(row.nopat_margin) and row.nopat_margin > 0 else np.nan
            if not np.isfinite(npm):
                npm = mt / max(1.0 - tg / roic_tv, 0.05)
            drag = float(row.j_drag) if np.isfinite(row.j_drag) else 0.0
            return solve_pair(lambda x, h: target_margin_pv_kvd(x, rev, m0, mt, rate, h, tg, drag, npm, roic_tv) - row.ev_usd_m)
        if model == "FCFF/EV (bestehend)":
            base, target, rate = row.rev_ttm_usd_m * row.fcff_margin, row.ev_usd_m, row.wacc
            if not (np.isfinite(base) and base > 0 and np.isfinite(rate) and rate > tg):
                return np.nan, np.nan
            return solve_pair(lambda x, h: base * pv_factor(x, rate, h, tg) - target)
        if model == "Target-Margin FCFF/EV":
            rev, m0, mt, rate = row.rev_ttm_usd_m, row.fcff_margin, row.target_margin, row.wacc
            if not (np.isfinite(rev) and rev > 0 and np.isfinite(mt) and np.isfinite(rate) and rate > tg):
                return np.nan, np.nan
            return solve_pair(lambda x, h: target_margin_pv(x, rev, m0, mt, rate, h, tg) - row.ev_usd_m)
        if model == "FCFE/Ke (Financials)":
            base, target, rate = row.rev_ttm_usd_m * row.fcfe_margin, row.mcap_usd_m, row.ke
        else:
            base, target, rate = row.payout_avg_usd_m, row.mcap_usd_m, row.ke
        if not (np.isfinite(base) and base > 0 and np.isfinite(rate) and rate > tg):
            return np.nan, np.nan
        return solve_pair(lambda x, h: base * pv_factor(x, rate, h, tg) - target)
    except Exception:
        return np.nan, np.nan


def compute_histories(master: pd.DataFrame, wacc: pd.DataFrame, panel: pd.DataFrame,
                      changes: pd.DataFrame, current: dict[str, list[str]],
                      shares_map: dict[str, float], tg_mode: str = "sector") -> dict[str, pd.DataFrame]:
    mem = Membership(changes, current)
    meta = master.merge(wacc[["ticker", "beta", "rf", "erp", "ke", "wacc"]], on="ticker", how="left")
    meta["shares_m"] = meta["ticker"].map(shares_map)
    meta = meta.set_index("ticker")

    dh.ROOT = ROOT
    dh.OHLC_DIR = OHLC
    dh.SPLITS_FILE = OUT / "splits.csv"
    dh.MIN_COVERAGE = MIN_COVERAGE
    dh.MIN_FCFF_MARGIN = MIN_FCFF_MARGIN
    # Originalticker UND Preisticker laden: historische Aliase (DWDP->DD, KFT->MDLZ)
    # liegen als eigene, aus der Nachfolger-Reihe kopierte CSV in OHLC_DIR.
    px_tickers = sorted(set(master["ticker"]) | set(master["price_ticker"]))
    px = dh.load_prices(px_tickers)
    px_weight = dh.actual_price_matrix(px)
    print(f"Kursmatrix: {px.shape[0]} Tage x {px.shape[1]} Preisreihen", flush=True)

    index_close = {}
    for key, spec in INDEX_SPECS.items():
        df = pd.read_csv(MARKET / spec["file"], parse_dates=["Date"]).set_index("Date")["Close"].sort_index()
        index_close[key] = df

    cutoff = px.index.max()
    grid = month_end_grid()
    print(f"Monatsraster: {len(grid)} Termine {grid[0]:%Y-%m-%d}..{grid[-1]:%Y-%m-%d}", flush=True)

    sp_comp = pd.read_csv(ROOT / "results/sp500/sp500_hybrid_index_company.csv")
    t4 = pd.read_csv(ROOT / "results/sp500/tg_4stage/sp500_tg_4stage_base_company.csv",
                     usecols=["ticker", "tg_4stage", "roic_tv", "nopat_margin", "j_drag"])
    ref = sp_comp[["ticker", "industry_group", "g_sector_tg_pct"]].merge(t4, on="ticker", how="left")
    trans = ref[ref.industry_group.eq("Transportation")]
    miss_defaults = {"g_sector_tg_pct": float(trans.g_sector_tg_pct.median()),
                     "tg_4stage": float(trans.tg_4stage.median()),
                     "roic_tv": float(trans.roic_tv.median()),
                     "nopat_margin": float(trans.nopat_margin.median()),
                     "j_drag": float(trans.j_drag.median())}
    for mt in ("ALK", "CAR", "KEX", "LSTR", "MATX", "R"):
        ref = pd.concat([ref, pd.DataFrame([{ "ticker": mt, "industry_group": "Transportation", **miss_defaults}])], ignore_index=True)
    med = {c: float(ref[c].median()) for c in ("g_sector_tg_pct", "tg_4stage", "roic_tv", "nopat_margin", "j_drag")}
    print(f"TG-Modus: {tg_mode}; Referenztitel: {len(ref)}; Mediane: {med}", flush=True)

    histories: dict[str, list[dict]] = {k: [] for k in INDEX_SPECS}
    snapshots: dict[str, pd.DataFrame] = {}
    tm_log = []
    for d in grid:
        members = {k: mem.at(k, d) for k in ("DJIA", "DJTA", "DJUA")}
        members["DJCA"] = mem.at("DJCA", d)
        union = sorted(set().union(*[members[k] for k in ("DJIA", "DJTA", "DJUA")]))
        if not union:
            continue
        pdate = px.index[px.index <= d].max() if (px.index <= d).any() else pd.NaT
        if pd.isna(pdate):
            continue
        priced = union
        latest_fund = (panel[panel["avail_date"] <= d]
                       .sort_values("avail_date").groupby("ticker", as_index=False).tail(1))
        fund = latest_fund.set_index("ticker")
        rows = []
        for t in priced:
            if t not in meta.index or t not in fund.index or t not in px.columns:
                continue
            m = meta.loc[t]
            if not np.isfinite(m.get("shares_m", np.nan)) or not np.isfinite(m.get("wacc", np.nan)):
                continue
            price = px.at[pdate, t] if t in px.columns else np.nan
            pwu = px_weight.at[pdate, t] if t in px_weight.columns else np.nan
            if not (np.isfinite(price) and price > 0 and np.isfinite(pwu)):
                continue
            f = fund.loc[t]
            rows.append({
                "ticker": t, "name": m["name"], "sector": m["sector"], "price": float(price),
                "price_weight_units": float(pwu), "shares_m": float(m["shares_m"]),
                "beta": float(m["beta"]), "ke": float(m["ke"]), "wacc": float(m["wacc"]),
                "rev_ttm_usd_m": float(f["rev_ttm_usd_m"]), "fcff_margin": float(f["fcff_margin"]),
                "fcfe_margin": float(f["fcfe_margin"]), "payout_avg_usd_m": float(f["payout_avg_usd_m"]),
                "net_debt_usd_m": float(f["net_debt_usd_m"]),
            })
        if not rows:
            continue
        cs = pd.DataFrame(rows)
        cs = cs.merge(ref.drop_duplicates("ticker"), on="ticker", how="left")
        for c, v in med.items():
            cs[c] = pd.to_numeric(cs[c], errors="coerce").fillna(v)
        cs["tg_used"] = (cs["tg_4stage"] if tg_mode == "4stage" else cs["g_sector_tg_pct"] / 100.0)
        cs["mcap_usd_m"] = cs["price"] * cs["shares_m"]
        cs["ev_usd_m"] = cs["mcap_usd_m"] + cs["net_debt_usd_m"]
        isfin = cs["sector"].eq("Financials")
        has_fcff = cs["fcff_margin"].ge(MIN_FCFF_MARGIN) & cs["rev_ttm_usd_m"].gt(0)
        has_fcfe = cs["fcfe_margin"].gt(0) & cs["rev_ttm_usd_m"].gt(0)
        cs["model"] = np.select(
            [~isfin & has_fcff, ~isfin & ~has_fcff, isfin & has_fcfe],
            ["FCFF/EV (bestehend)", "Target-Margin FCFF/EV", "FCFE/Ke (Financials)"],
            default="Shareholder Yield/DDM (Financials)",
        )
        stable = cs[~isfin & cs["fcff_margin"].ge(MIN_FCFF_MARGIN)]
        tm = stable.groupby("sector")["fcff_margin"].mean().to_dict()
        overall = float(stable["fcff_margin"].mean()) if len(stable) else 0.10
        cs["target_margin"] = cs["sector"].map(tm).fillna(overall)
        # Utilities: oft alle unter 2 % FCFF-Marge -> Zielmarge aus positivem Utilities-Pool,
        # sonst Gesamtfallback (dokumentiert).
        util = cs[cs["sector"].eq("Utilities")]
        if len(util) and "Utilities" not in tm:
            pos = util[util["fcff_margin"] > 0]["fcff_margin"]
            if len(pos):
                cs.loc[util.index, "target_margin"] = float(pos.median())
        g5, g10 = zip(*cs.apply(lambda r: _solve_company(r, kvd=(tg_mode == "4stage")), axis=1))
        cs["g5"] = g5
        cs["g10"] = g10
        tm_log.append({"date": d, "overall_target_margin": overall, "n_stable": len(stable),
                       "utilities_target_margin": float(cs.loc[cs.sector.eq("Utilities"), "target_margin"].iloc[0]) if len(util) else np.nan})

        for key, spec in INDEX_SPECS.items():
            mem_k = members[key]
            if not mem_k:
                continue
            if not (index_close[key].index <= d).any():
                continue
            idx_cs = cs[cs["ticker"].isin(mem_k)].copy()
            n_members = len(mem_k)
            n_priced = int(idx_cs["ticker"].nunique())
            if idx_cs.empty:
                continue
            idx_cs["w_all"] = idx_cs["price_weight_units"] / idx_cs["price_weight_units"].sum()
            solved = idx_cs[idx_cs["g5"].notna() & idx_cs["g10"].notna()].copy()
            if solved.empty:
                continue
            solved["w"] = solved["w_all"] / solved["w_all"].sum()
            last_row = {
                "date": d,
                "n_members": n_members,
                "n_priced": n_priced,
                "n_solved": int(len(solved)),
                "member_price_coverage_pct": n_priced / n_members * 100.0 if n_members else np.nan,
                "weight_coverage_pct": float(solved["w_all"].sum() * 100.0),
                "wavg_5y": float((solved["w"] * solved["g5"]).sum()),
                "wavg_10y": float((solved["w"] * solved["g10"]).sum()),
                "median_5y": float(solved["g5"].median()),
                "median_10y": float(solved["g10"].median()),
                "index_close": float(index_close[key].loc[:d].iloc[-1]),
            }
            for mn in MODEL_ORDER:
                last_row[f"w_{mn}"] = float(solved.loc[solved.model == mn, "w"].sum())
            histories[key].append(last_row)
            if d == grid[-1]:
                snap = solved.copy()
                snap["w_solved"] = snap["w"]
                snap["index"] = key
                snapshots[key] = snap

    suffix = "_4stage" if tg_mode == "4stage" else ""
    out = {}
    for key, rows in histories.items():
        h = pd.DataFrame(rows)
        if h.empty:
            continue
        h["date"] = pd.to_datetime(h["date"])
        h = h[h["weight_coverage_pct"] >= MIN_COVERAGE].reset_index(drop=True)
        for hz in (5, 10):
            h[f"ma12_wavg_{hz}y"] = h[f"wavg_{hz}y"].rolling(12, min_periods=6).mean()
            h[f"delta_avg_{hz}y"] = h[f"wavg_{hz}y"] - h[f"ma12_wavg_{hz}y"]
        for k in (1, 3, 6, 12):
            h[f"fwd_{k}m"] = h["index_close"].shift(-k) / h["index_close"] - 1.0
        out[key] = h
        hist_name = INDEX_SPECS[key]["hist"]
        h.to_csv(RES / f"{hist_name}_reverse_dcf_history{suffix}.csv", index=False, encoding="utf-8-sig")
        if key in snapshots:
            snapshots[key].to_csv(RES / f"{hist_name}_latest_company{suffix}.csv", index=False, encoding="utf-8-sig")
        print(f"{key}: {len(h)} Monate {h.date.min():%Y-%m-%d}..{h.date.max():%Y-%m-%d} | "
              f"Abdeckung Ø {h.weight_coverage_pct.mean():.1f} % | gelöst Ø {h.n_solved.mean():.1f} | "
              f"Delta5 zuletzt {h.delta_avg_5y.iloc[-1] * 100:+.2f} pp | Delta10 {h.delta_avg_10y.iloc[-1] * 100:+.2f} pp", flush=True)
    pd.DataFrame(tm_log).to_csv(RES / f"target_margin_history{suffix}.csv", index=False, encoding="utf-8-sig")
    return out


def write_coverage(histories: dict[str, pd.DataFrame]) -> None:
    rows = []
    for key, h in histories.items():
        rows.append({
            "index": key, "label": INDEX_SPECS[key]["label"], "n_months": int(len(h)),
            "start_date": h["date"].min().date().isoformat(), "end_date": h["date"].max().date().isoformat(),
            "avg_members": float(h["n_members"].mean()), "min_members": int(h["n_members"].min()),
            "avg_solved": float(h["n_solved"].mean()), "min_solved": int(h["n_solved"].min()),
            "avg_weight_coverage_pct": float(h["weight_coverage_pct"].mean()),
            "min_weight_coverage_pct": float(h["weight_coverage_pct"].min()),
            "avg_member_price_coverage_pct": float(h["member_price_coverage_pct"].mean()),
            "min_member_price_coverage_pct": float(h["member_price_coverage_pct"].min()),
        })
    pd.DataFrame(rows).to_csv(RES / "coverage_summary.csv", index=False, encoding="utf-8-sig")
    gaps = [
        ("CNW", "DJTA", "2014-10..2015-09", "keine frei verfuegbare Preishistorie; Titel nicht geloest"),
        ("KSU", "DJTA", "2014-10..2021-11", "keine frei verfuegbare Preishistorie; Titel nicht geloest"),
        ("AES", "DJUA", "2014-10..2024-10", "EDGAR-companyfacts ohne Debt-Tags (nur dimensionierte Angaben); EV nicht bilanzierbar; Preis erst ab 2016-12 (Monatsdaten)"),
        ("FDXF", "DJTA", "2026-06..2026-12", "EDGAR-companyfacts erst seit Spin-off (9 Umsatzfakten); kein TTM-Fenster; nicht geloest"),
        ("EXPD", "DJTA", "alle Monate", "keine Debt-Tags (faktisch schuldenfrei); Net Debt = -Cash als dokumentierte Annahme"),
        ("JPM", "DJIA", "alle Monate", "keine Debt-Tags in EDGAR-companyfacts; Modell Shareholder Yield/DDM braucht kein EV; geloest"),
        ("WBA", "DJIA", "2015-08..2025-08", "nur Monatskurse via stockanalysis-API (10-Jahres-Limit); fuer Monatshistorie ausreichend"),
        ("AXP/DIS/XOM", "DJIA", "2009..2017/2018", "EDGAR-companyfacts-Umsatzreihen beginnen erst 2016/2017/2018; fruehe Monate nicht geloest"),
        ("CAT/GE/RTX/TRV", "DJIA", "einzelne Jahre 2009..2016", "fehlende Debt-Tags in einzelnen Quartalen; Finanztitel (TRV) bleiben ueber FCFE/DDM geloest"),
    ]
    pd.DataFrame(gaps, columns=["ticker", "index", "period", "issue"]).to_csv(
        RES / "data_gaps.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(rows).round(2).to_string(index=False), flush=True)


def validate_vs_existing(histories: dict[str, pd.DataFrame]) -> None:
    old_path = ROOT / "results/dow/dow_reverse_dcf_history.csv"
    if "DJIA" not in histories or not old_path.exists():
        return
    old = pd.read_csv(old_path, parse_dates=["date"])
    new = histories["DJIA"]
    m = old.merge(new, on="date", suffixes=("_old", "_new"))
    if m.empty:
        return
    rows = []
    for hz in (5, 10):
        a, b_ = m[f"delta_avg_{hz}y_old"], m[f"delta_avg_{hz}y_new"]
        ok = a.notna() & b_.notna()
        rows.append({
            "horizon_y": hz, "n_overlap": int(ok.sum()),
            "corr_delta": float(a[ok].corr(b_[ok])),
            "mean_abs_diff_pp": float((a[ok] - b_[ok]).abs().mean() * 100),
            "max_abs_diff_pp": float((a[ok] - b_[ok]).abs().max() * 100),
            "old_last_date": str(old["date"].max().date()), "new_last_date": str(new["date"].max().date()),
        })
    pd.DataFrame(rows).to_csv(RES / "history_validation.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-workbooks", action="store_true")
    parser.add_argument("--skip-panel", action="store_true")
    parser.add_argument("--tg-mode", choices=["sector", "4stage"], default="sector",
                        help="sector = GICS-Level-2-Sektor-TG (Default); 4stage = 4-Stufen-KI-Base")
    args = parser.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    master = pd.read_csv(OUT / "ticker_master.csv")
    price_avail = pd.read_csv(OUT / "price_availability.csv")
    changes, current, _, _, _, _ = load_membership_inputs()

    if args.skip_workbooks and (OUT / "financials_manifest.csv").exists():
        mf = pd.read_csv(OUT / "financials_manifest.csv")
    else:
        mf = build_workbooks(master)
    cutoff = pd.read_csv(MARKET / "DJI.csv", parse_dates=["Date"])["Date"].max()
    if args.skip_panel and (OUT / "history_ttm_panel.pkl").exists():
        with open(OUT / "history_ttm_panel.pkl", "rb") as f:
            panel = pickle.load(f)
    else:
        panel = build_panel(mf, cutoff)
    wacc = build_wacc_table(master, price_avail)
    membership = pd.read_csv(OUT / "membership_monthly.csv", parse_dates=["date"])
    shares_map = _price_shares_table(master, membership)
    histories = compute_histories(master, wacc, panel, changes, current, shares_map, args.tg_mode)
    if args.tg_mode == "sector":
        write_coverage(histories)
        validate_vs_existing(histories)
    print("Fertig:", RES)


if __name__ == "__main__":
    main()
