#!/usr/bin/env python3
"""Vorbereitung der Dow-Jones-Familie (DJIA, DJTA, DJUA, DJCA).

Erzeugt:
- Punkt-in-Zeit-Mitgliedschaften aus `dow_jones_composite_changes.csv` und den
  aktuellen TradingView-Konstituenten (DJIA: bestehende Liste).
- Ticker-Master mit GICS-Sektor, SEC-CIK und Preis-Ticker (Historische Reihen
  wie DD/DWDP oder KFT nutzen die Nachfolger-Preisserie).
- SEC-EDGAR-Companyfacts (`data/dow_family/edgar/`).
- Tageskurse via yfinance + Monatskurse fuer delistete Titel ohne Yahoo-Reihe
  (WBA, AES via stockanalysis.com-API).
- Indexstaende (^DJI, ^DJT, ^DJU, ^DJA), S&P 500 (^GSPC) und 3M-T-Bill-Rendite (^IRX)
  fuer Beta/Outcomes und risikofreien Zins.

Datenluecken werden nicht erfunden: CNW (Con-way, bis 2015) und KSU (Kansas
City Southern, bis 2021) haben keine frei verfuegbare Preishistorie; AES fehlt
vor 2016-12 (stockanalysis-API-Limit 10 Jahre).
"""
from __future__ import annotations

import re
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
CONS_DIR = ROOT / "data/constituents"
OUT = ROOT / "data/dow_family"
EDGAR_DIR = OUT / "edgar"
OHLC_DIR = OUT / "yfinance_ohlc"
MARKET_DIR = OUT / "market"

SEC_HEADERS = {
    "User-Agent": "Reverse-DCF-Research research@example.com",
    "Accept-Encoding": "gzip, deflate",
}

INDEX_FILES = {
    "DJIA": ("^DJI", "DJI.csv"),
    "DJTA": ("^DJT", "DJT.csv"),
    "DJUA": ("^DJU", "DJU.csv"),
    "DJCA": ("^DJA", "DJA.csv"),
}

INDEX_FULL = {
    "DJIA": "Dow Jones Industrial Average",
    "DJTA": "Dow Jones Transportation Average",
    "DJUA": "Dow Jones Utility Average",
}

START = {
    "DJIA": pd.Timestamp("2009-08-31"),
    "DJTA": pd.Timestamp("2014-10-01"),
    "DJUA": pd.Timestamp("2014-10-01"),
}

NAME2TICKER = {
    "Alphabet Inc.": "GOOGL",
    "Verizon Communications Inc.": "VZ",
    "Nvidia Corporation": "NVDA",
    "Intel Corporation": "INTC",
    "The Sherwin-Williams Company": "SHW",
    "Dow Inc.": "DOW",
    "Amazon.com Inc.": "AMZN",
    "Walgreens Boots Alliance Inc.": "WBA",
    "Honeywell International Inc.": "HON",
    "Raytheon Technologies Corporation": "RTX",
    "Amgen Inc.": "AMGN",
    "Pfizer Inc.": "PFE",
    "Salesforce Inc.": "CRM",
    "Exxon Mobil Corporation": "XOM",
    "DowDuPont Inc.": "DWDP",
    "E.I. du Pont de Nemours & Company": "DD",
    "General Electric Company": "GE",
    "Apple Inc.": "AAPL",
    "AT&T Inc.": "T",
    "UnitedHealth Group Incorporated": "UNH",
    "Kraft Foods Inc.": "KFT",
    "Cisco Systems Inc.": "CSCO",
    "The Travelers Companies Inc.": "TRV",
    "Nike Inc.": "NKE",
    "Alcoa Inc.": "AA",
    "The Goldman Sachs Group Inc.": "GS",
    "Bank of America Corporation": "BAC",
    "Visa Inc.": "V",
    "Hewlett-Packard Company": "HPQ",
    "American Water Works Company Inc.": "AWK",
    "Williams Companies Inc.": "WMB",
    "Sempra Energy": "SRE",
    "PG&E Corporation": "PCG",
    "Atmos Energy Corporation": "ATO",
    "CenterPoint Energy Inc.": "CNP",
    "Xcel Energy Inc.": "XEL",
    "NiSource Inc.": "NI",
    "Vistra Corp.": "VST",
    "The AES Corporation": "AES",
    "Avis Budget Group Inc.": "CAR",
    "GATX Corporation": "GATX",
    "American Airlines Group Inc.": "AAL",
    "Con-way Inc.": "CNW",
    "Old Dominion Freight Line Inc.": "ODFL",
    "Kansas City Southern": "KSU",
    "Uber Technologies Inc.": "UBER",
    "JetBlue Airways Corporation": "JBLU",
    "FedEx Freight Holding Company Inc.": "FDXF",
    "Alaska Air Group Inc.": "ALK",
    "Kirby Corporation": "KEX",
    "AMR Corporation": "AMR",
    "Overseas Shipholding Group Inc.": "OSG",
    "General Motors Corporation": "GM",
    "Citigroup Inc.": "C",
}

# CIKs fuer historische/delistete Gesellschaften und abweichende Rechtsnachfolger.
CIK_OVERRIDE = {
    "AA": "0000004281",    # Alcoa Inc. (bis 2016; neues Alcoa Corp. ist 1675149)
    "BAC": "0000070858",
    "HPQ": "0000047217",
    "KFT": "0001103982",   # Kraft Foods Inc. / Mondelez (Rechtsnachfolger)
    "DD": "0000030554",    # E.I. du Pont de Nemours (EIDP, Alt-DuPont)
    "DWDP": "0001666700",  # DowDuPont / DuPont de Nemours
    "T": "0000732717",
    "GE": "0000040545",
    "PFE": "0000078003",
    "XOM": "0000034088",   # Exxon Mobil Corporation (nicht Holdings-CIK 2115436)
    "RTX": "0000101829",   # RTX / United Technologies
    "INTC": "0000050863",
    "DOW": "0001751788",
    "WBA": "0001618921",
    "VZ": "0000732712",
    "CNW": "0000023675",
    "KSU": "0000054480",
    "JBLU": "0001158463",
    "AAL": "0000006201",
    "AES": "0000874761",
    "PCG": "0001004980",
    "CNP": "0001130310",
    "NI": "0001111711",
}

# Preis-Reihe fuer historische Mitglieder ohne eigene durchgehende Yahoo-Reihe.
PRICE_TICKER = {
    "DWDP": "DD",   # DowDuPont (2017-2019) liegt auf der DD-Linie
    "KFT": "MDLZ",  # Kraft Foods Inc. (bis 2012) auf der Mondelez-Linie
}

SECTOR_OVERRIDE = {
    "AA": "Materials",
    "BAC": "Financials",
    "HPQ": "Information Technology",
    "KFT": "Consumer Staples",
    "DD": "Materials",
    "DWDP": "Materials",
    "T": "Communication Services",
    "GE": "Industrials",
    "PFE": "Health Care",
    "XOM": "Energy",
    "RTX": "Industrials",
    "INTC": "Information Technology",
    "DOW": "Materials",
    "WBA": "Consumer Staples",
    "VZ": "Communication Services",
    "CNW": "Industrials",
    "KSU": "Industrials",
    "JBLU": "Industrials",
    "AAL": "Industrials",
    "AES": "Utilities",
    "PCG": "Utilities",
    "CNP": "Utilities",
    "NI": "Utilities",
    "GATX": "Industrials",
    "CAR": "Financials",
}

# Abweichende Preisfenster fuer WACC-Anker (Titel, die auf einer durchlaufenden
# Nachfolger-Reihe liegen, aber zu einem frueheren Zeitpunkt im Index waren).
WACC_ANCHOR = {
    "DD": "2017-08-31",
    "DWDP": "2019-04-01",
    "KFT": "2012-09-20",
    "AA": "2013-09-19",
}

NAME_OVERRIDE = {
    "DD": "E.I. du Pont de Nemours & Company (DuPont)",
    "DWDP": "DowDuPont Inc.",
    "KFT": "Kraft Foods Inc.",
    "AA": "Alcoa Inc.",
    "RTX": "Raytheon Technologies Corporation",
    "CNW": "Con-way Inc.",
    "KSU": "Kansas City Southern",
    "CAR": "Avis Budget Group Inc.",
    "AAL": "American Airlines Group Inc.",
    "JBLU": "JetBlue Airways Corporation",
    "PCG": "PG&E Corporation",
    "CNP": "CenterPoint Energy Inc.",
    "NI": "NiSource Inc.",
    "AES": "The AES Corporation",
    "WBA": "Walgreens Boots Alliance Inc.",
}


def clean_name(value: str) -> str:
    return re.sub(r"\s*\([^)]*\)\s*$", "", str(value)).strip()


def load_changes() -> pd.DataFrame:
    path = CONS_DIR / "dow_jones_composite_changes.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, encoding="utf-8-sig", parse_dates=["Datum"])
    df["new_ticker"] = df["Neuaufnahme"].map(lambda x: NAME2TICKER.get(clean_name(x)))
    df["old_ticker"] = df["Herausnahme"].map(lambda x: NAME2TICKER.get(clean_name(x)))
    # Vor 2009 liegende Changes sind fuer die Historie (EDGAR ab 2008) nicht relevant.
    relevant = df["Datum"] > pd.Timestamp("2009-08-31")
    missing = df[relevant & (df["new_ticker"].isna() | df["old_ticker"].isna())]
    if len(missing):
        raise RuntimeError(f"Unmapped names in changes: {missing[['Datum', 'Neuaufnahme', 'Herausnahme']]}")
    return df.sort_values("Datum").reset_index(drop=True)


def load_current() -> tuple[dict[str, list[dict]], dict[str, dict]]:
    info: dict[str, dict] = {}
    members: dict[str, list[str]] = {}

    dow = pd.read_csv(CONS_DIR / "dow_constituents.csv")
    djia = []
    for r in dow.itertuples(index=False):
        t = str(r.ticker)
        members.setdefault("DJIA", []).append(t)
        info[t] = {
            "ticker": t,
            "name": str(r.name),
            "sector": str(r.sector),
            "price_now": float(r.price_usd) if pd.notna(r.price_usd) else np.nan,
            "shares": float(r.shares_outstanding) if pd.notna(r.shares_outstanding) else np.nan,
            "market_cap": float(r.market_cap_usd) if pd.notna(r.market_cap_usd) else np.nan,
        }
        djia.append(t)

    for key, fname, sector in [
        ("DJTA", "dow_transportation_constituents.csv", "Industrials"),
        ("DJUA", "dow_utility_constituents.csv", "Utilities"),
    ]:
        tv = pd.read_csv(CONS_DIR / fname)
        for r in tv.itertuples(index=False):
            t = str(r.ticker)
            price = float(r.price) if pd.notna(r.price) else np.nan
            mcap = float(r.market_cap_basic) if pd.notna(r.market_cap_basic) else np.nan
            sec = SECTOR_OVERRIDE.get(t, sector)
            if t == "CAR":
                sec = "Financials"
            info[t] = {
                "ticker": t,
                "name": str(r.name),
                "sector": sec,
                "price_now": price,
                "shares": (mcap / price) if price and np.isfinite(price) and np.isfinite(mcap) else np.nan,
                "market_cap": mcap,
            }
            members.setdefault(key, []).append(t)

    # DJCA = Vereinigung der drei Teilindizes (65 Titel)
    djca = list(dict.fromkeys(members["DJIA"] + members["DJTA"] + members["DJUA"]))
    if len(djca) != 65:
        raise RuntimeError(f"DJCA union expected 65, got {len(djca)}")
    members["DJCA"] = djca
    return members, info


def build_membership(changes: pd.DataFrame, current: dict[str, list[str]]) -> pd.DataFrame:
    """Rekonstruiere die Mitgliedschaft ab START durch Rueckwaertsanwendung der Changes."""
    membership: dict[str, set[str]] = {}
    for key in ("DJIA", "DJTA", "DJUA"):
        start = START[key]
        m = set(current[key])
        ev = changes[(changes["Teilindex"] == INDEX_FULL[key]) & (changes["Datum"] > start)]
        for _, r in ev.sort_values("Datum", ascending=False).iterrows():
            new, old = r["new_ticker"], r["old_ticker"]
            if new not in m:
                raise RuntimeError(f"{key}: {new} fehlt rueckwaerts am {r['Datum'].date()}")
            m.remove(new)
            m.add(old)
        expected = {"DJIA": 30, "DJTA": 20, "DJUA": 15}[key]
        if len(m) != expected:
            raise RuntimeError(f"{key}: {len(m)} statt {expected} Mitglieder am {start.date()}")
        membership[key] = m

    # Forward-Pruefung: jede Aenderung muss genau einen Tausch bewirken.
    rows = []
    for key in ("DJIA", "DJTA", "DJUA"):
        start = START[key]
        m = set(membership[key])
        expected = {"DJIA": 30, "DJTA": 20, "DJUA": 15}[key]
        ev = changes[(changes["Teilindex"] == INDEX_FULL[key]) & (changes["Datum"] > start)].sort_values("Datum")
        for dt, group in ev.groupby("Datum"):
            for _, r in group.iterrows():
                new, old = r["new_ticker"], r["old_ticker"]
                if new in m or old not in m:
                    raise RuntimeError(f"{key}: inkonsistenter Tausch am {dt.date()}: {old}->{new}")
                m.remove(old)
                m.add(new)
            if len(m) != expected:
                raise RuntimeError(f"{key}: {len(m)} Mitglieder nach {dt.date()}")
        if m != set(current[key]):
            raise RuntimeError(f"{key}: Endmitglieder weichen von TradingView/aktuell ab")

        # monatliche Mitgliedschaften (jeweils nach allen Changes <= Monatsende)
        dates = pd.date_range(start=start, end=pd.Timestamp("2026-12-31"), freq="ME")
        cur = set(membership[key])
        ev = changes[(changes["Teilindex"] == INDEX_FULL[key]) & (changes["Datum"] > start)].sort_values("Datum")
        ev_idx = 0
        records = []
        for d in dates:
            while ev_idx < len(ev) and ev.iloc[ev_idx]["Datum"] <= d:
                r = ev.iloc[ev_idx]
                cur.remove(r["old_ticker"])
                cur.add(r["new_ticker"])
                ev_idx += 1
            for t in sorted(cur):
                records.append({"date": d, "index": key, "ticker": t})
        rows.extend(records)

    monthly = pd.DataFrame(rows)
    # Composite erst ab 2014-10 (alle drei Teilindizes vollstaendig)
    cut = pd.Timestamp("2014-10-01")
    parts = [monthly[monthly["index"] == k] for k in ("DJIA", "DJTA", "DJUA")]
    wide = pd.concat(parts).pivot_table(index="date", columns="index", values="ticker", aggfunc=lambda x: set(x))
    comp_rows = []
    for d, r in wide.iterrows():
        if d < cut:
            continue
        if not all(isinstance(r.get(k), set) and len(r[k]) > 0 for k in ("DJIA", "DJTA", "DJUA")):
            continue
        for t in sorted(r["DJIA"] | r["DJTA"] | r["DJUA"]):
            comp_rows.append({"date": d, "index": "DJCA", "ticker": t})
    monthly = pd.concat([monthly, pd.DataFrame(comp_rows)], ignore_index=True)
    monthly = monthly.sort_values(["index", "date", "ticker"]).reset_index(drop=True)
    return monthly


def sec_cik_map() -> dict[str, str]:
    r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=SEC_HEADERS, timeout=60)
    r.raise_for_status()
    return {v["ticker"]: str(v["cik_str"]).zfill(10) for v in r.json().values()}


def build_ticker_master(changes: pd.DataFrame, current_info: dict[str, dict], membership: pd.DataFrame) -> pd.DataFrame:
    tickers = sorted(membership["ticker"].unique())
    names = {}
    for _, r in changes.iterrows():
        names.setdefault(NAME2TICKER.get(clean_name(r["Neuaufnahme"]), ""), clean_name(r["Neuaufnahme"]))
        names.setdefault(NAME2TICKER.get(clean_name(r["Herausnahme"]), ""), clean_name(r["Herausnahme"]))
    cik_map = sec_cik_map()
    rows = []
    for t in tickers:
        base = current_info.get(t, {})
        cik = CIK_OVERRIDE.get(t) or cik_map.get(t)
        if not cik:
            raise RuntimeError(f"Kein CIK fuer {t}")
        sector = SECTOR_OVERRIDE.get(t, base.get("sector"))
        if not sector:
            raise RuntimeError(f"Kein Sektor fuer {t}")
        rows.append({
            "ticker": t,
            "name": NAME_OVERRIDE.get(t, base.get("name") or names.get(t, t)),
            "sector": sector,
            "cik": cik,
            "price_ticker": PRICE_TICKER.get(t, t),
            "wacc_anchor": WACC_ANCHOR.get(t, ""),
            "current_price": base.get("price_now", np.nan),
            "current_shares": base.get("shares", np.nan),
            "current_market_cap": base.get("market_cap", np.nan),
        })
    master = pd.DataFrame(rows)
    # Aktuellen Namen aus Changes praezisieren, wo vorhanden
    for i, r in master.iterrows():
        if r["ticker"] in current_info and r["ticker"] not in NAME_OVERRIDE:
            master.at[i, "name"] = current_info[r["ticker"]]["name"]
    return master


def fetch_edgar(master: pd.DataFrame) -> None:
    EDGAR_DIR.mkdir(parents=True, exist_ok=True)
    old_edgar = ROOT / "data/dow/edgar"
    for r in master.itertuples(index=False):
        out = EDGAR_DIR / f"{r.ticker}.json"
        if out.exists() and out.stat().st_size > 1000:
            continue
        legacy = old_edgar / f"{r.ticker}.json"
        if legacy.exists() and legacy.stat().st_size > 1000:
            try:
                out.symlink_to(legacy)
                continue
            except FileExistsError:
                continue
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{r.cik}.json"
        for attempt in range(3):
            try:
                resp = requests.get(url, headers=SEC_HEADERS, timeout=120)
                resp.raise_for_status()
                out.write_bytes(resp.content)
                print(f"EDGAR {r.ticker:5s} CIK {r.cik} {len(resp.content):,} bytes", flush=True)
                break
            except Exception as exc:
                print(f"EDGAR retry {r.ticker}: {exc}", flush=True)
                time.sleep(2 + attempt * 2)
        else:
            print(f"EDGAR FAIL {r.ticker}", flush=True)
        time.sleep(0.12)


def _save_yf(df: pd.DataFrame, ticker: str, out_dir: Path | None = None) -> None:
    cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Stock Splits"]
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[[c for c in cols if c in df.columns]].dropna(subset=["Close"])
    if df.empty:
        return
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    (out_dir or OHLC_DIR).mkdir(parents=True, exist_ok=True)
    df.to_csv((out_dir or OHLC_DIR) / f"{ticker}.csv", index_label="Date")


def fetch_prices(master: pd.DataFrame) -> None:
    OHLC_DIR.mkdir(parents=True, exist_ok=True)
    price_tickers = sorted(master["price_ticker"].unique())
    # Sonderfaelle: WBA/AES ueber stockanalysis (Yahoo hat keine Historie mehr)
    special = {"WBA", "AES"}
    yf_tickers = [t for t in price_tickers if t not in special and t not in {"CNW", "KSU"}]
    end = "2026-12-24"
    for chunk in [yf_tickers[i:i + 15] for i in range(0, len(yf_tickers), 15)]:
        raw = yf.download(chunk, start="2009-01-01", end=end, interval="1d", group_by="ticker",
                          auto_adjust=False, actions=True, threads=True, progress=False)
        for t in chunk:
            if isinstance(raw.columns, pd.MultiIndex):
                if t not in raw.columns.get_level_values(0):
                    print("OHLC MISSING", t, flush=True)
                    continue
                df = raw[t]
            else:
                df = raw
            _save_yf(df.copy(), t)
            print(f"OHLC {t:5s} {len(df):5d}", flush=True)
        time.sleep(0.5)

    # Delistete Titel: Monatsdaten via stockanalysis-API (10-Jahres-Limit)
    H = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36",
         "Accept": "application/json"}
    for t in ("WBA", "AES"):
        url = f"https://stockanalysis.com/api/symbol/s/{t.lower()}/history?range=10Y&period=Monthly"
        try:
            r = requests.get(url, headers=H, timeout=30)
            data = r.json().get("data") or []
            if not data:
                print("STOCKANALYSIS EMPTY", t, flush=True)
                continue
            df = pd.DataFrame(data)
            df["Date"] = pd.to_datetime(df["t"])
            df = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "a": "Adj Close", "v": "Volume"})
            df = df.sort_values("Date")[["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]]
            df.to_csv(OHLC_DIR / f"{t}.csv", index=False)
            print(f"STOCKANALYSIS {t} {len(df)} {df['Date'].min():%Y-%m-%d}..{df['Date'].max():%Y-%m-%d}", flush=True)
        except Exception as exc:
            print("STOCKANALYSIS FAIL", t, exc, flush=True)

    # Nachfolger-Preisserie kopieren
    for t, src in PRICE_TICKER.items():
        src_path = OHLC_DIR / f"{src}.csv"
        if src_path.exists():
            shutil.copyfile(src_path, OHLC_DIR / f"{t}.csv")
            print(f"COPY {t} <- {src}", flush=True)

    # Splits aus yfinance-Daten (nur eigene Reihen; Kopien erben Splits)
    split_rows = []
    for t in sorted(set(yf_tickers) | set(PRICE_TICKER.values())):
        path = OHLC_DIR / f"{t}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if "Stock Splits" not in df.columns:
            continue
        sp = df[pd.to_numeric(df["Stock Splits"], errors="coerce").fillna(0) != 0]
        for _, r in sp.iterrows():
            split_rows.append({"ticker": t, "date": pd.to_datetime(r["Date"]).date().isoformat(),
                               "split": float(r["Stock Splits"])})
    splits = pd.DataFrame(split_rows, columns=["ticker", "date", "split"])
    for t, src in PRICE_TICKER.items():
        if src in set(splits["ticker"]):
            extra = splits[splits["ticker"] == src].copy()
            extra["ticker"] = t
            splits = pd.concat([splits, extra], ignore_index=True)
    splits = splits.drop_duplicates(["ticker", "date"]).sort_values(["ticker", "date"])
    splits.to_csv(OUT / "splits.csv", index=False)
    print(f"SPLITS {len(splits)} rows", flush=True)


def fetch_indices() -> None:
    MARKET_DIR.mkdir(parents=True, exist_ok=True)
    symbols = [v[0] for v in INDEX_FILES.values()] + ["^GSPC", "^IRX"]
    raw = yf.download(symbols, start="1990-01-01", end="2026-12-24", interval="1d",
                      group_by="ticker", auto_adjust=False, actions=False, threads=True, progress=False)
    for key, (sym, fname) in INDEX_FILES.items():
        if isinstance(raw.columns, pd.MultiIndex):
            df = raw[sym].copy() if sym in raw.columns.get_level_values(0) else pd.DataFrame()
        else:
            df = raw.copy()
        if df.empty:
            print("INDEX MISSING", sym, flush=True)
            continue
        _save_yf(df, fname[:-4], MARKET_DIR)
        print(f"INDEX {key} {len(df)} {df.index.min():%Y-%m-%d}..{df.index.max():%Y-%m-%d}", flush=True)
    if isinstance(raw.columns, pd.MultiIndex):
        df = raw["^GSPC"].copy() if "^GSPC" in raw.columns.get_level_values(0) else pd.DataFrame()
    else:
        df = raw.copy()
    if not df.empty:
        _save_yf(df, "GSPC", MARKET_DIR)
        print(f"INDEX SP500 {len(df)}", flush=True)
    if isinstance(raw.columns, pd.MultiIndex):
        df = raw["^IRX"].copy() if "^IRX" in raw.columns.get_level_values(0) else pd.DataFrame()
    else:
        df = pd.DataFrame()
    if not df.empty:
        _save_yf(df, "IRX", MARKET_DIR)
        print(f"TBILL ^IRX {len(df)}", flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    changes = load_changes()
    current, current_info = load_current()
    membership = build_membership(changes, current)
    membership.to_csv(OUT / "membership_monthly.csv", index=False)
    print(f"Mitgliedschaften: {membership.groupby('index')['date'].agg(['min', 'max']).to_string()}")
    master = build_ticker_master(changes, current_info, membership)
    master.to_csv(OUT / "ticker_master.csv", index=False)
    print(f"Ticker: {len(master)} ({master['price_ticker'].nunique()} Preisreihen)")
    fetch_indices()
    fetch_edgar(master)
    fetch_prices(master)
    # Verfuegbarkeit dokumentieren
    rows = []
    for r in master.itertuples(index=False):
        p = OHLC_DIR / f"{r.price_ticker}.csv"
        if p.exists():
            df = pd.read_csv(p, parse_dates=["Date"])
            rows.append({"ticker": r.ticker, "price_ticker": r.price_ticker, "available": True,
                         "rows": len(df), "first": df["Date"].min().date(), "last": df["Date"].max().date()})
        else:
            rows.append({"ticker": r.ticker, "price_ticker": r.price_ticker, "available": False,
                         "rows": 0, "first": "", "last": ""})
    avail = pd.DataFrame(rows)
    avail.to_csv(OUT / "price_availability.csv", index=False)
    print(avail[~avail["available"]].to_string(index=False))
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
