#!/usr/bin/env python3
"""MSCI World: iShares-XLS parsen, S&P-500-Titel matchen und Nicht-S&P-Symbole validieren.

Outputs:
- data/constituents/msci_world_constituents.csv
- data/msci_world/profile_cache.json
- data/msci_world/pplx_meta/<SYMBOL>.json
- data/msci_world/prepare_report.json

Die Perplexity-Endpunkte profile/quote/financials funktionieren ohne Cookie,
sofern die minimalen App-Header gesetzt sind. Die XLSX-Downloads laufen separat
in fetch_msci_world_pplx.py (ohne das US-spezifische useV3).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import difflib
import json
import re
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from lxml import etree

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
XLS_DEFAULT = ROOT / "data/msci_world/iShares-Core-MSCI-World-UCITS-ETF_fund.xls"
if not XLS_DEFAULT.exists():
    XLS_DEFAULT = WORKSPACE / "iShares-Core-MSCI-World-UCITS-ETF_fund.xls"
SP_HYBRID = ROOT / "results/sp500/sp500_hybrid_index_company.csv"
SP_MACRO = ROOT / "results/multifactor_macro/sp500_multifactor_macro_company.csv"

DATA_DIR = ROOT / "data/msci_world"
META_DIR = DATA_DIR / "pplx_meta"
CACHE_FILE = DATA_DIR / "profile_cache.json"
OUT_FILE = ROOT / "data/constituents/msci_world_constituents.csv"
REPORT_FILE = DATA_DIR / "prepare_report.json"

SS = "urn:schemas-microsoft-com:office:spreadsheet"
NS = {"ss": SS}
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36"
)
HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "*/*",
    "Referer": "https://www.perplexity.ai/",
    "Accept-Language": "en-US,en;q=0.9",
    "x-app-apiclient": "default",
    "x-app-apiversion": "2.18",
}
BASE = "https://www.perplexity.ai"
LOCAL = threading.local()
LOCK = threading.Lock()

SECTOR_EN = {
    "Industrie": "Industrials",
    "Finanzwesen": "Financials",
    "IT": "Information Technology",
    "Zyklische Konsumgüter": "Consumer Discretionary",
    "Gesundheitsversorgung": "Health Care",
    "Materialien": "Materials",
    "Nichtzyklische Konsumgüter": "Consumer Staples",
    "Versorger": "Utilities",
    "Kommunikation": "Communication Services",
    "Energie": "Energy",
    "Immobilien": "Real Estate",
}

ISO2_TO_ISO3 = {
    "AU": "AUS", "AT": "AUT", "BE": "BEL", "CA": "CAN", "DK": "DNK",
    "FI": "FIN", "FR": "FRA", "DE": "DEU", "HK": "HKG", "IE": "IRL",
    "IL": "ISR", "IT": "ITA", "JP": "JPN", "NL": "NLD", "NZ": "NZL",
    "NO": "NOR", "PT": "PRT", "SG": "SGP", "ES": "ESP", "SE": "SWE",
    "CH": "CHE", "GB": "GBR", "US": "USA",
}
COUNTRY_NAME = {
    "AUS": "Australia", "AUT": "Austria", "BEL": "Belgium", "CAN": "Canada",
    "DNK": "Denmark", "FIN": "Finland", "FRA": "France", "DEU": "Germany",
    "HKG": "Hong Kong", "IRL": "Ireland", "ISR": "Israel", "ITA": "Italy",
    "JPN": "Japan", "NLD": "Netherlands", "NZL": "New Zealand",
    "NOR": "Norway", "PRT": "Portugal", "SGP": "Singapore", "ESP": "Spain",
    "SWE": "Sweden", "CHE": "Switzerland", "GBR": "United Kingdom", "USA": "United States",
}
CCY_TO_ISO3 = {
    "USD": "USA", "EUR": "DEU", "JPY": "JPN", "GBP": "GBR", "CHF": "CHE",
    "CAD": "CAN", "AUD": "AUS", "SEK": "SWE", "DKK": "DNK", "NOK": "NOR",
    "HKD": "HKG", "SGD": "SGP", "ILS": "ISR", "NZD": "NZL",
}
EUR_SUFFIXES = [".DE", ".PA", ".AS", ".MI", ".MC", ".HE", ".BR", ".VI", ".LS", ".IR"]
SUFFIX_BY_CCY = {
    "GBP": [".L"], "CHF": [".SW"], "JPY": [".T"], "CAD": [".TO"],
    "AUD": [".AX"], "SEK": [".ST"], "DKK": [".CO"], "NOK": [".OL"],
    "HKD": [".HK"], "SGD": [".SI"], "ILS": [".TA"], "NZD": [".NZ"],
}
SPECIAL_TICKER = {
    # XLS-Zeile ohne Emittententicker
    "NATIONAL BANK OF CANADA": "NA",
}
# Explizite Symbole für XLS-/Bloomberg-Ticker, die von Perplexity/Yahoo abweichen
TICKER_OVERRIDE = {
    "CPG": "CPG.L",          # Compass Group plc (USD-Linie an der LSE); CPG ist Crescent Point
    "BT.A": "BT-A.L",        # BT Group plc (Class A); BT.A.L ist eine alte, leere Linie
    "MUV2": "MUV2.DE",       # Munich Re; MUV2.MI hat keine Fundamentaldaten
    "FER": "FER.MC",         # Ferrovial; FER.AS liefert leere XLSX/Finanzdaten
    "DHE1": "DHER.DE",       # Delivery Hero
    "CICT": "C38U.SI",       # CapitaLand Integrated Commercial Trust
    "J36": "J36.SI",         # Jardine Matheson (USD-Counter an der SGX)
    "H78": "H78.SI",         # Hongkong Land (USD-Counter an der SGX)
    "2299955D": "CSU.TO",    # Constellation Software (XLS-Sonderticker, Gewicht 0)
}
MINOR_CCY = {"GBP", "GBX", "ILA", "ZAC"}
LEGAL_WORDS = {
    "INC", "INCORPORATED", "CORP", "CORPORATION", "PLC", "PLLC", "LTD", "LIMITED",
    "AG", "SE", "SA", "SAS", "NV", "AB", "ASA", "AS", "A/S", "OYJ", "KG", "KGA",
    "CO", "COMPANY", "GROUP", "HOLDING", "HOLDINGS", "CLASS", "CL", "SHS", "SHARES",
    "SUBORDINATE", "VOTING", "NON", "REG", "REGD", "ORD", "ORDINARY", "PAR", "PS",
    "THE", "AND", "OF", "ADR", "ADS", "REIT",
}


def norm_key(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return re.sub(r"[^A-Z0-9]", "", str(v).upper())


def clean_text(v) -> str:
    if v is None:
        return ""
    return str(v).replace("\xa0", " ").strip()


def to_num(v) -> float:
    if v is None:
        return np.nan
    s = str(v).strip().replace("\xa0", "")
    if not s:
        return np.nan
    if s.upper().startswith("USD "):
        s = s[4:]
    s = s.replace(".", "").replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_xls(path: Path) -> pd.DataFrame:
    tree = etree.parse(str(path))
    root = tree.getroot()
    sheet = None
    for ws in root.findall(".//ss:Worksheet", NS):
        if ws.get(f"{{{SS}}}Name") == "Positionen":
            sheet = ws
            break
    if sheet is None:
        raise RuntimeError("Worksheet 'Positionen' nicht gefunden")
    rows = []
    for row in sheet.findall(".//ss:Row", NS):
        cells = []
        for c in row.findall("ss:Cell", NS):
            d = c.find("ss:Data", NS)
            cells.append("".join(d.itertext()) if d is not None else "")
        if cells:
            rows.append(cells)
    header = [clean_text(x) for x in rows[2]]
    data = []
    for r in rows[3:]:
        r = r + [""] * (len(header) - len(r))
        rec = dict(zip(header, r[:len(header)]))
        if clean_text(rec.get("Anlageklasse", "")).lower() != "aktien":
            continue
        raw_t = clean_text(rec.get("Emittententicker", ""))
        name = clean_text(rec.get("Name", ""))
        sector = clean_text(rec.get("Sektor", ""))
        ccy = clean_text(rec.get("Marktwährung", "")).upper()
        mv = to_num(rec.get("Marktwert", ""))
        w = to_num(rec.get("Gewichtung (%)", ""))
        sh = to_num(rec.get("Nominale", ""))
        nb = to_num(rec.get("Nominalwert", ""))
        if not raw_t and name.upper() in SPECIAL_TICKER:
            raw_t = SPECIAL_TICKER[name.upper()]
        data.append({
            "xls_ticker": raw_t,
            "name": name,
            "sector_de": sector,
            "sector_en": SECTOR_EN.get(sector, sector),
            "market_ccy": ccy,
            "fund_weight_raw_pct": w,
            "mv_usd": mv,
            "shares": sh,
            "nominalwert_usd": nb,
            "key": norm_key(raw_t),
        })
    df = pd.DataFrame(data)
    total_mv = df["mv_usd"].sum()
    df["weight_pct"] = df["mv_usd"] / total_mv * 100.0
    return df


def name_tokens(s: str) -> set[str]:
    s = clean_text(s).upper().replace("&", " AND ")
    toks = re.findall(r"[A-Z0-9]+", s)
    out = set()
    for t in toks:
        if t in LEGAL_WORDS:
            continue
        if len(t) == 1 and not t.isdigit():
            continue
        out.add(t)
    return out


def name_similarity(a: str, b: str) -> float:
    na, nb = clean_text(a), clean_text(b)
    if not na or not nb:
        return 0.0
    ta, tb = name_tokens(na), name_tokens(nb)
    jac = len(ta & tb) / len(ta | tb) if (ta | tb) else 0.0
    r1 = difflib.SequenceMatcher(None, na.upper(), nb.upper()).ratio()
    r2 = difflib.SequenceMatcher(None, " ".join(sorted(ta)), " ".join(sorted(tb))).ratio()
    # Ein einzelner markanter Namensbestandteil (z. B. ROCHE) soll reichen.
    contain = 1.0 if (ta and tb and (ta <= tb or tb <= ta)) else 0.0
    return max(jac, r1, r2, 0.75 * contain)


def norm_ccy(c: str) -> str:
    c = clean_text(c)
    if not c:
        return ""
    u = c.upper()
    if u in ("GBP", "GBX"):
        return "GBP"
    if u == "ILA":
        return "ILS"
    if u == "ZAC":
        return "ZAR"
    return u


def is_minor_quote_ccy(raw: str) -> bool:
    c = clean_text(raw)
    if c in ("GBp", "GBX", "ILA", "ZAc"):
        return True
    return c.upper() in ("GBX", "ILA", "ZAC")


def ticker_variants(raw: str) -> list[str]:
    raw = clean_text(raw).upper()
    if not raw:
        return []
    out: list[str] = []

    def add(x: str):
        if x and x not in out:
            out.append(x)

    add(raw)
    stripped = raw.rstrip(".")
    add(stripped)
    bases = []
    for b in (raw, stripped):
        if b and b not in bases:
            bases.append(b)
    for b in list(bases):
        if " " in b:
            bases.append(b.replace(" ", "-"))
            bases.append(b.replace(" ", ""))
        if "." in b and not b.endswith("."):
            bases.append(b.replace(".", "-"))
            bases.append(b.replace(".", ""))
    for b in bases:
        b = re.sub(r"-+", "-", b.strip("- "))
        if b:
            add(b)
    return out


def make_candidates(raw: str, ccy: str) -> list[str]:
    ccy = ccy.upper()
    variants = ticker_variants(raw)
    out: list[str] = []
    seen = set()

    def add(s: str):
        s = s.strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)

    for base in variants:
        if ccy == "USD":
            add(base)
        elif ccy == "EUR":
            for suf in EUR_SUFFIXES:
                add(base + suf)
        elif ccy == "HKD":
            if base.isdigit():
                add(base.zfill(4) + ".HK")
                add(base + ".HK")
            else:
                add(base + ".HK")
        else:
            for suf in SUFFIX_BY_CCY.get(ccy, [""]):
                add(base + suf)
    return out


def get_session() -> requests.Session:
    if not hasattr(LOCAL, "s"):
        s = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=8)
        s.mount("https://", adapter)
        LOCAL.s = s
    return LOCAL.s


def get_json(url: str, params: dict | None = None, timeout: float = 25.0, retries: int = 3):
    last = ""
    for attempt in range(1, retries + 1):
        try:
            r = get_session().get(url, params=params, headers=HEADERS, timeout=timeout)
        except requests.RequestException as exc:
            last = f"network: {exc}"
            time.sleep(min(1.5 * attempt, 5))
            continue
        if r.status_code == 200:
            try:
                return r.json(), ""
            except ValueError as exc:
                return None, f"json: {exc}"
        if r.status_code == 404:
            return None, "404"
        last = f"HTTP {r.status_code}: {r.text[:100]}"
        if r.status_code in (429,) or r.status_code >= 500:
            time.sleep(min(2.0 * attempt, 8))
            continue
        break
    return None, last


def get_profile(sym: str, cache: dict):
    with LOCK:
        cached = cache.get(sym)
    if cached is None:
        prof, _err = get_json(f"{BASE}/rest/finance/profile/{sym}")
        if prof is None:
            cached = False
        else:
            cached = {
                "symbol": prof.get("symbol", sym),
                "companyName": prof.get("companyName", ""),
                "currency": prof.get("currency", ""),
                "country": prof.get("country", ""),
                "sector": prof.get("sector", ""),
                "industry": prof.get("industry", ""),
                "exchange": prof.get("exchange", ""),
                "exchangeShortName": prof.get("exchangeShortName", ""),
                "isin": prof.get("isin", ""),
            }
        with LOCK:
            cache[sym] = cached
    return cached


def map_one(row: dict, cache: dict) -> dict:
    raw = row.get("xls_ticker", "")
    ccy = row.get("market_ccy", "")
    name = row.get("name", "")
    if not clean_text(raw):
        if clean_text(name).upper() in SPECIAL_TICKER:
            raw = SPECIAL_TICKER[clean_text(name).upper()]
        else:
            return {**row, "symbol": "", "match_status": "NO_TICKER", "match_score": np.nan, "notes": "Kein XLS-Ticker"}

    if raw in TICKER_OVERRIDE:
        sym = TICKER_OVERRIDE[raw]
        prof = get_profile(sym, cache)
        if prof:
            sim = name_similarity(name, prof.get("companyName", ""))
            return {
                **row,
                "symbol": sym,
                "match_status": "PROFILE_OK",
                "match_score": round(float(max(sim, 0.5)), 4),
                "profile_name": prof.get("companyName", ""),
                "profile_currency": prof.get("currency", ""),
                "profile_country_iso2": prof.get("country", ""),
                "profile_sector": prof.get("sector", ""),
                "profile_industry": prof.get("industry", ""),
                "exchange": prof.get("exchangeShortName") or prof.get("exchange", ""),
                "isin": prof.get("isin", ""),
                "notes": f"Ticker-Override: {raw} -> {sym}",
            }
        return {**row, "symbol": "", "match_status": "NO_MATCH", "match_score": np.nan,
                "notes": f"Override {sym} nicht gefunden"}

    cands = make_candidates(raw, ccy)
    valid = []
    for sym in cands:
        cached = get_profile(sym, cache)
        if not cached:
            continue
        pc = norm_ccy(cached.get("currency", ""))
        if pc != norm_ccy(ccy):
            continue
        sim = name_similarity(name, cached.get("companyName", ""))
        valid.append((sim, sym, cached))
    if not valid:
        return {**row, "symbol": "", "match_status": "NO_MATCH", "match_score": np.nan,
                "notes": f"Kein Profil-Treffer für {raw} ({ccy}); Kandidaten={len(cands)}"}
    valid.sort(key=lambda x: (-x[0], cands.index(x[1]) if x[1] in cands else 999))
    sim, sym, prof = valid[0]
    status = "PROFILE_OK" if sim >= 0.20 else "LOW_CONFIDENCE"
    notes = ""
    if len(valid) > 1:
        notes = "Mehrere gültige listings: " + ", ".join(f"{v[1]} ({v[0]:.2f})" for v in valid[:4])
    return {
        **row,
        "symbol": sym,
        "match_status": status,
        "match_score": round(float(sim), 4),
        "profile_name": prof.get("companyName", ""),
        "profile_currency": prof.get("currency", ""),
        "profile_country_iso2": prof.get("country", ""),
        "profile_sector": prof.get("sector", ""),
        "profile_industry": prof.get("industry", ""),
        "exchange": prof.get("exchangeShortName") or prof.get("exchange", ""),
        "isin": prof.get("isin", ""),
        "notes": notes,
    }


def fetch_meta(symbol: str) -> tuple[str, dict]:
    prof, perr = get_json(f"{BASE}/rest/finance/profile/{symbol}")
    quote, qerr = get_json(f"{BASE}/rest/finance/quote/{symbol}", params={"version": "2.18", "source": "default"})
    fin, ferr = get_json(f"{BASE}/rest/finance/financials/{symbol}", params={"version": "2.18", "source": "default"})
    meta = {"symbol": symbol, "errors": [x for x in (perr, qerr, ferr) if x and x != "404"]}
    if prof:
        meta["profile"] = {
            "companyName": prof.get("companyName", ""),
            "currency": prof.get("currency", ""),
            "country": prof.get("country", ""),
            "sector": prof.get("sector", ""),
            "industry": prof.get("industry", ""),
            "exchange": prof.get("exchange", ""),
            "exchangeShortName": prof.get("exchangeShortName", ""),
            "isin": prof.get("isin", ""),
        }
    if quote:
        meta["quote"] = {
            k: quote.get(k) for k in (
                "symbol", "name", "price", "currency", "marketCap", "exchange",
                "exchangeName", "exchangeCountry", "isAdr", "timestamp",
            )
        }
    if fin:
        annual = [b for b in fin.get("annual", []) if b.get("type") == "KEY_STATS"]
        quarters = [b for b in fin.get("quarter", []) if b.get("type") == "KEY_STATS"]
        rows = []
        for b in annual + quarters:
            rows.extend(b.get("data", []) or [])
        rows = [r for r in rows if r.get("date")]
        rows.sort(key=lambda r: str(r.get("date")))
        last = rows[-1] if rows else {}
        meta["financials_meta"] = {
            "reportedCurrency": last.get("reportedCurrency", ""),
            "latest_date": str(last.get("date", ""))[:10],
            "numberOfShares": last.get("numberOfShares"),
            "marketCapitalization": last.get("marketCapitalization"),
            "enterpriseValue": last.get("enterpriseValue"),
            "n_annual_blocks": len(annual),
            "n_quarter_blocks": len(quarters),
            "annual_periods": len(annual[0].get("data", [])) if annual else 0,
            "quarter_periods": len(quarters[0].get("data", [])) if quarters else 0,
        }
    return symbol, meta


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xls", type=Path, default=XLS_DEFAULT)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    hold = parse_xls(args.xls)
    print(f"XLS: {len(hold)} Aktien, mv={hold['mv_usd'].sum()/1e9:.3f} Mrd USD, weight_sum={hold['fund_weight_raw_pct'].sum():.2f}%")

    sp = pd.read_csv(SP_HYBRID, dtype={"ticker": str})
    sp_macro = pd.read_csv(SP_MACRO, dtype={"ticker": str})
    sp["key"] = sp["ticker"].map(norm_key)
    sp_macro["key"] = sp_macro["ticker"].map(norm_key)
    sp_map = sp.drop_duplicates("key").set_index("key")["ticker"].to_dict()
    sp_macro_keys = set(sp_macro["key"])

    # Nur USD-Linien als S&P-500-Mitglieder werten: verhindert Ticker-Kollisionen
    # mit lokalen Nicht-US-Linien (z. B. ROP Roche vs. ROP Roper, BA. BAE vs. BA Boeing).
    hold["is_sp500"] = hold["key"].isin(sp_map) & hold["market_ccy"].eq("USD")
    hold["sp500_ticker"] = hold["key"].map(sp_map).fillna("")
    hold["symbol"] = hold["sp500_ticker"]

    cache = {}
    if CACHE_FILE.exists() and not args.no_cache:
        try:
            cache = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            cache = {}
    print(f"Profil-Cache: {len(cache)} Einträge")

    non_sp = hold[~hold["is_sp500"]].to_dict("records")
    print(f"Nicht-S&P: {len(non_sp)} Titel; starte Profil-Mapping mit {args.workers} Threads ...", flush=True)
    t0 = time.time()
    mapped = []
    counts = Counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(map_one, dict(r), cache) for r in non_sp]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            res = fut.result()
            mapped.append(res)
            counts[res.get("match_status", "?")] += 1
            if i % 50 == 0 or i == len(non_sp):
                print(f"  mapped {i}/{len(non_sp)} {time.time()-t0:.1f}s {dict(counts)}", flush=True)
    mapped_df = pd.DataFrame(mapped)
    # S&P-Zeilen ergänzen
    sp_df = hold[hold["is_sp500"]].copy()
    sp_df["match_status"] = "SP500"
    sp_df["match_score"] = 1.0
    for c in ["profile_name", "profile_currency", "profile_country_iso2", "profile_sector",
              "profile_industry", "exchange", "isin", "notes"]:
        if c not in sp_df.columns:
            sp_df[c] = ""
    sp_df["profile_name"] = sp_df["name"]
    sp_df["profile_currency"] = sp_df["market_ccy"]
    sp_df["profile_country_iso2"] = "US"
    sp_df["notes"] = "S&P-500-Mitglied; Implieds/Prognose aus bestehendem S&P-500-Modell"
    all_df = pd.concat([sp_df, mapped_df], ignore_index=True, sort=False)

    # Profile-Cache speichern (nur gültige Profile)
    valid_cache = {k: v for k, v in cache.items() if v}
    tmp = CACHE_FILE.with_suffix(".json.part")
    tmp.write_text(json.dumps(valid_cache, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(CACHE_FILE)

    # Metadaten (Quote + Financials) für alle Nicht-S&P mit Symbol holen
    need_syms = sorted({s for s in all_df.loc[~all_df["is_sp500"], "symbol"].astype(str) if s})
    print(f"Lade Quote/Financials-Metadaten für {len(need_syms)} Symbole ...", flush=True)
    metas = {}
    for sym in need_syms:
        p = META_DIR / f"{sym.replace('/', '_')}.json"
        if p.exists() and not args.no_cache:
            try:
                metas[sym] = json.loads(p.read_text(encoding="utf-8"))
                continue
            except Exception:
                pass
    todo = [s for s in need_syms if s not in metas]
    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(fetch_meta, s) for s in todo]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                sym, meta = fut.result()
                metas[sym] = meta
                (META_DIR / f"{sym.replace('/', '_')}.json").write_text(
                    json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
                if i % 100 == 0 or i == len(todo):
                    print(f"  meta {i}/{len(todo)}", flush=True)

    # Metadaten in Tabelle schreiben
    def meta_field(rec, *path):
        cur = rec
        for p in path:
            if not isinstance(cur, dict):
                return None
            cur = cur.get(p)
        return cur

    extra = []
    for r in all_df.to_dict("records"):
        sym = str(r.get("symbol") or "")
        m = metas.get(sym, {})
        prof = m.get("profile") or {}
        quo = m.get("quote") or {}
        fin = m.get("financials_meta") or {}
        if r.get("is_sp500"):
            iso2 = "US"
            iso3 = "USA"
            rep_ccy = "USD"
            q_raw = "USD"
            q_ccy = "USD"
            minor = 1.0
            mcap_local = np.nan
            mcap_usd_m = np.nan
            mcap_rep_m = np.nan
            shares = np.nan
            notes = r.get("notes", "")
        else:
            iso2 = str(prof.get("country") or r.get("profile_country_iso2") or "").upper()
            iso3 = ISO2_TO_ISO3.get(iso2, "")
            if not iso3:
                iso3 = CCY_TO_ISO3.get(r.get("market_ccy", ""), "")
                notes = (r.get("notes", "") + f" | Land {iso2 or 'n/a'} nicht in 23 DM, Fallback über Marktwährung {r.get('market_ccy')}").strip(" |")
            else:
                notes = r.get("notes", "")
            rep_ccy = str(fin.get("reportedCurrency") or "").upper()
            if not rep_ccy:
                rep_ccy = str(r.get("market_ccy") or "USD").upper()
            q_raw = str(quo.get("currency") or prof.get("currency") or r.get("market_ccy") or "")
            q_ccy = norm_ccy(q_raw)
            # quote.marketCap ist in Hauptwährungseinheiten; quote.price ggf. in Minor Units (GBp/ILA)
            mcap_local = float(quo.get("marketCap") or np.nan) if quo.get("marketCap") is not None else np.nan
            minor = 100.0 if is_minor_quote_ccy(q_raw) else 1.0
            shares = float(quo.get("marketCap") / (quo.get("price") / minor)) if (quo.get("marketCap") and quo.get("price")) else np.nan
            # USD-Umrechnung erfolgt später mit FX; hier Rohwert in Marktwährung speichern
            mcap_usd_m = np.nan
            mcap_rep_m = np.nan
        extra.append({
            "country_iso3": iso3,
            "country_name": COUNTRY_NAME.get(iso3, ""),
            "profile_company_name": prof.get("companyName") or r.get("profile_name") or r.get("name", ""),
            "profile_sector": prof.get("sector") or r.get("profile_sector", ""),
            "profile_industry": prof.get("industry") or r.get("profile_industry", ""),
            "exchange": prof.get("exchangeShortName") or prof.get("exchange") or r.get("exchange", ""),
            "reporting_ccy": rep_ccy,
            "quote_currency": q_ccy,
            "quote_currency_raw": q_raw,
            "quote_minor_factor": minor,
            "quote_price": float(quo.get("price")) if quo.get("price") is not None else np.nan,
            "market_cap_market_ccy_m": mcap_local / 1e6 if np.isfinite(mcap_local) else np.nan,
            "shares_outstanding": shares,
            "financials_latest_date": fin.get("latest_date", ""),
            "financials_annual_periods": fin.get("annual_periods", 0),
            "financials_quarter_periods": fin.get("quarter_periods", 0),
            "notes": notes,
        })
    all_df = pd.concat([all_df.reset_index(drop=True), pd.DataFrame(extra)], axis=1)
    # Doppelte Spaltennamen aus concat vermeiden
    all_df = all_df.loc[:, ~all_df.columns.duplicated()]

    cols = [
        "xls_ticker", "name", "sector_de", "sector_en", "market_ccy", "fund_weight_raw_pct",
        "mv_usd", "shares", "weight_pct", "key", "is_sp500", "sp500_ticker", "symbol",
        "match_status", "match_score", "country_iso3", "country_name", "reporting_ccy",
        "quote_currency", "quote_currency_raw", "quote_minor_factor", "quote_price",
        "market_cap_market_ccy_m", "shares_outstanding",
        "profile_company_name", "profile_sector", "profile_industry", "exchange",
        "financials_latest_date", "financials_annual_periods", "financials_quarter_periods",
        "notes",
    ]
    for c in cols:
        if c not in all_df.columns:
            all_df[c] = ""
    all_df = all_df[cols].sort_values("weight_pct", ascending=False)
    all_df.to_csv(OUT_FILE, index=False, encoding="utf-8-sig")

    report = {
        "n_positions": int(len(all_df)),
        "weight_sum_raw_pct": float(hold["fund_weight_raw_pct"].sum()),
        "weight_sum_norm_pct": float(all_df["weight_pct"].sum()),
        "mv_usd": float(hold["mv_usd"].sum()),
        "n_sp500": int(all_df["is_sp500"].sum()),
        "weight_sp500_pct": float(all_df.loc[all_df["is_sp500"], "weight_pct"].sum()),
        "match_status_counts": dict(Counter(all_df["match_status"])),
        "country_counts": dict(Counter(all_df["country_iso3"])),
        "weight_by_country_pct": all_df.groupby("country_iso3")["weight_pct"].sum().round(4).to_dict(),
        "unmatched": all_df.loc[~all_df["is_sp500"] & all_df["match_status"].ne("PROFILE_OK"), [
            "xls_ticker", "name", "market_ccy", "weight_pct", "symbol", "match_status", "match_score", "notes"
        ]].to_dict("records"),
    }
    REPORT_FILE.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ["n_positions", "n_sp500", "weight_sp500_pct", "match_status_counts", "country_counts"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
