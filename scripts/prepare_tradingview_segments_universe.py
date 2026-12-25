#!/usr/bin/env python3
"""Resolve MSCI World and S&P 500 constituents to TradingView symbols.

Reads:
    data/constituents/msci_world_constituents.csv
    data/constituents/sp500_constituents.csv
    data/msci_world/profile_cache.json  (ISIN / company metadata for MSCI non-S&P)

Writes:
    data/tradingview_segments/symbol_map.csv
    data/tradingview_segments/symbol_search_cache.json

The map has one row per constituent position (MSCI World rows and S&P 500 rows).
Resolution uses TradingView's public symbol search endpoint:
    - S&P 500 and US-listed non-S&P tickers: exact ticker match on a major US
      exchange (``-`` in the local ticker is mapped to ``.`` for share classes).
    - Non-US MSCI titles: primary listing found by ISIN (from the profile
      cache), with ticker/name fallbacks when the ISIN is missing or yields no
      primary listing.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
MSCI_CSV = ROOT / "data/constituents/msci_world_constituents.csv"
SP500_CSV = ROOT / "data/constituents/sp500_constituents.csv"
PROFILE_CACHE = ROOT / "data/msci_world/profile_cache.json"
OUT_DIR = ROOT / "data/tradingview_segments"
MAP_CSV = OUT_DIR / "symbol_map.csv"
SEARCH_CACHE = OUT_DIR / "symbol_search_cache.json"
SEARCH_URL = "https://symbol-search.tradingview.com/symbol_search/v3/"
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
HEADERS = {
    "accept": "application/json",
    "accept-language": "en-US,en;q=0.9",
    "origin": "https://www.tradingview.com",
    "referer": "https://www.tradingview.com/",
    "user-agent": USER_AGENT,
}
# Yahoo-style exchange short names (MSCI profile cache) -> TradingView exchange code.
EXCHANGE_MAP = {
    "NASDAQ": "NASDAQ",
    "NYSE": "NYSE",
    "AMEX": "AMEX",
    "JPX": "TSE",
    "TSX": "TSX",
    "LSE": "LSE",
    "XETRA": "XETR",
    "PAR": "EURONEXT",
    "AMS": "EURONEXT",
    "BRU": "EURONEXT",
    "LIS": "EURONEXT",
    "DUB": "EURONEXT",
    "ASX": "ASX",
    "SIX": "SIX",
    "STO": "OMXSTO",
    "MIL": "MIL",
    "HKSE": "HKEX",
    "BME": "BME",
    "SES": "SGX",
    "CPH": "OMXCOP",
    "TLV": "TASE",
    "OSL": "OSL",
    "HEL": "OMXHEX",
    "NZE": "NZX",
    "VIE": "WBAG",
    "KRX": "KRX",
    "KSC": "KOSDAQ",
    "TAI": "TWSE",
    "TWO": "TPEX",
    "SET": "SET",
    "JKT": "IDX",
    "KLS": "MYX",
    "NSI": "NSE",
    "BSE": "BSE",
    "SAO": "B3",
    "MEX": "BMV",
    "IST": "BIST",
    "JNB": "JSE",
    "WAR": "GPW",
    "ATH": "ATH",
}
SUFFIX_EXCHANGE_MAP = {
    ".T": "TSE",
    ".TO": "TSX",
    ".L": "LSE",
    ".DE": "XETR",
    ".PA": "EURONEXT",
    ".AS": "EURONEXT",
    ".BR": "EURONEXT",
    ".LS": "EURONEXT",
    ".IR": "EURONEXT",
    ".AX": "ASX",
    ".SW": "SIX",
    ".ST": "OMXSTO",
    ".MI": "MIL",
    ".HK": "HKEX",
    ".MC": "BME",
    ".SI": "SGX",
    ".CO": "OMXCOP",
    ".TA": "TASE",
    ".OL": "OSL",
    ".HE": "OMXHEX",
    ".NZ": "NZX",
    ".VI": "WBAG",
    ".KS": "KRX",
    ".KQ": "KOSDAQ",
    ".TW": "TWSE",
    ".TWO": "TPEX",
    ".BK": "SET",
    ".JK": "IDX",
    ".KL": "MYX",
    ".NS": "NSE",
    ".BO": "BSE",
    ".SA": "B3",
    ".MX": "BMV",
    ".IS": "BIST",
    ".WA": "GPW",
    ".AT": "ATH",
}
MAJOR_US_EXCHANGES = {"NASDAQ", "NYSE", "AMEX", "NYSEARCA", "CBOE", "OTC"}
CSV_FIELDS = [
    "universe",
    "row_id",
    "xls_ticker",
    "name",
    "local_symbol",
    "local_exchange",
    "weight_pct",
    "is_sp500",
    "isin",
    "quote_currency",
    "tv_symbol",
    "tv_exchange",
    "tv_ticker",
    "tv_description",
    "tv_currency",
    "tv_country",
    "match_method",
    "match_status",
]
COMPACT_FIELDS = [
    "symbol",
    "description",
    "type",
    "exchange",
    "prefix",
    "source_id",
    "country",
    "isin",
    "currency_code",
    "found_by_isin",
    "is_primary_listing",
]


class ResolverError(Exception):
    pass


def exchange_code(item: dict[str, Any]) -> str:
    return str(item.get("prefix") or item.get("source_id") or item.get("exchange") or "").strip()


def compact(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{key: item.get(key) for key in COMPACT_FIELDS} for item in items]


def load_cache(path: Path) -> dict[str, list[dict[str, Any]]]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_cache(path: Path, cache: dict[str, list[dict[str, Any]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    temp.write_text(json.dumps(cache, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    temp.replace(path)


class SymbolSearch:
    def __init__(self, cache: dict[str, list[dict[str, Any]]], timeout: float, retries: int) -> None:
        self.cache = cache
        self.timeout = timeout
        self.retries = retries
        self.lock = __import__("threading").Lock()
        self.requests_made = 0
        self.cache_hits = 0

    @staticmethod
    def cache_key(text: str, exchange: str) -> str:
        return f"{text.strip().lower()}|{exchange.strip().upper()}"

    def search(self, text: str, exchange: str = "") -> list[dict[str, Any]]:
        text = text.strip()
        exchange = exchange.strip().upper()
        if not text:
            return []
        key = self.cache_key(text, exchange)
        with self.lock:
            if key in self.cache:
                self.cache_hits += 1
                return self.cache[key]

        params = {
            "text": text,
            "exchange": exchange,
            "lang": "en",
            "search_type": "undefined",
            "domain": "production",
            "sort_by_country": "",
            "promo": "1",
        }
        last_error = "unknown error"
        items: list[dict[str, Any]] = []
        for attempt in range(1, self.retries + 1):
            try:
                response = requests.get(SEARCH_URL, params=params, headers=HEADERS, timeout=self.timeout)
                if response.status_code == 200:
                    payload = response.json()
                    raw_items = payload.get("symbols") if isinstance(payload, dict) else None
                    if isinstance(raw_items, list):
                        items = compact(raw_items)
                        break
                    last_error = "response has no symbols list"
                elif response.status_code == 429 or response.status_code >= 500:
                    last_error = f"HTTP {response.status_code}"
                else:
                    raise ResolverError(f"symbol search HTTP {response.status_code} for {text!r}")
            except (requests.RequestException, ValueError) as exc:
                last_error = str(exc)
            if attempt < self.retries:
                time.sleep(min(0.5 * 2 ** (attempt - 1), 4.0))
        else:
            raise ResolverError(f"symbol search failed for {text!r}: {last_error}")

        with self.lock:
            self.cache[key] = items
            self.requests_made += 1
        return items


def us_exact_match(items: list[dict[str, Any]], ticker: str) -> dict[str, Any] | None:
    target = ticker.replace("-", ".").upper()
    matches = [
        item
        for item in items
        if str(item.get("symbol") or "").upper() == target
        and str(item.get("type") or "").lower() == "stock"
        and str(item.get("country") or "").upper() == "US"
        and exchange_code(item).upper() in MAJOR_US_EXCHANGES
    ]
    if not matches:
        return None

    priority = {"NASDAQ": 0, "NYSE": 1, "AMEX": 2, "NYSEARCA": 3, "CBOE": 4, "OTC": 9}
    matches.sort(
        key=lambda item: (
            0 if item.get("is_primary_listing") else 1,
            priority.get(exchange_code(item).upper(), 5),
            0 if str(item.get("currency_code") or "").upper() == "USD" else 1,
        )
    )
    return matches[0]


def primary_isin_match(
    items: list[dict[str, Any]], isin: str, quote_currency: str
) -> dict[str, Any] | None:
    matches = [
        item
        for item in items
        if str(item.get("type") or "").lower() == "stock"
        and str(item.get("isin") or "").upper() == isin.upper()
        and item.get("is_primary_listing")
    ]
    if not matches:
        return None
    wanted = quote_currency.upper()
    if wanted == "GBP":
        wanted_currencies = {"GBP", "GBX", "GBp".upper()}
    else:
        wanted_currencies = {wanted}
    matches.sort(
        key=lambda item: (
            0 if str(item.get("currency_code") or "").upper() in wanted_currencies else 1,
            0 if exchange_code(item).upper() not in {"OTC", "LS", "LSIN", "LSX", "EUROTLX", "GETTEX"} else 1,
        )
    )
    return matches[0]


def local_exchange_for(row: dict[str, str]) -> str:
    exchange = (row.get("exchange") or "").strip().upper()
    if exchange in EXCHANGE_MAP:
        return EXCHANGE_MAP[exchange]
    symbol = (row.get("symbol") or "").strip()
    for suffix, tv_exchange in SUFFIX_EXCHANGE_MAP.items():
        if symbol.upper().endswith(suffix):
            return tv_exchange
    return ""


def make_row(
    universe: str,
    row_id: str,
    row: dict[str, str],
    profile: dict[str, Any],
    quote: dict[str, Any] | None,
    method: str,
    status: str,
) -> dict[str, str]:
    def value(key: str) -> str:
        raw = row.get(key)
        return "" if raw is None else str(raw).strip()

    out = {
        "universe": universe,
        "row_id": row_id,
        "xls_ticker": value("xls_ticker") or value("ticker"),
        "name": value("name"),
        "local_symbol": value("symbol") or value("ticker"),
        "local_exchange": value("exchange"),
        "weight_pct": value("weight_pct"),
        "is_sp500": value("is_sp500"),
        "isin": str(profile.get("isin") or ""),
        "quote_currency": value("quote_currency") or value("market_ccy"),
        "tv_symbol": "",
        "tv_exchange": "",
        "tv_ticker": "",
        "tv_description": "",
        "tv_currency": "",
        "tv_country": "",
        "match_method": method,
        "match_status": status,
    }
    if quote:
        tv_exchange = str(quote.get("prefix") or quote.get("source_id") or quote.get("exchange") or "").strip()
        tv_ticker = str(quote.get("symbol") or "").strip()
        out.update(
            {
                "tv_symbol": f"{tv_exchange}:{tv_ticker}" if tv_exchange and tv_ticker else "",
                "tv_exchange": tv_exchange,
                "tv_ticker": tv_ticker,
                "tv_description": str(quote.get("description") or "").strip(),
                "tv_currency": str(quote.get("currency_code") or "").strip(),
                "tv_country": str(quote.get("country") or "").strip(),
            }
        )
    return out


def resolve_us(search: SymbolSearch, ticker: str) -> tuple[dict[str, Any] | None, str]:
    items = search.search(ticker)
    match = us_exact_match(items, ticker)
    if match:
        return match, "us_ticker_exact"
    normalized = ticker.replace("-", ".")
    if normalized != ticker:
        items = search.search(normalized)
        match = us_exact_match(items, normalized)
        if match:
            return match, "us_ticker_exact"
    # Exchange fallback: try the major US exchanges explicitly.
    for exchange in ("NASDAQ", "NYSE", "AMEX"):
        items = search.search(normalized, exchange)
        match = us_exact_match(items, normalized)
        if match:
            return match, f"us_ticker_exchange_{exchange.lower()}"
    return None, "unresolved"


def resolve_msci_non_us(
    search: SymbolSearch, row: dict[str, str], profile: dict[str, Any]
) -> tuple[dict[str, Any] | None, str]:
    isin = str(profile.get("isin") or "").strip()
    quote_currency = (row.get("quote_currency") or row.get("market_ccy") or "").strip()
    if isin:
        items = search.search(isin)
        match = primary_isin_match(items, isin, quote_currency)
        if match:
            return match, "isin_primary"

    # Fallback 1: local ticker on the mapped local exchange. Nordic share classes
    # use an underscore in TradingView (INVE-B.ST -> OMXSTO:INVE_B).
    symbol = (row.get("symbol") or "").strip()
    local_ticker = symbol.split(".")[0] if symbol else (row.get("xls_ticker") or "").strip()
    local_exchange = local_exchange_for(row)
    if local_ticker and local_exchange:
        candidates = [
            local_ticker,
            local_ticker.replace("-", "_"),
            local_ticker.replace("-", "."),
        ]
        for ticker_try in dict.fromkeys(candidates):
            items = search.search(ticker_try, local_exchange)
            matches = [
                item
                for item in items
                if str(item.get("type") or "").lower() in {"stock", "dr"}
                and str(item.get("symbol") or "").upper() == ticker_try.upper()
            ]
            if matches:
                matches.sort(
                    key=lambda item: (
                        0 if str(item.get("type") or "").lower() == "stock" else 1,
                        0 if item.get("is_primary_listing") else 1,
                    )
                )
                return matches[0], "local_ticker_exchange"

    # Fallback 2: company name; prefer a primary stock listing in the profile country.
    company_name = str(profile.get("companyName") or row.get("name") or "").strip()
    country = str(profile.get("country") or "").strip().upper()
    if company_name:
        items = search.search(company_name)
        candidates = [
            item
            for item in items
            if str(item.get("type") or "").lower() == "stock"
        ]
        if country:
            candidates = [item for item in candidates if str(item.get("country") or "").upper() == country] or candidates
        primary = [item for item in candidates if item.get("is_primary_listing")]
        if primary:
            primary.sort(
                key=lambda item: (
                    0 if str(item.get("currency_code") or "").upper() == quote_currency.upper() else 1
                )
            )
            return primary[0], "name_primary"
        # Last resort: exact company name and country match, major local exchange.
        exact_name = [
            item
            for item in candidates
            if str(item.get("description") or "").strip().lower() == company_name.lower()
        ]
        if exact_name and local_exchange:
            same_exchange = [
                item for item in exact_name if exchange_code(item).upper() == local_exchange.upper()
            ]
            if same_exchange:
                return same_exchange[0], "name_local_exchange"
        if exact_name:
            return exact_name[0], "name_exact"
    return None, "unresolved"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resolve TradingView symbols for MSCI World and S&P 500 constituents.")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent symbol-search workers (default: 4)")
    parser.add_argument("--timeout", type=float, default=20.0, help="HTTP timeout in seconds (default: 20)")
    parser.add_argument("--retries", type=int, default=3, help="Attempts per search (default: 3)")
    parser.add_argument("--output", default=str(MAP_CSV), help=f"Mapping CSV output (default: {MAP_CSV})")
    args = parser.parse_args(argv)

    msci_rows = list(csv.DictReader(MSCI_CSV.open(encoding="utf-8-sig", newline="")))
    sp500_rows = list(csv.DictReader(SP500_CSV.open(encoding="utf-8-sig", newline="")))
    profile_cache = json.loads(PROFILE_CACHE.read_text(encoding="utf-8"))
    cache = load_cache(SEARCH_CACHE)
    search = SymbolSearch(cache, args.timeout, args.retries)

    # 1) Resolve S&P 500 tickers.
    sp500_quotes: dict[str, dict[str, Any] | None] = {}
    sp500_methods: dict[str, str] = {}
    tickers = [row["ticker"].strip() for row in sp500_rows]

    def resolve_one_spx(ticker: str) -> tuple[str, dict[str, Any] | None, str]:
        try:
            quote, method = resolve_us(search, ticker)
            return ticker, quote, method
        except ResolverError as exc:
            return ticker, None, f"error: {exc}"

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(resolve_one_spx, ticker) for ticker in tickers]
        for future in as_completed(futures):
            ticker, quote, method = future.result()
            sp500_quotes[ticker] = quote
            sp500_methods[ticker] = method

    # 2) Resolve MSCI non-S&P rows; reuse the S&P mapping for S&P members.
    msci_quotes: dict[int, dict[str, Any] | None] = {}
    msci_methods: dict[int, str] = {}
    non_spx_jobs: list[tuple[int, dict[str, str], dict[str, Any]]] = []
    for index, row in enumerate(msci_rows):
        if str(row.get("is_sp500") or "").strip().lower() == "true":
            continue
        symbol = (row.get("symbol") or "").strip()
        profile = profile_cache.get(symbol) or {}
        non_spx_jobs.append((index, row, profile))

    def resolve_one_msci(index: int, row: dict[str, str], profile: dict[str, Any]) -> tuple[int, dict[str, Any] | None, str]:
        try:
            symbol = (row.get("symbol") or "").strip()
            if "." not in symbol:
                ticker = symbol or (row.get("xls_ticker") or "").strip()
                quote, method = resolve_us(search, ticker)
                if quote:
                    return index, quote, method
                return index, *resolve_msci_non_us(search, row, profile)
            return index, *resolve_msci_non_us(search, row, profile)
        except ResolverError as exc:
            return index, None, f"error: {exc}"

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(resolve_one_msci, index, row, profile) for index, row, profile in non_spx_jobs]
        for future in as_completed(futures):
            index, quote, method = future.result()
            msci_quotes[index] = quote
            msci_methods[index] = method

    save_cache(SEARCH_CACHE, cache)

    # 3) Build the mapping rows.
    output_rows: list[dict[str, str]] = []
    for index, row in enumerate(msci_rows):
        symbol = (row.get("symbol") or "").strip()
        if str(row.get("is_sp500") or "").strip().lower() == "true":
            sp_ticker = (row.get("sp500_ticker") or row.get("xls_ticker") or "").strip()
            quote = sp500_quotes.get(sp_ticker)
            method = sp500_methods.get(sp_ticker, "unresolved")
            status = "OK" if quote else "UNRESOLVED"
            profile = profile_cache.get(symbol) or {}
            output_rows.append(make_row("MSCI_WORLD", str(index), row, profile, quote, method, status))
        else:
            profile = profile_cache.get(symbol) or {}
            quote = msci_quotes.get(index)
            method = msci_methods.get(index, "unresolved")
            status = "OK" if quote else "UNRESOLVED"
            output_rows.append(make_row("MSCI_WORLD", str(index), row, profile, quote, method, status))

    for index, row in enumerate(sp500_rows):
        ticker = (row.get("ticker") or "").strip()
        quote = sp500_quotes.get(ticker)
        method = sp500_methods.get(ticker, "unresolved")
        status = "OK" if quote else "UNRESOLVED"
        pseudo = {
            "xls_ticker": ticker,
            "ticker": ticker,
            "name": row.get("name") or "",
            "symbol": ticker,
            "exchange": "",
            "weight_pct": row.get("weight_pct") or "",
            "is_sp500": "True",
            "quote_currency": "USD",
        }
        output_rows.append(make_row("SP500", str(index), pseudo, {}, quote, method, status))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp = output_path.with_name(output_path.name + ".part")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(output_rows)
    temp.replace(output_path)

    for universe in ("MSCI_WORLD", "SP500"):
        subset = [r for r in output_rows if r["universe"] == universe]
        ok = sum(1 for r in subset if r["match_status"] == "OK")
        print(f"{universe}: {ok}/{len(subset)} resolved")
        unresolved = [r for r in subset if r["match_status"] != "OK"]
        for row in unresolved[:20]:
            print(f"  UNRESOLVED {row['xls_ticker']} ({row['local_symbol']}, {row['local_exchange']}): {row['name']}")
        if len(unresolved) > 20:
            print(f"  ... {len(unresolved) - 20} more")
    unique_symbols = sorted({r["tv_symbol"] for r in output_rows if r["tv_symbol"]})
    print(f"Unique TradingView symbols: {len(unique_symbols)}")
    print(f"Search requests made: {search.requests_made}, cache hits: {search.cache_hits}")
    print(f"Wrote {len(output_rows)} mapping rows to {output_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
