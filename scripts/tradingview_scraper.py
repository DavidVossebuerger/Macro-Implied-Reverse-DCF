#!/usr/bin/env python3
"""Download all constituents of a TradingView index-components page.

Example URL:
    https://www.tradingview.com/symbols/IDX-COMPOSITE/components/

How it works:
1. Parse the slug from the URL, e.g. ``IDX-COMPOSITE``.
2. Read the page HTML and extract TradingView's constituents id
   (``"symbol_constituents_id": "SYML:IDX;COMPOSITE"``). If the page cannot
   be parsed, derive ``SYML:EXCHANGE;TICKER`` from the URL slug.
3. Query TradingView's public scanner endpoint with the preset
   ``index_components_market_pages`` and ``symbols.symbolset`` in pages.
4. Write a CSV with:
   symbol, exchange, ticker, name, price, currency, country,
   market_cap_basic, sector, type, tradingview_url

No login is required. This uses TradingView's public web endpoints; respect
their terms and keep request rates low.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

DEFAULT_URL = "https://www.tradingview.com/symbols/IDX-COMPOSITE/components/"
SCANNER_URL = "https://scanner.tradingview.com/global/scan"
PRESET = "index_components_market_pages"
PAGE_SIZE = 500
MAX_ROWS = 10_000
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
COLUMNS = [
    "name",
    "description",
    "exchange",
    "type",
    "close",
    "currency",
    "country",
    "market_cap_basic",
    "sector",
]
CSV_FIELDS = [
    "symbol",
    "exchange",
    "ticker",
    "name",
    "price",
    "currency",
    "country",
    "market_cap_basic",
    "sector",
    "type",
    "tradingview_url",
]
COMPONENTS_PATH_RE = re.compile(r"^/symbols/([^/]+)/components/?$", re.IGNORECASE)
CONSTITUENTS_ID_RE = re.compile(r'"symbol_constituents_id"\s*:\s*"([^"]+)"')


class ScraperError(Exception):
    pass


def parse_url(url: str) -> tuple[str, str, str | None]:
    """Return (slug, page_url, fallback_constituents_id)."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ScraperError(f"Invalid URL: {url}")
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    if host != "tradingview.com" and not host.endswith(".tradingview.com"):
        raise ScraperError(f"Not a TradingView URL: {url}")
    path = parsed.path.rstrip("/")
    match = COMPONENTS_PATH_RE.match(path)
    if not match:
        raise ScraperError(
            "URL must point to an index components page, e.g. "
            "https://www.tradingview.com/symbols/IDX-COMPOSITE/components/"
        )
    slug = match.group(1)
    page_url = f"https://www.tradingview.com/symbols/{slug}/components/"
    fallback = None
    if "-" in slug:
        exchange, ticker = slug.split("-", 1)
        if exchange and ticker:
            fallback = f"SYML:{exchange.upper()};{ticker.upper()}"
    return slug, page_url, fallback


def request_with_retries(
    session: requests.Session,
    method: str,
    url: str,
    timeout: float,
    retries: int,
    **kwargs,
) -> requests.Response:
    last_error = "unknown error"
    for attempt in range(1, retries + 1):
        try:
            response = session.request(method, url, timeout=timeout, **kwargs)
        except requests.RequestException as exc:
            last_error = f"network error: {exc}"
            if attempt < retries:
                time.sleep(min(2 ** attempt, 10))
                continue
            raise ScraperError(last_error) from exc
        if response.status_code == 200:
            return response
        body = response.text.strip().replace("\n", " ")[:200]
        detail = f": {body}" if body else ""
        last_error = f"HTTP {response.status_code}{detail}"
        if response.status_code == 429 or response.status_code >= 500:
            if attempt < retries:
                time.sleep(min(2 ** attempt, 10))
                continue
        break
    raise ScraperError(last_error)


def resolve_constituents_id(
    session: requests.Session,
    page_url: str,
    fallback: str | None,
    timeout: float,
    retries: int,
) -> str:
    """Extract SYML:EXCHANGE;SYMBOL from the components page HTML."""
    headers = {
        "accept": "text/html,application/xhtml+xml",
        "accept-language": "en-US,en;q=0.9",
        "user-agent": USER_AGENT,
    }
    try:
        response = request_with_retries(
            session, "GET", page_url, timeout, retries, headers=headers
        )
        match = CONSTITUENTS_ID_RE.search(response.text)
        if match:
            constituents_id = match.group(1).strip()
            if constituents_id.startswith("SYML:"):
                return constituents_id
        print("Warning: constituents id not found in page HTML; using URL slug fallback", file=sys.stderr)
    except ScraperError as exc:
        if fallback is None:
            raise
        print(f"Warning: could not load page ({exc}); using URL slug fallback", file=sys.stderr)

    if fallback:
        return fallback
    raise ScraperError(
        "Could not resolve constituents id. Pass --constituents-id 'SYML:EXCHANGE;SYMBOL'."
    )


def fetch_scan_page(
    session: requests.Session,
    constituents_id: str,
    page_url: str,
    start: int,
    end: int,
    timeout: float,
    retries: int,
) -> dict:
    payload = {
        "filter": [],
        "options": {"lang": "en"},
        "markets": [],
        "symbols": {"symbolset": [constituents_id]},
        "columns": COLUMNS,
        "sort": {"sortBy": "market_cap_basic", "sortOrder": "desc"},
        "range": [start, end],
        "preset": PRESET,
    }
    headers = {
        "accept": "application/json",
        "content-type": "application/json",
        "origin": "https://www.tradingview.com",
        "referer": page_url,
        "user-agent": USER_AGENT,
    }
    response = request_with_retries(
        session, "POST", SCANNER_URL, timeout, retries, headers=headers, json=payload
    )
    try:
        data = response.json()
    except ValueError as exc:
        raise ScraperError(f"Scanner returned invalid JSON: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("data"), list):
        raise ScraperError("Scanner response has no 'data' list")
    return data


def row_from_scan_item(item: dict) -> dict[str, str]:
    values = item.get("d")
    if not isinstance(values, list):
        raise ScraperError(f"Scanner row has invalid 'd' field: {item}")
    values = list(values) + [None] * (len(COLUMNS) - len(values))
    record = dict(zip(COLUMNS, values))
    symbol = str(item.get("s") or "").strip()
    if ":" in symbol:
        symbol_exchange, symbol_ticker = symbol.split(":", 1)
    else:
        symbol_exchange, symbol_ticker = "", symbol
    exchange = str(record.get("exchange") or symbol_exchange or "").strip()
    ticker = str(record.get("name") or symbol_ticker or "").strip()
    if not symbol or not exchange or not ticker:
        raise ScraperError(f"Constituent misses symbol/exchange/ticker: {item}")
    description = str(record.get("description") or "").strip()
    tv_url = f"https://www.tradingview.com/symbols/{exchange}-{ticker}/"
    return {
        "symbol": symbol,
        "exchange": exchange,
        "ticker": ticker,
        "name": description,
        "price": "" if record.get("close") is None else str(record["close"]),
        "currency": "" if record.get("currency") is None else str(record["currency"]),
        "country": "" if record.get("country") is None else str(record["country"]),
        "market_cap_basic": "" if record.get("market_cap_basic") is None else str(record["market_cap_basic"]),
        "sector": "" if record.get("sector") is None else str(record["sector"]),
        "type": "" if record.get("type") is None else str(record["type"]),
        "tradingview_url": tv_url,
    }


def collect_constituents(
    session: requests.Session,
    constituents_id: str,
    page_url: str,
    page_size: int,
    timeout: float,
    retries: int,
    delay: float,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen_symbols: set[str] = set()
    total: int | None = None
    start = 0
    page_number = 0

    while True:
        page_number += 1
        end = min(start + page_size, MAX_ROWS)
        payload = fetch_scan_page(
            session, constituents_id, page_url, start, end, timeout, retries
        )
        if total is None:
            total = int(payload.get("totalCount") or 0)
            if total <= 0:
                raise ScraperError(f"Scanner reported no constituents for {constituents_id}")
            print(f"Reported total: {total}")

        page_items = payload["data"]
        print(f"Page {page_number}: {len(page_items)} rows (range {start}:{end})")
        if not page_items:
            break

        for item in page_items:
            row = row_from_item_safe(item)
            if row["symbol"] in seen_symbols:
                continue
            seen_symbols.add(row["symbol"])
            rows.append(row)

        start += len(page_items)
        if start >= total or start >= MAX_ROWS:
            break
        if page_number > 200:
            raise ScraperError("Too many pages; aborting to avoid an endless loop")
        if delay:
            time.sleep(delay)

    if len(rows) != total:
        print(
            f"Warning: expected {total} constituents but collected {len(rows)} "
            "(TradingView may include non-equity or duplicate rows)",
            file=sys.stderr,
        )
    return rows


def row_from_item_safe(item: dict) -> dict[str, str]:
    return row_from_scan_item(item)


def derive_output_name(slug: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "_", slug.lower()).strip("_")
    return f"{clean}_constituents.csv"


def write_csv(rows: list[dict[str, str]], output: Path) -> None:
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        temp = output.with_name(output.name + ".part")
        with temp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(output)
    except OSError as exc:
        raise ScraperError(f"cannot write {output}: {exc}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Download all tickers of a TradingView index-components URL "
            "(e.g. https://www.tradingview.com/symbols/IDX-COMPOSITE/components/)."
        )
    )
    parser.add_argument("url", nargs="?", default=DEFAULT_URL, help=f"TradingView components URL (default: {DEFAULT_URL})")
    parser.add_argument("-o", "--output", default=None, help="CSV output path (default: derived from URL slug)")
    parser.add_argument(
        "--constituents-id",
        default=None,
        help="Override TradingView constituents id, e.g. SYML:IDX;COMPOSITE (skips page parsing)",
    )
    parser.add_argument("--page-size", type=int, default=PAGE_SIZE, help=f"Rows per scanner request (default: {PAGE_SIZE}, max {MAX_ROWS})")
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds (default: 30)")
    parser.add_argument("--retries", type=int, default=3, help="Attempts per request (default: 3)")
    parser.add_argument("--delay", type=float, default=0.3, help="Seconds between scanner pages (default: 0.3)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.page_size < 1 or args.page_size > MAX_ROWS:
        parser.error(f"--page-size must be between 1 and {MAX_ROWS}")
    if args.retries < 1:
        parser.error("--retries must be at least 1")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.delay < 0:
        parser.error("--delay must not be negative")

    try:
        slug, page_url, fallback = parse_url(args.url)
        output = Path(args.output).expanduser() if args.output else Path(derive_output_name(slug))
        session = requests.Session()
        if args.constituents_id:
            constituents_id = args.constituents_id.strip()
            if not constituents_id.startswith("SYML:"):
                raise ScraperError("--constituents-id must look like SYML:EXCHANGE;TICKER")
        else:
            constituents_id = resolve_constituents_id(
                session, page_url, fallback, args.timeout, args.retries
            )
        print(f"Components page: {page_url}")
        print(f"Constituents id: {constituents_id}")
        rows = collect_constituents(
            session=session,
            constituents_id=constituents_id,
            page_url=page_url,
            page_size=args.page_size,
            timeout=args.timeout,
            retries=args.retries,
            delay=args.delay,
        )
        if not rows:
            raise ScraperError("No constituents found")
        write_csv(rows, output)
    except ScraperError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote {len(rows)} constituents to {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
