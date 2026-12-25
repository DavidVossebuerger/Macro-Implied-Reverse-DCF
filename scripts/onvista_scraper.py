#!/usr/bin/env python3
"""Download all constituents of the Onvista US Tech 100 index.

The Onvista index page loads its constituent table from:
    https://api.onvista.de/api/v2/indices/100/constituents
        ?order=ASC&page=0&perPage=50&pricePerformanceType=INTRADAY&sort=NAME

Pages are zero-based. The script fetches all pages until the API's reported
total is reached and writes a CSV with:
    name, isin, ticker, onvista_symbol, wkn, exchange, onvista_url

`ticker` is the US home ticker (homeSymbol), e.g. ADBE or GOOGL.
`onvista_symbol` is Onvista's own ticker (symbol), e.g. ADB or ABEA.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from urllib.parse import urlencode

import requests

API_TEMPLATE = "https://api.onvista.de/api/v2/indices/{index_id}/constituents"
PAGE_URL_TEMPLATE = (
    "https://www.onvista.de/index/einzelwerte/US-Tech-100-Index-100?notation={notation}"
)
DEFAULT_INDEX_ID = "100"
DEFAULT_NOTATION = "126161719"
PER_PAGE = 50
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36"
)
CSV_FIELDS = [
    "name",
    "isin",
    "ticker",
    "onvista_symbol",
    "wkn",
    "exchange",
    "onvista_url",
]


class ScraperError(Exception):
    pass


def fetch_page(
    session: requests.Session,
    url: str,
    referer: str,
    timeout: float,
    retries: int,
) -> dict:
    headers = {
        "accept": "application/json",
        "accept-language": "de-DE,de;q=0.9,en;q=0.8",
        "referer": referer,
        "origin": "https://www.onvista.de",
        "user-agent": USER_AGENT,
    }
    last_error = "unknown error"
    for attempt in range(1, retries + 1):
        try:
            response = session.get(url, headers=headers, timeout=timeout)
        except requests.RequestException as exc:
            last_error = f"network error: {exc}"
            if attempt < retries:
                time.sleep(min(2 ** attempt, 10))
                continue
            raise ScraperError(last_error) from exc

        if response.status_code == 200:
            try:
                payload = response.json()
            except ValueError as exc:
                raise ScraperError(f"API returned invalid JSON: {exc}") from exc
            if not isinstance(payload, dict) or not isinstance(payload.get("list"), list):
                raise ScraperError("API response has no 'list' field")
            return payload

        body = response.text.strip().replace("\n", " ")[:200]
        detail = f": {body}" if body else ""
        last_error = f"HTTP {response.status_code}{detail}"
        if response.status_code == 429 or response.status_code >= 500:
            if attempt < retries:
                time.sleep(min(2 ** attempt, 10))
                continue
        break
    raise ScraperError(last_error)


def row_from_item(item: dict) -> dict[str, str]:
    instrument = item.get("instrument") or {}
    quote = item.get("quote") or {}
    market = quote.get("market") or {}
    urls = instrument.get("urls") or {}
    return {
        "name": (instrument.get("name") or "").strip(),
        "isin": (instrument.get("isin") or "").strip(),
        "ticker": (instrument.get("homeSymbol") or "").strip(),
        "onvista_symbol": (instrument.get("symbol") or "").strip(),
        "wkn": (instrument.get("wkn") or "").strip(),
        "exchange": (market.get("name") or "").strip(),
        "onvista_url": (urls.get("WEBSITE") or "").strip(),
    }


def collect_constituents(
    session: requests.Session,
    index_id: str,
    notation: str,
    timeout: float,
    retries: int,
    delay: float,
) -> list[dict[str, str]]:
    referer = PAGE_URL_TEMPLATE.format(notation=notation)
    rows: list[dict[str, str]] = []
    seen_isins: set[str] = set()
    total: int | None = None
    page = 0

    while True:
        params = {
            "order": "ASC",
            "page": str(page),
            "perPage": str(PER_PAGE),
            "pricePerformanceType": "INTRADAY",
            "sort": "NAME",
        }
        url = API_TEMPLATE.format(index_id=index_id) + "?" + urlencode(params)
        payload = fetch_page(session, url, referer, timeout, retries)
        if total is None:
            total = int(payload.get("total") or 0)
            if total <= 0:
                raise ScraperError("API reported no constituents")
            print(f"Reported total: {total}")

        page_items = payload["list"]
        print(f"Page {page + 1}: {len(page_items)} items")
        if not page_items:
            break

        for item in page_items:
            row = row_from_item(item)
            if not row["name"] or not row["isin"] or not row["ticker"]:
                raise ScraperError(
                    f"Constituent on page {page + 1} misses name, ISIN, or ticker: {row}"
                )
            if row["isin"] in seen_isins:
                continue
            seen_isins.add(row["isin"])
            rows.append(row)

        page += 1
        if len(rows) >= total:
            break
        if page > 100:
            raise ScraperError("Too many pages; aborting to avoid an endless loop")
        if delay:
            time.sleep(delay)

    if len(rows) != total:
        print(
            f"Warning: expected {total} constituents but collected {len(rows)}",
            file=sys.stderr,
        )
    return rows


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
        description="Download all US Tech 100 constituents (name, ISIN, ticker) from Onvista."
    )
    parser.add_argument(
        "-o",
        "--output",
        default="us_tech_100_constituents.csv",
        help="CSV output path (default: us_tech_100_constituents.csv)",
    )
    parser.add_argument(
        "--index-id",
        default=DEFAULT_INDEX_ID,
        help=f"Onvista internal index id (default: {DEFAULT_INDEX_ID})",
    )
    parser.add_argument(
        "--notation",
        default=DEFAULT_NOTATION,
        help=f"Onvista notation id for the page referer (default: {DEFAULT_NOTATION})",
    )
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds (default: 30)")
    parser.add_argument("--retries", type=int, default=3, help="Attempts per page (default: 3)")
    parser.add_argument("--delay", type=float, default=0.5, help="Seconds between pages (default: 0.5)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.retries < 1:
        parser.error("--retries must be at least 1")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.delay < 0:
        parser.error("--delay must not be negative")

    session = requests.Session()
    try:
        rows = collect_constituents(
            session=session,
            index_id=str(args.index_id),
            notation=str(args.notation),
            timeout=args.timeout,
            retries=args.retries,
            delay=args.delay,
        )
        if not rows:
            raise ScraperError("No constituents found")
        output = Path(args.output).expanduser()
        write_csv(rows, output)
    except ScraperError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote {len(rows)} constituents to {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
