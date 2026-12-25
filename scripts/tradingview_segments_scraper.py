#!/usr/bin/env python3
"""Download annual revenue segment data from TradingView's financials-segments page.

Example:
    python3 tradingview_segments_scraper.py \\
        "https://de.tradingview.com/symbols/XETR-SAP/financials-segments/" \\
        -o sap_segments.csv

How it works:
1. Parse the symbol from the URL slug, e.g. ``XETR-SAP`` -> ``XETR:SAP``.
2. Connect to TradingView's public quote WebSocket
   (``wss://data.tradingview.com/socket.io/websocket``) with the same
   ``quote_create_session`` / ``quote_add_symbols`` handshake the page uses.
3. Read the quote snapshot fields ``revenue_seg_by_business_h`` (revenue by
   source/business line) and ``revenue_seg_by_region_h`` (revenue by country
   or region). Each item has ``date`` (fiscal year) and a ``segments`` list of
   ``{label, value}``.
4. Write one tidy CSV row per symbol, fiscal year and segment. Values are in
   the company's reporting currency (``currency`` column). ``share_pct`` is the
   share of the sum of positive segments in that year, matching the chart on
   the TradingView page.

No login is required. This uses TradingView's public web endpoints; respect
their terms and keep request rates low.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import re
import sys
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import websockets

WS_URL = "wss://data.tradingview.com/socket.io/websocket"
ORIGIN = "https://de.tradingview.com"
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
SEGMENTS_PATH_RE = re.compile(r"^/symbols/([^/]+)/financials-segments/?$", re.IGNORECASE)
PLAIN_SYMBOL_RE = re.compile(r"^[A-Za-z0-9_.]+:[A-Za-z0-9_.-]+$")
PLAIN_SLUG_RE = re.compile(r"^[A-Za-z0-9_.]+-[A-Za-z0-9_.-]+$")
CSV_FIELDS = [
    "symbol",
    "exchange",
    "ticker",
    "name",
    "currency",
    "sector",
    "industry",
    "country",
    "fiscal_year",
    "segmentation",
    "segment",
    "value",
    "share_pct",
]
SEGMENTATION_FIELDS = [
    ("business", "revenue_seg_by_business_h"),
    ("region", "revenue_seg_by_region_h"),
]


class ScraperError(Exception):
    """Raised for configuration, URL, or scrape errors."""


@dataclass(frozen=True)
class Target:
    input_value: str
    symbol: str
    exchange: str
    ticker: str
    slug: str
    page_url: str

    def filename_stem(self) -> str:
        return re.sub(r"[^A-Za-z0-9._-]+", "_", self.symbol).strip("_") or "UNKNOWN"


def parse_target(value: str) -> Target:
    text = value.strip()
    if not text:
        raise ScraperError("Empty URL or symbol")

    if "://" in text or "/" in text:
        candidate = text
        if not re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", candidate):
            candidate = "https://" + candidate.lstrip("/")
        parts = urllib.parse.urlsplit(candidate)
        host = (parts.hostname or "").lower()
        if host != "tradingview.com" and not host.endswith(".tradingview.com"):
            raise ScraperError(f"Not a TradingView URL: {value}")
        match = SEGMENTS_PATH_RE.match(parts.path)
        if not match:
            raise ScraperError(
                "URL must point to a financials-segments page, e.g. "
                "https://de.tradingview.com/symbols/XETR-SAP/financials-segments/"
            )
        slug = urllib.parse.unquote(match.group(1)).strip()
        if not slug:
            raise ScraperError(f"Could not read a symbol slug from URL: {value}")
    elif PLAIN_SYMBOL_RE.match(text):
        exchange, ticker = text.split(":", 1)
        slug = f"{exchange.upper()}-{ticker}"
    elif PLAIN_SLUG_RE.match(text):
        slug = text
    else:
        raise ScraperError(
            f"Unsupported input {value!r}. Pass a TradingView financials-segments "
            "URL, EXCHANGE:TICKER, or EXCHANGE-TICKER."
        )

    if "-" not in slug:
        raise ScraperError(f"Could not derive EXCHANGE-TICKER from slug: {slug}")

    exchange, ticker = slug.split("-", 1)
    exchange = exchange.strip().upper()
    ticker = ticker.strip()
    if not exchange or not ticker:
        raise ScraperError(f"Could not derive EXCHANGE-TICKER from slug: {slug}")
    symbol = f"{exchange}:{ticker}"
    page_url = f"{ORIGIN}/symbols/{slug}/financials-segments/"
    return Target(
        input_value=value,
        symbol=symbol,
        exchange=exchange,
        ticker=ticker,
        slug=slug,
        page_url=page_url,
    )


def _frame(method: str, params: list[Any]) -> str:
    payload = json.dumps({"m": method, "p": params}, separators=(",", ":"))
    return f"~m~{len(payload)}~m~{payload}"


async def fetch_quote(target: Target, timeout: float) -> dict[str, Any]:
    """Fetch the merged quote snapshot for one symbol via the quote WebSocket."""
    date = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
    from_param = f"symbols/{target.slug}/financials-segments/"
    query = urllib.parse.urlencode({"from": from_param, "date": date, "auth": "sessionid"})
    url = f"{WS_URL}?{query}"
    session_id = f"qs_segments_{int(time.time() * 1000)}"
    headers = {"Origin": ORIGIN, "User-Agent": USER_AGENT}

    merged: dict[str, Any] = {}
    status: str | None = None
    error_message: str | None = None

    async with websockets.connect(
        url,
        additional_headers=headers,
        max_size=None,
        open_timeout=timeout,
    ) as ws:
        await ws.send(_frame("set_data_quality", ["low"]))
        await ws.send(_frame("set_locale", ["en", "US"]))
        await ws.send(_frame("set_auth_token", ["unauthorized_user_token"]))
        await ws.send(_frame("quote_create_session", [session_id]))
        await ws.send(_frame("quote_add_symbols", [session_id, target.symbol]))
        await ws.send(_frame("quote_fast_symbols", [session_id, target.symbol]))

        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
            except asyncio.TimeoutError:
                break
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")

            for part in re.split(r"~m~\d+~m~", raw):
                part = part.strip()
                if not part:
                    continue
                if part.startswith("~h~"):
                    await ws.send(f"~m~{len(part)}~m~{part}")
                    continue
                try:
                    message = json.loads(part)
                except ValueError:
                    continue
                method = message.get("m")
                params = message.get("p") or []
                if method == "qsd" and len(params) >= 2 and isinstance(params[1], dict):
                    quote = params[1]
                    if quote.get("n") != target.symbol:
                        continue
                    status = str(quote.get("s") or status or "")
                    if status != "ok":
                        error_message = str(quote.get("errmsg") or quote.get("err") or status)
                    values = quote.get("v")
                    if isinstance(values, dict):
                        merged.update(values)
                elif method == "quote_completed" and len(params) >= 2:
                    if params[1] == target.symbol:
                        break
            else:
                continue
            break

    if status and status != "ok":
        detail = f": {error_message}" if error_message else ""
        raise ScraperError(f"TradingView returned status {status!r} for {target.symbol}{detail}")
    if not merged:
        raise ScraperError(f"No quote data returned for {target.symbol} (timeout after {timeout:g}s)")
    return merged


async def fetch_with_retries(target: Target, timeout: float, retries: int, delay: float) -> dict[str, Any]:
    last_error = "unknown error"
    for attempt in range(1, retries + 1):
        try:
            return await fetch_quote(target, timeout)
        except (ScraperError, OSError, asyncio.TimeoutError, websockets.WebSocketException) as exc:
            last_error = str(exc) or type(exc).__name__
            if attempt < retries:
                await asyncio.sleep(min(delay * (2 ** (attempt - 1)), 10.0))
    raise ScraperError(last_error)


def _format_number(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if number.is_integer():
        return str(int(number))
    rounded = format(number, ".2f").rstrip("0").rstrip(".")
    return rounded


def segment_rows(target: Target, quote: dict[str, Any]) -> list[dict[str, str]]:
    name = str(quote.get("short_description") or quote.get("description") or "").strip()
    metadata = {
        "symbol": target.symbol,
        "exchange": target.exchange,
        "ticker": target.ticker,
        "name": name,
        "currency": str(
            quote.get("fundamental_currency_code") or quote.get("currency_code") or ""
        ).strip(),
        "sector": str(quote.get("sector") or "").strip(),
        "industry": str(quote.get("industry") or "").strip(),
        "country": str(quote.get("country") or "").strip(),
    }

    rows: list[dict[str, str]] = []
    for segmentation, field in SEGMENTATION_FIELDS:
        years = quote.get(field)
        if not isinstance(years, list):
            continue
        for year_entry in years:
            if not isinstance(year_entry, dict):
                continue
            fiscal_year = year_entry.get("date")
            segments = year_entry.get("segments")
            if fiscal_year is None or not isinstance(segments, list):
                continue
            clean_segments: list[tuple[str, float]] = []
            for item in segments:
                if not isinstance(item, dict):
                    continue
                label = str(item.get("label") or "").strip()
                if not label:
                    continue
                try:
                    value = float(item.get("value"))
                except (TypeError, ValueError):
                    continue
                clean_segments.append((label, value))
            positive_total = sum(value for _, value in clean_segments if value > 0)
            for label, value in sorted(clean_segments, key=lambda pair: pair[1], reverse=True):
                share = ""
                if positive_total > 0:
                    share = f"{value / positive_total * 100:.4f}"
                rows.append(
                    {
                        **metadata,
                        "fiscal_year": str(int(fiscal_year)),
                        "segmentation": segmentation,
                        "segment": label,
                        "value": _format_number(value),
                        "share_pct": share,
                    }
                )
    # Keep the source order: year descending, then segmentation, then value descending.
    rows.sort(
        key=lambda row: (
            -int(row["fiscal_year"]),
            0 if row["segmentation"] == "business" else 1,
            -float(row["value"] or 0),
        )
    )
    return rows


def raw_payload(target: Target, quote: dict[str, Any]) -> dict[str, Any]:
    return {
        "symbol": target.symbol,
        "exchange": target.exchange,
        "ticker": target.ticker,
        "page_url": target.page_url,
        "name": quote.get("short_description") or quote.get("description"),
        "currency": quote.get("fundamental_currency_code") or quote.get("currency_code"),
        "sector": quote.get("sector"),
        "industry": quote.get("industry"),
        "country": quote.get("country"),
        "fiscal_period_fy": quote.get("fiscal_period_fy"),
        "revenue_fy": quote.get("revenue_fy"),
        "revenue_seg_by_business_h": quote.get("revenue_seg_by_business_h"),
        "revenue_seg_by_region_h": quote.get("revenue_seg_by_region_h"),
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def write_csv(rows: list[dict[str, str]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name + ".part")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(output)


def write_raw_json(target: Target, quote: dict[str, Any], raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    output = raw_dir / f"{target.filename_stem()}.json"
    temp = output.with_name(output.name + ".part")
    temp.write_text(json.dumps(raw_payload(target, quote), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(output)


def collect_inputs(args: argparse.Namespace, parser: argparse.ArgumentParser) -> list[str]:
    entries = list(args.items)
    if args.input:
        input_path = Path(args.input).expanduser()
        if not input_path.is_file():
            parser.error(f"Input file not found: {input_path}")
        entries.extend(input_path.read_text(encoding="utf-8").splitlines())
    if not entries and not sys.stdin.isatty():
        entries.extend(sys.stdin.read().splitlines())

    cleaned: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        value = entry.strip()
        if not value or value.startswith("#"):
            continue
        if value not in seen:
            seen.add(value)
            cleaned.append(value)
    if not cleaned:
        parser.error("No URLs or symbols given. Pass items, use --input FILE, or pipe a list on stdin.")
    return cleaned


async def run(args: argparse.Namespace) -> int:
    targets: list[Target] = []
    parse_failures = 0
    for value in collect_inputs(args, args.parser):
        try:
            targets.append(parse_target(value))
        except ScraperError as exc:
            parse_failures += 1
            print(f"Error: {exc}", file=sys.stderr, flush=True)
    if not targets:
        print("No valid symbols to scrape; output not written.", file=sys.stderr, flush=True)
        return 2

    output = Path(args.output).expanduser()
    raw_dir = Path(args.raw_dir).expanduser() if args.raw_dir else None
    results: dict[int, tuple[Target, list[dict[str, str]] | None, str | None]] = {}
    semaphore = asyncio.Semaphore(max(1, args.workers))
    completed = 0

    async def scrape_one(index: int, target: Target) -> None:
        nonlocal completed
        async with semaphore:
            if index > 0 and args.delay:
                await asyncio.sleep(args.delay)
            try:
                quote = await fetch_with_retries(target, args.timeout, args.retries, 0.5)
                rows = segment_rows(target, quote)
                if raw_dir is not None:
                    write_raw_json(target, quote, raw_dir)
                results[index] = (target, rows, None)
            except ScraperError as exc:
                results[index] = (target, None, str(exc))
            completed += 1
            current, rows, error = results[index]
            if error is None and rows is not None:
                years = sorted({int(row["fiscal_year"]) for row in rows})
                business = sum(1 for row in rows if row["segmentation"] == "business")
                region = sum(1 for row in rows if row["segmentation"] == "region")
                year_text = f"{years[0]}-{years[-1]}" if years else "no years"
                print(
                    f"[{completed}/{len(targets)}] OK   {current.symbol} "
                    f"({business} business rows, {region} region rows, {year_text})",
                    flush=True,
                )
            else:
                print(f"[{completed}/{len(targets)}] FAIL {current.symbol}: {error}", file=sys.stderr, flush=True)

    await asyncio.gather(*(scrape_one(index, target) for index, target in enumerate(targets)))

    all_rows: list[dict[str, str]] = []
    failed = parse_failures
    for index in range(len(targets)):
        target, rows, error = results[index]
        if error is not None or rows is None:
            failed += 1
            continue
        all_rows.extend(rows)

    if all_rows or not failed:
        write_csv(all_rows, output)
        print(f"Wrote {len(all_rows)} rows to {output.resolve()}")
    else:
        print("No data scraped; output not written.", file=sys.stderr)
    return 1 if failed else 0


def rows_name(quote: dict[str, Any]) -> str:
    return str(quote.get("short_description") or quote.get("description") or "").strip()


def rows_currency(quote: dict[str, Any]) -> str:
    return str(quote.get("fundamental_currency_code") or quote.get("currency_code") or "").strip()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Download annual revenue segment data (business lines and regions) from "
            "TradingView financials-segments page URLs."
        )
    )
    parser.add_argument(
        "items",
        nargs="*",
        help=(
            "TradingView financials-segments URLs, EXCHANGE:TICKER, or "
            "EXCHANGE-TICKER (e.g. XETR:SAP)"
        ),
    )
    parser.add_argument("-i", "--input", help="Text file with one URL/symbol per line (# comments allowed)")
    parser.add_argument(
        "-o",
        "--output",
        default="tradingview_segments.csv",
        help="CSV output path (default: tradingview_segments.csv)",
    )
    parser.add_argument(
        "--raw-dir",
        default=None,
        help="Optional directory for one raw JSON file per symbol (full segment arrays)",
    )
    parser.add_argument("--timeout", type=float, default=15.0, help="WebSocket wait timeout in seconds (default: 15)")
    parser.add_argument("--retries", type=int, default=3, help="Attempts per symbol (default: 3)")
    parser.add_argument("--delay", type=float, default=0.5, help="Seconds between symbols (default: 0.5)")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent WebSocket fetches (default: 1)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.parser = parser
    if args.retries < 1:
        parser.error("--retries must be at least 1")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.delay < 0:
        parser.error("--delay must not be negative")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except OSError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
