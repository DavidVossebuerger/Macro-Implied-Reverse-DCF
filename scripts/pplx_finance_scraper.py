#!/usr/bin/env python3
"""Download Perplexity Finance financial-statement workbooks (XLSX).

Example:
    python3 pplx_finance_scraper.py \
        "https://www.perplexity.ai/finance/ant/financials?period=quarter&fromYear=2024&fromQuarter=4" \
        --cookie-file pplx_cookies.txt --out exports

The script converts a Finance page URL into the site's Excel download request:
    /api/finance/financials/download?symbol=ANT&period=quarter&...
Each workbook contains the statement tabs (Key Stats, Income Statement,
Balance Sheet, Cash Flow, Segments, Adjusted Metrics, Ratios, where available).
"""

from __future__ import annotations

import argparse
import html
import io
import os
import re
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import requests

BASE_URL = "https://www.perplexity.ai"
DOWNLOAD_URL = f"{BASE_URL}/api/finance/financials/download"
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36"
)
DEFAULT_COOKIE_FILE = Path("pplx_cookies.txt")
VALID_PERIODS = {"annual", "quarter", "ttm"}


class ScraperError(Exception):
    """Raised for configuration, URL, or download errors."""


@dataclass(frozen=True)
class Target:
    page_url: str
    symbol: str
    period: str
    locale: str
    divisor: str
    start_year: int | None = None
    start_quarter: int | None = None
    end_year: int | None = None
    end_quarter: int | None = None

    def filename_stem(self) -> str:
        def range_token(year: int | None, quarter: int | None) -> str | None:
            if year is None:
                return None
            return f"{year}Q{quarter}" if quarter is not None else str(year)

        safe_symbol = re.sub(r"[^A-Za-z0-9._-]+", "_", self.symbol).strip("_") or "UNKNOWN"
        safe_divisor = re.sub(r"[^A-Za-z0-9]+", "_", self.divisor) or "M"
        parts = [safe_symbol.upper(), self.period.upper()]

        start = range_token(self.start_year, self.start_quarter)
        end = range_token(self.end_year, self.end_quarter)
        if start:
            parts.append(start)
        if end:
            parts.append(f"TO_{end}")
        if safe_divisor.upper() != "M":
            parts.append(safe_divisor.upper())
        parts.append("FROM_PERPLEXITY")
        return "_".join(parts)

    @property
    def filename(self) -> str:
        return f"{self.filename_stem()}.xlsx"

    def api_params(self) -> dict[str, str]:
        params: dict[str, str] = {
            "symbol": self.symbol,
            "period": self.period,
            "locale": self.locale,
            "divisor": self.divisor,
            "filename": self.filename_stem(),
            "useV3": "true",
        }
        if self.start_year is not None:
            params["startFiscalYear"] = str(self.start_year)
        if self.start_quarter is not None:
            params["startFiscalQuarter"] = str(self.start_quarter)
        if self.end_year is not None:
            params["endFiscalYear"] = str(self.end_year)
        if self.end_quarter is not None:
            params["endFiscalQuarter"] = str(self.end_quarter)
        return params


def _first(query: dict[str, list[str]], key: str) -> str | None:
    values = query.get(key)
    return values[0].strip() if values and values[0].strip() else None


def _parse_year(value: str | None, field: str) -> int | None:
    if value is None:
        return None
    try:
        year = int(value)
    except ValueError as exc:
        raise ScraperError(f"Invalid {field}: {value!r} is not a year") from exc
    if not 1900 <= year <= 2100:
        raise ScraperError(f"Invalid {field}: {year} is out of range")
    return year


def _parse_quarter(value: str | None, field: str) -> int | None:
    if value is None:
        return None
    try:
        quarter = int(value)
    except ValueError as exc:
        raise ScraperError(f"Invalid {field}: {value!r} is not a quarter") from exc
    if quarter not in (1, 2, 3, 4):
        raise ScraperError(f"Invalid {field}: {quarter} must be 1, 2, 3, or 4")
    return quarter


def parse_page_url(url: str) -> Target:
    candidate = url.strip()
    if not candidate:
        raise ScraperError("Empty URL")
    if not re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", candidate):
        candidate = "https://" + candidate.lstrip("/")

    parts = urlsplit(candidate)
    host = (parts.hostname or "").lower()
    if host != "perplexity.ai" and not host.endswith(".perplexity.ai"):
        raise ScraperError(f"Not a perplexity.ai URL: {url}")

    match = re.match(r"^/finance/([^/]+)/financials/?$", parts.path, re.IGNORECASE)
    if not match:
        raise ScraperError(
            f"Expected a /finance/<ticker>/financials URL, got: {url}"
        )

    symbol = unquote(match.group(1)).strip()
    if not symbol:
        raise ScraperError(f"Could not read a ticker from URL: {url}")

    query = parse_qs(parts.query)
    period = (_first(query, "period") or "annual").lower()
    if period not in VALID_PERIODS:
        raise ScraperError(
            f"Unsupported period {period!r}; use one of: {', '.join(sorted(VALID_PERIODS))}"
        )

    start_year = _parse_year(_first(query, "fromYear"), "fromYear")
    start_quarter = _parse_quarter(_first(query, "fromQuarter"), "fromQuarter")
    end_year = _parse_year(_first(query, "toYear"), "toYear")
    end_quarter = _parse_quarter(_first(query, "toQuarter"), "toQuarter")
    if start_quarter is not None and start_year is None:
        raise ScraperError("fromQuarter needs fromYear in the URL")
    if end_quarter is not None and end_year is None:
        raise ScraperError("toQuarter needs toYear in the URL")

    return Target(
        page_url=candidate,
        symbol=symbol,
        period=period,
        locale=_first(query, "locale") or "en-US",
        divisor=(_first(query, "divisor") or "M").upper(),
        start_year=start_year,
        start_quarter=start_quarter,
        end_year=end_year,
        end_quarter=end_quarter,
    )


def _cookies_from_netscape(text: str) -> str | None:
    pairs: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("#HttpOnly_"):
            line = line[len("#HttpOnly_") :]
        elif not line or line.startswith("#"):
            continue
        columns = line.split("\t")
        if len(columns) < 7:
            continue
        domain = columns[0].lstrip(".").lower()
        if domain == "perplexity.ai" or domain.endswith(".perplexity.ai"):
            pairs.append(f"{columns[5]}={columns[6]}")
    return "; ".join(pairs) if pairs else None


def cookie_header_from_text(text: str) -> str:
    """Accept a raw Cookie header, a Netscape cookies.txt, or a curl command."""
    netscape = _cookies_from_netscape(text)
    if netscape:
        return netscape

    curl_b = re.search(r"(?:^|\s)(?:-b|--cookie)\s+(['\"])(.*?)\1", text, re.DOTALL)
    if curl_b:
        return curl_b.group(2).strip()

    curl_header = re.search(
        r"-H\s+(['\"])cookie:\s*(.*?)\1", text, re.IGNORECASE | re.DOTALL
    )
    if curl_header:
        return curl_header.group(2).strip()

    header_line = re.search(r"^\s*cookie:\s*(.+)$", text, re.IGNORECASE | re.MULTILINE)
    if header_line:
        return header_line.group(1).strip().strip("'\"")

    raw = " ".join(
        line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")
    )
    return raw


def load_cookie_header(args: argparse.Namespace) -> str:
    if args.cookie:
        raw = args.cookie.strip()
    elif args.cookie_file:
        path = Path(args.cookie_file).expanduser()
        if not path.is_file():
            raise ScraperError(f"Cookie file not found: {path}")
        raw = cookie_header_from_text(path.read_text(encoding="utf-8"))
    elif os.environ.get("PPLX_COOKIE"):
        raw = os.environ["PPLX_COOKIE"].strip()
    elif os.environ.get("PPLX_COOKIE_FILE"):
        path = Path(os.environ["PPLX_COOKIE_FILE"]).expanduser()
        if not path.is_file():
            raise ScraperError(f"PPLX_COOKIE_FILE not found: {path}")
        raw = cookie_header_from_text(path.read_text(encoding="utf-8"))
    elif DEFAULT_COOKIE_FILE.is_file():
        raw = cookie_header_from_text(DEFAULT_COOKIE_FILE.read_text(encoding="utf-8"))
    else:
        raise ScraperError(
            "No Perplexity cookies configured. Pass --cookie-file FILE, set "
            "PPLX_COOKIE_FILE, or create pplx_cookies.txt. A raw Cookie header, "
            "a Netscape cookies.txt export, or a copied curl command all work."
        )

    if not raw or "=" not in raw:
        raise ScraperError("Cookie data is empty or invalid (expected name=value pairs)")
    return raw


def xlsx_sheet_names(data: bytes) -> list[str]:
    """Return sheet names when data is a valid XLSX workbook; otherwise raise."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = set(archive.namelist())
            if "[Content_Types].xml" not in names or "xl/workbook.xml" not in names:
                raise ScraperError("Response is a ZIP file but not an Excel workbook")
            workbook_xml = archive.read("xl/workbook.xml").decode("utf-8", errors="replace")
    except zipfile.BadZipFile as exc:
        raise ScraperError("Response is not a valid XLSX file") from exc

    sheets = [
        html.unescape(name)
        for name in re.findall(r"<sheet\b[^>]*\bname=\"([^\"]+)\"", workbook_xml)
    ]
    if not sheets:
        raise ScraperError("Excel workbook contains no sheets")
    return sheets


def read_valid_xlsx(path: Path) -> list[str] | None:
    if not path.is_file():
        return None
    try:
        return xlsx_sheet_names(path.read_bytes())
    except (OSError, ScraperError):
        return None


def download_workbook(
    session: requests.Session,
    target: Target,
    cookie_header: str,
    user_agent: str,
    timeout: float,
    retries: int,
) -> tuple[bytes, list[str]]:
    headers = {
        "accept": "*/*",
        "accept-language": "en-US,en;q=0.9",
        "user-agent": user_agent,
        "referer": target.page_url,
        "cookie": cookie_header,
    }
    params = target.api_params()
    last_error = "unknown error"

    for attempt in range(1, retries + 1):
        try:
            response = session.get(
                DOWNLOAD_URL,
                params=params,
                headers=headers,
                timeout=timeout,
            )
        except requests.RequestException as exc:
            last_error = f"network error: {exc}"
            if attempt < retries:
                time.sleep(min(2 ** attempt, 10))
                continue
            raise ScraperError(last_error) from exc

        if response.status_code == 200:
            try:
                sheets = xlsx_sheet_names(response.content)
                return response.content, sheets
            except ScraperError:
                last_error = (
                    "HTTP 200 but the response is not an XLSX file "
                    f"(content-type: {response.headers.get('content-type', 'unknown')})"
                )
                # A 200 with HTML is usually a Cloudflare challenge or login page.
                break

        body = response.text.strip().replace("\n", " ")[:200]
        if response.status_code == 403:
            last_error = (
                "HTTP 403 (Cloudflare blocked the request). Refresh the Perplexity "
                "cookies from a browser session and update the cookie file."
            )
            if attempt < retries:
                time.sleep(min(2 ** attempt, 10))
                continue
        elif response.status_code == 429:
            last_error = "HTTP 429 (rate limited). Increase --delay and try again."
            if attempt < retries:
                time.sleep(min(2 ** attempt, 10))
                continue
        elif response.status_code >= 500:
            detail = f": {body}" if body else ""
            last_error = f"HTTP {response.status_code}{detail}"
            if attempt < retries:
                time.sleep(min(2 ** attempt, 10))
                continue
        else:
            detail = f": {body}" if body else ""
            last_error = f"HTTP {response.status_code}{detail}"
            break

    raise ScraperError(last_error)


def collect_urls(args: argparse.Namespace, parser: argparse.ArgumentParser) -> list[str]:
    urls = list(args.urls)

    if args.input:
        input_path = Path(args.input).expanduser()
        if not input_path.is_file():
            parser.error(f"Input file not found: {input_path}")
        urls.extend(input_path.read_text(encoding="utf-8").splitlines())

    if not urls and not sys.stdin.isatty():
        urls.extend(sys.stdin.read().splitlines())

    cleaned: list[str] = []
    seen: set[str] = set()
    for entry in urls:
        url = entry.strip()
        if not url or url.startswith("#"):
            continue
        if url not in seen:
            seen.add(url)
            cleaned.append(url)

    if not cleaned:
        parser.error("No URLs given. Pass URLs, use --input FILE, or pipe a list on stdin.")
    return cleaned


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Download Perplexity Finance Excel workbooks from "
            "/finance/<ticker>/financials page URLs."
        ),
        epilog=(
            "Cookies: pass --cookie-file (raw Cookie header, Netscape cookies.txt, "
            "or a copied curl command), --cookie, or set PPLX_COOKIE_FILE / "
            "PPLX_COOKIE. Default file: pplx_cookies.txt"
        ),
    )
    parser.add_argument("urls", nargs="*", help="One or more Perplexity Finance page URLs")
    parser.add_argument("-i", "--input", help="Text file with one URL per line (# comments allowed)")
    parser.add_argument("-o", "--out", default="exports", help="Output directory (default: exports)")
    cookie_group = parser.add_mutually_exclusive_group()
    cookie_group.add_argument("--cookie", help="Raw Cookie header value")
    cookie_group.add_argument(
        "--cookie-file",
        help="File with cookie data (raw header, Netscape cookies.txt, or curl command)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Re-download existing files")
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Seconds to wait between downloads (default: 1.0)",
    )
    parser.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout in seconds (default: 60)")
    parser.add_argument(
        "--retries", type=int, default=3, help="Attempts per URL on transient errors (default: 3)"
    )
    parser.add_argument("--user-agent", default=DEFAULT_USER_AGENT, help="Override the User-Agent header")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.retries < 1:
        parser.error("--retries must be at least 1")
    if args.delay < 0:
        parser.error("--delay must not be negative")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    try:
        cookie_header = load_cookie_header(args)
    except ScraperError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    urls = collect_urls(args, parser)
    targets: list[Target] = []
    for url in urls:
        try:
            targets.append(parse_page_url(url))
        except ScraperError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

    out_dir = Path(args.out).expanduser()
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"Error: cannot create output directory {out_dir}: {exc}", file=sys.stderr)
        return 2

    downloaded = skipped = failed = 0
    session = requests.Session()

    try:
        for index, target in enumerate(targets, start=1):
            out_path = out_dir / target.filename
            if not args.overwrite:
                existing_sheets = read_valid_xlsx(out_path)
                if existing_sheets is not None:
                    skipped += 1
                    print(
                        f"[{index}/{len(targets)}] SKIP {target.filename} "
                        f"(exists, {len(existing_sheets)} sheets)"
                    )
                    continue

            try:
                data, sheets = download_workbook(
                    session=session,
                    target=target,
                    cookie_header=cookie_header,
                    user_agent=args.user_agent,
                    timeout=args.timeout,
                    retries=args.retries,
                )
                temp_path = out_path.with_name(out_path.name + ".part")
                try:
                    temp_path.write_bytes(data)
                    os.replace(temp_path, out_path)
                except OSError as exc:
                    try:
                        temp_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise ScraperError(f"cannot write {out_path}: {exc}") from exc

                downloaded += 1
                sheet_list = ", ".join(sheets)
                print(
                    f"[{index}/{len(targets)}] OK   {target.filename} "
                    f"({len(data):,} bytes, {len(sheets)} sheets: {sheet_list})"
                )
            except ScraperError as exc:
                failed += 1
                print(f"[{index}/{len(targets)}] FAIL {target.page_url}: {exc}", file=sys.stderr)

            if args.delay and index < len(targets):
                time.sleep(args.delay)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130

    print(
        f"Summary: downloaded={downloaded}, skipped={skipped}, failed={failed}, "
        f"output={out_dir.resolve()}"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
