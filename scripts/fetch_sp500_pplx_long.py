#!/usr/bin/env python3
"""Parallel download of long-history Perplexity Finance workbooks for S&P 500 tickers.

Reads cookies from --cookie-file or PPLX_COOKIE_FILE, requests quarterly data
from 2009Q1 through 2027Q3 (Perplexity clamps to its earliest available period,
typically 2015Q1), and writes XLSX workbooks atomically.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

BASE = "https://www.perplexity.ai"
DOWNLOAD_URL = f"{BASE}/api/finance/financials/download"
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36"
)
LOCAL = threading.local()
PRINT_LOCK = threading.Lock()


def get_session() -> requests.Session:
    if not hasattr(LOCAL, "session"):
        s = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=4)
        s.mount("https://", adapter)
        LOCAL.session = s
    return LOCAL.session


def load_cookie(path: str) -> str:
    cookie = Path(path).read_text(encoding="utf-8").strip()
    if "=" not in cookie:
        raise SystemExit(f"Invalid cookie file: {path}")
    return cookie


def is_valid_xlsx(data: bytes) -> bool:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = set(z.namelist())
            if "xl/workbook.xml" not in names:
                return False
            xml = z.read("xl/workbook.xml").decode("utf-8", errors="replace")
            return "INCOME_STATEMENT" in xml
    except Exception:
        return False


def fetch_one(ticker: str, out_dir: Path, cookie: str, retries: int, timeout: float, overwrite: bool, account_id: str = "") -> dict:
    symbol = ticker.replace("-", ".")
    safe = symbol.replace("/", "_")
    filename = f"{safe}_QUARTER_2009Q1_TO_2027Q3_FROM_PERPLEXITY.xlsx"
    out_path = out_dir / filename
    if out_path.exists() and not overwrite:
        try:
            if is_valid_xlsx(out_path.read_bytes()):
                return {"ticker": ticker, "status": "SKIP", "file": str(out_path), "bytes": out_path.stat().st_size}
        except OSError:
            pass

    params = {
        "symbol": symbol,
        "period": "quarter",
        "locale": "en-US",
        "divisor": "M",
        "filename": filename[:-5],
        "useV3": "true",
        "startFiscalYear": "2009",
        "startFiscalQuarter": "1",
        "endFiscalYear": "2027",
        "endFiscalQuarter": "3",
    }
    headers = {
        "accept": "*/*",
        "accept-language": "en-US,en;q=0.9",
        "referer": f"https://www.perplexity.ai/finance/{symbol.lower()}/financials",
        "user-agent": USER_AGENT,
        "x-app-apiclient": "default",
        "x-app-apiversion": "2.18",
        "x-perplexity-request-reason": "finance",
        "x-perplexity-request-try-number": "1",
    }
    if cookie:
        headers["cookie"] = cookie
    if account_id:
        headers["x-pplx-account"] = account_id
    session = get_session()
    last_error = "unknown"
    for attempt in range(1, retries + 1):
        try:
            response = session.get(DOWNLOAD_URL, params=params, headers=headers, timeout=timeout)
        except requests.RequestException as exc:
            last_error = f"network: {exc}"
            if attempt < retries:
                time.sleep(min(2 ** attempt, 15) + random.uniform(0, 1.5))
                continue
            return {"ticker": ticker, "status": "FAIL", "error": last_error, "attempts": attempt}

        if response.status_code == 200 and is_valid_xlsx(response.content):
            tmp = out_path.with_name(out_path.name + f".{threading.get_ident()}.part")
            try:
                out_dir.mkdir(parents=True, exist_ok=True)
                tmp.write_bytes(response.content)
                os.replace(tmp, out_path)
            except OSError as exc:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                return {"ticker": ticker, "status": "FAIL", "error": f"write: {exc}", "attempts": attempt}
            return {"ticker": ticker, "status": "OK", "file": str(out_path), "bytes": len(response.content), "attempts": attempt}

        body = response.text.strip().replace("\n", " ")[:180] if response.status_code != 200 else "invalid xlsx"
        last_error = f"HTTP {response.status_code}: {body}"
        retryable = response.status_code in (403, 429) or response.status_code >= 500 or response.status_code == 200
        if not retryable:
            return {"ticker": ticker, "status": "FAIL", "error": last_error, "attempts": attempt, "http": response.status_code}
        if attempt < retries:
            base = min(2 ** attempt, 20) if response.status_code != 429 else min(3 * attempt, 30)
            time.sleep(base + random.uniform(0, 2.0))
    return {"ticker": ticker, "status": "FAIL", "error": last_error, "attempts": retries}


def main() -> int:
    p = argparse.ArgumentParser()
    default_constituents = "data/constituents/sp500_constituents.csv" if Path("data/constituents/sp500_constituents.csv").exists() else "sp500_constituents.csv"
    p.add_argument("--constituents", default=default_constituents)
    p.add_argument("--out-dir", default="data/sp500/pplx_financials_long")
    p.add_argument("--cookie-file", default=os.environ.get("PPLX_COOKIE_FILE", "/tmp/pplx_cookie.txt"))
    p.add_argument("--account-id", default=os.environ.get("PPLX_ACCOUNT_ID", ""))
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--retries", type=int, default=6)
    p.add_argument("--timeout", type=float, default=90.0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--report", default="data/sp500/pplx_long_download_report.json")
    args = p.parse_args()

    cookie = load_cookie(args.cookie_file) if args.cookie_file and Path(args.cookie_file).exists() else ""
    tickers = pd.read_csv(args.constituents)["ticker"].astype(str).tolist()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Start: {len(tickers)} tickers, workers={args.workers}, out={out_dir}", flush=True)
    t0 = time.time()
    results = []
    counts = {"OK": 0, "SKIP": 0, "FAIL": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {
            ex.submit(fetch_one, t, out_dir, cookie, args.retries, args.timeout, args.overwrite, args.account_id): t
            for t in tickers
        }
        for n, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            results.append(res)
            counts[res["status"]] = counts.get(res["status"], 0) + 1
            if res["status"] == "FAIL" or n % 10 == 0 or n == len(tickers):
                with PRINT_LOCK:
                    elapsed = time.time() - t0
                    msg = f"[{n}/{len(tickers)}] {elapsed:6.1f}s OK={counts['OK']} SKIP={counts['SKIP']} FAIL={counts['FAIL']} last={res['status']} {res['ticker']}"
                    if res["status"] == "FAIL":
                        msg += f" err={res.get('error')}"
                    print(msg, flush=True)
    elapsed = time.time() - t0
    report = {
        "elapsed_seconds": elapsed,
        "workers": args.workers,
        "started": t0,
        "counts": counts,
        "failures": [r for r in results if r["status"] == "FAIL"],
        "results": results,
    }
    rp = Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"DONE {elapsed:.1f}s counts={counts} report={rp}", flush=True)
    return 0 if counts["FAIL"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
