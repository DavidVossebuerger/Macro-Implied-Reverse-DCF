#!/usr/bin/env python3
"""MSCI World: Perplexity-XLSX (annual + quarterly, lange Historie) für Nicht-S&P-Titel laden.

Wichtige Erkenntnis aus dem UI-Test: Der Download-Endpoint funktioniert auch
für Ex-US-Symbole (z. B. SAP.DE) und ohne Cookie. Das US-spezifische
``useV3=true`` führt bei Nicht-US-Symbolen zu HTTP 500; ohne ``useV3`` liefert
der Endpoint die volle Historie (ab ca. 2009/2010).

Outputs:
- data/msci_world/pplx_xlsx/<SYMBOL>_ANNUAL.xlsx
- data/msci_world/pplx_xlsx/<SYMBOL>_QUARTER.xlsx
- data/msci_world/pplx_download_report.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
import random
import threading
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
CONST = ROOT / "data/constituents/msci_world_constituents.csv"
OUT_DIR = ROOT / "data/msci_world/pplx_xlsx"
REPORT = ROOT / "data/msci_world/pplx_download_report.json"
BASE = "https://www.perplexity.ai"
DOWNLOAD_URL = f"{BASE}/api/finance/financials/download"
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36"
)
HEADERS = {
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.perplexity.ai/",
    "User-Agent": USER_AGENT,
    "x-app-apiclient": "default",
    "x-app-apiversion": "2.18",
}
LOCAL = threading.local()
PRINT_LOCK = threading.Lock()


def get_session() -> requests.Session:
    if not hasattr(LOCAL, "s"):
        s = requests.Session()
        a = requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=8)
        s.mount("https://", a)
        LOCAL.s = s
    return LOCAL.s


def valid_xlsx(data: bytes) -> bool:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = set(z.namelist())
            if "xl/workbook.xml" not in names:
                return False
            xml = z.read("xl/workbook.xml").decode("utf-8", errors="replace")
            return "INCOME_STATEMENT" in xml
    except Exception:
        return False


def fetch_one(symbol: str, period: str, out_dir: Path, overwrite: bool, retries: int, timeout: float) -> dict:
    safe = symbol.replace("/", "_")
    suffix = "ANNUAL" if period == "annual" else "QUARTER"
    out_path = out_dir / f"{safe}_{suffix}.xlsx"
    if out_path.exists() and not overwrite:
        try:
            if valid_xlsx(out_path.read_bytes()):
                return {"symbol": symbol, "period": period, "status": "SKIP", "bytes": out_path.stat().st_size}
        except OSError:
            pass
    filename = f"{safe}_{suffix}_2009Q1_TO_2027Q3_FROM_PERPLEXITY"
    params = {
        "symbol": symbol,
        "period": period,
        "locale": "en-US",
        "divisor": "M",
        "filename": filename,
        "startFiscalYear": "2009",
        "startFiscalQuarter": "1",
        "endFiscalYear": "2027",
        "endFiscalQuarter": "3",
    }
    session = get_session()
    last = "unknown"
    for attempt in range(1, retries + 1):
        try:
            r = session.get(DOWNLOAD_URL, params=params, headers=HEADERS, timeout=timeout)
        except requests.RequestException as exc:
            last = f"network: {exc}"
            time.sleep(min(2 ** attempt, 15) + random.uniform(0, 1))
            continue
        if r.status_code == 200 and valid_xlsx(r.content):
            out_dir.mkdir(parents=True, exist_ok=True)
            tmp = out_path.with_name(out_path.name + f".{threading.get_ident()}.part")
            tmp.write_bytes(r.content)
            os.replace(tmp, out_path)
            return {"symbol": symbol, "period": period, "status": "OK", "bytes": len(r.content), "attempts": attempt}
        body = r.text.strip().replace("\n", " ")[:140] if r.status_code != 200 else "invalid xlsx"
        last = f"HTTP {r.status_code}: {body}"
        if r.status_code == 200:
            # z. B. leeres Symbol/kein Inhalt: nicht sinnlos lange wiederholen
            if attempt >= 2:
                break
        elif r.status_code not in (403, 408, 429) and r.status_code < 500:
            break
        if attempt < retries:
            time.sleep(min(2 ** attempt, 12) + random.uniform(0, 1.5))
    return {"symbol": symbol, "period": period, "status": "FAIL", "error": last, "attempts": attempt}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--constituents", type=Path, default=CONST)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--retries", type=int, default=4)
    p.add_argument("--timeout", type=float, default=90.0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--include-sp500", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    df = pd.read_csv(args.constituents, dtype={"symbol": str, "xls_ticker": str, "sp500_ticker": str})
    if not args.include_sp500:
        df = df[~df["is_sp500"].astype(bool)]
    symbols = sorted({str(s).strip() for s in df["symbol"].dropna() if str(s).strip()})
    if args.limit:
        symbols = symbols[:args.limit]
    jobs = [(s, period) for s in symbols for period in ("annual", "quarter")]
    print(f"XLSX-Downloads: {len(symbols)} Symbole, {len(jobs)} Dateien, workers={args.workers}", flush=True)
    t0 = time.time()
    results = []
    counts = {"OK": 0, "SKIP": 0, "FAIL": 0}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fetch_one, s, per, args.out_dir, args.overwrite, args.retries, args.timeout) for s, per in jobs]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            res = fut.result()
            results.append(res)
            counts[res["status"]] = counts.get(res["status"], 0) + 1
            if res["status"] == "FAIL" or i % 50 == 0 or i == len(jobs):
                with PRINT_LOCK:
                    msg = f"[{i}/{len(jobs)}] {time.time()-t0:6.1f}s OK={counts['OK']} SKIP={counts['SKIP']} FAIL={counts['FAIL']} last={res['status']} {res['symbol']} {res['period']}"
                    if res["status"] == "FAIL":
                        msg += f" err={res.get('error')}"
                    print(msg, flush=True)
    report = {
        "elapsed_seconds": time.time() - t0,
        "n_symbols": len(symbols),
        "n_files": len(jobs),
        "workers": args.workers,
        "counts": counts,
        "failures": [r for r in results if r["status"] == "FAIL"],
        "per_symbol": {
            s: {r["period"]: r["status"] for r in results if r["symbol"] == s}
            for s in symbols
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"DONE {time.time()-t0:.1f}s counts={counts} report={args.report}", flush=True)
    return 0 if counts["FAIL"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
