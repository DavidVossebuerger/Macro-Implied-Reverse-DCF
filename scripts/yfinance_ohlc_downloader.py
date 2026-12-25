#!/usr/bin/env python3
"""Download daily OHLC data from Yahoo Finance for all US Tech 100 tickers.

Reads tickers from us_tech_100_constituents.csv (or --constituents) and writes
one CSV per ticker into data/yfinance_ohlc/:
    Date, Open, High, Low, Close, Adj Close, Volume

The window is the last N calendar years (default: 5). Assets with a shorter
trading history automatically get their maximum available history.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

EXPECTED_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
MANIFEST_FIELDS = [
    "ticker",
    "name",
    "isin",
    "status",
    "rows",
    "first_date",
    "last_date",
    "file",
    "error",
]


class DownloadError(Exception):
    pass


def five_years_ago(today: date, years: int) -> date:
    try:
        return today.replace(year=today.year - years)
    except ValueError:
        # 29 February -> 28 February in a non-leap year
        return today.replace(year=today.year - years, day=28)


def load_constituents(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise DownloadError(f"Constituents file not found: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    tickers = [(row.get("ticker") or "").strip() for row in rows]
    if not rows or any(not ticker for ticker in tickers):
        raise DownloadError(f"Missing ticker in {path}")
    return rows


def extract_ticker_frame(data: pd.DataFrame, ticker: str) -> pd.DataFrame | None:
    if data is None or data.empty:
        return None
    if isinstance(data.columns, pd.MultiIndex):
        if ticker in data.columns.get_level_values(0):
            frame = data[ticker].copy()
        elif ticker in data.columns.get_level_values(-1):
            frame = data.xs(ticker, axis=1, level=-1).copy()
        else:
            return None
    else:
        frame = data.copy()

    if not all(col in frame.columns for col in EXPECTED_COLUMNS):
        return None
    frame = frame[EXPECTED_COLUMNS]
    frame = frame.dropna(subset=["Open", "High", "Low", "Close"], how="all")
    if frame.empty:
        return None
    frame.index = pd.to_datetime(frame.index).tz_localize(None).normalize()
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    return frame


def fetch_frame(
    ticker: str,
    start: date,
    end: date,
    retries: int,
    pause: float,
) -> pd.DataFrame:
    last_error = "no data returned"
    for attempt in range(1, retries + 1):
        try:
            raw = yf.download(
                ticker,
                start=start.isoformat(),
                end=end.isoformat(),
                interval="1d",
                group_by="ticker",
                auto_adjust=False,
                actions=False,
                threads=False,
                progress=False,
            )
            frame = extract_ticker_frame(raw, ticker)
            if frame is not None and not frame.empty:
                return frame
            last_error = "Yahoo Finance returned no rows"
        except Exception as exc:  # yfinance raises several error types
            last_error = str(exc)
        if attempt < retries:
            time.sleep(min(2 ** attempt, 15))
    raise DownloadError(last_error)


def write_ticker_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    try:
        out = frame.reset_index()
        out.columns = ["Date"] + list(out.columns[1:])
        out["Date"] = pd.to_datetime(out["Date"]).dt.strftime("%Y-%m-%d")
        out.to_csv(temp, index=False, lineterminator="\n")
        temp.replace(path)
    except OSError as exc:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
        raise DownloadError(f"cannot write {path}: {exc}") from exc


def read_existing_csv(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        frame = pd.read_csv(path)
    except Exception:
        return None
    if list(frame.columns) != ["Date"] + EXPECTED_COLUMNS or frame.empty:
        return None
    dates = pd.to_datetime(frame["Date"], errors="coerce")
    if dates.isna().any():
        return None
    return {
        "rows": len(frame),
        "first_date": dates.min().strftime("%Y-%m-%d"),
        "last_date": dates.max().strftime("%Y-%m-%d"),
    }


def chunked(items: list, size: int):
    for index in range(0, len(items), size):
        yield items[index : index + size]


def download_all(
    tickers: list[str],
    frames: dict[str, pd.DataFrame],
    start: date,
    end: date,
    batch_size: int,
    pause: float,
) -> None:
    for batch in chunked(tickers, batch_size):
        try:
            raw = yf.download(
                batch,
                start=start.isoformat(),
                end=end.isoformat(),
                interval="1d",
                group_by="ticker",
                auto_adjust=False,
                actions=False,
                threads=True,
                progress=False,
            )
        except Exception as exc:
            print(f"Batch failed ({', '.join(batch)}): {exc}", file=sys.stderr)
            raw = None

        for ticker in batch:
            frame = extract_ticker_frame(raw, ticker) if raw is not None else None
            if frame is not None and not frame.empty:
                frames[ticker] = frame
        if pause:
            time.sleep(pause)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download daily OHLC data from yfinance for US Tech 100 tickers."
    )
    parser.add_argument(
        "--constituents",
        default="us_tech_100_constituents.csv",
        help="CSV with at least a ticker column (default: us_tech_100_constituents.csv)",
    )
    parser.add_argument("--out", default="data/yfinance_ohlc", help="Output directory for per-ticker CSVs")
    parser.add_argument("--manifest", default="data/ohlc_manifest.csv", help="Manifest CSV path")
    parser.add_argument("--years", type=int, default=5, help="Number of calendar years (default: 5)")
    parser.add_argument("--start-date", help="Override start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", help="Override end date, exclusive (YYYY-MM-DD)")
    parser.add_argument("--batch-size", type=int, default=10, help="Tickers per yfinance batch (default: 10)")
    parser.add_argument("--pause", type=float, default=1.0, help="Pause between batches in seconds (default: 1.0)")
    parser.add_argument("--retries", type=int, default=3, help="Retries per ticker on missing data (default: 3)")
    parser.add_argument("--overwrite", action="store_true", help="Re-download existing CSVs")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.years < 1:
        parser.error("--years must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.retries < 1:
        parser.error("--retries must be at least 1")

    try:
        constituents = load_constituents(Path(args.constituents).expanduser())
    except DownloadError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    today = date.today()
    start = date.fromisoformat(args.start_date) if args.start_date else five_years_ago(today, args.years)
    end = date.fromisoformat(args.end_date) if args.end_date else today + timedelta(days=1)
    if start >= end:
        parser.error("Start date must be before end date")

    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows_by_ticker: dict[str, dict[str, str]] = {}
    pending: list[str] = []
    frames: dict[str, pd.DataFrame] = {}
    existing_info: dict[str, dict] = {}

    for row in constituents:
        ticker = row["ticker"].strip()
        rows_by_ticker[ticker] = row
        path = out_dir / f"{ticker}.csv"
        if not args.overwrite:
            info = read_existing_csv(path)
            if info is not None:
                existing_info[ticker] = info
                continue
        pending.append(ticker)

    print(
        f"Tickers: {len(rows_by_ticker)} | window: {start} to {end - timedelta(days=1)} | "
        f"existing: {len(existing_info)} | to download: {len(pending)}"
    )

    if pending:
        download_all(
            tickers=pending,
            frames=frames,
            start=start,
            end=end,
            batch_size=args.batch_size,
            pause=args.pause,
        )

    manifest_rows: list[dict[str, str]] = []
    downloaded = skipped = failed = 0

    for ticker, row in rows_by_ticker.items():
        path = out_dir / f"{ticker}.csv"
        error = ""
        frame = frames.get(ticker)

        if ticker in existing_info:
            info = existing_info[ticker]
            skipped += 1
            status = "OK"
        else:
            if frame is None or frame.empty:
                # Retry individually; one bad ticker can break a whole batch.
                try:
                    frame = fetch_frame(
                        ticker=ticker,
                        start=start,
                        end=end,
                        retries=args.retries,
                        pause=args.pause,
                    )
                    frames[ticker] = frame
                except DownloadError as exc:
                    error = str(exc)
                    frame = None

            if frame is None:
                failed += 1
                status = "FAILED"
                info = {"rows": 0, "first_date": "", "last_date": ""}
                print(f"FAIL {ticker}: {error}", file=sys.stderr)
            else:
                try:
                    write_ticker_csv(frame, path)
                except DownloadError as exc:
                    failed += 1
                    status = "FAILED"
                    error = str(exc)
                    info = {"rows": 0, "first_date": "", "last_date": ""}
                    print(f"FAIL {ticker}: {error}", file=sys.stderr)
                else:
                    downloaded += 1
                    status = "OK"
                    info = {
                        "rows": len(frame),
                        "first_date": frame.index.min().strftime("%Y-%m-%d"),
                        "last_date": frame.index.max().strftime("%Y-%m-%d"),
                    }
                    print(
                        f"OK   {ticker:6s} {info['rows']:4d} rows "
                        f"{info['first_date']} .. {info['last_date']}"
                    )

        manifest_rows.append(
            {
                "ticker": ticker,
                "name": row.get("name", ""),
                "isin": row.get("isin", ""),
                "status": status,
                "rows": str(info["rows"]),
                "first_date": info["first_date"],
                "last_date": info["last_date"],
                "file": str(path),
                "error": error,
            }
        )

    manifest_path = Path(args.manifest).expanduser()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(
        f"Summary: downloaded={downloaded}, skipped={skipped}, failed={failed}, "
        f"manifest={manifest_path.resolve()}"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
