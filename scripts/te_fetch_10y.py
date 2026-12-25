#!/usr/bin/env python3
"""Lädt eine TradingEconomics-Reihe mit nativem 10J-Klick in den Macrodata-Cache.

Wird von ``build_country_growth_rates.py --fetch`` als Reparatur genutzt, wenn der
Standard-Fetcher (``pipeline/fetch_one.py``) wegen eines JS-Klicks oder einer
Overlay-Ebene nur die kurze Standard-Historie (1J/3J) erwischt. Muss mit dem
Python des Macrodata-Dashboards (``engine/tedata/.venv/bin/python``) laufen.

CLI:
  engine/tedata/.venv/bin/python scripts/te_fetch_10y.py \
      --key austria/consumer-spending \
      --macrodata /home/davidv/Dokumente/Infrastruktur/Macrodata-Dashbord
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
import time
from pathlib import Path

JS_POINTS = """return (()=>{
  const cs = (window.Highcharts && Highcharts.charts) || [];
  const c = cs.find(c => c && c.series && c.series.length);
  return c ? {n: c.series[0].points.length} : {n: 0};
})()"""


def _clean_points(series) -> list[list[float]]:
    seen: dict[int, float] = {}
    for ts, value in series.items():
        try:
            v = float(value)
        except (TypeError, ValueError):
            continue
        if math.isnan(v) or math.isinf(v):
            continue
        seen[int(round(ts.timestamp() * 1000))] = round(v, 6)
    return [[k, seen[k]] for k in sorted(seen)]


def fetch_10y(key: str, macrodata: Path, wait: int = 4) -> dict:
    sys.path.insert(0, str(macrodata / "engine" / "tedata" / "src"))
    sys.path.insert(0, str(macrodata))
    from tedata.scraper import TE_Scraper  # type: ignore

    cache = macrodata / "data" / "series" / (key.replace("/", "__") + ".json")
    old = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    old_n = len(old.get("points") or [])
    url = f"https://tradingeconomics.com/{key}"
    errors: list[str] = []
    t0 = time.time()
    for browser in ("chrome", "firefox"):
        sel = None
        try:
            sel = TE_Scraper(browser=browser, headless=True, use_existing_driver=False)
            if not sel.load_page(url, extra_wait_time=wait):
                raise RuntimeError("load failed")
            sel.scrape_metadata()
            # Ad-/Consent-Overlay kann den nativen Klick blockieren.
            sel.driver.execute_script(
                "document.querySelectorAll('.fc-dialog-overlay, iframe[id*=google_ads], div[id^=google_ads]')"
                ".forEach(e => e.remove())"
            )
            before = sel.driver.execute_script(JS_POINTS)
            labels = sel.driver.execute_script(
                "return Array.from(document.querySelectorAll('#dateSpanRange a')).map(a => a.textContent.trim())"
            )
            if "10Y" not in labels:
                raise RuntimeError(f"kein 10Y-Button: {labels}")
            elem = sel.driver.find_element("css selector", '#dateSpanRange a[data-span_str="10Y"]')
            try:
                elem.click()
            except Exception:  # noqa: BLE001
                sel.driver.execute_script("arguments[0].click()", elem)
            deadline = time.time() + 10
            after = before
            while time.time() < deadline:
                time.sleep(1.0)
                after = sel.driver.execute_script(JS_POINTS)
                if after.get("n", 0) > before.get("n", 0) and after.get("n", 0) >= 12:
                    break
            series = sel.series_from_highcharts()
            if series is None:
                raise RuntimeError("series_from_highcharts lieferte None")
            points = _clean_points(series)
            if len(points) < old_n:
                raise RuntimeError(f"kurze Antwort ({len(points)} < vorhanden {old_n})")
            meta = dict(sel.metadata or {})
            record = dict(old)
            record.update({
                "key": key,
                "url": url,
                "title": meta.get("title") or old.get("title") or key.split("/")[-1].replace("-", " ").title(),
                "country": meta.get("country") or old.get("country") or key.split("/")[0].replace("-", " ").title(),
                "unit": meta.get("units") or old.get("unit") or "a.u.",
                "frequency": meta.get("frequency") or old.get("frequency") or "unknown",
                "source": meta.get("original_source") or old.get("source") or "unknown",
                "fetched_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "engine": {"package": "tedata", "method": "highcharts_api+native10y", "browser": browser},
                "points": points,
            })
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(record, separators=(",", ":")), encoding="utf-8")
            sel.close()
            return {
                "ok": True, "key": key, "browser": browser, "before": before.get("n", 0),
                "after": len(points), "seconds": round(time.time() - t0, 1),
            }
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{browser}: {type(exc).__name__}: {exc}")
            try:
                if sel is not None:
                    sel.close()
            except Exception:  # noqa: BLE001
                pass
    return {"ok": False, "key": key, "before": old_n, "errors": errors, "seconds": round(time.time() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--key", required=True)
    ap.add_argument("--macrodata", required=True)
    ap.add_argument("--wait", type=int, default=4)
    args = ap.parse_args()
    result = fetch_10y(args.key.strip().strip("/"), Path(args.macrodata).expanduser(), wait=args.wait)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
