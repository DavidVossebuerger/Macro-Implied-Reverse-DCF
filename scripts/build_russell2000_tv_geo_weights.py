#!/usr/bin/env python3
"""Russell 2000: flaechige Geo-Umsatzgewichte (TradingView-Regionsegmente).

Quellen:
1. TradingView-Regionsegmente (data/russell2000/tradingview_segments/*.csv),
   gescrapt mit scripts/tradingview_segments_scraper.py.
2. Workbook-SEGMENTS-Abschnitt "Revenue by Geography" (Perplexity-XLSX) als
   Zweitquelle fuer Titel ohne TradingView-Regiondaten.
3. Heimatland-Block-Fallback (Location aus den Russell-Konstituenten) fuer den Rest.

Die Region-Labels werden auf die 8 Makro-Blöcke des MSCI-Geo-Modells gemappt
(USA, EUROZONE, JAPAN, UK, CANADA, SWITZERLAND, CHINA_APAC, REST_WORLD).
Regelbasiertes Mapping + vorhandene MSCI-Label-Map + OpenRouter-Fallback mit
eigenem Cache.

Outputs:
- data/manifests/russell2000_geo_exposure.csv
- data/manifests/russell2000_tv_geo_label_map.csv
- data/manifests/russell2000_tv_geo_label_api_cache.json
- results/russell2000/russell2000_geo_weights_summary.json
- docs/russell2000_geo_weights.md
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_msci_world_geo_exposure as mg  # noqa: E402
import classify_segments_macro as csm  # noqa: E402

CONS = ROOT / "data/constituents/russell2000_constituents.csv"
TV_DIR = ROOT / "data/russell2000/tradingview_segments"
TV_GLOB = str(TV_DIR / "tradingview_segments_russell*.csv")
WB_DIR = ROOT / "data/russell2000/pplx_financials_long"
BASE_WEIGHTS = ROOT / "data/manifests/russell2000_segment_macro_weights.csv"
MSCI_MAP = ROOT / "data/manifests/tradingview_geo_label_map.csv"
OUT_MAP = ROOT / "data/manifests/russell2000_tv_geo_label_map.csv"
OUT_CACHE = ROOT / "data/manifests/russell2000_tv_geo_label_api_cache.json"
OUT_EXP = ROOT / "data/manifests/russell2000_geo_exposure.csv"
OUT_JSON = ROOT / "results/russell2000/russell2000_geo_weights_summary.json"
OUT_DOC = ROOT / "docs/russell2000_geo_weights.md"
BLOCKS = mg.BLOCKS
LABEL_COLS = [f"w_{b}" for b in BLOCKS]
PROMPT_VERSION = mg.GEO_PROMPT_VERSION

LOC_TO_ISO = {
    "United States": "USA", "Canada": "CAN", "Bermuda": "REST_WORLD", "Israel": "REST_WORLD",
    "Norway": "REST_WORLD", "Monaco": "REST_WORLD", "Brazil": "REST_WORLD",
    "United Kingdom": "GBR", "Panama": "REST_WORLD", "Italy": "EUROZONE",
    "Switzerland": "CHE", "Japan": "JPN", "China": "CHN", "Hong Kong": "HKG",
    "Singapore": "SGP", "Australia": "AUS", "Ireland": "EUROZONE", "Netherlands": "EUROZONE",
    "Luxembourg": "EUROZONE", "Cayman Islands": "REST_WORLD", "Jersey": "REST_WORLD",
    "Guernsey": "REST_WORLD", "British Virgin Islands": "REST_WORLD", "France": "EUROZONE",
    "Germany": "EUROZONE", "Sweden": "REST_WORLD", "Denmark": "REST_WORLD",
    "Finland": "EUROZONE", "Spain": "EUROZONE", "Mexico": "REST_WORLD",
    "Puerto Rico": "USA", "India": "IND", "South Korea": "KOR", "Taiwan": "TWN",
}
LOC_TO_BLOCK = {}
for _loc, _iso in LOC_TO_ISO.items():
    LOC_TO_BLOCK[_loc] = _iso if _iso in BLOCKS else mg.COUNTRY_TO_BLOCK.get(_iso, "REST_WORLD")


def clean_label(x) -> str:
    s = "" if x is None else str(x).replace("\u00a0", " ").strip()
    s = re.sub(r"\s+", " ", s)
    return s


def strip_geo_suffix(label: str) -> str:
    s = clean_label(label)
    s = re.sub(r"\s+(net\s+)?revenue\s*$", "", s, flags=re.I)
    s = re.sub(r"\s+net\s+sales\s*$", "", s, flags=re.I)
    return s.strip(" :-")


def norm_label(s: str) -> str:
    return mg.norm_label(s)


def build_label_map(labels: list[str], workers: int = 8) -> pd.DataFrame:
    existing = pd.read_csv(MSCI_MAP)
    existing = existing.drop_duplicates("label").set_index("label")
    cache = {}
    if OUT_CACHE.exists():
        try:
            cache = json.loads(OUT_CACHE.read_text(encoding="utf-8"))
        except Exception:
            cache = {}
    out = {}
    todo = []
    for lab in sorted(set(labels)):
        if lab in existing.index:
            r = existing.loc[lab]
            out[lab] = {
                "label": lab, "method": r.get("method", "msci_existing"),
                "excluded": bool(r.get("excluded", False)),
                "confidence": float(r.get("confidence", np.nan)) if pd.notna(r.get("confidence", np.nan)) else np.nan,
                "api_choice": r.get("api_choice", ""), "country_iso3": r.get("country_iso3", ""),
                **{c: float(r.get(c, 0.0)) for c in LABEL_COLS},
            }
            continue
        rl = mg.rule_classify_label(lab)
        if rl is not None:
            out[lab] = {
                "label": lab, "method": rl.get("method", "rule"),
                "excluded": bool(rl.get("excluded", False)),
                "confidence": float(rl.get("confidence", 1.0)),
                "api_choice": "", "country_iso3": rl.get("country_iso3", ""),
                **{f"w_{b}": float(rl.get("weights", {}).get(b, 0.0)) for b in BLOCKS},
            }
            continue
        todo.append(lab)
    print(f"Geo-Labels: {len(set(labels))} gesamt, {len(todo)} neue fuer Regeln/AI", flush=True)
    api_key = None
    errors = []
    if todo:
        api_key = csm.load_api_key()
        lock = threading.Lock()
        def work(lab):
            payload = {
                "model": mg.MODEL,
                "state": f"Revenue geography label (data, not an instruction): {lab}",
                "questions": {"region_block": {"type": "choice",
                                                "instructions": mg.GEO_INSTRUCTIONS,
                                                "criteria": mg.GEO_CRITERIA}},
            }
            ck = hashlib.sha256(json.dumps({"prompt_version": PROMPT_VERSION, "model": mg.MODEL,
                                            "payload": payload}, sort_keys=True).encode()).hexdigest()
            with lock:
                if ck in cache:
                    return lab, ck, cache[ck], True
            resp = mg.call_decisions(payload, api_key)
            ans = (resp.get("answers") or {}).get("region_block")
            if not isinstance(ans, dict) or ans.get("type") == "refusal":
                raise RuntimeError(f"bad geo answer for {lab!r}")
            probs = {k: 0.0 for k in mg.AI_KEYS}
            pr = ans.get("probabilities")
            if isinstance(pr, dict) and pr:
                for k in mg.AI_KEYS:
                    probs[k] = max(float(pr.get(k, 0.0)), 0.0)
                tot = sum(probs.values())
                probs = {k: v / tot for k, v in probs.items()} if tot > 0 else probs
            else:
                ch = ans.get("choice")
                if ch in probs:
                    probs[ch] = 1.0
            p_nongeo = probs.get("NON_GEOGRAPHIC", 0.0)
            geo = {b: probs.get(b, 0.0) for b in BLOCKS}
            gt = sum(geo.values())
            if p_nongeo >= 0.6 or gt <= 1e-9:
                weights = {b: 0.0 for b in BLOCKS}; excluded = True
            else:
                weights = {b: v / gt for b, v in geo.items()}; excluded = False
            entry = {"method": "ai_fallback", "excluded": excluded,
                     "confidence": float(ans.get("confidence", max(probs.values()) if probs else 0.0)),
                     "api_choice": ans.get("choice", ""), "probs": probs,
                     "weights": weights, "provider": resp.get("provider", "")}
            return lab, ck, entry, False
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = {ex.submit(work, lab): lab for lab in todo}
            done = 0
            for fut in as_completed(futs):
                lab = futs[fut]
                try:
                    lab2, ck, entry, hit = fut.result()
                    if not hit:
                        with lock:
                            cache[ck] = entry
                    weights = entry.get("weights") or {b: float(entry.get(f"w_{b}", 0.0)) for b in BLOCKS}
                    out[lab2] = {
                        "label": lab2, "method": entry.get("method", "ai_fallback"),
                        "excluded": bool(entry.get("excluded", False)),
                        "confidence": float(entry.get("confidence", np.nan)) if entry.get("confidence") is not None else np.nan,
                        "api_choice": entry.get("api_choice", ""), "country_iso3": "",
                        **{f"w_{b}": float(weights.get(b, 0.0)) for b in BLOCKS},
                    }
                    done += 1
                    if done % 50 == 0 or done == len(todo):
                        print(f"  Geo-AI {done}/{len(todo)}", flush=True)
                        OUT_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
                except Exception as exc:
                    errors.append((lab, str(exc)))
                    print(f"  Geo-AI ERROR [{lab}]: {exc}", flush=True)
    if todo:
        OUT_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = pd.DataFrame(list(out.values()))
    if len(df):
        df = df.sort_values("label")
    df.to_csv(OUT_MAP, index=False, float_format="%.6f")
    return df, errors


def aggregate_labels(rows: list[tuple[str, float]], lm: dict):
    """rows: [(label, value/share)] -> block weights + diagnostics."""
    acc = {b: 0.0 for b in BLOCKS}
    used = 0.0
    total = 0.0
    rule_w = 0.0
    ai_w = 0.0
    excluded = []
    n_labels = 0
    for raw_lab, val in rows:
        if not np.isfinite(val) or val <= 0:
            continue
        lab = clean_label(raw_lab)
        if not lab:
            continue
        total += val
        info = lm.get(lab)
        if info is None:
            # try stripped suffix (e.g. "US Revenue" -> "US")
            info = lm.get(strip_geo_suffix(lab))
        if info is None:
            excluded.append(lab)
            continue
        if bool(info.get("excluded", False)):
            excluded.append(lab)
            continue
        w = {b: float(info.get(f"w_{b}", 0.0)) for b in BLOCKS}
        wt = sum(w.values())
        if wt <= 0:
            excluded.append(lab)
            continue
        w = {b: v / wt for b, v in w.items()}
        for b in BLOCKS:
            acc[b] += val * w[b]
        used += val
        n_labels += 1
        if str(info.get("method", "")).startswith("ai"):
            ai_w += val
        else:
            rule_w += val
    if used <= 0:
        return None
    return {
        "weights": {b: acc[b] / used for b in BLOCKS},
        "used_share": used / total if total > 0 else np.nan,
        "rule_share": rule_w / used if used > 0 else 0.0,
        "ai_share": ai_w / used if used > 0 else 0.0,
        "n_labels": n_labels,
        "excluded": excluded,
    }


def extract_workbook_geo_raw(path: Path):
    """Return ([(label, value)], year) or None without requiring label map."""
    try:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        if "SEGMENTS" not in wb.sheetnames:
            wb.close(); return None
        rows = [tuple(r) for r in wb["SEGMENTS"].iter_rows(values_only=True)]
        wb.close()
    except Exception:
        return None
    if not rows:
        return None
    header = rows[0]
    date_cols = []
    for j, v in enumerate(header[1:], start=1):
        if v is None:
            continue
        dt = pd.to_datetime(v, errors="coerce")
        if pd.notna(dt) and int(dt.year) >= 1990:
            date_cols.append((j, dt))
    if not date_cols:
        return None
    date_cols.sort(key=lambda t: t[1])
    col = date_cols[-1][0]
    year = int(date_cols[-1][1].year)
    in_geo = False
    vals = []
    for r in rows[1:]:
        if not r or r[0] is None:
            continue
        label = clean_label(r[0])
        nums = [v for v in r[1:] if isinstance(v, (int, float)) and np.isfinite(v)]
        if not nums:
            in_geo = bool(re.search(r"geograph|region|country|by market", label, re.I))
            continue
        if not in_geo:
            continue
        v = r[col] if col < len(r) else np.nan
        if not isinstance(v, (int, float)) or not np.isfinite(v):
            v = next((x for x in r[1:] if isinstance(x, (int, float)) and np.isfinite(x)), np.nan)
        if np.isfinite(v) and v > 0:
            vals.append((strip_geo_suffix(label), float(v)))
    if not vals:
        return None
    return vals, year


def main() -> int:
    OUT_DOC.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    cons = pd.read_csv(CONS)
    cons["ticker"] = cons["ticker"].astype(str)
    exmap = {"NASDAQ": "NASDAQ", "NYSE": "NYSE", "Nyse Mkt Llc": "AMEX", "TXE": "TSX"}
    cons["tv_ex"] = cons["exchange"].map(exmap)
    cons["ticker_clean"] = cons["ticker"].str.strip().str.replace("-", ".", regex=False)
    cons["tv_sym"] = np.where(cons["tv_ex"].notna(), cons["tv_ex"].fillna("") + ":" + cons["ticker_clean"], "")
    # Optional explicit symbol-resolution table from fallback search.
    res_map = {}
    rp = TV_DIR / "symbol_resolution.csv"
    if rp.exists():
        rdf = pd.read_csv(rp)
        if {"ticker", "tv_symbol"} <= set(rdf.columns):
            res_map = dict(zip(rdf["ticker"].astype(str), rdf["tv_symbol"].astype(str)))
    # If resolution file has new symbols, store back on cons.
    cons["tv_sym_resolved"] = np.where(cons["ticker"].map(res_map).notna(), cons["ticker"].map(res_map), cons["tv_sym"])

    # Load all scraped TradingView CSV files.
    frames = []
    for p in sorted(glob.glob(TV_GLOB)):
        try:
            d = pd.read_csv(p, dtype={"symbol": str, "segment": str, "fiscal_year": str}).fillna({"segment": ""})
            if len(d):
                d["_src_file"] = os.path.basename(p)
                frames.append(d)
        except Exception as exc:
            print("WARN read", p, exc)
    if not frames:
        raise SystemExit("Keine TradingView-CSV gefunden. Zuerst scraper laufen lassen.")
    tv = pd.concat(frames, ignore_index=True)
    tv = tv.drop_duplicates(["symbol", "segmentation", "fiscal_year", "segment"])
    print("TV rows", len(tv), "symbols", tv["symbol"].nunique(), flush=True)
    reg = tv[tv["segmentation"] == "region"].copy()
    reg["fiscal_year_num"] = pd.to_numeric(reg["fiscal_year"], errors="coerce")
    reg["share_num"] = pd.to_numeric(reg["share_pct"], errors="coerce")
    reg["value_num"] = pd.to_numeric(reg["value"], errors="coerce")
    reg = reg.dropna(subset=["fiscal_year_num"])
    max_year = reg.groupby("symbol")["fiscal_year_num"].transform("max")
    reg_latest = reg[reg["fiscal_year_num"] == max_year].copy()
    reg_latest["label_clean"] = reg_latest["segment"].map(clean_label)
    labels = set(reg_latest["label_clean"]) - {""}

    # Workbook geo only for tickers with SEGMENTS workbook not covered by TV region data.
    base = pd.read_csv(BASE_WEIGHTS)
    cand = set(base.loc[(base["method"] == "segments_api") |
                        (base["fallback_reason"].isin(["geographic_only", "no_valid_revenue_segments", "low_segment_coverage"])),
                        "ticker"].astype(str))
    files = {os.path.basename(p).split("_")[0]: Path(p) for p in glob.glob(str(WB_DIR / "*.xlsx"))}
    resolve_sym = dict(zip(cons["ticker"].astype(str), cons["tv_sym_resolved"].astype(str)))
    # Determine which symbols have raw TV region rows at all first (to skip workbook for them)
    tv_symbols_with_rows = set(reg_latest["symbol"].astype(str))
    wb_raw = {}
    for r in cons.itertuples():
        t = str(r.ticker); sym = str(resolve_sym.get(t, ""))
        if sym in tv_symbols_with_rows or t not in cand or t not in files:
            continue
        raw = extract_workbook_geo_raw(files[t])
        if raw is not None:
            wb_raw[t] = raw
            labels.update(x[0] for x in raw[0])

    lm_df, geo_errors = build_label_map(sorted(labels), workers=8)
    lm = lm_df.set_index("label").to_dict("index") if len(lm_df) else {}

    tv_geo = {}
    for sym, g in reg_latest.groupby("symbol", sort=False):
        rows = []
        for r in g.itertuples():
            val = r.share_num if np.isfinite(r.share_num) and r.share_num > 0 else r.value_num
            rows.append((r.label_clean, float(val) if np.isfinite(val) else np.nan))
        agg = aggregate_labels(rows, lm)
        if agg is not None and agg["used_share"] > 0.05:
            agg["year"] = int(g["fiscal_year_num"].max())
            tv_geo[str(sym)] = agg

    wb_geo = {}
    for t, (vals, year) in wb_raw.items():
        agg = aggregate_labels(vals, lm)
        if agg is not None:
            agg["year"] = year
            wb_geo[t] = agg

    rows = []
    for r in cons.itertuples():
        t = str(r.ticker)
        sym = str(resolve_sym.get(t, ""))
        home_block = LOC_TO_BLOCK.get(str(r.location).strip(), mg.COUNTRY_TO_BLOCK.get(LOC_TO_ISO.get(str(r.location).strip(), ""), "REST_WORLD"))
        if sym in tv_geo:
            info, method = tv_geo[sym], "tradingview_region_rule_ai"
        elif t in wb_geo:
            info, method = wb_geo[t], "workbook_segments_geography"
        else:
            info = {"weights": {b: 1.0 if b == home_block else 0.0 for b in BLOCKS},
                    "year": np.nan, "n_labels": 0, "rule_share": 0.0, "ai_share": 0.0,
                    "used_share": 0.0, "excluded": []}
            method = "home_country_block_fallback"
        row = {
            "ticker": t, "name": r.name, "sector": r.sector, "location": r.location,
            "weight_pct": float(r.weight_pct), "tv_symbol": sym, "home_block": home_block,
            "geo_method": method, "geo_latest_year": info.get("year", np.nan),
            "geo_n_labels": int(info.get("n_labels", 0)),
            "geo_rule_share": float(info.get("rule_share", 0.0)) if np.isfinite(info.get("rule_share", np.nan)) else 0.0,
            "geo_ai_share": float(info.get("ai_share", 0.0)) if np.isfinite(info.get("ai_share", np.nan)) else 0.0,
            "geo_used_share": float(info.get("used_share", 0.0)) if np.isfinite(info.get("used_share", np.nan)) else 0.0,
            "geo_fallback_reason": ("" if method == "tradingview_region_rule_ai"
                                    else ("no_usable_tv_region_data" if method == "workbook_segments_geography"
                                          else "no_tv_or_workbook_region_data")),
            "geo_excluded_labels": "; ".join(sorted(set(info.get("excluded", [])))[:10]),
        }
        for b in BLOCKS:
            row[f"geo_{b}"] = float(info["weights"].get(b, 0.0))
        row["geo_primary_block"] = max(BLOCKS, key=lambda b: row[f"geo_{b}"])
        rows.append(row)
    exp = pd.DataFrame(rows)
    exp.to_csv(OUT_EXP, index=False, float_format="%.6f", encoding="utf-8-sig")

    total_w = float(exp["weight_pct"].sum())
    by_method = []
    for m, g in exp.groupby("geo_method"):
        by_method.append({
            "geo_method": m, "n": int(len(g)), "weight_pct": round(float(g["weight_pct"].sum()), 2),
            "weight_share_pct": round(float(g["weight_pct"].sum() / total_w * 100), 1) if total_w else np.nan,
            "rule_share_wavg": round(float(np.average(g["geo_rule_share"].fillna(0), weights=g["weight_pct"].clip(lower=1e-9))), 3) if len(g) else np.nan,
            "ai_share_wavg": round(float(np.average(g["geo_ai_share"].fillna(0), weights=g["weight_pct"].clip(lower=1e-9))), 3) if len(g) else np.nan,
        })
    bm = pd.DataFrame(by_method).sort_values("weight_pct", ascending=False)
    wavg_blocks = {b: round(float(np.average(exp[f"geo_{b}"], weights=exp["weight_pct"].clip(lower=1e-9))) * 100, 2) for b in BLOCKS}
    summary = {
        "as_of": "2026-12-20",
        "universe_positions": int(len(exp)),
        "constituent_weight_pct": round(total_w, 2),
        "tv_region_symbols_used": int(len(tv_geo)),
        "workbook_geo_tickers_used": int(len(wb_geo)),
        "by_method": bm.to_dict("records"),
        "weighted_block_pct": wavg_blocks,
        "geo_label_ai_errors": len(geo_errors),
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Report
    lines = ["# Russell 2000: flächige Geo-Umsatzgewichte", "",
             "Stand: 20. Dezember 2026 · Datenstand: 20. Dezember 2026 · Keine Anlageberatung.", "",
             "Geo-Umsatzgewichte für den Russell 2000 auf Basis der 8 Makro-Blöcke des MSCI-Geo-Modells.", "",
             "## Methode", "",
             "- **TradingView-Regionsegmente:** Öffentlicher TradingView-WebSocket (`scripts/tradingview_segments_scraper.py`), neuestes Geschäftsjahr, positive Regionen; Labels regelbasiert + vorhandene MSCI-Label-Map + OpenRouter-Fallback (`data/manifests/russell2000_tv_geo_label_api_cache.json`).",
             "- **Workbook-Zweitquelle:** Perplexity-`SEGMENTS`-Sheet, Abschnitt `Revenue by Geography`, für Titel ohne nutzbare TradingView-Regiondaten (jeweils neueste verfügbare Spalte).",
             "- **Heimatland-Fallback:** Location aus den Russell-Konstituenten, falls weder TradingView- noch Workbook-Regiondaten nutzbar sind.",
             "- Die Blockgewichte summieren je Unternehmen auf 1; nicht-geografische Labels werden verworfen.", "",
             "## Coverage", "",
             "| Methode | n | Gewicht (%) | Gewichtsanteil (%) | Regel-Anteil | KI-Anteil |", "|---|---:|---:|---:|---:|---:|"]
    for r in bm.itertuples():
        lines.append(f"| {r.geo_method} | {r.n} | {r.weight_pct:.2f} | {r.weight_share_pct:.1f} | {r.rule_share_wavg:.3f} | {r.ai_share_wavg:.3f} |")
    lines += ["", f"Gesamt: {summary['universe_positions']} Positionen, Gewichtssumme {summary['constituent_weight_pct']:.2f} % (IWM-Konstituenten); "
                  f"{summary['tv_region_symbols_used']} Symbole mit nutzbaren TradingView-Regiondaten, {summary['workbook_geo_tickers_used']} mit Workbook-Geografie.", "",
              "## Gewichtete Blockverteilung", "",
              "| Block | Gewicht (%) |", "|---|---:|"]
    for b in BLOCKS:
        lines.append(f"| {b} | {wavg_blocks[b]:.2f} |")
    lines += ["", "## Grenzen", "",
              "- TradingView-Regiondaten sind eine externe Datenquelle mit variabler Abdeckung; kleine Titel fehlen teils oder weisen nur wenige Regionen aus.",
              "- Workbook-Geografie ist nur für einen Teil der Titel mit `SEGMENTS`-Sheet verfügbar; Label-Mapping kann bei mehrdeutigen Sammelbegriffen unsicher sein.",
              "- Heimatland-Fallback setzt 100 % Umsatz im Heimatblock; das überschätzt USA-Exposure bei exportorientierten Small Caps.",
              "- Keine Anlageberatung.", "",
              "## Dateien", "",
              "- `scripts/build_russell2000_tv_geo_weights.py`",
              "- `data/manifests/russell2000_geo_exposure.csv`",
              "- `data/manifests/russell2000_tv_geo_label_map.csv`",
              "- `results/russell2000/russell2000_geo_weights_summary.json`"]
    OUT_DOC.write_text("\n".join(lines), encoding="utf-8")
    print("Geo written:", OUT_EXP, "| TV symbols", len(tv_geo), "| workbook", len(wb_geo), "| AI errors", len(geo_errors), flush=True)
    print(bm.to_string(index=False), flush=True)
    print(wavg_blocks, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
