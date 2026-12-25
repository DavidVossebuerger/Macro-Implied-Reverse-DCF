#!/usr/bin/env python3
"""Russell 2000: Segmentabdeckung erweitern mit TradingView-Business-Segmenten.

Kombiniert:
- bestehende Workbook-SEGMENTS-Klassifikation (data/manifests/russell2000_segment_macro_weights.csv),
- neue TradingView-Business-Segmente (Region/Business-Scraper, neuestes Geschaeftsjahr),
- GICS-Fallback nur noch fuer Titel ohne nutzbare Segmentquelle.

Klassifikation der neuen TradingView-Labels: Regeln fuer generische/geografische
Labels, sonst OpenRouter Decisions API mit eigenem Cache. Schwellwert fuer
TradingView-Nutzung: >=50 % nicht-geografische positive Segmentabdeckung.

Outputs:
- data/manifests/russell2000_tv_business_mix.csv
- data/manifests/russell2000_tv_business_detail.csv
- data/manifests/russell2000_tv_business_macro_cache.json
- data/manifests/russell2000_tv_business_summary.json
- docs/russell2000_tv_business_mix.md
"""
from __future__ import annotations

import glob
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import classify_msci_tv_business as tvb  # noqa: E402
import classify_segments_macro as csm  # noqa: E402

CONS = ROOT / "data/constituents/russell2000_constituents.csv"
BASE_COMPANY = ROOT / "results/russell2000/russell2000_multifactor_macro_company.csv"
BASE_WEIGHTS = ROOT / "data/manifests/russell2000_segment_macro_weights.csv"
TV_DIR = ROOT / "data/russell2000/tradingview_segments"
TV_GLOB = str(TV_DIR / "tradingview_segments_russell*.csv")
OUT_MIX = ROOT / "data/manifests/russell2000_tv_business_mix.csv"
OUT_DETAIL = ROOT / "data/manifests/russell2000_tv_business_detail.csv"
OUT_CACHE = ROOT / "data/manifests/russell2000_tv_business_macro_cache.json"
OUT_JSON = ROOT / "data/manifests/russell2000_tv_business_summary.json"
OUT_DOC = ROOT / "docs/russell2000_tv_business_mix.md"
OLD_CACHE = ROOT / "data/manifests/msci_world_tv_business_macro_cache.json"
WEIGHT_COLS = csm.WEIGHT_COLS
MACRO_KEYS = tvb.MACRO_KEYS
MODEL_BY_WEIGHT = tvb.MODEL_BY_WEIGHT


def norm_sector(s: str) -> str:
    return tvb.clean_text(s)


def main() -> int:
    base = pd.read_csv(BASE_WEIGHTS)
    comp = pd.read_csv(BASE_COMPANY)
    comp["ticker"] = comp["ticker"].astype(str)
    base["ticker"] = base["ticker"].astype(str)
    meta = comp[["ticker", "name", "gics_sector", "weight_pct"]].drop_duplicates("ticker").copy()
    meta["gics_sector"] = meta["gics_sector"].map(norm_sector)
    meta["tv_symbol"] = ""
    if "weight_pct" not in base.columns:
        base = base.merge(meta[["ticker", "weight_pct"]], on="ticker", how="left")
    # Symbol mapping from constituents (direct + optional resolution file)
    cons = pd.read_csv(CONS)
    cons["ticker"] = cons["ticker"].astype(str)
    exmap = {"NASDAQ": "NASDAQ", "NYSE": "NYSE", "Nyse Mkt Llc": "AMEX", "TXE": "TSX"}
    cons["tv_ex"] = cons["exchange"].map(exmap)
    cons["ticker_clean"] = cons["ticker"].str.strip().str.replace("-", ".", regex=False)
    cons["tv_sym"] = np.where(cons["tv_ex"].notna(), cons["tv_ex"].fillna("") + ":" + cons["ticker_clean"], "")
    sym_by_ticker = {str(r.ticker): str(r.tv_sym) for r in cons.itertuples() if r.tv_sym}
    rp = TV_DIR / "symbol_resolution.csv"
    if rp.exists():
        rdf = pd.read_csv(rp)
        if {"ticker", "tv_symbol"} <= set(rdf.columns):
            for t, s in zip(rdf["ticker"].astype(str), rdf["tv_symbol"].astype(str)):
                if s and s != "nan":
                    sym_by_ticker[t] = s
    sym2ticker = {s: t for t, s in sym_by_ticker.items() if s}
    meta["tv_symbol"] = meta["ticker"].map(sym_by_ticker).fillna("")

    frames = []
    for p in sorted(glob.glob(TV_GLOB)):
        try:
            d = pd.read_csv(p, dtype={"symbol": str, "segment": str, "fiscal_year": str}).fillna({"segment": ""})
            if len(d):
                frames.append(d)
        except Exception as exc:
            print("WARN", p, exc)
    if not frames:
        raise SystemExit("Keine TradingView-CSV gefunden.")
    tv = pd.concat(frames, ignore_index=True)
    tv = tv.drop_duplicates(["symbol", "segmentation", "fiscal_year", "segment"])
    biz = tv[tv["segmentation"] == "business"].copy()
    biz["fiscal_year_num"] = pd.to_numeric(biz["fiscal_year"], errors="coerce")
    biz["share_num"] = pd.to_numeric(biz["share_pct"], errors="coerce")
    biz = biz.dropna(subset=["fiscal_year_num"])
    if len(biz):
        max_year = biz.groupby("symbol")["fiscal_year_num"].transform("max")
        biz = biz[biz["fiscal_year_num"] == max_year].copy()
    biz = biz[biz["symbol"].isin(set(sym2ticker))].copy()
    biz["ticker"] = biz["symbol"].map(sym2ticker)
    biz = biz.merge(meta[["ticker", "gics_sector", "name", "weight_pct", "tv_symbol"]],
                    on="ticker", how="inner", suffixes=("_tv", ""))
    biz["segment"] = biz["segment"].fillna("").astype(str).str.strip()
    biz["label_norm"] = biz["segment"].map(tvb.norm_label)
    biz["is_geographic"] = biz["segment"].map(csm.is_geographic_label)
    biz["is_generic"] = (~biz["is_geographic"]) & biz["segment"].map(tvb.is_generic_label)
    biz["positive_share"] = biz["share_num"].notna() & (biz["share_num"] > 0)
    print("TV business rows latest", len(biz), "tickers", biz["ticker"].nunique(), flush=True)

    detail = biz.copy()
    detail["used"] = (~detail["is_geographic"]) & detail["positive_share"]
    detail["method"] = ""
    detail["excluded_reason"] = ""
    detail["choice"] = ""
    detail["confidence"] = np.nan
    detail["model"] = ""
    detail["p_generic"] = np.nan
    for k in MACRO_KEYS:
        detail[f"prob_{k}"] = np.nan
    for c in WEIGHT_COLS:
        detail[f"mapped_{c}"] = np.nan
    detail.loc[detail["is_geographic"], ["method", "excluded_reason"]] = ["geo_excluded", "geographic_label"]
    not_pos = (~detail["is_geographic"]) & (~detail["positive_share"])
    detail.loc[not_pos, ["method", "excluded_reason"]] = ["dropped", "nonpositive_or_missing_share"]
    detail.loc[detail["is_generic"] & detail["positive_share"], "method"] = "gics_rule_generic"

    # Unique (label,sector) tasks
    cand = detail[detail["used"] & (~detail["is_generic"])].copy()
    tasks = {}
    if len(cand):
        cand["_order"] = np.arange(len(cand))
        for (lab, sec), g in cand.groupby(["label_norm", "gics_sector"], sort=True):
            gg = g.sort_values(["weight_pct", "ticker"], ascending=[False, True])
            rep = gg.iloc[0]
            state = (f"Company: {tvb.clean_text(rep.get('name'))} ({tvb.clean_text(rep.get('symbol'))})\n"
                     f"GICS sector: {tvb.clean_text(sec)}\n"
                     f"Country: US\n"
                     f"Revenue segment label: {tvb.clean_text(rep.get('segment'))}")
            payload = tvb.make_payload(state)
            ck = tvb.payload_cache_key(payload)
            tasks[(lab, sec)] = {"payload": payload, "cache_key": ck, "label": lab, "sector": sec}
    def load_cache(path: Path) -> dict:
        if not path.exists():
            return {}
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}

    task_keys = {t["cache_key"] for t in tasks.values()}
    old_cache = load_cache(OLD_CACHE)
    # Eigener Cache: nur Einträge dieses Russell-Laufs behalten (alte Version
    # hatte den MSCI-Cache mitkopiert).
    own_cache = {k: v for k, v in load_cache(OUT_CACHE).items() if k in task_keys}
    lookup = {**old_cache, **own_cache}
    todo = [t for t in tasks.values() if t["cache_key"] not in lookup]
    print(f"Business tasks: {len(tasks)} label-sector pairs, cache hits {len(tasks)-len(todo)}, API calls {len(todo)}", flush=True)
    api_errors = []
    if todo:
        api_key = csm.load_api_key()
        lock = threading.Lock()
        completed = 0
        def work(t):
            return t, csm.call_decisions(t["payload"], api_key, retries=6, timeout=90.0)
        with ThreadPoolExecutor(max_workers=16) as ex:
            futs = {ex.submit(work, t): t for t in todo}
            for fut in as_completed(futs):
                t = futs[fut]
                try:
                    _, resp = fut.result()
                    parsed = csm.parse_answer(resp)
                    entry = {"prompt_version": tvb.PROMPT_VERSION, "model": parsed["model"],
                             "provider": parsed["provider"], "choice": parsed["choice"],
                             "confidence": parsed["confidence"], "probabilities": parsed["probs"],
                             "label": t["label"], "sector": t["sector"],
                             "usage": {"input_tokens": parsed["input_tokens"],
                                       "output_tokens": parsed["output_tokens"],
                                       "cost": parsed["cost"]}}
                    with lock:
                        own_cache[t["cache_key"]] = entry
                    completed += 1
                    if completed % 100 == 0 or completed == len(todo):
                        OUT_CACHE.write_text(json.dumps(own_cache, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
                        print(f"  Business API {completed}/{len(todo)}", flush=True)
                except Exception as exc:
                    api_errors.append({"label": t["label"], "sector": t["sector"], "error": str(exc)})
                    print(f"  Business API ERROR [{t['sector']} | {t['label']}]: {exc}", flush=True)
    OUT_CACHE.write_text(json.dumps(own_cache, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    lookup = {**old_cache, **own_cache}

    key_map = {(t["label"], t["sector"]): t["cache_key"] for t in tasks.values()}
    api_failed_pairs = {(e["label"], e["sector"]) for e in api_errors}
    for idx, r in detail.iterrows():
        if not bool(r["used"]):
            continue
        if bool(r["is_generic"]):
            probs = {k: 0.0 for k in MACRO_KEYS}; probs["GEOGRAPHIC_OR_GENERIC"] = 1.0
            mapped, p_geo = csm.map_probs_to_weights(probs, r["gics_sector"])
            detail.at[idx, "choice"] = "GEOGRAPHIC_OR_GENERIC"
            detail.at[idx, "confidence"] = 1.0
            detail.at[idx, "model"] = "rule:gics_fallback"
            detail.at[idx, "p_generic"] = 1.0
            for k in MACRO_KEYS:
                detail.at[idx, f"prob_{k}"] = probs[k]
            for c in WEIGHT_COLS:
                detail.at[idx, f"mapped_{c}"] = mapped[c]
            continue
        pair = (r["label_norm"], r["gics_sector"])
        ck = key_map.get(pair)
        entry = lookup.get(ck) if ck else None
        if entry and pair not in api_failed_pairs:
            probs = {k: float(entry.get("probabilities", {}).get(k, 0.0)) for k in MACRO_KEYS}
            if sum(probs.values()) <= 0:
                ch = entry.get("choice")
                if ch in probs:
                    probs[ch] = 1.0
            mapped, p_geo = csm.map_probs_to_weights(probs, r["gics_sector"])
            detail.at[idx, "method"] = "api"
            detail.at[idx, "choice"] = entry.get("choice", "")
            detail.at[idx, "confidence"] = float(entry.get("confidence", np.nan))
            detail.at[idx, "model"] = entry.get("model", csm.MODEL)
            detail.at[idx, "p_generic"] = float(p_geo)
            for k in MACRO_KEYS:
                detail.at[idx, f"prob_{k}"] = probs[k]
            for c in WEIGHT_COLS:
                detail.at[idx, f"mapped_{c}"] = mapped[c]
        else:
            probs = {k: 0.0 for k in MACRO_KEYS}; probs["GEOGRAPHIC_OR_GENERIC"] = 1.0
            mapped, p_geo = csm.map_probs_to_weights(probs, r["gics_sector"])
            detail.at[idx, "method"] = "gics_fallback_label"
            detail.at[idx, "choice"] = "GEOGRAPHIC_OR_GENERIC"
            detail.at[idx, "confidence"] = 0.0
            detail.at[idx, "model"] = "fallback:gics"
            detail.at[idx, "p_generic"] = 1.0
            for k in MACRO_KEYS:
                detail.at[idx, f"prob_{k}"] = probs[k]
            for c in WEIGHT_COLS:
                detail.at[idx, f"mapped_{c}"] = mapped[c]
    detail.to_csv(OUT_DETAIL, index=False, float_format="%.6f", encoding="utf-8-sig")

    # Build TV mix per ticker
    weight_by_t = dict(zip(meta["ticker"].astype(str), meta["weight_pct"].astype(float)))
    tv_rows = {}
    for t in meta["ticker"].astype(str):
        g = detail[detail["ticker"] == t]
        pos = g[g["positive_share"]]
        total_pos = float(pos["share_num"].sum()) if len(pos) else 0.0
        used = pos[pos["used"]]
        non_geo = float(used["share_num"].sum()) if len(used) else 0.0
        cov = non_geo / total_pos if total_pos > 0 else np.nan
        usable = bool(total_pos > 0 and non_geo > 0 and np.isfinite(cov) and cov >= 0.50)
        out = {"ticker": t, "weight_pct": weight_by_t.get(t, np.nan),
               "tv_usable": usable, "tv_coverage": cov if np.isfinite(cov) else np.nan,
               "tv_n_business_segments": int(len(g)), "tv_fiscal_year_latest": int(g["fiscal_year_num"].max()) if len(g) else np.nan,
               "tv_symbol": meta.loc[meta["ticker"] == t, "tv_symbol"].iloc[0]}
        if usable:
            frac = used["share_num"].astype(float) / non_geo
            mapped_mat = used[[f"mapped_{c}" for c in WEIGHT_COLS]].astype(float).to_numpy()
            w_vec = (frac.to_numpy()[:, None] * mapped_mat).sum(axis=0)
            w = csm.exact_weights({c: float(w_vec[i]) for i, c in enumerate(WEIGHT_COLS)})
            m = used["method"].astype(str)
            out.update({"w_consumer_pce": w["w_consumer_pce"], "w_b2b_tech": w["w_b2b_tech"],
                        "w_industrials_gfcf": w["w_industrials_gfcf"], "w_other": w["w_other"],
                        "tv_ai_share": float(frac[m.eq("api")].sum()), "tv_generic_share": float(frac[m.eq("gics_rule_generic")].sum()),
                        "tv_n_used": int(len(used)), "tv_fallback_reason": ""})
        else:
            reason = "no_tv_business_segments" if len(g) == 0 else ("business_share_coverage_below_50pct" if total_pos > 0 else "no_positive_business_segments")
            out.update({"w_consumer_pce": np.nan, "w_b2b_tech": np.nan, "w_industrials_gfcf": np.nan, "w_other": np.nan,
                        "tv_ai_share": np.nan, "tv_generic_share": np.nan, "tv_n_used": 0, "tv_fallback_reason": reason})
        tv_rows[t] = out
    tv_df = pd.DataFrame(list(tv_rows.values()))

    # Combine with baseline weights (rename TV weight columns to avoid merge suffixes)
    tv_ren = tv_df.rename(columns={c: c + "_tv" for c in WEIGHT_COLS + ["weight_pct"]})
    comb = base.merge(tv_ren, on="ticker", how="left")
    out_rows = []
    for r in comb.to_dict("records"):
        t = str(r["ticker"])
        bm = str(r.get("method", ""))
        use_tv = (bm != "segments_api") and bool(r.get("tv_usable", False))
        if bm == "segments_api":
            src = "workbook_segments_api"
            weights = {c: float(r.get(c, 0.0) if pd.notna(r.get(c, 0.0)) else 0.0) for c in WEIGHT_COLS}
            info = {"method": "segments_api", "fallback_reason": "", "n_segments": r.get("n_segments", 0),
                    "segment_coverage": r.get("segment_coverage", np.nan)}
        elif use_tv:
            src = "tradingview_business"
            weights = {c: float(r.get(c + "_tv", 0.0) if pd.notna(r.get(c + "_tv", 0.0)) else 0.0) for c in WEIGHT_COLS}
            info = {"method": "tradingview_business", "fallback_reason": "", "n_segments": r.get("tv_n_used", 0),
                    "segment_coverage": r.get("tv_coverage", np.nan)}
        else:
            src = "gics_fallback"
            weights = {c: float(r.get(c, 0.0) if pd.notna(r.get(c, 0.0)) else 0.0) for c in WEIGHT_COLS}
            info = {"method": "gics_fallback", "fallback_reason": r.get("fallback_reason", ""), "n_segments": 0,
                    "segment_coverage": np.nan}
        wmax = max(WEIGHT_COLS, key=lambda c: weights[c])
        out_rows.append({
            "ticker": t, "company_name": r.get("company_name", ""), "gics_sector": r.get("gics_sector", ""),
            "weight_pct": r.get("weight_pct", np.nan), "method": info["method"],
            "source": src, "fallback_reason": info["fallback_reason"],
            "n_segments": info["n_segments"], "segment_coverage": info["segment_coverage"],
            "tv_symbol": r.get("tv_symbol", ""), "tv_usable": bool(r.get("tv_usable", False)),
            "tv_coverage": r.get("tv_coverage", np.nan), "tv_fiscal_year_latest": r.get("tv_fiscal_year_latest", np.nan),
            "tv_ai_share": r.get("tv_ai_share", np.nan), "tv_generic_share": r.get("tv_generic_share", np.nan),
            "w_consumer_pce": weights["w_consumer_pce"], "w_b2b_tech": weights["w_b2b_tech"],
            "w_industrials_gfcf": weights["w_industrials_gfcf"], "w_other": weights["w_other"],
            "dominant_model": MODEL_BY_WEIGHT[wmax],
        })
    out = pd.DataFrame(out_rows)
    out.to_csv(OUT_MIX, index=False, float_format="%.6f", encoding="utf-8-sig")

    # Coverage stats
    def cov_stats(d):
        tot = float(d["weight_pct"].sum())
        return {
            "n_positions": int(len(d)),
            "n_segment_based": int(d["source"].isin(["workbook_segments_api", "tradingview_business"]).sum()),
            "weight_segment_based_pct": round(float(d.loc[d["source"].isin(["workbook_segments_api", "tradingview_business"]), "weight_pct"].sum()), 2),
            "weight_segment_based_share_pct": round(float(d.loc[d["source"].isin(["workbook_segments_api", "tradingview_business"]), "weight_pct"].sum() / tot * 100), 1) if tot else np.nan,
            "n_gics_fallback": int((d["source"] == "gics_fallback").sum()),
            "weight_gics_fallback_pct": round(float(d.loc[d["source"] == "gics_fallback", "weight_pct"].sum()), 2),
        }
    # baseline stats from manifest
    base2 = base.copy()
    base2["source"] = np.where(base2["method"] == "segments_api", "workbook_segments_api", "gics_fallback")
    base2["weight_pct"] = base2["ticker"].map(comp.drop_duplicates("ticker").set_index("ticker")["weight_pct"])
    before = cov_stats(base2)
    after = cov_stats(out)
    src_stats = []
    for s, g in out.groupby("source"):
        src_stats.append({"source": s, "n": int(len(g)), "weight_pct": round(float(g["weight_pct"].sum()), 2),
                          "n_tv_usable_but_unused": int(g["tv_usable"].fillna(False).sum()) if s == "gics_fallback" else 0})
    classified_pairs = sum(1 for t in tasks.values() if t["cache_key"] in lookup)
    summary = {
        "as_of": "2026-12-20",
        "tv_business_tickers_available": int(biz["ticker"].nunique()),
        "tv_business_usable_companies": int(tv_df["tv_usable"].sum()),
        "tv_business_usable_weight_pct": round(float(tv_df.loc[tv_df["tv_usable"], "weight_pct"].sum()), 2),
        "before": before, "after": after, "by_source": src_stats,
        "business_label_sector_pairs": int(len(tasks)),
        "api_pairs_classified": int(classified_pairs), "api_calls_this_run": int(len(todo)),
        "api_cache_entries_own": int(len(own_cache)), "api_errors": len(api_errors),
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# Russell 2000: erweiterte Segmentabdeckung mit TradingView-Business-Segmenten", "",
             "Stand: 20. Dezember 2026 · Datenstand: 20. Dezember 2026 · Keine Anlageberatung.", "",
             "## Methode", "",
             "- Bestehende Workbook-SEGMENTS-Klassifikation bleibt erhalten, wo sie nutzbar ist (458 Titel, 42,99 % Rohgewicht).",
             "- Zusätzlich werden TradingView-Business-Segmente des neuesten Geschäftsjahres genutzt (gleicher Scrape wie die Regionsegmente).",
             "- Neue Labels werden regelbasiert für generische/geografische Labels behandelt, sonst per OpenRouter Decisions API (`microsoft/microsoft-decision-1.1`) mit eigenem Cache klassifiziert.",
             "- TradingView wird nur genutzt, wenn die nicht-geografische positive Segmentabdeckung >= 50 % beträgt; sonst bleibt der bisherige GICS-Fallback.", "",
             "## Coverage", "",
             "| Stand | n Segment-basiert | Gewicht Segment-basiert (%) | Anteil (%) | n GICS-Fallback |", "|---|---:|---:|---:|---:|",
             f"| Baseline (Workbook) | {before['n_segment_based']} | {before['weight_segment_based_pct']:.2f} | {before['weight_segment_based_share_pct']:.1f} | {before['n_gics_fallback']} |",
             f"| Erweitert (Workbook + TradingView) | {after['n_segment_based']} | {after['weight_segment_based_pct']:.2f} | {after['weight_segment_based_share_pct']:.1f} | {after['n_gics_fallback']} |", "",
             f"TradingView-Business-Segmente: {summary['tv_business_tickers_available']} Titel mit Daten, davon {summary['tv_business_usable_companies']} nutzbar "
             f"({summary['tv_business_usable_weight_pct']:.2f} % Rohgewicht). KI-Klassifikation: {summary['api_pairs_classified']} Label-Sektor-Paare "
             f"(Cache-basiert; {summary['api_calls_this_run']} neue API-Aufrufe in diesem Lauf, {summary['api_errors']} Fehler).", "",
             "## Quellen der erweiterten Gewichte", "",
             "| Quelle | n | Gewicht (%) |", "|---|---:|---:|"]
    for r in src_stats:
        lines.append(f"| {r['source']} | {r['n']} | {r['weight_pct']:.2f} |")
    lines += ["", "## Grenzen", "",
              "- TradingView-Business-Segmente sind eine externe Datenquelle und nicht mit den 10-K/10-Q-Segmenten identisch.",
              "- Die KI-Klassifikation ist eine Wahrscheinlichkeitszuordnung, keine Segmentrechnung; Details stehen im Detail-CSV.",
              "- Die Delta-Neuberechnung ist eine Variante und ersetzt nicht die bestehende T41-Baseline.", "",
              "## Dateien", "",
              "- `scripts/build_russell2000_tv_business_mix.py`",
              "- `data/manifests/russell2000_tv_business_mix.csv`",
              "- `data/manifests/russell2000_tv_business_detail.csv`",
              "- `data/manifests/russell2000_tv_business_summary.json`"]
    OUT_DOC.write_text("\n".join(lines), encoding="utf-8")
    print("Business mix written:", OUT_MIX, flush=True)
    print(summary["before"], summary["after"], flush=True)
    print(out["source"].value_counts().to_dict(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
