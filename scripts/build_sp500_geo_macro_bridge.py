#!/usr/bin/env python3
"""S&P 500 macro bridge with company-specific geographic revenue weights.

Variant of the existing 60/40 US/foreign macro bridge:
- Geo revenue weights: MSCI World TradingView region weights for the 435 S&P 500
  companies in MSCI; S&P workbook "Revenue by Geography" sections for S&P-only
  companies; US home-country fallback for remaining gaps.
- Company-specific macro revenue growth: w_USA_i * US PCE (ex foreign travel) +
  (1 - w_USA_i) * foreign consumption (USD); FCF bridge +2.0pp (range +1.5/+2.5).
- Index aggregation with S&P 500 weights; comparison with fixed 60/40 bridge.

Outputs:
- data/manifests/sp500_geo_revenue_weights.csv
- results/sp500/geo_macro_bridge/sp500_geo_macro_company.csv
- results/sp500/geo_macro_bridge/summary.csv
- results/sp500/geo_macro_bridge/summary.json
- results/sp500/geo_macro_bridge/by_sector.csv
- results/sp500/geo_macro_bridge/by_basket.csv
- results/sp500/geo_macro_bridge/weights_by_source.csv
- docs/sp500_geo_macro_bridge.md
"""
from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
SNAPSHOT = ROOT / "results/sp500/sp500_hybrid_index_company.csv"
MSCI_GEO = ROOT / "results/msci_world/msci_world_geo_company.csv"
MACRO = ROOT / "results/sp500/sp500_macro_metrics.csv"
TV_LABEL_MAP = ROOT / "data/manifests/tradingview_geo_label_map.csv"
SP_XLSX = ROOT / "data/sp500/pplx_financials_long"

OUT_MANIFEST = ROOT / "data/manifests/sp500_geo_revenue_weights.csv"
OUT_DIR = ROOT / "results/sp500/geo_macro_bridge"
DOC = ROOT / "docs/sp500_geo_macro_bridge.md"

BLOCKS = ["USA", "EUROZONE", "JAPAN", "UK", "CANADA", "SWITZERLAND", "CHINA_APAC", "REST_WORLD"]
WCOLS = [f"w_{b}" for b in BLOCKS]
GEO_COLS = [f"geo_{b}" for b in BLOCKS]
BRIDGE_BASE = 0.020
BRIDGE_LOW = 0.015
BRIDGE_HIGH = 0.025
FIXED_W_US = 0.60

GEO_SECTION_RE = re.compile(
    r"revenue by geograph|geographic revenue|revenue by region|sales by geograph|net sales by geograph",
    re.IGNORECASE,
)


def fmt_de(x, digits=2, suffix=""):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".") + suffix


def norm_label(s: str) -> str:
    s = str(s).strip().lower().replace("&", " and ")
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def base_label(label: str) -> str:
    s = str(label).strip()
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+(?:Revenue|Net Sales|Sales)$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+Geographic$", "", s, flags=re.IGNORECASE)
    return s.strip()


CUSTOM_LABELS_RAW = {
    "us": {"USA": 1.0},
    "domestic": {"USA": 1.0},
    "china mainland": {"CHINA_APAC": 1.0},
    "china mainland geographic": {"CHINA_APAC": 1.0},
    "hong kong sar taiwan and macau sar": {"CHINA_APAC": 1.0},
    "other geographic areas": {"REST_WORLD": 1.0},
    "other regional": {"REST_WORLD": 1.0},
    "americas ex united states": {"CANADA": 0.30, "REST_WORLD": 0.70},
    "emea ex luxembourg": {"REST_WORLD": 1.0},
    "united states and canada": {"USA": 0.90, "CANADA": 0.10},
    "apj": {"CHINA_APAC": 0.70, "JAPAN": 0.30},
    "janz": {"JAPAN": 0.50, "CHINA_APAC": 0.50},
    "developing countries": {"CHINA_APAC": 0.60, "REST_WORLD": 0.40},
    "other developed countries": {"EUROZONE": 0.35, "JAPAN": 0.20, "UK": 0.10,
                                  "CANADA": 0.05, "SWITZERLAND": 0.05, "REST_WORLD": 0.25},
    "all other international": {"EUROZONE": 0.20, "JAPAN": 0.10, "UK": 0.05, "CANADA": 0.05,
                                "CHINA_APAC": 0.25, "REST_WORLD": 0.35},
    "non us developed markets": {"EUROZONE": 0.35, "JAPAN": 0.20, "UK": 0.10,
                                 "CANADA": 0.05, "SWITZERLAND": 0.05, "REST_WORLD": 0.25},
}
CUSTOM_LABELS = {norm_label(k): v for k, v in CUSTOM_LABELS_RAW.items()}


def load_label_map() -> dict[str, dict[str, float]]:
    lm = pd.read_csv(TV_LABEL_MAP)
    out = {}
    for _, r in lm.iterrows():
        exc = str(r.get("excluded", "")).strip().lower() == "true"
        if exc:
            continue
        w = {b: float(r.get(f"w_{b}", 0.0) or 0.0) for b in BLOCKS}
        tot = sum(w.values())
        if tot > 0:
            out[norm_label(r["label"])] = {b: v / tot for b, v in w.items()}
    return out


def label_vector(label: str, lmap: dict[str, dict[str, float]]):
    raw = str(label).strip()
    paren = re.sub(r"\([^)]*\)", " ", raw)
    cands = [raw, paren, base_label(raw)]
    # Also try without common leading/trailing noise words.
    cands += [re.sub(r"\b(geographic|geographical|all other)\b", " ", c, flags=re.IGNORECASE) for c in list(cands)]
    for c in cands:
        n = norm_label(c)
        if not n:
            continue
        if n in lmap:
            return lmap[n], "tv_label_map"
        if n in CUSTOM_LABELS:
            v = CUSTOM_LABELS[n]
            tot = sum(v.values())
            return {b: v.get(b, 0.0) / tot for b in BLOCKS}, "custom_rule"
    n = norm_label(base_label(raw))
    if any(k in n for k in ("international", "foreign", "non us", "non united states", "overseas")):
        if "international" in lmap:
            return lmap["international"], "tv_label_map_international"
        return {b: (1.0 if b == "REST_WORLD" else 0.0) for b in BLOCKS}, "custom_international"
    return None, "unmapped"


def extract_workbook_geo(path: Path, lmap: dict[str, dict[str, float]]):
    """Pick the most granular 'Revenue by Geography' block and return block weights."""
    try:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        if "SEGMENTS" not in wb.sheetnames:
            wb.close()
            return None
        rows = [r for r in wb["SEGMENTS"].iter_rows(values_only=True)]
        wb.close()
    except Exception:
        return None
    if not rows:
        return None
    header = rows[0]
    headers = list(header[1:]) if header is not None else []

    blocks = []
    cur_header = None
    cur_rows = []
    for r in rows[1:]:
        if not r or r[0] is None:
            continue
        lab = str(r[0]).strip()
        vals = [v for v in r[1:] if isinstance(v, (int, float)) and np.isfinite(v)]
        if not vals:
            if cur_header is not None:
                blocks.append((cur_header, cur_rows))
            cur_header = lab
            cur_rows = []
        elif cur_header is not None:
            cur_rows.append((lab, r))
    if cur_header is not None:
        blocks.append((cur_header, cur_rows))

    geo_blocks = []
    for sec, brows in blocks:
        if not GEO_SECTION_RE.search(sec) or not brows:
            continue
        max_col = max(len(r) for _, r in brows)
        chosen_col = None
        # Die Perplexity-Workbooks sind spaltenweise absteigend nach Datum
        # sortiert; die erste Spalte mit positiven Werten ist daher das
        # neueste verfügbare Quartal.
        for j in range(1, max_col):
            vals = [r[j] for _, r in brows if j < len(r) and isinstance(r[j], (int, float)) and np.isfinite(r[j]) and r[j] > 0]
            if vals:
                chosen_col = j
                break
        if chosen_col is None:
            continue
        total_used = 0.0
        total_all = 0.0
        weights = {b: 0.0 for b in BLOCKS}
        n_used = 0
        unmapped = []
        custom_labels = []
        source_counts = {}
        for lab, r in brows:
            v = r[chosen_col] if chosen_col < len(r) else None
            if not (isinstance(v, (int, float)) and np.isfinite(v) and v > 0):
                continue
            total_all += float(v)
            vec, src = label_vector(lab, lmap)
            if vec is None:
                unmapped.append(lab)
                continue
            total_used += float(v)
            n_used += 1
            source_counts[src] = source_counts.get(src, 0) + 1
            if src.startswith("custom"):
                custom_labels.append(lab)
            for b in BLOCKS:
                weights[b] += float(v) * vec.get(b, 0.0)
        if total_used > 0 and n_used >= 1:
            weights = {b: weights[b] / total_used for b in BLOCKS}
            dt = str(headers[chosen_col - 1]) if chosen_col - 1 < len(headers) else ""
            yr = None
            m = re.search(r"(\d{4})", dt)
            if m:
                yr = int(m.group(1))
            geo_blocks.append({
                "weights": weights, "n_labels": n_used, "latest_date": dt, "latest_year": yr,
                "score": n_used, "unmapped": unmapped, "custom_labels": custom_labels,
                "label_sources": source_counts,
                "used_share": total_used / total_all if total_all > 0 else np.nan,
            })
    if not geo_blocks:
        return None
    geo_blocks.sort(key=lambda x: (-(x["latest_year"] or 0), -x["score"]))
    return geo_blocks[0]


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    sp = pd.read_csv(SNAPSHOT)
    sp["ticker"] = sp["ticker"].astype(str)
    md = pd.read_csv(MACRO)
    mv = dict(zip(md["metric"].astype(str), pd.to_numeric(md["value"], errors="coerce")))
    us5, us10 = float(mv["us_pce_ex_foreign_travel_5y"]), float(mv["us_pce_ex_foreign_travel_10y"])
    fo5, fo10 = float(mv["foreign_consumption_usd_5y"]), float(mv["foreign_consumption_usd_10y"])

    msci = pd.read_csv(MSCI_GEO)
    sp_flag = msci["is_sp500"]
    if sp_flag.dtype == object:
        sp_flag = sp_flag.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
    msci_sp = msci[sp_flag.fillna(False).astype(bool)].copy()
    msci_sp["ticker"] = msci_sp["sp500_ticker"].astype(str)
    # Deduplicate MSCI S&P rows by ticker, keep the larger weight row.
    msci_sp = msci_sp.sort_values("weight_pct", ascending=False).drop_duplicates("ticker", keep="first")
    msci_by_t = msci_sp.set_index("ticker").to_dict("index")

    lmap = load_label_map()
    # Locate S&P workbooks once.
    wb_files = {}
    for p in glob.glob(str(SP_XLSX / "*.xlsx")):
        wb_files[Path(p).name.split("_")[0]] = Path(p)

    manifest_rows = []
    unmapped_all = []
    custom_all = []
    for r in sp.itertuples():
        t = str(r.ticker)
        rec = {
            "ticker": t, "company": r.company, "sector": r.sector, "weight_pct": float(r.weight_pct),
            "w_USA": np.nan, **{c: np.nan for c in WCOLS[1:]},
            "geo_source": "", "geo_latest_year": np.nan, "geo_n_labels": np.nan,
            "geo_coverage_pct": np.nan, "geo_note": "",
        }
        mm = msci_by_t.get(t)
        if mm is not None and all(pd.notna(mm.get(c)) for c in GEO_COLS):
            vec = {b: float(mm.get(f"geo_{b}", 0.0)) for b in BLOCKS}
            tot = sum(vec.values())
            if tot > 0:
                rec.update({f"w_{b}": vec[b] / tot for b in BLOCKS})
                rec["geo_source"] = "msci_tradingview_geo"
                rec["geo_latest_year"] = mm.get("geo_latest_year", np.nan)
                rec["geo_n_labels"] = mm.get("geo_n_labels", np.nan)
                rec["geo_coverage_pct"] = 100.0
                rec["geo_note"] = f"MSCI geo_method={mm.get('geo_method', '')}"
                manifest_rows.append(rec)
                continue
        # Try S&P workbook geography for S&P-only titles / MSCI gaps.
        wb = wb_files.get(t)
        wb_res = extract_workbook_geo(wb, lmap) if wb is not None else None
        if wb_res is not None:
            rec.update({f"w_{b}": wb_res["weights"][b] for b in BLOCKS})
            rec["geo_source"] = "sp500_workbook_geography"
            rec["geo_latest_year"] = wb_res["latest_year"]
            rec["geo_n_labels"] = wb_res["n_labels"]
            rec["geo_coverage_pct"] = round(float(wb_res["used_share"]) * 100.0, 3) if np.isfinite(wb_res["used_share"]) else 0.0
            rec["geo_note"] = f"latest_date={wb_res['latest_date']}"
            if wb_res["unmapped"]:
                unmapped_all.extend((t, x) for x in wb_res["unmapped"])
                rec["geo_note"] += f"; unmapped_labels={len(wb_res['unmapped'])}"
            if wb_res["custom_labels"]:
                custom_all.extend((t, x) for x in wb_res["custom_labels"])
        else:
            rec.update({f"w_{b}": (1.0 if b == "USA" else 0.0) for b in BLOCKS})
            rec["geo_source"] = "us_home_country_fallback"
            rec["geo_coverage_pct"] = 0.0
            rec["geo_note"] = "no MSCI/TV geo and no usable workbook geography; US fallback"
        manifest_rows.append(rec)

    manifest = pd.DataFrame(manifest_rows)
    assert len(manifest) == len(sp) == 503
    assert manifest["w_USA"].notna().all()
    row_sum = manifest[WCOLS].sum(axis=1)
    assert np.allclose(row_sum, 1.0, atol=1e-6), row_sum.describe()
    assert manifest["geo_source"].eq("msci_tradingview_geo").sum() == 435
    manifest_out = manifest[["ticker", "company", "sector", "weight_pct"] + WCOLS +
                             ["geo_source", "geo_latest_year", "geo_n_labels", "geo_coverage_pct", "geo_note"]].copy()
    for c in WCOLS:
        manifest_out[c] = manifest_out[c].round(6)
    manifest_out.to_csv(OUT_MANIFEST, index=False, float_format="%.6f", encoding="utf-8-sig")

    # Merge with snapshot and compute macro bridge.
    co = sp.merge(manifest[["ticker"] + WCOLS + ["geo_source", "geo_latest_year", "geo_n_labels", "geo_note"]],
                  on="ticker", how="left", validate="one_to_one")
    co["implied_5y"] = pd.to_numeric(co["g_5y"], errors="coerce")
    co["implied_10y"] = pd.to_numeric(co["g_10y"], errors="coerce")
    co["w_USA"] = pd.to_numeric(co["w_USA"], errors="coerce")
    assert co["w_USA"].notna().all()

    fixed_rev5 = FIXED_W_US * us5 + (1.0 - FIXED_W_US) * fo5
    fixed_rev10 = FIXED_W_US * us10 + (1.0 - FIXED_W_US) * fo10
    fixed_fcf5 = fixed_rev5 + BRIDGE_BASE
    fixed_fcf10 = fixed_rev10 + BRIDGE_BASE
    co["macro_rev_fixed_5y"] = fixed_rev5
    co["macro_rev_fixed_10y"] = fixed_rev10
    co["macro_fcf_fixed_5y"] = fixed_fcf5
    co["macro_fcf_fixed_10y"] = fixed_fcf10
    co["macro_rev_geo_5y"] = co["w_USA"] * us5 + (1.0 - co["w_USA"]) * fo5
    co["macro_rev_geo_10y"] = co["w_USA"] * us10 + (1.0 - co["w_USA"]) * fo10
    co["macro_fcf_geo_5y"] = co["macro_rev_geo_5y"] + BRIDGE_BASE
    co["macro_fcf_geo_10y"] = co["macro_rev_geo_10y"] + BRIDGE_BASE
    co["macro_fcf_geo_low_5y"] = co["macro_rev_geo_5y"] + BRIDGE_LOW
    co["macro_fcf_geo_high_5y"] = co["macro_rev_geo_5y"] + BRIDGE_HIGH
    co["macro_fcf_geo_low_10y"] = co["macro_rev_geo_10y"] + BRIDGE_LOW
    co["macro_fcf_geo_high_10y"] = co["macro_rev_geo_10y"] + BRIDGE_HIGH
    for h in (5, 10):
        co[f"delta_fixed_{h}y_pp"] = (co[f"implied_{h}y"] - co[f"macro_fcf_fixed_{h}y"]) * 100.0
        co[f"delta_geo_{h}y_pp"] = (co[f"implied_{h}y"] - co[f"macro_fcf_geo_{h}y"]) * 100.0
        co[f"delta_change_{h}y_pp"] = co[f"delta_geo_{h}y_pp"] - co[f"delta_fixed_{h}y_pp"]

    co.to_csv(OUT_DIR / "sp500_geo_macro_company.csv", index=False, float_format="%.6f", encoding="utf-8-sig")

    w = co["weight_pct"].astype(float)
    wsum = float(w.sum())

    def wavg(s):
        x = pd.to_numeric(s, errors="coerce")
        ok = x.notna() & w.notna()
        return float(np.average(x[ok], weights=w[ok])) if ok.any() else np.nan

    implied5, implied10 = wavg(co["implied_5y"]) * 100.0, wavg(co["implied_10y"]) * 100.0
    geo_fcf5, geo_fcf10 = wavg(co["macro_fcf_geo_5y"]) * 100.0, wavg(co["macro_fcf_geo_10y"]) * 100.0
    geo_rev5, geo_rev10 = wavg(co["macro_rev_geo_5y"]) * 100.0, wavg(co["macro_rev_geo_10y"]) * 100.0
    w_usa_w = wavg(co["w_USA"])
    w_usa_unw = float(co["w_USA"].mean())
    delta_fixed5 = implied5 - fixed_fcf5 * 100.0
    delta_fixed10 = implied10 - fixed_fcf10 * 100.0
    delta_geo5 = implied5 - geo_fcf5
    delta_geo10 = implied10 - geo_fcf10
    fixed_fcf5_pct, fixed_fcf10_pct = fixed_fcf5 * 100.0, fixed_fcf10 * 100.0
    fixed_rev5_pct, fixed_rev10_pct = fixed_rev5 * 100.0, fixed_rev10 * 100.0
    # Validation against the existing fixed macro bridge (~8.30% / 6.32% FCF).
    assert abs(fixed_fcf5_pct - 8.296) < 0.01, fixed_fcf5_pct
    assert abs(fixed_fcf10_pct - 6.323) < 0.01, fixed_fcf10_pct

    summary_rows = [
        {"scope": "S&P 500 – feste 60/40-Brücke", "n": 503, "weight_pct": round(wsum, 3),
         "w_USA_weighted": FIXED_W_US, "macro_rev_5y_pct": round(fixed_rev5_pct, 3),
         "macro_rev_10y_pct": round(fixed_rev10_pct, 3), "macro_fcf_5y_pct": round(fixed_fcf5_pct, 3),
         "macro_fcf_10y_pct": round(fixed_fcf10_pct, 3), "implied_5y_pct": round(implied5, 3),
         "implied_10y_pct": round(implied10, 3), "delta_5y_pp": round(delta_fixed5, 3),
         "delta_10y_pp": round(delta_fixed10, 3)},
        {"scope": "S&P 500 – unternehmensspezifische Geo-Gewichte", "n": 503, "weight_pct": round(wsum, 3),
         "w_USA_weighted": round(w_usa_w, 4), "macro_rev_5y_pct": round(geo_rev5, 3),
         "macro_rev_10y_pct": round(geo_rev10, 3), "macro_fcf_5y_pct": round(geo_fcf5, 3),
         "macro_fcf_10y_pct": round(geo_fcf10, 3), "implied_5y_pct": round(implied5, 3),
         "implied_10y_pct": round(implied10, 3), "delta_5y_pp": round(delta_geo5, 3),
         "delta_10y_pp": round(delta_geo10, 3)},
    ]
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_DIR / "summary.csv", index=False, encoding="utf-8-sig")

    by_sector = []
    for sec, d in co.groupby("sector", dropna=False):
        ww = d["weight_pct"].astype(float)
        tot = float(ww.sum())
        by_sector.append({
            "sector": sec, "n": int(len(d)), "weight_pct": round(tot, 3),
            "w_USA_weighted": round(float((d["w_USA"] * ww).sum() / tot), 4),
            "implied_5y_pct": round(float((d["implied_5y"] * ww).sum() / tot * 100), 3),
            "implied_10y_pct": round(float((d["implied_10y"] * ww).sum() / tot * 100), 3),
            "delta_fixed_5y_pp": round(float((d["delta_fixed_5y_pp"] * ww).sum() / tot), 3),
            "delta_geo_5y_pp": round(float((d["delta_geo_5y_pp"] * ww).sum() / tot), 3),
            "delta_change_5y_pp": round(float((d["delta_change_5y_pp"] * ww).sum() / tot), 3),
            "delta_fixed_10y_pp": round(float((d["delta_fixed_10y_pp"] * ww).sum() / tot), 3),
            "delta_geo_10y_pp": round(float((d["delta_geo_10y_pp"] * ww).sum() / tot), 3),
            "delta_change_10y_pp": round(float((d["delta_change_10y_pp"] * ww).sum() / tot), 3),
            "workbook_geo_weight_pct": round(float(d.loc[d["geo_source"] == "sp500_workbook_geography", "weight_pct"].sum()), 3),
            "us_fallback_weight_pct": round(float(d.loc[d["geo_source"] == "us_home_country_fallback", "weight_pct"].sum()), 3),
        })
    by_sector = pd.DataFrame(by_sector).sort_values("weight_pct", ascending=False)
    by_sector.to_csv(OUT_DIR / "by_sector.csv", index=False, encoding="utf-8-sig")

    by_basket = []
    for bsk, d in co.groupby("basket", dropna=False):
        ww = d["weight_pct"].astype(float)
        tot = float(ww.sum())
        by_basket.append({
            "basket": bsk, "n": int(len(d)), "weight_pct": round(tot, 3),
            "w_USA_weighted": round(float((d["w_USA"] * ww).sum() / tot), 4),
            "implied_5y_pct": round(float((d["implied_5y"] * ww).sum() / tot * 100), 3),
            "implied_10y_pct": round(float((d["implied_10y"] * ww).sum() / tot * 100), 3),
            "delta_fixed_5y_pp": round(float((d["delta_fixed_5y_pp"] * ww).sum() / tot), 3),
            "delta_geo_5y_pp": round(float((d["delta_geo_5y_pp"] * ww).sum() / tot), 3),
            "delta_change_5y_pp": round(float((d["delta_change_5y_pp"] * ww).sum() / tot), 3),
            "delta_fixed_10y_pp": round(float((d["delta_fixed_10y_pp"] * ww).sum() / tot), 3),
            "delta_geo_10y_pp": round(float((d["delta_geo_10y_pp"] * ww).sum() / tot), 3),
            "delta_change_10y_pp": round(float((d["delta_change_10y_pp"] * ww).sum() / tot), 3),
        })
    by_basket = pd.DataFrame(by_basket).sort_values("weight_pct", ascending=False)
    by_basket.to_csv(OUT_DIR / "by_basket.csv", index=False, encoding="utf-8-sig")

    src = []
    for name, d in co.groupby("geo_source", dropna=False):
        ww = d["weight_pct"].astype(float)
        tot = float(ww.sum())
        src.append({
            "geo_source": name, "n": int(len(d)), "weight_pct": round(tot, 3),
            "weight_share_pct": round(tot / wsum * 100.0, 3),
            "w_USA_weighted": round(float((d["w_USA"] * ww).sum() / tot), 4) if tot > 0 else np.nan,
            "w_USA_min": round(float(d["w_USA"].min()), 4), "w_USA_median": round(float(d["w_USA"].median()), 4),
            "w_USA_max": round(float(d["w_USA"].max()), 4),
        })
    weights_by_source = pd.DataFrame(src).sort_values("weight_pct", ascending=False)
    weights_by_source.to_csv(OUT_DIR / "weights_by_source.csv", index=False, encoding="utf-8-sig")

    block_weighted = {b: round(float((co[f"w_{b}"] * w).sum() / wsum), 6) for b in BLOCKS}
    fallback = co[co["geo_source"] == "us_home_country_fallback"].sort_values("weight_pct", ascending=False)
    book = co[co["geo_source"] == "sp500_workbook_geography"].sort_values("weight_pct", ascending=False)
    report = {
        "as_of": "2026-12-20",
        "macro_inputs_pct": {"us_pce_ex_foreign_travel_5y": us5 * 100, "foreign_consumption_usd_5y": fo5 * 100,
                             "us_pce_ex_foreign_travel_10y": us10 * 100, "foreign_consumption_usd_10y": fo10 * 100},
        "fixed_bridge": {"w_USA": FIXED_W_US, "rev_5y_pct": fixed_rev5_pct, "rev_10y_pct": fixed_rev10_pct,
                         "fcf_5y_pct": fixed_fcf5_pct, "fcf_10y_pct": fixed_fcf10_pct,
                         "delta_5y_pp": delta_fixed5, "delta_10y_pp": delta_fixed10},
        "geo_bridge": {"w_USA_weighted": w_usa_w, "w_USA_unweighted": w_usa_unw,
                       "w_USA_median": float(co["w_USA"].median()),
                       "rev_5y_pct": geo_rev5, "rev_10y_pct": geo_rev10,
                       "fcf_5y_pct": geo_fcf5, "fcf_10y_pct": geo_fcf10,
                       "delta_5y_pp": delta_geo5, "delta_10y_pp": delta_geo10},
        "delta_change_pp": {"5y": delta_geo5 - delta_fixed5, "10y": delta_geo10 - delta_fixed10},
        "implied_pct": {"5y": implied5, "10y": implied10},
        "weighted_block_weights": block_weighted,
        "coverage": weights_by_source.to_dict("records"),
        "unmapped_workbook_labels": sorted(set(x[1] for x in unmapped_all)),
        "custom_rule_labels": sorted(set(x[1] for x in custom_all)),
        "workbook_date_basis": "neuestes verfügbares Quartal (erste positive Spalte der Workbooks)",
        "workbook_tickers": book["ticker"].tolist(),
        "fallback_tickers": fallback["ticker"].tolist(),
        "fallback_weight_pct": float(fallback["weight_pct"].sum()),
        "checks": {"weight_sum": wsum, "geo_row_sum_max_abs_err": float((manifest[WCOLS].sum(axis=1) - 1).abs().max())},
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- Markdown report ----------------
    lines = []
    lines.append("# S&P 500: Makro-Brücke mit unternehmensspezifischen Geo-Umsatzgewichten")
    lines.append("")
    lines.append("Stand: 20. Dezember 2026 · Datenstand: 20. Dezember 2026 · Keine Anlageberatung.")
    lines.append("")
    lines.append("Sensitivitätsvariante: Die bisherige feste 60/40-US-/Ausland-Annahme der S&P-500-Makro-Brücke wird "
                 "durch unternehmensspezifische Geo-Umsatzgewichte ersetzt. Die Baseline (60/40) bleibt unverändert.")
    lines.append("")
    lines.append("## Daten und Methode")
    lines.append("")
    msci_row = weights_by_source[weights_by_source["geo_source"] == "msci_tradingview_geo"].iloc[0]
    lines.append(f"- **Geo-Gewichte:** Für {int(msci_row['n'])} S&P-500-Unternehmen ({fmt_de(float(msci_row['weight_share_pct']))} % Indexgewicht) "
                 "werden die TradingView-Regiongewichte aus dem MSCI-World-Modell übernommen (8 Makro-Blöcke). Für S&P-only-Titel "
                 "ohne MSCI-Zuordnung werden die `Revenue by Geography`-Abschnitte der Perplexity-Workbooks (`SEGMENTS`-Sheet, "
                 "jeweils neuestes verfügbares Quartal) genutzt. Verbleibende Lücken erhalten einen US-Heimatland-Fallback "
                 "(w_USA = 1,0) und sind gekennzeichnet.")
    lines.append("- **Makro-Brücke:** US-Konsum = PCE ohne Auslandsreisen (`us_pce_ex_foreign_travel`, BEA), Ausland = "
                 "Haushaltskonsum Welt ex USA in USD (World Bank). Je Unternehmen: "
                 "`g_Umsatz_i = w_USA_i × g_US + (1 − w_USA_i) × g_Ausland`; FCF-Brücke = Umsatzbrücke + 2,0 pp "
                 "(Bandbreite 1,5–2,5 pp). Indexgewichte = S&P-500-Gewichte (`weight_pct`).")
    lines.append(f"- **Validierung:** Die feste 60/40-Brücke reproduziert mit den vorhandenen Makrodaten "
                 f"{fmt_de(fixed_fcf5_pct)} % (5J) und {fmt_de(fixed_fcf10_pct)} % (10J) FCF-Basis; "
                 f"der gewichtete Implied beträgt {fmt_de(implied5)} % / {fmt_de(implied10)} % (5J/10J).")
    lines.append("")
    lines.append("## Index-Ergebnis")
    lines.append("")
    lines.append("| Variante | w_USA gewichtet | Makro-Umsatz 5J (%) | Makro-Umsatz 10J (%) | Makro-FCF 5J (%) | Makro-FCF 10J (%) | Implied 5J (%) | Implied 10J (%) | Delta 5J (pp) | Delta 10J (pp) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in summary.itertuples():
        lines.append(
            f"| {r.scope} | {fmt_de(r.w_USA_weighted, 3)} | {fmt_de(r.macro_rev_5y_pct)} | {fmt_de(r.macro_rev_10y_pct)} | "
            f"{fmt_de(r.macro_fcf_5y_pct)} | {fmt_de(r.macro_fcf_10y_pct)} | {fmt_de(r.implied_5y_pct)} | {fmt_de(r.implied_10y_pct)} | "
            f"{fmt_de(r.delta_5y_pp)} | {fmt_de(r.delta_10y_pp)} |"
        )
    lines.append("")
    lines.append(f"**Effekt:** Der gewichtete US-Umsatzanteil sinkt von 60,0 % auf {fmt_de(w_usa_w * 100)} %. "
                 f"Die Makro-FCF-Brücke ändert sich um {fmt_de(geo_fcf5 - fixed_fcf5_pct, 3)} pp (5J) bzw. "
                 f"{fmt_de(geo_fcf10 - fixed_fcf10_pct, 3)} pp (10J); das Index-Delta verschiebt sich um "
                 f"{fmt_de(delta_geo5 - delta_fixed5, 3)} pp (5J) bzw. {fmt_de(delta_geo10 - delta_fixed10, 3)} pp (10J). "
                 "Der Index-Effekt ist klein, weil sich die Abweichungen der Unternehmen im Aggregat teilweise ausgleichen; "
                 "auf Unternehmens- und Sektorebene sind die Unterschiede deutlich größer.")
    lines.append("")
    lines.append("## Datenqualität und Abdeckung")
    lines.append("")
    lines.append("| Quelle | n | Gewicht (%) | Gewichtsanteil (%) | w_USA gewichtet | w_USA min | w_USA Median | w_USA max |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in weights_by_source.itertuples():
        lines.append(
            f"| {r.geo_source} | {r.n} | {fmt_de(r.weight_pct)} | {fmt_de(r.weight_share_pct)} | "
            f"{fmt_de(r.w_USA_weighted, 3)} | {fmt_de(r.w_USA_min, 3)} | {fmt_de(r.w_USA_median, 3)} | {fmt_de(r.w_USA_max, 3)} |"
        )
    lines.append("")
    lines.append("**Gewichtete Blockgewichte (Geo-Brücke):** " +
                 ", ".join(f"{b} {fmt_de(v * 100)} %" for b, v in block_weighted.items()) + ".")
    lines.append("")
    lines.append(f"Workbook-Geografie wurde für {len(book)} S&P-Titel genutzt "
                 f"({fmt_de(float(book['weight_pct'].sum()), 2)} % Gewicht): " +
                 (", ".join(book["ticker"].tolist()) if len(book) else "keine") + ". "
                 f"US-Fallback für {len(fallback)} Titel ({fmt_de(float(fallback['weight_pct'].sum()), 2)} % Gewicht), "
                 "überwiegend kleine S&P-only-Positionen.")
    lines.append("")
    if report["unmapped_workbook_labels"]:
        lines.append("Nicht zugeordnete Workbook-Labels (aus der Blockrechnung ausgeschlossen): " +
                     ", ".join(report["unmapped_workbook_labels"]) + ".")
        lines.append("")
    if report["custom_rule_labels"]:
        lines.append("Über eigene Regeln zugeordnete Workbook-Labels (`CUSTOM_LABELS_RAW` im Skript): "
                     "direkte Länderzuordnungen (z. B. US, Domestic, China Mainland) sowie heuristische Aufteilungen "
                     "für Sammelbegriffe (z. B. Americas ex US 30/70 Kanada/Rest, APJ 70/30 China/Japan, "
                     "EMEA ex Luxemburg 100 % Rest der Welt): " + ", ".join(report["custom_rule_labels"]) + ".")
        lines.append("")
    lines.append("## Sektor- und Basket-Aufschlüsselung")
    lines.append("")
    lines.append("| Sektor | n | Gewicht (%) | w_USA | Implied 5J (%) | Delta fest 5J (pp) | Delta Geo 5J (pp) | Δ 5J (pp) | Delta fest 10J (pp) | Delta Geo 10J (pp) | Δ 10J (pp) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in by_sector.itertuples():
        lines.append(
            f"| {r.sector} | {r.n} | {fmt_de(r.weight_pct)} | {fmt_de(r.w_USA_weighted, 3)} | {fmt_de(r.implied_5y_pct)} | "
            f"{fmt_de(r.delta_fixed_5y_pp)} | {fmt_de(r.delta_geo_5y_pp)} | {fmt_de(r.delta_change_5y_pp)} | "
            f"{fmt_de(r.delta_fixed_10y_pp)} | {fmt_de(r.delta_geo_10y_pp)} | {fmt_de(r.delta_change_10y_pp)} |"
        )
    lines.append("")
    lines.append("| Basket | n | Gewicht (%) | w_USA | Implied 5J (%) | Delta fest 5J (pp) | Delta Geo 5J (pp) | Δ 5J (pp) | Delta fest 10J (pp) | Delta Geo 10J (pp) | Δ 10J (pp) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in by_basket.itertuples():
        lines.append(
            f"| {r.basket} | {r.n} | {fmt_de(r.weight_pct)} | {fmt_de(r.w_USA_weighted, 3)} | {fmt_de(r.implied_5y_pct)} | "
            f"{fmt_de(r.delta_fixed_5y_pp)} | {fmt_de(r.delta_geo_5y_pp)} | {fmt_de(r.delta_change_5y_pp)} | "
            f"{fmt_de(r.delta_fixed_10y_pp)} | {fmt_de(r.delta_geo_10y_pp)} | {fmt_de(r.delta_change_10y_pp)} |"
        )
    lines.append("")
    lines.append("## Grenzen")
    lines.append("")
    lines.append("- Die Geo-Brücke unterscheidet weiterhin nur US-Konsum vs. Auslandskonsum (USD); es gibt keine eigenen "
                 "Makro-Reihen je Region (Eurozone, Japan, China/APAC) und keine Wechselkursbereinigung je Unternehmen.")
    lines.append("- Die MSCI-Geo-Gewichte stammen aus TradingView-Regionsegmenten (Regel + KI); die Workbook-Geografie "
                 "für S&P-only-Titel ist eine Label-Zuordnung auf 8 Blöcke und approximativ, besonders bei Sammellabels "
                 "(EMEA, Americas, International).")
    lines.append("- Der US-Fallback für Titel ohne Geo-Angabe setzt 100 % USA; die betroffenen Titel sind klein "
                 f"(zusammen {fmt_de(float(fallback['weight_pct'].sum()), 2)} % Indexgewicht).")
    lines.append("- Sensitivitätsvariante, keine neue Baseline. Keine Anlageberatung.")
    lines.append("")
    lines.append("## Dateien")
    lines.append("")
    lines.append("- `scripts/build_sp500_geo_macro_bridge.py` – reproduzierbares Skript.")
    lines.append("- `data/manifests/sp500_geo_revenue_weights.csv` – Geo-Gewichte je S&P-Titel inkl. Quelle.")
    lines.append("- `results/sp500/geo_macro_bridge/sp500_geo_macro_company.csv`, `summary.csv`, `summary.json`, "
                 "`by_sector.csv`, `by_basket.csv`, `weights_by_source.csv`.")
    lines.append("")
    DOC.write_text("\n".join(lines), encoding="utf-8")

    print("Coverage:")
    print(weights_by_source.to_string(index=False))
    print("Summary:")
    print(summary.to_string(index=False))
    print("Block weights:", block_weighted)
    if report["unmapped_workbook_labels"]:
        print("Unmapped labels:", report["unmapped_workbook_labels"])
    print("Wrote", OUT_MANIFEST, OUT_DIR, DOC)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
