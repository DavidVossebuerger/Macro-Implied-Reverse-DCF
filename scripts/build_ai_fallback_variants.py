#!/usr/bin/env python3
"""KI-Fallback-Vektoren in Varianten-Manifeste einbauen und Modelle neu rechnen.

Baut auf results/ai_fallback_classification/fallback_ai_weights.csv auf und
erzeugt drei Varianten-Manifeste, ohne die Baseline-Manifeste zu überschreiben:
- sp500_segment_macro_weights_ai_fallback.csv
- russell2000_tv_business_mix_ai_fallback.csv (TV-expanded + KI für Rest-Fallback)
- msci_world_tv_business_mix_ai_fallback.csv

Danach werden die nachgelagerten Indexergebnisse als Variante neu gerechnet:
- S&P 500 Multi-Faktor-Makro-Delta (bestehendes Skript mit --weights-manifest)
- Russell 2000 TV-expanded Multi-Faktor-Delta (Alpha/Prognose/Delta neu)
- MSCI World Geo-Delta (Index-Prognose/Delta aus vorhandenen Blöcken/FX neu)

Outputs: data/manifests/*_ai_fallback.csv, results/ai_fallback_variants/,
docs/ai_fallback_variants.md.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

MAN = ROOT / "data/manifests"
OUT = ROOT / "results/ai_fallback_variants"
DOC = ROOT / "docs/ai_fallback_variants.md"
WC = ["w_consumer_pce", "w_b2b_tech", "w_industrials_gfcf", "w_other"]
AIC = {c: f"ai_{c}" for c in WC}


def wavg(v, w):
    v = np.asarray(v, float)
    w = np.asarray(w, float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    return float(np.average(v[ok], weights=w[ok])) if ok.any() else np.nan


def build_sp500(ai: pd.DataFrame):
    src = pd.read_csv(MAN / "sp500_segment_macro_weights.csv")
    a = ai[ai["source"] == "sp500"].copy()
    if a["id"].astype(str).duplicated().any():
        raise ValueError("Doppelte IDs in S&P-KI-Fallbackgewichten")
    amap = a.set_index(a["id"].astype(str))
    out = src.copy()
    targets = out["method"].eq("gics_fallback")
    missing = set(out.loc[targets, "ticker"].astype(str)) - set(amap.index)
    if missing:
        raise ValueError(f"S&P-GICS-Fallback ohne KI-Vektor: {sorted(missing)[:10]}")
    hit = targets & out["ticker"].astype(str).isin(amap.index)
    for c in WC:
        out.loc[hit, c] = out.loc[hit, "ticker"].astype(str).map(amap[AIC[c]].astype(float))
    out.loc[hit, "method"] = "ai_fallback"
    out.loc[hit, "model"] = "ai_fallback_company_macro_v1"
    out.loc[hit, "fallback_reason"] = "ai_fallback_replaces_gics_fallback"
    out["ai_choice"] = np.where(hit, out["ticker"].astype(str).map(amap["ai_choice"]), "")
    out["ai_confidence"] = np.where(hit, out["ticker"].astype(str).map(amap["ai_confidence"].astype(float)), np.nan)
    path = MAN / "sp500_segment_macro_weights_ai_fallback.csv"
    out.to_csv(path, index=False, float_format="%.6f")
    sp_idx = pd.read_csv(ROOT / "data/market/sp500_weights.csv")
    wmap = sp_idx.set_index("symbol")["weight_pct"].astype(float)
    w_changed = float(out.loc[hit, "ticker"].astype(str).map(wmap).fillna(0.0).sum())
    return path, int(hit.sum()), w_changed, int(len(out))


def build_russell(ai: pd.DataFrame):
    src = pd.read_csv(MAN / "russell2000_tv_business_mix.csv")
    a = ai[ai["source"] == "russell2000"].copy()
    if a["id"].astype(str).duplicated().any():
        raise ValueError("Doppelte IDs in Russell-KI-Fallbackgewichten")
    amap = a.set_index(a["id"].astype(str))
    out = src.copy()
    targets = out["source"].eq("gics_fallback")
    missing = set(out.loc[targets, "ticker"].astype(str)) - set(amap.index)
    if missing:
        raise ValueError(f"Russell-GICS-Fallback ohne KI-Vektor: {sorted(missing)[:10]}")
    hit = targets & out["ticker"].astype(str).isin(amap.index)
    for c in WC:
        out.loc[hit, c] = out.loc[hit, "ticker"].astype(str).map(amap[AIC[c]].astype(float))
    out.loc[hit, "source"] = "ai_fallback"
    out.loc[hit, "method"] = "ai_fallback_company_macro"
    out.loc[hit, "fallback_reason"] = "ai_fallback_replaces_gics_fallback"
    out["ai_choice"] = np.where(hit, out["ticker"].astype(str).map(amap["ai_choice"]), "")
    out["ai_confidence"] = np.where(hit, out["ticker"].astype(str).map(amap["ai_confidence"].astype(float)), np.nan)
    path = MAN / "russell2000_tv_business_mix_ai_fallback.csv"
    out.to_csv(path, index=False, float_format="%.6f")
    return path, int(hit.sum()), float(src.loc[hit, "weight_pct"].sum()), int(len(out))


def build_msci(ai: pd.DataFrame):
    src = pd.read_csv(MAN / "msci_world_tv_business_mix.csv")
    a = ai[ai["source"] == "msci_world_legacy"].copy()
    if a["id"].astype(str).duplicated().any():
        raise ValueError("Doppelte IDs in MSCI-KI-Fallbackgewichten")
    amap = a.set_index(a["id"].astype(str))
    out = src.copy()
    targets = out["business_mix_source"].ne("tradingview_business")
    missing = set(out.loc[targets, "symbol"].astype(str)) - set(amap.index)
    if missing:
        raise ValueError(f"MSCI-Legacy-Titel ohne KI-Vektor: {sorted(missing)[:10]}")
    hit = targets & out["symbol"].astype(str).isin(amap.index)
    for c in WC:
        out.loc[hit, c] = out.loc[hit, "symbol"].astype(str).map(amap[AIC[c]].astype(float))
    out.loc[hit, "business_mix_source"] = "ai_fallback"
    out.loc[hit, "business_method"] = "ai_fallback_company_macro"
    out.loc[hit, "fallback_reason"] = "ai_fallback_replaces_legacy_fallback"
    out["ai_choice"] = np.where(hit, out["symbol"].astype(str).map(amap["ai_choice"]), "")
    out["ai_confidence"] = np.where(hit, out["symbol"].astype(str).map(amap["ai_confidence"].astype(float)), np.nan)
    path = MAN / "msci_world_tv_business_mix_ai_fallback.csv"
    out.to_csv(path, index=False, float_format="%.6f")
    return path, int(hit.sum()), float(src.loc[hit, "weight_pct"].sum()), int(len(out))


def recompute_russell_delta(ru_path: Path):
    base = pd.read_csv(ROOT / "results/russell2000/russell2000_multifactor_macro_company_tv_expanded.csv")
    base["ticker"] = base["ticker"].astype(str)
    neww = pd.read_csv(ru_path)
    neww["ticker"] = neww["ticker"].astype(str)
    rep = json.loads((ROOT / "results/russell2000/russell2000_multifactor_macro_report_tv_expanded.json").read_text(encoding="utf-8"))
    betas = {k: float(v) for k, v in rep["betas"].items()}
    ex = neww[["ticker", "source", "method", "w_consumer_pce", "w_b2b_tech",
               "w_industrials_gfcf", "w_other"]].rename(columns={
        "source": "segment_source_ai", "method": "segment_method_ai",
        **{c: c + "_ai" for c in WC}})
    out = base.merge(ex, on="ticker", how="left", validate="one_to_one")
    if out[WC[0] + "_ai"].isna().any():
        raise ValueError("Ticker-Abgleich Russell TV-expanded/AI fehlgeschlagen")
    for c in WC:
        out[c] = out[c + "_ai"]
    bp, bb, bi = betas["CONSUMER_PCE"], betas["B2B_TECH_IP"], betas["INDUSTRIALS_GFCF"]
    out["exposure_beta_pce"] = out["w_consumer_pce"] * bp
    out["exposure_beta_b2b"] = out["w_b2b_tech"] * bb
    out["exposure_beta_gfcf"] = out["w_industrials_gfcf"] * bi
    out["macro_at_mean"] = (out["exposure_beta_pce"] * out["mean_pce_yoy"] +
                            out["exposure_beta_b2b"] * out["mean_ip_yoy"] +
                            out["exposure_beta_gfcf"] * out["mean_gfcf_yoy"])
    out["alpha_calibrated"] = out["mean_rev_yoy"] - out["macro_at_mean"]
    for s, key in ((0.03, "3pct"), (0.05, "5pct"), (0.07, "7pct")):
        out[f"g_forecast_{key}"] = (out["alpha_calibrated"] +
                                    (out["exposure_beta_pce"] + out["exposure_beta_b2b"] + out["exposure_beta_gfcf"]) * s)
    out["g_forecast"] = out["g_forecast_5pct"]
    out["delta_5y"] = out["implied_5y"] - out["g_forecast"]
    out["delta_10y"] = out["implied_10y"] - out["g_forecast"]
    out["delta_5y_3pct"] = out["implied_5y"] - out["g_forecast_3pct"]
    out["delta_5y_7pct"] = out["implied_5y"] - out["g_forecast_7pct"]
    out["delta_10y_3pct"] = out["implied_10y"] - out["g_forecast_3pct"]
    out["delta_10y_7pct"] = out["implied_10y"] - out["g_forecast_7pct"]
    solved = out["status"] == "OK"
    sw = float(out.loc[solved, "weight_pct"].sum())
    out["weight_frac"] = np.where(sw > 0, out["weight_pct"] / sw, np.nan)
    out["weight_norm_pct"] = out["weight_frac"] * 100.0
    out["contribution_5y_pp"] = out["weight_norm_pct"] * out["delta_5y"]
    out["contribution_10y_pp"] = out["weight_norm_pct"] * out["delta_10y"]
    # Dominant bucket update (labels wie im TV-Skript)
    labels = {"w_consumer_pce": "Consumer PCE", "w_b2b_tech": "B2B Tech/IP",
              "w_industrials_gfcf": "Industrials/GFCF", "w_other": "Other (Fin/RE/Util/HC)"}
    out["dominant_bucket"] = out[WC].idxmax(axis=1).map(labels)
    outdir = OUT / "russell2000_multifactor"
    outdir.mkdir(parents=True, exist_ok=True)
    out.to_csv(outdir / "russell2000_multifactor_macro_company_ai_fallback.csv", index=False, float_format="%.8f")
    m = out["status"] == "OK"
    w = out.loc[m, "weight_pct"].to_numpy(float)
    b = base.loc[m].reset_index(drop=True)
    n = out.loc[m].reset_index(drop=True)
    n_changed = int((neww["source"] == "ai_fallback").sum())
    w_changed = float(neww.loc[neww["source"] == "ai_fallback", "weight_pct"].sum())
    summary = {
        "group": "Russell 2000 (TV-expanded + AI fallback)",
        "n_changed": n_changed,
        "weight_changed_pct": w_changed,
        "n_companies": int(m.sum()),
        "weight_pct": float(w.sum()),
        "baseline_weighted_delta_5y_pp": wavg(b["delta_5y"], w) * 100,
        "variant_weighted_delta_5y_pp": wavg(n["delta_5y"], w) * 100,
        "change_5y_pp": (wavg(n["delta_5y"], w) - wavg(b["delta_5y"], w)) * 100,
        "baseline_weighted_delta_10y_pp": wavg(b["delta_10y"], w) * 100,
        "variant_weighted_delta_10y_pp": wavg(n["delta_10y"], w) * 100,
        "change_10y_pp": (wavg(n["delta_10y"], w) - wavg(b["delta_10y"], w)) * 100,
        "variant_weighted_forecast_5y_pct": wavg(n["g_forecast"], w) * 100,
        "variant_weighted_implied_5y_pct": wavg(n["implied_5y"], w) * 100,
        "variant_weighted_implied_10y_pct": wavg(n["implied_10y"], w) * 100,
    }
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def recompute_msci_delta(mx_path: Path):
    from build_msci_world_geo_exposure import BETAS, BLOCKS, COUNTRY_TO_BLOCK, DRIVERS
    g = pd.read_csv(ROOT / "results/msci_world/msci_world_geo_company.csv").reset_index(drop=True)
    blocks = pd.read_csv(ROOT / "results/msci_world/geo_macro_blocks.csv").set_index("block")
    fx = pd.read_csv(ROOT / "results/msci_world/geo_reporting_ccy_fx.csv")
    fxmap = {c: (float(r["fx_drift_5y"]), float(r["fx_drift_10y"])) for c, r in zip(fx["currency"].str.upper(), fx.to_dict("records"))}
    old_map = {}
    for _, r in g.iterrows():
        wv = []
        for d in DRIVERS:
            v = pd.to_numeric(r[f"geo_bw_{d}"], errors="coerce")
            wv.append(float(v) if np.isfinite(v) else 0.0)
        sw = sum(wv)
        old_map[int(r["xls_row_id"])] = [v / sw for v in wv] if sw > 0 else [0.0, 0.0, 0.0, 1.0]
    mx = pd.read_csv(mx_path, dtype={"xls_row_id": str})
    mx["xls_row_id"] = pd.to_numeric(mx["xls_row_id"], errors="coerce")
    mx = mx.dropna(subset=["xls_row_id"]).drop_duplicates("xls_row_id")
    mx["xls_row_id"] = mx["xls_row_id"].astype(int)
    changed_ids = set(mx.loc[mx["business_mix_source"].eq("ai_fallback"), "xls_row_id"].astype(int))
    newmap = mx.set_index("xls_row_id")
    bmap = {d: blocks[f"{d}_usd_5y"].to_dict() for d in DRIVERS}
    bmap10 = {d: blocks[f"{d}_usd_10y"].to_dict() for d in DRIVERS}

    def to_rep(x, drift):
        return (1.0 + x) * (1.0 + drift) - 1.0

    new_rows = []
    old_check = []
    for _, r in g.iterrows():
        rid = int(r["xls_row_id"])
        home = r.get("home_block") if isinstance(r.get("home_block"), str) and r.get("home_block") in BLOCKS else COUNTRY_TO_BLOCK.get(str(r.get("country_iso3", "")), "REST_WORLD")
        gw = {b: float(r.get(f"geo_{b}", 0.0) or 0.0) for b in BLOCKS}
        if sum(gw.values()) <= 0:
            gw = {b: (1.0 if b == home else 0.0) for b in BLOCKS}
        else:
            gw = {b: v / sum(gw.values()) for b, v in gw.items()}
        wi_old = old_map.get(rid, [0.0, 0.0, 0.0, 1.0])
        if rid in changed_ids:
            wi_new = [float(newmap.loc[rid, c]) for c in WC]
            sw = sum(wi_new)
            wi_new = [v / sw for v in wi_new] if sw > 0 else [0.0, 0.0, 0.0, 1.0]
        else:
            wi_new = wi_old
        ccy = str(r.get("reporting_ccy", "") or "USD").upper()
        drift = fxmap.get(ccy, (0.0, 0.0))
        o = {"xls_row_id": rid, "changed": bool(rid in changed_ids)}
        for h, bi, dr in (("5y", bmap, drift[0]), ("10y", bmap10, drift[1])):
            geo_g = {}
            home_g = {}
            for d in DRIVERS:
                geo_g[d] = sum(gw[b] * to_rep(float(bi[d][b]), dr) for b in BLOCKS)
                home_g[d] = to_rep(float(bi[d][home]), dr)
            base_fc = float(r[f"forecast_{h}"]) if np.isfinite(r[f"forecast_{h}"]) else np.nan
            fc_new = base_fc + sum(wi_new[j] * BETAS[d] * (geo_g[d] - home_g[d]) for j, d in enumerate(DRIVERS))
            fc_old = base_fc + sum(wi_old[j] * BETAS[d] * (geo_g[d] - home_g[d]) for j, d in enumerate(DRIVERS))
            imp = float(r[f"implied_{h}"]) if np.isfinite(r[f"implied_{h}"]) else np.nan
            o[f"geo_forecast_{h}_old_check"] = fc_old
            o[f"geo_forecast_{h}_ai"] = fc_new
            o[f"geo_delta_{h}_ai"] = imp - fc_new if np.isfinite(imp) and np.isfinite(fc_new) else np.nan
            stored = float(r[f"geo_forecast_{h}"]) if np.isfinite(r[f"geo_forecast_{h}"]) else np.nan
            if np.isfinite(stored) and np.isfinite(fc_old):
                old_check.append(abs(fc_old - stored))
        new_rows.append(o)
    add = pd.DataFrame(new_rows)
    g2 = pd.concat([g, add], axis=1)
    max_check = float(max(old_check)) if old_check else np.nan
    solved = g2["geo_delta_5y_ai"].notna() & g2["geo_delta_5y"].notna()
    w = g2.loc[solved, "weight_pct"].to_numpy(float)
    summary = {
        "method": "Index-Geändertes Geo-Delta aus vorhandenen Block-/FX-Daten; Business-Gewichte der 24 Legacy-Titel durch KI-Vektoren ersetzt",
        "validation_max_abs_old_forecast_diff": max_check,
        "n_solved": int(solved.sum()),
        "weight_solved_pct": float(w.sum()),
        "baseline_geo_forecast_5y_pct": wavg(g2.loc[solved, "geo_forecast_5y"], w) * 100,
        "variant_geo_forecast_5y_pct": wavg(g2.loc[solved, "geo_forecast_5y_ai"], w) * 100,
        "baseline_geo_delta_5y_pp": wavg(g2.loc[solved, "geo_delta_5y"], w) * 100,
        "variant_geo_delta_5y_pp": wavg(g2.loc[solved, "geo_delta_5y_ai"], w) * 100,
        "change_5y_pp": (wavg(g2.loc[solved, "geo_delta_5y_ai"], w) - wavg(g2.loc[solved, "geo_delta_5y"], w)) * 100,
        "baseline_geo_forecast_10y_pct": wavg(g2.loc[solved, "geo_forecast_10y"], w) * 100,
        "variant_geo_forecast_10y_pct": wavg(g2.loc[solved, "geo_forecast_10y_ai"], w) * 100,
        "baseline_geo_delta_10y_pp": wavg(g2.loc[solved, "geo_delta_10y"], w) * 100,
        "variant_geo_delta_10y_pp": wavg(g2.loc[solved, "geo_delta_10y_ai"], w) * 100,
        "change_10y_pp": (wavg(g2.loc[solved, "geo_delta_10y_ai"], w) - wavg(g2.loc[solved, "geo_delta_10y"], w)) * 100,
        "n_changed_titles": int(len(changed_ids & set(g["xls_row_id"].astype(int)))),
    }
    outdir = OUT / "msci_world_geo"
    outdir.mkdir(parents=True, exist_ok=True)
    out_cols = ["xls_row_id", "symbol", "name", "sector", "weight_pct", "changed", "forecast_5y", "forecast_10y",
                "implied_5y", "implied_10y", "geo_forecast_5y", "geo_forecast_5y_ai", "geo_delta_5y",
                "geo_delta_5y_ai", "geo_forecast_10y", "geo_forecast_10y_ai", "geo_delta_10y",
                "geo_delta_10y_ai"]
    g2[out_cols].to_csv(outdir / "msci_world_geo_ai_fallback_company.csv", index=False, float_format="%.8f")
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ai = pd.read_csv(ROOT / "results/ai_fallback_classification/fallback_ai_weights.csv")
    ai["id"] = ai["id"].astype(str)
    sp_path, sp_n, sp_w, sp_total = build_sp500(ai)
    ru_path, ru_n, ru_w, ru_total = build_russell(ai)
    mx_path, mx_n, mx_w, mx_total = build_msci(ai)
    print(f"Manifeste: S&P {sp_n}/{sp_total} ({sp_w:.2f} %), Russell TV+AI {ru_n}/{ru_total} ({ru_w:.2f} %), MSCI {mx_n}/{mx_total} ({mx_w:.2f} %)", flush=True)

    # S&P: bestehendes Multi-Faktor-Skript mit Varianten-Manifest und eigenem Output-Ordner
    sp_out = OUT / "sp500_multifactor"
    cmd = [sys.executable, str(SCRIPTS / "build_sp500_multifactor_macro_delta.py"),
           "--weights-manifest", str(sp_path), "--out-dir", str(sp_out)]
    subprocess.run(cmd, check=True, cwd=str(ROOT))
    sp_sum = pd.read_csv(sp_out / "sp500_multifactor_macro_summary.csv")
    sp_main = sp_sum[(sp_sum["group"] == "S&P 500") & (sp_sum["scenario"] == "5pct")].iloc[0]
    sp_base = pd.read_csv(ROOT / "results/multifactor_macro/sp500_multifactor_macro_summary.csv")
    sp_b = sp_base[(sp_base["group"] == "S&P 500") & (sp_base["scenario"] == "5pct")].iloc[0]
    sp_beta_new = pd.read_csv(sp_out / "multifactor_macro_betas.csv")
    sp_beta_new = sp_beta_new[sp_beta_new["used_in_model"].astype(bool)].set_index("macro_factor")["beta_fe"].astype(float).to_dict()
    sp_beta_base = pd.read_csv(ROOT / "results/multifactor_macro/multifactor_macro_betas.csv")
    sp_beta_base = sp_beta_base[sp_beta_base["used_in_model"].astype(bool)].set_index("macro_factor")["beta_fe"].astype(float).to_dict()
    sp_summary = {
        "n_changed": sp_n, "weight_changed_pct": float(sp_w),
        "baseline_betas": sp_beta_base, "variant_betas": sp_beta_new,
        "baseline_weighted_delta_5y_pp": float(sp_b["weighted_delta_5y"]) * 100,
        "variant_weighted_delta_5y_pp": float(sp_main["weighted_delta_5y"]) * 100,
        "change_5y_pp": (float(sp_main["weighted_delta_5y"]) - float(sp_b["weighted_delta_5y"])) * 100,
        "baseline_weighted_delta_10y_pp": float(sp_b["weighted_delta_10y"]) * 100,
        "variant_weighted_delta_10y_pp": float(sp_main["weighted_delta_10y"]) * 100,
        "change_10y_pp": (float(sp_main["weighted_delta_10y"]) - float(sp_b["weighted_delta_10y"])) * 100,
        "variant_weighted_forecast_5y_pct": float(sp_main["weighted_g_forecast"]) * 100,
        "variant_weighted_implied_5y_pct": float(sp_main["weighted_implied_5y"]) * 100,
        "variant_weighted_implied_10y_pct": float(sp_main["weighted_implied_10y"]) * 100,
    }
    (sp_out / "summary.json").write_text(json.dumps(sp_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    ru_summary = recompute_russell_delta(ru_path)
    mx_summary = recompute_msci_delta(mx_path)

    allsum = {"sp500": sp_summary, "russell2000": ru_summary, "msci_world": mx_summary}
    (OUT / "summary.json").write_text(json.dumps(allsum, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# KI-Fallback-Varianten: Manifeste und neu gerechnete Index-Deltas",
        "",
        "Stand: 20. Dezember 2026 · Datenstand: 20. Dezember 2026 · Keine Anlageberatung.",
        "",
        "Die KI-Vektoren aus `results/ai_fallback_classification/fallback_ai_weights.csv` sind in Varianten-Manifeste eingebaut; die Baseline-Manifeste und -Ergebnisse bleiben unverändert. Die nachgelagerten Multi-Faktor-/Geo-Modelle wurden mit den Varianten neu gerechnet.",
        "",
        "## Manifeste",
        "",
        "| Quelle | Variante | Ersetzte Titel | Gewicht ersetzt (%) |",
        "|---|---|---:|---:|",
        f"| S&P 500 | `data/manifests/sp500_segment_macro_weights_ai_fallback.csv` | {sp_n} | {sp_w:.2f} |",
        f"| Russell 2000 (TV-expanded) | `data/manifests/russell2000_tv_business_mix_ai_fallback.csv` | {ru_n} | {ru_w:.2f} |",
        f"| MSCI World (TV-Business) | `data/manifests/msci_world_tv_business_mix_ai_fallback.csv` | {mx_n} | {mx_w:.2f} |",
        "",
        "## Neu gerechnete Indexergebnisse",
        "",
        "| Quelle | Kennzahl | Baseline | KI-Variante | Differenz |",
        "|---|---|---:|---:|---:|",
        f"| S&P 500 | Delta 5J gewichtet (pp) | {sp_summary['baseline_weighted_delta_5y_pp']:.3f} | {sp_summary['variant_weighted_delta_5y_pp']:.3f} | {sp_summary['change_5y_pp']:+.4f} |",
        f"| S&P 500 | Delta 10J gewichtet (pp) | {sp_summary['baseline_weighted_delta_10y_pp']:.3f} | {sp_summary['variant_weighted_delta_10y_pp']:.3f} | {sp_summary['change_10y_pp']:+.4f} |",
        f"| Russell 2000 | Delta 5J gewichtet (pp) | {ru_summary['baseline_weighted_delta_5y_pp']:.3f} | {ru_summary['variant_weighted_delta_5y_pp']:.3f} | {ru_summary['change_5y_pp']:+.4f} |",
        f"| Russell 2000 | Delta 10J gewichtet (pp) | {ru_summary['baseline_weighted_delta_10y_pp']:.3f} | {ru_summary['variant_weighted_delta_10y_pp']:.3f} | {ru_summary['change_10y_pp']:+.4f} |",
        f"| MSCI World | Geo-Prognose 5J gewichtet (%) | {mx_summary['baseline_geo_forecast_5y_pct']:.4f} | {mx_summary['variant_geo_forecast_5y_pct']:.4f} | {mx_summary['variant_geo_forecast_5y_pct'] - mx_summary['baseline_geo_forecast_5y_pct']:+.4f} |",
        f"| MSCI World | Geo-Delta 5J gewichtet (pp) | {mx_summary['baseline_geo_delta_5y_pp']:.4f} | {mx_summary['variant_geo_delta_5y_pp']:.4f} | {mx_summary['change_5y_pp']:+.4f} |",
        f"| MSCI World | Geo-Delta 10J gewichtet (pp) | {mx_summary['baseline_geo_delta_10y_pp']:.4f} | {mx_summary['variant_geo_delta_10y_pp']:.4f} | {mx_summary['change_10y_pp']:+.4f} |",
        "",
        f"MSCI-Validierung: Nachbildung der alten Geo-Prognose aus Blöcken/FX weicht maximal {mx_summary['validation_max_abs_old_forecast_diff']:.2e} von der gespeicherten Baseline ab ({mx_summary['n_solved']} gelöste Titel, {mx_summary['weight_solved_pct']:.3f} % Gewicht).",
        "",
        f"S&P-Betas (neue Gewichtung, inkl. neuer Stichprobe): " + ", ".join(
            f"{k} {sp_summary['baseline_betas'][k]:.4f} -> {sp_summary['variant_betas'][k]:.4f}" for k in sorted(sp_summary["variant_betas"])
        ) + ".",
        "",
        "## Dateien",
        "",
        "- Skript: `scripts/build_ai_fallback_variants.py`",
        "- Manifeste: `data/manifests/sp500_segment_macro_weights_ai_fallback.csv`, `data/manifests/russell2000_tv_business_mix_ai_fallback.csv`, `data/manifests/msci_world_tv_business_mix_ai_fallback.csv`",
        "- Ergebnisse: `results/ai_fallback_variants/` (`summary.json`, `sp500_multifactor/`, `russell2000_multifactor/`, `msci_world_geo/`)",
        "- Einzel-Ticker-Abfrage: `python3 scripts/classify_fallback_companies_ai.py --single <TICKER>`",
        "",
        "## Grenzen",
        "",
        "- Die KI-Vektoren basieren auf Firmenname, Ticker, GICS-Sektor und ggf. TV-Labels, nicht auf Segmentumsätzen; es ist eine Schätzung.",
        "- S&P 500 wurde vollständig mit neuer Gewichtung neu geschätzt (inkl. gepoolter Betas und Alpha-Kalibrierung). Russell 2000 nutzt die unveränderten TV-expanded-Betas und kalibriert Alpha/Prognose/Delta neu. MSCI World wurde nur auf Index-Geo-Prognose/Delta neu gerechnet (keine Neuberechnung von CapEx/Evaluation).",
        "- Keine Anlageberatung.",
    ]
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(allsum, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
