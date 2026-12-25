#!/usr/bin/env python3
"""Russell 2000: Makro-Delta-Variante mit erweiterten TradingView-Segmentgewichten.

Liest die T41-Baseline-Unternehmensdatei und das erweiterte Gewichtsmanifest
(data/manifests/russell2000_tv_business_mix.csv), ersetzt die Gewichte fuer
Titel mit TradingView-Segmenten und rechnet Alpha, Prognose und Delta mit den
unveraenderten gepoolten Betas neu. Bestehende Baseline-Dateien bleiben
unveraendert.

Outputs:
- results/russell2000/russell2000_multifactor_macro_company_tv_expanded.csv
- results/russell2000/russell2000_multifactor_macro_summary_tv_expanded.csv
- results/russell2000/russell2000_multifactor_macro_report_tv_expanded.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE_COMPANY = ROOT / "results/russell2000/russell2000_multifactor_macro_company.csv"
BASE_REPORT = ROOT / "results/russell2000/russell2000_multifactor_macro_report.json"
BASE_COUNTRY = ROOT / "data/russell2000/consumer_ttm_drivers.csv"
EXPANDED = ROOT / "data/manifests/russell2000_tv_business_mix.csv"
OUT_DIR = ROOT / "results/russell2000"
OUT_COMPANY = OUT_DIR / "russell2000_multifactor_macro_company_tv_expanded.csv"
OUT_SUMMARY = OUT_DIR / "russell2000_multifactor_macro_summary_tv_expanded.csv"
OUT_REPORT = OUT_DIR / "russell2000_multifactor_macro_report_tv_expanded.json"
OUT_DOC = ROOT / "docs/russell2000_tv_business_mix.md"
WEIGHT_COLS = ["w_consumer_pce", "w_b2b_tech", "w_industrials_gfcf", "w_other"]
WEIGHT_LABELS = {
    "w_consumer_pce": "Consumer PCE", "w_b2b_tech": "B2B Tech/IP",
    "w_industrials_gfcf": "Industrials/GFCF", "w_other": "Other (Fin/RE/Util/HC)",
}


def wavg(v, w):
    v = np.asarray(v, float); w = np.asarray(w, float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    return float(np.average(v[ok], weights=w[ok])) if ok.any() else np.nan


def main() -> int:
    base = pd.read_csv(BASE_COMPANY)
    base["ticker"] = base["ticker"].astype(str)
    exp = pd.read_csv(EXPANDED)
    exp["ticker"] = exp["ticker"].astype(str)
    r = json.loads(BASE_REPORT.read_text(encoding="utf-8"))
    betas = {b["macro_factor"]: float(b["beta_fe"]) for b in r["betas_primary"] if b.get("primary") or b.get("used_in_model")}
    # fallbacks if primary flags missing
    if not betas:
        for b in r["betas_primary"]:
            betas.setdefault(b["macro_factor"], float(b["beta_fe"]))
    print("Betas:", betas, flush=True)

    ex = exp[["ticker", "source", "method", "w_consumer_pce", "w_b2b_tech",
              "w_industrials_gfcf", "w_other", "tv_coverage"]].rename(columns={
        "source": "segment_source_expanded", "method": "segment_method_expanded",
        **{c: c + "_exp" for c in WEIGHT_COLS}, "tv_coverage": "tv_coverage_exp"})
    out = base.merge(ex, on="ticker", how="left")
    for c in WEIGHT_COLS:
        out[c] = out[c + "_exp"].fillna(out[c])
    if out["segment_source_expanded"].isna().any():
        raise ValueError("Ticker-Abgleich Baseline/Expanded fehlgeschlagen")
    out["segment_source_expanded"] = out["segment_source_expanded"].fillna("gics_fallback")
    # Recompute exposures, alpha, forecasts and deltas from stored company means.
    for col in ["mean_rev_yoy", "mean_pce_yoy", "mean_ip_yoy", "mean_gfcf_yoy"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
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
    out["dominant_bucket"] = out[WEIGHT_COLS].idxmax(axis=1).map(WEIGHT_LABELS)
    solved = out["status"] == "OK"
    sw = float(out.loc[solved, "weight_pct"].sum())
    out["weight_frac"] = np.where(sw > 0, out["weight_pct"] / sw, np.nan)
    out["weight_norm_pct"] = out["weight_frac"] * 100.0
    out["contribution_5y_pp"] = out["weight_norm_pct"] * out["delta_5y"]
    out["contribution_10y_pp"] = out["weight_norm_pct"] * out["delta_10y"]
    # Temporäre Merge-Spalten nicht im Ergebnis behalten.
    out = out.drop(columns=[c for c in out.columns if c.endswith("_exp")])
    out.to_csv(OUT_COMPANY, index=False, float_format="%.8f", encoding="utf-8-sig")

    def summarize(d, label):
        m = d["status"] == "OK"
        w = d.loc[m, "weight_pct"].to_numpy(float)
        imp5 = np.minimum(d.loc[m, "implied_5y"].to_numpy(float), 2.0)
        imp10 = np.minimum(d.loc[m, "implied_10y"].to_numpy(float), 2.0)
        # un-capped headline like T41
        imp5r = d.loc[m, "implied_5y"].to_numpy(float)
        imp10r = d.loc[m, "implied_10y"].to_numpy(float)
        gf = d.loc[m, "g_forecast"].to_numpy(float)
        d5 = imp5r - gf; d10 = imp10r - gf
        return {
            "group": label, "n_companies": int(m.sum()), "weight_pct": float(w.sum()),
            "weighted_implied_5y": wavg(imp5r, w), "weighted_g_forecast": wavg(gf, w),
            "weighted_delta_5y": wavg(d5, w), "weighted_implied_10y": wavg(imp10r, w),
            "weighted_delta_10y": wavg(d10, w), "median_delta_5y": float(np.nanmedian(d5)),
            "median_delta_10y": float(np.nanmedian(d10)),
            "share_delta_positive_5y": float(np.mean(d5 > 0)),
            "weighted_share_delta_positive_5y": float(np.sum(w[d5 > 0]) / np.sum(w)) if np.sum(w) else np.nan,
        }
    rows = [summarize(out, "Russell 2000 (TV-expanded)")]
    # baseline company file has same solved set; compute baseline headline using baseline forecast stored
    rows_base = [summarize(base, "Russell 2000 (T41 baseline)")] if "g_forecast" in base.columns else []
    # by source
    for src, g in out[out["status"] == "OK"].groupby("segment_source_expanded"):
        rows.append(summarize(g, f"source: {src}"))
    summary = pd.DataFrame(rows + rows_base)
    summary.to_csv(OUT_SUMMARY, index=False, float_format="%.6f", encoding="utf-8-sig")

    # Compare baseline vs expanded on same solved set
    comp_cols = ["ticker", "w_consumer_pce", "w_b2b_tech", "w_industrials_gfcf", "w_other",
                 "exposure_beta_pce", "exposure_beta_b2b", "exposure_beta_gfcf", "alpha_calibrated",
                 "g_forecast", "delta_5y", "delta_10y", "segment_source_expanded"]
    mcol = out["status"] == "OK"
    w = out.loc[mcol, "weight_pct"].to_numpy(float)
    base_d5 = base.loc[mcol, "delta_5y"].to_numpy(float)
    new_d5 = out.loc[mcol, "delta_5y"].to_numpy(float)
    base_d10 = base.loc[mcol, "delta_10y"].to_numpy(float)
    new_d10 = out.loc[mcol, "delta_10y"].to_numpy(float)
    changed = (out.loc[mcol, "segment_source_expanded"].to_numpy() == "tradingview_business")
    report = {
        "as_of": "2026-12-20",
        "variant": "TV-expanded segment weights (T41 baseline preserved)",
        "betas": betas,
        "coverage": {
            "baseline_segment_weight_pct": float(base.loc[base["method"] == "segments_api", "weight_pct"].sum()),
            "expanded_segment_weight_pct": float(out.loc[out["segment_source_expanded"].isin(["workbook_segments_api", "tradingview_business"]), "weight_pct"].sum()),
            "tradingview_companies": int((out["segment_source_expanded"] == "tradingview_business").sum()),
            "tradingview_weight_pct": float(out.loc[out["segment_source_expanded"] == "tradingview_business", "weight_pct"].sum()),
            "gics_fallback_companies": int((out["segment_source_expanded"] == "gics_fallback").sum()),
            "gics_fallback_weight_pct": float(out.loc[out["segment_source_expanded"] == "gics_fallback", "weight_pct"].sum()),
        },
        "headline": {
            "baseline": rows_base[0] if rows_base else None,
            "expanded": rows[0],
            "weighted_delta_5y_change_pp": float(wavg(new_d5, w) - wavg(base_d5, w)) * 100,
            "weighted_delta_10y_change_pp": float(wavg(new_d10, w) - wavg(base_d10, w)) * 100,
            "changed_weight_pct": float(out.loc[mcol, "weight_pct"].to_numpy()[changed].sum()),
        },
        "by_source": rows[1:],
    }
    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Append delta section to business mix report doc (idempotent: replace marker section if present).
    section = ["", "## Neuberechnung Makro-Delta (T41-Variante)", "",
               f"Die Variante ersetzt nur die Segmentgewichte bei {report['coverage']['tradingview_companies']} Titeln "
               f"({report['coverage']['tradingview_weight_pct']:.2f} % Rohgewicht) und rechnet Alpha/Prognose/Delta mit den unveränderten Betas neu. "
               "Die bestehende T41-Baseline bleibt unverändert.", "",
               "| Kennzahl | T41-Baseline | TV-erweitert | Differenz |", "|---|---:|---:|---:|"]
    b0 = rows_base[0] if rows_base else None
    e0 = rows[0]
    if b0:
        section += [
            f"| Segmentbasiertes Gewicht (%) | {report['coverage']['baseline_segment_weight_pct']:.2f} | {report['coverage']['expanded_segment_weight_pct']:.2f} | +{report['coverage']['expanded_segment_weight_pct'] - report['coverage']['baseline_segment_weight_pct']:.2f} |",
            f"| Implied 5J gewichtet (%) | {b0['weighted_implied_5y']*100:.3f} | {e0['weighted_implied_5y']*100:.3f} | {e0['weighted_implied_5y']*100-b0['weighted_implied_5y']*100:+.4f} |",
            f"| Prognose 5J gewichtet (%) | {b0['weighted_g_forecast']*100:.3f} | {e0['weighted_g_forecast']*100:.3f} | {e0['weighted_g_forecast']*100-b0['weighted_g_forecast']*100:+.4f} |",
            f"| Delta 5J gewichtet (pp) | {b0['weighted_delta_5y']*100:.3f} | {e0['weighted_delta_5y']*100:.3f} | {report['headline']['weighted_delta_5y_change_pp']:+.4f} |",
            f"| Delta 10J gewichtet (pp) | {b0['weighted_delta_10y']*100:.3f} | {e0['weighted_delta_10y']*100:.3f} | {report['headline']['weighted_delta_10y_change_pp']:+.4f} |",
        ]
    section += ["", "Dateien: `results/russell2000/russell2000_multifactor_macro_company_tv_expanded.csv`, "
                 "`russell2000_multifactor_macro_summary_tv_expanded.csv`, `russell2000_multifactor_macro_report_tv_expanded.json`."]
    if OUT_DOC.exists():
        txt = OUT_DOC.read_text(encoding="utf-8")
        marker = "\n## Neuberechnung Makro-Delta (T41-Variante)"
        if marker in txt:
            txt = txt.split(marker)[0].rstrip() + "\n"
        OUT_DOC.write_text(txt.rstrip() + "\n" + "\n".join(section) + "\n", encoding="utf-8")
    print(json.dumps(report["headline"], ensure_ascii=False, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
