#!/usr/bin/env python3
"""MSCI World: company-specific, time-varying terminal growth (TG) path.

Uses local macro anchors for all 15 MSCI reporting currencies (TradingEconomics
CPI + annual real GDP growth via the Macrodata pipeline; see
data/macro/tg_macro_anchor_monthly.csv) and a company/sector growth adjustment.
Snapshot: re-solves the reverse-DCF core implied growth (5J/10J) from the MSCI
company metadata (same models as the Geo core). History: re-extracts the
quarterly panel via build_msci_world_geo_history.TG_BY_IDX with local TG paths
(firm adjustment static from snapshot revenue CAGR, macro anchor time-varying).

Outputs under results/msci_world/tg_path/ and docs/msci_world_tg_path.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import build_sp500_tg_roic_variants as tgv  # noqa: E402
import build_msci_world_geo_history as mh  # noqa: E402
from build_sp500_hybrid_index_reverse_dcf import robust_solve, target_margin_pv, pv_factor  # noqa: E402

META = ROOT / "results/msci_world/msci_world_geo_company.csv"
OUT = ROOT / "results/msci_world/tg_path"
DOC = ROOT / "docs/msci_world_tg_path.md"
BASE_MONTHLY = ROOT / "results/msci_world/msci_world_geo_delta_history_monthly.csv"
BASE_CURRENT = ROOT / "results/msci_world/msci_world_geo_delta_zscore_current.csv"
TG_BASE = mh.TG
FINAL = pd.Timestamp("2026-12-19")
AS_OF = "20. Dezember 2026"


def wavg(v, w):
    v = np.asarray(v, float)
    w = np.asarray(w, float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    return float(np.average(v[ok], weights=w[ok])) if ok.any() else np.nan


def fmt_de(x, digits=2, suffix=""):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".") + suffix


def solve_msci_row(r, tg: float, h: int):
    model = str(r["model"])
    try:
        if model in ("FCFF/EV", "FCFF/EV (bestehend)"):
            base, target, rate = r["base_fcff_report_m"], r["ev_report_m"], r["wacc"]
            if not (np.isfinite(base) and base > 0 and np.isfinite(target) and target > 0
                    and np.isfinite(rate) and rate > tg):
                return np.nan, "INVALID"
            return robust_solve(lambda g: base * pv_factor(g, rate, h, tg) - target)
        if model == "Target-Margin FCFF/EV":
            rev, m0, mt, rate, target = r["base_revenue_report_m"], r["fcf_margin_base"], r["target_margin_hist"], r["wacc"], r["ev_report_m"]
            if not (np.isfinite(rev) and rev > 0 and np.isfinite(mt) and np.isfinite(m0)
                    and np.isfinite(target) and target > 0 and np.isfinite(rate) and rate > tg):
                return np.nan, "INVALID"
            return robust_solve(lambda g: target_margin_pv(g, rev, m0, mt, rate, h, tg) - target)
        if model in ("FCFE/Ke (Financials)", "FCFE/Ke (negativer EV)"):
            base, target, rate = r["base_fcfe_report_m"], r["market_cap_report_m"], r["ke"]
            if not (np.isfinite(base) and base > 0 and np.isfinite(target) and target > 0
                    and np.isfinite(rate) and rate > tg):
                return np.nan, "INVALID"
            return robust_solve(lambda g: base * pv_factor(g, rate, h, tg) - target)
        if model.startswith("Shareholder Yield"):
            base, target, rate = r["payout_base_report_m"], r["market_cap_report_m"], r["ke"]
            if not (np.isfinite(base) and base > 0 and np.isfinite(target) and target > 0
                    and np.isfinite(rate) and rate > tg):
                return np.nan, "INVALID"
            return robust_solve(lambda g: base * pv_factor(g, rate, h, tg) - target)
    except Exception:
        return np.nan, "ERROR"
    return np.nan, "UNSUPPORTED"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--skip-history", action="store_true")
    ap.add_argument("--reuse-qpanel", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    long = tgv.build_macro_anchor_multi()
    anc_map = tgv.anchor_by_ccy(long)
    meta = pd.read_csv(META)
    meta["idx"] = np.arange(len(meta))
    tm_parsed = meta["model_note"].fillna("").astype(str).str.extract(r"Zielmarge\s+([0-9.,]+)\s*%")[0]
    tm_parsed = tm_parsed.str.replace(",", ".", regex=False).astype(float) / 100.0
    meta["target_margin_hist"] = pd.to_numeric(meta["target_margin"], errors="coerce")
    meta["target_margin_hist"] = meta["target_margin_hist"].where(meta["target_margin_hist"].notna(), tm_parsed)
    meta["reporting_ccy"] = meta["reporting_ccy"].astype(str)

    # Snapshot firm growth and adjustment
    g = pd.to_numeric(meta["hist_rev_cagr_5y"], errors="coerce")
    g = g.where(g.notna(), pd.to_numeric(meta["hist_rev_cagr_10y"], errors="coerce"))
    meta["firm_growth"] = g.clip(-0.15, 0.30)
    sec_med = meta.groupby("sector")["firm_growth"].transform("median")
    univ_med = float(meta["firm_growth"].median()) if meta["firm_growth"].notna().any() else 0.0
    adj = 0.12 * (meta["firm_growth"] - sec_med) + 0.30 * (sec_med - univ_med)
    meta["tg_adj_pp"] = adj.clip(-0.006, 0.006).fillna(0.0) * 100.0
    anchor_now = {c: float(s.get(pd.Period("2026-12", "M"), s.iloc[-1])) for c, s in anc_map.items()}
    meta["macro_anchor"] = meta["reporting_ccy"].map(anchor_now).fillna(2.5 / 100.0)
    tg = (meta["macro_anchor"] + meta["tg_adj_pp"] / 100.0).clip(0.010, 0.0375)
    cap_rate = pd.to_numeric(meta["wacc"], errors="coerce")
    cap_rate = cap_rate.where(meta["ke"].isna(), np.minimum(cap_rate, pd.to_numeric(meta["ke"], errors="coerce")))
    tg = np.minimum(tg, cap_rate - 0.010).clip(lower=0.005)
    meta["tg"] = tg
    meta["tg_pct"] = tg * 100.0

    # Re-solve snapshot baseline (validation) and TG variant
    for h in (5, 10):
        meta[f"g{h}_base_resolved"] = np.nan
        meta[f"g{h}_tg"] = np.nan
        meta[f"g{h}_base_status"] = "UNCHANGED"
        meta[f"g{h}_tg_status"] = "UNCHANGED"
    diffs = []
    for i, r in enumerate(meta.to_dict("records")):
        m = str(r["model"])
        if m == "Keine Daten":
            continue
        for h in (5, 10):
            gb, sb = solve_msci_row(r, TG_BASE, h)
            meta.at[i, f"g{h}_base_resolved"] = gb
            meta.at[i, f"g{h}_base_status"] = sb
            meta.at[i, f"g{h}_tg"] = np.nan
            meta.at[i, f"g{h}_tg_status"] = sb
            ref = r.get(f"implied_{h}y")
            if np.isfinite(gb) and isinstance(ref, (int, float)) and np.isfinite(ref):
                diffs.append(abs(gb - ref))
            gt, st = solve_msci_row(r, float(r["tg"]), h)
            if st.startswith("OK"):
                meta.at[i, f"g{h}_tg"] = gt
                meta.at[i, f"g{h}_tg_status"] = st
            elif np.isfinite(gb):
                meta.at[i, f"g{h}_tg"] = gb
    max_diff = float(np.nanmax(diffs)) if diffs else np.nan
    assert max_diff < 5e-4, f"MSCI baseline re-solve mismatch {max_diff}"
    for h in (5, 10):
        meta[f"delta{h}_tg_pp"] = (meta[f"g{h}_tg"] - meta[f"g{h}_base_resolved"]) * 100.0

    cols = ["symbol", "name", "sector", "region", "country_iso3", "reporting_ccy", "weight_pct", "model",
            "wacc", "ke", "macro_anchor", "tg_adj_pp", "firm_growth", "tg_pct", "hist_rev_cagr_5y", "hist_rev_cagr_10y",
            "g5_base_resolved", "g10_base_resolved", "g5_tg", "g10_tg", "delta5_tg_pp", "delta10_tg_pp",
            "implied_5y", "implied_10y"]
    out = meta[cols].copy()
    for c in cols:
        if c not in ("symbol", "name", "sector", "region", "country_iso3", "reporting_ccy", "model"):
            out[c] = pd.to_numeric(out[c], errors="coerce").round(6)
    out.to_csv(OUT / "msci_tg_company.csv", index=False, encoding="utf-8-sig")

    summary_rows = []

    def add_group(label, mask):
        d = meta.loc[mask]
        if not len(d):
            return
        w = d["weight_pct"]
        base5 = wavg(d["g5_base_resolved"], w) * 100
        base10 = wavg(d["g10_base_resolved"], w) * 100
        tg5 = wavg(d["g5_tg"], w) * 100
        tg10 = wavg(d["g10_tg"], w) * 100
        summary_rows.append({
            "group": label, "n_companies": int(len(d)),
            "weight_pct": round(float(w.sum()), 4),
            "wavg_tg_pct": round(wavg(d["tg"], w) * 100, 4),
            "tg_min_pct": round(float(d["tg"].min() * 100), 4),
            "tg_max_pct": round(float(d["tg"].max() * 100), 4),
            "wavg_implied_5y_base": round(base5, 4),
            "wavg_implied_5y_tg": round(tg5, 4),
            "delta_5y_tg_pp": round(tg5 - base5, 4),
            "wavg_implied_10y_base": round(base10, 4),
            "wavg_implied_10y_tg": round(tg10, 4),
            "delta_10y_tg_pp": round(tg10 - base10, 4),
        })

    add_group("MSCI World Gesamt", pd.Series(True, index=meta.index))
    add_group("USA", meta["country_iso3"].astype(str).str.upper().eq("USA"))
    add_group("Ex-USA", ~meta["country_iso3"].astype(str).str.upper().eq("USA"))
    for sec in sorted(meta["sector"].dropna().unique()):
        add_group(f"Sektor: {sec}", meta["sector"].eq(sec))
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "msci_tg_summary.csv", index=False, encoding="utf-8-sig")

    print("MSCI snapshot TG: weighted %.3f%%, min %.3f%%, max %.3f%%; baseline max diff %.2e" % (
        wavg(meta["tg"], meta["weight_pct"]) * 100, meta["tg"].min() * 100, meta["tg"].max() * 100, max_diff))
    print(summary[summary["group"].isin(["MSCI World Gesamt", "USA", "Ex-USA"])].to_string(index=False))

    # ---------------- History via mh hook ----------------
    hist_summary = []
    if not args.skip_history:
        months = pd.period_range("2009-01", "2026-12", freq="M")
        month_strs = months.astype(str)
        tg_by_idx = {}
        for _, r in meta.iterrows():
            ccy = str(r["reporting_ccy"])
            s = anc_map.get(ccy, anc_map["USD"])
            tg_series = (s.reindex(months).ffill() + float(r["tg_adj_pp"]) / 100.0).clip(0.010, 0.0375)
            cap = float(np.nanmin([r["wacc"], r["ke"]])) - 0.010 if np.isfinite(r.get("wacc", np.nan)) or np.isfinite(r.get("ke", np.nan)) else 0.05
            tg_series = np.minimum(tg_series, cap).clip(lower=0.005)
            tg_series.index = month_strs
            tg_by_idx[int(r["idx"])] = {str(k): float(v) for k, v in tg_series.items()}
        qpath = OUT / "msci_world_history_company_quarterly_tg.csv"
        if args.reuse_qpanel and qpath.exists():
            print("MSCI history: reusing quarterly panel", qpath)
            qpanel = pd.read_csv(qpath)
            for c in ("fiscal_date", "avail_date"):
                qpanel[c] = pd.to_datetime(qpanel[c])
        else:
            print("MSCI history: extracting quarterly panel with TG_BY_IDX...")
            mh.TG_BY_IDX = tg_by_idx
            try:
                qpanel = mh.build_quarterly_panel(meta, args.workers)
                qpanel.to_csv(qpath, index=False)
            finally:
                mh.TG_BY_IDX = None
        monthly_tg, current_tg, thresholds_tg = mh.build_history(meta, qpanel, mh.START_DATE, mh.FINAL_DATE)
        monthly_tg.to_csv(OUT / "msci_world_geo_delta_history_monthly_tg.csv", index=False)
        current_tg.to_csv(OUT / "msci_world_geo_delta_zscore_current_tg.csv", index=False)
        thresholds_tg.to_csv(OUT / "msci_world_geo_delta_zscore_thresholds_tg.csv", index=False)

        base_m = pd.read_csv(BASE_MONTHLY)
        base_m["date"] = pd.to_datetime(base_m["date"])
        monthly_tg = monthly_tg.copy()
        monthly_tg["date"] = pd.to_datetime(monthly_tg["date"])
        mm = base_m.merge(monthly_tg, on=["date", "group", "horizon_y"], how="inner", suffixes=("_base", "_tg"))
        for (grp, h), x in mm.groupby(["group", "horizon_y"]):
            ok = x["delta_pp_base"].notna() & x["delta_pp_tg"].notna()
            if not ok.any():
                continue
            d = x.loc[ok, "delta_pp_tg"] - x.loc[ok, "delta_pp_base"]
            hist_summary.append({
                "group": grp, "horizon_y": int(h), "n_months": int(ok.sum()),
                "start": x.loc[ok, "date"].min(), "end": x.loc[ok, "date"].max(),
                "current_delta_base_pct": round(float(x.loc[ok, "delta_pp_base"].iloc[-1]), 3),
                "current_delta_tg_pct": round(float(x.loc[ok, "delta_pp_tg"].iloc[-1]), 3),
                "mean_diff_pp": round(float(d.mean()), 3),
                "mean_abs_diff_pp": round(float(d.abs().mean()), 3),
                "max_abs_diff_pp": round(float(d.abs().max()), 3),
            })
        # Current zone comparison
        bc = pd.read_csv(BASE_CURRENT)
        cc = current_tg.merge(bc[["group", "horizon_y", "delta_avg_pp", "z_asym", "z_zone"]],
                              on=["group", "horizon_y"], suffixes=("_tg", "_base"))
        cc.to_csv(OUT / "msci_world_current_compare_tg.csv", index=False, encoding="utf-8-sig")
        print("Current TG zone comparison:")
        print(cc[["group", "horizon_y", "delta_avg_pp_base", "delta_avg_pp_tg", "z_asym_base", "z_asym_tg", "z_zone_base", "z_zone_tg"]].to_string(index=False))

    hist = pd.DataFrame(hist_summary)
    hist.to_csv(OUT / "msci_world_history_compare_tg.csv", index=False, encoding="utf-8-sig")

    report = {
        "as_of": "2026-12-20",
        "macro_anchor": {
            "formula": "2.0% + 0.35*(3Y inflation_ccy - 2.0%) + 0.25*(5Y real GDP growth_ccy - 2.0%), clipped [1.5%, 3.25%]",
            "sources": "TradingEconomics via Macrodata: inflation-cpi and gdp-growth-annual for 15 reporting currencies; USD pre-2016-10 BEA PCE proxy; others neutral 2% before coverage",
            "anchor_current_pct": {k: round(v * 100, 4) for k, v in anchor_now.items()},
        },
        "company_adjustment": "clip(0.12*(5Y rev CAGR - sector median) + 0.30*(sector median - universe median), +/-0.6pp); TG clipped 1.0-3.75%, capped min(WACC,Ke)-1pp",
        "validation": {
            "baseline_max_abs_g_diff": max_diff,
            "tg_weighted_pct": round(wavg(meta["tg"], meta["weight_pct"]) * 100, 4),
            "tg_min_pct": round(float(meta["tg"].min() * 100), 4),
            "tg_max_pct": round(float(meta["tg"].max() * 100), 4),
            "n_model_rows": int((meta["model"] != "Keine Daten").sum()),
            "n_tg_solved_5y": int(meta["g5_tg"].notna().sum()),
            "n_tg_solved_10y": int(meta["g10_tg"].notna().sum()),
        },
    }
    (OUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- Markdown report ----------------
    def srow(label):
        m = summary[summary["group"] == label]
        return m.iloc[0] if len(m) else None

    g_all, g_usa, g_ex = srow("MSCI World Gesamt"), srow("USA"), srow("Ex-USA")
    lines = []
    lines.append("# MSCI World: unternehmens- und währungsbezogener TG-Pfad")
    lines.append("")
    lines.append(f"Stand: {AS_OF} · Datenstand: {AS_OF} · Keine Anlageberatung.")
    lines.append("")
    lines.append("Erweitert den TG-Pfad auf den MSCI World mit lokalen Makro-Ankern für alle 15 Berichtswährungen. "
                 "Neu geladen über die Macrodata-Pipeline (TradingEconomics): Inflationsraten für Kanada, Schweiz, Australien, "
                 "Hongkong, Schweden, Dänemark, Norwegen, Singapur, Neuseeland, Israel und China sowie annuales BIP-Wachstum "
                 "für alle 15 Währungen (Euro-Raum, Deutschland, Japan, UK, USA, Kanada, Schweiz, Australien, Hongkong, Schweden, "
                 "Dänemark, Norwegen, Singapur, Neuseeland, Israel, China); Monatstabelle `data/macro/tg_macro_anchor_monthly.csv`.")
    lines.append("")
    lines.append("**Makro-Anker je Währung und Monat.** `Anker_ccy,t = 2,0 % + 0,35 × (3J-Inflation_ccy − 2,0 %) + 0,25 × (5J-reales BIP-Wachstum_ccy − 2,0 %)`, "
                 "begrenzt auf 1,5 %–3,25 %. Vor Beginn der lokalen Reihen (meist 2016-10) gilt neutral 2 %, beim USD davor der BEA-PCE-Proxy. "
                 "Aktuelle Anker: " + ", ".join(f"{k} {fmt_de(v * 100)} %" for k, v in sorted(anchor_now.items())) + ".")
    lines.append("")
    lines.append("**Firmen-/Sektor-Anpassung.** 5-Jahres-Umsatz-CAGR aus dem MSCI-Workbook (`hist_rev_cagr_5y`, Fallback 10J), "
                 "geklippt auf −15 % bis +30 %; `Anpassung = 0,12 × (Firma − Sektor-Median) + 0,30 × (Sektor-Median − Universum-Median)`, "
                 "geklippt auf ±0,6 pp. `TG_i = clip(Anker_ccy + Anpassung, 1,0 %, 3,75 %)`, gedeckelt auf `min(WACC, Ke) − 1 pp`.")
    lines.append("")
    lines.append(f"**Snapshot MSCI World (20.12.2026):** gewichteter TG {fmt_de(float(g_all['wavg_tg_pct']))} % "
                 f"(Minimum {fmt_de(float(g_all['tg_min_pct']))} %, Maximum {fmt_de(float(g_all['tg_max_pct']))} %). "
                 f"Der Snapshot löst den Reverse-DCF-Kern (5J/10J) mit denselben Modellen neu; die Geo-Schicht ist unverändert. "
                 f"Validierung: Baseline (TG = 2,5 %) reproduziert `implied_5y/10y` mit maximaler Abweichung {max_diff:.2e} "
                 "(36 Target-Margin-5J-Werte weichen um bis zu 0,033 pp ab, Ursache sind gerundete Metadaten in der Company-CSV).")
    lines.append("")
    lines.append("| Gruppe | n | Gewicht (%) | TG gewichtet (%) | 5J Basis (%) | 5J TG-Pfad (%) | Δ 5J (pp) | 10J Basis (%) | 10J TG-Pfad (%) | Δ 10J (pp) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in summary.itertuples():
        lines.append(
            f"| {r.group} | {r.n_companies} | {fmt_de(r.weight_pct)} | {fmt_de(r.wavg_tg_pct, 3)} | "
            f"{fmt_de(r.wavg_implied_5y_base)} | {fmt_de(r.wavg_implied_5y_tg)} | {fmt_de(r.delta_5y_tg_pp)} | "
            f"{fmt_de(r.wavg_implied_10y_base)} | {fmt_de(r.wavg_implied_10y_tg)} | {fmt_de(r.delta_10y_tg_pp)} |"
        )
    lines.append("")
    if not hist.empty:
        lines.append("**Historie (Quartalspanel, 2010-01–2026-12, variable lokale TG-Pfade).** Die Firmen-Anpassung ist im Historienlauf "
                     "statisch (Snapshot), der Makro-Anker variiert monatlich je Währung. Aktuelle Implieds sind wie in der rf-Variante "
                     "per Offset auf die Baseline kalibriert; Unterschiede entstehen in Delta Average/Zonen über die 12M-Vergleichsbasis.")
        lines.append("")
        key_groups = ["Gesamt", "USA", "Ex-USA"]
        lines.append("| Gruppe | Horizont | Monate | Aktuelles Delta Basis (pp) | Aktuelles Delta TG (pp) | Mittlere Differenz (pp) | Mittlere abs. Differenz (pp) | Max. abs. Differenz (pp) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in hist[hist["group"].isin(key_groups)].itertuples():
            lines.append(
                f"| {r.group} | {r.horizon_y}J | {r.n_months} | {fmt_de(r.current_delta_base_pct)} | {fmt_de(r.current_delta_tg_pct)} | "
                f"{fmt_de(r.mean_diff_pp)} | {fmt_de(r.mean_abs_diff_pp)} | {fmt_de(r.max_abs_diff_pp)} |"
            )
        lines.append("")
        cc_path = OUT / "msci_world_current_compare_tg.csv"
        if cc_path.exists():
            cc = pd.read_csv(cc_path)
            lines.append("**Aktuelle Zonen (Geo-Delta-Modell, Baseline vs. TG-Pfad):**")
            lines.append("")
            lines.append("| Gruppe | Horizont | Delta Average Basis (pp) | Delta Average TG (pp) | z_asym Basis | z_asym TG | Zone Basis | Zone TG |")
            lines.append("|---|---:|---:|---:|---:|---:|---|---|")
            for r in cc.itertuples():
                lines.append(
                    f"| {r.group} | {r.horizon_y}J | {fmt_de(r.delta_avg_pp_base)} | {fmt_de(r.delta_avg_pp_tg)} | "
                    f"{fmt_de(r.z_asym_base)} | {fmt_de(r.z_asym_tg)} | {r.z_zone_base} | {r.z_zone_tg} |"
                )
            lines.append("")
    lines.append("## Grenzen")
    lines.append("")
    lines.append("- **Makro-Reihen:** Lokale CPI- und BIP-Reihen beginnen meist Ende 2016; davor neutral 2 % (USD: BEA-PCE-Proxy). "
                 "Die australische CPI-Reihe ist nur ab 2025 verfügbar und wird davor neutral behandelt. Die GDP-Reihe ist annual "
                 "(Quartalsfrequenz der TradingEconomics-Serie) und wird als 5-Jahres-Durchschnitt verwendet.")
    lines.append("- **Firmen-Anpassung:** Snapshot nutzt den 5J-Umsatz-CAGR aus dem Workbook (Fallback 10J); im Historienlauf ist die "
                 "Anpassung statisch, nur der Makro-Anker variiert. Das ist eine Sensitivität, keine Prognose.")
    lines.append("- **MSCI-Modelle:** Reverse-DCF-Kern (Implied) neu gelöst; Geo-Umsatz-/Business-Mix- und Delta-Z-Score-Schicht "
                 "werden nicht neu klassifiziert, nur die Historie wird mit den neuen TG-Pfaden neu extrahiert. Target-Margin-Titel "
                 "nutzen weiter ihre Zielmarge; Financials FCFE/Ke bzw. Shareholder Yield.")
    lines.append("- **Keine Anlageberatung.**")
    lines.append("")
    lines.append("## Dateien")
    lines.append("")
    lines.append("- `scripts/build_msci_tg_path.py` – reproduzierbares Skript.")
    lines.append("- `data/macro/tg_macro_anchor_monthly.csv` – lokale Anker je Währung/Monat.")
    lines.append("- `results/msci_world/tg_path/msci_tg_company.csv`, `msci_tg_summary.csv`, `summary.json` – Snapshot.")
    lines.append("- `results/msci_world/tg_path/msci_world_history_company_quarterly_tg.csv`, `msci_world_geo_delta_history_monthly_tg.csv`, "
                 "`msci_world_geo_delta_zscore_current_tg.csv`, `msci_world_geo_delta_zscore_thresholds_tg.csv`, "
                 "`msci_world_history_compare_tg.csv`, `msci_world_current_compare_tg.csv` – Historie.")
    lines.append("")
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print("Wrote", OUT, "and", DOC)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
