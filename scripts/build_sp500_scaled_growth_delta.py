#!/usr/bin/env python3
"""S&P 500: vollständige individuelle Wachstumsrate aus Geschäftsmix-Gewichten
(geskalierte Methode) und Delta = Reverse-DCF-Implied-FCF-g minus Prognose.

Je Unternehmen i und Horizont h in {5, 10}:
  g_i,h = w_consumer_pce,i * g_PCE,h
        + w_b2b_tech,i     * g_B2B,h
        + w_industrials_gfcf,i * g_IND,h
        + w_other,i        * g_OTHER(i),h
  Delta_i,h = Implied_FCF_g_i,h - g_i,h
  Beitrag_i,h = (SPX-Gewicht_i / 100) * Delta_i,h   (in Prozentpunkten)

Die Gewichte summieren je Titel auf 1 -> volle Abdeckung (kein Rest ohne Proxy).
Proxy-Forward-Raten (3J-Log-Trend, Decay 0,95/q, Saisonfaktoren, 40Q, Basis 2026Q3):
- Consumer PCE: BEA PCE total (T20305-Q, Linie 1)
- B2B Tech/IP: BEA IP Products (T10505-Q, Linie 37)
- Industrials/GFCF: Sektor-Proxy US Industrial Production (build_sector_macro_proxies)
- Other: nach GICS-Sektor Financials -> BANKS, Utilities -> UTILITIES,
  Health Care -> HEALTH_CARE, Real Estate -> REAL_ESTATE (BEA PCE Housing, Linie 29);
  übrige Sektoren -> OTHER_BROAD (mit w_other gewichteter Mix der vier Other-Proxys)

SPX-Marktkapitalisierungsskalierung: Indexgewicht `weight_norm_pct` (Summe 100,
bereits um Mehrfachaktienklassen wie GOOG/GOOGL bereinigt). Die rohe
`market_cap_usd_m` wird nur als Referenz mitgeführt, weil sie Alphabet doppelt zählt.

Outputs unter results/sp500/scaled_growth_delta/:
- bucket_proxy_forward.csv
- sp500_scaled_growth_company.csv
- sp500_scaled_growth_summary.csv
- sp500_scaled_growth_top_contributors.csv
- sp500_scaled_growth_report.json
Doku: docs/sp500_scaled_growth_delta.md

Run:
  python3 scripts/build_sp500_scaled_growth_delta.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from build_sector_macro_proxies import forecast_path  # noqa: E402

SP_MF = ROOT / "results/multifactor_macro/sp500_multifactor_macro_company.csv"
SP_HY = ROOT / "results/sp500/sp500_hybrid_index_company.csv"
MACRO_Q = ROOT / "results/multifactor_macro/macro_drivers_quarterly.csv"
BEA2 = ROOT / "data/macro/BEA_Section2All_xls.xlsx"
SECTOR_SUMMARY = ROOT / "results/sector_macro_proxies/sector_macro_proxy_summary.csv"
OUT_DIR = ROOT / "results/sp500/scaled_growth_delta"
DOC_PATH = ROOT / "docs/sp500_scaled_growth_delta.md"

W4 = ["w_consumer_pce", "w_b2b_tech", "w_industrials_gfcf", "w_other"]
WEIGHT_LABELS = {
    "w_consumer_pce": "Consumer PCE",
    "w_b2b_tech": "B2B Tech/IP",
    "w_industrials_gfcf": "Industrials/GFCF",
    "w_other": "Other (Fin/RE/Util/HC)",
}
OTHER_BY_SECTOR = {
    "Financials": "BANKS",
    "Utilities": "UTILITIES",
    "Health Care": "HEALTH_CARE",
    "Real Estate": "REAL_ESTATE",
}


def load_quarterly_column(col: str) -> pd.Series:
    q = pd.read_csv(MACRO_Q)
    q["period"] = pd.PeriodIndex(q["quarter"], freq="Q")
    s = pd.Series(pd.to_numeric(q[col], errors="coerce").to_numpy(float), index=q["period"]).dropna()
    return s.sort_index()


def load_bea_line(line: str) -> pd.Series:
    wb = openpyxl.load_workbook(BEA2, read_only=True, data_only=True)
    ws = wb["T20305-Q"]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()
    hdr = rows[7]
    qcols = [(j, str(x).strip()) for j, x in enumerate(hdr)
             if isinstance(x, str) and re.fullmatch(r"\d{4}Q[1-4]", str(x).strip())]
    idx = pd.PeriodIndex([qq for _, qq in qcols], freq="Q")
    for r in rows[8:]:
        if r and str(r[0]).strip() == line:
            vals = []
            for j, _ in qcols:
                try:
                    vals.append(float(r[j]))
                except (TypeError, ValueError):
                    vals.append(np.nan)
            return pd.Series(vals, index=idx, dtype=float).dropna().sort_index()
    raise ValueError(f"BEA-Linie {line} nicht gefunden")


def path_info(s: pd.Series) -> dict:
    f, info = forecast_path(s, s.index[-1])
    return info


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sp = pd.read_csv(SP_MF)
    hy = pd.read_csv(SP_HY)[["ticker", "market_cap_usd_m"]].drop_duplicates("ticker")
    sp = sp.merge(hy, on="ticker", how="left")
    if sp["market_cap_usd_m"].isna().any():
        raise ValueError("Market Cap fehlt für einige Ticker")
    for c in W4:
        sp[c] = pd.to_numeric(sp[c], errors="coerce").fillna(0.0)
    wsum = sp[W4].sum(axis=1)
    if (wsum - 1.0).abs().max() > 1e-6:
        raise ValueError(f"Gewichtssumme weicht von 1 ab: max {float((wsum - 1.0).abs().max())}")

    # ------------------------------------------------------------------
    # Proxy-Forward-Raten
    # ------------------------------------------------------------------
    info_pce = path_info(load_quarterly_column("pce"))
    info_b2b = path_info(load_quarterly_column("ip_products"))
    info_re = path_info(load_bea_line("29"))

    sec = pd.read_csv(SECTOR_SUMMARY).set_index("proxy_key")
    required = ["INDUSTRIALS", "BANKS", "UTILITIES", "HEALTH_CARE"]
    missing = [k for k in required if k not in sec.index]
    if missing:
        raise FileNotFoundError(f"Sektor-Proxy-Summary fehlt/inkomplett: {missing}. "
                                f"Zuerst scripts/build_sector_macro_proxies.py laufen lassen.")

    def sec_fwd(k):
        return float(sec.loc[k, "fwd_5y_cagr_pct"]), float(sec.loc[k, "fwd_10y_cagr_pct"])

    proxies = {
        "CONSUMER_PCE": {
            "label": "BEA PCE total (T20305-Q, Linie 1)",
            "source": "BEA NIPA T20305-Q, Linie 1",
            "fwd_5y_cagr_pct": info_pce["fwd_5y_cagr_pct"],
            "fwd_10y_cagr_pct": info_pce["fwd_10y_cagr_pct"],
            "latest_yoy_pct": info_pce["latest_yoy_pct"],
            "trend_3y_log_cagr_pct": info_pce["trend_3y_log_cagr_pct"],
            "base_quarter": info_pce["base_quarter"],
        },
        "B2B_TECH": {
            "label": "BEA IP Products (T10505-Q, Linie 37)",
            "source": "BEA NIPA T10505-Q, Linie 37",
            "fwd_5y_cagr_pct": info_b2b["fwd_5y_cagr_pct"],
            "fwd_10y_cagr_pct": info_b2b["fwd_10y_cagr_pct"],
            "latest_yoy_pct": info_b2b["latest_yoy_pct"],
            "trend_3y_log_cagr_pct": info_b2b["trend_3y_log_cagr_pct"],
            "base_quarter": info_b2b["base_quarter"],
        },
        "INDUSTRIALS": {
            "label": "US Industrial Production (Sektor-Proxy)",
            "source": "TradingEconomics via Macrodata",
            "fwd_5y_cagr_pct": sec_fwd("INDUSTRIALS")[0],
            "fwd_10y_cagr_pct": sec_fwd("INDUSTRIALS")[1],
            "latest_yoy_pct": float(sec.loc["INDUSTRIALS", "latest_yoy_pct"]),
            "trend_3y_log_cagr_pct": float(sec.loc["INDUSTRIALS", "trend_3y_log_cagr_pct"]),
            "base_quarter": str(sec.loc["INDUSTRIALS", "base_quarter"]),
        },
        "BANKS": {
            "label": "US Loans and Leases in Bank Credit (Sektor-Proxy)",
            "source": "TradingEconomics via Macrodata",
            "fwd_5y_cagr_pct": sec_fwd("BANKS")[0],
            "fwd_10y_cagr_pct": sec_fwd("BANKS")[1],
            "latest_yoy_pct": float(sec.loc["BANKS", "latest_yoy_pct"]),
            "trend_3y_log_cagr_pct": float(sec.loc["BANKS", "trend_3y_log_cagr_pct"]),
            "base_quarter": str(sec.loc["BANKS", "base_quarter"]),
        },
        "UTILITIES": {
            "label": "BEA PCE Housing & Utilities (Sektor-Proxy)",
            "source": "BEA NIPA T20305-Q, Linie 15",
            "fwd_5y_cagr_pct": sec_fwd("UTILITIES")[0],
            "fwd_10y_cagr_pct": sec_fwd("UTILITIES")[1],
            "latest_yoy_pct": float(sec.loc["UTILITIES", "latest_yoy_pct"]),
            "trend_3y_log_cagr_pct": float(sec.loc["UTILITIES", "trend_3y_log_cagr_pct"]),
            "base_quarter": str(sec.loc["UTILITIES", "base_quarter"]),
        },
        "HEALTH_CARE": {
            "label": "BEA PCE Health Care (Sektor-Proxy)",
            "source": "BEA NIPA T20305-Q, Linie 16",
            "fwd_5y_cagr_pct": sec_fwd("HEALTH_CARE")[0],
            "fwd_10y_cagr_pct": sec_fwd("HEALTH_CARE")[1],
            "latest_yoy_pct": float(sec.loc["HEALTH_CARE", "latest_yoy_pct"]),
            "trend_3y_log_cagr_pct": float(sec.loc["HEALTH_CARE", "trend_3y_log_cagr_pct"]),
            "base_quarter": str(sec.loc["HEALTH_CARE", "base_quarter"]),
        },
        "REAL_ESTATE": {
            "label": "BEA PCE Housing (T20305-Q, Linie 29)",
            "source": "BEA NIPA T20305-Q, Linie 29",
            "fwd_5y_cagr_pct": info_re["fwd_5y_cagr_pct"],
            "fwd_10y_cagr_pct": info_re["fwd_10y_cagr_pct"],
            "latest_yoy_pct": info_re["latest_yoy_pct"],
            "trend_3y_log_cagr_pct": info_re["trend_3y_log_cagr_pct"],
            "base_quarter": info_re["base_quarter"],
        },
    }
    # OTHER_BROAD: mit w_other*Indexgewicht gewichteter Mix der vier Other-Proxys
    sp["_ww"] = sp["weight_norm_pct"] * sp["w_other"]
    other_w = sp.groupby("gics_sector")["_ww"].sum()
    other_keys = [OTHER_BY_SECTOR[s] for s in OTHER_BY_SECTOR]
    base_w = other_w.reindex(list(OTHER_BY_SECTOR)).fillna(0.0)
    if base_w.sum() <= 0:
        raise ValueError("Keine w_other-Gewichte für Other-Proxys")
    sh = base_w / base_w.sum()
    broad5 = float(sum(sh.iloc[i] * proxies[k]["fwd_5y_cagr_pct"] for i, k in enumerate(other_keys)))
    broad10 = float(sum(sh.iloc[i] * proxies[k]["fwd_10y_cagr_pct"] for i, k in enumerate(other_keys)))
    proxies["OTHER_BROAD"] = {
        "label": "Other-Broad-Mix (Fin/RE/Util/HC gewichtet)",
        "source": "Synthetisch aus BANKS, UTILITIES, HEALTH_CARE, REAL_ESTATE",
        "fwd_5y_cagr_pct": broad5,
        "fwd_10y_cagr_pct": broad10,
        "latest_yoy_pct": np.nan,
        "trend_3y_log_cagr_pct": np.nan,
        "base_quarter": info_pce["base_quarter"],
    }

    bucket_rows = []
    for k, v in proxies.items():
        bucket_rows.append({"proxy_key": k, **v})
    bucket_df = pd.DataFrame(bucket_rows)
    bucket_df.to_csv(OUT_DIR / "bucket_proxy_forward.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # Company-level growth rate, delta, SPX-market-cap contribution
    # ------------------------------------------------------------------
    out = sp.copy()
    out["other_proxy_key"] = out["gics_sector"].map(OTHER_BY_SECTOR).fillna("OTHER_BROAD")
    out["g_consumer_pce_5y_pct"] = proxies["CONSUMER_PCE"]["fwd_5y_cagr_pct"]
    out["g_b2b_tech_5y_pct"] = proxies["B2B_TECH"]["fwd_5y_cagr_pct"]
    out["g_industrials_5y_pct"] = proxies["INDUSTRIALS"]["fwd_5y_cagr_pct"]
    out["g_other_5y_pct"] = out["other_proxy_key"].map({k: proxies[k]["fwd_5y_cagr_pct"] for k in proxies})
    out["g_consumer_pce_10y_pct"] = proxies["CONSUMER_PCE"]["fwd_10y_cagr_pct"]
    out["g_b2b_tech_10y_pct"] = proxies["B2B_TECH"]["fwd_10y_cagr_pct"]
    out["g_industrials_10y_pct"] = proxies["INDUSTRIALS"]["fwd_10y_cagr_pct"]
    out["g_other_10y_pct"] = out["other_proxy_key"].map({k: proxies[k]["fwd_10y_cagr_pct"] for k in proxies})

    out["growth_5y_pct"] = (
        out["w_consumer_pce"] * out["g_consumer_pce_5y_pct"]
        + out["w_b2b_tech"] * out["g_b2b_tech_5y_pct"]
        + out["w_industrials_gfcf"] * out["g_industrials_5y_pct"]
        + out["w_other"] * out["g_other_5y_pct"]
    )
    out["growth_10y_pct"] = (
        out["w_consumer_pce"] * out["g_consumer_pce_10y_pct"]
        + out["w_b2b_tech"] * out["g_b2b_tech_10y_pct"]
        + out["w_industrials_gfcf"] * out["g_industrials_10y_pct"]
        + out["w_other"] * out["g_other_10y_pct"]
    )
    out["fcf_g_5y_pct"] = pd.to_numeric(out["implied_5y"], errors="coerce") * 100.0
    out["fcf_g_10y_pct"] = pd.to_numeric(out["implied_10y"], errors="coerce") * 100.0
    out["delta_5y_pp"] = out["fcf_g_5y_pct"] - out["growth_5y_pct"]
    out["delta_10y_pp"] = out["fcf_g_10y_pct"] - out["growth_10y_pct"]

    total_w = float(out["weight_norm_pct"].sum())
    out["spx_weight_frac"] = out["weight_norm_pct"] / total_w
    out["contribution_5y_pp"] = out["spx_weight_frac"] * out["delta_5y_pp"]
    out["contribution_10y_pp"] = out["spx_weight_frac"] * out["delta_10y_pp"]
    out["dominant_bucket"] = out[W4].idxmax(axis=1).map(WEIGHT_LABELS)

    company_cols = [
        "ticker", "name", "gics_sector", "gics_sub_industry", "weight_norm_pct", "market_cap_usd_m",
        "spx_weight_frac", *W4, "dominant_bucket", "other_proxy_key",
        "g_consumer_pce_5y_pct", "g_b2b_tech_5y_pct", "g_industrials_5y_pct", "g_other_5y_pct",
        "growth_5y_pct", "fcf_g_5y_pct", "delta_5y_pp", "contribution_5y_pp",
        "g_consumer_pce_10y_pct", "g_b2b_tech_10y_pct", "g_industrials_10y_pct", "g_other_10y_pct",
        "growth_10y_pct", "fcf_g_10y_pct", "delta_10y_pp", "contribution_10y_pp",
    ]
    company = out[company_cols].sort_values("weight_norm_pct", ascending=False).reset_index(drop=True)
    company.to_csv(OUT_DIR / "sp500_scaled_growth_company.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # Summary (index, GICS sector, dominant bucket)
    # ------------------------------------------------------------------
    def summarize(d: pd.DataFrame, group_type: str, group: str) -> dict:
        w = pd.to_numeric(d["weight_norm_pct"], errors="coerce").fillna(0.0)
        wf = w / total_w

        def wavg(col, weights=w):
            s = pd.to_numeric(d[col], errors="coerce")
            m = s.notna() & (weights > 0)
            if not m.any():
                return np.nan
            return float(np.sum(s[m] * weights[m]) / np.sum(weights[m]))

        d5 = d["delta_5y_pp"]
        d10 = d["delta_10y_pp"]
        tmp = d.assign(_wf=wf)
        return {
            "group_type": group_type,
            "group": group,
            "n_companies": int(len(d)),
            "index_weight_pct": float(w.sum()),
            "weight_share_of_index_pct": float(w.sum() / total_w * 100.0),
            "weighted_growth_5y_pct": wavg("growth_5y_pct"),
            "weighted_fcf_g_5y_pct": wavg("fcf_g_5y_pct"),
            "weighted_delta_5y_pp": wavg("delta_5y_pp"),
            "median_delta_5y_pp": float(d5.median()) if d5.notna().any() else np.nan,
            "share_positive_delta_5y_pct": float((d5.dropna() > 0).mean() * 100.0) if d5.notna().any() else np.nan,
            "weight_share_positive_delta_5y_pct": float(tmp.loc[d5.notna() & (d5 > 0), "weight_norm_pct"].sum() / tmp.loc[d5.notna(), "weight_norm_pct"].sum() * 100.0) if d5.notna().any() else np.nan,
            "weighted_growth_10y_pct": wavg("growth_10y_pct"),
            "weighted_fcf_g_10y_pct": wavg("fcf_g_10y_pct"),
            "weighted_delta_10y_pp": wavg("delta_10y_pp"),
            "median_delta_10y_pp": float(d10.median()) if d10.notna().any() else np.nan,
            "contribution_5y_pp": float(tmp["contribution_5y_pp"].sum()),
            "contribution_10y_pp": float(tmp["contribution_10y_pp"].sum()),
        }

    summary_rows = [summarize(out, "index", "S&P 500 gesamt")]
    for sec_name, g in out.groupby("gics_sector", sort=True):
        summary_rows.append(summarize(g, "gics_sector", sec_name))
    for bname, g in out.groupby("dominant_bucket", sort=True):
        summary_rows.append(summarize(g, "dominant_bucket", bname))
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_DIR / "sp500_scaled_growth_summary.csv", index=False, encoding="utf-8-sig")

    # Top contributors (by absolute index contribution, 5J)
    top_rows = []
    for h in (5, 10):
        ccol = f"contribution_{h}y_pp"
        dcol = f"delta_{h}y_pp"
        tmp = out.copy()
        tmp["_abs"] = tmp[ccol].abs()
        order = tmp.sort_values("_abs", ascending=False).head(15)
        cum = 0.0
        for rank, (_, r) in enumerate(order.iterrows(), start=1):
            cum += float(r[ccol])
            top_rows.append({
                "horizon_years": h,
                "rank": rank,
                "ticker": r["ticker"],
                "name": r["name"],
                "gics_sector": r["gics_sector"],
                "dominant_bucket": r["dominant_bucket"],
                "weight_norm_pct": float(r["weight_norm_pct"]),
                "growth_pct": float(r[f"growth_{h}y_pct"]),
                "fcf_g_pct": float(r[f"fcf_g_{h}y_pct"]),
                "delta_pp": float(r[dcol]),
                "contribution_pp": float(r[ccol]),
                "cumulative_contribution_pp": cum,
            })
    top_df = pd.DataFrame(top_rows)
    top_df.to_csv(OUT_DIR / "sp500_scaled_growth_top_contributors.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # Report JSON
    # ------------------------------------------------------------------
    idx_row = summary[(summary["group_type"] == "index")].iloc[0]
    report = {
        "stand": "2026-12-21",
        "method": {
            "main_method": "scaled",
            "growth_company": "g_i = w_consumer_pce*g_PCE + w_b2b_tech*g_B2B + w_industrials_gfcf*g_IND + w_other*g_OTHER(i)",
            "delta": "Delta_i = Reverse-DCF-Implied_FCF_g_i - g_i (Prozentpunkte)",
            "mcap_scaling": "Beitrag_i = (SPX-Gewicht weight_norm_pct_i / 100) * Delta_i; Index-Delta = Summe der Beitraege",
            "coverage": "Gewichte summieren je Titel auf 1 -> volle Abdeckung aller 503 Titel",
            "proxy_forecast": "3J-Log-Trend der Quartalsreihe (12Q), Decay 0.95 pro Quartal, Saisonfaktoren je Zielquartal, 40 Quartale; Basis 2026Q3.",
            "other_sector_mapping": OTHER_BY_SECTOR,
        },
        "bucket_proxies": {r["proxy_key"]: {k: (None if pd.isna(v) else v) for k, v in r.items() if k != "proxy_key"}
                           for _, r in bucket_df.iterrows()},
        "index_result": {
            "n_companies": int(idx_row["n_companies"]),
            "weighted_growth_5y_pct": float(idx_row["weighted_growth_5y_pct"]),
            "weighted_growth_10y_pct": float(idx_row["weighted_growth_10y_pct"]),
            "weighted_fcf_g_5y_pct": float(idx_row["weighted_fcf_g_5y_pct"]),
            "weighted_fcf_g_10y_pct": float(idx_row["weighted_fcf_g_10y_pct"]),
            "weighted_delta_5y_pp": float(idx_row["weighted_delta_5y_pp"]),
            "weighted_delta_10y_pp": float(idx_row["weighted_delta_10y_pp"]),
            "median_delta_5y_pp": float(idx_row["median_delta_5y_pp"]),
            "share_positive_delta_5y_pct": float(idx_row["share_positive_delta_5y_pct"]),
            "weight_share_positive_delta_5y_pct": float(idx_row["weight_share_positive_delta_5y_pct"]),
        },
        "data_note": "weight_norm_pct ist das SPX-Indexgewicht (Summe 100, Mehrfachaktienklassen bereinigt); "
                     "market_cap_usd_m ist nur Referenz, da Alphabet (GOOG/GOOGL) dort doppelt zählt.",
    }
    (OUT_DIR / "sp500_scaled_growth_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------------
    # Documentation
    # ------------------------------------------------------------------
    def fnum(x, digits=1):
        return f"{x:.{digits}f}" if np.isfinite(x) else "n/a"

    def signed(x, digits=1):
        return f"{x:+.{digits}f}" if np.isfinite(x) else "n/a"

    L = []
    L.append("# S&P 500: Individuelle Growth Rate aus Geschäftsmix-Gewichten und skaliertes Delta")
    L.append("")
    L.append("**Stand:** 2026-12-21  ")
    L.append("**Skript:** `scripts/build_sp500_scaled_growth_delta.py`  ")
    L.append("**Outputs:** `results/sp500/scaled_growth_delta/`  ")
    L.append("**Keine Anlageberatung.**")
    L.append("")
    L.append("## Kurzfazit")
    L.append("")
    L.append(f"- **{int(idx_row['n_companies'])} Titel, volle Abdeckung:** "
             f"`g_i = w_PCE·g_PCE + w_B2B·g_B2B + w_Ind·g_Ind + w_Other·g_Other(i)`. "
             f"Die vier Gewichte summieren je Titel auf 1.")
    L.append(f"- **S&P 500 gesamt:** FCF g {fnum(idx_row['weighted_fcf_g_5y_pct'])} % (5J) / "
             f"{fnum(idx_row['weighted_fcf_g_10y_pct'])} % (10J) vs. Prognose "
             f"{fnum(idx_row['weighted_growth_5y_pct'])} % / {fnum(idx_row['weighted_growth_10y_pct'])} % → "
             f"**Delta {signed(idx_row['weighted_delta_5y_pp'])} / {signed(idx_row['weighted_delta_10y_pp'])} pp**.")
    L.append(f"- **Marktkapitalisierungsskalierung:** Index-Delta = Summe der Titelbeiträge "
             f"`(weight_norm_pct/100) × Delta`; 5J {signed(idx_row['contribution_5y_pp'])} pp, "
             f"10J {signed(idx_row['contribution_10y_pp'])} pp. "
             f"Median-Delta 5J {signed(idx_row['median_delta_5y_pp'])} pp; "
             f"{fnum(idx_row['weight_share_positive_delta_5y_pct'])} % des Indexgewichts haben Delta > 0.")
    L.append("")
    L.append("## 1. Proxy-Forward-Raten je Geschäftsmix-Bucket")
    L.append("")
    L.append("| Bucket / Proxy | Quelle | Letzte YoY | 3J-Log-Trend | Forward 5J CAGR | Forward 10J CAGR |")
    L.append("|---|---|---:|---:|---:|---:|")
    for r in bucket_df.itertuples():
        L.append(f"| {r.proxy_key} – {r.label} | {r.source} | {signed(r.latest_yoy_pct)} % | "
                 f"{signed(r.trend_3y_log_cagr_pct)} % | {signed(r.fwd_5y_cagr_pct)} % | "
                 f"{signed(r.fwd_10y_cagr_pct)} % |")
    L.append("")
    L.append("Zuordnung: `w_consumer_pce → CONSUMER_PCE`, `w_b2b_tech → B2B_TECH`, "
             "`w_industrials_gfcf → INDUSTRIALS`; `w_other → BANKS/UTILITIES/HEALTH_CARE/REAL_ESTATE` "
             "nach GICS-Sektor, sonst `OTHER_BROAD` (gewichteter Mix der vier Other-Proxys).")
    L.append("")
    L.append("## 2. Ergebnis nach GICS-Sektor")
    L.append("")
    L.append("| Sektor | n | Indexgewicht | Prognose 5J | FCF g 5J | Delta 5J | Delta 10J | Beitrag 5J |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    sec_rows = summary[summary["group_type"] == "gics_sector"].sort_values("index_weight_pct", ascending=False)
    for r in sec_rows.itertuples():
        L.append(f"| {r.group} | {int(r.n_companies)} | {fnum(r.index_weight_pct)} % | "
                 f"{fnum(r.weighted_growth_5y_pct)} % | {fnum(r.weighted_fcf_g_5y_pct)} % | "
                 f"{signed(r.weighted_delta_5y_pp)} pp | {signed(r.weighted_delta_10y_pp)} pp | "
                 f"{signed(r.contribution_5y_pp)} pp |")
    L.append("")
    L.append("## 3. Ergebnis nach dominantem Geschäftsmix-Bucket")
    L.append("")
    L.append("| Dominanter Bucket | n | Indexgewicht | Prognose 5J | FCF g 5J | Delta 5J | Delta 10J | Beitrag 5J |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    b_rows = summary[summary["group_type"] == "dominant_bucket"].sort_values("index_weight_pct", ascending=False)
    for r in b_rows.itertuples():
        L.append(f"| {r.group} | {int(r.n_companies)} | {fnum(r.index_weight_pct)} % | "
                 f"{fnum(r.weighted_growth_5y_pct)} % | {fnum(r.weighted_fcf_g_5y_pct)} % | "
                 f"{signed(r.weighted_delta_5y_pp)} pp | {signed(r.weighted_delta_10y_pp)} pp | "
                 f"{signed(r.contribution_5y_pp)} pp |")
    L.append("")
    L.append("## 4. Top-10-Beiträge (5J, nach absolutem Indexbeitrag)")
    L.append("")
    L.append("| Rang | Ticker | Name | Sektor | Gewicht | Prognose | FCF g | Delta | Beitrag | Kumuliert |")
    L.append("|---:|---|---|---|---:|---:|---:|---:|---:|---:|")
    t5 = top_df[top_df["horizon_years"] == 5].head(10)
    for r in t5.itertuples():
        L.append(f"| {r.rank} | {r.ticker} | {r.name} | {r.gics_sector} | {fnum(r.weight_norm_pct)} % | "
                 f"{fnum(r.growth_pct)} % | {fnum(r.fcf_g_pct)} % | {signed(r.delta_pp)} pp | "
                 f"{signed(r.contribution_pp)} pp | {signed(r.cumulative_contribution_pp)} pp |")
    L.append("")
    L.append("## 5. Methode und Grenzen")
    L.append("")
    L.append("- **Geschäftsmix-Gewichte:** bestehende Unternehmensgewichte `w_consumer_pce`, `w_b2b_tech`, "
             "`w_industrials_gfcf`, `w_other` (Summe je Titel = 1). Keine vollständige Neukalibrierung der Betas; "
             "die Gewichte skalieren die Proxy-Wachstumsraten direkt (geskaliert).")
    L.append("- **Forward-Raten:** 3J-Log-Trend der Quartalsreihe (12 Quartale), Dämpfung 0,95 pro Quartal, "
             "Saisonfaktoren je Zielquartal, 40 Quartale, Basis 2026Q3. Industrials, Banks, Utilities und Health Care "
             "kommen aus `results/sector_macro_proxies/`; Consumer PCE und B2B Tech aus den BEA-Reihen "
             "PCE total und IP Products; Real Estate aus BEA PCE Housing.")
    L.append("- **SPX-Marktkapitalisierung:** Scaling über `weight_norm_pct` (SPX-Indexgewicht, Summe 100). "
             "Die rohe `market_cap_usd_m` wird nur als Referenz geführt, weil sie bei GOOG/GOOGL die Alphabet-Marktkapitalisierung "
             "doppelt zählt.")
    L.append("- **Annahme:** Financials (Margen, Reinvestitionsquote) bleiben einigermaßen gleich; "
             "daher ist die FCF-g-Hürde direkt mit der Umsatz-/Proxy-Wachstumsrate vergleichbar. "
             "Das Forward-CapEx-Modell fließt nicht in die Reverse-DCF-Gleichungen ein.")
    L.append("- **Grenzen:** Proxys sind US-Indikatoren; Financials nutzt den Banken-Kreditproxy auch für Nicht-Banken. "
             "`w_other` außerhalb von Financials/Utilities/Health Care/Real Estate nutzt den synthetischen OTHER_BROAD-Mix "
             "(geringer Gewichtsanteil). Das Delta ist eine Wachstumsdifferenz, keine Bewertungs- oder Kursprognose.")
    L.append("")
    L.append("## 6. Dateien")
    L.append("")
    for fn in ["bucket_proxy_forward.csv", "sp500_scaled_growth_company.csv",
               "sp500_scaled_growth_summary.csv", "sp500_scaled_growth_top_contributors.csv",
               "sp500_scaled_growth_report.json"]:
        L.append(f"- `results/sp500/scaled_growth_delta/{fn}`")
    L.append("- `scripts/build_sp500_scaled_growth_delta.py`")
    DOC_PATH.write_text("\n".join(L) + "\n", encoding="utf-8")

    print("Bucket-Proxys:")
    print(bucket_df[["proxy_key", "latest_yoy_pct", "fwd_5y_cagr_pct", "fwd_10y_cagr_pct"]].round(2).to_string(index=False))
    print("\nIndexergebnis:")
    for k in ["n_companies", "weighted_growth_5y_pct", "weighted_fcf_g_5y_pct", "weighted_delta_5y_pp",
              "weighted_growth_10y_pct", "weighted_delta_10y_pp", "contribution_5y_pp", "contribution_10y_pp"]:
        print(f"  {k}: {idx_row[k]:.4f}")
    print("\nNach Sektor:")
    print(sec_rows[["group", "n_companies", "index_weight_pct", "weighted_growth_5y_pct",
                    "weighted_fcf_g_5y_pct", "weighted_delta_5y_pp", "contribution_5y_pp"]].round(2).to_string(index=False))
    print(f"\nOutputs -> {OUT_DIR}")
    print(f"Doc -> {DOC_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
