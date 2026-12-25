#!/usr/bin/env python3
"""S&P 500: 4-Stufen-TG mit KI-Makro-Szenarien (Bear/Base/Bull), Segmentgewichten und J-Kurve.

Stufe 1: Segmentgewichteter Makro-Anker = geo-gewichtetes Basis-BIP + KI-Delta je Segment
         (B2B/Tech 1,0x; Industrials 0,5x; Other 0,25x; Consumer-Drag szenarioabhängig).
Stufe 2: Burggraben-Faktor aus ROIC-WACC-Spread.
Stufe 3: Assetklassen-Faktor/Deckel (Energy = Depletion, kapitalintensiv, Financials) und
         Key-Value-Driver-Terminalwert: TV = NOPAT_{T+1} * (1 - TG/ROIC_TV) / (WACC - TG)
         mit ROIC_TV = min(ROIC, 1,5 x WACC) bei Burggraben, sonst ROIC_TV = WACC.
Stufe 4: Macro-Cap = 4,0 % nominales US-BIP + Delta_KI (plus WACC-1 pp, 0,9 x ROIC), Floor 0,5 %.
J-Kurve: explizite FCF-Minderung in Jahren 1-5 proportional zur KI-Exposure, zeitversetzter Nutzen im TV.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))
from build_sp500_hybrid_index_reverse_dcf import robust_solve  # noqa: E402

COMPANY = ROOT / "results/sp500/sp500_hybrid_index_company.csv"
ROIC = ROOT / "results/sp500/tg_roic/roic_company.csv"
GEO = ROOT / "data/manifests/sp500_geo_revenue_weights.csv"
MIX = ROOT / "results/multifactor_macro/sp500_multifactor_macro_company.csv"
OUT_DIR = ROOT / "results/sp500/tg_4stage"
DOC = ROOT / "docs/sp500_tg_4stage.md"

BLOCK_G = {
    "w_USA": 0.040, "w_EUROZONE": 0.030, "w_JAPAN": 0.015, "w_UK": 0.030,
    "w_CANADA": 0.030, "w_SWITZERLAND": 0.020, "w_CHINA_APAC": 0.045, "w_REST_WORLD": 0.035,
}
US_NOMINAL_LONG_RUN = 0.040
CAPITAL_LIGHT = {"Information Technology", "Communication Services", "Health Care",
                 "Consumer Discretionary", "Consumer Staples"}
CAPITAL_INTENSIVE = {"Industrials", "Materials", "Utilities", "Real Estate"}
W4 = ["w_consumer_pce", "w_b2b_tech", "w_industrials_gfcf", "w_other"]
SEG = ["b2b_tech", "industrials_gfcf", "other", "consumer_pce"]

SCENARIOS = {
    "bear": {"delta_ki": 0.0007, "consumer_drag": -0.0010, "j_lambda": 0.015,
             "label": "Bear (Acemoglu/NBER)", "j_note": "geringe KI-Reinvestitionen"},
    "base": {"delta_ki": 0.0020, "consumer_drag": 0.0, "j_lambda": 0.040,
             "label": "Base (IWF)", "j_note": "mittlere KI-Reinvestitionen"},
    "bull": {"delta_ki": 0.0045, "consumer_drag": 0.0010, "j_lambda": 0.070,
             "label": "Bull (Goldman Sachs)", "j_note": "hohe KI-Reinvestitionen"},
}
# KI-Exposure je Segment: 1,0 = voller Bonus, 0,5/0,25 = Spillover; Consumer nur Drag-Modifikator.
SEG_KIO = {"b2b_tech": 1.0, "industrials_gfcf": 0.5, "other": 0.25, "consumer_pce": 0.0}


def pv_factor_j(g: float, rate: float, horizon: int, tg: float, drag: float) -> float:
    t = np.arange(1, horizon + 1, dtype=float)
    d = np.maximum(0.0, 1.0 - (t - 1.0) / 5.0) if drag > 0 else np.zeros_like(t)
    s = np.sum((1.0 + g) ** t * (1.0 - drag * d) * (1.0 + rate) ** (-(t - 0.5)))
    tv = ((1.0 + g) ** horizon) * (1.0 + tg) / ((rate - tg) * (1.0 + rate) ** (horizon - 0.5))
    return float(s + tv)


def target_margin_pv_j(g: float, rev: float, m0: float, mt: float, wacc: float, horizon: int,
                       tg: float, drag: float) -> float:
    pv = 0.0
    for t in range(1, horizon + 1):
        margin = m0 + (mt - m0) * t / horizon
        d = max(0.0, 1.0 - (t - 1.0) / 5.0) if drag > 0 else 0.0
        pv += rev * (1.0 + g) ** t * margin * (1.0 - drag * d) / (1.0 + wacc) ** (t - 0.5)
    rev_h = rev * (1.0 + g) ** horizon
    pv += rev_h * mt * (1.0 + tg) / ((wacc - tg) * (1.0 + wacc) ** (horizon - 0.5))
    return pv


def tv_kvd(rev: float, g: float, horizon: int, rate: float, tg: float,
           nopat_margin: float, roic_tv: float) -> float:
    """Key-Value-Driver-Terminalwert (mid-year discounting wie im Hybridmodell)."""
    nopat_next = rev * (1.0 + g) ** (horizon + 1) * nopat_margin
    return nopat_next * (1.0 - tg / roic_tv) / ((rate - tg) * (1.0 + rate) ** (horizon - 0.5))


def pv_fcff_kvd(g: float, rev: float, fcf_margin: float, rate: float, horizon: int,
                tg: float, drag: float, nopat_margin: float, roic_tv: float) -> float:
    t = np.arange(1, horizon + 1, dtype=float)
    d = np.maximum(0.0, 1.0 - (t - 1.0) / 5.0) if drag > 0 else np.zeros_like(t)
    explicit = rev * np.sum((1.0 + g) ** t * fcf_margin * (1.0 - drag * d)
                            * (1.0 + rate) ** (-(t - 0.5)))
    return float(explicit + tv_kvd(rev, g, horizon, rate, tg, nopat_margin, roic_tv))


def target_margin_pv_kvd(g: float, rev: float, m0: float, mt: float, wacc: float, horizon: int,
                         tg: float, drag: float, nopat_margin: float, roic_tv: float) -> float:
    pv = 0.0
    for t in range(1, horizon + 1):
        margin = m0 + (mt - m0) * t / horizon
        d = max(0.0, 1.0 - (t - 1.0) / 5.0) if drag > 0 else 0.0
        pv += rev * (1.0 + g) ** t * margin * (1.0 - drag * d) / (1.0 + wacc) ** (t - 0.5)
    return float(pv + tv_kvd(rev, g, horizon, wacc, tg, nopat_margin, roic_tv))


def solve_implied(row, tg, drag, roic_tv, nopat_margin):
    model = row["model"]
    fin = model.startswith("FCFE") or model.startswith("Shareholder")
    drag = 0.0 if fin else float(drag)
    npm = float(nopat_margin) if np.isfinite(nopat_margin) and nopat_margin > 0 else np.nan
    if model == "FCFF/EV (bestehend)":
        rev, fcfm = row["base_revenue_ttm_usd_m"], row["fcf_margin_base"]
        target, rate = row["ev_usd_m"], row["wacc"]
        if not (np.isfinite(rev) and rev > 0 and np.isfinite(fcfm) and fcfm > 0
                and np.isfinite(rate) and rate > tg and np.isfinite(target)):
            return np.nan, np.nan, "INVALID"
        if not np.isfinite(npm):
            npm = fcfm / max(1.0 - tg / roic_tv, 0.05)
        res = [robust_solve(lambda x, h=h: pv_fcff_kvd(x, rev, fcfm, rate, h, tg, drag, npm, roic_tv) - target)
               for h in (5, 10)]
    elif model == "Target-Margin FCFF/EV":
        rev, m0, mt, wacc, target = (row["base_revenue_ttm_usd_m"], row["fcf_margin_base"],
                                     row["target_margin"], row["wacc"], row["ev_usd_m"])
        if not (np.isfinite(rev) and rev > 0 and np.isfinite(mt) and np.isfinite(wacc)
                and wacc > tg and np.isfinite(target)):
            return np.nan, np.nan, "INVALID"
        if not np.isfinite(npm):
            npm = mt / max(1.0 - tg / roic_tv, 0.05)
        res = [robust_solve(lambda x, h=h: target_margin_pv_kvd(x, rev, m0, mt, wacc, h, tg, drag, npm, roic_tv) - target)
               for h in (5, 10)]
    elif model == "FCFE/Ke (Financials)":
        base, target, rate = row["base_fcfe_usd_m"], row["market_cap_usd_m"], row["ke"]
        if not (np.isfinite(base) and base > 0 and np.isfinite(rate) and rate > tg and np.isfinite(target)):
            return np.nan, np.nan, "INVALID"
        res = [robust_solve(lambda x, h=h: base * pv_factor_j(x, rate, h, tg, drag) - target)
               for h in (5, 10)]
    else:
        base, target, rate = row["payout_base_usd_m"], row["market_cap_usd_m"], row["ke"]
        if not (np.isfinite(base) and base > 0 and np.isfinite(rate) and rate > tg and np.isfinite(target)):
            return np.nan, np.nan, "INVALID"
        res = [robust_solve(lambda x, h=h: base * pv_factor_j(x, rate, h, tg, drag) - target)
               for h in (5, 10)]
    return res[0][0], res[1][0], f"{res[0][1]}|{res[1][1]}"


def fmt(x, d=2):
    return "n/a" if not np.isfinite(x) else f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(COMPANY)
    roic = pd.read_csv(ROIC)[["ticker", "roic_status", "roic_raw", "roic_used", "sector_median_roic",
                             "roic_clip", "nopat_margin", "tax_rate", "roic_eligible"]]
    s = s.merge(roic, on="ticker", how="left")
    geo = pd.read_csv(GEO)[["ticker"] + list(BLOCK_G)]
    s = s.merge(geo, on="ticker", how="left")
    mix = pd.read_csv(MIX)[["ticker"] + W4]
    s = s.merge(mix, on="ticker", how="left")
    # Fehlende Segmentgewichte: Sektor-Fallback aus dem Querschnitt
    for c in W4:
        s[c] = pd.to_numeric(s[c], errors="coerce")
    miss = s[W4].isna().any(axis=1)
    if miss.any():
        sec_med = s.loc[~miss].groupby("sector")[W4].median()
        for c in W4:
            s.loc[miss, c] = s.loc[miss, "sector"].map(sec_med[c])
        s[W4] = s[W4].fillna(0.25)
    wsum_seg = s[W4].sum(axis=1).replace(0, np.nan)
    for c in W4:
        s[c] = s[c] / wsum_seg
    s[W4] = s[W4].fillna(0.25)

    # Geo-Basis-BIP
    w = s[list(BLOCK_G)].fillna(0.0).clip(lower=0.0)
    wsum = w.sum(axis=1)
    geo_g = (w * pd.Series(BLOCK_G)).sum(axis=1) / wsum.replace(0, np.nan)
    geo_g = geo_g.fillna(0.6 * BLOCK_G["w_USA"] + 0.4 * BLOCK_G["w_REST_WORLD"])
    s["geo_anchor"] = geo_g
    s["geo_weight_used"] = wsum.clip(upper=1.0)

    # KI-Exposure je Titel: B2B/Tech voll, Industrials 0,5, Other 0,25
    s["ki_exposure"] = (s["w_b2b_tech"] * SEG_KIO["b2b_tech"]
                        + s["w_industrials_gfcf"] * SEG_KIO["industrials_gfcf"]
                        + s["w_other"] * SEG_KIO["other"])
    s["consumer_weight"] = s["w_consumer_pce"]
    s["asset_factor"] = np.select(
        [s["sector"].eq("Energy"), s["sector"].eq("Financials"), s["sector"].isin(CAPITAL_INTENSIVE),
         s["sector"].isin(CAPITAL_LIGHT)],
        [0.70, 0.90, 0.90, 1.00], default=1.00)
    s["asset_class"] = np.select(
        [s["sector"].eq("Energy"), s["sector"].eq("Financials"), s["sector"].isin(CAPITAL_INTENSIVE),
         s["sector"].isin(CAPITAL_LIGHT)],
        ["Extraktiv/Depletion", "Finanzwerte", "Kapitalintensiv", "Capital-light"], default="Sonstige")

    # Kapitalkosten, ROIC, Burggraben-Faktor
    fin = s["sector"].eq("Financials")
    rate = np.where(s["model"].str.startswith(("FCFE", "Shareholder")), s["ke"], s["wacc"])
    s["cost_of_capital"] = rate
    roic_eff = s["roic_used"].where(s["roic_eligible"].fillna(False).astype(bool))
    roic_eff = roic_eff.fillna(s["sector_median_roic"]).fillna(s["roic_clip"])
    roic_eff = roic_eff.where(np.isfinite(roic_eff) & (roic_eff > 0), np.where(fin, 0.10, 0.12))
    s["roic_used_4stage"] = roic_eff
    s["roic_wacc_spread"] = roic_eff - s["cost_of_capital"]
    s["roic_gt_wacc"] = s["roic_wacc_spread"] > 0
    s["moat_factor"] = np.clip(0.75 + 0.25 * (s["roic_wacc_spread"] / 0.05), 0.5, 1.0)
    s.loc[fin, "moat_factor"] *= 0.9

    all_rows = []
    matrix = []
    scen_company = {}
    for key, sc in SCENARIOS.items():
        d = s.copy()
        d["scenario"] = key
        d["delta_ki"] = sc["delta_ki"]
        d["consumer_drag"] = sc["consumer_drag"]
        d["j_lambda"] = sc["j_lambda"]
        d["ki_add"] = sc["delta_ki"] * d["ki_exposure"] + sc["consumer_drag"] * d["consumer_weight"]
        d["g_anchor"] = d["geo_anchor"] + d["ki_add"]
        d["g_pre_cap"] = d["g_anchor"] * d["moat_factor"] * d["asset_factor"]
        cap_macro = US_NOMINAL_LONG_RUN + sc["delta_ki"]
        cap_wacc = d["cost_of_capital"] - 0.01
        cap_roic = 0.9 * roic_eff
        d["cap_macro"] = cap_macro
        floor = np.where(d["sector"].eq("Energy"), 0.0, 0.005)
        d["tg_4stage"] = np.maximum(np.minimum.reduce([d["g_pre_cap"].to_numpy(), cap_wacc.to_numpy(),
                                                       cap_roic.to_numpy(), np.full(len(d), cap_macro)]), floor)
        d.loc[d["sector"].eq("Energy"), "tg_4stage"] = np.minimum(
            d.loc[d["sector"].eq("Energy"), "tg_4stage"], 0.0)
        # ROIC-WACC-Konvergenz im Terminal State: Moat -> min(ROIC, 1,5 x WACC), sonst WACC
        d["roic_current"] = roic_eff
        d["roic_tv"] = np.where(roic_eff > d["cost_of_capital"],
                                np.minimum(roic_eff, 1.5 * d["cost_of_capital"]),
                                d["cost_of_capital"])
        d["roic_tv"] = np.maximum(d["roic_tv"], d["tg_4stage"] + 0.005)
        d["ir_tv"] = d["tg_4stage"] / d["roic_tv"]
        d["implied_reinvestment_rate"] = d["tg_4stage"] / roic_eff
        d["j_drag"] = np.where(fin, 0.0, sc["j_lambda"] * d["ki_exposure"])
        g5, g10, st = [], [], []
        for _, r in d.iterrows():
            a, b, c = solve_implied(r, float(r["tg_4stage"]), float(r["j_drag"]),
                                    float(r["roic_tv"]), r["nopat_margin"])
            g5.append(a); g10.append(b); st.append(c)
        d["g_5y_4stage"] = g5
        d["g_10y_4stage"] = g10
        d["status_4stage"] = st
        d["delta_5y_vs_default_pp"] = (d["g_5y_4stage"] - d["g_5y"]) * 100.0
        d["delta_10y_vs_default_pp"] = (d["g_10y_4stage"] - d["g_10y"]) * 100.0
        d["tg_delta_vs_sector_pp"] = (d["tg_4stage"] - pd.to_numeric(d["tg"], errors="coerce")) * 100.0
        scen_company[key] = d
        all_rows.append(d)

        def wavg(col):
            ww = d["weight_pct"]
            ok = d[col].notna() & ww.notna() & (ww > 0)
            return float(np.average(d.loc[ok, col], weights=ww[ok])) if ok.any() else np.nan

        tgw, g55, g100 = wavg("tg_4stage"), wavg("g_5y_4stage"), wavg("g_10y_4stage")
        matrix.append({
            "scenario": key, "scenario_label": sc["label"],
            "delta_ki_pct": sc["delta_ki"] * 100.0,
            "consumer_drag_pct": sc["consumer_drag"] * 100.0,
            "j_lambda_pct": sc["j_lambda"] * 100.0,
            "macro_cap_pct": cap_macro * 100.0,
            "tg_anchor_wavg_pct": wavg("g_anchor") * 100.0,
            "tg_4stage_wavg_pct": tgw * 100.0,
            "tg_4stage_median_pct": float(d["tg_4stage"].median()) * 100.0,
            "tg_4stage_min_pct": float(d["tg_4stage"].min()) * 100.0,
            "tg_4stage_max_pct": float(d["tg_4stage"].max()) * 100.0,
            "tg_weight_gt_3_pct": float(d.loc[d["tg_4stage"] > 0.03, "weight_pct"].sum()),
            "tg_weight_gt_4_pct": float(d.loc[d["tg_4stage"] > 0.04, "weight_pct"].sum()),
            "roic_gt_wacc_weight_pct": float(d.loc[d["roic_gt_wacc"], "weight_pct"].sum()),
            "ir_wavg_pct": wavg("implied_reinvestment_rate") * 100.0,
            "roic_tv_wavg_pct": wavg("roic_tv") * 100.0,
            "ir_tv_wavg_pct": wavg("ir_tv") * 100.0,
            "weight_roic_tv_eq_wacc_pct": float(d.loc[d["roic_current"] <= d["cost_of_capital"], "weight_pct"].sum()),
            "j_drag_wavg_pct": wavg("j_drag") * 100.0,
            "hybrid_wavg_5y_default_pct": wavg("g_5y") * 100.0,
            "hybrid_wavg_10y_default_pct": wavg("g_10y") * 100.0,
            "hybrid_wavg_5y_4stage_pct": g55 * 100.0,
            "hybrid_wavg_10y_4stage_pct": g100 * 100.0,
            "hybrid_median_5y_4stage_pct": float(d["g_5y_4stage"].median()) * 100.0,
            "hybrid_median_10y_4stage_pct": float(d["g_10y_4stage"].median()) * 100.0,
            "delta_5y_vs_default_pp": g55 * 100.0 - wavg("g_5y") * 100.0,
            "delta_10y_vs_default_pp": g100 * 100.0 - wavg("g_10y") * 100.0,
            "macro_gap_5y_pp": g55 * 100.0 - 8.296,
            "macro_gap_10y_pp": g100 * 100.0 - 6.323,
            "n_solved_5y": int(d["g_5y_4stage"].notna().sum()),
            "n_solved_10y": int(d["g_10y_4stage"].notna().sum()),
        })

    allc = pd.concat(all_rows, ignore_index=True)
    allc.to_csv(OUT_DIR / "sp500_tg_4stage_company.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    for key, d in scen_company.items():
        d.to_csv(OUT_DIR / f"sp500_tg_4stage_{key}_company.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    mat = pd.DataFrame(matrix)

    # IR_TV je Szenario und Sektor (explizit in der Matrix und als Long-Tabelle)
    sec_rows = []
    for key, d in scen_company.items():
        for sec, g in d.groupby("sector"):
            ww = g["weight_pct"]
            def wa(col):
                ok = g[col].notna() & (ww > 0)
                return float(np.average(g.loc[ok, col], weights=ww[ok])) * 100.0 if ok.any() else np.nan
            sec_rows.append({
                "scenario": key, "sector": sec, "n": len(g), "weight_pct": float(ww.sum()),
                "tg_4stage_wavg_pct": wa("tg_4stage"), "roic_current_wavg_pct": wa("roic_current"),
                "roic_tv_wavg_pct": wa("roic_tv"), "ir_tv_wavg_pct": wa("ir_tv"),
                "roic_gt_wacc_pct": wa("roic_gt_wacc"),
                "hybrid_wavg_5y_4stage_pct": wa("g_5y_4stage"),
                "hybrid_wavg_10y_4stage_pct": wa("g_10y_4stage"),
            })
    sec_mat = pd.DataFrame(sec_rows)
    sec_mat.to_csv(OUT_DIR / "sp500_tg_4stage_scenario_sector_matrix.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    # Sektor-IR_TV als Spalten in der Szenario-Matrix
    for sec in sorted(sec_mat["sector"].unique()):
        col = "ir_tv_" + "".join(ch if ch.isalnum() else "_" for ch in sec.lower()) + "_pct"
        piv = sec_mat[sec_mat["sector"].eq(sec)].set_index("scenario")["ir_tv_wavg_pct"]
        mat[col] = mat["scenario"].map(piv)
    mat.to_csv(OUT_DIR / "sp500_tg_4stage_scenario_matrix.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    base = scen_company["base"]
    by_sec = base.groupby("sector").apply(lambda d: pd.Series({
        "n": len(d), "weight_pct": d["weight_pct"].sum(),
        "tg_sector_wavg": np.average(pd.to_numeric(d["tg"], errors="coerce"), weights=d["weight_pct"]),
        "tg_base_wavg": np.average(d["tg_4stage"], weights=d["weight_pct"]),
        "g5_default_wavg": np.average(d["g_5y"].fillna(0), weights=d["weight_pct"]),
        "g5_base_wavg": np.average(d["g_5y_4stage"].fillna(0), weights=d["weight_pct"]),
        "g10_default_wavg": np.average(d["g_10y"].fillna(0), weights=d["weight_pct"]),
        "g10_base_wavg": np.average(d["g_10y_4stage"].fillna(0), weights=d["weight_pct"]),
    }), include_groups=False).reset_index()
    by_sec.to_csv(OUT_DIR / "sp500_tg_4stage_by_sector.csv", index=False, encoding="utf-8-sig", float_format="%.6f")

    b = dict(zip(mat["scenario"], mat.to_dict("records")))
    lines = [
        "# S&P 500 – 4-Stufen-Terminal-Growth mit KI-Makro-Szenarien",
        "",
        "Stand: 25. Dezember 2026 · Keine Anlageberatung. Alle Werte sind implizite Wachstumshürden, keine Prognosen.",
        "",
        "## 1. Kurzfazit",
        "",
        "KI-Produktivitäts-Delta (Δg_KI) und Segmentgewichtung ersetzen den statischen 50/50-Ansatz. "
        "Der Makro-Anker ist jetzt: `Geo-BIP + Δg_KI × KI-Exposure + Konsum-Drag × Konsumanteil`; "
        "die KI-Exposure kommt aus den Geschäftsmix-Gewichten (B2B/Tech 1,0×, Industrials 0,5×, Other 0,25×, Consumer nur Drag). "
        "Die Segmentgewichte stammen aus `sp500_multifactor_macro_company.csv` (z. B. AMZN 76 % Consumer / 24 % B2B-Tech).",
        "",
        "| Szenario | Δg_KI | Konsum-Drag | J-Kurve λ | TG gew. | TG Median | TG max | Implied 5J | Implied 10J | Δ 5J vs Default | Δ 10J vs Default |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in ("bear", "base", "bull"):
        r = b[key]
        lines.append(f"| {r['scenario_label']} | +{fmt(r['delta_ki_pct'])} % | {fmt(r['consumer_drag_pct'])} % | "
                     f"{fmt(r['j_lambda_pct'])} % | {fmt(r['tg_4stage_wavg_pct'])} % | {fmt(r['tg_4stage_median_pct'])} % | "
                     f"{fmt(r['tg_4stage_max_pct'])} % | {fmt(r['hybrid_wavg_5y_4stage_pct'])} % | "
                     f"{fmt(r['hybrid_wavg_10y_4stage_pct'])} % | {fmt(r['delta_5y_vs_default_pp'])} pp | "
                     f"{fmt(r['delta_10y_vs_default_pp'])} pp |")
    lines += [
        "",
        f"- Default-Vergleich (GICS-Level-2-Sektor-TG): 32,60 % (5J) / 17,56 % (10J); Median 13,27 / 8,43 %.",
        f"- Macro-Cap = 4,0 % nominales US-BIP + Δg_KI ({fmt(b['bear']['macro_cap_pct'])} / {fmt(b['base']['macro_cap_pct'])} / {fmt(b['bull']['macro_cap_pct'])} %).",
        f"- ROIC > WACC: {fmt(b['base']['roic_gt_wacc_weight_pct'])} % des Indexgewichts; Median-ROIC {fmt(base['roic_used_4stage'].median() * 100)} %; "
        f"implizite Reinvestitionsquote g/ROIC im Mittel {fmt(b['base']['ir_wavg_pct'])} %.",
        f"- Makro-Lücke bleibt auch im Bull-Szenario groß: {fmt(b['bull']['macro_gap_5y_pp'])} pp (5J) / {fmt(b['bull']['macro_gap_10y_pp'])} pp (10J).",
        "",
        "## 2. Szenarien und Annahmen",
        "",
        "- **Bear (Acemoglu/NBER):** Δg_KI = +0,07 % p.a.; Konsum-Drag −0,10 %; J-Kurve λ = 1,5 % der FCF in Jahren 1–5 (abnehmend).",
        "- **Base (IWF):** Δg_KI = +0,20 % p.a.; Konsum-Drag 0 %; J-Kurve λ = 4,0 %.",
        "- **Bull (Goldman Sachs):** Δg_KI = +0,45 % p.a. (Korridor 0,40–0,50 %); Konsum-Drag +0,10 %; J-Kurve λ = 7,0 %.",
        "- **J-Kurve:** FCF in Jahr t (1–5) wird um `λ × KI-Exposure × (1 − (t−1)/5)` gekürzt; der Terminalwert bleibt unverändert. "
        "Financials haben keine J-Kurven-Kürzung. Höhere CapEx/F&E belasten also kurzfristig den FCF, der KI-Nutzen liegt im TV.",
        "- **Segmentgewichte:** Consumer PCE, B2B Tech/IP, Industrials/GFCF, Other aus dem Segment-Mix-Modul; fehlende Titel nutzen den Sektor-Median.",
        "- **Geo-Basis:** gewichtete nominale Langfristannahmen USA 4,0 %, Eurozone/UK/Kanada 3,0 %, Japan 1,5 %, Schweiz 2,0 %, China/APAC 4,5 %, Rest 3,5 %.",
        "- **Stufe 2:** Burggraben-Faktor `clip(0,75 + 0,25 × spread/5 pp, 0,5, 1,0)`; Financials ×0,9.",
        "- **Stufe 3:** Energy ×0,70 und TG-Deckel 0 %; Kapitalintensiv/Financials ×0,90; Capital-light ×1,00. "
        "**Terminalwert (Key Value Driver):** `TV = NOPAT_{T+1} × (1 − TG/ROIC_TV) / (WACC − TG)` mit `NOPAT_{T+1} = Umsatz_T × (1 + TG) × NOPAT-Marge`. "
        "Financials (FCFE/DDM) behalten den FCF-Terminalwert, da die KVD-Formel dort nicht anwendbar ist.",
        "- **ROIC-WACC-Konvergenz:** `ROIC_TV = min(ROIC_aktuell, 1,5 × WACC)` bei Burggraben (ROIC > WACC), sonst `ROIC_TV = WACC`; "
        "damit ist `IR_TV = TG / ROIC_TV`. Bei ROIC_TV = WACC schafft Wachstum keinen Mehrwert (Reinvestition ertragsneutral). "
        "Fehlt eine positive NOPAT-Marge, wird sie aus der FCF-Marge und IR_TV zurückgerechnet.",
        "- **Stufe 4:** `TG ≤ min(Macro-Cap, WACC − 1 pp, 0,9 × ROIC)`, Floor 0,5 % (Energy 0 %); IR = TG/ROIC ≤ 0,9.",
        "",
        "## 3. Base-Szenario nach Sektor",
        "",
        "| Sektor | Gewicht | TG Sektor | TG Base | 5J Default | 5J Base | 10J Default | 10J Base |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in by_sec.sort_values("weight_pct", ascending=False).itertuples():
        lines.append(f"| {r.sector} | {fmt(r.weight_pct)} % | {fmt(r.tg_sector_wavg * 100)} % | {fmt(r.tg_base_wavg * 100)} % | "
                     f"{fmt(r.g5_default_wavg * 100)} % | {fmt(r.g5_base_wavg * 100)} % | {fmt(r.g10_default_wavg * 100)} % | {fmt(r.g10_base_wavg * 100)} % |")
    lines += [
        "",
        "## 4. Effektive Reinvestitionsquote im Terminal Value (IR_TV) je Sektor – Base-Szenario",
        "",
        "| Sektor | Gewicht | ROIC aktuell | ROIC_TV | IR_TV |",
        "|---|---:|---:|---:|---:|",
    ]
    sb = sec_mat[sec_mat["scenario"].eq("base")].sort_values("weight_pct", ascending=False)
    for r in sb.itertuples():
        lines.append(f"| {r.sector} | {fmt(r.weight_pct)} % | {fmt(r.roic_current_wavg_pct)} % | "
                     f"{fmt(r.roic_tv_wavg_pct)} % | {fmt(r.ir_tv_wavg_pct)} % |")
    lines += [
        "",
        "Die vollständige Matrix je Szenario und Sektor steht in `sp500_tg_4stage_scenario_sector_matrix.csv`; "
        "die Szenario-Matrix enthält zusätzlich Spalten `ir_tv_<sektor>_pct` sowie `ir_tv_wavg_pct` und `roic_tv_wavg_pct`.",
        "",
        "## 5. Grenzen",
        "",
        "- Die Segmentgewichte sind Umsatzanteile, keine Gewinnanteile. Der Konsum-Drag ist eine gesetzte Szenario-Annahme, keine Schätzung.",
        "- Δg_KI wird auf alle Regionen gleich angewendet; regionale KI-Diffusion wird nicht getrennt modelliert.",
        "- Stufe 3 ist eine reduzierte Form; die volle Key-Value-Driver-Formel (expliziter NOPAT- und Reinvestitionsabzug im Terminalwert) ist nicht implementiert. Die J-Kurve modelliert nur die zeitliche FCF-Verschiebung, nicht die Höhe der KI-CapEx.",
        "- Die Ergebnisse sind Sensitivitäten; der Default in `sp500_hybrid_index_company.csv` bleibt die GICS-Level-2-Sektor-TG.",
        "",
        "## 6. Dateien",
        "",
        "- `results/sp500/tg_4stage/sp500_tg_4stage_scenario_matrix.csv` – Vergleich Bear/Base/Bull inkl. IR_TV gesamt und je Sektor.",
        "- `results/sp500/tg_4stage/sp500_tg_4stage_scenario_sector_matrix.csv` – IR_TV/ROIC_TV je Szenario und Sektor.",
        "- `results/sp500/tg_4stage/sp500_tg_4stage_company.csv` – alle Szenarien je Titel (Spalte `scenario`).",
        "- `results/sp500/tg_4stage/sp500_tg_4stage_{bear,base,bull}_company.csv` – je Szenario.",
        "- `results/sp500/tg_4stage/sp500_tg_4stage_by_sector.csv` – Base-Szenario nach Sektor.",
    ]
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(mat[["scenario", "tg_4stage_wavg_pct", "tg_4stage_median_pct", "tg_4stage_max_pct",
               "hybrid_wavg_5y_4stage_pct", "hybrid_wavg_10y_4stage_pct",
               "delta_5y_vs_default_pp", "delta_10y_vs_default_pp"]].round(2).to_string(index=False))
    print("Wrote", OUT_DIR, "and", DOC)


if __name__ == "__main__":
    main()
