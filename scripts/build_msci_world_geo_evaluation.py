#!/usr/bin/env python3
"""MSCI World: vollständige Evaluation des Geo-Revenue-Weighted-Modells.

Liest results/msci_world/msci_world_geo_company.csv und erstellt:
- distribution.csv: Verteilung Implied 5J/10J, Prognose (Geo), Delta (Geo) sowie
  Baseline-Vergleich (ungewichtet + indexgewichtet; Mittel, Median, P10/P25/P75/P90,
  IQR, Std, sigma_pos/sigma_neg, Schiefe, Delta>0 / Delta>+10pp).
- regions.csv: USA vs Developed Ex-USA + Kernregionen (Indexgewicht, gew.
  Implied/Prognose/Delta, Median-Delta, Std, Beitrag pp und %).
- currencies_reporting.csv / currencies_market.csv: Währungs-Splits in
  Berichtswährung bzw. Marktwährung.
- sectors.csv, baskets_dominant.csv, baskets_exposure.csv.
- top_bottom_attribution.csv / top_bottom_summary.csv (5J & 10J).
- scenarios.csv: Baseline, -2pp, +2pp, US 3%, US 7%; Overall/USA/Ex-USA.
- coverage.csv, coverage_by_region.csv, wacc_by_currency.csv.
- evaluation_report.json + evaluation_report.md.

Run:
  python3 scripts/build_msci_world_geo_evaluation.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
GEO_COMPANY = ROOT / "results/msci_world/msci_world_geo_company.csv"
CAPEX_RAW = ROOT / "results/msci_world/geo_capex_company_raw.csv"
OUT = ROOT / "results/msci_world/evaluation"
DOC = ROOT / "docs/msci_world_geo_evaluation.md"

EUROZONE = ["AUT", "BEL", "FIN", "FRA", "DEU", "IRL", "ITA", "NLD", "PRT", "ESP"]
CORE_REGION = {
    "USA": "USA",
    **{c: "Europa/Eurozone" for c in EUROZONE},
    "JPN": "Japan",
    "GBR": "UK",
    "CAN": "Kanada",
    "CHE": "Schweiz",
    "AUS": "Australien",
}
EVAL_REGIONS = ["USA", "Europa/Eurozone", "Japan", "UK", "Kanada", "Schweiz", "Australien", "Rest"]
BASKETS = [
    ("Consumer (PCE)", "geo_bw_consumer"),
    ("B2B/Tech (IP/GFCF)", "geo_bw_b2b"),
    ("Industrials/GFCF", "geo_bw_industrials"),
    ("Other (Fin/RE/Util/HC)", "geo_bw_other"),
]


def wmean(x, w):
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not m.any() or w[m].sum() <= 0:
        return np.nan
    return float(np.sum(w[m] * x[m]) / np.sum(w[m]))


def wquantile(x, w, q):
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not m.any():
        return np.nan
    x = x[m]
    w = w[m]
    order = np.argsort(x)
    x = x[order]
    w = w[order]
    cw = np.cumsum(w) / np.sum(w)
    idx = int(np.searchsorted(cw, q, side="left"))
    idx = min(max(idx, 0), len(x) - 1)
    return float(x[idx])


def distribution_metrics(x, w):
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    fin = np.isfinite(x)
    n_valid = int(fin.sum())
    if n_valid == 0:
        return None, 0
    xv = x[fin]
    wraw = np.where(np.isfinite(w[fin]), w[fin], 0.0)
    mw = wraw > 0
    xw = xv[mw]
    wv = wraw[mw] / wraw[mw].sum() if mw.any() else np.array([])
    mu = float(np.mean(xv))
    mu_w = float(np.sum(wv * xw)) if len(xw) else mu
    med = float(np.median(xv))
    med_w = wquantile(xw, wv, 0.5) if len(xw) else med
    qs = np.percentile(xv, [10, 25, 75, 90])
    if len(xw):
        qw = [wquantile(xw, wv, q) for q in (0.10, 0.25, 0.75, 0.90)]
    else:
        qw = [np.nan] * 4
    std_u = float(np.std(xv, ddof=0))
    std_w = float(np.sqrt(np.sum(wv * (xw - mu_w) ** 2))) if len(xw) else np.nan

    # Asymmetrische Streuung 1: Standardabweichung der positiven bzw. negativen Werte
    def one_sided(vals, weights):
        pos = vals > 0
        neg = vals < 0
        if weights is None:
            sp = float(np.std(vals[pos], ddof=0)) if pos.any() else 0.0
            sn = float(np.std(vals[neg], ddof=0)) if neg.any() else 0.0
            return sp, sn
        ww = weights / weights.sum() if weights.sum() > 0 else weights
        def wstd(mask):
            if not mask.any():
                return 0.0
            m = float(np.sum(ww[mask] * vals[mask]) / ww[mask].sum())
            return float(np.sqrt(np.sum(ww[mask] * (vals[mask] - m) ** 2) / ww[mask].sum()))
        return wstd(pos), wstd(neg)

    sig_pos_u, sig_neg_u = one_sided(xv, None)
    sig_pos_w, sig_neg_w = one_sided(xw, wv) if len(xw) else (np.nan, np.nan)

    # Asymmetrische Streuung 2: RMS-Abweichung vom Gesamtmittel oberhalb/unterhalb des Mittels
    pos_dev_u = xv[xv > mu]
    neg_dev_u = xv[xv < mu]
    sig_pos_dev_u = float(np.sqrt(np.mean((pos_dev_u - mu) ** 2))) if len(pos_dev_u) else 0.0
    sig_neg_dev_u = float(np.sqrt(np.mean((neg_dev_u - mu) ** 2))) if len(neg_dev_u) else 0.0
    if len(xw):
        pdm = xw > mu_w
        ndm = xw < mu_w
        sig_pos_dev_w = float(np.sqrt(np.sum(wv[pdm] * (xw[pdm] - mu_w) ** 2) / wv[pdm].sum())) if pdm.any() else 0.0
        sig_neg_dev_w = float(np.sqrt(np.sum(wv[ndm] * (xw[ndm] - mu_w) ** 2) / wv[ndm].sum())) if ndm.any() else 0.0
    else:
        sig_pos_dev_w = sig_neg_dev_w = np.nan

    skew_u = float(np.mean((xv - mu) ** 3) / (std_u ** 3)) if std_u > 0 else 0.0
    skew_w = float(np.sum(wv * (xw - mu_w) ** 3) / (std_w ** 3)) if len(xw) and std_w > 0 else 0.0
    out = {
        "n_valid": n_valid,
        "mean": (mu, mu_w),
        "median": (med, med_w),
        "p10": (float(qs[0]), float(qw[0])),
        "p25": (float(qs[1]), float(qw[1])),
        "p75": (float(qs[2]), float(qw[2])),
        "p90": (float(qs[3]), float(qw[3])),
        "iqr": (float(qs[2] - qs[1]), float(qw[2] - qw[1])),
        "std": (std_u, std_w),
        "sigma_pos": (sig_pos_u, sig_pos_w),
        "sigma_neg": (sig_neg_u, sig_neg_w),
        "sigma_pos_dev": (sig_pos_dev_u, sig_pos_dev_w),
        "sigma_neg_dev": (sig_neg_dev_u, sig_neg_dev_w),
        "skew": (skew_u, skew_w),
        "share_gt_0_pct": (float(np.mean(xv > 0) * 100), float(np.sum(wv[xw > 0]) * 100) if len(xw) else np.nan),
        "share_gt_10pp_pct": (float(np.mean(xv > 10) * 100), float(np.sum(wv[xw > 10]) * 100) if len(xw) else np.nan),
    }
    return out, n_valid

def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(GEO_COMPANY)
    df["weight_pct"] = pd.to_numeric(df["weight_pct"], errors="coerce").fillna(0.0)
    w = df["weight_pct"].to_numpy() / 100.0
    total_weight_pct = float(df["weight_pct"].sum())
    df["eval_region"] = df["country_iso3"].map(CORE_REGION).fillna("Rest")
    df["region_group"] = np.where(df["country_iso3"] == "USA", "USA", "Developed Ex-USA")
    df["dominant_basket"] = np.argmax(df[[c for _, c in BASKETS]].to_numpy(dtype=float), axis=1)
    df["dominant_basket"] = df["dominant_basket"].map({i: name for i, (name, _) in enumerate(BASKETS)})
    df["geo_delta_5y_pp"] = df["geo_delta_5y"] * 100.0
    df["geo_delta_10y_pp"] = df["geo_delta_10y"] * 100.0
    df["geo_implied_5y_pct"] = df["implied_5y"] * 100.0
    df["geo_implied_10y_pct"] = df["implied_10y"] * 100.0
    df["geo_forecast_5y_pct"] = df["geo_forecast_5y"] * 100.0
    df["geo_forecast_10y_pct"] = df["geo_forecast_10y"] * 100.0
    df["base_delta_5y_pp"] = df["delta_5y"] * 100.0
    df["base_delta_10y_pp"] = df["delta_10y"] * 100.0
    df["base_forecast_5y_pct"] = df["forecast_5y"] * 100.0
    df["base_forecast_10y_pct"] = df["forecast_10y"] * 100.0

    # 1) Verteilung ---------------------------------------------------------
    vars_spec = [
        ("implied_5y", "geo_implied_5y_pct", "%"),
        ("implied_10y", "geo_implied_10y_pct", "%"),
        ("forecast_geo_5y", "geo_forecast_5y_pct", "%"),
        ("forecast_geo_10y", "geo_forecast_10y_pct", "%"),
        ("delta_geo_5y", "geo_delta_5y_pp", "pp"),
        ("delta_geo_10y", "geo_delta_10y_pp", "pp"),
        ("forecast_baseline_5y", "base_forecast_5y_pct", "%"),
        ("forecast_baseline_10y", "base_forecast_10y_pct", "%"),
        ("delta_baseline_5y", "base_delta_5y_pp", "pp"),
        ("delta_baseline_10y", "base_delta_10y_pp", "pp"),
    ]
    dist_rows = []
    dist_json = {}
    for name, col, unit in vars_spec:
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy()
        res, n_valid = distribution_metrics(vals, w)
        if res is None:
            continue
        weight_cov = float(df.loc[np.isfinite(vals) & (df["weight_pct"] > 0), "weight_pct"].sum() / total_weight_pct * 100.0)
        for metric, val in res.items():
            if metric == "n_valid":
                dist_rows.append({"variable": name, "unit": unit, "metric": metric,
                                  "unweighted": val, "index_weighted": val,
                                  "n_valid": n_valid, "weight_covered_pct": weight_cov})
                continue
            u, ww = val
            dist_rows.append({
                "variable": name, "unit": unit, "metric": metric,
                "unweighted": round(float(u), 6) if np.isfinite(u) else np.nan,
                "index_weighted": round(float(ww), 6) if np.isfinite(ww) else np.nan,
                "n_valid": n_valid, "weight_covered_pct": round(weight_cov, 4),
            })
        dist_json[name] = {m: {"unweighted": (None if not np.isfinite(u) else float(u)),
                               "index_weighted": (None if not np.isfinite(ww) else float(ww))}
                           for m, val in res.items() if m != "n_valid"
                           for u, ww in [val]}
        dist_json[name]["n_valid"] = n_valid
        dist_json[name]["weight_covered_pct"] = weight_cov
    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(OUT / "distribution.csv", index=False)

    # Gemeinsame Gruppen-Metriken
    total_contrib_5 = float(df["geo_contribution_5y_pp"].sum())
    total_contrib_10 = float(df["geo_contribution_10y_pp"].sum())
    total_base_contrib_5 = float(df["contribution_5y_pp"].sum())
    total_base_contrib_10 = float(df["contribution_10y_pp"].sum())

    def group_metrics(sub: pd.DataFrame) -> dict:
        sw = sub["weight_pct"].to_numpy() / 100.0
        solved5 = sub["geo_delta_5y"].notna()
        solved10 = sub["geo_delta_10y"].notna()
        w5 = sub.loc[solved5, "weight_pct"]
        w10 = sub.loc[solved10, "weight_pct"]
        o = {
            "n_companies": int(len(sub)),
            "n_solved_5y": int(solved5.sum()),
            "n_solved_10y": int(solved10.sum()),
            "weight_pct": float(sub["weight_pct"].sum()),
            "weight_solved_pct": float(sub.loc[solved5 | solved10, "weight_pct"].sum()),
        }
        for h, wsub in (("5y", w5), ("10y", w10)):
            sol = sub[f"geo_delta_{h}"].notna()
            d = sub.loc[sol, f"geo_delta_{h}_pp"].to_numpy()
            f = sub.loc[sol, f"geo_forecast_{h}_pct"].to_numpy()
            imp = sub.loc[sol, f"geo_implied_{h}_pct"].to_numpy()
            ww = wsub.to_numpy() / 100.0
            o[f"weighted_mean_implied_{h}_pct"] = wmean(imp, ww)
            o[f"weighted_mean_forecast_{h}_pct"] = wmean(f, ww)
            o[f"weighted_mean_delta_{h}_pp"] = wmean(d, ww)
            o[f"median_delta_{h}_pp"] = float(np.median(d)) if len(d) else np.nan
            o[f"std_delta_weighted_{h}_pp"] = float(np.sqrt(np.sum((ww / ww.sum()) * (d - wmean(d, ww)) ** 2))) if len(d) and ww.sum() > 0 else np.nan
            o[f"std_delta_unweighted_{h}_pp"] = float(np.std(d, ddof=0)) if len(d) else np.nan
            o[f"contribution_{h}_pp"] = float(sub[f"geo_contribution_{h}_pp"].sum())
            totc = total_contrib_5 if h == "5y" else total_contrib_10
            o[f"contribution_share_{h}_pct"] = float(o[f"contribution_{h}_pp"] / totc * 100.0) if totc != 0 else np.nan
            o[f"baseline_weighted_mean_delta_{h}_pp"] = wmean(sub.loc[sol, f"base_delta_{h}_pp"].to_numpy(), ww)
            o[f"baseline_contribution_{h}_pp"] = float(sub[f"contribution_{h}_pp"].sum())
        return o

    # 2) Regionen -----------------------------------------------------------
    region_rows = []
    for grp in ["USA", "Developed Ex-USA"]:
        sub = df[df["region_group"] == grp]
        row = {"group_type": "USA_vs_ExUSA", "group": grp}
        row.update(group_metrics(sub))
        region_rows.append(row)
    row = {"group_type": "USA_vs_ExUSA", "group": "Gesamt"}
    row.update(group_metrics(df))
    region_rows.append(row)
    for reg in EVAL_REGIONS:
        sub = df[df["eval_region"] == reg]
        row = {"group_type": "Kernregion", "group": reg}
        row.update(group_metrics(sub))
        region_rows.append(row)
    region_df = pd.DataFrame(region_rows)
    region_df.to_csv(OUT / "regions.csv", index=False)

    # 3) Währungen ----------------------------------------------------------
    def currency_table(col: str) -> pd.DataFrame:
        rows = []
        for ccy, sub in df.groupby(col, dropna=False):
            row = {"currency": ccy}
            row.update(group_metrics(sub))
            rows.append(row)
        rows.append({"currency": "Gesamt", **group_metrics(df)})
        return pd.DataFrame(rows)

    cur_rep = currency_table("reporting_ccy")
    cur_rep.to_csv(OUT / "currencies_reporting.csv", index=False)
    cur_mkt = currency_table("market_ccy")
    cur_mkt.to_csv(OUT / "currencies_market.csv", index=False)

    # WACC-/RF-Zuordnung je Berichtswährung
    wacc_rows = []
    for ccy, sub in df.groupby("reporting_ccy", dropna=False):
        has = sub["wacc"].notna()
        ww = sub["weight_pct"] / 100.0
        wacc_rows.append({
            "reporting_ccy": ccy,
            "n_companies": int(len(sub)),
            "n_wacc_available": int(has.sum()),
            "weight_pct": float(sub["weight_pct"].sum()),
            "weight_wacc_available_pct": float(sub.loc[has, "weight_pct"].sum()),
            "weighted_rf_pct": wmean(sub.loc[has, "rf"].to_numpy() * 100.0, ww[has].to_numpy()),
            "weighted_ke_pct": wmean(sub.loc[has, "ke"].to_numpy() * 100.0, ww[has].to_numpy()),
            "weighted_kd_pct": wmean(sub.loc[has, "kd"].to_numpy() * 100.0, ww[has].to_numpy()),
            "weighted_wacc_pct": wmean(sub.loc[has, "wacc"].to_numpy() * 100.0, ww[has].to_numpy()),
        })
    wacc_df = pd.DataFrame(wacc_rows)
    wacc_df.to_csv(OUT / "wacc_by_currency.csv", index=False)

    # 4) Sektor & Korb ------------------------------------------------------
    sector_rows = []
    for sec, sub in df.groupby("sector", dropna=False):
        row = {"sector": sec}
        row.update(group_metrics(sub))
        sector_rows.append(row)
    sector_df = pd.DataFrame(sector_rows).sort_values("weight_pct", ascending=False)
    sector_df.to_csv(OUT / "sectors.csv", index=False)

    basket_rows = []
    for basket in [b for b, _ in BASKETS]:
        sub = df[df["dominant_basket"] == basket]
        row = {"basket": basket}
        row.update(group_metrics(sub))
        basket_rows.append(row)
    basket_dom = pd.DataFrame(basket_rows)
    basket_dom.to_csv(OUT / "baskets_dominant.csv", index=False)

    # Fraktionale Korb-Attribution: Gewicht * Business-Gewicht
    basket_exposure_rows = []
    for basket, col in BASKETS:
        frac = df[col].to_numpy(dtype=float)
        fw = df["weight_pct"].to_numpy(dtype=float) * frac / 100.0
        out = {"basket": basket, "n_companies": int((frac > 0).sum()),
               "exposure_weight_pct": float(np.nansum(df["weight_pct"].to_numpy() * frac))}
        for h in ["5y", "10y"]:
            delta = df[f"geo_delta_{h}_pp"].to_numpy()
            imp = df[f"geo_implied_{h}_pct"].to_numpy()
            fc = df[f"geo_forecast_{h}_pct"].to_numpy()
            m = np.isfinite(delta) & np.isfinite(fc) & (fw > 0)
            out[f"weighted_mean_implied_{h}_pct"] = wmean(imp[m], fw[m])
            out[f"weighted_mean_forecast_{h}_pct"] = wmean(fc[m], fw[m])
            out[f"weighted_mean_delta_{h}_pp"] = wmean(delta[m], fw[m])
            out[f"contribution_{h}_pp"] = float(np.sum(frac[m] * df.loc[m, f"geo_contribution_{h}_pp"].to_numpy()))
            totc = total_contrib_5 if h == "5y" else total_contrib_10
            out[f"contribution_share_{h}_pct"] = float(out[f"contribution_{h}_pp"] / totc * 100.0) if totc != 0 else np.nan
        basket_exposure_rows.append(out)
    basket_exp = pd.DataFrame(basket_exposure_rows)
    basket_exp.to_csv(OUT / "baskets_exposure.csv", index=False)

    # 5) Top/Bottom-Attribution --------------------------------------------
    att_rows = []
    att_summary = []
    for h in ["5y", "10y"]:
        sub = df[df[f"geo_delta_{h}"].notna()].copy()
        sub["contribution_pp"] = sub[f"geo_contribution_{h}_pp"]
        tot = float(sub["contribution_pp"].sum())
        for side, s in (("top10_positive", sub.sort_values("contribution_pp", ascending=False).head(10)),
                        ("bottom10_negative", sub.sort_values("contribution_pp", ascending=True).head(10))):
            s = s.reset_index(drop=True)
            cum = 0.0
            for rank, r in s.iterrows():
                contrib = float(r["contribution_pp"])
                cum += contrib
                att_rows.append({
                    "horizon": h,
                    "side": side,
                    "rank": int(rank + 1),
                    "xls_ticker": r.get("xls_ticker", ""),
                    "symbol": r.get("symbol", ""),
                    "name": r.get("name", ""),
                    "country_iso3": r.get("country_iso3", ""),
                    "sector": r.get("sector", ""),
                    "reporting_ccy": r.get("reporting_ccy", ""),
                    "weight_pct": float(r["weight_pct"]),
                    "implied_pct": float(r[f"geo_implied_{h}_pct"]),
                    "forecast_geo_pct": float(r[f"geo_forecast_{h}_pct"]),
                    "delta_pp": float(r[f"geo_delta_{h}_pp"]),
                    "contribution_pp": contrib,
                    "share_of_total_delta_pct": (contrib / tot * 100.0) if tot != 0 else np.nan,
                    "cumulative_share_pct": (cum / tot * 100.0) if tot != 0 else np.nan,
                })
            att_summary.append({
                "horizon": h, "side": side, "n": int(len(s)),
                "sum_weight_pct": float(s["weight_pct"].sum()),
                "sum_contribution_pp": float(s["contribution_pp"].sum()),
                "share_of_total_delta_pct": (float(s["contribution_pp"].sum()) / tot * 100.0) if tot != 0 else np.nan,
                "total_index_delta_pp": tot,
                "all_contributions_sum_pp": float(sub["geo_contribution_5y_pp"].sum() if h == "5y" else sub["geo_contribution_10y_pp"].sum()),
            })
    att_df = pd.DataFrame(att_rows)
    att_df.to_csv(OUT / "top_bottom_attribution.csv", index=False)
    att_sum = pd.DataFrame(att_summary)
    att_sum.to_csv(OUT / "top_bottom_summary.csv", index=False)

    # 6) Szenarien ----------------------------------------------------------
    scen_rows = []
    groups = [
        ("Overall", df),
        ("USA", df[df["region_group"] == "USA"]),
        ("Developed Ex-USA", df[df["region_group"] == "Developed Ex-USA"]),
    ] + [(reg, df[df["eval_region"] == reg]) for reg in EVAL_REGIONS]
    scen_specs = [
        ("baseline", "geo_forecast_{h}", "geo_delta_{h}"),
        ("down_2pp", "geo_forecast_down2_{h}", "geo_delta_down2_{h}"),
        ("up_2pp", "geo_forecast_up2_{h}", "geo_delta_up2_{h}"),
        ("us_3pct", "geo_forecast_us3_{h}", "geo_delta_us3_{h}"),
        ("us_5pct", "geo_forecast_us5_{h}", "geo_delta_us5_{h}"),
        ("us_7pct", "geo_forecast_us7_{h}", "geo_delta_us7_{h}"),
        ("exus_down_2pp", "geo_forecast_exus_down2_{h}", "geo_delta_exus_down2_{h}"),
        ("exus_up_2pp", "geo_forecast_exus_up2_{h}", "geo_delta_exus_up2_{h}"),
    ]
    for h in ["5y", "10y"]:
        for gname, gdf in groups:
            ww_all = gdf["weight_pct"] / 100.0
            base_f = gdf[f"geo_forecast_{h}_pct"].to_numpy()
            base_d = gdf[f"geo_delta_{h}_pp"].to_numpy()
            base_f_w = wmean(base_f, ww_all.to_numpy())
            base_d_w = wmean(base_d, ww_all.to_numpy())
            for sname, fcol, dcol in scen_specs:
                fc_col = fcol.format(h=h)
                dl_col = dcol.format(h=h)
                if fc_col not in gdf.columns:
                    continue
                fc = gdf[fc_col].to_numpy() * 100.0
                dl = gdf[dl_col].to_numpy() * 100.0
                m = np.isfinite(dl) & np.isfinite(fc)
                ww = ww_all.to_numpy()[m]
                scen_rows.append({
                    "horizon": h, "group": gname, "scenario": sname,
                    "n_solved": int(m.sum()),
                    "weight_pct": float(gdf.loc[m, "weight_pct"].sum()),
                    "weighted_mean_forecast_pct": wmean(fc[m], ww),
                    "weighted_mean_delta_pp": wmean(dl[m], ww),
                    "unweighted_mean_delta_pp": float(np.mean(dl[m])) if m.any() else np.nan,
                    "median_delta_pp": float(np.median(dl[m])) if m.any() else np.nan,
                    "share_delta_gt_0_weighted_pct": float(np.sum(ww[dl[m] > 0]) / ww.sum() * 100.0) if len(ww) and ww.sum() > 0 else np.nan,
                    "change_forecast_vs_baseline_pp": wmean(fc[m], ww) - base_f_w if np.isfinite(base_f_w) else np.nan,
                    "change_delta_vs_baseline_pp": wmean(dl[m], ww) - base_d_w if np.isfinite(base_d_w) else np.nan,
                })
    scen_df = pd.DataFrame(scen_rows)
    scen_df.to_csv(OUT / "scenarios.csv", index=False)

    # 7) Coverage -----------------------------------------------------------
    capex_raw = pd.read_csv(CAPEX_RAW) if CAPEX_RAW.exists() else pd.DataFrame()
    capex_valid_5 = set(capex_raw.loc[capex_raw.get("capex_cagr_5y_usd", pd.Series(dtype=float)).notna(), "xls_row_id"]) if len(capex_raw) else set()
    capex_valid_10 = set(capex_raw.loc[capex_raw.get("capex_cagr_10y_usd", pd.Series(dtype=float)).notna(), "xls_row_id"]) if len(capex_raw) else set()
    df["_capex_valid_5"] = df["xls_row_id"].isin(capex_valid_5)
    df["_capex_valid_10"] = df["xls_row_id"].isin(capex_valid_10)
    geoTv = df["geo_method"].astype(str).str.startswith("tradingview")
    geoAI = geoTv & (pd.to_numeric(df["geo_ai_share"], errors="coerce").fillna(0.0) > 0)
    geoRuleOnly = geoTv & ~geoAI
    geoFB = ~geoTv
    cov = []
    def covrow(metric, mask, notes=""):
        sub = df[mask]
        cov.append({
            "metric": metric,
            "n_companies": int(len(sub)),
            "weight_pct": float(sub["weight_pct"].sum()),
            "share_of_companies_pct": float(len(sub) / len(df) * 100.0),
            "share_of_weight_pct": float(sub["weight_pct"].sum() / total_weight_pct * 100.0),
            "notes": notes,
        })
    covrow("MSCI World Titel (Gesamt)", pd.Series(True, index=df.index), "1.213 Positionen, Gewichte auf 100% normalisiert")
    covrow("Geo-Exposure aus TradingView-Regionen", geoTv, "letztes Geschäftsjahr, auf 8 Blöcke normalisiert")
    covrow("davon rein regelbasiert", geoRuleOnly, "kein AI-Fallback-Anteil")
    covrow("davon mit AI-Fallback-Anteil", geoAI, "mindestens ein Label per microsoft-decision-1.1")
    covrow("davon Heimatland-Fallback", geoFB, "keine/keine nutzbaren Regionsegmente")
    covrow("Implied 5J gelöst", df["implied_5y"].notna(), "Reverse-DCF gelöst")
    covrow("Implied 10J gelöst", df["implied_10y"].notna(), "Reverse-DCF gelöst")
    covrow("Geo-Delta 5J verfügbar", df["geo_delta_5y"].notna(), "Implied und Geo-Prognose vorhanden")
    covrow("Geo-Delta 10J verfügbar", df["geo_delta_10y"].notna(), "Implied und Geo-Prognose vorhanden")
    covrow("Business-Gewichte verfügbar", df[[c for _, c in BASKETS]].notna().all(axis=1), "TradingView-Business-Segmente bzw. Legacy-Fallback")
    if "business_mix_source" in df.columns:
        tvb = df["business_mix_source"].eq("tradingview_business")
        covrow("Business-Mix aus TradingView-Business-Segmenten", tvb, "letztes Geschäftsjahr, Regeln + AI")
        covrow("Business-Mix Legacy-Fallback", ~tvb, "Abdeckung <50 % oder fehlendes TV-Mapping")
    covrow("WACC verfügbar", df["wacc"].notna(), "währungsspezifischer risikofreier Zins")
    covrow("Reporting-Währung FX-zugeordnet", df["reporting_ccy"].notna(), "FX-Drift je Berichtswährung")
    covrow("Marktwährung vorhanden", df["market_ccy"].notna(), "")
    covrow("CapEx-Sample 5J verfügbar", df["_capex_valid_5"], "annualer Cashflow, nicht für alle Titel vorhanden")
    covrow("CapEx-Sample 10J verfügbar", df["_capex_valid_10"], "")
    covrow("CapEx-Geo-Wachstum 5J verfügbar", df["geo_capex_growth_5y"].notna(), "Blockmodell mit Fallback")
    covrow("CapEx-Geo-Wachstum 10J verfügbar", df["geo_capex_growth_10y"].notna(), "")
    cov_df = pd.DataFrame(cov)
    cov_df.to_csv(OUT / "coverage.csv", index=False)

    cov_reg_rows = []
    for reg in EVAL_REGIONS + ["Developed Ex-USA"]:
        if reg == "Developed Ex-USA":
            sub = df[df["region_group"] == "Developed Ex-USA"]
        else:
            sub = df[df["eval_region"] == reg]
        sub_tv = sub[sub["geo_method"].astype(str).str.startswith("tradingview")]
        sub_ai = sub_tv[pd.to_numeric(sub_tv["geo_ai_share"], errors="coerce").fillna(0.0) > 0]
        sub_fb = sub[~sub["geo_method"].astype(str).str.startswith("tradingview")]
        cov_reg_rows.append({
            "region": reg,
            "n_companies": int(len(sub)),
            "weight_pct": float(sub["weight_pct"].sum()),
            "geo_tv_weight_pct": float(sub_tv["weight_pct"].sum()),
            "geo_ai_weight_pct": float(sub_ai["weight_pct"].sum()),
            "geo_fallback_n": int(len(sub_fb)),
            "geo_fallback_weight_pct": float(sub_fb["weight_pct"].sum()),
            "geo_fallback_quote_weight_pct": float(sub_fb["weight_pct"].sum() / sub["weight_pct"].sum() * 100.0) if sub["weight_pct"].sum() > 0 else np.nan,
            "implied_solved_5y_weight_pct": float(sub.loc[sub["implied_5y"].notna(), "weight_pct"].sum()),
            "implied_solved_10y_weight_pct": float(sub.loc[sub["implied_10y"].notna(), "weight_pct"].sum()),
            "wacc_available_weight_pct": float(sub.loc[sub["wacc"].notna(), "weight_pct"].sum()),
            "reporting_ccy_present_weight_pct": float(sub.loc[sub["reporting_ccy"].notna(), "weight_pct"].sum()),
            "capex_sample_5y_weight_pct": float(sub.loc[sub["_capex_valid_5"], "weight_pct"].sum()),
        })
    cov_reg = pd.DataFrame(cov_reg_rows)
    cov_reg.to_csv(OUT / "coverage_by_region.csv", index=False)

    # 8) Report-JSON + Markdown --------------------------------------------
    # Kernwerte aus distribution fuer JSON
    def get_metric(var, metric, weighted=True):
        sub = dist_df[(dist_df.variable == var) & (dist_df.metric == metric)]
        if not len(sub):
            return None
        col = "index_weighted" if weighted else "unweighted"
        v = sub.iloc[0][col]
        return None if pd.isna(v) else float(v)

    # Abstimmung Summe der Beitraege = Gesamt-Index-Delta
    recon_rows = []
    for h in ["5y", "10y"]:
        sol = df[df[f"geo_delta_{h}"].notna()]
        wgt = float(sol["weight_pct"].sum())
        sum_contrib = float(sol[f"geo_contribution_{h}_pp"].sum())
        wmean_pp = float((sol["weight_pct"] / 100.0 * sol[f"geo_delta_{h}_pp"]).sum() / (wgt / 100.0)) if wgt > 0 else np.nan
        recon_rows.append({
            "horizon": h,
            "n_solved": int(len(sol)),
            "weight_solved_pct": wgt,
            "sum_contributions_pp": sum_contrib,
            "sum_contributions_equals_weighted_delta_times_solved_weight": bool(abs(sum_contrib - wmean_pp * wgt / 100.0) < 1e-6),
            "weighted_mean_delta_solved_pp": wmean_pp,
            "weighted_mean_times_solved_weight_pp": wmean_pp * wgt / 100.0,
        })
    recon_df = pd.DataFrame(recon_rows)
    recon_df.to_csv(OUT / "delta_reconciliation.csv", index=False)

    biz_metrics = {}
    if "business_mix_source" in df.columns:
        def _wm_biz(col):
            x = pd.to_numeric(df[col], errors="coerce")
            m = x.notna() & (df["weight_pct"] > 0)
            return float((x[m] * df.loc[m, "weight_pct"]).sum() / df.loc[m, "weight_pct"].sum()) if m.any() else None
        tvb_mask = df["business_mix_source"].eq("tradingview_business")
        biz_metrics = {
            "sources": df["business_mix_source"].value_counts(dropna=False).to_dict(),
            "methods": df["business_method"].value_counts(dropna=False).to_dict() if "business_method" in df.columns else {},
            "tv_companies": int(tvb_mask.sum()),
            "tv_weight_pct": float(df.loc[tvb_mask, "weight_pct"].sum()),
            "fallback_companies": int((~tvb_mask).sum()),
            "fallback_weight_pct": float(df.loc[~tvb_mask, "weight_pct"].sum()),
            "weighted_share_covered": _wm_biz("business_share_covered"),
            "weighted_ai_share": _wm_biz("business_ai_share"),
            "weighted_generic_share": _wm_biz("business_generic_share"),
        }

    report = {
        "n_companies": int(len(df)),
        "total_weight_pct": total_weight_pct,
        "delta_reconciliation": recon_rows,
        "sum_geo_contribution_5y_pp": total_contrib_5,
        "sum_geo_contribution_10y_pp": total_contrib_10,
        "sum_baseline_contribution_5y_pp": total_base_contrib_5,
        "sum_baseline_contribution_10y_pp": total_base_contrib_10,
        "validation": {
            "weighted_mean_geo_delta_5y_pp": get_metric("delta_geo_5y", "mean", True),
            "check_sum_contrib_over_weight_5y_pp": total_contrib_5 / (df.loc[df["geo_delta_5y"].notna(), "weight_pct"].sum() / 100.0),
            "sum_contrib_equals_weighted_delta_5y": bool(abs(total_contrib_5 - get_metric("delta_geo_5y", "mean", True) * (df.loc[df["geo_delta_5y"].notna(), "weight_pct"].sum() / 100.0)) < 1e-6),
        },
        "distribution": dist_json,
        "top_bottom_summary": att_sum.to_dict(orient="records"),
        "coverage": cov_df.to_dict(orient="records"),
        "business_mix": biz_metrics,
        "scenarios_overall": scen_df[scen_df.group == "Overall"].to_dict(orient="records"),
    }
    (OUT / "evaluation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    # Markdown-Report
    md = []
    md.append("# MSCI World – Geo-Revenue-Weighted Makro-Exposure: Evaluation\n")
    md.append("Stand: 19.12.2026. Alle Angaben in % bzw. Prozentpunkten (pp). "
              "Implieds/Prognosen in Berichtswährung; Delta = Implied − Geo-Prognose. Keine Anlageberatung.\n")
    md.append("## 1. Verteilung (Geo-Modell, indexgewichtet / ungewichtet)\n")
    md.append("| Variable | Mittel (gew.) | Mittel (unw.) | Median (gew.) | P10 | P25 | P75 | P90 | Std (gew.) | Std (unw.) | σ_pos (gew.) | σ_neg (gew.) | Schiefe (gew.) |\n")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for var, label in [
        ("implied_5y", "Implied 5J"), ("implied_10y", "Implied 10J"),
        ("forecast_geo_5y", "Prognose 5J (Geo)"), ("forecast_geo_10y", "Prognose 10J (Geo)"),
        ("delta_geo_5y", "Delta 5J (Geo)"), ("delta_geo_10y", "Delta 10J (Geo)"),
        ("delta_baseline_5y", "Delta 5J (Baseline)"), ("delta_baseline_10y", "Delta 10J (Baseline)"),
    ]:
        def f(metric, weighted=True):
            v = get_metric(var, metric, weighted)
            return "–" if v is None else f"{v:.2f}"
        md.append(f"| {label} | {f('mean')} | {f('mean', False)} | {f('median')} | {f('p10', False)} | {f('p25', False)} | {f('p75', False)} | {f('p90', False)} | {f('std')} | {f('std', False)} | {f('sigma_pos')} | {f('sigma_neg')} | {f('skew')} |\n")
    md.append("\nDelta-Verteilung (Geo): σ_pos/σ_neg = Std der positiven/negativen Werte; σ_pos_dev/σ_neg_dev = RMS-Abweichung vom Gesamtmittel (jeweils indexgewichtet).\n\n")
    md.append("| Delta | Anteil > 0 (Anzahl) | Anteil > 0 (Gewicht) | Anteil > +10 pp (Anzahl) | Anteil > +10 pp (Gewicht) | σ_pos (gew.) | σ_neg (gew.) | σ_pos_dev (gew.) | σ_neg_dev (gew.) |\n")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    def fpct(v):
        return "–" if v is None else f"{v:.1f}%"
    def fpp(v):
        return "–" if v is None else f"{v:.1f} pp"
    for var, label in [("delta_geo_5y", "Delta 5J"), ("delta_geo_10y", "Delta 10J")]:
        md.append(f"| {label} | {fpct(get_metric(var, 'share_gt_0_pct', False))} | {fpct(get_metric(var, 'share_gt_0_pct'))} | "
                  f"{fpct(get_metric(var, 'share_gt_10pp_pct', False))} | {fpct(get_metric(var, 'share_gt_10pp_pct'))} | "
                  f"{fpp(get_metric(var, 'sigma_pos'))} | {fpp(get_metric(var, 'sigma_neg'))} | "
                  f"{fpp(get_metric(var, 'sigma_pos_dev'))} | {fpp(get_metric(var, 'sigma_neg_dev'))} |\n")
    md.append("\nDefinition Gesamt-Index-Delta: Summe der gewichteten Beiträge = **" + f"{total_contrib_5:.3f} pp (5J) / {total_contrib_10:.3f} pp (10J)" + "** auf gelöstem Gewicht; der indexgewichtete Mittelwert der gelösten Titel ist "
              + f"**{total_contrib_5 / (df.loc[df['geo_delta_5y'].notna(), 'weight_pct'].sum() / 100.0):.3f} pp (5J) / {total_contrib_10 / (df.loc[df['geo_delta_10y'].notna(), 'weight_pct'].sum() / 100.0):.3f} pp (10J)** (Gewicht 99,863 %).\n")
    md.append("\n## 2. Regionen (Berichtswährung = Lokalwährung je Unternehmen)\n")
    md.append("| Region | Gewicht % | Implied 5J % | Prognose 5J % | Delta 5J pp | Median Delta 5J pp | Beitrag 5J pp | Anteil Gesamt-Delta 5J % | Delta 10J pp | Beitrag 10J pp |\n")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for _, r in region_df.iterrows():
        md.append(f"| {r['group']} | {r['weight_pct']:.2f} | {r['weighted_mean_implied_5y_pct']:.2f} | "
                  f"{r['weighted_mean_forecast_5y_pct']:.2f} | {r['weighted_mean_delta_5y_pp']:.2f} | "
                  f"{r['median_delta_5y_pp']:.2f} | {r['contribution_5y_pp']:.2f} | {r['contribution_share_5y_pct']:.1f}% | "
                  f"{r['weighted_mean_delta_10y_pp']:.2f} | {r['contribution_10y_pp']:.2f} |\n")
    md.append("\n## 3. Währungen (alle Berichtswährungen; Werte in Lokalwährung je Unternehmen)\n")
    md.append("| Währung | Gewicht % | Delta 5J pp | Delta 10J pp | Beitrag 5J pp | Anteil 5J % |\n")
    md.append("|---|---:|---:|---:|---:|---:|\n")
    cr = cur_rep[cur_rep.currency != "Gesamt"].sort_values("weight_pct", ascending=False)
    for _, r in cr.iterrows():
        md.append(f"| {r['currency']} | {r['weight_pct']:.2f} | {r['weighted_mean_delta_5y_pp']:.2f} | "
                  f"{r['weighted_mean_delta_10y_pp']:.2f} | {r['contribution_5y_pp']:.2f} | {r['contribution_share_5y_pct']:.1f}% |\n")
    md.append("\n## 4. Sektor-/Korb-Split\n")
    md.append("| Korb (dominant) | Titel | Gewicht % | Delta 5J pp | Delta 10J pp | Beitrag 5J pp | Anteil 5J % |\n")
    md.append("|---|---:|---:|---:|---:|---:|---:|\n")
    for _, r in basket_dom.iterrows():
        md.append(f"| {r['basket']} | {r['n_companies']} | {r['weight_pct']:.2f} | {r['weighted_mean_delta_5y_pp']:.2f} | "
                  f"{r['weighted_mean_delta_10y_pp']:.2f} | {r['contribution_5y_pp']:.2f} | {r['contribution_share_5y_pct']:.1f}% |\n")
    md.append("\n| Korb (fraktional nach Business-Gewicht) | Exposure-Gewicht % | Delta 5J pp | Delta 10J pp | Beitrag 5J pp | Anteil 5J % |\n")
    md.append("|---|---:|---:|---:|---:|---:|\n")
    for _, r in basket_exp.iterrows():
        md.append(f"| {r['basket']} | {r['exposure_weight_pct']:.2f} | {r['weighted_mean_delta_5y_pp']:.2f} | "
                  f"{r['weighted_mean_delta_10y_pp']:.2f} | {r['contribution_5y_pp']:.2f} | {r['contribution_share_5y_pct']:.1f}% |\n")
    md.append("\n| GICS-Sektor | Titel | Gewicht % | Delta 5J pp | Delta 10J pp | Beitrag 5J pp | Anteil 5J % |\n")
    md.append("|---|---:|---:|---:|---:|---:|---:|\n")
    for _, r in sector_df.iterrows():
        md.append(f"| {r['sector']} | {r['n_companies']} | {r['weight_pct']:.2f} | {r['weighted_mean_delta_5y_pp']:.2f} | "
                  f"{r['weighted_mean_delta_10y_pp']:.2f} | {r['contribution_5y_pp']:.2f} | {r['contribution_share_5y_pct']:.1f}% |\n")
    md.append("\n## 5. Top-10 / Bottom-10-Attribution\n")
    md.append("| Horizont | Seite | Beitrag Summe pp | Anteil Gesamt-Delta % | Titel |\n")
    md.append("|---|---|---:|---:|---|\n")
    for _, r in att_sum.iterrows():
        md.append(f"| {r['horizon']} | {r['side']} | {r['sum_contribution_pp']:.2f} | {r['share_of_total_delta_pct']:.1f}% | {r['n']} |\n")
    md.append("\nTop-10 / Bottom-10 (5J und 10J):\n\n")
    md.append("| Horizont | Seite | Rang | Ticker | Name | Gewicht % | Delta pp | Beitrag pp | Anteil Gesamt-Delta % |\n")
    md.append("|---|---|---:|---|---|---:|---:|---:|---:|\n")
    for _, r in att_df.iterrows():
        md.append(f"| {r['horizon']} | {r['side']} | {r['rank']} | {r['xls_ticker']} | {r['name']} | {r['weight_pct']:.2f} | "
                  f"{r['delta_pp']:.2f} | {r['contribution_pp']:.2f} | {r['share_of_total_delta_pct']:.1f}% |\n")
    md.append("\n## 6. Szenarien (Overall)\n")
    md.append("| Horizont | Szenario | Prognose gew. % | Delta gew. pp | Delta ungew. pp | Anteil Delta > 0 gew. % | Änderung Delta vs. Baseline pp |\n")
    md.append("|---|---|---:|---:|---:|---:|---:|\n")
    so = scen_df[scen_df.group == "Overall"]
    for _, r in so.iterrows():
        md.append(f"| {r['horizon']} | {r['scenario']} | {r['weighted_mean_forecast_pct']:.2f} | {r['weighted_mean_delta_pp']:.2f} | "
                  f"{r['unweighted_mean_delta_pp']:.2f} | {r['share_delta_gt_0_weighted_pct']:.1f}% | {r['change_delta_vs_baseline_pp']:.2f} |\n")
    md.append("\n## 7. Coverage\n")
    md.append("| Kennzahl | Titel | Gewicht % | Anteil Gewicht % |\n")
    md.append("|---|---:|---:|---:|\n")
    for _, r in cov_df.iterrows():
        md.append(f"| {r['metric']} | {r['n_companies']} | {r['weight_pct']:.2f} | {r['share_of_weight_pct']:.2f}% |\n")
    if biz_metrics:
        md.append("\n### Business-Mix (TradingView-Business-Segmente)\n")
        md.append(f"- Quelle: TradingView-Business-Segmente (neuestes Geschäftsjahr), Regeln + AI; **{biz_metrics['tv_companies']} Titel** mit TV-Business-Mix ({biz_metrics['tv_weight_pct']:.2f} % Gewicht), **{biz_metrics['fallback_companies']} Titel** Legacy-Fallback ({biz_metrics['fallback_weight_pct']:.2f} % Gewicht; Abdeckung <50 % oder fehlendes TV-Mapping).\n")
        if biz_metrics.get("weighted_share_covered") is not None:
            md.append(f"- Gewichtete Segment-Abdeckung der TV-Titel: {biz_metrics['weighted_share_covered'] * 100:.2f} %; AI-Anteil am genutzten Segmentumsatz: {(biz_metrics.get('weighted_ai_share') or 0) * 100:.2f} %; gewichteter Generic-Anteil: {(biz_metrics.get('weighted_generic_share') or 0) * 100:.2f} %.\n")
        md.append("- 2D-Matrix Region × Business: `results/msci_world/msci_world_region_business_matrix.csv`; Methodik und Matrix: `docs/msci_world_tv_business_mix.md`.\n")
    md.append("\n## 8. Validierung\n")
    md.append(f"- Summe der Geo-Beiträge = Gesamt-Index-Delta: {total_contrib_5:.4f} pp (5J); {total_contrib_10:.4f} pp (10J).\n")
    md.append(f"- Indexgewichteter Mittelwert der gelösten Titel (99,863 % Gewicht): {total_contrib_5 / (df.loc[df['geo_delta_5y'].notna(), 'weight_pct'].sum() / 100.0):.4f} pp (5J); {total_contrib_10 / (df.loc[df['geo_delta_10y'].notna(), 'weight_pct'].sum() / 100.0):.4f} pp (10J).\n")
    md.append(f"- Indexgewicht gelöst: {df.loc[df['geo_delta_5y'].notna(), 'weight_pct'].sum():.3f}% (5J) bzw. {df.loc[df['geo_delta_10y'].notna(), 'weight_pct'].sum():.3f}% (10J).\n")
    md.append(f"- Top-10/Bottom-10-Summen und Gesamt-Delta: siehe top_bottom_summary.csv.\n")
    md.append("\n### Methodische Hinweise\n")
    md.append("- Geo-Blöcke: USA, Eurozone, Japan, UK, Kanada, Schweiz, China/APAC, Rest der Welt/Global; Regionlabels aus TradingView, Regeln + AI-Fallback.\n")
    md.append("- 2D-Modell: `g_i = alpha_i + Σ_k w_i,k · beta_k · (Σ_r w_i,r · g_k,r)`; Berichtswährung über FX-Drift; Alpha auf Baseline kalibriert.\n")
    md.append("- CapEx: gleiches Geo-Prinzip; Einzelland-Revenue-Labels (z. B. Frankreich) nutzen das Länder-CapEx-Wachstum, Mehrregionen-/AI-Labels das Block-CapEx-Wachstum. Winsorisierter Mittelwert (5%/95%) der USD-CAGRs aus annualen Cashflows; n, Std, SE und 95%-KI in `geo_capex_growth_by_block.csv` bzw. `geo_capex_growth_by_country.csv`. Separater Prognose-Input; bestehende Reverse-DCF-Gleichungen unverändert.\n")
    md.append("- Stichprobe CapEx: alle verfügbaren MSCI-World-Unternehmen je Block (USA inkl. S&P-500-Annual-XLSX); keine Zufallsauswahl nötig, da Vollstichprobe der verfügbaren Daten. Die einzige Zeile mit Gewicht 0 (CSU.TO-Dublette) zählt in der ungewichteten Verteilung mit, nicht im Indexgewicht.\n")
    md.append("- B2B/IP nutzt mangels Länder-IP-Serie GFCF als Investitionsproxy; Other-Beta = 1,0; Alpha_i ist auf die Baseline bei Heimatblock-Exposition kalibriert.\n")
    md.append("- Business-Mix: `w_i,k` aus TradingView-Business-Segmenten (letztes Geschäftsjahr; Regeln + AI je Segment-Label/Sektor, GICS-Fallback für generische Labels); bei Abdeckung <50 % oder fehlendem TV-Mapping Fallback auf das bisherige Business-Manifest. Details: `docs/msci_world_tv_business_mix.md`.\n")
    md.append("- Keine Anlageberatung.\n")
    md_text = "".join(md)
    (OUT / "evaluation_report.md").write_text(md_text, encoding="utf-8")
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text(md_text, encoding="utf-8")
    print("Evaluation fertig:", OUT)
    print("Distribution:", len(dist_df), "Zeilen; Regionen:", len(region_df), "; Szenarien:", len(scen_df))
    print("Summe Geo-Beitrag 5J/10J:", round(total_contrib_5, 4), round(total_contrib_10, 4))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
