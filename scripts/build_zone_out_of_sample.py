#!/usr/bin/env python3
"""Out-of-Sample-Prüfung der Delta-Average-Zonen.

Die Zonengrenzen in build_healthy_zone.py / build_msci_world_geo_history.py
werden in-sample aus der gesamten Historie geschätzt. Hier werden sie
walk-forward (expandierendes Fenster, Mindesthistorie 36 Monate) und im
Split-Sample (erste 60 % Kalibrierung, letzte 40 % Test) geschätzt und gegen
die In-Sample-Zonen sowie die realisierten Outcomes (Dow, S&P 500) geprüft.

Inputs:
  results/healthy_zone/healthy_zone_monthly.csv
  results/msci_world/msci_world_geo_delta_history_monthly.csv
Outputs:
  results/zone_out_of_sample/zone_oos_labels.csv
  results/zone_out_of_sample/zone_oos_agreement.csv
  results/zone_out_of_sample/zone_oos_outcomes.csv
  results/zone_out_of_sample/zone_oos_rank_corr.csv
  results/zone_out_of_sample/zone_oos_thresholds.csv
  results/zone_out_of_sample/zone_split_sample.csv
  results/zone_out_of_sample/zone_oos_summary.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "zone_out_of_sample"
MIN_HIST = 36

Z_STRESS = "Stress (< −1σ)"
Z_WARN = "Warnung (−1σ bis 0)"
Z_HEALTHY = "Gesund (0 bis +1,5σ)"
Z_HOT = "Heiß (+1,5σ bis +2,3σ)"
Z_OVER = "Überhitzt (≥ +2,3σ)"
Z_LABELS = [Z_STRESS, Z_WARN, Z_HEALTHY, Z_HOT, Z_OVER]
P_LABELS = ["Stress (unter P20)", "Warnung (P20–P50)", "Gesund (P50–P80)", "Heiß (P80–P90)", "Überhitzt (über P90)"]
Z_ORDER = {lab: i for i, lab in enumerate(Z_LABELS)}
P_ORDER = {lab: i for i, lab in enumerate(P_LABELS)}


def fit_thresholds(x: np.ndarray, min_hist: int = MIN_HIST) -> dict | None:
    x = x[np.isfinite(x)]
    if len(x) < min_hist:
        return None
    neg = x[x < 0]
    pos = x[x > 0]
    if len(neg) < 2 or len(pos) < 2:
        return None
    q20, q50, q80, q90 = [float(np.quantile(x, q)) for q in (0.2, 0.5, 0.8, 0.9)]
    return {
        "n_hist": int(len(x)),
        "sd_neg": float(np.std(neg, ddof=1)),
        "sd_pos": float(np.std(pos, ddof=1)),
        "q20": q20, "q50": q50, "q80": q80, "q90": q90,
    }


def label_z(v: float, th: dict):
    if not np.isfinite(v):
        return None
    z = v / th["sd_neg"] if v < 0 else v / th["sd_pos"]
    if z < -1.0:
        return Z_STRESS
    if z < 0.0:
        return Z_WARN
    if z < 1.5:
        return Z_HEALTHY
    if z < 2.3:
        return Z_HOT
    return Z_OVER


def label_p(v: float, th: dict):
    if not np.isfinite(v):
        return None
    if v < th["q20"]:
        return P_LABELS[0]
    if v < th["q50"]:
        return P_LABELS[1]
    if v < th["q80"]:
        return P_LABELS[2]
    if v < th["q90"]:
        return P_LABELS[3]
    return P_LABELS[4]


def build_series() -> list[dict]:
    hz = pd.read_csv(ROOT / "results/healthy_zone/healthy_zone_monthly.csv", parse_dates=["date"])
    mw = pd.read_csv(ROOT / "results/msci_world/msci_world_geo_delta_history_monthly.csv", parse_dates=["date"])
    series = []
    for idx, g in hz.groupby("index"):
        for h in (5, 10):
            d = g.sort_values("date")
            series.append({
                "dataset": "healthy_zone",
                "group": idx,
                "horizon_y": h,
                "date": d["date"].values,
                "x": pd.to_numeric(d[f"delta_avg_{h}y"], errors="coerce").values * 100.0,
                "z_full": d[f"z_zone_{h}y"].where(d[f"z_zone_{h}y"].notna(), None).values,
                "p_full": d[f"pct_zone_{h}y"].where(d[f"pct_zone_{h}y"].notna(), None).values,
                "fwd_12m": pd.to_numeric(d["fwd_12m_ret"], errors="coerce").values,
                "fwd_3y": pd.to_numeric(d["fwd_3y_cagr"], errors="coerce").values,
                "fwd_vol": pd.to_numeric(d["fwd_3m_vol"], errors="coerce").values,
                "close": pd.to_numeric(d["close"], errors="coerce").values,
            })
    for (grp, h), g in mw.groupby(["group", "horizon_y"]):
        d = g.sort_values("date")
        series.append({
            "dataset": "msci_world",
            "group": grp,
            "horizon_y": int(h),
            "date": d["date"].values,
            "x": pd.to_numeric(d["delta_avg_pp"], errors="coerce").values,
            "z_full": d["z_zone"].where(d["z_zone"].notna(), None).values,
            "p_full": d["pct_zone"].where(d["pct_zone"].notna(), None).values,
            "fwd_12m": np.full(len(d), np.nan),
            "fwd_3y": np.full(len(d), np.nan),
            "fwd_vol": np.full(len(d), np.nan),
            "close": np.full(len(d), np.nan),
        })
    return series


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    series = build_series()

    label_rows, thr_rows, agreement_rows, outcome_rows, corr_rows, split_rows = [], [], [], [], [], []

    for s in series:
        ds, grp, h = s["dataset"], s["group"], s["horizon_y"]
        x, dates = s["x"], s["date"]
        n = len(x)

        # ---------------- Walk-forward ----------------
        z_oos, p_oos = np.full(n, None, dtype=object), np.full(n, None, dtype=object)
        last_th = None
        for i in range(n):
            th = fit_thresholds(x[: i + 1])
            if th is None:
                continue
            last_th = th
            z_oos[i] = label_z(x[i], th)
            p_oos[i] = label_p(x[i], th)
            if i == 0 or pd.Timestamp(dates[i]).month == 12 or i == n - 1:
                thr_rows.append({
                    "dataset": ds, "group": grp, "horizon_y": h,
                    "date": pd.Timestamp(dates[i]).strftime("%Y-%m-%d"),
                    "n_hist": th["n_hist"],
                    "sd_neg_pp": round(th["sd_neg"], 4), "sd_pos_pp": round(th["sd_pos"], 4),
                    "q20_pp": round(th["q20"], 4), "q50_pp": round(th["q50"], 4),
                    "q80_pp": round(th["q80"], 4), "q90_pp": round(th["q90"], 4),
                    "z_1_pp": round(-th["sd_neg"], 4), "z_2_pp": round(1.5 * th["sd_pos"], 4),
                    "z_3_pp": round(2.3 * th["sd_pos"], 4),
                })

        for i in range(n):
            label_rows.append({
                "dataset": ds, "group": grp, "horizon_y": h,
                "date": pd.Timestamp(dates[i]).strftime("%Y-%m-%d"),
                "delta_avg_pp": x[i] if np.isfinite(x[i]) else np.nan,
                "z_zone_full": s["z_full"][i], "z_zone_oos": z_oos[i],
                "pct_zone_full": s["p_full"][i], "pct_zone_oos": p_oos[i],
                "fwd_12m_ret": s["fwd_12m"][i], "fwd_3y_cagr": s["fwd_3y"][i],
                "fwd_3m_vol": s["fwd_vol"][i],
            })

        mask = pd.notna(z_oos) & pd.notna(s["z_full"])
        n_oos = int(mask.sum())
        agree_z = float((z_oos[mask] == s["z_full"][mask]).mean() * 100) if n_oos else np.nan
        agree_p = float((p_oos[mask] == s["p_full"][mask]).mean() * 100) if n_oos else np.nan
        both = mask
        zf = pd.Series(s["z_full"][both]).astype(str)
        zo = pd.Series(z_oos[both]).astype(str)
        ck = pd.crosstab(zf, zo)
        kappa_z = float(_kappa(ck.values)) if n_oos else np.nan
        agreement_rows.append({
            "dataset": ds, "group": grp, "horizon_y": h,
            "n_valid": int(np.isfinite(x).sum()), "n_oos": n_oos,
            "oos_start": pd.Timestamp(dates[mask][0]).strftime("%Y-%m-%d") if n_oos else None,
            "agreement_z_pct": round(agree_z, 2) if n_oos else np.nan,
            "agreement_pct_pct": round(agree_p, 2) if n_oos else np.nan,
            "cohen_kappa_z": round(kappa_z, 3) if n_oos else np.nan,
            "current_date": pd.Timestamp(dates[-1]).strftime("%Y-%m-%d"),
            "current_z_full": s["z_full"][-1], "current_z_oos": z_oos[-1],
            "current_pct_full": s["p_full"][-1], "current_pct_oos": p_oos[-1],
            "current_sd_neg_pp": round(last_th["sd_neg"], 3) if last_th else np.nan,
            "current_sd_pos_pp": round(last_th["sd_pos"], 3) if last_th else np.nan,
            "current_q90_pp": round(last_th["q90"], 3) if last_th else np.nan,
        })

        # ---------------- Outcomes by OOS zone (nur healthy_zone) ----------------
        if ds == "healthy_zone":
            d = pd.DataFrame({
                "date": dates, "delta": x, "z_oos": z_oos, "p_oos": p_oos,
                "fwd_12m": s["fwd_12m"], "fwd_3y": s["fwd_3y"], "vol": s["fwd_vol"],
            })
            d["z_full"] = s["z_full"]
            d["p_full"] = s["p_full"]
            d["z_order_oos"] = d["z_oos"].map(Z_ORDER)
            for scheme, col in (("z_asym_oos", "z_oos"), ("pct_oos", "p_oos"), ("z_asym_full", "z_full"), ("pct_full", "p_full")):
                labels = Z_LABELS if "z_asym" in scheme else P_LABELS
                for order, lab in enumerate(labels):
                    g = d[d[col] == lab]
                    if not len(g):
                        continue
                    outcome_rows.append({
                        "dataset": ds, "group": grp, "horizon_y": h, "scheme": scheme,
                        "zone_order": order, "zone": lab, "n": int(len(g)),
                        "mean_delta_pp": round(float(g["delta"].mean()), 3),
                        "mean_fwd_12m_pct": round(float(g["fwd_12m"].mean() * 100), 2) if g["fwd_12m"].notna().any() else np.nan,
                        "n_fwd_12m": int(g["fwd_12m"].notna().sum()),
                        "median_fwd_12m_pct": round(float(g["fwd_12m"].median() * 100), 2) if g["fwd_12m"].notna().any() else np.nan,
                        "mean_fwd_3y_cagr_pct": round(float(g["fwd_3y"].mean() * 100), 2) if g["fwd_3y"].notna().any() else np.nan,
                        "n_fwd_3y": int(g["fwd_3y"].notna().sum()),
                        "mean_fwd_3m_vol_pct": round(float(g["vol"].mean() * 100), 2) if g["vol"].notna().any() else np.nan,
                        "median_fwd_3m_vol_pct": round(float(g["vol"].median() * 100), 2) if g["vol"].notna().any() else np.nan,
                        "n_vol": int(g["vol"].notna().sum()),
                    })

            # Rangkorrelationen: In-Sample vs. OOS
            dd = d[d["z_oos"].notna()].copy()
            for sample_name, sub in (("full", d), ("oos", dd)):
                for ret_col in ("fwd_12m", "fwd_3y", "vol"):
                    cols = ["delta", ret_col, "z_order_oos"] + (["z_full"] if sample_name == "full" else [])
                    vv = sub[cols].dropna(subset=["delta", ret_col])
                    if len(vv) < 5:
                        rho_d, p_d, rho_z, p_z = np.nan, np.nan, np.nan, np.nan
                    else:
                        rho_d, p_d = stats.spearmanr(vv["delta"], vv[ret_col])
                        vv2 = vv.copy()
                        if sample_name == "oos":
                            vv2["zo"] = vv2["z_order_oos"]
                        else:
                            vv2["zo"] = vv2["z_full"].map(Z_ORDER)
                        vv2 = vv2.dropna(subset=["zo"])
                        rho_z, p_z = stats.spearmanr(vv2["zo"], vv2[ret_col]) if len(vv2) >= 5 else (np.nan, np.nan)
                    corr_rows.append({
                        "dataset": ds, "group": grp, "horizon_y": h, "sample": sample_name,
                        "outcome": ret_col, "n": int(len(vv)),
                        "spearman_delta": round(float(rho_d), 3) if np.isfinite(rho_d) else np.nan,
                        "p_delta": round(float(p_d), 4) if np.isfinite(p_d) else np.nan,
                        "spearman_zone_order": round(float(rho_z), 3) if np.isfinite(rho_z) else np.nan,
                        "p_zone": round(float(p_z), 4) if np.isfinite(p_z) else np.nan,
                    })
            # Vol-Vergleich Stress/Überhitzt vs Gesund (OOS-Zonen)
            med = dd.groupby("z_oos")["vol"].median() * 100 if dd["vol"].notna().any() else pd.Series(dtype=float)
            corr_rows.append({
                "dataset": ds, "group": grp, "horizon_y": h, "sample": "oos_vol_median_by_zone",
                "outcome": "vol", "n": int(dd["vol"].notna().sum()),
                "spearman_delta": np.nan, "p_delta": np.nan, "spearman_zone_order": np.nan, "p_zone": np.nan,
                "stress_vol_median_pct": round(float(med.get(Z_STRESS, np.nan)), 2) if len(med) else np.nan,
                "healthy_vol_median_pct": round(float(med.get(Z_HEALTHY, np.nan)), 2) if len(med) else np.nan,
                "overheat_vol_median_pct": round(float(med.get(Z_OVER, np.nan)), 2) if len(med) else np.nan,
            })

        # ---------------- Split-Sample (60/40) ----------------
        valid_idx = np.where(np.isfinite(x))[0]
        if len(valid_idx) >= 24:
            cut = valid_idx[int(np.floor(len(valid_idx) * 0.6)) - 1]
            train = x[: cut + 1]
            th = fit_thresholds(train, min_hist=20)
            if th is not None:
                test_idx = valid_idx[valid_idx > cut]
                zt = np.array([label_z(x[i], th) for i in test_idx], dtype=object)
                pt = np.array([label_p(x[i], th) for i in test_idx], dtype=object)
                fullz = np.array([s["z_full"][i] for i in test_idx], dtype=object)
                fullp = np.array([s["p_full"][i] for i in test_idx], dtype=object)
                ok = pd.notna(zt) & pd.notna(fullz)
                agree_z = float(np.mean(zt[ok] == fullz[ok]) * 100) if ok.any() else np.nan
                agree_p = float(np.mean(pt[pd.notna(pt) & pd.notna(fullp)] == fullp[pd.notna(pt) & pd.notna(fullp)]) * 100) if (pd.notna(pt) & pd.notna(fullp)).any() else np.nan
                rec = {
                    "dataset": ds, "group": grp, "horizon_y": h,
                    "train_end": pd.Timestamp(dates[cut]).strftime("%Y-%m-%d"),
                    "test_start": pd.Timestamp(dates[test_idx[0]]).strftime("%Y-%m-%d"),
                    "test_end": pd.Timestamp(dates[valid_idx[-1]]).strftime("%Y-%m-%d"),
                    "n_train": int(len(train[np.isfinite(train)])),
                    "n_test": int(len(test_idx)),
                    "train_sd_neg_pp": round(th["sd_neg"], 3), "train_sd_pos_pp": round(th["sd_pos"], 3),
                    "train_q90_pp": round(th["q90"], 3),
                    "agreement_z_pct": round(agree_z, 2) if np.isfinite(agree_z) else np.nan,
                    "agreement_pct_pct": round(agree_p, 2) if np.isfinite(agree_p) else np.nan,
                }
                if ds == "healthy_zone":
                    for order, lab in enumerate(Z_LABELS):
                        sel = np.array([str(v) == lab for v in zt])
                        if sel.sum() == 0:
                            continue
                        ii = np.array(test_idx)[sel]
                        rec[f"test_{lab.split(' ')[0].lower()}_n"] = int(sel.sum())
                        rec[f"test_{lab.split(' ')[0].lower()}_vol_median_pct"] = round(float(np.nanmedian(s["fwd_vol"][ii]) * 100), 2) if np.isfinite(s["fwd_vol"][ii]).any() else np.nan
                        rec[f"test_{lab.split(' ')[0].lower()}_fwd12m_mean_pct"] = round(float(np.nanmean(s["fwd_12m"][ii]) * 100), 2) if np.isfinite(s["fwd_12m"][ii]).any() else np.nan
                split_rows.append(rec)

    labels_df = pd.DataFrame(label_rows)
    labels_df.to_csv(OUT / "zone_oos_labels.csv", index=False, float_format="%.4f")
    pd.DataFrame(thr_rows).to_csv(OUT / "zone_oos_thresholds.csv", index=False)
    agree_df = pd.DataFrame(agreement_rows)
    agree_df.to_csv(OUT / "zone_oos_agreement.csv", index=False)
    pd.DataFrame(outcome_rows).to_csv(OUT / "zone_oos_outcomes.csv", index=False)
    pd.DataFrame(corr_rows).to_csv(OUT / "zone_oos_rank_corr.csv", index=False)
    split_df = pd.DataFrame(split_rows)
    split_df.to_csv(OUT / "zone_split_sample.csv", index=False)

    summary = {
        "min_history_months": MIN_HIST,
        "method": "Walk-forward expanding thresholds (sigma_neg/sigma_pos and percentiles from all observations up to t) and 60/40 split-sample; zones identical to build_healthy_zone.py",
        "datasets": {
            src: {
                "series": [
                    {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in r.items() if k not in ("spearman_zone_order",)}
                    for r in agree_df[agree_df["dataset"] == src].to_dict(orient="records")
                ]
            } for src in agree_df["dataset"].unique()
        },
        "split_sample": [
            {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in r.items()}
            for r in split_df.to_dict(orient="records")
        ],
    }
    (OUT / "zone_oos_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")

    print("=== Agreement ===")
    print(agree_df[["dataset", "group", "horizon_y", "n_valid", "n_oos", "agreement_z_pct", "agreement_pct_pct", "current_z_full", "current_z_oos", "current_pct_full", "current_pct_oos"]].to_string(index=False))
    print("\n=== Split sample ===")
    cols = [c for c in ["dataset", "group", "horizon_y", "train_end", "test_start", "n_train", "n_test", "agreement_z_pct", "agreement_pct_pct"] if c in split_df.columns]
    print(split_df[cols].to_string(index=False))
    oc = pd.DataFrame(outcome_rows)
    print("\n=== OOS outcomes (z_asym_oos) ===")
    print(oc[(oc["scheme"] == "z_asym_oos")][["group", "horizon_y", "zone_order", "zone", "n", "mean_fwd_12m_pct", "mean_fwd_3y_cagr_pct", "median_fwd_3m_vol_pct"]].to_string(index=False))
    print("\n=== Correlations (key) ===")
    cc = pd.DataFrame(corr_rows)
    print(cc[cc["sample"].isin(["full", "oos"])][["group", "horizon_y", "sample", "outcome", "n", "spearman_delta", "p_delta", "spearman_zone_order"]].to_string(index=False))
    print("\n=== Current thresholds ===")
    print(agree_df[["dataset", "group", "horizon_y", "current_date", "current_sd_neg_pp", "current_sd_pos_pp", "current_q90_pp"]].to_string(index=False))


def _kappa(cm: np.ndarray) -> float:
    n = cm.sum()
    if n == 0:
        return np.nan
    po = np.trace(cm) / n
    pe = (cm.sum(axis=1) / n @ cm.sum(axis=0) / n)
    return (po - pe) / (1 - pe) if (1 - pe) != 0 else np.nan


if __name__ == "__main__":
    main()
