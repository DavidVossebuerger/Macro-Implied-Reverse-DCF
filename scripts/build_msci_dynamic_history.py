#!/usr/bin/env python3
"""MSCI World: dynamic-weight variant of the SPX-parity monthly history.

Variant of build_msci_world_parity_package.build_history:
- Same PIT logic: month-end grid (2010-01-31 .. 2026-12-19), rows with
  avail_date <= t, latest fiscal_date per position (idx).
- Instead of fixed current weights, dynamic weights use each position's
  historical market cap from the quarterly history (mcap_report_m) relative to
  its current snapshot market cap:
      raw_weight_i,t = weight_pct_i * mcap_report_m_i,t / market_cap_report_m_i,snapshot
  Within available positions, raw weights are normalised to the same total
  snapshot weight of available positions, so weight coverage is comparable to
  the fixed-weight history.
- Caveat: mcap_report_m is in reporting currency. Historical FX is not
  available, so cross-currency weight drift from FX is not modelled (constant
  FX). Index composition is today's MSCI World (same survivorship as fixed).

Outputs:
- results/msci_world/dynamic_history/msci_world_hybrid_index_history_dynamic.csv
- results/msci_world/dynamic_history/msci_world_dynamic_vs_fixed.csv
- results/msci_world/dynamic_history/msci_world_hybrid_index_history_dynamic.png
- results/msci_world/dynamic_history/summary.json
- docs/msci_world_dynamic_history.md
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results/msci_world"
OUT = RES / "dynamic_history"
DOC = ROOT / "docs/msci_world_dynamic_history.md"

MODEL_ORDER = [
    "FCFF/EV",
    "Target-Margin FCFF/EV",
    "FCFE/Ke (Financials)",
    "Shareholder Yield/DDM (Financials)",
]
MODEL_MAP = {
    "FCFF/EV (bestehend)": "FCFF/EV",
    "FCFF/EV": "FCFF/EV",
    "Target-Margin FCFF/EV": "Target-Margin FCFF/EV",
    "FCFE/Ke (Financials)": "FCFE/Ke (Financials)",
    "Shareholder Yield/DDM (Financials)": "Shareholder Yield/DDM (Financials)",
}


def fmt_de(x, digits=2, suffix=""):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".") + suffix


def run_history(co: pd.DataFrame, h: pd.DataFrame, dates: pd.DatetimeIndex, dynamic: bool) -> pd.DataFrame:
    weights = co.set_index("xls_row_id")["weight_pct"].astype(float)
    cur_mcap = co.set_index("xls_row_id")["market_cap_report_m"].astype(float)
    total_weight = float(co["weight_pct"].sum())
    rows = []
    for t in dates:
        sub = h[h["avail_dt"] <= t]
        if sub.empty:
            continue
        latest = (
            sub.sort_values(["idx", "fiscal_dt"], kind="mergesort")
            .groupby("idx", as_index=False)
            .tail(1)
        )
        latest = latest.assign(weight_pct=latest["idx"].map(weights))
        latest = latest[latest["weight_pct"].notna()].copy()
        if latest.empty:
            continue
        if dynamic:
            latest["cur_mcap"] = latest["idx"].map(cur_mcap)
            latest["mcap"] = pd.to_numeric(latest["mcap_report_m"], errors="coerce")
            ok_w = (
                latest["weight_pct"].gt(0)
                & latest["cur_mcap"].notna()
                & latest["cur_mcap"].gt(0)
                & latest["mcap"].notna()
                & latest["mcap"].gt(0)
            )
            latest = latest[ok_w].copy()
            if latest.empty:
                continue
            latest["raw_weight"] = latest["weight_pct"] * latest["mcap"] / latest["cur_mcap"]
            raw_sum = float(latest["raw_weight"].sum())
            if raw_sum <= 0:
                continue
            # Normalise to the snapshot weight of the available positions so total
            # coverage is directly comparable to the fixed-weight history.
            fixed_avail = float(latest["weight_pct"].sum())
            latest["dyn_weight"] = latest["raw_weight"] / raw_sum * fixed_avail
            wcol = "dyn_weight"
        else:
            wcol = "weight_pct"
        solved = latest[np.isfinite(latest["g5"]) & np.isfinite(latest["g10"])].copy()
        wsum = float(solved[wcol].sum())
        if wsum <= 0:
            continue
        w = solved[wcol]
        r = {
            "date": t.strftime("%Y-%m-%d"),
            "n_history_positions": int(latest["idx"].nunique()),
            "n_solved": int(len(solved)),
            "solved_weight_pct": wsum,
            "weight_coverage_pct": wsum / total_weight * 100.0,
            "wavg_5y": float((solved["g5"] * w).sum() / wsum),
            "wavg_10y": float((solved["g10"] * w).sum() / wsum),
            "median_5y": float(solved["g5"].median()),
            "median_10y": float(solved["g10"].median()),
        }
        if dynamic:
            r["raw_weight_sum_pct"] = float(latest["raw_weight"].sum())
            r["available_fixed_weight_pct"] = float(latest["weight_pct"].sum())
        for m in MODEL_ORDER:
            mask = solved["model_group"] == m
            r[f"w_{m}"] = float(w[mask].sum() / wsum)
            r[f"n_{m}"] = int(mask.sum())
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    co = pd.read_csv(RES / "msci_world_geo_company.csv")
    h = pd.read_csv(RES / "msci_world_geo_history_company_quarterly.csv")
    h["avail_dt"] = pd.to_datetime(h["avail_date"])
    h["fiscal_dt"] = pd.to_datetime(h["fiscal_date"])
    h["model_group"] = h["model"].map(MODEL_MAP)
    if h["model_group"].isna().any():
        raise ValueError(f"Unmapped models: {sorted(h.loc[h['model_group'].isna(), 'model'].unique())}")

    fixed = pd.read_csv(RES / "msci_world_hybrid_index_history.csv")
    dates = pd.to_datetime(sorted(fixed["date"].unique()))
    dates = pd.DatetimeIndex(dates)

    dyn = run_history(co, h, dates, dynamic=True)
    chk = run_history(co, h, dates, dynamic=False)

    # Validation: constant weights must reproduce the existing fixed history.
    chk_m = chk.merge(fixed[["date", "wavg_5y", "wavg_10y", "n_solved"]], on="date", suffixes=("_chk", "_fix"))
    if len(chk_m) != len(fixed) or len(dyn) != len(fixed) or set(chk_m["date"]) != set(fixed["date"]):
        raise ValueError("Validierung fehlgeschlagen: Datumsraster weicht von der Fixhistorie ab")
    chk_max = float(max(
        (chk_m["wavg_5y_chk"] - chk_m["wavg_5y_fix"]).abs().max(),
        (chk_m["wavg_10y_chk"] - chk_m["wavg_10y_fix"]).abs().max(),
    ))

    # Comparison dynamic vs fixed
    cols_fix = ["date", "n_history_positions", "n_solved", "solved_weight_pct", "weight_coverage_pct",
                "wavg_5y", "wavg_10y", "median_5y", "median_10y"] + [f"w_{m}" for m in MODEL_ORDER]
    f = fixed[cols_fix].rename(columns={c: f"{c}_fixed" if c != "date" else "date" for c in cols_fix if c != "date"})
    dcols = ["date", "n_history_positions", "n_solved", "solved_weight_pct", "weight_coverage_pct",
             "available_fixed_weight_pct", "raw_weight_sum_pct", "wavg_5y", "wavg_10y", "median_5y", "median_10y"] + [f"w_{m}" for m in MODEL_ORDER]
    d = dyn[dcols].rename(columns={c: f"{c}_dynamic" if c != "date" else "date" for c in dcols if c != "date"})
    comp = f.merge(d, on="date", how="inner")
    comp["diff_wavg_5y_pp"] = (comp["wavg_5y_dynamic"] - comp["wavg_5y_fixed"]) * 100.0
    comp["diff_wavg_10y_pp"] = (comp["wavg_10y_dynamic"] - comp["wavg_10y_fixed"]) * 100.0
    comp["diff_median_5y_pp"] = (comp["median_5y_dynamic"] - comp["median_5y_fixed"]) * 100.0
    comp["diff_median_10y_pp"] = (comp["median_10y_dynamic"] - comp["median_10y_fixed"]) * 100.0
    for m in MODEL_ORDER:
        comp[f"diff_w_{m}_pp"] = (comp[f"w_{m}_dynamic"] - comp[f"w_{m}_fixed"]) * 100.0
    comp.to_csv(OUT / "msci_world_dynamic_vs_fixed.csv", index=False, float_format="%.6f", encoding="utf-8-sig")
    dyn.to_csv(OUT / "msci_world_hybrid_index_history_dynamic.csv", index=False, float_format="%.6f", encoding="utf-8-sig")

    latest = dyn.iloc[-1]
    last_fixed = fixed.iloc[-1]
    missing_idx = set(co["xls_row_id"].astype(int)) - set(h["idx"].astype(int))
    missing_weight = float(co.loc[co["xls_row_id"].astype(int).isin(missing_idx), "weight_pct"].sum())
    n_ccy = int(co["reporting_ccy"].dropna().astype(str).str.upper().nunique())
    corr5 = float(np.corrcoef(comp["wavg_5y_fixed"], comp["wavg_5y_dynamic"])[0, 1])
    corr10 = float(np.corrcoef(comp["wavg_10y_fixed"], comp["wavg_10y_dynamic"])[0, 1])
    meta = {
        "as_of": "2026-12-20",
        "method": "dynamic weights = current weight_pct * historical mcap_report_m / current market_cap_report_m, normalised to snapshot weight of available positions; PIT monthly grid as fixed history",
        "caveats": "mcap_report_m in reporting currency; no historical FX (constant FX); today's index composition/survivorship",
        "dates": int(len(dyn)),
        "first_date": str(dyn["date"].iloc[0]),
        "last_date": str(dyn["date"].iloc[-1]),
        "constant_weight_validation_max_abs_diff": chk_max,
        "latest": {
            "dynamic_wavg_5y_pct": round(float(latest["wavg_5y"]) * 100, 3),
            "dynamic_wavg_10y_pct": round(float(latest["wavg_10y"]) * 100, 3),
            "fixed_wavg_5y_pct": round(float(last_fixed["wavg_5y"]) * 100, 3),
            "fixed_wavg_10y_pct": round(float(last_fixed["wavg_10y"]) * 100, 3),
            "dynamic_median_5y_pct": round(float(latest["median_5y"]) * 100, 3),
            "dynamic_median_10y_pct": round(float(latest["median_10y"]) * 100, 3),
            "dynamic_n_solved": int(latest["n_solved"]),
            "dynamic_weight_coverage_pct": round(float(latest["weight_coverage_pct"]), 3),
            "fixed_weight_coverage_pct": round(float(last_fixed["weight_coverage_pct"]), 3),
        },
        "comparison": {
            "mean_diff_wavg_5y_pp": round(float(comp["diff_wavg_5y_pp"].mean()), 3),
            "mean_abs_diff_wavg_5y_pp": round(float(comp["diff_wavg_5y_pp"].abs().mean()), 3),
            "max_abs_diff_wavg_5y_pp": round(float(comp["diff_wavg_5y_pp"].abs().max()), 3),
            "mean_diff_wavg_10y_pp": round(float(comp["diff_wavg_10y_pp"].mean()), 3),
            "mean_abs_diff_wavg_10y_pp": round(float(comp["diff_wavg_10y_pp"].abs().mean()), 3),
            "max_abs_diff_wavg_10y_pp": round(float(comp["diff_wavg_10y_pp"].abs().max()), 3),
            "corr_wavg_5y": corr5,
            "corr_wavg_10y": corr10,
            "min_weight_coverage_dynamic_pct": round(float(dyn["weight_coverage_pct"].min()), 2),
            "max_weight_coverage_dynamic_pct": round(float(dyn["weight_coverage_pct"].max()), 2),
        },
    }
    (OUT / "summary.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # Chart
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#BFBFBF"})
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True)
    dd = pd.to_datetime(comp["date"])
    for ax, hz, color in ((axes[0], "5y", "#1F3864"), (axes[1], "10y", "#C55A11")):
        ax.plot(dd, comp[f"wavg_{hz}_fixed"] * 100, color=color, lw=1.8, label=f"Fixgewichte (heutige Indexgewichte)")
        ax.plot(dd, comp[f"wavg_{hz}_dynamic"] * 100, color="#2E75B6" if hz == "5y" else "#548235", lw=1.5, ls="--", label="Dynamische Gewichte (historische Marktkapitalisierung)")
        ax.set_ylabel(f"Implied {hz.upper()} (%)")
        ax.grid(color="#E6E6E6", lw=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper left", fontsize=7.5, frameon=False)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle("MSCI World — SPX-Paritätshistorie: Fix- vs. dynamische Gewichte", fontsize=11, fontweight="bold")
    fig.text(0.5, 0.01, "Punkt-in-Zeit, Monatsenden 2010-01-31–2026-12-19; dynamische Gewichte ohne historische FX; keine Anlageberatung.",
             ha="center", fontsize=7.5, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(OUT / "msci_world_hybrid_index_history_dynamic.png", dpi=180)
    plt.close(fig)

    # Markdown report
    lines = []
    lines.append("# MSCI World: dynamische Gewichte in der SPX-Paritätshistorie")
    lines.append("")
    lines.append("Stand: 20. Dezember 2026 · Datenstand: 20. Dezember 2026 · Keine Anlageberatung.")
    lines.append("")
    lines.append("Variante der bestehenden Paritätshistorie: Statt für alle Monate die heutigen Indexgewichte zu fixieren, "
                 "werden die Gewichte je Monatsstichtag aus der historischen Marktkapitalisierung der Positionen relativ zum "
                 "aktuellen Snapshot gebildet. Die bestehende Fixgewichts-Historie und das Excel-Paritätspaket bleiben unverändert.")
    lines.append("")
    lines.append("## Methode")
    lines.append("")
    lines.append("- **Datenbasis:** `results/msci_world/msci_world_geo_history_company_quarterly.csv` (je `idx`, `fiscal_date`, "
                 "`avail_date`, `mcap_report_m`, `g5`, `g10`, `model`) und `results/msci_world/msci_world_geo_company.csv` "
                 "(aktuelles `weight_pct`, `market_cap_report_m`).")
    lines.append("- **Punkt-in-Zeit:** Wie in der Fixhistorie wird zu jedem Monatsende `t` (Raster 2010-01-31–2026-12-19) je Position "
                 "die letzte Zeile mit `avail_date <= t` und dem neuesten `fiscal_date` verwendet.")
    lines.append("- **Dynamisches Gewicht:** `Rohgewicht_i,t = weight_pct_i × mcap_report_m_i,t / market_cap_report_m_i,Snapshot`; "
                 "die Rohgewichte der verfügbaren Positionen werden auf die Summe ihrer aktuellen Snapshot-Gewichte normalisiert. "
                 "Damit bleibt die Gewichtsabdeckung direkt mit der Fixhistorie vergleichbar. Gelöst = finites `g5` und `g10`; "
                 "gewichtete Mittelwerte, Median, Modellmix und Coverage werden je Monat berechnet.")
    lines.append("- **Validierung:** Mit konstanten Gewichten (statt dynamisch) reproduziert die Methode die bestehende Fixhistorie "
                 f"mit maximaler Abweichung {chk_max:.2e} (gewichtete Implieds 5J/10J).")
    lines.append("")
    lines.append("## Ergebnisse")
    lines.append("")
    lines.append(f"- **Letzter Stichtag {latest['date']}:** dynamisch {fmt_de(float(latest['wavg_5y']) * 100)} % (5J) / "
                 f"{fmt_de(float(latest['wavg_10y']) * 100)} % (10J) gegenüber fix {fmt_de(float(last_fixed['wavg_5y']) * 100)} % / "
                 f"{fmt_de(float(last_fixed['wavg_10y']) * 100)} %; Coverage dynamisch {fmt_de(float(latest['weight_coverage_pct']))} % "
                 f"({int(latest['n_solved'])} Titel), fix {fmt_de(float(last_fixed['weight_coverage_pct']))} %.")
    lines.append(f"- **Vergleich über {len(comp)} Monate:** mittlere Differenz dynamisch minus fix "
                 f"{fmt_de(float(comp['diff_wavg_5y_pp'].mean()), 2)} pp (5J) / {fmt_de(float(comp['diff_wavg_10y_pp'].mean()), 2)} pp (10J); "
                 f"mittlere absolute Differenz {fmt_de(float(comp['diff_wavg_5y_pp'].abs().mean()), 2)} / "
                 f"{fmt_de(float(comp['diff_wavg_10y_pp'].abs().mean()), 2)} pp; Maximum {fmt_de(float(comp['diff_wavg_5y_pp'].abs().max()), 2)} / "
                 f"{fmt_de(float(comp['diff_wavg_10y_pp'].abs().max()), 2)} pp; Korrelation {fmt_de(corr5, 3)} / {fmt_de(corr10, 3)}.")
    lines.append(f"- **Abdeckung:** dynamische Gewichtsabdeckung reicht von {fmt_de(float(dyn['weight_coverage_pct'].min()), 1)} % bis "
                 f"{fmt_de(float(dyn['weight_coverage_pct'].max()), 1)} % (Fixhistorie {fmt_de(float(fixed['weight_coverage_pct'].min()), 1)} % bis "
                 f"{fmt_de(float(fixed['weight_coverage_pct'].max()), 1)} %).")
    lines.append("")
    lines.append("| Stichtag | Dynamisch 5J (%) | Fix 5J (%) | Δ 5J (pp) | Dynamisch 10J (%) | Fix 10J (%) | Δ 10J (pp) | Coverage dyn. (%) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in comp.iloc[::max(len(comp) // 12, 1)].itertuples():
        lines.append(
            f"| {r.date} | {fmt_de(r.wavg_5y_dynamic * 100)} | {fmt_de(r.wavg_5y_fixed * 100)} | {fmt_de(r.diff_wavg_5y_pp)} | "
            f"{fmt_de(r.wavg_10y_dynamic * 100)} | {fmt_de(r.wavg_10y_fixed * 100)} | {fmt_de(r.diff_wavg_10y_pp)} | "
            f"{fmt_de(r.weight_coverage_pct_dynamic, 1)} |"
        )
    lines.append("")
    lines.append("## Grenzen")
    lines.append("")
    lines.append("- **Keine historischen FX-Kurse:** `mcap_report_m` liegt in Berichtswährung vor. Die Gewichte erfassen die Marktkapitalisierungs- "
                 f"entwicklung in lokaler Währung, aber keine Wechselkursverschiebungen zwischen den {n_ccy} Berichtswährungen (konstante FX). "
                 "Die Fixhistorie enthält ebenfalls keine FX-Historie; der Vergleich ist daher eine reine Marktkapitalisierungs-Sensitivität.")
    lines.append("- **Indexzusammensetzung:** Wie die Fixhistorie nutzt die Variante die heutige MSCI-World-Zusammensetzung (Survivorship); "
                 f"die {len(missing_idx)} Positionen ohne Quarterly-Historie ({fmt_de(missing_weight, 2)} % Gewicht) bleiben in beiden Varianten ungedeckt.")
    lines.append("- **Letzter Stichtag:** Die dynamischen Gewichte am jüngsten Stichtag basieren auf der letzten verfügbaren historischen "
                 "Marktkapitalisierung (letztes Berichtsquartal) und können daher leicht von den tagesaktuellen Snapshot-Gewichten abweichen.")
    lines.append("- Keine Anlageberatung.")
    lines.append("")
    lines.append("## Dateien")
    lines.append("")
    lines.append("- `scripts/build_msci_dynamic_history.py` – reproduzierbares Skript.")
    lines.append("- `results/msci_world/dynamic_history/msci_world_hybrid_index_history_dynamic.csv` – Monatshistorie mit dynamischen Gewichten.")
    lines.append("- `results/msci_world/dynamic_history/msci_world_dynamic_vs_fixed.csv` – Monatsvergleich dynamisch vs. fix.")
    lines.append("- `results/msci_world/dynamic_history/msci_world_hybrid_index_history_dynamic.png` – Chart.")
    lines.append("- `results/msci_world/dynamic_history/summary.json` – Kennzahlen und Validierung.")
    lines.append("")
    DOC.write_text("\n".join(lines), encoding="utf-8")

    print("dynamic latest:", meta["latest"])
    print("comparison:", meta["comparison"])
    print("validation max diff:", chk_max)
    print("Wrote", OUT, "and", DOC)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
