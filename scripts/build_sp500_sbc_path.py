#!/usr/bin/env python3
"""S&P 500 SBC path sensitivity.

Extends the static TTM SBC sensitivity (build_sp500_gap_checks.py) with an
explicit SBC path over the forecast horizon. Uses the same company universe,
model rules, WACC, terminal growth (2.5%), mid-year discounting and weights.

Scenarios (SBC after revenue, per company and horizon):
  constant_intensity : SBC_t = SBC0 / Rev0 * Rev_t in all explicit years and
                       in the terminal value (SBC grows with revenue).
                       For FCFF/EV titles this reproduces T21 exactly.
  fade_to_median     : SBC intensity fades linearly from SBC0/Rev0 to
                       min(SBC0/Rev0, sector median) over H years; terminal
                       SBC intensity = target intensity.
  constant_dollar    : SBC_t = TTM SBC (USD) during explicit years; after H
                       it grows at terminal growth (SBC intensity falls).

Uncovered, unsolvable-after-SBC FCFF titles and financials stay unchanged
(like T21); the sleeve rows renormalise to the adjusted titles.

Writes only results/sp500/sbc_path/* and docs/sp500_sbc_path.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import build_sp500_hybrid_index_reverse_dcf as hy

ROOT = Path(__file__).resolve().parent.parent
COMPANY = ROOT / "results/sp500/sp500_hybrid_index_company.csv"
SBC = ROOT / "results/sp500/gap_checks/sp500_sbc_sensitivity.csv"
OUT_DIR = ROOT / "results/sp500/sbc_path"
DOC = ROOT / "docs/sp500_sbc_path.md"
SCENARIOS = ("constant_intensity", "fade_to_median", "constant_dollar")
SCENARIO_LABELS = {
    "constant_intensity": "SBC konstant % Umsatz",
    "fade_to_median": "SBC-Intensität fadet auf Sektor-Median",
    "constant_dollar": "SBC konstant in USD (explizit), danach TG",
}
AS_OF = "20. Dezember 2026"
TG = hy.TG


def wavg(values, weights):
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not ok.any():
        return np.nan
    return float(np.average(v[ok], weights=w[ok]))


def fmt_de(x, digits=2, suffix=""):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".") + suffix


def path_pv(g: float, rev: float, m0: float, mt: float, wacc: float, horizon: int,
            model: str, sbc_int0: float, target_int: float, sbc0_usd: float,
            scenario: str, tg: float = TG) -> float:
    """PV of FCFF after SBC with mid-year discounting, explicit horizon + TV."""
    pv = 0.0
    for t in range(1, horizon + 1):
        rev_t = rev * (1.0 + g) ** t
        margin_t = m0 + (mt - m0) * t / horizon if model == "tm" else m0
        if scenario == "constant_dollar":
            fcff_t = rev_t * margin_t - sbc0_usd
        elif scenario == "fade_to_median":
            int_t = sbc_int0 + (target_int - sbc_int0) * t / horizon
            fcff_t = rev_t * (margin_t - int_t)
        else:
            fcff_t = rev_t * (margin_t - sbc_int0)
        pv += fcff_t * (1.0 + wacc) ** (-(t - 0.5))
    rev_h = rev * (1.0 + g) ** horizon
    margin_h = mt if model == "tm" else m0
    if scenario == "constant_dollar":
        fcff_h = rev_h * margin_h - sbc0_usd
    elif scenario == "fade_to_median":
        fcff_h = rev_h * (margin_h - target_int)
    else:
        fcff_h = rev_h * (margin_h - sbc_int0)
    tv = fcff_h * (1.0 + tg) / ((wacc - tg) * (1.0 + wacc) ** (horizon - 0.5))
    return float(pv + tv)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(COMPANY)
    sbc = pd.read_csv(SBC)
    df = c.merge(sbc[[
        "ticker", "sbc_status", "sbc_ttm_usd_m", "sbc_pct_rev", "sbc_adj_applied",
        "sbc_unsolvable_fcff", "fcf_margin_after_sbc", "g_5y_adj", "g_10y_adj",
    ]], on="ticker", how="left", validate="one_to_one")
    assert len(df) == len(c) == 503
    df["g_5y_base"] = df["g_5y"]
    df["g_10y_base"] = df["g_10y"]

    is_fcff = df["model"].eq("FCFF/EV (bestehend)")
    is_tm = df["model"].eq("Target-Margin FCFF/EV")
    covered = df["sbc_status"].eq("OK") & (is_fcff | is_tm)
    adjusted = df["sbc_adj_applied"].fillna(False).astype(bool) & covered

    # Sector median SBC/revenue from SBC-covered FCFF/TM titles.
    med = (df.loc[covered, ["sector", "sbc_pct_rev"]]
             .dropna()
             .groupby("sector")["sbc_pct_rev"]
             .median()
             .to_dict())
    overall_med = float(df.loc[covered, "sbc_pct_rev"].dropna().median())
    df["sector_median_sbc_pct_rev"] = df["sector"].map(med).fillna(overall_med)
    df["sbc_target_pct_rev"] = np.minimum(
        df["sbc_pct_rev"].fillna(0.0), df["sector_median_sbc_pct_rev"]
    )

    n = len(df)
    g_base = {"5y": df["g_5y"].to_numpy(float), "10y": df["g_10y"].to_numpy(float)}
    scen_g = {s: {"5y": g_base["5y"].copy(), "10y": g_base["10y"].copy()} for s in SCENARIOS}
    scen_status = {s: {"5y": np.array(["UNCHANGED"] * n, dtype=object),
                       "10y": np.array(["UNCHANGED"] * n, dtype=object)} for s in SCENARIOS}

    baseline_val_diff = []
    t21_fcff_diff = []
    n_tm_diff = 0

    for i, r in df.iterrows():
        ev = float(r["ev_usd_m"]) if pd.notna(r["ev_usd_m"]) else np.nan
        wacc = float(r["wacc"]) if pd.notna(r["wacc"]) else np.nan
        rev = float(r["base_revenue_ttm_usd_m"]) if pd.notna(r["base_revenue_ttm_usd_m"]) else np.nan
        m0 = float(r["fcf_margin_base"]) if pd.notna(r["fcf_margin_base"]) else np.nan
        mt = float(r["target_margin"]) if pd.notna(r["target_margin"]) else np.nan
        sbc_usd = float(r["sbc_ttm_usd_m"]) if pd.notna(r["sbc_ttm_usd_m"]) else 0.0
        sbc_int = float(r["sbc_pct_rev"]) if pd.notna(r["sbc_pct_rev"]) else 0.0
        target_int = float(r["sbc_target_pct_rev"])
        tg = float(r["tg"]) if "tg" in r.index and pd.notna(r["tg"]) else TG
        model = "tm" if is_tm.iloc[i] else "fcff"
        if not (is_fcff.iloc[i] or is_tm.iloc[i]):
            continue
        if not (np.isfinite(ev) and ev > 0 and np.isfinite(wacc) and wacc > tg
                and np.isfinite(rev) and rev > 0 and np.isfinite(m0) and (model == "fcff" or np.isfinite(mt))):
            if adjusted.iloc[i]:
                scen_status["constant_intensity"]["5y"][i] = "INVALID_INPUT"
                scen_status["constant_intensity"]["10y"][i] = "INVALID_INPUT"
            continue
        if model == "tm":
            mt = max(mt, 0.0)
        sbc_usd = max(sbc_usd, 0.0)
        sbc_int = sbc_usd / rev
        target_int = max(min(sbc_int, float(r["sector_median_sbc_pct_rev"])), 0.0)

        # Baseline validation (zero SBC).
        for h_key, h in (("5y", 5), ("10y", 10)):
            gb = float(r[f"g_{h_key}_base"])
            pv0 = path_pv(gb, rev, m0, mt, wacc, h, model, 0.0, 0.0, 0.0, "constant_intensity", tg)
            baseline_val_diff.append(abs(pv0 - ev))

        if not adjusted.iloc[i]:
            continue

        for s in SCENARIOS:
            for h_key, h in (("5y", 5), ("10y", 10)):
                margin_h = mt if model == "tm" else m0
                if s in ("constant_intensity", "fade_to_median"):
                    int_h = sbc_int if s == "constant_intensity" else target_int
                    if margin_h - int_h <= 0:
                        scen_status[s][h_key][i] = "NOT_SOLVABLE_NEG_TERMINAL"
                        continue
                g_sol, st = hy.robust_solve(
                    lambda g, h=h, s=s: path_pv(g, rev, m0, mt, wacc, h, model,
                                                sbc_int, target_int, sbc_usd, s, tg) - ev
                )
                if s == "constant_dollar" and (margin_h * rev * (1.0 + float(g_sol)) ** h - sbc_usd) <= 0:
                    scen_status[s][h_key][i] = "NOT_SOLVABLE_NEG_TERMINAL"
                    continue
                scen_g[s][h_key][i] = float(g_sol)
                scen_status[s][h_key][i] = st

        # Validation against T21 static FCFF (constant intensity, FCFF/EV).
        if model == "fcff":
            t21_fcff_diff.append((abs(scen_g["constant_intensity"]["5y"][i] - float(r["g_5y_adj"])),
                                  abs(scen_g["constant_intensity"]["10y"][i] - float(r["g_10y_adj"]))))
        else:
            n_tm_diff += 1

    max_base_diff = float(np.nanmax(baseline_val_diff)) if baseline_val_diff else np.nan
    assert max_base_diff < 1e-3, f"Baseline PV mismatch: {max_base_diff}"
    max_fcff_diff = max((max(a, b) for a, b in t21_fcff_diff), default=np.nan)
    assert max_fcff_diff < 1e-6, f"T21 FCFF re-solve mismatch: {max_fcff_diff}"

    # Attach results.
    for h_key in ("5y", "10y"):
        df[f"g_{h_key}_base"] = g_base[h_key]
        for s in SCENARIOS:
            df[f"g_{h_key}_{s}"] = scen_g[s][h_key]
            df[f"delta_{h_key}_{s}_pp"] = (scen_g[s][h_key] - g_base[h_key]) * 100.0
            df[f"status_{h_key}_{s}"] = scen_status[s][h_key]

    df["sbc_covered"] = covered
    df["sbc_adjusted"] = adjusted

    cols = [
        "ticker", "company", "sector", "basket", "weight_pct", "model", "sbc_status",
        "sbc_covered", "sbc_adjusted", "sbc_unsolvable_fcff", "sbc_ttm_usd_m", "sbc_pct_rev",
        "sector_median_sbc_pct_rev", "sbc_target_pct_rev", "base_revenue_ttm_usd_m",
        "fcf_margin_base", "fcf_margin_after_sbc", "target_margin", "ev_usd_m", "wacc",
        "g_5y_base", "g_10y_base",
    ]
    for s in SCENARIOS:
        cols += [f"g_5y_{s}", f"g_10y_{s}", f"delta_5y_{s}_pp", f"delta_10y_{s}_pp",
                 f"status_5y_{s}", f"status_10y_{s}"]
    comp_out = df[cols].copy()
    num_cols = [x for x in cols if x not in ("ticker", "company", "sector", "basket", "model", "sbc_status", "sbc_covered", "sbc_adjusted", "sbc_unsolvable_fcff") and not x.startswith("status_")]
    for col in num_cols:
        comp_out[col] = pd.to_numeric(comp_out[col], errors="coerce").round(6)
    comp_out.to_csv(OUT_DIR / "sp500_sbc_path_company.csv", index=False, encoding="utf-8-sig")

    summary_rows = []

    def add_group(label, mask, sleeve=False):
        g = df.loc[mask]
        if len(g) == 0:
            return
        w = g["weight_pct"] if not sleeve else g["weight_pct"] / g["weight_pct"].sum() * 100.0
        row = {
            "group": label,
            "sleeve_only": bool(sleeve),
            "n_companies": int(len(g)),
            "weight_pct_of_parent": round(float(g["weight_pct"].sum()), 6),
            "weight_used_pct": round(float(w.sum()), 6),
            "n_sbc_adjusted": int(g["sbc_adjusted"].sum()),
            "weight_sbc_adjusted_pct": round(float(g.loc[g["sbc_adjusted"], "weight_pct"].sum()), 6),
            "wavg_implied_5y_base": round(wavg(g["g_5y_base"], w) * 100, 6),
            "wavg_implied_10y_base": round(wavg(g["g_10y_base"], w) * 100, 6),
        }
        for s in SCENARIOS:
            for h in ("5y", "10y"):
                row[f"wavg_implied_{h}_{s}"] = round(wavg(g[f"g_{h}_{s}"], w) * 100, 6)
                row[f"delta_{h}_{s}_pp"] = round(
                    (wavg(g[f"g_{h}_{s}"], w) - wavg(g[f"g_{h}_base"], w)) * 100, 6
                )
                row[f"n_ext_{h}_{s}"] = int(g[f"status_{h}_{s}"].astype(str).str.startswith("OK_ERWEITERT").sum())
                row[f"n_grid_{h}_{s}"] = int(g[f"status_{h}_{s}"].astype(str).str.contains("GRID").sum())
        summary_rows.append(row)

    all_mask = pd.Series(True, index=df.index)
    not_amzn = df["ticker"].ne("AMZN")
    add_group("S&P 500 (alle Titel, nicht abgedeckte/nicht lösbare unverändert)", all_mask)
    add_group("S&P 500 ex AMZN (alle Titel)", all_mask & not_amzn)
    add_group("S&P 500 – SBC-Sleeve (renormalisiert)", df["sbc_adjusted"], sleeve=True)
    add_group("S&P 500 ex AMZN – SBC-Sleeve", df["sbc_adjusted"] & not_amzn, sleeve=True)
    for b in ["B2B / Tech", "Konsum & Finanzen", "Andere"]:
        bm = df["basket"].eq(b)
        add_group(f"{b} (alle Titel)", bm)
        add_group(f"{b} – SBC-Sleeve", bm & df["sbc_adjusted"], sleeve=True)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_DIR / "sp500_sbc_path_summary.csv", index=False, encoding="utf-8-sig")

    # JSON validation.
    def status_counts(scn):
        return {
            h: df.loc[df["sbc_adjusted"], f"status_{h}_{scn}"].astype(str).value_counts().to_dict()
            for h in ("5y", "10y")
        }

    report = {
        "as_of": "2026-12-20",
        "inputs": {"company_csv": str(COMPANY.relative_to(ROOT)),
                   "sbc_sensitivity_csv": str(SBC.relative_to(ROOT))},
        "validation": {
            "max_abs_baseline_pv_diff": max_base_diff,
            "max_abs_t21_fcff_resolve_diff": max_fcff_diff,
            "n_tm_where_t21_static_differs_by_design": n_tm_diff,
            "n_adjusted": int(adjusted.sum()),
            "adjusted_weight_pct": round(float(df.loc[adjusted, "weight_pct"].sum()), 6),
            "sector_median_sbc_pct_rev": {k: round(float(v), 6) for k, v in sorted(med.items())},
            "overall_median_sbc_pct_rev": round(overall_med, 6),
            "status_counts_adjusted": {s: status_counts(s) for s in SCENARIOS},
        },
        "definitions": {
            "constant_intensity": "SBC_t = SBC0/Rev0 * Rev_t in allen expliziten Jahren und im Terminal Value. Für FCFF/EV identisch zu T21.",
            "fade_to_median": "SBC/Rev fadet linear von SBC0/Rev0 auf min(SBC0/Rev0, Sektor-Median) über H Jahre; Terminal = Zielintensität.",
            "constant_dollar": "SBC_t = TTM-SBC (USD) in den expliziten Jahren; nach H wächst SBC mit TG.",
            "sector_median": "Median SBC/Umsatz der SBC-abgedeckten FCFF-/Target-Margin-Titel je GICS-Sektor.",
            "terminal_growth": TG,
            "unchanged": "Nicht abgedeckte Titel, 13 FCFF-Titel mit FCF<=0 nach SBC und Finanzwerte bleiben wie in T21 unverändert; Sleeve renormalisiert.",
        },
    }
    (OUT_DIR / "sp500_sbc_path_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Markdown report.
    def srow(prefix):
        m = summary[summary["group"].str.startswith(prefix)]
        return m.iloc[0]

    idx_all = srow("S&P 500 (alle")
    idx_examzn = srow("S&P 500 ex AMZN (alle")
    idx_sleeve = srow("S&P 500 – SBC-Sleeve")
    idx_sleeve_ex = srow("S&P 500 ex AMZN – SBC-Sleeve")
    b2b_all = srow("B2B / Tech (alle")
    b2b_sleeve = srow("B2B / Tech – SBC-Sleeve")
    kons_all = srow("Konsum & Finanzen (alle")
    and_all = srow("Andere (alle")

    df["_contrib5_fade"] = df["weight_pct"] / 100.0 * df["delta_5y_fade_to_median_pp"]
    df["_contrib5_usd"] = df["weight_pct"] / 100.0 * df["delta_5y_constant_dollar_pp"]
    top_fade = df.sort_values("_contrib5_fade", ascending=False).head(8)
    top_usd = df.sort_values("_contrib5_usd", ascending=False).head(8)

    lines = []
    lines.append("# S&P 500: SBC-Pfad-Sensitivität")
    lines.append("")
    lines.append(f"Stand: {AS_OF} · Datenstand: {AS_OF} · Keine Anlageberatung.")
    lines.append("")
    lines.append("Ergänzt die statische TTM-SBC-Sensitivität aus T21 (`docs/sp500_gap_checks.md`) "
                 "um einen expliziten SBC-Pfad über den Prognosehorizont. Universum, Modellregeln, "
                 "WACC, Terminalwachstum (GICS-Level-2-Sektor-TG je Titel), Mid-Year-Discounting und Indexgewichte bleiben unverändert.")
    lines.append("")
    lines.append("## Methode")
    lines.append("")
    lines.append("SBC wird als echte, wiederkehrende Kostenposition jedes Jahres vom FCFF abgezogen. "
                 "Ausgangspunkt ist die TTM-SBC (`Share-Based Compensation Expense`, Summe der letzten "
                 "vier aufeinanderfolgenden Quartale) aus den `CASH_FLOW`-Sheets. Drei Szenarien:")
    lines.append("")
    lines.append("1. **SBC konstant % Umsatz:** SBC wächst mit dem Umsatz (Intensität `SBC0 / Umsatz0` bleibt "
                 "in allen expliziten Jahren und im Terminal Value konstant). Für FCFF/EV-Titel ist das "
                 "mathematisch identisch zur statischen T21-Abzugsvariante.")
    lines.append("2. **SBC-Intensität fadet auf Sektor-Median:** `SBC/Umsatz` fadet linear über H Jahre von "
                 "`SBC0 / Umsatz0` auf `min(SBC0 / Umsatz0, Sektor-Median)`. Firmen unter dem Sektor-Median "
                 "behalten ihre niedrigere Intensität. Sektor-Median = Median `SBC/Umsatz` der SBC-abgedeckten "
                 "FCFF-/Target-Margin-Titel je GICS-Sektor.")
    lines.append("3. **SBC konstant in USD:** SBC bleibt in den expliziten Jahren beim TTM-Betrag und wächst "
                 "erst nach H mit dem Terminalwachstum (SBC-Intensität sinkt mit dem Umsatzwachstum).")
    lines.append("")
    lines.append("Bei Target-Margin-Titeln wird die SBC-Intensität zusätzlich zur Marge (lineare Rampe "
                 "von Start- zu Zielmarge) abgezogen; im Terminal wird die Zielmarge um die jeweilige "
                 "SBC-Intensität gekürzt. FCFE-/DDM-Finanzwerte, nicht abgedeckte Titel und die 13 FCFF-Titel "
                 "mit FCF ≤ 0 nach SBC bleiben wie in T21 unverändert; Sleeve-Zeilen renormalisieren auf die "
                 "angepassten Titel.")
    lines.append("")
    lines.append(f"**Validierung:** Baseline-PV (SBC = 0) reproduziert die gespeicherten EV-Werte mit maximaler "
                 f"Abweichung {max_base_diff:.2e} (PV-Einheiten); die FCFF-Variante „SBC konstant % Umsatz“ "
                 f"reproduziert T21 mit maximaler Implied-Abweichung {max_fcff_diff:.2e}. "
                 f"{n_tm_diff} Target-Margin-Titel weichen bewusst vom T21-Stand ab, weil T21 die SBC dort "
                 "nur in der Startmarge abzieht (also faktisch bis H auf null fadet), während die Pfad-Varianten "
                 "SBC explizit über die Jahre und das Terminal führen.")
    lines.append("")
    lines.append("## Ergebnis: gewichteter Implied (S&P 500)")
    lines.append("")
    lines.append("| Scope | Horizont | Basis (%) | SBC konstant % Umsatz (%) | Δ (pp) | SBC fadet auf Median (%) | Δ (pp) | SBC konstant USD (%) | Δ (pp) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, row in [
        ("S&P 500 (alle Titel)", idx_all),
        ("S&P 500 ex AMZN", idx_examzn),
        ("S&P 500 – SBC-Sleeve", idx_sleeve),
        ("S&P 500 ex AMZN – SBC-Sleeve", idx_sleeve_ex),
        ("B2B / Tech (alle Titel)", b2b_all),
        ("B2B / Tech – SBC-Sleeve", b2b_sleeve),
        ("Konsum & Finanzen (alle Titel)", kons_all),
        ("Andere (alle Titel)", and_all),
    ]:
        for h in ("5y", "10y"):
            lines.append(
                f"| {label} | {h.upper()} | {fmt_de(row[f'wavg_implied_{h}_base'])} | "
                f"{fmt_de(row[f'wavg_implied_{h}_constant_intensity'])} | {fmt_de(row[f'delta_{h}_constant_intensity_pp'])} | "
                f"{fmt_de(row[f'wavg_implied_{h}_fade_to_median'])} | {fmt_de(row[f'delta_{h}_fade_to_median_pp'])} | "
                f"{fmt_de(row[f'wavg_implied_{h}_constant_dollar'])} | {fmt_de(row[f'delta_{h}_constant_dollar_pp'])} |"
            )
    lines.append("")
    lines.append("## Größte Beitragstreiber (5J, S&P 500 gesamt)")
    lines.append("")
    lines.append("### SBC-Intensität fadet auf Sektor-Median")
    lines.append("")
    lines.append("| Ticker | Unternehmen | Basket | Gewicht (%) | SBC/Umsatz (%) | Sektor-Median (%) | Δ 5J (pp) | Beitrag 5J (pp) |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|")
    for _, r in top_fade.iterrows():
        lines.append(
            f"| {r['ticker']} | {r['company']} | {r['basket']} | {fmt_de(r['weight_pct'])} | "
            f"{fmt_de(r['sbc_pct_rev'] * 100)} | {fmt_de(r['sector_median_sbc_pct_rev'] * 100)} | "
            f"{fmt_de(r['delta_5y_fade_to_median_pp'])} | {fmt_de(r['_contrib5_fade'])} |"
        )
    lines.append("")
    lines.append("### SBC konstant in USD")
    lines.append("")
    lines.append("| Ticker | Unternehmen | Basket | Gewicht (%) | SBC/Umsatz (%) | Δ 5J (pp) | Beitrag 5J (pp) |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for _, r in top_usd.iterrows():
        lines.append(
            f"| {r['ticker']} | {r['company']} | {r['basket']} | {fmt_de(r['weight_pct'])} | "
            f"{fmt_de(r['sbc_pct_rev'] * 100)} | {fmt_de(r['delta_5y_constant_dollar_pp'])} | "
            f"{fmt_de(r['_contrib5_usd'])} |"
        )
    lines.append("")
    lines.append("## Lesart")
    lines.append("")
    lines.append(
        f"Im Gesamtindex steigt der gewichtete 5J-Implied unter „SBC konstant % Umsatz“ von "
        f"{fmt_de(idx_all['wavg_implied_5y_base'])} % auf {fmt_de(idx_all['wavg_implied_5y_constant_intensity'])} % "
        f"(Δ {fmt_de(idx_all['delta_5y_constant_intensity_pp'])} pp; FCFF-Titel identisch zu T21, "
        f"Target-Margin-Titel führen SBC dauerhaft mit). "
        f"Mit Fade auf den Sektor-Median sind es {fmt_de(idx_all['wavg_implied_5y_fade_to_median'])} % "
        f"(Δ {fmt_de(idx_all['delta_5y_fade_to_median_pp'])} pp), mit konstantem USD-Betrag "
        f"{fmt_de(idx_all['wavg_implied_5y_constant_dollar'])} % (Δ {fmt_de(idx_all['delta_5y_constant_dollar_pp'])} pp). "
        f"Der Abstand zwischen den Szenarien zeigt, wie stark das Ergebnis von der Annahme über die künftige "
        f"SBC-Intensität abhängt; der Hauptteil des Effekts kommt weiterhin von Titeln mit dünner FCF-Marge "
        f"(v. a. AMZN; bei konstant % Umsatz zusätzlich META). Ohne AMZN bleibt der Effekt deutlich kleiner. Die Aussage „SBC ist eine reale "
        f"Kostenposition und hebt die eingepreiste Hürde“ bleibt in allen Szenarien erhalten; die Höhe ist "
        f"annahmeabhängig."
    )
    lines.append("")
    lines.append("## Grenzen")
    lines.append("")
    lines.append("- **SBC-Pfad ist eine Annahme, keine Prognose:** Die drei Szenarien spannen die Bandbreite "
                 "zwischen dauerhaft hoher, auf Sektor-Median normalisierter und sinkender SBC-Intensität auf. "
                 "Eine unternehmensspezifische Prognose (z. B. aus Analystenschätzungen oder Aktienkurs-/Mitarbeiterzahl) "
                 "liegt nicht vor.")
    lines.append("- **Abdeckung:** SBC-Daten für 405/503 Titel (84,54 % Indexgewicht); 342 Titel werden "
                 "angepasst (72,66 % Gewicht). 13 FCFF-Titel mit FCF ≤ 0 nach SBC bleiben unverändert; "
                 "Sleeve-Zeilen enthalten nur lösbare Titel.")
    lines.append("- **Finanzwerte:** FCFE/Ke- und DDM-Titel bleiben unverändert (SBC nicht modelliert).")
    lines.append("- **Extremwerte:** Wie in T21 können einzelne Titel den erweiterten Solver > 100 % benötigen; "
                 "Zählungen stehen in der JSON-Datei. Cap-/Winsorizing-Sensitivitäten siehe `docs/sp500_gap_checks.md`.")
    lines.append("- **Target-Margin:** Die Zielmarge bleibt die Sektor-Durchschnittsmarge vor SBC-Abzug; "
                 "SBC wird explizit zusätzlich abgezogen.")
    lines.append("- **Keine Anlageberatung.**")
    lines.append("")
    lines.append("## Dateien")
    lines.append("")
    lines.append("- `scripts/build_sp500_sbc_path.py` – reproduzierbares Skript.")
    lines.append("- `results/sp500/sbc_path/sp500_sbc_path_company.csv` – Titel-Ebene mit Pfad-Ergebnissen.")
    lines.append("- `results/sp500/sbc_path/sp500_sbc_path_summary.csv` – aggregierte Szenarien.")
    lines.append("- `results/sp500/sbc_path/sp500_sbc_path_report.json` – Validierung und Definitionen.")
    lines.append("")
    DOC.write_text("\n".join(lines), encoding="utf-8")

    print("Wrote", OUT_DIR, "and", DOC)
    print("max baseline PV diff", max_base_diff, "| max T21 FCFF resolve diff", max_fcff_diff)
    show = summary[summary["sleeve_only"] | summary["group"].str.startswith("S&P 500 (alle")]
    print(show[["group", "wavg_implied_5y_base", "wavg_implied_5y_constant_intensity",
                "wavg_implied_5y_fade_to_median", "wavg_implied_5y_constant_dollar",
                "wavg_implied_10y_base", "wavg_implied_10y_constant_intensity",
                "wavg_implied_10y_fade_to_median", "wavg_implied_10y_constant_dollar"]].to_string(index=False))
    print("sector medians:", {k: round(v * 100, 2) for k, v in sorted(med.items())})


if __name__ == "__main__":
    main()
