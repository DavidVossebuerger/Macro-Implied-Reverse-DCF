#!/usr/bin/env python3
"""Stichproben-Audit der KI-Segmentklassifikation (S&P 500, Russell 2000, MSCI World/TV).

Zieht deterministisch je Quelle 25 Segmente (Seed 42) aus der API-Population,
vergleicht die KI-Klasse mit manuell vergebenen Erwartungsklassen und schreibt
Ergebnisdateien nach results/ai_classification_audit/.

Die Labels sind eine Einzelprüfung durch den Assistenten anhand von Segmentname,
GICS-Sektor und Unternehmenskontext. Kein Zweitprüfer, keine 10-K-Prüfung.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "ai_classification_audit"
SEED = 42
N_PER_SOURCE = 25

CATS = [
    "CONSUMER_PCE",
    "B2B_TECH_IP",
    "INDUSTRIALS_GFCF",
    "FINANCIALS_RE_UTIL_HC",
    "GEOGRAPHIC_OR_GENERIC",
]

# Labels: (source, row_index_in_source_df) -> (expected_category, verdict, note)
# verdict: correct | borderline | clear_error
LABELS = {
    # ---------------- S&P 500 ----------------
    ("sp500", 0): ("FINANCIALS_RE_UTIL_HC", "correct", "Medizintechnik, Health Care"),
    ("sp500", 1): ("INDUSTRIALS_GFCF", "borderline", "GICS IT, aber Test-/Industrietechnik (Defense/Instrumente)"),
    ("sp500", 2): ("FINANCIALS_RE_UTIL_HC", "correct", "Senior Housing REIT"),
    ("sp500", 3): ("CONSUMER_PCE", "correct", "Katzenfutter"),
    ("sp500", 4): ("CONSUMER_PCE", "correct", "DIY-Autoteilehandel"),
    ("sp500", 5): ("CONSUMER_PCE", "correct", "Outdoor-Konsumelektronik"),
    ("sp500", 6): ("INDUSTRIALS_GFCF", "correct", "Baumaschinen"),
    ("sp500", 7): ("CONSUMER_PCE", "correct", "Direct-to-Consumer Streaming"),
    ("sp500", 8): ("CONSUMER_PCE", "correct", "Haushaltsgeräte"),
    ("sp500", 9): ("CONSUMER_PCE", "correct", "Geo-Label Europa, Werbung bleibt Consumer"),
    ("sp500", 10): ("FINANCIALS_RE_UTIL_HC", "correct", "Versorger"),
    ("sp500", 11): ("INDUSTRIALS_GFCF", "correct", "Industriedistribution"),
    ("sp500", 12): ("CONSUMER_PCE", "correct", "Getränke Nordamerika"),
    ("sp500", 13): ("FINANCIALS_RE_UTIL_HC", "correct", "Medizintechnik Ultrasound"),
    ("sp500", 14): ("FINANCIALS_RE_UTIL_HC", "correct", "Pharma"),
    ("sp500", 15): ("B2B_TECH_IP", "correct", "IT-Services Oracle"),
    ("sp500", 16): ("INDUSTRIALS_GFCF", "borderline", "Speiseöl-/Zutaten-B2B, AI Consumer (0,56)"),
    ("sp500", 17): ("B2B_TECH_IP", "correct", "HR-Software/Services B2B"),
    ("sp500", 18): ("FINANCIALS_RE_UTIL_HC", "correct", "Investment Banking"),
    ("sp500", 19): ("FINANCIALS_RE_UTIL_HC", "correct", "Versicherung"),
    ("sp500", 20): ("B2B_TECH_IP", "clear_error", "Everpure/Hardware-Produkt, AI GEO statt B2B Tech"),
    ("sp500", 21): ("FINANCIALS_RE_UTIL_HC", "correct", "Versorger"),
    ("sp500", 22): ("CONSUMER_PCE", "correct", "Snacks"),
    ("sp500", 23): ("FINANCIALS_RE_UTIL_HC", "correct", "Medizintechnik"),
    ("sp500", 24): ("FINANCIALS_RE_UTIL_HC", "correct", "Rückversicherung"),
    # ---------------- Russell 2000 ----------------
    ("russell2000", 0): ("FINANCIALS_RE_UTIL_HC", "correct", "Versorger-Geschäftskunden"),
    ("russell2000", 1): ("CONSUMER_PCE", "correct", "Restaurantbuchungsplattform"),
    ("russell2000", 2): ("B2B_TECH_IP", "correct", "Cybersecurity"),
    ("russell2000", 3): ("INDUSTRIALS_GFCF", "borderline", "Lease Arrangements Energie, Konfidenz 0,41"),
    ("russell2000", 4): ("INDUSTRIALS_GFCF", "correct", "Frachtspedition B2B"),
    ("russell2000", 5): ("INDUSTRIALS_GFCF", "borderline", "EV-Ladehardware, teils B2B/Consumer"),
    ("russell2000", 6): ("B2B_TECH_IP", "correct", "Halbleiter Connectivity"),
    ("russell2000", 7): ("CONSUMER_PCE", "correct", "Company-operated Stores"),
    ("russell2000", 8): ("FINANCIALS_RE_UTIL_HC", "correct", "Versicherungsprodukte"),
    ("russell2000", 9): ("B2B_TECH_IP", "correct", "SaaS und Lizenz"),
    ("russell2000", 10): ("CONSUMER_PCE", "correct", "Restaurant"),
    ("russell2000", 11): ("FINANCIALS_RE_UTIL_HC", "correct", "Pharma"),
    ("russell2000", 12): ("FINANCIALS_RE_UTIL_HC", "correct", "Senioren-Immobilien REIT"),
    ("russell2000", 13): ("B2B_TECH_IP", "correct", "Wartung und Support Software"),
    ("russell2000", 14): ("B2B_TECH_IP", "borderline", "Medizintechnik B2B, AI Other/HC"),
    ("russell2000", 15): ("CONSUMER_PCE", "correct", "Hausbau an Konsumenten"),
    ("russell2000", 16): ("FINANCIALS_RE_UTIL_HC", "correct", "Pharma"),
    ("russell2000", 17): ("INDUSTRIALS_GFCF", "borderline", "Life-Science-Zutaten B2B, AI Other/HC"),
    ("russell2000", 18): ("INDUSTRIALS_GFCF", "correct", "Goldmine"),
    ("russell2000", 19): ("B2B_TECH_IP", "clear_error", "Qualys Direct Revenue, AI GEO statt B2B Tech"),
    ("russell2000", 20): ("B2B_TECH_IP", "correct", "Halbleiter Infrastruktur"),
    ("russell2000", 21): ("GEOGRAPHIC_OR_GENERIC", "correct", "Other Initiatives = generisches Label"),
    ("russell2000", 22): ("FINANCIALS_RE_UTIL_HC", "correct", "Zinserträge Finanzwerte"),
    ("russell2000", 23): ("CONSUMER_PCE", "borderline", "Related Party Revenue, Kontext Streaming Consumer"),
    ("russell2000", 24): ("B2B_TECH_IP", "correct", "Halbleiter-/Werkstoffprodukte"),
    # ---------------- MSCI World / TradingView ----------------
    ("msci_world_tv", 0): ("B2B_TECH_IP", "clear_error", "Dassault Systèmes Services, AI Consumer statt B2B Software"),
    ("msci_world_tv", 1): ("CONSUMER_PCE", "correct", "Automobil"),
    ("msci_world_tv", 2): ("CONSUMER_PCE", "borderline", "Reifen Ersatzgeschäft Consumer + OEM"),
    ("msci_world_tv", 3): ("CONSUMER_PCE", "borderline", "Wholesale Vehicle: Auktion an Händler B2B, Kontext Gebrauchtwagenhandel"),
    ("msci_world_tv", 4): ("INDUSTRIALS_GFCF", "correct", "Aviation Leasing Industrie"),
    ("msci_world_tv", 5): ("CONSUMER_PCE", "correct", "Telekom Consumer"),
    ("msci_world_tv", 6): ("CONSUMER_PCE", "borderline", "Reifen Ersatzgeschäft Consumer + OEM"),
    ("msci_world_tv", 7): ("GEOGRAPHIC_OR_GENERIC", "correct", "Türkei = Geo-Label korrekt erkannt"),
    ("msci_world_tv", 8): ("FINANCIALS_RE_UTIL_HC", "correct", "Banking Privatkunden"),
    ("msci_world_tv", 9): ("INDUSTRIALS_GFCF", "clear_error", "Nutrien Retail = Agrar-Inputs an Landwirte, AI Consumer"),
    ("msci_world_tv", 10): ("FINANCIALS_RE_UTIL_HC", "correct", "Medizinprodukte"),
    ("msci_world_tv", 11): ("INDUSTRIALS_GFCF", "borderline", "IFF Taste = B2B-Zutaten, AI Consumer (0,50)"),
    ("msci_world_tv", 12): ("CONSUMER_PCE", "correct", "Einzelhandel Kolumbien"),
    ("msci_world_tv", 13): ("FINANCIALS_RE_UTIL_HC", "correct", "Medizintechnik"),
    ("msci_world_tv", 14): ("B2B_TECH_IP", "correct", "Network Security"),
    ("msci_world_tv", 15): ("B2B_TECH_IP", "borderline", "Corning Life Sciences = B2B-Laborware, AI Other/HC"),
    ("msci_world_tv", 16): ("INDUSTRIALS_GFCF", "correct", "Chemiedistribution B2B"),
    ("msci_world_tv", 17): ("GEOGRAPHIC_OR_GENERIC", "correct", "Chinese = Geo-Label korrekt erkannt"),
    ("msci_world_tv", 18): ("B2B_TECH_IP", "correct", "Halbleiter"),
    ("msci_world_tv", 19): ("B2B_TECH_IP", "borderline", "RNG-Lizenzen an Casinos B2B, Konfidenz 0,37"),
    ("msci_world_tv", 20): ("INDUSTRIALS_GFCF", "correct", "Baustoffe"),
    ("msci_world_tv", 21): ("INDUSTRIALS_GFCF", "correct", "Goldmine"),
    ("msci_world_tv", 22): ("B2B_TECH_IP", "clear_error", "Jabil Contract Manufacturing B2B, AI Consumer"),
    ("msci_world_tv", 23): ("INDUSTRIALS_GFCF", "borderline", "Symrise Aromen B2B, AI Industrial (0,47)"),
    ("msci_world_tv", 24): ("FINANCIALS_RE_UTIL_HC", "correct", "Mietwohnungen/Immobilien"),
}


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def main() -> None:
    sp = pd.read_csv(ROOT / "data/manifests/sp500_segment_macro_detail.csv")
    ru = pd.read_csv(ROOT / "data/manifests/russell2000_segment_macro_detail.csv")
    tv = pd.read_csv(ROOT / "data/manifests/msci_world_tv_business_detail.csv")

    pops = {
        "sp500": (sp[(sp["source"] == "api") & (sp["weight_in_company"] >= 0.05)],
                  "api_choice", "segment_name", "weight_in_company", "ticker", "gics_sector", "gics_sub_industry"),
        "russell2000": (ru[(ru["source"] == "segments_api") & (ru["weight_in_company"] >= 0.05)],
                        "api_choice", "segment_name", "weight_in_company", "ticker", "gics_sector", "gics_sub_industry"),
        "msci_world_tv": (tv[(tv["used"]) & (tv["method"] == "api") & (tv["share_pct"] >= 5)],
                          "choice", "segment", "share_pct", "symbol", "sector", None),
    }

    rows = []
    for src, (pop, ch, seg, wcol, tcol, scol, subcol) in pops.items():
        sample = pop.sample(N_PER_SOURCE, random_state=SEED)
        sample = sample.assign(_orig_index=sample.index).reset_index(drop=True)
        for pos, r in sample.iterrows():
            expected, verdict, note = LABELS[(src, int(pos))]
            pcol = {
                "CONSUMER_PCE": "prob_CONSUMER_PCE" if src == "msci_world_tv" else "p_consumer_pce",
                "B2B_TECH_IP": "prob_B2B_TECH_IP" if src == "msci_world_tv" else "p_b2b_tech_ip",
                "INDUSTRIALS_GFCF": "prob_INDUSTRIALS_GFCF" if src == "msci_world_tv" else "p_industrials_gfcf",
                "FINANCIALS_RE_UTIL_HC": "prob_FINANCIALS_RE_UTIL_HC" if src == "msci_world_tv" else "p_financials_re_util_hc",
                "GEOGRAPHIC_OR_GENERIC": "prob_GEOGRAPHIC_OR_GENERIC" if src == "msci_world_tv" else "p_geographic_or_generic",
            }[expected]
            rows.append({
                "source": src,
                "row_index": int(r["_orig_index"]),
                "ticker": r[tcol],
                "sector": r[scol],
                "sub_industry": r[subcol] if subcol else None,
                "segment_name": r[seg],
                "weight_pct": r[wcol] * 100 if src != "msci_world_tv" else r[wcol],
                "ai_choice": r[ch],
                "confidence": r["confidence"],
                "expected_choice": expected,
                "p_expected": r[pcol],
                "verdict": verdict,
                "note": note,
            })
    det = pd.DataFrame(rows)

    # Bei "correct" ist die KI-Klasse erwartet; bei GEO-Fällen ebenfalls.
    bad_correct = det[(det["verdict"] == "correct") & (det["ai_choice"] != det["expected_choice"])]
    if len(bad_correct):
        raise SystemExit(f"Label-Fehler: correct ohne Klassenübereinstimmung:\n{bad_correct}")

    det["weight_bucket"] = np.where(det["weight_pct"] >= 25, ">=25%", np.where(det["weight_pct"] >= 10, "10-25%", "5-10%"))

    OUT.mkdir(parents=True, exist_ok=True)
    det.to_csv(OUT / "sample_labels_75.csv", index=False, float_format="%.6f")

    summary_rows = []
    for src in ["sp500", "russell2000", "msci_world_tv", "all"]:
        d = det if src == "all" else det[det["source"] == src]
        n = len(d)
        for label, mask in [
            ("clear_error", d["verdict"] == "clear_error"),
            ("borderline", d["verdict"] == "borderline"),
            ("clear_plus_borderline", d["verdict"] != "correct"),
        ]:
            k = int(mask.sum())
            lo, hi = wilson(k, n)
            summary_rows.append({
                "source": src, "metric": label, "k": k, "n": n,
                "rate_pct": 100 * k / n, "ci95_low_pct": 100 * lo, "ci95_high_pct": 100 * hi,
            })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "error_rates.csv", index=False, float_format="%.4f")

    # GEO-Fälle gesondert
    geo_rows = det[det["ai_choice"] == "GEOGRAPHIC_OR_GENERIC"]
    geo_summary = []
    for src in ["sp500", "russell2000", "msci_world_tv", "all"]:
        g = geo_rows if src == "all" else geo_rows[geo_rows["source"] == src]
        geo_summary.append({
            "source": src,
            "n_geo_in_sample": len(g),
            "geo_correct": int((g["verdict"] == "correct").sum()),
            "geo_borderline": int((g["verdict"] == "borderline").sum()),
            "geo_clear_error": int((g["verdict"] == "clear_error").sum()),
        })
    pd.DataFrame(geo_summary).to_csv(OUT / "geo_cases.csv", index=False)

    # Populationskontext: Fehlerquote, Anteil GEO, Fallback-Anteile, Konfidenz
    sp_w = pd.read_csv(ROOT / "data/manifests/sp500_segment_macro_weights.csv")
    ru_w = pd.read_csv(ROOT / "data/manifests/russell2000_segment_macro_weights.csv")

    context = {
        "seed": SEED,
        "n_per_source": N_PER_SOURCE,
        "method": "stratified sample per source, uniform over API segments with weight>=5% of company revenue; labels by assistant from segment name, GICS sector and company context",
        "review": "single reviewer (assistant), no human second reviewer, no 10-K text verification",
        "populations": {
            "sp500_api_rows": int(len(pops["sp500"][0])),
            "russell2000_api_rows": int(len(pops["russell2000"][0])),
            "msci_world_tv_api_rows": int(len(pops["msci_world_tv"][0])),
        },
        "api_geo_share_pct": {
            "sp500": round(100 * (sp.loc[sp["source"] == "api", "api_choice"] == "GEOGRAPHIC_OR_GENERIC").mean(), 2),
            "russell2000": round(100 * (ru.loc[ru["source"] == "segments_api", "api_choice"] == "GEOGRAPHIC_OR_GENERIC").mean(), 2),
            "msci_world_tv": round(100 * (tv.loc[(tv["used"]) & (tv["method"] == "api"), "choice"] == "GEOGRAPHIC_OR_GENERIC").mean(), 2),
        },
        "api_mean_confidence": {
            "sp500": round(float(sp.loc[sp["source"] == "api", "confidence"].mean()), 3),
            "russell2000": round(float(ru.loc[ru["source"] == "segments_api", "confidence"].mean()), 3),
            "msci_world_tv": round(float(tv.loc[(tv["used"]) & (tv["method"] == "api"), "confidence"].mean()), 3),
        },
        "fallback_company_share_pct": {
            "sp500": round(100 * float((sp_w["method"] == "gics_fallback").mean()), 2),
            "russell2000": round(100 * float((ru_w["method"] == "gics_fallback").mean()), 2),
            "sp500_weight_pct": 4.14,
            "weight_note": "S&P: 52 Fallback-Titel, 4,14 % Indexgewicht (frueherer Lauf); Russell: Gewicht nicht in weights-CSV",
        },
        "error_rate_summary": summary.to_dict(orient="records"),
        "geo_cases": geo_summary,
        "clear_errors": det[det["verdict"] == "clear_error"][
            ["source", "ticker", "segment_name", "weight_pct", "ai_choice", "expected_choice", "confidence", "note"]
        ].to_dict(orient="records"),
    }
    (OUT / "audit_summary.json").write_text(json.dumps(context, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(summary.to_string(index=False))
    print("\nGEO:", pd.DataFrame(geo_summary).to_string(index=False))
    print("\nContext:", json.dumps({k: context[k] for k in ["api_geo_share_pct", "api_mean_confidence"]}, indent=2))
    print("\nClear errors:", len(det[det["verdict"] == "clear_error"]))
    print(det[det["verdict"] == "clear_error"][["source", "ticker", "segment_name", "weight_pct", "ai_choice", "expected_choice"]].to_string(index=False))


if __name__ == "__main__":
    main()
