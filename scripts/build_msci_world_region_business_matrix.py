#!/usr/bin/env python3
"""MSCI World: 2D-Matrix Region x Business (T53).

Kreuzt die regionale Umsatzexposure (TradingView-Regionen, 8 Makro-Blöcke) mit
der Geschäftsmix-Exposure (TradingView-Business-Segmente, 4 Makro-Kategorien)
auf Indexgewicht-Basis.

Zelle (Region r, Business k) = sum_i weight_pct_i * geo_i,r * bw_i,k
Row-Summe = regionale Exposure in Indexgewicht-Prozentpunkten;
Col-Summe = Business-Exposure in Indexgewicht-Prozentpunkten; Gesamt = 100 %.

Output:
- results/msci_world/msci_world_region_business_matrix.csv

Run:
  python3 scripts/build_msci_world_region_business_matrix.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
GEO_COMPANY = ROOT / "results/msci_world/msci_world_geo_company.csv"
OUT = ROOT / "results/msci_world/msci_world_region_business_matrix.csv"

BLOCKS = ["USA", "EUROZONE", "JAPAN", "UK", "CANADA", "SWITZERLAND", "CHINA_APAC", "REST_WORLD"]
BLOCK_LABELS = {
    "USA": "USA",
    "EUROZONE": "Eurozone",
    "JAPAN": "Japan",
    "UK": "UK",
    "CANADA": "Kanada",
    "SWITZERLAND": "Schweiz",
    "CHINA_APAC": "China/APAC",
    "REST_WORLD": "Rest der Welt/Global",
}
BASKETS = [
    ("Consumer (PCE)", "geo_bw_consumer"),
    ("B2B/Tech (IP/GFCF)", "geo_bw_b2b"),
    ("Industrials/GFCF", "geo_bw_industrials"),
    ("Other (Fin/RE/Util/HC)", "geo_bw_other"),
]


def main() -> int:
    df = pd.read_csv(GEO_COMPANY)
    req = ["weight_pct"] + [f"geo_{b}" for b in BLOCKS] + [c for _, c in BASKETS] + ["business_mix_source"]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise SystemExit(f"Fehlende Spalten in {GEO_COMPANY}: {missing}")

    w = pd.to_numeric(df["weight_pct"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    geo = df[[f"geo_{b}" for b in BLOCKS]].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    geo = np.clip(geo, 0.0, None)
    gsum = geo.sum(axis=1)
    valid = gsum > 0
    geo[valid] = geo[valid] / gsum[valid, None]
    bw = df[[c for _, c in BASKETS]].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    bw = np.clip(bw, 0.0, None)
    bsum = bw.sum(axis=1)
    valid_b = bsum > 0
    bw[valid_b] = bw[valid_b] / bsum[valid_b, None]

    cell = np.zeros((len(BLOCKS), len(BASKETS)), dtype=float)
    n_by_block = np.zeros(len(BLOCKS), dtype=int)
    for bi in range(len(BLOCKS)):
        g = geo[:, bi]
        n_by_block[bi] = int(((g > 1e-12) & (w > 0)).sum())
        for ki in range(len(BASKETS)):
            cell[bi, ki] = float((w * g * bw[:, ki]).sum())

    rows = []
    for bi, b in enumerate(BLOCKS):
        row = {
            "region_block": b,
            "region_label": BLOCK_LABELS[b],
        }
        for ki, (bname, _) in enumerate(BASKETS):
            row[bname] = round(float(cell[bi, ki]), 6)
        row["region_total_pct"] = round(float(cell[bi].sum()), 6)
        row["n_companies"] = int(n_by_block[bi])
        rows.append(row)
    total = {
        "region_block": "TOTAL",
        "region_label": "Gesamt",
    }
    for ki, (bname, _) in enumerate(BASKETS):
        total[bname] = round(float(cell[:, ki].sum()), 6)
    total["region_total_pct"] = round(float(cell.sum()), 6)
    total["n_companies"] = int(len(df))
    rows.append(total)

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(out.to_string(index=False), flush=True)
    print(f"\nSumme Matrix: {cell.sum():.6f} % (erwartet 100.0); Zeilen n={cell.shape[0]}, Spalten n={cell.shape[1]}", flush=True)
    print("Wrote", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
