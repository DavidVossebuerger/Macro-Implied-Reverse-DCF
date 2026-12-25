#!/usr/bin/env python3
"""95%-Konfidenzintervalle (Bootstrap-Perzentil) der Forward-Sharpe je
Makro-Regime, 3M/6M, nicht-ueberlappend.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/dow_family"
IN = RES / "macro_regime_monthly.csv"
OUT = RES / "macro_regime_sharpe_ci.csv"
B = 10000
SEED = 42


def nonoverlap(df: pd.DataFrame, months: int) -> pd.DataFrame:
    df = df.sort_values("date")
    keep, nxt = [], None
    for i, r in df.iterrows():
        if nxt is None or r["date"] >= nxt:
            keep.append(i)
            nxt = r["date"] + pd.DateOffset(months=months)
    return df.loc[keep]


def boot_ci(x: np.ndarray, rng: np.random.Generator):
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan, np.nan, np.nan
    draws = rng.choice(x, size=(B, len(x)), replace=True)
    means = draws.mean(axis=1)
    meds = np.median(draws, axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)),
            float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5)))


def main() -> None:
    m = pd.read_csv(IN, parse_dates=["date"])
    rng = np.random.default_rng(SEED)
    rows = []
    for months in (3, 6):
        for (idx, model), g in m.groupby(["index", "model"]):
            base = g.dropna(subset=[f"fwd_{months}m_sharpe"])
            s = nonoverlap(base, months)
            for reg, gg in s.groupby("regime", sort=False):
                sh = gg[f"fwd_{months}m_sharpe"].to_numpy(dtype=float)
                mlo, mhi, mdlo, mdhi = boot_ci(sh, rng)
                rows.append({
                    "index": idx, "model": model, "fwd_months": int(months), "regime": reg,
                    "n": len(sh), "mean_sharpe": float(np.mean(sh)), "median_sharpe": float(np.median(sh)),
                    "ci95_mean_low": mlo, "ci95_mean_high": mhi,
                    "ci95_median_low": mdlo, "ci95_median_high": mdhi,
                    "std_sharpe": float(np.std(sh, ddof=1)) if len(sh) > 1 else np.nan,
                })
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False, encoding="utf-8-sig", float_format="%.6f")
    show = out[(out.model.eq("Sektor-TG")) & (out.fwd_months.eq(3))]
    print("95%-CI Mean-Sharpe, 3M, 5J Sektor-TG, nicht-ueberlappend:")
    print(show[["index", "regime", "n", "mean_sharpe", "ci95_mean_low", "ci95_mean_high",
                "median_sharpe", "ci95_median_low", "ci95_median_high"]].round(2).to_string(index=False))
    print("Wrote:", OUT)


if __name__ == "__main__":
    main()
