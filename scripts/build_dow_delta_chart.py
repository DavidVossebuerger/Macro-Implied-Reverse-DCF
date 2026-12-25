#!/usr/bin/env python3
"""Dow Jones: Delta Average / Delta Real der impliziten Wachstumsrate vs. Kurs.

Input: dow_reverse_dcf_history.csv (aus build_dow_hybrid_history.py)
Output: dow_delta_vs_price.png, dow_delta_forward_returns.csv
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent
HIST = ROOT / "dow_reverse_dcf_history.csv"
OUT_PNG = ROOT / "dow_delta_vs_price.png"
OUT_FWD = ROOT / "dow_delta_forward_returns.csv"
ORANGE, NAVY, GREY, TEAL = "#C55A11", "#1F3864", "#7F7F7F", "#2F75B5"


def forward_summary(h: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in ("delta_avg_5y", "delta_avg_10y", "delta_real_wavg_5y", "delta_real_wavg_10y"):
        if col not in h.columns:
            continue
        for sign, label in [(1, "above_zero"), (-1, "below_zero")]:
            mask = h[col] > 0 if sign > 0 else h[col] < 0
            if mask.sum() == 0:
                continue
            for k in (1, 3, 6, 12):
                vals = h.loc[mask, f"fwd_{k}m"].dropna()
                if len(vals) == 0:
                    continue
                rows.append({
                    "signal": col, "state": label, "horizon_m": k,
                    "n_months": int(len(vals)),
                    "mean_forward_return": float(vals.mean()),
                    "median_forward_return": float(vals.median()),
                    "hit_rate_positive": float((vals > 0).mean()),
                })
    out = pd.DataFrame(rows)
    out["corr_signal_vs_forward"] = np.nan
    for col in out["signal"].unique():
        for k in (1, 3, 6, 12):
            c = h[col].corr(h[f"fwd_{k}m"])
            m = (out["signal"] == col) & (out["horizon_m"] == k)
            out.loc[m, "corr_signal_vs_forward"] = c
    return out


def make_chart(h: pd.DataFrame, fwd: pd.DataFrame) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#BFBFBF",
        "axes.linewidth": 0.8, "axes.labelcolor": "#333333", "xtick.color": "#555555",
        "ytick.color": "#555555", "figure.facecolor": "white", "axes.facecolor": "white",
    })
    dates = h["date"]
    fig = plt.figure(figsize=(13.5, 13.5))
    gs = fig.add_gridspec(4, 1, height_ratios=[1.45, 1.3, 1.35, 1.35], hspace=0.36,
                          left=0.075, right=0.965, top=0.92, bottom=0.075)

    # Panel 1: Delta Average
    ax1 = fig.add_subplot(gs[0])
    ax1.axhline(0, color="#999999", lw=0.9)
    ax1.plot(dates, h["delta_avg_5y"] * 100, color=ORANGE, lw=2.1, label="5J-Delta zum 12M-Average")
    ax1.plot(dates, h["delta_avg_10y"] * 100, color=NAVY, lw=2.1, label="10J-Delta zum 12M-Average")
    ax1.fill_between(dates, 0, h["delta_avg_5y"] * 100, where=h["delta_avg_5y"] < 0,
                     color="#C00000", alpha=0.18, interpolate=True, label="unter 12M-Average (5J)")
    ax1.set_ylabel("Delta zum 12M-Average\n(Prozentpunkte)")
    ax1.set_title("Dow Jones: Delta Average und Delta Real vs. Kurs",
                  loc="left", fontsize=15, fontweight="bold", color=NAVY, pad=28)
    ax1.text(0, 1.018, "Monatlich · Delta Average = implizite CAGR minus eigener 12M-Durchschnitt · 30 aktuelle Dow-Titel",
             transform=ax1.transAxes, fontsize=10, color="#555555")
    ax1.grid(axis="y", color="#E5E5E5", lw=0.8); ax1.set_axisbelow(True)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:+.0f}".replace(".", ",")))
    ax1.legend(loc="lower left", frameon=False, ncol=3, fontsize=8.5)
    ax1.tick_params(axis="x", labelbottom=False)
    ax1.set_xlim(dates.min(), dates.max().to_pydatetime() + pd.Timedelta(days=80))
    last = h.iloc[-1]
    for col, color, dy in [("delta_avg_5y", ORANGE, 6), ("delta_avg_10y", NAVY, -12)]:
        val = last[col] * 100
        ax1.scatter([last["date"]], [val], color=color, s=24, zorder=5)
        ax1.annotate(f"{val:+.1f} pp".replace(".", ","), xy=(last["date"], val),
                     xytext=(10, dy), textcoords="offset points", color=color, fontsize=9, fontweight="bold")

    # Panel 2: Delta Real
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax2.axhline(0, color="#999999", lw=0.9)
    ax2.plot(dates, h["delta_real_wavg_5y"] * 100, color=ORANGE, lw=2.1,
             label="5J-Implied minus realisierter Umsatz-CAGR 5J")
    ax2.plot(dates, h["delta_real_wavg_10y"] * 100, color=NAVY, lw=2.1,
             label="10J-Implied minus realisierter Umsatz-CAGR 10J")
    ax2.fill_between(dates, 0, h["delta_real_wavg_5y"] * 100, where=h["delta_real_wavg_5y"] < 0,
                     color="#C00000", alpha=0.18, interpolate=True)
    ax2.set_ylabel("Delta Real\n(Prozentpunkte)")
    ax2.grid(axis="y", color="#E5E5E5", lw=0.8); ax2.set_axisbelow(True)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:+.0f}".replace(".", ",")))
    ax2.legend(loc="upper left", frameon=False, ncol=1, fontsize=8.5)
    ax2.tick_params(axis="x", labelbottom=False)
    ax2.text(0.99, 0.04, "Positiv = Markt preist mehr Wachstum ein als zuletzt geliefert · realisiert ab 2014 (5J) bzw. 2019 (10J)",
             transform=ax2.transAxes, fontsize=8.3, color="#666666", ha="right")

    # Panel 3: Dow Jones price with below-average shading (5Y)
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    ax3.plot(dates, h["dow_close"], color=GREY, lw=1.9)
    below = (h["delta_avg_5y"] < 0).to_numpy()
    in_run = False
    for i, b in enumerate(below):
        if b and not in_run:
            start, in_run = i, True
        if in_run and (not b or i == len(below) - 1):
            end = i if not b else i - 1
            ax3.axvspan(dates.iloc[start], dates.iloc[end] + pd.Timedelta(days=15),
                        color="#C00000", alpha=0.12, lw=0)
            in_run = False
    ax3.set_ylabel("Dow Jones\n(Indexstand)")
    ax3.grid(axis="y", color="#E5E5E5", lw=0.8); ax3.set_axisbelow(True)
    ax3.spines[["top", "right"]].set_visible(False)
    ax3.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}".replace(",", ".")))
    ok = h["dow_close"].notna()
    lp = h.loc[ok].iloc[-1]
    ax3.annotate(f"{lp['dow_close']:,.0f}".replace(",", "."), xy=(lp["date"], lp["dow_close"]),
                 xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color="#444444")
    ax3.xaxis.set_major_locator(mdates.YearLocator())
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax3.tick_params(axis="x", labelbottom=False)

    # Panel 4: Forward returns by Delta Average sign
    ax4 = fig.add_subplot(gs[3])
    horizons = [1, 3, 6, 12]
    x = np.arange(len(horizons))
    width = 0.19
    groups = [
        ("5J über Average", (h["delta_avg_5y"] > 0), ORANGE, 1.0),
        ("5J unter Average", (h["delta_avg_5y"] < 0), ORANGE, 0.38),
        ("10J über Average", (h["delta_avg_10y"] > 0), NAVY, 1.0),
        ("10J unter Average", (h["delta_avg_10y"] < 0), NAVY, 0.38),
    ]
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    for (label, mask, color, alpha), off in zip(groups, offsets):
        means = [h.loc[mask, f"fwd_{k}m"].dropna().mean() * 100 for k in horizons]
        ax4.bar(x + off, means, width, color=color, alpha=alpha, label=label, edgecolor="white", lw=0.5)
        for xi, m in zip(x + off, means):
            if np.isfinite(m):
                ax4.annotate(f"{m:+.1f}".replace(".", ","), xy=(xi, m),
                             xytext=(0, 3 if m >= 0 else -11), textcoords="offset points",
                             ha="center", fontsize=8, color="#333333")
    ax4.axhline(0, color="#999999", lw=0.9)
    ax4.set_xticks(x)
    ax4.set_xticklabels(["1 Monat voraus", "3 Monate voraus", "6 Monate voraus", "12 Monate voraus"])
    ax4.set_ylabel("Ø Dow-Jones-Rendite\n(%)")
    ax4.grid(axis="y", color="#E5E5E5", lw=0.8); ax4.set_axisbelow(True)
    ax4.spines[["top", "right"]].set_visible(False)
    ax4.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0f} %"))
    ax4.legend(loc="upper left", frameon=False, ncol=4, fontsize=8.5)

    below_n = int((h["delta_avg_5y"] < 0).sum())
    corr12 = h["delta_avg_5y"].corr(h["fwd_12m"])
    fig.text(0.075, 0.022,
             f"Zeitraum: {dates.min():%d.%m.%Y}–{dates.max():%d.%m.%Y} · {len(h)} Monatswerte · "
             f"5J unter 12M-Average: {below_n} Monate · Korrelation Delta Average 5J zu 12M-Folgerendite ≈ {corr12:+.2f} · "
             "Überlappende Fenster, reine Deskription, keine Handelsstrategie; Survivorship Bias und konstante Diskontsätze beachten.",
             fontsize=8.3, color="#666666")
    fig.savefig(OUT_PNG, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    h = pd.read_csv(HIST, parse_dates=["date"])
    fwd = forward_summary(h)
    fwd.to_csv(OUT_FWD, index=False, encoding="utf-8-sig")
    make_chart(h, fwd)
    print("Wrote", OUT_PNG, OUT_FWD)


if __name__ == "__main__":
    main()
