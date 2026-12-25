#!/usr/bin/env python3
"""Delta der impliziten Wachstumsrate zum 12M-Durchschnitt vs. S&P-500-Renditen.

Erzeugt: sp500_hybrid_index_delta_vs_spx.png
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
HIST = ROOT / "sp500_hybrid_index_history.csv"
OUT_PNG = ROOT / "sp500_hybrid_index_delta_vs_spx.png"

ORANGE, NAVY, GREY = "#C55A11", "#1F3864", "#7F7F7F"


def main():
    h = pd.read_csv(HIST, parse_dates=["date"])
    h = h[h["weight_coverage_pct"] >= 50].reset_index(drop=True)
    for hz in (5, 10):
        h[f"dma_{hz}y"] = h[f"wavg_{hz}y"] - h[f"ma12_wavg_{hz}y"]
    px = h["sp500_close"]
    for f in (1, 3, 6):
        h[f"fwd{f}"] = px.shift(-f) / px - 1

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#BFBFBF",
        "axes.linewidth": 0.8, "axes.labelcolor": "#333333", "xtick.color": "#555555",
        "ytick.color": "#555555", "figure.facecolor": "white", "axes.facecolor": "white",
    })
    fig = plt.figure(figsize=(13, 11))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.5, 1.3, 1.3], hspace=0.38,
                          left=0.075, right=0.965, top=0.90, bottom=0.075)
    dates = h["date"]

    # Panel 1: Delta zum 12M-Durchschnitt
    ax1 = fig.add_subplot(gs[0])
    ax1.axhline(0, color="#999999", lw=0.9)
    ax1.plot(dates, h["dma_5y"] * 100, color=ORANGE, lw=2.2, label="5J-Delta zum 12M-Average")
    ax1.plot(dates, h["dma_10y"] * 100, color=NAVY, lw=2.2, label="10J-Delta zum 12M-Average")
    ax1.fill_between(dates, 0, h["dma_5y"] * 100, where=h["dma_5y"] < 0,
                     color="#C00000", alpha=0.22, interpolate=True, label="unter Average (5J)")
    ax1.set_ylabel("Delta zum 12M-Average\n(Prozentpunkte)")
    ax1.set_title("Delta der impliziten Wachstumsrate zum 12M-Durchschnitt vs. S&P 500",
                  loc="left", fontsize=15, fontweight="bold", color=NAVY, pad=28)
    ax1.text(0, 1.018, "Monatlich · Delta = Linie minus eigener 12M-Durchschnitt · Rot schraffiert = unter dem Average",
             transform=ax1.transAxes, fontsize=10, color="#555555")
    ax1.grid(axis="y", color="#E5E5E5", lw=0.8)
    ax1.set_axisbelow(True)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:+.1f} pp".replace(".", ",")))
    ax1.set_ylim(bottom=min(h["dma_5y"].min() * 100, -3.0) - 1.8)
    ax1.legend(loc="lower left", frameon=False, ncol=3, fontsize=9.5)
    ax1.tick_params(axis="x", labelbottom=False)
    ax1.set_xlim(dates.min(), dates.max().to_pydatetime() + pd.Timedelta(days=80))

    # Panel 2: S&P 500 mit markierten Unter-Average-Phasen (5J)
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax2.plot(dates, h["sp500_close"], color=GREY, lw=1.9)
    below = (h["dma_5y"] < 0).to_numpy()
    in_run = False
    for i, b in enumerate(below):
        if b and not in_run:
            start, in_run = i, True
        if in_run and (not b or i == len(below) - 1):
            end = i if b else i - 1
            ax2.axvspan(dates[start], dates[end] + pd.Timedelta(days=15),
                        color="#C00000", alpha=0.12, lw=0)
            in_run = False
    ax2.set_ylabel("S&P 500\n(Indexstand)")
    ax2.grid(axis="y", color="#E5E5E5", lw=0.8)
    ax2.set_axisbelow(True)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}".replace(",", ".")))
    ok = h["sp500_close"].notna()
    last = h.loc[ok].iloc[-1]
    ax2.annotate(f"{last['sp500_close']:,.0f}".replace(",", "."),
                 xy=(last["date"], last["sp500_close"]), xytext=(8, 0),
                 textcoords="offset points", va="center", fontsize=9.5, color="#444444")
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # Panel 3: Durchschnittliche Folgerendite über/unter dem Average
    ax3 = fig.add_subplot(gs[2])
    x = np.arange(3)
    width = 0.19
    colors = {"5J": ORANGE, "10J": NAVY}
    groups = [
        ("5J über", (h["dma_5y"] > 0), colors["5J"], 1.0),
        ("5J unter", (h["dma_5y"] < 0), colors["5J"], 0.40),
        ("10J über", (h["dma_10y"] > 0), colors["10J"], 1.0),
        ("10J unter", (h["dma_10y"] < 0), colors["10J"], 0.40),
    ]
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    for (label, mask, color, alpha), off in zip(groups, offsets):
        means = [h.loc[mask, f"fwd{f}"].dropna().mean() * 100 for f in (1, 3, 6)]
        ax3.bar(x + off, means, width, color=color, alpha=alpha, label=label, edgecolor="white", lw=0.5)
        for xi, m in zip(x + off, means):
            ax3.annotate(f"{m:+.1f}".replace(".", ","), xy=(xi, m),
                         xytext=(0, 3 if m >= 0 else -11), textcoords="offset points",
                         ha="center", fontsize=8, color="#333333")
    ax3.axhline(0, color="#999999", lw=0.9)
    ax3.set_xticks(x)
    ax3.set_xticklabels(["1 Monat voraus", "3 Monate voraus", "6 Monate voraus"])
    ax3.set_ylabel("Ø S&P-500-Rendite\n(%)")
    ax3.grid(axis="y", color="#E5E5E5", lw=0.8)
    ax3.set_axisbelow(True)
    ax3.spines[["top", "right"]].set_visible(False)
    ax3.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0f} %"))
    ax3.legend(loc="upper left", frameon=False, ncol=4, fontsize=9.5)

    fig.text(0.075, 0.025,
             f"Zeitraum: {dates.min():%d.%m.%Y}–{dates.max():%d.%m.%Y} · {len(h)} Monatswerte · "
             "Unter dem Average: 5J 8 Monate (mit Folgerendite), 10J 6 Monate · "
             "Korrelation Delta zu 3M-Rendite ≈ −0,25 · kleine Stichprobe, rein deskriptiv.",
             fontsize=8.5, color="#666666")

    fig.savefig(OUT_PNG, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Wrote:", OUT_PNG)


if __name__ == "__main__":
    main()
