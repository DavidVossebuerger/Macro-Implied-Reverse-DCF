#!/usr/bin/env python3
"""Erzeugt die Abbildungen fuer das DEMO-Paper (paper/figures/).

Liest ausschliesslich Ergebnisdateien unter ../results/ und kopiert
vorhandene Abbildungen aus ../report/figures bzw. ../results/.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "figures"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#1F3864"
ORANGE = "#C55A11"
BLUE = "#2E75B6"
GREEN = "#548235"
RED = "#C0392B"
GOLD = "#BF9000"
GREY = "#7F7F7F"
LIGHT_GREY = "#E7E6E6"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": NAVY,
        "axes.labelsize": 9,
        "axes.edgecolor": "#BFBFBF",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#E6E6E6",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "text.color": "#222222",
        "axes.unicode_minus": True,
        "legend.frameon": False,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
    }
)


def copy_existing() -> None:
    srcs = {
        "sp500_hybrid_index_history.png": ROOT / "report/figures/sp500_hybrid_index_history.png",
        "dow_hybrid_history.png": ROOT / "report/figures/dow_hybrid_history.png",
        "consumer_calibrated_delta.png": ROOT
        / "results/consumer_revenue_beta/consumer_calibrated_delta.png",
        "msci_world_delta_history.png": ROOT
        / "results/msci_world/msci_world_delta_history.png",
    }
    for name, src in srcs.items():
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copy2(src, OUT / name)


def fig_msci_regions() -> None:
    reg = pd.read_csv(ROOT / "results/msci_world/evaluation/regions.csv")
    r = reg[reg["group_type"] == "Kernregion"].copy()
    order = [
        "USA",
        "Europa/Eurozone",
        "Japan",
        "UK",
        "Kanada",
        "Schweiz",
        "Australien",
        "Rest",
    ]
    label_map = {
        "USA": "USA",
        "Europa/Eurozone": "Europa/Eurozone",
        "Japan": "Japan",
        "UK": "UK",
        "Kanada": "Kanada",
        "Schweiz": "Schweiz",
        "Australien": "Australien",
        "Rest": "Rest",
    }
    r["order"] = r["group"].map({k: i for i, k in enumerate(order)})
    r = r.sort_values("order")

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.35), gridspec_kw={"width_ratios": [1.05, 1.0]})
    # Left: Delta 5J / 10J
    ax = axes[0]
    y = np.arange(len(r))
    h = 0.38
    ax.barh(y - h / 2, r["weighted_mean_delta_5y_pp"], height=h, color=ORANGE, label="Delta 5J")
    ax.barh(y + h / 2, r["weighted_mean_delta_10y_pp"], height=h, color=NAVY, label="Delta 10J")
    for yi, v in zip(y - h / 2, r["weighted_mean_delta_5y_pp"]):
        ax.text(v + 0.35, yi, f"{v:.1f}".replace(".", ","), va="center", ha="left", fontsize=7.3, color="#333333")
    for yi, v in zip(y + h / 2, r["weighted_mean_delta_10y_pp"]):
        ax.text(v + 0.35, yi, f"{v:.1f}".replace(".", ","), va="center", ha="left", fontsize=7.3, color="#555555")
    ax.set_yticks(y)
    ax.set_yticklabels([label_map[x] for x in r["group"]], fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0, 30.5)
    ax.set_xlabel("Delta = Implied − Geo-Prognose (pp)")
    ax.set_title("Geo-Delta nach Region")
    ax.grid(axis="x", color="#E6E6E6")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=7.8)

    # Right: contribution share 5J
    ax = axes[1]
    shares = r["contribution_share_5y_pct"].astype(float)
    colors = [ORANGE if g == "USA" else BLUE for g in r["group"]]
    ax.barh(y, shares, height=0.58, color=colors)
    for yi, v in zip(y, shares):
        ax.text(v + 1.0, yi, f"{v:,.1f} %".replace(".", ","), va="center", ha="left", fontsize=7.3)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.invert_yaxis()
    ax.set_xlim(0, 106)
    ax.set_xlabel("Anteil am MSCI-World-Delta 5J (%)")
    ax.set_title("Beitrag zum Gesamt-Delta 5J")
    ax.grid(axis="x", color="#E6E6E6")
    ax.grid(axis="y", visible=False)

    fig.suptitle(
        "MSCI World (Geo-Modell): regionale Bewertungslücken und Beitrag zum Index-Delta",
        fontsize=11,
        fontweight="bold",
        color=NAVY,
        y=1.04,
    )
    fig.text(
        0.5,
        -0.09,
        "Stand 19.12.2026 · 1.213 Positionen, 1.207 gelöst (99,863 % Gewicht) · Berichtswährung je Unternehmen · "
        "Delta = Implied Growth − geo-gewichtete Makro-Prognose (Baseline-Makro).",
        ha="center",
        fontsize=7.1,
        color="#666666",
    )
    fig.tight_layout()
    fig.savefig(OUT / "msci_world_regions.png")
    plt.close(fig)


def fig_msci_zscore() -> None:
    hist = pd.read_csv(ROOT / "results/msci_world/msci_world_geo_delta_history_monthly.csv")
    hist["date"] = pd.to_datetime(hist["date"])
    cur = pd.read_csv(ROOT / "results/msci_world/msci_world_geo_delta_zscore_current.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2))

    # Left: Delta time series (Gesamt 5J/10J)
    ax = axes[0]
    for hz, col, lab in [(5, ORANGE, "5 Jahre"), (10, NAVY, "10 Jahre")]:
        s = hist[(hist["group"] == "Gesamt") & (hist["horizon_y"] == hz)].sort_values("date")
        s = s[s["date"] >= "2010-06-30"]
        ax.plot(s["date"], s["delta_pp"], color=col, lw=1.4, label=f"Delta {lab}")
        ax.scatter(s["date"].iloc[-1], s["delta_pp"].iloc[-1], color=col, s=16, zorder=5)
        ax.annotate(
            f"{s['delta_pp'].iloc[-1]:.1f} pp".replace(".", ","),
            xy=(s["date"].iloc[-1], s["delta_pp"].iloc[-1]),
            xytext=(5, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=7.2,
            color=col,
            fontweight="bold",
        )
    last_date = hist["date"].max()
    ax.set_xlim(pd.Timestamp("2010-04-01"), last_date + pd.DateOffset(days=520))
    ax.axhline(0, color="#999999", lw=0.7)
    ax.set_title("Delta-Historie Gesamt-MSCI-World")
    ax.set_ylabel("Delta (pp)")
    ax.legend(loc="upper left", fontsize=7.8)
    ax.tick_params(axis="x", labelsize=7.5)

    # Right: z_asym history with zone bands
    ax = axes[1]
    ax.axhspan(-5, -1, color="#F2C4C4", alpha=0.45)
    ax.axhspan(-1, 0, color="#F5E2D0", alpha=0.45)
    ax.axhspan(0, 1.5, color="#D9EAD3", alpha=0.5)
    ax.axhspan(1.5, 2.3, color="#FFF2CC", alpha=0.65)
    ax.axhspan(2.3, 5, color="#E4D7F2", alpha=0.5)
    for yv in [-1, 0, 1.5, 2.3]:
        ax.axhline(yv, color="#9A9A9A", lw=0.6, ls="--")
    for hz, col, lab in [(5, ORANGE, "z_asym 5J"), (10, NAVY, "z_asym 10J")]:
        s = hist[(hist["group"] == "Gesamt") & (hist["horizon_y"] == hz)].sort_values("date")
        s = s[s["date"] >= "2010-06-30"]
        ax.plot(s["date"], s["z_asym"], color=col, lw=1.4, label=lab)
        ax.scatter(s["date"].iloc[-1], s["z_asym"].iloc[-1], color=col, s=16, zorder=5)
        ax.annotate(
            f"{s['z_asym'].iloc[-1]:.2f}".replace(".", ","),
            xy=(s["date"].iloc[-1], s["z_asym"].iloc[-1]),
            xytext=(5, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=7.2,
            color=col,
            fontweight="bold",
        )
    ax.set_xlim(pd.Timestamp("2010-04-01"), last_date + pd.DateOffset(days=520))
    ax.set_ylim(-4.5, 4.8)
    ax.set_title("Asymmetrischer 12M-Z-Score")
    ax.set_ylabel("z_asym (σ-Einheiten)")
    ax.legend(loc="upper left", fontsize=7.8, ncol=2)
    ax.tick_params(axis="x", labelsize=7.5)
    handles = [
        Patch(facecolor="#F2C4C4", alpha=0.7, label="Stress"),
        Patch(facecolor="#F5E2D0", alpha=0.7, label="Warnung"),
        Patch(facecolor="#D9EAD3", alpha=0.7, label="Gesund"),
        Patch(facecolor="#FFF2CC", alpha=0.8, label="Heiß"),
        Patch(facecolor="#E4D7F2", alpha=0.7, label="Überhitzt"),
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=6.6, ncol=3, handlelength=1.1,
              columnspacing=0.8, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")

    fig.suptitle(
        "MSCI World: Delta-Zeitreihe und Abstand zum rollierenden 12M-Durchschnitt (2010–2026)",
        fontsize=11,
        fontweight="bold",
        color=NAVY,
        y=1.04,
    )
    fig.text(
        0.5,
        -0.1,
        "Monatswerte 2010-06-30–2026-12-19 (199/204 Monate mit Delta Average) · Zonen: Stress < −1σ, Warnung −1σ–0, "
        "Gesund 0–+1,5σ, Heiß +1,5σ–+2,3σ, Überhitzt > +2,3σ · aktuelle Werte Gesamt 5J z_asym 1,70 (Heiß), 10J 0,99 (Gesund).",
        ha="center",
        fontsize=7.0,
        color="#666666",
    )
    fig.tight_layout()
    fig.savefig(OUT / "msci_world_zscore.png")
    plt.close(fig)


if __name__ == "__main__":
    copy_existing()
    fig_msci_regions()
    fig_msci_zscore()
    print("Figuren geschrieben:", sorted(p.name for p in OUT.glob("*.png")))
