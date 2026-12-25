#!/usr/bin/env python3
"""Asymmetrische "gesunde Zone" für Delta Average (Dow Jones + S&P 500).

Inputs:
  dow_reverse_dcf_history.csv
  sp500_hybrid_index_history.csv
  data/market/DJI.csv, data/market/SP500.csv (Tageskurse für realisierte Vola)

Outputs:
  healthy_zone_monthly.csv
  healthy_zone_stats.csv
  healthy_zone_thresholds.csv
  healthy_zone_summary.xlsx
  healthy_zone_5y.png, healthy_zone_10y.png

Methodik:
  Delta Average = implizite CAGR − eigener 12M-Durchschnitt (rolling 12, min. 6).
  Asymmetrischer z-Score: z = Delta / sd_neg für Delta < 0, z = Delta / sd_pos für Delta ≥ 0.
  Zonen (z): Stress < −1; Warnung −1..0; Gesund 0..+1,5; Heiß +1,5..+2,3; Überhitzt ≥ +2,3.
  (Die Grenzen +1,5/+2,3 entsprechen beim Dow-5J etwa P80/P90.)
  Ergänzend empirische Perzentil-Zonen je Index/Horizont: <P20; P20–P50; P50–P80; P80–P90; >P90.
  Outcomes: 12M- und 3J-Rendite (Preisindex, Monatschluss, 12/36 Monatswerte voraus),
  3M-Vola = annualisierte Std. der Tagesrenditen der nächsten 63 Handelstage.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from openpyxl.styles import Alignment, Font, PatternFill
from scipy import stats

ROOT = Path(__file__).resolve().parent

Z_ZONES = [
    ("Stress (< −1σ)", -1.0, -np.inf, -1.0),
    ("Warnung (−1σ bis 0)", 0.0, -1.0, 0.0),
    ("Gesund (0 bis +1,5σ)", 1.5, 0.0, 1.5),
    ("Heiß (+1,5σ bis +2,3σ)", 2.3, 1.5, 2.3),
    ("Überhitzt (≥ +2,3σ)", 4.0, 2.3, np.inf),
]
Z_LABELS = [z[0] for z in Z_ZONES]
P_LABELS = ["Stress (unter P20)", "Warnung (P20–P50)", "Gesund (P50–P80)", "Heiß (P80–P90)", "Überhitzt (über P90)"]
ZONE_COLORS = {
    Z_LABELS[0]: "#B2182B", P_LABELS[0]: "#B2182B",
    Z_LABELS[1]: "#EF8A62", P_LABELS[1]: "#EF8A62",
    Z_LABELS[2]: "#4D9221", P_LABELS[2]: "#4D9221",
    Z_LABELS[3]: "#E6AB02", P_LABELS[3]: "#E6AB02",
    Z_LABELS[4]: "#762A83", P_LABELS[4]: "#762A83",
}
ZONE_BG = {"#B2182B": "#F4CCCC", "#EF8A62": "#FCE4D6", "#4D9221": "#E2F0D9", "#E6AB02": "#FFF2CC", "#762A83": "#EADCF0"}
ORANGE, NAVY, GREY = "#C55A11", "#1F3864", "#7F7F7F"


def load_data() -> dict[str, pd.DataFrame]:
    dw = pd.read_csv(ROOT / "dow_reverse_dcf_history.csv", parse_dates=["date"])
    dw["close"] = dw["dow_close"]

    spx = pd.read_csv(ROOT / "sp500_hybrid_index_history.csv", parse_dates=["date"])
    # Gleiche Coverage-Schwelle wie beim Dow; 12M-Average sauber aus der gefilterten Reihe neu bilden.
    spx = spx[spx["weight_coverage_pct"] >= 60.0].copy().reset_index(drop=True)
    for hz in (5, 10):
        spx[f"ma12_wavg_{hz}y"] = spx[f"wavg_{hz}y"].rolling(12, min_periods=6).mean()
        spx[f"delta_avg_{hz}y"] = spx[f"wavg_{hz}y"] - spx[f"ma12_wavg_{hz}y"]
    spx["close"] = spx["sp500_close"]
    return {"DJIA": dw, "SPX": spx}


def add_outcomes(df: pd.DataFrame, index: str) -> pd.DataFrame:
    daily_path = ROOT / "data/market" / ("DJI.csv" if index == "DJIA" else "SP500.csv")
    d = pd.read_csv(daily_path, parse_dates=["Date"]).sort_values("Date").set_index("Date")
    d["ret"] = np.log(d["Adj Close"]).diff()
    idx = d.index.values
    vols = []
    for dt in df["date"]:
        j = np.searchsorted(idx, dt.to_datetime64(), side="right") - 1
        if j >= 0 and j + 1 + 63 <= len(d):
            vols.append(float(d["ret"].iloc[j + 1:j + 64].std() * np.sqrt(252)))
        else:
            vols.append(np.nan)
    df = df.copy()
    df["fwd_3m_vol"] = vols
    df["fwd_12m_ret"] = df["close"].shift(-12) / df["close"] - 1.0
    df["fwd_3y_total"] = df["close"].shift(-36) / df["close"] - 1.0
    df["fwd_3y_cagr"] = np.where(df["fwd_3y_total"] > -1, (1.0 + df["fwd_3y_total"]) ** (1.0 / 3.0) - 1.0, np.nan)
    return df


def zone_assign(x: pd.Series):
    x = pd.to_numeric(x, errors="coerce")
    valid = x.dropna()
    sd_neg = float(valid[valid < 0].std(ddof=1))
    sd_pos = float(valid[valid > 0].std(ddof=1))
    q20, q50, q80, q90 = [float(valid.quantile(q)) for q in (0.2, 0.5, 0.8, 0.9)]
    z = pd.Series(np.where(x < 0, x / sd_neg, x / sd_pos), index=x.index)
    z = z.where(x.notna())
    zz = pd.Series(pd.NA, index=x.index, dtype="object")
    zz[x.notna() & (z < -1.0)] = Z_LABELS[0]
    zz[x.notna() & (z >= -1.0) & (z < 0.0)] = Z_LABELS[1]
    zz[x.notna() & (z >= 0.0) & (z < 1.5)] = Z_LABELS[2]
    zz[x.notna() & (z >= 1.5) & (z < 2.3)] = Z_LABELS[3]
    zz[x.notna() & (z >= 2.3)] = Z_LABELS[4]
    pz = pd.Series(pd.NA, index=x.index, dtype="object")
    pz[x.notna() & (x < q20)] = P_LABELS[0]
    pz[x.notna() & (x >= q20) & (x < q50)] = P_LABELS[1]
    pz[x.notna() & (x >= q50) & (x < q80)] = P_LABELS[2]
    pz[x.notna() & (x >= q80) & (x < q90)] = P_LABELS[3]
    pz[x.notna() & (x >= q90)] = P_LABELS[4]
    pct_rank = x.rank(pct=True, method="average") * 100.0
    meta = {
        "sd_neg": sd_neg, "sd_pos": sd_pos,
        "semi_neg": float(np.sqrt(np.mean(valid.clip(upper=0) ** 2))),
        "semi_pos": float(np.sqrt(np.mean(valid.clip(lower=0) ** 2))),
        "q20": q20, "q50": q50, "q80": q80, "q90": q90,
        "z_1": -sd_neg, "z_2": 1.5 * sd_pos, "z_3": 2.3 * sd_pos,
    }
    return z, zz, pz, pct_rank, meta


def aggregate_stats(d: pd.DataFrame, index: str, horizon: int, scheme: str, labels: list[str]) -> list[dict]:
    rows = []
    for order, lab in enumerate(labels):
        g = d[d[f"{scheme}_zone_{horizon}y"] == lab] if scheme == "z" else d[d[f"pct_zone_{horizon}y"] == lab]
        if len(g) == 0:
            continue
        r12 = g["fwd_12m_ret"].dropna()
        r3 = g["fwd_3y_cagr"].dropna()
        vol = g["fwd_3m_vol"].dropna()
        delta = g[f"delta_avg_{horizon}y"].dropna() * 100.0
        rows.append({
            "index": index, "horizon_y": horizon, "scheme": "z_asym" if scheme == "z" else "percentile",
            "zone_order": order, "zone": lab, "n": int(len(g)),
            "mean_delta_pp": float(delta.mean()) if len(delta) else np.nan,
            "median_delta_pp": float(delta.median()) if len(delta) else np.nan,
            "n_12m": int(len(r12)), "mean_12m_ret": float(r12.mean()) if len(r12) else np.nan,
            "median_12m_ret": float(r12.median()) if len(r12) else np.nan,
            "hit_rate_12m": float((r12 > 0).mean()) if len(r12) else np.nan,
            "n_3y": int(len(r3)), "mean_3y_cagr": float(r3.mean()) if len(r3) else np.nan,
            "median_3y_cagr": float(r3.median()) if len(r3) else np.nan,
            "n_vol": int(len(vol)), "mean_3m_vol": float(vol.mean()) if len(vol) else np.nan,
            "median_3m_vol": float(vol.median()) if len(vol) else np.nan,
        })
    return rows


def make_chart(monthly: pd.DataFrame, thresholds: pd.DataFrame, horizon: int) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": "#BFBFBF",
        "axes.linewidth": 0.8, "axes.labelcolor": "#333333", "xtick.color": "#555555",
        "ytick.color": "#555555", "figure.facecolor": "white", "axes.facecolor": "white",
    })
    fig = plt.figure(figsize=(14.0, 13.8))
    gs = fig.add_gridspec(3, 2, hspace=0.38, wspace=0.20, left=0.065, right=0.975, top=0.85, bottom=0.08)
    fig.suptitle(f"Dow Jones & S&P 500: asymmetrische „gesunde Zone“ für Delta Average {horizon}J",
                 x=0.065, y=0.975, ha="left", fontsize=16, fontweight="bold", color=NAVY)
    fig.text(0.065, 0.946,
             "Delta Average = implizite CAGR minus eigener 12M-Durchschnitt · z asymmetrisch (σ getrennt für negative/positive Delta) · "
             "Zonen: Stress < −1σ · Warnung −1σ..0 · Gesund 0..+1,5σ · Heiß +1,5..+2,3σ · Überhitzt ≥ +2,3σ",
             fontsize=9.2, color="#555555")
    legend_handles = [Patch(facecolor=ZONE_COLORS[z], edgecolor="none", alpha=0.85, label=z) for z in Z_LABELS]
    fig.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(0.065, 0.923), ncol=5,
               frameon=False, fontsize=8.6, columnspacing=1.2, handlelength=1.2)
    pretty = {"DJIA": "Dow Jones", "SPX": "S&P 500"}
    for col, index in enumerate(("DJIA", "SPX")):
        d = monthly[(monthly["index"] == index) & monthly[f"delta_avg_{horizon}y"].notna()].copy()
        t = thresholds[(thresholds["index"] == index) & (thresholds["horizon_y"] == horizon)].iloc[0]
        current = monthly[monthly["index"] == index].iloc[-1]
        cur_delta = current[f"delta_avg_{horizon}y"] * 100.0
        x = d[f"delta_avg_{horizon}y"] * 100.0
        xlim = (float(np.nanmin(x)) - 1.0, float(np.nanmax(x)) + 1.0)
        zedges = [t["z_1_pp"], 0.0, t["z_2_pp"], t["z_3_pp"]]
        bounds = [xlim[0], zedges[0], 0.0, zedges[2], zedges[3], xlim[1]]

        # Row 1: histogram with asymmetric zones
        ax = fig.add_subplot(gs[0, col])
        for lo, hi, zlab in [(bounds[0], bounds[1], Z_LABELS[0]), (bounds[1], bounds[2], Z_LABELS[1]),
                             (bounds[2], bounds[3], Z_LABELS[2]), (bounds[3], bounds[4], Z_LABELS[3]),
                             (bounds[4], bounds[5], Z_LABELS[4])]:
            ax.axvspan(lo, hi, color=ZONE_BG[ZONE_COLORS[zlab]], alpha=0.9, lw=0)
        ax.hist(x, bins=28 if index == "DJIA" else 16, color=NAVY, alpha=0.55, edgecolor="white", linewidth=0.5, zorder=3)
        for e in zedges:
            ax.axvline(e, color="#444444", lw=0.9, ls="--", zorder=2)
        ax.axvline(0, color="#111111", lw=1.3, zorder=2)
        ax.axvline(cur_delta, color=ORANGE, lw=2.0, zorder=4)
        ymax = ax.get_ylim()[1]
        ax.annotate(f"aktuell\n{cur_delta:+.1f} pp".replace(".", ","), xy=(cur_delta, ymax * 0.88),
                    xytext=(6 if cur_delta < np.nanmedian(x) else -6, 0), textcoords="offset points",
                    ha="left" if cur_delta < np.nanmedian(x) else "right", va="top",
                    fontsize=8.2, color=ORANGE, fontweight="bold")
        ax.set_xlim(xlim)
        ax.set_ylabel("Anzahl Monate")
        ax.set_title(f"{pretty[index]} · Verteilung Delta Average {horizon}J  (n={len(d)}, {d['date'].min():%m/%Y}–{d['date'].max():%m/%Y})",
                     loc="left", fontsize=10.5, fontweight="bold", color=NAVY)
        ax.grid(axis="y", color="#E8E8E8", lw=0.6); ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelbottom=False)

        # Row 2: Delta vs. forward 3M volatility
        ax2 = fig.add_subplot(gs[1, col])
        for i, zlab in enumerate(Z_LABELS):
            ax2.axvspan(bounds[i], bounds[i + 1], color=ZONE_BG[ZONE_COLORS[zlab]], alpha=0.55, lw=0)
        colors = [ZONE_COLORS[z] for z in d[f"z_zone_{horizon}y"]]
        ax2.scatter(x, d["fwd_3m_vol"] * 100.0, c=colors, s=26, alpha=0.80, edgecolors="white", linewidths=0.4, zorder=3)
        # empirical percentile-zone medians
        pv = []
        for plab in P_LABELS:
            g = d[d[f"pct_zone_{horizon}y"] == plab]
            if len(g) and g["fwd_3m_vol"].notna().any():
                xv = g[f"delta_avg_{horizon}y"].mean() * 100.0
                yv = g["fwd_3m_vol"].median() * 100.0
                pv.append((xv, yv, int(g["fwd_3m_vol"].notna().sum())))
        if pv:
            ax2.plot([p[0] for p in pv], [p[1] for p in pv], color="#111111", lw=1.5, marker="D",
                     markersize=5, markerfacecolor="white", markeredgewidth=1.2, zorder=5,
                     label="Median je Perzentil-Zone (P20/P50/P80/P90)")
        overall_med = d["fwd_3m_vol"].median() * 100.0
        ax2.axhline(overall_med, color=GREY, lw=1.0, ls=":", zorder=1)
        valid = d[["delta_avg_" + str(horizon) + "y", "fwd_3m_vol"]].dropna()
        rho = valid.iloc[:, 0].corr(valid.iloc[:, 1], method="spearman")
        ax2.set_xlim(xlim)
        ax2.set_ylabel("3M-Vola danach\n(annualisiert, %)")
        ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f} %"))
        ax2.set_title(f"Delta Average {horizon}J vs. realisierte 3M-Vola  ·  Spearman ρ = {rho:+.2f}",
                      loc="left", fontsize=10.5, fontweight="bold", color=NAVY)
        ax2.grid(axis="y", color="#E8E8E8", lw=0.6); ax2.set_axisbelow(True)
        ax2.spines[["top", "right"]].set_visible(False)
        ax2.tick_params(axis="x", labelbottom=False)
        ax2.legend(loc="upper right", frameon=False, fontsize=7.6)
        ax2.text(0.01, 0.03, f"n={len(valid)} · Mediane Vola gesamt {overall_med:.1f} %".replace(".", ","),
                 transform=ax2.transAxes, fontsize=7.6, color="#666666")

        # Row 3: Delta vs. forward 12M return
        ax3 = fig.add_subplot(gs[2, col])
        for i, zlab in enumerate(Z_LABELS):
            ax3.axvspan(bounds[i], bounds[i + 1], color=ZONE_BG[ZONE_COLORS[zlab]], alpha=0.55, lw=0)
        ret = d["fwd_12m_ret"] * 100.0
        ax3.axhline(0, color="#999999", lw=0.9)
        ax3.scatter(x, ret, c=colors, s=26, alpha=0.80, edgecolors="white", linewidths=0.4, zorder=3)
        rv = []
        for plab in P_LABELS:
            g = d[d[f"pct_zone_{horizon}y"] == plab]
            if len(g) and g["fwd_12m_ret"].notna().any():
                rv.append((g[f"delta_avg_{horizon}y"].mean() * 100.0, g["fwd_12m_ret"].mean() * 100.0))
        if rv:
            ax3.plot([p[0] for p in rv], [p[1] for p in rv], color="#111111", lw=1.5, marker="D",
                     markersize=5, markerfacecolor="white", markeredgewidth=1.2, zorder=5,
                     label="Mittelwert je Perzentil-Zone")
        r12 = d[["delta_avg_" + str(horizon) + "y", "fwd_12m_ret"]].dropna()
        rho12 = r12.iloc[:, 0].corr(r12.iloc[:, 1], method="spearman")
        ax3.set_xlim(xlim)
        ax3.set_xlabel(f"Delta Average {horizon}J (Prozentpunkte)")
        ax3.set_ylabel("12M-Rendite danach\n(Preisindex, %)")
        ax3.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f} %"))
        ax3.set_title(f"Delta Average {horizon}J vs. Rendite der nächsten 12 Monate  ·  Spearman ρ = {rho12:+.2f}",
                      loc="left", fontsize=10.5, fontweight="bold", color=NAVY)
        ax3.grid(axis="y", color="#E8E8E8", lw=0.6); ax3.set_axisbelow(True)
        ax3.spines[["top", "right"]].set_visible(False)
        ax3.legend(loc="lower right", frameon=False, fontsize=7.6)
        ax3.text(0.01, 0.03, f"n={len(r12)} · mittlere 12M-Rendite {r12.iloc[:, 1].mean() * 100:+.1f} %".replace(".", ","),
                 transform=ax3.transAxes, fontsize=7.6, color="#666666")

    fig.text(0.065, 0.012,
             "Monatlich; 12M-Rendite = Indexstand nach 12 Monatswerten vs. heute; 3J-Rendite = annualisierte CAGR nach 36 Monatswerten (Details im Excel); 3M-Vola aus Tagesrenditen der nächsten 63 Handelstage.\n"
             "In-sample-Zonengrenzen, überlappende Fenster, reine Deskription – SPX-Historie kurz (45 Monate, 3J nur 9 Beobachtungen) · keine Anlageberatung.",
             fontsize=7.8, color="#666666", linespacing=1.5)
    out = ROOT / f"healthy_zone_{horizon}y.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Wrote", out)


def main() -> None:
    histories = load_data()
    monthly_parts = []
    thresholds_rows = []
    stats_rows = []
    for index, df in histories.items():
        df = add_outcomes(df, index)
        out = df[["date", "close", "fwd_12m_ret", "fwd_3y_total", "fwd_3y_cagr", "fwd_3m_vol"]].copy()
        for hz in (5, 10):
            delta = df[f"delta_avg_{hz}y"]
            out[f"delta_avg_{hz}y"] = delta
            z, zz, pz, pct_rank, meta = zone_assign(delta)
            out[f"z_asym_{hz}y"] = z
            out[f"z_zone_{hz}y"] = zz
            out[f"pct_rank_{hz}y"] = pct_rank
            out[f"pct_zone_{hz}y"] = pz
            valid = delta.dropna()
            thr = {
                "index": index, "horizon_y": hz,
                "start_date": df.loc[valid.index[0], "date"], "end_date": df.loc[valid.index[-1], "date"],
                "n_obs": int(len(valid)),
                "mean_pp": float(valid.mean() * 100), "median_pp": float(valid.median() * 100),
                "std_pp": float(valid.std(ddof=1) * 100), "skew": float(stats.skew(valid)),
                "p10_pp": float(valid.quantile(0.10) * 100), "p20_pp": float(valid.quantile(0.20) * 100),
                "p50_pp": float(valid.quantile(0.50) * 100), "p80_pp": float(valid.quantile(0.80) * 100),
                "p90_pp": float(valid.quantile(0.90) * 100),
                "sd_neg_pp": meta["sd_neg"] * 100, "sd_pos_pp": meta["sd_pos"] * 100,
                "semi_neg_pp": meta["semi_neg"] * 100, "semi_pos_pp": meta["semi_pos"] * 100,
                "n_neg": int((valid < 0).sum()), "n_pos": int((valid > 0).sum()),
                "pct_neg": float((valid < 0).mean() * 100),
                "z_1_pp": meta["z_1"] * 100, "z_2_pp": meta["z_2"] * 100, "z_3_pp": meta["z_3"] * 100,
            }
            thresholds_rows.append(thr)
        out["index"] = index
        for hz in (5, 10):
            stats_rows += aggregate_stats(out, index, hz, "z", Z_LABELS)
            stats_rows += aggregate_stats(out, index, hz, "percentile", P_LABELS)
        monthly_parts.append(out)

    monthly = pd.concat(monthly_parts, ignore_index=True)
    thresholds = pd.DataFrame(thresholds_rows)
    stats_df = pd.DataFrame(stats_rows)
    monthly_cols = ["index", "date", "close", "delta_avg_5y", "z_asym_5y", "z_zone_5y", "pct_rank_5y", "pct_zone_5y",
                    "delta_avg_10y", "z_asym_10y", "z_zone_10y", "pct_rank_10y", "pct_zone_10y",
                    "fwd_12m_ret", "fwd_3y_total", "fwd_3y_cagr", "fwd_3m_vol"]
    monthly = monthly[monthly_cols]
    monthly.to_csv(ROOT / "healthy_zone_monthly.csv", index=False, encoding="utf-8-sig")
    stats_df.to_csv(ROOT / "healthy_zone_stats.csv", index=False, encoding="utf-8-sig")
    thresholds.to_csv(ROOT / "healthy_zone_thresholds.csv", index=False, encoding="utf-8-sig")

    # Excel
    with pd.ExcelWriter(ROOT / "healthy_zone_summary.xlsx", engine="openpyxl") as xw:
        stats_df.to_excel(xw, sheet_name="Zonen", index=False)
        thresholds.to_excel(xw, sheet_name="Schwellen", index=False)
        monthly.to_excel(xw, sheet_name="Monatswerte", index=False)
        method = pd.DataFrame([
            ("Delta Average", "Implizite CAGR minus eigener 12M-Durchschnitt (rollierend 12 Monate, min. 6 Werte). Dow: bestehende Historie; SPX: neu aus wavg minus 12M-Average nach Filter weight_coverage >= 60 %."),
            ("Asymmetrischer z-Score", "z = Delta / sd_neg für Delta < 0; z = Delta / sd_pos für Delta >= 0. sd_neg/sd_pos = Stichproben-Std. nur der negativen bzw. positiven Delta-Werte. 0 = eigene 12M-Average."),
            ("Z-Zonen", "Stress < -1σ; Warnung -1σ..0; Gesund 0..+1,5σ; Heiß +1,5σ..+2,3σ; Überhitzt >= +2,3σ. +1,5σ/+2,3σ entsprechen beim Dow-5J etwa P80/P90."),
            ("Perzentil-Zonen", "Je Index/Horizont empirisch: unter P20; P20-P50; P50-P80; P80-P90; über P90. Unabhängig von Verteilungsannahmen, aber in-sample."),
            ("12M-Rendite", "Preisindex: Monatsschluss nach 12 Monatswerten / aktueller Monatsschluss - 1."),
            ("3J-Rendite", "Preisindex: annualisierte CAGR nach 36 Monatswerten; fwd_3y_total = kumuliert."),
            ("3M-Vola", "Annualisierte Std. (×√252) der täglichen Log-Renditen der nächsten 63 Handelstage nach dem Monatsende."),
            ("Datenlücken", "Dow 209 Monate 2009-08..2026-12 (Delta 5J ab 2010-01, 204 Werte; 3J-Coverage endet 2023-12). SPX nach Coverage-Filter 45 Delta-Werte 2023-04..2026-12; 3J-Rendite nur 9 Beobachtungen; 12M 33; Vola ca. 42."),
            ("Grenzen", "In-sample-Schwellen, überlappende Fenster, nur Preisrenditen, keine Transaktionskosten; SPX-Stichprobe kurz und bullenmarktlästig; keine Anlageberatung."),
        ], columns=["Thema", "Definition / Annahme"])
        method.to_excel(xw, sheet_name="Methodik", index=False)
        wb = xw.book
        for ws in wb.worksheets:
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="1F3864")
                cell.alignment = Alignment(wrap_text=True, vertical="center")
            for col_cells in ws.columns:
                letter = col_cells[0].column_letter
                max_len = max((len(str(c.value)) if c.value is not None else 0) for c in col_cells[:100])
                ws.column_dimensions[letter].width = min(max(11, max_len + 2), 62)
            ws.row_dimensions[1].height = 28
        ws = wb["Zonen"]
        hdr = {c: str(ws.cell(row=1, column=c).value) for c in range(1, ws.max_column + 1)}
        pct_names = {"mean_12m_ret", "median_12m_ret", "hit_rate_12m", "mean_3y_cagr", "median_3y_cagr"}
        for col_idx, h in hdr.items():
            fmt = None
            if h in pct_names:
                fmt = "0.0%"
            elif h in ("mean_delta_pp", "median_delta_pp"):
                fmt = "+0.00"
            elif h in ("mean_3m_vol", "median_3m_vol"):
                fmt = "0.00"
            if fmt:
                for r in range(2, ws.max_row + 1):
                    ws.cell(row=r, column=col_idx).number_format = fmt
        ws = wb["Schwellen"]
        hdr = {c: str(ws.cell(row=1, column=c).value) for c in range(1, ws.max_column + 1)}
        for col_idx, h in hdr.items():
            if h.endswith("_pp") or h == "skew":
                for r in range(2, ws.max_row + 1):
                    ws.cell(row=r, column=col_idx).number_format = "+0.00" if not h.startswith(("n_", "pct")) else "0.00"
            if h in ("start_date", "end_date"):
                for r in range(2, ws.max_row + 1):
                    ws.cell(row=r, column=col_idx).number_format = "yyyy-mm-dd"
        ws = wb["Monatswerte"]
        hdr = {c: str(ws.cell(row=1, column=c).value) for c in range(1, ws.max_column + 1)}
        for col_idx, h in hdr.items():
            for r in range(2, ws.max_row + 1):
                cell = ws.cell(row=r, column=col_idx)
                if h == "date":
                    cell.number_format = "yyyy-mm-dd"
                elif h.startswith(("delta_", "z_asym_")):
                    cell.number_format = "0.0%"
                elif h.startswith("pct_rank_"):
                    cell.number_format = "0.0"
                elif h.startswith(("fwd_", "close")):
                    cell.number_format = "0.0%" if h.startswith("fwd_") else "#,##0.0"
        ws = wb["Methodik"]
        for r in range(2, ws.max_row + 1):
            ws.cell(row=r, column=2).alignment = Alignment(wrap_text=True, vertical="top")

    print("Wrote CSVs + XLSX")
    for hz in (5, 10):
        make_chart(monthly, thresholds, hz)

    # Kompakte Konsolen-Zusammenfassung
    for hz in (5, 10):
        print(f"\n===== HORIZON {hz}J =====")
        t = thresholds[thresholds["horizon_y"] == hz]
        print(t[["index", "n_obs", "mean_pp", "median_pp", "std_pp", "skew", "sd_neg_pp", "sd_pos_pp",
                 "z_1_pp", "z_2_pp", "z_3_pp", "p20_pp", "p50_pp", "p80_pp", "p90_pp"]].round(2).to_string(index=False))
        s = stats_df[(stats_df["horizon_y"] == hz) & (stats_df["scheme"] == "z_asym")]
        print(s[["index", "zone", "n", "mean_delta_pp", "mean_12m_ret", "mean_3y_cagr", "n_3y", "mean_3m_vol", "median_3m_vol"]].round(3).to_string(index=False))
        p = stats_df[(stats_df["horizon_y"] == hz) & (stats_df["scheme"] == "percentile")]
        print(p[["index", "zone", "n", "mean_delta_pp", "mean_12m_ret", "mean_3y_cagr", "n_3y", "mean_3m_vol", "median_3m_vol"]].round(3).to_string(index=False))
    # Aktueller Stand
    cur = []
    for index in ("DJIA", "SPX"):
        last = monthly[monthly["index"] == index].iloc[-1]
        for hz in (5, 10):
            cur.append({
                "index": index, "horizon": hz, "date": last["date"],
                "delta_pp": last[f"delta_avg_{hz}y"] * 100,
                "z_asym": last[f"z_asym_{hz}y"], "z_zone": last[f"z_zone_{hz}y"],
                "pct_rank": last[f"pct_rank_{hz}y"], "pct_zone": last[f"pct_zone_{hz}y"],
            })
    print("\nAKTUELL:")
    print(pd.DataFrame(cur).round(2).to_string(index=False))
    pd.DataFrame(cur).to_csv(ROOT / "healthy_zone_current.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
