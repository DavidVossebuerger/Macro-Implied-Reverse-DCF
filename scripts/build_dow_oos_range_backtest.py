#!/usr/bin/env python3
"""OOS-Backtest: Makro-HMM (walk-forward) -> Sharpe-CI x erwartete Vola + rf
-> erwartete Rendite-Range fuer 3M/6M, Vergleich mit realisierter Rendite.

Kein Lookahead:
- Makro-Features um 1 Monat verzögert.
- HMM jaehrlich nur mit Daten bis Vorjahresende neu gefittet, Zustand via
  Forward-Filter (nur bis t bekannte Daten), danach 3M-trailing geglaettet.
- Sharpe-CI, erwartete Vola und rf nur aus Beobachtungen, deren Forward-Fenster
  (d0 + Horizont) vollstaendig vor dem Prognosemonat liegt.
- Vola je Regime aus realisierter Vergangenheitsvola desselben kausalen Regimes,
  gedaempft zum gepoolten Vol (VOL_SHRINK).
- Nicht-ueberlappende Prognosefenster.
"""
from __future__ import annotations

from pathlib import Path
from math import sqrt

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.stats import t as tdist
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/dow_family"
FRED_DIR = ROOT / "data/macro/fred_long"
MKT = ROOT / "data/dow_family/market"
OUT_SIGNAL = RES / "oos_hmm_macro_monthly.csv"
OUT_BT = RES / "oos_return_range_backtest.csv"
OUT_SUM = RES / "oos_return_range_summary.csv"

INDICES = {
    "DJIA": ("djia", "DJI.csv", "2009-08-31"),
    "DJTA": ("djta", "DJT.csv", "2014-10-31"),
    "DJUA": ("djua", "DJU.csv", "2014-10-31"),
    "DJCA": ("djca", "DJA.csv", "2014-10-31"),
}
FRED_COLS = ["CPIAUCSL", "CPILFESL", "GDPC1", "INDPRO", "UNRATE", "FEDFUNDS", "DGS10"]
FEATS = ["cpi_yoy", "core_cpi_yoy", "gdp_yoy", "indpro_yoy", "unemp", "unemp_chg12",
         "fed_funds", "term_spread"]
B = 2000
SEED = 42
# Daempfung der Regime-Vol-Abweichung vom gepoolten Vol (0 = gepoolt, 1 = volles Regime).
VOL_SHRINK = 0.6
LABELS = ["Inflationsboom", "Rezession", "Lockerung/Erholung", "Normalisierung/Expansion"]


def load_fred_monthly() -> pd.DataFrame:
    out = {}
    for c in FRED_COLS:
        d = pd.read_csv(FRED_DIR / f"{c}.csv")
        d.columns = ["date", c]
        d["date"] = pd.to_datetime(d["date"])
        d[c] = pd.to_numeric(d[c], errors="coerce")
        s = d.set_index("date")[c].resample("ME").last().ffill()
        out[c] = s
    m = pd.DataFrame(out).loc["1960-01-31":]
    f = pd.DataFrame(index=m.index)
    f["cpi_yoy"] = m["CPIAUCSL"].pct_change(12) * 100
    f["core_cpi_yoy"] = m["CPILFESL"].pct_change(12) * 100
    f["gdp_yoy"] = m["GDPC1"].pct_change(12) * 100
    f["indpro_yoy"] = m["INDPRO"].pct_change(12) * 100
    f["unemp"] = m["UNRATE"]
    f["unemp_chg12"] = m["UNRATE"].diff(12)
    f["fed_funds"] = m["FEDFUNDS"]
    f["term_spread"] = m["DGS10"] - m["FEDFUNDS"]
    f = f.loc["1970-01-31":]
    # Publikations-/Informationslag: Signal im Monat t nutzt Daten bis t-1
    f = f.shift(1)
    return f.dropna()


def label_states_from_scaler(model: GaussianHMM, scaler: StandardScaler) -> dict[int, str]:
    means = pd.DataFrame(scaler.inverse_transform(model.means_), columns=FEATS)
    labels = {}
    infl = means["cpi_yoy"].idxmax()
    labels[infl] = "Inflationsboom"
    rest = [s for s in means.index if s != infl]
    rec = means.loc[rest, "gdp_yoy"].idxmin()
    labels[rec] = "Rezession"
    rest = [s for s in rest if s != rec]
    recov = means.loc[rest, "fed_funds"].idxmin()
    labels[recov] = "Lockerung/Erholung"
    for s in rest:
        if s not in labels:
            labels[s] = "Normalisierung/Expansion"
    return labels


def filtered_probs(model: GaussianHMM, X: np.ndarray) -> np.ndarray:
    """Kausaler Forward-Filter (keine Zukunft innerhalb des Jahres)."""
    logB = model._compute_log_likelihood(X)
    T, K = logB.shape
    alpha = model.startprob_.copy() * np.exp(logB[0] - logB[0].max())
    alpha = alpha / alpha.sum()
    out = np.zeros((T, K))
    out[0] = alpha
    for t in range(1, T):
        a = (out[t - 1] @ model.transmat_) * np.exp(logB[t] - logB[t].max())
        out[t] = a / a.sum()
    return out


def label_probs(P: np.ndarray, lab: dict[int, str]) -> pd.DataFrame:
    out = pd.DataFrame(0.0, index=range(len(P)), columns=LABELS)
    for j, lname in lab.items():
        out[lname] = out[lname] + P[:, j]
    return out


def fit_hmm(f_train: pd.DataFrame):
    scaler = StandardScaler().fit(f_train.values)
    X = scaler.transform(f_train.values)
    best = None
    for seed in range(10):
        h = GaussianHMM(n_components=4, covariance_type="full", n_iter=300,
                        random_state=seed, tol=1e-3)
        try:
            h.fit(X)
        except Exception:
            continue
        ll = h.score(X)
        if best is None or ll > best[0]:
            best = (ll, h)
    if best is None:
        raise RuntimeError("HMM fit failed")
    h = best[1]
    return h, scaler, label_states_from_scaler(h, scaler)


def realize_sharpe(px: pd.Series, rf: pd.Series, d0: pd.Timestamp, months: int):
    end = d0 + pd.DateOffset(months=months)
    if px.index[-1] < end:
        return np.nan, np.nan, np.nan
    i0 = px.index[px.index >= d0]
    if not len(i0):
        return np.nan, np.nan, np.nan
    start_price = px.loc[i0[0]]
    sub_px = px[(px.index > d0) & (px.index <= end)]
    if len(sub_px) < 10:
        return np.nan, np.nan, np.nan
    r = np.log(sub_px / sub_px.shift(1)).dropna()
    # erste Rendite ab d0
    first = np.log(px.loc[sub_px.index[0]] / start_price)
    rr = np.concatenate([[first], r.values[1:]]) if len(r) else np.array([first])
    # Ersetze durch saubere Tagesrenditen auf Kalender
    daily = px.pct_change().loc[(px.index > d0) & (px.index <= end)].dropna()
    rfd = rf.reindex(daily.index).ffill().fillna(0).to_numpy() / 100 / 252
    ret = sub_px.iloc[-1] / start_price - 1.0
    vol = float(daily.std(ddof=1) * sqrt(252))
    sh = float((daily.mean() - rfd.mean()) / daily.std(ddof=1) * sqrt(252)) if daily.std(ddof=1) > 0 else np.nan
    return ret, vol if np.isfinite(sh) else np.nan, sh


def t_ci(x: np.ndarray):
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 4:
        return np.nan, np.nan, n
    mean = float(np.mean(x))
    se = float(np.std(x, ddof=1) / sqrt(n))
    q = float(tdist.ppf(0.975, n - 1))
    return mean - q * se, mean + q * se, n


def nonoverlap_flags(dates: pd.Series, months: int, start: pd.Timestamp) -> np.ndarray:
    keep = np.zeros(len(dates), dtype=bool)
    nxt = start
    for i, dt in enumerate(dates):
        if dt >= nxt:
            keep[i] = True
            nxt = dt + pd.DateOffset(months=months)
    return keep


def main() -> None:
    f = load_fred_monthly()
    print(f"Makro-Features: {len(f)} Monate {f.index[0]:%Y-%m}..{f.index[-1]:%Y-%m}")

    # Initiales Training 1970-01..2008-12, danach jaehrlich expanding
    init_end = pd.Timestamp("2008-12-31")
    h0, sc0, lab0 = fit_hmm(f.loc[:init_end])
    all_probs = []
    # Trainingszeitraum (nur fuer Sharpe-/Vola-Historie)
    Xtr = sc0.transform(f.loc[:init_end].values)
    Ptr = label_probs(filtered_probs(h0, Xtr), lab0)
    Ptr.index = f.loc[:init_end].index
    all_probs.append(Ptr)
    for year in range(2009, f.index[-1].year + 1):
        train = f.loc[:f"{year-1}-12-31"]
        h, sc, lab = fit_hmm(train)
        yr = f.loc[f"{year}-01-01":f"{year}-12-31"]
        if yr.empty:
            continue
        P = label_probs(filtered_probs(h, sc.transform(yr.values)), lab)
        P.index = yr.index
        all_probs.append(P)
    prob = pd.concat(all_probs).sort_index()
    smooth_prob = prob.rolling(3, min_periods=1).mean()
    reg = prob.idxmax(axis=1)
    reg_s = smooth_prob.idxmax(axis=1)
    signal = pd.DataFrame({"regime_raw": reg, "regime_smoothed": reg_s})
    for c in LABELS:
        signal[f"p_{c}"] = smooth_prob[c]
    signal.index.name = "date"
    signal.to_csv(OUT_SIGNAL, index=True, encoding="utf-8-sig", float_format="%.6f")
    print("HMM-Zuordnung (OOS ab 2009) fertig; Wechsel geglaettet:",
          int((reg_s != reg_s.shift()).sum()))
    print(reg_s[reg_s.index >= "2009-01-01"].value_counts().to_dict())

    irx = pd.read_csv(MKT / "IRX.csv", parse_dates=["Date"]).set_index("Date")["Close"].sort_index()
    all_rows, summary = [], []
    for key, (hist, fname, start_str) in INDICES.items():
        px = pd.read_csv(MKT / fname, parse_dates=["Date"]).set_index("Date")["Close"].sort_index()
        daily = px.pct_change().dropna().to_frame("ret")
        daily["date"] = daily.index

        # Monatliche Preis- und Forward-Daten ab 1992
        mpx = px.resample("ME").last().ffill()
        months = mpx.index
        rows = []
        for dt in months:
            d0 = px.index[px.index >= dt]
            if not len(d0):
                continue
            d0 = d0[0]
            for m in (3, 6):
                ret, vol, sh = realize_sharpe(px, irx, d0, m)
                rows.append({"date": dt, "fwd_months": m, "d0": d0,
                             "end": d0 + pd.DateOffset(months=m),
                             "ret": ret, "vol": vol, "sharpe": sh})
        rdf = pd.DataFrame(rows)
        rdf["regime"] = rdf["date"].map(reg_s)
        rdf["rf"] = irx.reindex(rdf["date"]).ffill().to_numpy()
        # rf zu Monatsende: letzter verfuegbarer Wert <= Monatsende
        rdf["rf"] = [irx.loc[:d].iloc[-1] if (irx.index <= d).any() else np.nan for d in rdf["date"]]

        bt_rows = []
        for m in (3, 6):
            sub = rdf[(rdf.fwd_months == m) & rdf.date.ge(start_str)].dropna(subset=["ret"]).copy()
            sub = sub.sort_values("date").reset_index(drop=True)
            keep = nonoverlap_flags(sub["date"], m, pd.Timestamp(start_str))
            sub = sub[keep].reset_index(drop=True)
            for _, r in sub.iterrows():
                t = r["date"]
                # Kein Lookahead: Outcome-Fenster muss vollstaendig vor t liegen.
                hist_rows = rdf[(rdf.fwd_months == m) & (rdf.end <= t)].dropna(
                    subset=["sharpe", "ret", "vol"])
                # Nicht-ueberlappend in der Trainingshistorie
                if len(hist_rows) > 1:
                    hk = nonoverlap_flags(hist_rows["date"].reset_index(drop=True), m,
                                          hist_rows["date"].min())
                    hist_rows = hist_rows.reset_index(drop=True)[hk]
                # Aktuelle weiche Zustandsgewichte (3M-geglaettete Posterior-Wahrscheinlichkeiten)
                p_now = smooth_prob.loc[:t].iloc[-1].reindex(LABELS).fillna(0.0)
                p_now = p_now / p_now.sum() if p_now.sum() > 0 else pd.Series(1 / len(LABELS), index=LABELS)
                vol_all = float(hist_rows["vol"].mean()) if len(hist_rows) else np.nan
                lo_mix = hi_mix = vol_mix = 0.0
                valid = True
                fallback_w = 0.0
                nci_min = 999
                for lab in LABELS:
                    w = float(p_now[lab])
                    if w <= 0:
                        continue
                    same = hist_rows[hist_rows.regime == lab]
                    if len(same) >= 4:
                        lo_k, hi_k, n_k = t_ci(same["sharpe"].to_numpy())
                        # Regime-Vol, gedaempft zum gepoolten Vol (weniger Extremreaktion).
                        vol_reg = float(same["vol"].mean())
                        vol_k = vol_all + VOL_SHRINK * (vol_reg - vol_all)
                    else:
                        lo_k, hi_k, n_k = t_ci(hist_rows["sharpe"].to_numpy())
                        vol_k = vol_all
                        fallback_w += w
                    if not (np.isfinite(lo_k) and np.isfinite(hi_k) and np.isfinite(vol_k)):
                        valid = False
                        break
                    lo_mix += w * lo_k
                    hi_mix += w * hi_k
                    vol_mix += w * vol_k
                    nci_min = min(nci_min, n_k)
                if not valid:
                    continue
                rf_p = ((1.0 + r["rf"] / 100.0) ** (m / 12.0) - 1.0)
                rl = rf_p + lo_mix * vol_mix * (m / 12.0)
                rh = rf_p + hi_mix * vol_mix * (m / 12.0)
                mid = (rl + rh) / 2
                bt_rows.append({
                    "index": key, "fwd_months": m, "date": t, "regime": r["regime"],
                    "ci_source": "soft_mix", "fallback_weight": fallback_w,
                    "n_ci_min": nci_min, "rf_ann_pct": r["rf"], "vol_hat_pct": vol_mix * 100,
                    "sharpe_lo": lo_mix, "sharpe_hi": hi_mix,
                    "range_low_pct": rl * 100, "range_high_pct": rh * 100,
                    "range_width_pp": (rh - rl) * 100,
                    "realized_ret_pct": r["ret"] * 100, "realized_vol_pct": r["vol"] * 100,
                    "inside": bool(rl <= r["ret"] <= rh),
                    "error_mid_pp": (r["ret"] - mid) * 100,
                    "vol_error_pp": (r["vol"] - vol_mix) * 100,
                    "vol_ratio": r["vol"] / vol_mix if vol_mix > 0 else np.nan,
                    "p_inflation": p_now["Inflationsboom"], "p_recession": p_now["Rezession"],
                    "p_easing": p_now["Lockerung/Erholung"], "p_expansion": p_now["Normalisierung/Expansion"],
                })
        bt = pd.DataFrame(bt_rows)
        all_rows.append(bt)
        for m in (3, 6):
            x = bt[bt.fwd_months == m]
            if x.empty:
                continue
            srt = x.sort_values("date")
            summary.append({
                "index": key, "fwd_months": m, "n": len(x),
                "coverage_pct": x["inside"].mean() * 100,
                "avg_width_pp": x["range_width_pp"].mean(),
                "median_width_pp": x["range_width_pp"].median(),
                "rmse_mid_pct": np.sqrt((x["error_mid_pp"] ** 2).mean()),
                "bias_mid_pct": x["error_mid_pp"].mean(),
                "vol_bias_pp": x["vol_error_pp"].mean(),
                "vol_mae_pp": x["vol_error_pp"].abs().mean(),
                "vol_ratio_mean": x["vol_ratio"].mean(),
                "vol_ratio_std": x["vol_ratio"].std(ddof=1),
                "vol_under_pct": (x["vol_ratio"] > 1).mean() * 100,
                "vol_corr_err_hat": x["vol_error_pp"].corr(x["vol_hat_pct"]),
                "vol_corr_err_time": np.corrcoef(srt["vol_error_pp"].to_numpy(), np.arange(len(srt)))[0, 1],
                "fallback_weight_mean_pct": x["fallback_weight"].mean() * 100,
            })
    BT = pd.concat(all_rows, ignore_index=True)
    BT.to_csv(OUT_BT, index=False, encoding="utf-8-sig", float_format="%.6f")
    SUM = pd.DataFrame(summary)
    SUM.to_csv(OUT_SUM, index=False, encoding="utf-8-sig", float_format="%.6f")
    print("\nOOS-Range-Backtest (nicht-ueberlappend):")
    print(SUM.round(1).to_string(index=False))
    print("Wrote:", OUT_BT, OUT_SUM)


if __name__ == "__main__":
    main()
