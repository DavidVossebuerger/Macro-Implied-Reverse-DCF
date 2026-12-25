# Macro-Implied Reverse DCF

**Implied growth hurdles of the US and global equity market: S&P 500, Dow Jones family, Russell 2000, MSCI World, macro bridges and asymmetric growth regimes**

Data status: **25 December 2026** · Documentation status: **25 December 2026**

> ## IMPORTANT DISCLAIMER - READ BEFORE USING ANYTHING IN THIS REPOSITORY
>
> **This repository is a research and documentation project. It is NOT investment advice, NOT a recommendation, NOT an offer, and NOT a solicitation to buy or sell any security, index, fund, derivative or financial product. It is NOT suitable as the sole basis for any investment, trading, tax, legal or accounting decision.**
>
> - All "implied growth rates", "deltas", "ranges", "z-scores", "regimes" and "probabilities" are **model outputs**. They are not forecasts, price targets or promises. They depend on assumptions that may be wrong.
> - The models use **historical data, proxies, estimates and incomplete or delayed data**. Data may contain errors, gaps, look-ahead bias, survivorship bias, stale prices, currency effects, wrong classifications and data-vintage differences. Some inputs (WACC, beta, terminal growth, target margins, macro mappings) are approximations or fixed assumptions, not point-in-time facts.
> - **Past performance and historical relationships do not predict future results.** The statistical evidence in this repository is descriptive and mostly weak. Many tests are nominal and do not survive multiple-testing correction. Out-of-sample coverage of the return range is only about 19-44 %, so the range is not a calibrated forecast interval.
> - **No guarantee of accuracy, completeness, timeliness or fitness for any purpose is given.** The authors are not liable for any direct, indirect, incidental, special, consequential or punitive loss or damage arising from the use of, reliance on, or inability to use, any content, data, code or result in this repository.
> - **You use everything in this repository entirely at your own risk and at your own responsibility.** Verify all data and results independently. Consult a qualified, licensed professional before making any financial decision.
> - Third-party data (SEC, BEA, FRED, World Bank, IMF/IFS, Yahoo Finance, iShares, S&P, Dow Jones, TradingView, Perplexity and others) are subject to their own terms and licences. Redistribution may be restricted. Some raw data are therefore kept local and are not included in this repository.
> - This project is not affiliated with, endorsed by, or sponsored by any index provider, data provider or financial institution. All trademarks belong to their owners.
> - **Nothing in this repository is a statement about future market returns, and nothing in it should be read as a promise or expectation of profit.**

---

## 1. What this project is

This repository contains a reproducible Python research pipeline that estimates what nominal growth rate the equity market is pricing in ("reverse DCF" / implied growth hurdle), and compares that hurdle with a real-economy macro bridge and with historical outcomes.

The pipeline covers:

1. **S&P 500 Hybrid Reverse DCF** (503 stocks, 100 % index weight).
2. **Dow Jones family, point-in-time** (DJIA, DJTA, DJUA, DJCA) with historical index membership and SEC EDGAR fundamentals.
3. **MSCI World** with revenue geography, business mix and macro exposure.
4. **Russell 2000** with a multi-factor macro delta and a consumer revenue-beta model.
5. **Macro regimes, a 4-state macro HMM and an out-of-sample return-range backtest** for the Dow family.
6. Many sensitivity variants (terminal growth, ROIC terminal value, SBC paths, time-varying risk-free rate, AI-fallback classifications, restricted samples).

All results are stored under `results/`. Code is under `scripts/`. This README is the **single final documentation file**; earlier per-module Markdown reports remain in the Git history.

A companion **final paper** (English, LaTeX + PDF) is in [`paper/Final_Paper.pdf`](paper/Final_Paper.pdf).

---

## 2. What the framework CAN do

- **Back out market-implied growth hurdles** from current prices and fundamentals using transparent, explicit DCF equations (FCFF/EV, target-margin FCFF/EV, FCFE/Ke, shareholder-yield/DDM).
- **Compare those hurdles with a macro-consistent growth bridge** (consumption, industrial production/investment, country/industry growth, AI/productivity scenarios).
- **Aggregate to index level** with market-cap weights and show which sectors and companies drive the gap.
- **Measure dispersion, concentration and sensitivity** to key assumptions (ERP, risk-free rate, beta, terminal growth, ROIC, target margin, SBC).
- **Reconstruct point-in-time index history** for the Dow family from historical membership and EDGAR filings, reducing survivorship bias for that sample.
- **Compute asymmetric z-scores and percentile zones** of the delta versus its own 12-month average, so different markets and horizons can be compared on a scale-free basis.
- **Run honest out-of-sample tests** with walk-forward refits and causal filters, and report where signals fail.
- **Document data gaps and assumptions** (coverage, fallback rules, missing titles, proxy choices).
- **Produce reproducible artifacts**: CSV, XLSX, JSON, PNG and a final LaTeX/PDF paper.

## 3. What the framework CANNOT do

- **It cannot predict future returns.** The implied growth hurdle is a valuation decomposition, not a forecast. The project explicitly tests predictive power and finds it weak or absent for returns.
- **It cannot give calibrated return ranges from Sharpe confidence intervals.** The Sharpe-CI range measures uncertainty of the *expected* Sharpe/return, not the dispersion of a single realized return. Out-of-sample coverage is only ~19-44 %; realized return volatility and dividends are missing.
- **It cannot remove all bias.** Survivorship bias remains in S&P 500, MSCI World and Russell 2000 histories. Data vintages, restatements, look-ahead in fundamentals, fixed WACC/beta and static model parameters remain limitations.
- **It cannot resolve macro causality.** Macro betas are historical associations with low R-squared, not causal effects. AI classifications and macro mappings are model estimates.
- **It cannot provide total-return Sharpe ratios** for the Dow price indices (dividends are excluded).
- **It cannot cover all titles.** Some data are missing (e.g., early EDGAR gaps, a few Dow-family titles without price or debt data, some Russell/MSCI fallback classifications).
- **It cannot replace professional advice, independent verification or risk management.**

---

## 4. Key results (summary)

All figures are model outputs, not forecasts. Percentages are annualized nominal growth rates or percentage points (pp) of delta. "Delta" = implied growth minus macro/proxy growth (or minus 12M average for the z-score delta). Data status 25.12.2026; index snapshots 18-23.12.2026.

### 4.1 S&P 500 Hybrid Reverse DCF

| Metric | 5Y | 10Y |
|---|---:|---:|
| Hybrid index (market-cap weighted, sector TG) | **32.60 %** | **17.56 %** |
| Median single-stock implied | 13.27 % | 8.43 % |
| Extended FCFE/Ke aggregate (423 stocks, 90.15 %) | 19.37 % | 11.79 % |
| Macro bridge (basis) | 8.30 % | 6.32 % |
| Gap hybrid vs. macro bridge | +24.30 pp | +11.24 pp |
| Sensitivity with fixed TG 2.5 % | 32.41 % | 17.46 % |

- Default terminal growth is GICS Level-2 sector TG per stock (25 groups, 1.5-3.0 %, weighted 2.54 %); fixed 2.5 % is a sensitivity.
- **4-stage TG with AI scenarios and Key-Value-Driver terminal value (25.12.2026):** Bear/Base/Bull implied **23.29 / 23.19 / 23.02 % (5Y)** and **14.46 / 14.41 / 14.33 % (10Y)**; base delta to Hybrid -9.41 / -3.15 pp; macro gap +14.9 / +8.1 pp. Final weighted TG 3.37 / 3.45 / 3.57 %, weighted ROIC_TV 14.2 %. This variant uses a strict KVD terminal value, J-curve FCF drag and AI scenario deltas; it is a sensitivity, not a new baseline.
- **SBC sensitivity (T21):** Removing TTM SBC raises the 5Y/10Y index hurdle to 48.48 / 23.31 % (342 adjusted titles, 72.66 % weight). Path variants: SBC constant % revenue 48.70 / 23.41 %; fading to sector median 35.42 / 18.90 %; constant USD 33.53 / 17.97 %. Direction (SBC raises the hurdle) is robust; magnitude depends heavily on the path assumption.
- **Concentration:** Top-10 titles hold 36.68 % of weight but contribute 53.11 % of the weighted 5Y delta.

### 4.1.1 S&P 500 equal-weight delta analysis and backtest

`scripts/build_sp500_ew_delta.py` recomputes the hybrid reverse-DCF history on the **company level** (same models, sector TG, 45-day reporting lag) and aggregates **equal weight** (1/N per solved stock) instead of market-cap weight. Sample: 2022-11 to 2026-12, 50 months (weight coverage 84.7-100 %, 464-503 solved titles); Delta-Average valid from 2023-04 (45 months). Results are in `results/sp500/ew_delta/`.

| Metric (2026-12-18) | 5Y | 10Y |
|---|---:|---:|
| EW mean implied growth | **18.12 %** | **10.09 %** |
| EW median implied growth | 13.30 % | 8.43 % |
| Cross-sectional std (EW) | 30.79 pp | 14.89 pp |
| EW IQR | 30.48 pp | 16.82 pp |
| Consumer benchmark | 6.30 % | 4.32 % |
| Delta level (EW mean - benchmark) | **+11.82 pp** | **+5.77 pp** |
| Delta-Average (vs. own 12M mean) | -1.24 pp | -0.61 pp |
| Asymmetric z-score / zone | -3.03 / Stress | -3.16 / Stress |
| Share of titles above benchmark | 61.4 % | 62.0 % |
| Cap-weighted mean (comparison) | 32.59 % | 17.56 % |

- **EW vs. cap-weighted:** the EW mean is 14.47 pp (5Y) / 7.47 pp (10Y) lower than the cap-weighted hybrid index. Mega-cap growth stocks drive the cap-weighted hurdle; the typical stock prices in much less growth. Average cross-sectional std over the sample is 32.1 pp (5Y) / 15.3 pp (10Y).
- **Delta-Average thresholds (EW):** 5Y mean +0.63 pp, median +0.42 pp, std 0.99 pp (sd_neg 0.41, sd_pos 0.85); 10Y mean +0.33 pp, std 0.49 pp (sd_neg 0.19, sd_pos 0.41). Only 45 monthly observations; the negative tail is thin (11 negative 5Y values), so the current Stress z-score of -3.03 is mechanically large.
- **Significance (Spearman, EW index forward outcomes):** Delta-Average 5Y vs. next 3M return is negative: rho = -0.585 (p < 0.001, n = 42 overlapping); non-overlapping 3M rho = -0.569 (p = 0.034, n = 14); 10Y -0.558 / -0.574 (p = 0.032). 6M: -0.508 (p = 0.001); 12M return -0.551 (p = 0.001, n = 33) and 12M Sharpe -0.604 (p < 0.001), both overlapping only (n = 3 non-overlapping 12M windows). Unlike the Dow family, next 3M volatility is not negatively related (rho = +0.095, p = 0.54). The sample is short and dominated by the 2023-2026 bull market; all p-values are nominal.
- **Signal backtest (non-overlapping 3M windows, long EW or cash, n = 14):** always long EW: mean +4.90 % per 3M (annualized Sharpe 1.77); after z >= 1.5 (Hot+): +1.10 % (n = 4, Sharpe -0.09); after Delta-Average > 0: +3.50 % (n = 10); after Delta-Average <= 0: +8.41 % (n = 4); after z < -1 (Stress): +9.86 % (n = 2). In this sample high delta preceded weaker returns, but the cells are very small and one-directional (no short leg).
- **OOS return-range backtest** (same causal HMM and Sharpe-CI range as the Dow family): SPX equal weight 3M coverage 73.3 % (n = 15, avg width 15.6 pp, 59 % fallback weight) and 6M coverage 100 % (n = 5, width 26.1 pp); cap-weighted SPX reference 2010-2026: 3M 31.3 % (n = 67), 6M 48.5 % (n = 33). The EW range is wide and the EW sample is too small to calibrate it; it is not a prediction interval.
- EW history uses current S&P 500 membership, fixed shares/WACC/beta/TG per title, and the equal-weight price index is built from current constituents' adjusted closes (daily rebalanced). Survivorship and data-vintage bias remain.

### 4.2 Dow Jones family (point-in-time)

True historical index members reconstructed from the changes CSV, fundamentals from SEC EDGAR, robust net debt and historical share counts. DJIA: 209 months (2009-08 to 2026-12). DJTA, DJUA, DJCA: 147 months each (2014-10 to 2026-12).

| Index | Months | Avg. solved | Avg. weight coverage | Current delta 5Y | z_asym 5Y | Zone 5Y |
|---|---:|---:|---:|---:|---:|---|
| DJIA | 209 | 27.9 / 30 | 97.3 % | -2.23 pp | -1.49 | Stress |
| DJTA | 147 | 19.0 / 20 | 99.97 % | -1.81 pp | -1.21 | Stress |
| DJUA | 147 | 14.2 / 15 | 98.9 % | -0.39 pp | -0.19 | Warning |
| DJCA | 147 | 62.2 / 65 | 99.6 % | -1.91 pp | -1.43 | Stress |

**Statistical findings (Spearman; overlapping unless stated):**

- Delta Average vs. **next 3M volatility** is robustly negative. Pooled 5Y rho = -0.35 (p < 1e-10); non-overlapping pool DJIA+DJTA+DJUA rho = -0.35 (p = 5.3e-6). High delta often occurs in calm bull phases; negative delta follows stress.
- Delta Average vs. **next 12M return** is only weakly positive for DJIA (+0.183, p = 0.011) and DJCA (+0.213, p = 0.015); DJTA/DJUA are insignificant; pool without DJCA +0.050 (p = 0.29). Non-overlapping 12M results are not significant.
- **12M Sharpe** (price return minus 3M T-bill over annualized daily volatility): overlapping DJIA +0.218 (p = 0.003), DJCA +0.228 (p = 0.009); pool DJIA+DJTA+DJUA +0.076 (p = 0.11); non-overlapping pool +0.327 (p = 0.045) and 10Y +0.349 (p = 0.032), driven by DJIA. These nominal effects do not survive multiple-testing correction. Indices exclude dividends.
- The identity `R = rf + Sharpe x Vola` holds exactly. The earlier apparent "overestimation" was the covariance term (+1.3 to +4.6 pp per zone). Correctly decomposed, 12M returns across zones are flat (8.4-10.4 % pooled 5Y); high-z vs. rest +0.69 pp with bootstrap CI -2.70 to +5.40 (not significant).

### 4.3 Macro regimes, HMM and OOS range backtest

- **Expert macro regimes** (purely date-based policy/inflation windows, no price or volatility data, following the MC-Regime taxonomy): INFLATION_SHOCK clearly negative (DJIA 3M -0.45; DJUA -1.20; DJCA -0.59; DJTA -0.33), DISINFLATION currently positive (3M DJIA 1.19, DJCA 0.92, DJTA 0.45, DJUA 0.26). Samples are short (3-22 independent observations per regime).
- **4-state macro HMM (causal, used in the OOS test)** on US macro data only (CPI, core CPI, GDP, industrial production, unemployment, 12M unemployment change, Fed Funds, term spread), 1970-2026, initial 1970-2008, then yearly expanding refit, causal forward filter, 1-month feature lag, trailing 3-month smoothing, soft posterior probabilities. States are named by macro means: Inflation boom, Recession, Easing/recovery, Normalization/expansion. Labels are unstable (e.g., 2009-2012 classified as "Recession"); results are descriptive. This HMM is computed inside `scripts/build_dow_oos_range_backtest.py` (`results/dow_family/oos_hmm_macro_monthly.csv`).
- **Separate descriptive HMM variant** (`scripts/build_dow_hmm_macro.py`, `results/dow_family/hmm_macro_monthly.csv`): 2004-2026, features without lag, 3-month **centered** smoothing. It is used only for the descriptive regime tables (`hmm_macro_state_summary.csv`, `hmm_macro_sharpe_stats.csv`), is not causal, and is not used in the OOS backtest.
- **OOS return-range backtest** (`scripts/build_dow_oos_range_backtest.py`): range low = rf + Sharpe-CI lower x expected volatility x horizon; range high = rf + Sharpe-CI upper x expected volatility x horizon. Volatility and rf are the same for both bounds. Volatility is regime-specific from past realized volatility of the same causal regime, shrunk 0.6 toward the pooled volatility. Training outcomes require the forward window to be fully completed before the forecast month (no lookahead).

**Coverage of the realized return inside the range (non-overlapping 3M/6M windows):**

| Index | 3M inside | 6M inside | Avg. width 3M / 6M | Realized std 3M / 6M |
|---|---:|---:|---:|---:|
| DJIA | 37.7 % | 44.1 % | 4.6 / 8.2 pp | 5.2 / 6.7 pp |
| DJTA | 18.8 % | 37.5 % | 6.4 / 9.9 pp | 9.9 / 14.1 pp |
| DJUA | 35.4 % | 41.7 % | 5.2 / 9.2 pp | 5.8 / 7.5 pp |
| DJCA | 27.1 % | 20.8 % | 4.6 / 6.4 pp | 6.2 / 8.5 pp |

The range is too narrow relative to realized single-period dispersion (32-50 % of observations fall below the lower bound, 21-33 % above the upper bound). It is a confidence span for expected Sharpe, not a prediction interval.

### 4.4 MSCI World

| Metric | 5Y | 10Y |
|---|---:|---:|
| Weighted implied | **28.02 %** | **14.97 %** |
| Geo forecast (TradingView business mix) | 7.60 % | 7.05 % |
| Geo delta (weighted) | **+20.42 pp** | **+7.92 pp** |
| Cross-sectional std (weighted) | 39.82 pp | 16.07 pp |
| Weight share with delta > 0 | 74.4 % | 75.1 % |

- The geo forecast (7.60 % / 7.05 %) and geo delta (+20.42 / +7.92 pp) come from `results/msci_world/geo_model_report.json` (`weighted_mean_geo_forecast_*`). The baseline forecast in `msci_world_reverse_dcf_summary.csv` is 7.76 % / 7.59 % with a gap of +20.26 / +7.38 pp.
- USA weight 73.18 %, delta 5Y +25.11 pp (90.1 % of total delta); Developed ex-USA +7.59 pp. Geography from TradingView region segments for 1,211/1,213 titles; business mix from TradingView business segments for 1,189 titles (98.92 % weight).
- 12M asymmetric z-score: total 5Y 1.70 (Hot), 10Y 0.99 (Healthy); USA 1.98 / 1.64 (Hot); ex-USA 0.27 / -0.87 (Warning).
- Parity history has 204 monthly dates (2010-01 to 2026-12); fixed-weight history and dynamic market-cap-weighted variant differ by 5.12 / 2.69 pp on average.

### 4.5 Russell 2000

| Metric | Value |
|---|---:|
| IWM positions / Perplexity workbooks | 1,978 / 1,957 |
| Reverse DCF solved (5Y & 10Y) | 1,838 = 94.74 % raw weight |
| Weighted implied 5Y / 10Y | **28.78 % / 14.48 %** |
| Weighted forecast (5 % scenario) | **6.49 %** |
| Weighted delta 5Y / 10Y | **+22.29 / +8.00 pp** |
| Capped at implied <= 100 % (140 titles, 6.92 % weight) | 21.25 % / 14.09 % (delta +14.77 / +7.61 pp) |
| Capped at implied <= 50 % (288 titles, 16.57 % weight) | 16.25 % / 12.32 % (delta +9.77 / +5.83 pp) |

The raw weighted mean is strongly driven by 140 high-implied biotech/target-margin titles. Capped sensitivities are therefore reported.

### 4.6 Country and sector macro proxies

`scripts/build_country_growth_rates.py` builds canonical 5Y/10Y CAGR tables per country and bucket (15 MSCI Europe countries plus USA reference) from TradingEconomics series via the local Macrodata pipeline, with a unified 40-quarter forward path (12Q log trend, decay 0.95/q, seasonality, 5Y/10Y CAGR, plausibility cap -10 % to +15 %). QA output: `results/country_macro_proxies/`. This is a data-construction module, not a market forecast.

---

## 5. Repository structure

```text
.
├── README.md                     # single final documentation (English, includes disclaimer)
├── requirements.txt
├── .gitignore
├── paper/                        # single final paper (English LaTeX + PDF) and figures
│   ├── Final_Paper.tex
│   ├── Final_Paper.pdf
│   └── figures/
├── scripts/                      # Python pipeline (see module docstrings and README above)
├── results/                      # all generated results by module
│   ├── sp500/                    # hybrid model, history, ew_delta, gap_checks, sbc_path, tg_roic, tg_4stage, variability, geo_macro_bridge
│   ├── dow/                      # 209-month backcast history, charts, forward returns
│   ├── dow_family/               # point-in-time history, z-scores, macro regimes, HMM, OOS range backtest
│   ├── country_macro_proxies/    # country/bucket forward rates and QA report
│   ├── sector_macro_proxies/     # sector-level macro proxies
│   ├── time_varying_rf/          # time-varying risk-free rate series
│   ├── zone_out_of_sample/       # zone out-of-sample checks
│   ├── ai_classification_audit/  # AI classification QA
│   ├── ai_fallback_classification/ # fallback classification tables
│   ├── healthy_zone/
│   ├── b2b_russell2000/
│   ├── consumer_revenue_beta/
│   ├── multifactor_macro/
│   ├── msci_world/
│   ├── russell2000/
│   ├── ai_fallback_variants/
│   ├── gics_level2_tg/
│   └── legacy_nasdaq100/
├── data/                         # small tracked inputs (constituents/, manifests/, market/, macro/, msci_world/, tradingview_segments/); large raw data are local and ignored
├── archive/                      # inactive legacy artifacts
├── dashboard/                    # (local only, gitignored) Streamlit dashboard
├── deploy/                       # (local only, gitignored) Docker/Caddy deployment and secrets
└── .streamlit/                   # (local only, gitignored)
```

**Not in the repository (local only, gitignored):** raw SEC EDGAR JSON, Perplexity financial workbooks, yfinance OHLC files, TradingView raw segment data, long FRED macro series (`data/macro/fred_long/`), runtime caches, `dashboard/`, `.streamlit/`, `deploy/`, `runtime/`, `data/runtime/`, `.env` and all secrets. Small manifests, caches, classifications and all final result files are tracked.

---

## 6. Reproducibility

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Final paper (English)
cd paper && latexmk -pdf Final_Paper.tex

# Country macro proxies
python3 scripts/build_country_growth_rates.py

# Dow family point-in-time pipeline
python3 scripts/prepare_dow_family.py        # downloads/prepares local raw data
python3 scripts/build_dow_family_history.py  # sector TG default; --tg-mode 4stage optional
python3 scripts/build_dow_family_zscore.py
python3 scripts/build_dow_tg_backtest.py
python3 scripts/build_dow_macro_regimes.py
python3 scripts/build_dow_macro_regime_ci.py
python3 scripts/build_dow_hmm_macro.py          # descriptive HMM only (not causal, not used in the OOS test)
python3 scripts/build_dow_oos_range_backtest.py # causal HMM + OOS range backtest

# S&P 500 4-stage TG and equal-weight delta analysis
python3 scripts/build_sp500_tg_4stage.py
python3 scripts/build_sp500_ew_delta.py      # EW delta, dispersion, z-scores, backtests (needs local data/sp500/)
```

Most scripts read from `data/` and write to `results/<module>/`. Older US modules (some Dow/S&P legacy scripts, healthy-zone scripts, scrapers) use a flat working directory; see their docstrings. The detailed module documentation that used to live in `docs/`, `data/README.md` and `scripts/README.md` is preserved in Git history (commits before 25.12.2026).

**External prerequisites (not part of this repository, local paths only):** `scripts/build_country_growth_rates.py`, `scripts/build_sector_macro_proxies.py`, `scripts/build_sp500_tg_roic_variants.py` and `scripts/build_time_varying_rf_history.py` expect the local Macrodata pipeline at `/home/davidv/Dokumente/Infrastruktur/Macrodata-Dashbord` (change the path constant in the script). `scripts/build_dow_hmm_macro.py` reads `../MC-Regime/mc_regime/outputs/data/fred/fred_panel_levels.parquet`. `scripts/build_dow_oos_range_backtest.py` reads FRED CSVs from `data/macro/fred_long/` and prices from `data/dow_family/market/` (both gitignored, local only).

---

## 7. Data sources

| Area | Source |
|---|---|
| S&P 500 universe and weights | S&P 500 list / market weights, 18.12.2026 |
| Dow Jones universe and history | Onvista list, Wikipedia, user-provided index changes CSV (`data/constituents/dow_jones_composite_changes.csv`), TradingView component lists |
| MSCI World | iShares Core MSCI World UCITS ETF holdings, 17.12.2026 (1,213 positions) |
| Prices | Yahoo Finance (yfinance), daily and monthly; monthly stockanalysis data for WBA/AES |
| US fundamentals | SEC EDGAR XBRL companyfacts (Dow family); Perplexity financial workbooks (S&P 500, Russell 2000, MSCI World) |
| Macro | FRED public CSV series (CPI, core CPI, GDP, INDPRO, unemployment, Fed Funds, 10Y, PCE), BEA NIPA, World Bank WDI, IMF/IFS, TradingEconomics via local Macrodata pipeline, DXY via Yahoo Finance |
| Segments and regions | Perplexity revenue segments; TradingView business/region segments; OpenRouter Decisions API (`microsoft/microsoft-decision-1.1`) for labels |
| Risk-free rate | US 3-month T-bill (^IRX) and 10Y Treasury (^TNX) |

---

## 8. Fundamental limitations and assumptions

- **Implied rates are not forecasts.** They show what growth the market prices in under the model assumptions.
- **Survivorship bias:** classic Dow, S&P 500, Russell 2000 and MSCI World histories use current members. Only the Dow family history is point-in-time (DJIA from 2009-08, DJTA/DJUA/DJCA from 2014-10).
- **Fixed discount rates and model parameters over history:** WACC/Ke, model assignment, ROIC and target margins are mostly static. S&P hybrid history and the equal-weight delta analysis start only 2022-11 (50 monthly observations; Delta-Average 45 months, 3M signal backtest 14 non-overlapping windows).
- **Model assumptions:** target-margin normalization (sector average of positive FCFF margins, linear ramp), gross CapEx, FCFE proxy `CFO - CapEx` (SBC not added back in baseline), DDM/shareholder yield for financials, sector terminal growth default, 60/40 US/foreign split for the macro bridge.
- **Data gaps:** EDGAR tag changes, historical share counts, 6 of 1,213 MSCI positions unsolved (0.14 % weight), Russell 2000 1,838/1,978 solved (94.74 % raw weight), Dow family missing CNW/KSU prices, AES debt tags and FDXF pre-spin-off history; early EDGAR gaps for AXP/DIS/XOM in DJIA.
- **Macro and AI mappings:** historical associations with low R-squared, not causal. AI segment classifications and weight vectors are model estimates. Macro regime labels are unstable and sample sizes are small.
- **Return-range backtest:** Sharpe-CI bounds are not a prediction interval; coverage 19-44 %; dividends are excluded and volatility forecasts are only weakly calibrated.
- **Statistical tests:** mostly descriptive and nominal, with overlapping monthly windows and correlated indices; multiple-testing correction removes most nominal significance. The most robust finding is the negative relation between delta and next 3M volatility, not a return signal.
- **Legacy Nasdaq 100:** old universe, old model, ~4-year window, unweighted; not comparable to current models.

---

## 9. Licence, third-party terms and liability

This is a research and documentation project. Third-party sources (SEC, BEA, FRED, World Bank, IMF/IFS, Yahoo Finance, iShares, S&P, Dow Jones, TradingView, Perplexity, others) remain subject to their own terms and licences. No warranty of completeness or correctness is given. See the disclaimer at the top of this file and Section 11 of the final paper for the full liability exclusion. **Nothing in this repository is investment advice. Use at your own risk.**
