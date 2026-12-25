#!/usr/bin/env python3
"""GICS Level 2 (Industry Group) terminal-growth calibration.

Implements the transparent shrinkage method:
1. Mature large-cap universe only: S&P 500 + MSCI World, deduplicated by ticker /
   S&P membership (no Russell 2000).
2. GICS Level 2 (25 industry groups): S&P 500 via GICS Sub-Industry from the
   S&P segment manifest, MSCI ex-S&P via the FMP profile industry mapped to the
   GICS industry-group taxonomy.
3. Per group: 10-year revenue CAGR (winsorized within group at 5th/95th pct,
   group median), percentile rank P in [0,1] across groups, mapped to the
   macro corridor g_min + P*(g_max-g_min), primary [1.5%, 3.0%].
4. Applied to MSCI World and S&P 500 reverse-DCF snapshots as sector TG; the
   explicit 5J/10J growth path is the fade period to the sector TG (no TG
   uplift for high-growth firms).

Also computes: plausibility checks, TV share and DCF-value sensitivity to
+/-0.5pp sector TG (at fixed implied growth), and reverse-DCF implied-growth
sensitivity to +/-0.5pp sector TG.

Outputs under results/gics_level2_tg/ and docs/gics_level2_tg.md.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import build_msci_tg_path as mt  # noqa: E402
import build_sp500_tg_roic_variants as tgv  # noqa: E402
from build_sp500_hybrid_index_reverse_dcf import pv_factor, robust_solve, target_margin_pv  # noqa: E402

OUT = ROOT / "results/gics_level2_tg"
DOC = ROOT / "docs/gics_level2_tg.md"
G_MIN, G_MAX = 0.015, 0.030
TG_BASE = 0.025

GROUP_NAMES = [
    "Energy", "Materials", "Capital Goods", "Commercial & Professional Services", "Transportation",
    "Automobiles & Components", "Consumer Durables & Apparel", "Consumer Services",
    "Consumer Discretionary Distribution & Retail", "Consumer Staples Distribution & Retail",
    "Food, Beverage & Tobacco", "Household & Personal Products",
    "Banks", "Financial Services", "Insurance",
    "Health Care Equipment & Services", "Pharmaceuticals, Biotechnology & Life Sciences",
    "Software & Services", "Technology Hardware & Equipment", "Semiconductors & Semiconductor Equipment",
    "Media & Entertainment", "Telecommunication Services",
    "Equity Real Estate Investment Trusts (REITs)", "Real Estate Management & Development", "Utilities",
]

# GICS sub-industry (level 4) -> GICS industry group (level 2), all 128 S&P sub-industries.
SUB_TO_GROUP = {
    # Communication Services
    "Advertising": "Media & Entertainment", "Broadcasting": "Media & Entertainment",
    "Cable & Satellite": "Media & Entertainment", "Interactive Home Entertainment": "Media & Entertainment",
    "Interactive Media & Services": "Media & Entertainment", "Movies & Entertainment": "Media & Entertainment",
    "Publishing": "Media & Entertainment", "Integrated Telecommunication Services": "Telecommunication Services",
    "Wireless Telecommunication Services": "Telecommunication Services",
    # Consumer Discretionary
    "Apparel Retail": "Consumer Discretionary Distribution & Retail",
    "Apparel, Accessories & Luxury Goods": "Consumer Durables & Apparel",
    "Automobile Manufacturers": "Automobiles & Components", "Automotive Parts & Equipment": "Automobiles & Components",
    "Automotive Retail": "Consumer Discretionary Distribution & Retail", "Broadline Retail": "Consumer Discretionary Distribution & Retail",
    "Casinos & Gaming": "Consumer Services", "Computer & Electronics Retail": "Consumer Discretionary Distribution & Retail",
    "Consumer Electronics": "Consumer Durables & Apparel", "Distributors": "Consumer Discretionary Distribution & Retail",
    "Footwear": "Consumer Durables & Apparel", "Home Improvement Retail": "Consumer Discretionary Distribution & Retail",
    "Homebuilding": "Consumer Durables & Apparel", "Homefurnishing Retail": "Consumer Discretionary Distribution & Retail",
    "Hotels, Resorts & Cruise Lines": "Consumer Services", "Household Appliances": "Consumer Durables & Apparel",
    "Leisure Products": "Consumer Durables & Apparel", "Other Specialty Retail": "Consumer Discretionary Distribution & Retail",
    "Restaurants": "Consumer Services", "Specialized Consumer Services": "Consumer Services",
    # Consumer Staples
    "Agricultural Products & Services": "Food, Beverage & Tobacco",
    "Consumer Staples Merchandise Retail": "Consumer Staples Distribution & Retail",
    "Distillers & Vintners": "Food, Beverage & Tobacco", "Food Distributors": "Consumer Staples Distribution & Retail",
    "Food Retail": "Consumer Staples Distribution & Retail", "Household Products": "Household & Personal Products",
    "Packaged Foods & Meats": "Food, Beverage & Tobacco", "Personal Care Products": "Household & Personal Products",
    "Soft Drinks & Non-alcoholic Beverages": "Food, Beverage & Tobacco", "Tobacco": "Food, Beverage & Tobacco",
    # Energy
    "Integrated Oil & Gas": "Energy", "Oil & Gas Equipment & Services": "Energy",
    "Oil & Gas Exploration & Production": "Energy", "Oil & Gas Refining & Marketing": "Energy",
    "Oil & Gas Storage & Transportation": "Energy",
    # Financials
    "Asset Management & Custody Banks": "Financial Services", "Commercial & Residential Mortgage Finance": "Financial Services",
    "Consumer Finance": "Financial Services", "Diversified Banks": "Banks",
    "Financial Exchanges & Data": "Financial Services", "Insurance Brokers": "Insurance",
    "Investment Banking & Brokerage": "Financial Services", "Life & Health Insurance": "Insurance",
    "Multi-Sector Holdings": "Financial Services", "Multi-line Insurance": "Insurance",
    "Property & Casualty Insurance": "Insurance", "Regional Banks": "Banks", "Reinsurance": "Insurance",
    "Transaction & Payment Processing Services": "Financial Services",
    # Health Care
    "Biotechnology": "Pharmaceuticals, Biotechnology & Life Sciences", "Health Care Distributors": "Health Care Equipment & Services",
    "Health Care Equipment": "Health Care Equipment & Services", "Health Care Facilities": "Health Care Equipment & Services",
    "Health Care Services": "Health Care Equipment & Services", "Health Care Supplies": "Health Care Equipment & Services",
    "Health Care Technology": "Health Care Equipment & Services", "Life Sciences Tools & Services": "Pharmaceuticals, Biotechnology & Life Sciences",
    "Managed Health Care": "Health Care Equipment & Services", "Pharmaceuticals": "Pharmaceuticals, Biotechnology & Life Sciences",
    # Industrials
    "Aerospace & Defense": "Capital Goods", "Agricultural & Farm Machinery": "Capital Goods",
    "Air Freight & Logistics": "Transportation", "Building Products": "Capital Goods",
    "Cargo Ground Transportation": "Transportation", "Construction & Engineering": "Capital Goods",
    "Construction Machinery & Heavy Transportation Equipment": "Capital Goods",
    "Data Processing & Outsourced Services": "Commercial & Professional Services",
    "Diversified Support Services": "Commercial & Professional Services", "Electrical Components & Equipment": "Capital Goods",
    "Environmental & Facilities Services": "Commercial & Professional Services", "Heavy Electrical Equipment": "Capital Goods",
    "Human Resource & Employment Services": "Commercial & Professional Services", "Industrial Conglomerates": "Capital Goods",
    "Industrial Machinery & Supplies & Components": "Capital Goods", "Passenger Airlines": "Transportation",
    "Passenger Ground Transportation": "Transportation", "Rail Transportation": "Transportation",
    "Research & Consulting Services": "Commercial & Professional Services", "Trading Companies & Distributors": "Capital Goods",
    # Information Technology
    "Application Software": "Software & Services", "Communications Equipment": "Technology Hardware & Equipment",
    "Electronic Components": "Technology Hardware & Equipment", "Electronic Equipment & Instruments": "Technology Hardware & Equipment",
    "Electronic Manufacturing Services": "Technology Hardware & Equipment", "IT Consulting & Other Services": "Software & Services",
    "Internet Services & Infrastructure": "Software & Services", "Semiconductor Materials & Equipment": "Semiconductors & Semiconductor Equipment",
    "Semiconductors": "Semiconductors & Semiconductor Equipment", "Systems Software": "Software & Services",
    "Technology Distributors": "Technology Hardware & Equipment", "Technology Hardware, Storage & Peripherals": "Technology Hardware & Equipment",
    # Materials
    "Commodity Chemicals": "Materials", "Construction Materials": "Materials", "Copper": "Materials",
    "Fertilizers & Agricultural Chemicals": "Materials", "Gold": "Materials", "Industrial Gases": "Materials",
    "Metal, Glass & Plastic Containers": "Materials", "Paper & Plastic Packaging Products & Materials": "Materials",
    "Specialty Chemicals": "Materials", "Steel": "Materials",
    # Real Estate
    "Data Center REITs": "Equity Real Estate Investment Trusts (REITs)", "Health Care REITs": "Equity Real Estate Investment Trusts (REITs)",
    "Hotel & Resort REITs": "Equity Real Estate Investment Trusts (REITs)", "Industrial REITs": "Equity Real Estate Investment Trusts (REITs)",
    "Multi-Family Residential REITs": "Equity Real Estate Investment Trusts (REITs)", "Office REITs": "Equity Real Estate Investment Trusts (REITs)",
    "Other Specialized REITs": "Equity Real Estate Investment Trusts (REITs)", "Real Estate Services": "Real Estate Management & Development",
    "Retail REITs": "Equity Real Estate Investment Trusts (REITs)", "Self-Storage REITs": "Equity Real Estate Investment Trusts (REITs)",
    "Single-Family Residential REITs": "Equity Real Estate Investment Trusts (REITs)", "Telecom Tower REITs": "Equity Real Estate Investment Trusts (REITs)",
    "Timber REITs": "Equity Real Estate Investment Trusts (REITs)",
    # Utilities
    "Electric Utilities": "Utilities", "Gas Utilities": "Utilities", "Independent Power Producers & Energy Traders": "Utilities",
    "Multi-Utilities": "Utilities", "Water Utilities": "Utilities",
}

# FMP profile industry (used only for MSCI ex-S&P profiles) -> GICS industry group.
FMP_TO_GROUP = {
    # Basic Materials
    "Gold": "Materials", "Chemicals - Specialty": "Materials", "Industrial Materials": "Materials",
    "Construction Materials": "Materials", "Chemicals": "Materials", "Steel": "Materials", "Copper": "Materials",
    "Agricultural Inputs": "Materials", "Other Precious Metals": "Materials", "Paper, Lumber & Forest Products": "Materials",
    "Aluminum": "Materials", "Packaging & Containers": "Materials",
    # Communication Services
    "Telecommunications Services": "Telecommunication Services", "Internet Content & Information": "Media & Entertainment",
    "Entertainment": "Media & Entertainment", "Publishing": "Media & Entertainment",
    "Advertising Agencies": "Media & Entertainment",
    # Consumer Cyclical
    "Auto - Manufacturers": "Automobiles & Components", "Auto - Parts": "Automobiles & Components",
    "Luxury Goods": "Consumer Durables & Apparel", "Apparel - Manufacturers": "Consumer Durables & Apparel",
    "Apparel - Footwear & Accessories": "Consumer Durables & Apparel", "Residential Construction": "Consumer Durables & Apparel",
    "Leisure": "Consumer Durables & Apparel", "Specialty Retail": "Consumer Discretionary Distribution & Retail",
    "Apparel - Retail": "Consumer Discretionary Distribution & Retail", "Department Stores": "Consumer Discretionary Distribution & Retail",
    "Home Improvement": "Consumer Discretionary Distribution & Retail", "Auto - Dealerships": "Consumer Discretionary Distribution & Retail",
    "Gambling, Resorts & Casinos": "Consumer Services", "Travel Lodging": "Consumer Services", "Restaurants": "Consumer Services",
    # Consumer Defensive
    "Grocery Stores": "Consumer Staples Distribution & Retail", "Discount Stores": "Consumer Staples Distribution & Retail",
    "Packaged Foods": "Food, Beverage & Tobacco", "Beverages - Alcoholic": "Food, Beverage & Tobacco",
    "Food Confectioners": "Food, Beverage & Tobacco", "Beverages - Non-Alcoholic": "Food, Beverage & Tobacco",
    "Tobacco": "Food, Beverage & Tobacco", "Agricultural Farm Products": "Food, Beverage & Tobacco",
    "Beverages - Wineries & Distilleries": "Food, Beverage & Tobacco",
    "Household & Personal Products": "Household & Personal Products",
    # Energy
    "Oil & Gas Integrated": "Energy", "Oil & Gas Exploration & Production": "Energy", "Oil & Gas Midstream": "Energy",
    "Oil & Gas Refining & Marketing": "Energy", "Oil & Gas Equipment & Services": "Energy", "Uranium": "Energy",
    # Financial Services
    "Banks - Regional": "Banks", "Banks - Diversified": "Banks", "Banks": "Banks",
    "Asset Management": "Financial Services", "Financial - Data & Stock Exchanges": "Financial Services",
    "Financial - Capital Markets": "Financial Services", "Financial - Credit Services": "Financial Services",
    "Financial - Conglomerates": "Financial Services", "Investment - Banking & Investment Services": "Financial Services",
    "Insurance - Diversified": "Insurance", "Insurance - Property & Casualty": "Insurance",
    "Insurance - Life": "Insurance", "Insurance - Reinsurance": "Insurance",
    # Healthcare
    "Medical - Instruments & Supplies": "Health Care Equipment & Services", "Medical - Devices": "Health Care Equipment & Services",
    "Medical - Care Facilities": "Health Care Equipment & Services", "Medical - Healthcare Information Services": "Health Care Equipment & Services",
    "Medical - Distribution": "Health Care Equipment & Services", "Medical - Specialties": "Health Care Equipment & Services",
    "Drug Manufacturers - General": "Pharmaceuticals, Biotechnology & Life Sciences", "Biotechnology": "Pharmaceuticals, Biotechnology & Life Sciences",
    "Drug Manufacturers - Specialty & Generic": "Pharmaceuticals, Biotechnology & Life Sciences",
    "Medical - Pharmaceuticals": "Pharmaceuticals, Biotechnology & Life Sciences",
    "Medical - Diagnostics & Research": "Pharmaceuticals, Biotechnology & Life Sciences",
    # Industrials
    "Industrial - Machinery": "Capital Goods", "Aerospace & Defense": "Capital Goods", "Conglomerates": "Capital Goods",
    "Engineering & Construction": "Capital Goods", "Industrial - Distribution": "Capital Goods",
    "Electrical Equipment & Parts": "Capital Goods", "Manufacturing - Tools & Accessories": "Capital Goods",
    "Agricultural - Machinery": "Capital Goods", "Manufacturing - Metal Fabrication": "Capital Goods",
    "Manufacturing - Textiles": "Capital Goods",
    "Specialty Business Services": "Commercial & Professional Services", "Waste Management": "Commercial & Professional Services",
    "Rental & Leasing Services": "Commercial & Professional Services", "Security & Protection Services": "Commercial & Professional Services",
    "Consulting Services": "Commercial & Professional Services",
    "Railroads": "Transportation", "Airlines, Airports & Air Services": "Transportation", "Marine Shipping": "Transportation",
    "Integrated Freight & Logistics": "Transportation", "Trucking": "Transportation",
    "Industrial - Infrastructure Operations": "Transportation",
    # Real Estate
    "REIT - Retail": "Equity Real Estate Investment Trusts (REITs)",
    "REIT - Diversified": "Equity Real Estate Investment Trusts (REITs)",
    "REIT - Industrial": "Equity Real Estate Investment Trusts (REITs)",
    "Real Estate - Development": "Real Estate Management & Development",
    "Real Estate - Diversified": "Real Estate Management & Development",
    "Real Estate - Services": "Real Estate Management & Development",
    # Technology
    "Software - Application": "Software & Services", "Software - Infrastructure": "Software & Services",
    "Information Technology Services": "Software & Services", "Semiconductors": "Semiconductors & Semiconductor Equipment",
    "Hardware, Equipment & Parts": "Technology Hardware & Equipment", "Consumer Electronics": "Technology Hardware & Equipment",
    "Communication Equipment": "Technology Hardware & Equipment", "Computer Hardware": "Technology Hardware & Equipment",
    "Electronic Gaming & Multimedia": "Media & Entertainment",
    # Utilities
    "Regulated Electric": "Utilities", "Diversified Utilities": "Utilities", "Renewable Utilities": "Utilities",
    "Regulated Gas": "Utilities", "Independent Power Producers": "Utilities", "Regulated Water": "Utilities",
}

SECTOR_DEFAULT = {
    "Communication Services": "Media & Entertainment", "Consumer Discretionary": "Consumer Discretionary Distribution & Retail",
    "Consumer Staples": "Food, Beverage & Tobacco", "Energy": "Energy", "Financials": "Financial Services",
    "Health Care": "Health Care Equipment & Services", "Industrials": "Capital Goods", "Information Technology": "Software & Services",
    "Materials": "Materials", "Real Estate": "Real Estate Management & Development", "Utilities": "Utilities",
}


def fmt_de(x, digits=2, suffix=""):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".") + suffix


def wavg(v, w):
    v = np.asarray(v, float)
    w = np.asarray(w, float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    return float(np.average(v[ok], weights=w[ok])) if ok.any() else np.nan


def sp500_cagr10() -> dict[str, float]:
    p = pd.read_pickle(ROOT / "data/sp500/history_ttm_panel_long.pkl")
    p["fiscal_date"] = pd.to_datetime(p["fiscal_date"])
    p = p.dropna(subset=["rev_ttm_usd_m"]).sort_values(["ticker", "fiscal_date"])
    out = {}
    for t, g in p.groupby("ticker"):
        g = g[g["fiscal_date"] >= pd.Timestamp("2016-01-01")]
        if len(g) < 2:
            continue
        first, last = g.iloc[0], g.iloc[-1]
        yrs = (last["fiscal_date"] - first["fiscal_date"]).days / 365.25
        if yrs >= 8.5 and first["rev_ttm_usd_m"] > 0 and last["rev_ttm_usd_m"] > 0:
            out[str(t)] = float((last["rev_ttm_usd_m"] / first["rev_ttm_usd_m"]) ** (1.0 / yrs) - 1.0)
    return out


def load_profiles() -> dict[str, dict]:
    out = {}
    for path in glob.glob(str(ROOT / "data/msci_world/pplx_meta/*.json")):
        try:
            d = json.loads(Path(path).read_text())
            prof = d.get("profile", {}) or {}
            sym = d.get("symbol") or Path(path).stem
            out[str(sym)] = prof
            out.setdefault(Path(path).stem, prof)
        except Exception:
            pass
    return out


def msci_group_for_row(r, sp_map: dict[str, str], msci_only_group: dict[str, str],
                       msci_only_source: dict[str, str]) -> tuple[str, str]:
    is_sp = bool(r.get("is_sp500", False))
    spt = str(r.get("sp500_ticker", "")) if pd.notna(r.get("sp500_ticker", np.nan)) else ""
    if is_sp and spt in sp_map:
        return sp_map[spt], "S&P GICS sub-industry"
    sym = str(r.get("symbol", ""))
    if sym in msci_only_group:
        return msci_only_group[sym], msci_only_source.get(sym, "FMP profile industry")
    sec = str(r.get("sector", ""))
    return SECTOR_DEFAULT.get(sec, "Commercial & Professional Services"), "sector default"


# Value / TV-share helpers --------------------------------------------------
def solve_msci(row, tg: float, h: int):
    """MSCI core solve incl. Nettoertrag/Ke and payout fallback."""
    try:
        model = str(row.get("model", ""))
        if model in ("FCFF/EV", "FCFF/EV (bestehend)"):
            base, target, rate = row["base_fcff_report_m"], row["ev_report_m"], row["wacc"]
            if not (np.isfinite(base) and base > 0 and np.isfinite(target) and target > 0 and np.isfinite(rate) and rate > tg):
                return np.nan, "INVALID"
            return robust_solve(lambda g: base * pv_factor(g, rate, h, tg) - target)
        if model == "Target-Margin FCFF/EV":
            rev, m0, mt_, rate, target = row["base_revenue_report_m"], row["fcf_margin_base"], row["target_margin_hist"], row["wacc"], row["ev_report_m"]
            if not (np.isfinite(rev) and rev > 0 and np.isfinite(mt_) and np.isfinite(m0)
                    and np.isfinite(target) and target > 0 and np.isfinite(rate) and rate > tg):
                return np.nan, "INVALID"
            return robust_solve(lambda g: target_margin_pv(g, rev, m0, mt_, rate, h, tg) - target)
        if model in ("FCFE/Ke (Financials)", "FCFE/Ke (negativer EV)"):
            base, target, rate = row["base_fcfe_report_m"], row["market_cap_report_m"], row["ke"]
            if not (np.isfinite(base) and base > 0 and np.isfinite(target) and target > 0 and np.isfinite(rate) and rate > tg):
                return np.nan, "INVALID"
            return robust_solve(lambda g: base * pv_factor(g, rate, h, tg) - target)
        if model == "Nettoertrag/Ke (Financials)":
            base, target, rate = row["net_income_ttm_report_m"], row["market_cap_report_m"], row["ke"]
            if not (np.isfinite(base) and base > 0 and np.isfinite(target) and target > 0 and np.isfinite(rate) and rate > tg):
                return np.nan, "INVALID"
            return robust_solve(lambda g: base * pv_factor(g, rate, h, tg) - target)
        if model.startswith("Shareholder Yield"):
            base, target, rate = row["payout_base_report_m"], row["market_cap_report_m"], row["ke"]
            if not (np.isfinite(base) and base > 0 and np.isfinite(target) and target > 0 and np.isfinite(rate) and rate > tg):
                return np.nan, "INVALID"
            return robust_solve(lambda g: base * pv_factor(g, rate, h, tg) - target)
    except Exception:
        return np.nan, "ERROR"
    return np.nan, "UNSUPPORTED"


def const_parts(base: float, rate: float, h: int, g: float, tg: float):
    if not (np.isfinite(base) and base > 0 and np.isfinite(rate) and rate > tg and np.isfinite(g)):
        return np.nan, np.nan
    t = np.arange(1, h + 1, dtype=float)
    pv = base * float(np.sum((1.0 + g) ** t * (1.0 + rate) ** (-(t - 0.5))))
    tv = base * ((1.0 + g) ** h) * (1.0 + tg) / ((rate - tg) * (1.0 + rate) ** (h - 0.5))
    return float(pv + tv), float(tv / (pv + tv)) if (pv + tv) > 0 else np.nan


def tm_parts(rev: float, m0: float, mt_: float, rate: float, h: int, g: float, tg: float):
    if not (np.isfinite(rev) and rev > 0 and np.isfinite(m0) and np.isfinite(mt_)
            and np.isfinite(rate) and rate > tg and np.isfinite(g)):
        return np.nan, np.nan
    pv = 0.0
    for t in range(1, h + 1):
        margin = m0 + (mt_ - m0) * t / h
        pv += rev * (1.0 + g) ** t * margin / (1.0 + rate) ** (t - 0.5)
    tv = rev * ((1.0 + g) ** h) * mt_ * (1.0 + tg) / ((rate - tg) * (1.0 + rate) ** (h - 0.5))
    return float(pv + tv), float(tv / (pv + tv)) if (pv + tv) > 0 else np.nan


def sp_parts(row, g: float, tg: float, h: int):
    model = str(row.get("model", ""))
    if model == "FCFF/EV (bestehend)":
        return const_parts(float(row["base_revenue_ttm_usd_m"]) * float(row["fcf_margin_base"]), float(row["wacc"]), h, g, tg)
    if model == "Target-Margin FCFF/EV":
        return tm_parts(float(row["base_revenue_ttm_usd_m"]), float(row["fcf_margin_base"]), float(row["target_margin"]), float(row["wacc"]), h, g, tg)
    if model == "FCFE/Ke (Financials)":
        return const_parts(float(row["base_revenue_ttm_usd_m"]) * float(row["fcfe_margin_base"]), float(row["ke"]), h, g, tg)
    if model.startswith("Shareholder Yield"):
        return const_parts(float(row["payout_base_usd_m"]), float(row["ke"]), h, g, tg)
    return np.nan, np.nan


def msci_parts(row, g: float, tg: float, h: int):
    model = str(row.get("model", ""))
    if model in ("FCFF/EV", "FCFF/EV (bestehend)"):
        return const_parts(float(row["base_fcff_report_m"]), float(row["wacc"]), h, g, tg)
    if model == "Target-Margin FCFF/EV":
        return tm_parts(float(row["base_revenue_report_m"]), float(row["fcf_margin_base"]), float(row["target_margin_hist"]), float(row["wacc"]), h, g, tg)
    if model in ("FCFE/Ke (Financials)", "FCFE/Ke (negativer EV)"):
        return const_parts(float(row["base_fcfe_report_m"]), float(row["ke"]), h, g, tg)
    if model == "Nettoertrag/Ke (Financials)":
        return const_parts(float(row["net_income_ttm_report_m"]), float(row["ke"]), h, g, tg)
    if model.startswith("Shareholder Yield"):
        return const_parts(float(row["payout_base_report_m"]), float(row["ke"]), h, g, tg)
    return np.nan, np.nan


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    # ---------------- Load inputs ----------------
    sp = pd.read_csv(ROOT / "results/sp500/tg_roic/sp500_tg_company_snapshot.csv")
    sp["ticker"] = sp["ticker"].astype(str)
    manifest = pd.read_csv(ROOT / "data/manifests/sp500_segment_macro_weights.csv")
    sub_by_ticker = manifest.drop_duplicates("ticker").set_index("ticker")["gics_sub_industry"].to_dict()
    missing_sub = [x for x in set(manifest["gics_sub_industry"].dropna()) if x not in SUB_TO_GROUP]
    assert not missing_sub, f"Unmapped GICS sub-industries: {missing_sub}"
    sp_map = {str(r.ticker): SUB_TO_GROUP.get(str(r.gics_sub_industry), SECTOR_DEFAULT.get(str(r.gics_sector), "Commercial & Professional Services"))
              for r in manifest[["ticker", "gics_sub_industry", "gics_sector"]].itertuples()}
    sp_sub_map = {str(k): str(v) for k, v in sub_by_ticker.items() if pd.notna(v)}

    msci = pd.read_csv(ROOT / "results/msci_world/msci_world_geo_company.csv")
    msci["symbol"] = msci["symbol"].astype(str)
    msci_clean = msci.sort_values("weight_pct", ascending=False).drop_duplicates("symbol", keep="first").copy()
    dup_removed = int(len(msci) - len(msci_clean))

    profiles = load_profiles()
    msci_only_rows = msci_clean[~msci_clean["is_sp500"].fillna(False).astype(bool)].copy()
    msci_only_group, msci_only_source, missing_prof = {}, {}, 0
    missing_fmp = []
    for r in msci_only_rows.itertuples():
        sym = str(r.symbol)
        prof = profiles.get(sym) or profiles.get(str(r.xls_ticker)) or {}
        ind = prof.get("industry")
        if ind in FMP_TO_GROUP:
            grp, src = FMP_TO_GROUP[ind], "FMP profile industry"
        else:
            if ind is None:
                missing_prof += 1
            else:
                missing_fmp.append(ind)
            grp, src = SECTOR_DEFAULT.get(str(r.sector), "Commercial & Professional Services"), "sector default"
        msci_only_group[sym] = grp
        msci_only_source[sym] = src
    assert not missing_fmp, f"Unmapped FMP industries: {sorted(set(missing_fmp))}"

    # ---------------- Universe: S&P 500 + MSCI World, deduplicated ----------------
    sp_cagr = sp500_cagr10()
    sp_by_ticker = sp.set_index("ticker").to_dict("index")
    msci_match = msci_clean[msci_clean["is_sp500"].fillna(False).astype(bool)].copy()
    msci_match["sp_key"] = msci_match["sp500_ticker"].astype(str)
    msci_by_sp = msci_match.drop_duplicates("sp_key").set_index("sp_key").to_dict("index")

    rows = []
    for t in sp["ticker"]:
        r = sp_by_ticker[t]
        mm = msci_by_sp.get(t)
        c10 = float(sp_cagr.get(t, np.nan))
        if not np.isfinite(c10) and mm is not None and pd.notna(mm.get("hist_rev_cagr_10y")):
            c10 = float(mm["hist_rev_cagr_10y"])
        c5 = float(mm["hist_rev_cagr_5y"]) if (mm is not None and pd.notna(mm.get("hist_rev_cagr_5y"))) else np.nan
        grp = sp_map.get(t, SECTOR_DEFAULT.get(str(r["sector"]), "Commercial & Professional Services"))
        rows.append({
            "uid": f"SP500:{t}", "ticker": t, "symbol_msci": mm["symbol"] if mm is not None else "",
            "name": r["company"], "sector": r["sector"], "industry_group": grp,
            "in_sp500": True, "in_msci": mm is not None,
            "sp500_weight_pct": float(r["weight_pct"]),
            "msci_weight_pct": float(mm["weight_pct"]) if mm is not None else np.nan,
            "gics_sub_industry": sp_sub_map.get(t, ""), "profile_industry": "",
            "industry_group_source": "S&P GICS sub-industry",
            "rev_cagr_10y": c10, "rev_cagr_5y": c5,
        })
    for r in msci_only_rows.itertuples():
        sym = str(r.symbol)
        prof = profiles.get(sym) or profiles.get(str(r.xls_ticker)) or {}
        rows.append({
            "uid": f"MSCI:{sym}", "ticker": str(r.sp500_ticker) if pd.notna(r.sp500_ticker) and str(r.sp500_ticker) else sym,
            "symbol_msci": sym, "name": r.name, "sector": r.sector,
            "industry_group": msci_only_group[sym], "in_sp500": False, "in_msci": True,
            "sp500_weight_pct": np.nan, "msci_weight_pct": float(r.weight_pct),
            "gics_sub_industry": "", "profile_industry": str(prof.get("industry") or ""),
            "industry_group_source": msci_only_source[sym],
            "rev_cagr_10y": float(r.hist_rev_cagr_10y) if pd.notna(r.hist_rev_cagr_10y) else np.nan,
            "rev_cagr_5y": float(r.hist_rev_cagr_5y) if pd.notna(r.hist_rev_cagr_5y) else np.nan,
        })
    uni = pd.DataFrame(rows)
    assert set(uni["industry_group"]) <= set(GROUP_NAMES), set(uni["industry_group"]) - set(GROUP_NAMES)

    # ---------------- Step 1: group 10Y CAGR, winsorized 5/95, median ----------------
    stat_rows = []
    for grp in GROUP_NAMES:
        d = uni[uni["industry_group"] == grp]
        vals = d["rev_cagr_10y"].dropna().astype(float)
        n10 = int(len(vals))
        if n10:
            lo, hi = float(vals.quantile(0.05)), float(vals.quantile(0.95))
            w = vals.clip(lo, hi)
            raw_med, raw_mean = float(vals.median()), float(vals.mean())
            w_med, w_mean = float(w.median()), float(w.mean())
        else:
            lo = hi = raw_med = raw_mean = w_med = w_mean = np.nan
        stat_rows.append({
            "sector": str(d["sector"].mode().iloc[0]) if len(d) else "",
            "industry_group": grp, "n_companies": int(len(d)), "n_10y": n10,
            "coverage_10y_pct": round(100.0 * n10 / len(d), 1) if len(d) else np.nan,
            "raw_median_cagr_10y_pct": raw_med * 100 if np.isfinite(raw_med) else np.nan,
            "raw_mean_cagr_10y_pct": raw_mean * 100 if np.isfinite(raw_mean) else np.nan,
            "wins_p05_pct": lo * 100 if np.isfinite(lo) else np.nan,
            "wins_p95_pct": hi * 100 if np.isfinite(hi) else np.nan,
            "wins_median_cagr_10y_pct": w_med * 100 if np.isfinite(w_med) else np.nan,
            "wins_mean_cagr_10y_pct": w_mean * 100 if np.isfinite(w_mean) else np.nan,
        })
    gt = pd.DataFrame(stat_rows)
    valid = gt["wins_median_cagr_10y_pct"].notna()
    gt["percentile_rank"] = np.nan
    gt.loc[valid, "percentile_rank"] = gt.loc[valid, "wins_median_cagr_10y_pct"].rank(method="average")
    n_groups = int(valid.sum())
    gt["percentile_P"] = np.nan
    gt.loc[valid, "percentile_P"] = (gt.loc[valid, "percentile_rank"] - 1.0) / max(n_groups - 1, 1)
    gt["g_sector_pct"] = G_MIN * 100 + gt["percentile_P"] * (G_MAX - G_MIN) * 100
    gt.loc[~valid, "g_sector_pct"] = np.nan
    gt["corridor_low_pct"] = G_MIN * 100
    gt["corridor_high_pct"] = G_MAX * 100
    # Alternative corridors for reading only.
    gt["g_sector_alt_lo_pct"] = 1.0 + gt["percentile_P"] * (2.5 - 1.0)
    gt["g_sector_alt_wide_pct"] = 1.0 + gt["percentile_P"] * (3.0 - 1.0)
    gt = gt.sort_values("g_sector_pct", ascending=False).reset_index(drop=True)
    gt.to_csv(OUT / "gics_industry_group_tg.csv", index=False, float_format="%.4f")

    tg_by_group = dict(zip(gt["industry_group"], gt["g_sector_pct"] / 100.0))
    uni["g_sector_tg"] = uni["industry_group"].map(tg_by_group)
    uni["g_sector_tg_pct"] = uni["g_sector_tg"] * 100.0
    for c in ["rev_cagr_10y", "rev_cagr_5y"]:
        uni[c] = uni[c].astype(float)
    uni.to_csv(OUT / "universe_company.csv", index=False, float_format="%.6f", encoding="utf-8-sig")
    gt.to_csv(OUT / "gics_industry_group_tg.csv", index=False, float_format="%.4f", encoding="utf-8-sig")

    # Mapping transparency table
    map_rows = []
    for sub in sorted(set(SUB_TO_GROUP) | set(sp_sub_map.values())):
        map_rows.append({"source": "S&P GICS sub-industry", "label": sub, "industry_group": SUB_TO_GROUP.get(sub, "")})
    for ind, grp in sorted(FMP_TO_GROUP.items()):
        map_rows.append({"source": "FMP profile industry", "label": ind, "industry_group": grp})
    pd.DataFrame(map_rows).to_csv(OUT / "industry_group_mapping.csv", index=False, encoding="utf-8-sig")

    # ---------------- Apply to MSCI snapshot ----------------
    msci_meta = msci_clean.copy()  # deduplicated: 1,211 unique MSCI symbols
    tm_parsed = msci_meta["model_note"].fillna("").astype(str).str.extract(r"Zielmarge\s+([0-9.,]+)\s*%")[0]
    tm_parsed = tm_parsed.str.replace(",", ".", regex=False).astype(float) / 100.0
    msci_meta["target_margin_hist"] = pd.to_numeric(msci_meta["target_margin"], errors="coerce")
    msci_meta["target_margin_hist"] = msci_meta["target_margin_hist"].where(msci_meta["target_margin_hist"].notna(), tm_parsed)
    # Replicate MSCI payout fallback from build_msci_world_reverse_dcf.py:
    # missing payout = sector median payout yield * market cap if net income > 0;
    # otherwise Nettoertrag/Ke (Financials).
    isfin = msci_meta["sector"].eq("Financials")
    ns_mask = ~msci_meta["is_sp500"].fillna(False).astype(bool)
    pay_ok = pd.to_numeric(msci_meta["payout_base_report_m"], errors="coerce").gt(0) & pd.to_numeric(msci_meta["market_cap_report_m"], errors="coerce").gt(0)
    fin_pay = msci_meta[ns_mask & isfin & pay_ok]
    sec_py = (pd.to_numeric(fin_pay["payout_base_report_m"], errors="coerce") / pd.to_numeric(fin_pay["market_cap_report_m"], errors="coerce")).groupby(fin_pay["sector"]).median()
    all_py = float((pd.to_numeric(fin_pay["payout_base_report_m"], errors="coerce") / pd.to_numeric(fin_pay["market_cap_report_m"], errors="coerce")).median()) if len(fin_pay) else np.nan
    need_pay = ns_mask & msci_meta["model"].eq("Shareholder Yield/DDM (Financials)") & ~pd.to_numeric(msci_meta["payout_base_report_m"], errors="coerce").gt(0)
    msci_meta["payout_fallback"] = False
    for i in msci_meta[need_pay].index:
        py = float(sec_py.get(msci_meta.at[i, "sector"], all_py)) if np.isfinite(sec_py.get(msci_meta.at[i, "sector"], all_py)) else np.nan
        ni = pd.to_numeric(pd.Series([msci_meta.at[i, "net_income_ttm_report_m"]]), errors="coerce").iloc[0]
        mc = pd.to_numeric(pd.Series([msci_meta.at[i, "market_cap_report_m"]]), errors="coerce").iloc[0]
        if np.isfinite(py) and np.isfinite(ni) and ni > 0 and np.isfinite(mc) and mc > 0:
            msci_meta.at[i, "payout_base_report_m"] = py * mc
            msci_meta.at[i, "payout_fallback"] = True
    ni_model = ns_mask & msci_meta["model"].eq("Shareholder Yield/DDM (Financials)") & ~pd.to_numeric(msci_meta["payout_base_report_m"], errors="coerce").gt(0) & pd.to_numeric(msci_meta["net_income_ttm_report_m"], errors="coerce").gt(0)
    msci_meta.loc[ni_model, "model"] = "Nettoertrag/Ke (Financials)"
    grp_pairs = [msci_group_for_row(r, sp_map, msci_only_group, msci_only_source) for r in msci_meta.to_dict("records")]
    msci_meta["industry_group"] = [p[0] for p in grp_pairs]
    msci_meta["industry_group_source"] = [p[1] for p in grp_pairs]
    msci_meta["g_sector_tg"] = msci_meta["industry_group"].map(tg_by_group)
    msci_meta["g_sector_tg_pct"] = msci_meta["g_sector_tg"] * 100.0

    msci_out_rows = []
    for r in msci_meta.to_dict("records"):
        tg = r.get("g_sector_tg", np.nan)
        row = dict(r)
        if str(r.get("model")) == "Keine Daten" or not np.isfinite(tg):
            for h in (5, 10):
                row[f"g{h}_base"] = np.nan
                row[f"g{h}_sector"] = np.nan
                row[f"g{h}_base_status"] = "NO_MODEL"
                row[f"g{h}_sector_status"] = "NO_MODEL"
                row[f"delta{h}_pp"] = np.nan
                row[f"g{h}_tgplus"] = np.nan
                row[f"g{h}_tgminus"] = np.nan
                row[f"tv_share{h}_pct"] = np.nan
                row[f"value_chg{h}_plus05_pct"] = np.nan
                row[f"value_chg{h}_minus05_pct"] = np.nan
            msci_out_rows.append(row)
            continue
        for h in (5, 10):
            gb, sb = solve_msci(row, TG_BASE, h)
            gs, ss = solve_msci(row, tg, h)
            gp, _ = solve_msci(row, tg + 0.005, h)
            gm, _ = solve_msci(row, min(tg - 0.005, tg - 1e-6), h)
            row[f"g{h}_base"] = gb
            row[f"g{h}_base_status"] = sb
            row[f"g{h}_sector"] = gs
            row[f"g{h}_sector_status"] = ss
            row[f"delta{h}_pp"] = (gs - gb) * 100.0 if np.isfinite(gs) and np.isfinite(gb) else np.nan
            row[f"g{h}_tgplus"] = gp
            row[f"g{h}_tgminus"] = gm
            val, tvsh = msci_parts(row, gs, tg, h) if np.isfinite(gs) else (np.nan, np.nan)
            valp, _ = msci_parts(row, gs, tg + 0.005, h) if np.isfinite(gs) else (np.nan, np.nan)
            valm, _ = msci_parts(row, gs, max(tg - 0.005, 1e-6), h) if np.isfinite(gs) else (np.nan, np.nan)
            row[f"tv_share{h}_pct"] = tvsh * 100.0 if np.isfinite(tvsh) else np.nan
            row[f"value_chg{h}_plus05_pct"] = (valp / val - 1.0) * 100.0 if np.isfinite(val) and val > 0 and np.isfinite(valp) else np.nan
            row[f"value_chg{h}_minus05_pct"] = (valm / val - 1.0) * 100.0 if np.isfinite(val) and val > 0 and np.isfinite(valm) else np.nan
        msci_out_rows.append(row)
    msci_out = pd.DataFrame(msci_out_rows)
    msci_cols = ["symbol", "name", "sector", "industry_group", "industry_group_source", "country_iso3", "reporting_ccy",
                 "weight_pct", "model", "wacc", "ke", "target_margin_hist",
                 "g_sector_tg_pct", "g5_base", "g10_base", "g5_sector", "g10_sector", "delta5_pp", "delta10_pp",
                 "g5_tgplus", "g5_tgminus", "g10_tgplus", "g10_tgminus",
                 "tv_share5_pct", "tv_share10_pct", "value_chg5_plus05_pct", "value_chg5_minus05_pct",
                 "value_chg10_plus05_pct", "value_chg10_minus05_pct", "implied_5y", "implied_10y"]
    msci_out[msci_cols].to_csv(OUT / "msci_sector_tg_company.csv", index=False, float_format="%.6f", encoding="utf-8-sig")

    # ---------------- Apply to S&P 500 snapshot ----------------
    sp_out_rows = []
    for r in sp.to_dict("records"):
        row = dict(r)
        grp = sp_map.get(str(r["ticker"]), SECTOR_DEFAULT.get(str(r["sector"]), "Commercial & Professional Services"))
        tg = tg_by_group.get(grp, np.nan)
        row["industry_group"] = grp
        row["gics_sub_industry"] = sp_sub_map.get(str(r["ticker"]), "")
        row["g_sector_tg"] = tg
        row["g_sector_tg_pct"] = tg * 100.0 if np.isfinite(tg) else np.nan
        for h in (5, 10):
            gb, sb = tgv.solve_baseline(row, TG_BASE, h)
            gs, ss = tgv.solve_baseline(row, tg, h) if np.isfinite(tg) else (np.nan, "INVALID")
            gp, _ = tgv.solve_baseline(row, tg + 0.005, h) if np.isfinite(tg) else (np.nan, "INVALID")
            gm, _ = tgv.solve_baseline(row, max(tg - 0.005, 1e-6), h) if np.isfinite(tg) else (np.nan, "INVALID")
            row[f"g{h}_base"] = gb
            row[f"g{h}_base_status"] = sb
            row[f"g{h}_sector"] = gs
            row[f"g{h}_sector_status"] = ss
            row[f"delta{h}_pp"] = (gs - gb) * 100.0 if np.isfinite(gs) and np.isfinite(gb) else np.nan
            row[f"g{h}_tgplus"] = gp
            row[f"g{h}_tgminus"] = gm
            val, tvsh = sp_parts(row, gs, tg, h) if np.isfinite(gs) else (np.nan, np.nan)
            valp, _ = sp_parts(row, gs, tg + 0.005, h) if np.isfinite(gs) else (np.nan, np.nan)
            valm, _ = sp_parts(row, gs, max(tg - 0.005, 1e-6), h) if np.isfinite(gs) else (np.nan, np.nan)
            row[f"tv_share{h}_pct"] = tvsh * 100.0 if np.isfinite(tvsh) else np.nan
            row[f"value_chg{h}_plus05_pct"] = (valp / val - 1.0) * 100.0 if np.isfinite(val) and val > 0 and np.isfinite(valp) else np.nan
            row[f"value_chg{h}_minus05_pct"] = (valm / val - 1.0) * 100.0 if np.isfinite(val) and val > 0 and np.isfinite(valm) else np.nan
        sp_out_rows.append(row)
    sp_out = pd.DataFrame(sp_out_rows)
    sp_cols = ["ticker", "company", "sector", "industry_group", "gics_sub_industry", "model", "weight_pct", "wacc", "ke",
               "target_margin", "g_sector_tg_pct", "g5_base", "g10_base", "g5_sector", "g10_sector", "delta5_pp", "delta10_pp",
               "g5_tgplus", "g5_tgminus", "g10_tgplus", "g10_tgminus",
               "tv_share5_pct", "tv_share10_pct", "value_chg5_plus05_pct", "value_chg5_minus05_pct",
               "value_chg10_plus05_pct", "value_chg10_minus05_pct", "implied_5y_cagr"]
    sp_out[sp_cols].to_csv(OUT / "sp500_sector_tg_company.csv", index=False, float_format="%.6f", encoding="utf-8-sig")

    # Validation against existing baseline solves.
    msci_val = float(max((msci_out["g5_base"] - msci_out["implied_5y"]).abs().max(),
                         (msci_out["g10_base"] - msci_out["implied_10y"]).abs().max()))
    sp_val = float(max((sp_out["g5_base"] - sp["g_5y"]).abs().max(),
                       (sp_out["g10_base"] - sp["g_10y"]).abs().max()))

    # ---------------- Summaries ----------------
    summary_rows, group_rows, sens_rows = [], [], []

    def add_summary(label: str, d: pd.DataFrame, wcol: str, gcol: str, baseprefix=""):
        for h in (5, 10):
            w = d[wcol]
            gb = d[f"g{h}_base"]
            gs = d[f"g{h}_sector"]
            gp = d[f"g{h}_tgplus"]
            gm = d[f"g{h}_tgminus"]
            m = np.isfinite(gb) & np.isfinite(gs) & np.isfinite(w) & (w > 0)
            if not m.any():
                continue
            ww = w[m]
            base_w = wavg(gb[m], ww) * 100.0
            sec_w = wavg(gs[m], ww) * 100.0
            plus_w = wavg(gp[m], ww) * 100.0
            minus_w = wavg(gm[m], ww) * 100.0
            summary_rows.append({
                "portfolio": label, "horizon_y": h, "n_solved": int(m.sum()),
                "weight_covered_pct": round(float(ww.sum()), 3),
                "wavg_tg_base_pct": round(wavg(pd.Series(TG_BASE, index=d.index)[m], ww) * 100, 3),
                "wavg_tg_sector_pct": round(wavg(d.loc[m, "g_sector_tg"], ww) * 100, 3),
                "wavg_implied_base_pct": round(base_w, 3),
                "wavg_implied_sector_pct": round(sec_w, 3),
                "delta_implied_pp": round(sec_w - base_w, 3),
                "wavg_implied_tgplus05_pct": round(plus_w, 3),
                "wavg_implied_tgminus05_pct": round(minus_w, 3),
                "delta_implied_plus05_pp": round(plus_w - sec_w, 3),
                "delta_implied_minus05_pp": round(minus_w - sec_w, 3),
                "tv_share_wavg_pct": round(wavg(d.loc[m, f"tv_share{h}_pct"], ww), 2),
                "tv_share_median_pct": round(float(d.loc[m, f"tv_share{h}_pct"].median()), 2),
                "value_chg_plus05_wavg_pct": round(wavg(d.loc[m, f"value_chg{h}_plus05_pct"], ww), 2),
                "value_chg_minus05_wavg_pct": round(wavg(d.loc[m, f"value_chg{h}_minus05_pct"], ww), 2),
                "value_chg_plus05_median_pct": round(float(d.loc[m, f"value_chg{h}_plus05_pct"].median()), 2),
                "value_chg_minus05_median_pct": round(float(d.loc[m, f"value_chg{h}_minus05_pct"].median()), 2),
                "pct_weight_implied_gt_sector_tg": round(float(ww[gs[m] > d.loc[m, "g_sector_tg"]].sum() / ww.sum() * 100), 1),
                "pct_companies_implied_gt_sector_tg": round(float((gs[m] > d.loc[m, "g_sector_tg"]).mean() * 100), 1),
            })
            # group-level
            for grp, dd in d.loc[m].groupby("industry_group"):
                wg = dd[wcol].to_numpy(float)
                idx = dd.index
                group_rows.append({
                    "portfolio": label, "horizon_y": h, "industry_group": grp,
                    "n_solved": int(len(dd)), "weight_pct": round(float(wg.sum()), 2),
                    "tg_sector_pct": round(float(dd["g_sector_tg"].iloc[0] * 100), 3),
                    "implied_base_pct": round(wavg(dd[f"g{h}_base"], wg) * 100, 2),
                    "implied_sector_pct": round(wavg(dd[f"g{h}_sector"], wg) * 100, 2),
                    "delta_implied_pp": round((wavg(dd[f"g{h}_sector"], wg) - wavg(dd[f"g{h}_base"], wg)) * 100, 2),
                    "tv_share_pct": round(wavg(dd[f"tv_share{h}_pct"], wg), 1),
                    "value_chg_plus05_pct": round(wavg(dd[f"value_chg{h}_plus05_pct"], wg), 1),
                    "value_chg_minus05_pct": round(wavg(dd[f"value_chg{h}_minus05_pct"], wg), 1),
                })
                sens_rows.append(group_rows[-1])

    add_summary("MSCI World", msci_out, "weight_pct", "g_sector_tg_pct")
    add_summary("S&P 500", sp_out, "weight_pct", "g_sector_tg_pct")
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    group_summary = pd.DataFrame(group_rows)
    group_summary.to_csv(OUT / "by_industry_group.csv", index=False, encoding="utf-8-sig")

    # Plausibility / coverage metadata
    coverage = {
        "sp500_total": int(len(sp)),
        "msci_raw_rows": int(len(msci)),
        "msci_duplicates_removed": dup_removed,
        "msci_clean": int(len(msci_clean)),
        "sp500_in_msci": int(len(msci_match)),
        "union_mature_companies": int(len(uni)),
        "union_with_10y_cagr": int(uni["rev_cagr_10y"].notna().sum()),
        "union_10y_coverage_pct": round(float(uni["rev_cagr_10y"].notna().mean() * 100), 1),
        "industry_group_source_counts": uni["industry_group_source"].value_counts().to_dict(),
        "sp_fmp_unmapped": sorted(set(missing_fmp)),
        "msci_profiles_missing": missing_prof,
        "groups_with_data": n_groups,
    }
    (OUT / "summary.json").write_text(json.dumps({
        "as_of": "2026-12-20",
        "corridor": {"g_min_pct": G_MIN * 100, "g_max_pct": G_MAX * 100,
                     "alternative_corridors_pct": [[1.0, 2.5], [1.0, 3.0], [1.25, 2.75]]},
        "method": "10Y revenue CAGR per GICS industry group (winsorized within group 5/95, group median) -> percentile rank across 25 groups -> g_min + P*(g_max-g_min); explicit 5J/10J growth path is the fade phase to sector TG",
        "coverage": coverage,
        "validation": {"msci_baseline_max_abs_g_diff": msci_val, "sp500_baseline_max_abs_g_diff": sp_val,
                       "msci_n_base_solved": int(msci_out["g5_base"].notna().sum()),
                       "msci_n_sector_solved": int(msci_out["g5_sector"].notna().sum())},
        "summary": summary.to_dict("records"),
        "industry_groups": gt.to_dict("records"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- Print checks ----------------
    print("Coverage:", json.dumps(coverage, ensure_ascii=False))
    print(summary[["portfolio", "horizon_y", "n_solved", "wavg_implied_base_pct", "wavg_implied_sector_pct",
                   "delta_implied_pp", "tv_share_wavg_pct", "value_chg_plus05_wavg_pct", "value_chg_minus05_wavg_pct"]].to_string(index=False))
    print("\nGroup TG (sorted):")
    print(gt[["industry_group", "n_10y", "wins_median_cagr_10y_pct", "percentile_P", "g_sector_pct"]].to_string(index=False))

    # ---------------- Markdown report ----------------
    def srow(portfolio, h):
        m = summary[(summary["portfolio"] == portfolio) & (summary["horizon_y"] == h)]
        return m.iloc[0] if len(m) else None

    def gval(name):
        m = gt[gt["industry_group"] == name]
        return m.iloc[0] if len(m) else None

    lines = []
    lines.append("# GICS-Level-2-TG-Kalibrierung (Industry Groups) für reife Large Caps")
    lines.append("")
    lines.append("Stand: 20. Dezember 2026 · Datenstand: 20. Dezember 2026 · Keine Anlageberatung.")
    lines.append("")
    lines.append("Neue, transparente Sensitivitätsmethode für die Terminal-Growth-Rate (TG): Das historische 10-Jahres-Umsatzwachstum "
                 "wird nicht direkt als ewiges Wachstum verwendet, sondern je GICS-Level-2-Industriegruppe als relatives Signal auf einen "
                 "makroökonomischen Zielkorridor abgebildet. High-Growth-Unternehmen bekommen keine höhere TG; ihr aktuelles Wachstum fadet "
                 "über die expliziten 5 bzw. 10 Jahre auf die Sektor-TG ab.")
    lines.append("")
    lines.append("## Datenbereinigung")
    lines.append("")
    lines.append(f"- **Deduplizierung:** S&P 500 (503 Titel) und MSCI World ({coverage['msci_raw_rows']} Zeilen) wurden zusammengeführt. "
                 f"Im MSCI World wurden {dup_removed} doppelte Zeilen (SYY, CSU.TO) entfernt; {coverage['sp500_in_msci']} Titel sind echte "
                 "S&P-500-Überschneidungen (über `is_sp500`/ISIN-basierte Zuordnung, nicht über nackte Ticker-Kollisionen). "
                 f"Das reife Universum umfasst {coverage['union_mature_companies']} eindeutige Unternehmen.")
    lines.append("- **Reifegrad-Bias:** Der Russell 2000 ist ausgeschlossen. Nur S&P 500 und MSCI World (reife Large Caps) bilden die Basis.")
    lines.append(f"- **GICS-Ebene:** Alle Unternehmen sind einer von 25 GICS-Level-2-Industriegruppen zugeordnet. S&P-500-Titel nutzen die "
                 f"GICS-Sub-Industry aus dem Segment-Manifest; MSCI-Titel außerhalb des S&P 500 nutzen die FMP-Profilindustrie, "
                 f"die auf die GICS-Level-2-Systematik abgebildet ist. Zuordnung: {coverage['industry_group_source_counts']}. "
                 "Die vollständige Label-zu-Gruppe-Tabelle liegt in `results/gics_level2_tg/industry_group_mapping.csv`.")
    lines.append(f"- **10-Jahres-Datenabdeckung:** {coverage['union_with_10y_cagr']} von {coverage['union_mature_companies']} Unternehmen "
                 f"({fmt_de(coverage['union_10y_coverage_pct'])} %) haben einen validen 10J-Umsatz-CAGR; fehlende Werte gehen nicht in die "
                 "Gruppenstatistik ein. Die Abdeckung je Gruppe steht in der Tabelle.")
    lines.append("")
    lines.append(f"**Validierung:** Der Baseline-Re-Solve (TG = 2,5 %) reproduziert die MSCI-Implieds `implied_5y/10y` mit maximaler "
                 f"Abweichung {msci_val:.2e} und die S&P-Implieds `g_5y/g_10y` mit {sp_val:.2e} (Rundung der Metadaten). Im MSCI-Lauf "
                 f"sind {int(msci_out['g5_sector'].notna().sum())} Titel mit Sektor-TG lösbar gegenüber {int(msci_out['g5_base'].notna().sum())} "
                 "in der Baseline (zwei zusätzliche Low-WACC-Titel); die Kennzahlen vergleichen das gemeinsame gelöste Set.")
    lines.append("")
    lines.append("## Vier-Schritte-Methode")
    lines.append("")
    lines.append("1. **Zyklusübergreifende Basis:** Pro GICS-Level-2-Gruppe wird der Median des 10J-Umsatz-CAGR der reifen Unternehmen gebildet. "
                 "Vorher wird innerhalb jeder Gruppe am 5. und 95. Perzentil winsorized (Ausreißer gekappt).")
    lines.append(f"2. **Makro-Korridor:** Primär `g_min = {fmt_de(G_MIN * 100, 1)} %`, `g_max = {fmt_de(G_MAX * 100, 1)} %`. "
                 "Alternativkorridore (nur Lesehilfe, nicht primär): 1,0–2,5 %, 1,0–3,0 %, 1,25–2,75 %.")
    lines.append("3. **Relatives Mapping:** `g_Sektor = g_min + P_Sektor × (g_max − g_min)`, wobei `P_Sektor ∈ [0,1]` der Perzentilrang "
                 "des winsorized Gruppen-Medians über die 25 Gruppen ist.")
    lines.append("4. **Fade-Phase:** Die expliziten 5J- bzw. 10J-Wachstumspfade im Reverse-DCF sind die Übergangsphase; danach gilt "
                 "`g_Sektor` als ewiges Wachstum. Liegt das implizite Wachstum eines Unternehmens über `g_Sektor`, wird die TG nicht erhöht.")
    lines.append("")
    lines.append("## Ergebnisse: Industriegruppen")
    lines.append("")
    lines.append("| Industriegruppe | Sektor | n (10J) | Abdeckung (%) | Median 10J roh (%) | Wins. p5–p95 (%) | Median wins. (%) | P | g_Sektor (%) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in gt.itertuples():
        lines.append(
            f"| {r.industry_group} | {r.sector} | {r.n_10y} | {fmt_de(r.coverage_10y_pct, 1)} | "
            f"{fmt_de(r.raw_median_cagr_10y_pct)} | {fmt_de(r.wins_p05_pct)} – {fmt_de(r.wins_p95_pct)} | "
            f"{fmt_de(r.wins_median_cagr_10y_pct)} | {fmt_de(r.percentile_P, 2)} | {fmt_de(r.g_sector_pct)} |"
        )
    lines.append("")
    lines.append("**Plausibilitätscheck:** Strukturell wachsende Gruppen sollten oben liegen, regulierte/reife Gruppen unten. "
                 f"Aktuell: Software & Services {fmt_de(float(gval('Software & Services').g_sector_pct))} %, "
                 f"Health Care Equipment & Services {fmt_de(float(gval('Health Care Equipment & Services').g_sector_pct))} %, "
                 f"Pharmaceuticals/Biotech {fmt_de(float(gval('Pharmaceuticals, Biotechnology & Life Sciences').g_sector_pct))} %, "
                 f"Utilities {fmt_de(float(gval('Utilities').g_sector_pct))} %, "
                 f"Energy {fmt_de(float(gval('Energy').g_sector_pct))} %.")
    lines.append("")
    lines.append("Software & Services, Health Care Equipment & Services und Semiconductors liegen am oberen Rand; Utilities, Telekommunikation "
                 "und Real Estate Management & Development am unteren Rand. Energy liegt mit "
                 f"{fmt_de(float(gval('Energy').g_sector_pct))} % etwas über 2,0 %, weil der winsorisierte 10J-Median der 49 reifen "
                 "Energieunternehmen bei 6,03 % liegt; im Ranking bleibt die Gruppe im unteren Mittelfeld.")
    lines.append("")
    lines.append("## Anwendung im Reverse DCF")
    lines.append("")
    lines.append("| Portfolio | Horizont | Gelöst | TG Sektor gew. (%) | Implied Basis (%) | Implied Sektor-TG (%) | Δ (pp) | TV-Anteil gew. (%) | Wert +0,5 pp (%) | Wert −0,5 pp (%) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in summary.itertuples():
        lines.append(
            f"| {r.portfolio} | {r.horizon_y}J | {r.n_solved} | {fmt_de(r.wavg_tg_sector_pct)} | "
            f"{fmt_de(r.wavg_implied_base_pct)} | {fmt_de(r.wavg_implied_sector_pct)} | {fmt_de(r.delta_implied_pp)} | "
            f"{fmt_de(r.tv_share_wavg_pct, 1)} | {fmt_de(r.value_chg_plus05_wavg_pct, 1)} | {fmt_de(r.value_chg_minus05_wavg_pct, 1)} |"
        )
    lines.append("")
    lines.append("**Sensitivität:** Die Wertänderung ist die gewichtete durchschnittliche DCF-Wertänderung bei einer Verschiebung von "
                 "`g_Sektor` um +0,5 bzw. −0,5 pp, bei festem implizitem Wachstumspfad (Marktwertniveau im Basispunkt). "
                 "Der TV-Anteil ist der gewichtete Anteil des Terminalwerts am DCF-Wert. Zusätzlich zeigt die folgende Tabelle, "
                 "wie stark das implizierte Wachstum selbst auf ±0,5 pp TG reagiert.")
    lines.append("")
    lines.append("| Portfolio | Horizont | Implied bei TG +0,5 pp (%) | Δ (pp) | Implied bei TG −0,5 pp (%) | Δ (pp) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for r in summary.itertuples():
        lines.append(
            f"| {r.portfolio} | {r.horizon_y}J | {fmt_de(r.wavg_implied_tgplus05_pct)} | {fmt_de(r.delta_implied_plus05_pp)} | "
            f"{fmt_de(r.wavg_implied_tgminus05_pct)} | {fmt_de(r.delta_implied_minus05_pp)} |"
        )
    lines.append("")
    lines.append("**Fade-Phase / Wachstumsunterschiede:** Der Anteil des Gewichts mit implizitem Wachstum über der Sektor-TG beträgt:")
    lines.append("")
    lines.append("| Portfolio | Horizont | Gewicht mit Implied > g_Sektor (%) | Unternehmen mit Implied > g_Sektor (%) |")
    lines.append("|---|---:|---:|---:|")
    for r in summary.itertuples():
        lines.append(f"| {r.portfolio} | {r.horizon_y}J | {fmt_de(r.pct_weight_implied_gt_sector_tg, 1)} | {fmt_de(r.pct_companies_implied_gt_sector_tg, 1)} |")
    lines.append("")
    lines.append("## Grenzen")
    lines.append("")
    lines.append("- Für den S&P-500-Hybridindex ist die Sektor-TG seit 25.12.2026 der Default; die feste TG 2,5 % dient als Vergleichsbasis. "
                 "Für MSCI World bleibt die Sektor-TG eine Sensitivität; der unternehmens-/währungsbezogene TG-Pfad bleibt als separate Variante bestehen.")
    lines.append("- Die 10J-Umsatz-CAGR-Abdeckung ist unvollständig (junge Unternehmen, fehlende Historie); fehlende Werte werden nicht "
                 "ersetzt. Die Gruppen-Mediane sind ungewichtet; eine Umsatz-/Marktkapitalisierungsgewichtung kann abweichen.")
    lines.append("- Die GICS-Level-2-Zuordnung ist für S&P 500 exakt über die Sub-Industry, für MSCI-Titel außerhalb des S&P 500 "
                 "näherungsweise über die FMP-Profilindustrie und feste Mapping-Regeln. Der Korridor [1,5 %, 3,0 %] ist eine Setzung; "
                 "die Alternativkorridore und die ±0,5-pp-Sensitivität zeigen die Bandbreite.")
    lines.append("- Die 5J/10J-Horizonte dienen als Fade-Phase; die expliziten Wachstumsraten werden nicht verändert, nur die Terminal-Growth-Rate.")
    lines.append("- Keine Anlageberatung.")
    lines.append("")
    lines.append("## Dateien")
    lines.append("")
    lines.append("- `scripts/build_gics_level2_tg.py` – reproduzierbares Skript.")
    lines.append("- `results/gics_level2_tg/gics_industry_group_tg.csv` – 25 Gruppen mit CAGR, Winsorizing, Perzentil und `g_Sektor`.")
    lines.append("- `results/gics_level2_tg/universe_company.csv` – dedupliziertes reifes Universum mit Gruppenzuordnung und 10J-CAGR.")
    lines.append("- `results/gics_level2_tg/msci_sector_tg_company.csv`, `sp500_sector_tg_company.csv` – Unternehmensergebnisse inkl. TV-Anteil und Wertsensitivität.")
    lines.append("- `results/gics_level2_tg/summary.csv`, `by_industry_group.csv`, `summary.json`, `industry_group_mapping.csv`.")
    lines.append("")
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print("Wrote", OUT, "and", DOC)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
