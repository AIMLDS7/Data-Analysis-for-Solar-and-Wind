"""Hybrid solar-wind complementarity, seasonal deficit/storage analysis, and DCF LCOE modeling.

References:
- Beluco, de Souza & Krenzinger (2008), Renewable Energy 33(12), 2639-2645 (complementarity index)
- IRENA / NREL Annual Technology Baseline (ATB) standard DCF LCOE formulation
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from solar_wind.constants import MONTH_COLS
from solar_wind.io import to_monthly_wide
from solar_wind.solar import assess_solar_resource
from solar_wind.stats import deseasonalize_monthly
from solar_wind.wind import assess_wind_resource


@dataclass(frozen=True)
class ComplementarityAssessment:
    """Solar-wind complementarity and hybrid portfolio optimization results."""

    city: str
    n_months: int
    raw_pearson_r: float
    raw_spearman_rho: float
    raw_kendall_tau: float
    deseasonalized_pearson_r: float
    beluco_time_index_kt: float
    optimal_solar_share_min_cv: float
    standalone_solar_cv_pct: float
    standalone_wind_cv_pct: float
    optimal_hybrid_cv_pct: float
    variance_reduction_vs_best_pct: float
    solar_deficit_months_max: float
    wind_deficit_months_max: float
    hybrid_deficit_months_max: float
    mix_sweep: pd.DataFrame
    pareto_frontier: pd.DataFrame
    monthly_normalized: pd.DataFrame


@dataclass(frozen=True)
class LCOEResult:
    """Discounted cash-flow Levelized Cost of Energy (LCOE) calculation."""

    technology: str
    capex_per_kw: float
    opex_per_kw_yr: float
    wacc: float
    lifetime_years: int
    capacity_factor: float
    degradation_rate: float
    annual_energy_kwh_per_kw_yr1: float
    crf: float
    lcoe_per_mwh: float


def _max_cumulative_deficit(norm_series: np.ndarray, load_level: float = 1.0) -> float:
    """Max cumulative shortfall (in months of mean demand) on a repeated 2-cycle loop."""
    if len(norm_series) == 0:
        return 0.0
    # Tile twice so deficits wrapping Dec->Jan are accurately captured (circular storage buffer).
    balance = np.tile(norm_series - load_level, 2)
    deficit = 0.0
    max_def = 0.0
    for delta in balance:
        deficit = min(0.0, deficit + float(delta))
        max_def = min(max_def, deficit)
    return float(-max_def)


def _pareto_minimize(df: pd.DataFrame, x_col: str, y_col: str) -> pd.DataFrame:
    """Return non-dominated rows minimizing both ``x_col`` and ``y_col``."""
    if df.empty:
        return df.copy()
    ordered = df.sort_values([x_col, y_col]).reset_index(drop=True)
    best_y = float("inf")
    keep: list[int] = []
    for idx, row in ordered.iterrows():
        y_val = float(row[y_col])
        if y_val < best_y - 1e-12:
            keep.append(int(idx))
            best_y = y_val
    return ordered.iloc[keep].reset_index(drop=True)


def assess_hybrid_complementarity(
    df: pd.DataFrame,
    city: str,
    *,
    latitude_deg: float | None = None,
    deficit_threshold: float = 0.80,
) -> ComplementarityAssessment:
    """Evaluate monthly & interannual solar-wind complementarity and optimal hybrid mix."""
    wide_m = to_monthly_wide(df)
    if not {"ALLSKY_SFC_SW_DWN", "WS50M"}.issubset(wide_m.columns):
        raise ValueError("Dataset must contain both 'ALLSKY_SFC_SW_DWN' and 'WS50M'.")

    pair = wide_m[["ALLSKY_SFC_SW_DWN", "WS50M"]].dropna()
    if len(pair) < 24:
        raise ValueError("Need at least 24 overlapping months for hybrid complementarity analysis.")

    # Use physical PV yield and wind power proxies when latitude is available; fall back to GHI / v^3.
    solar_proxy_label = "Solar_Norm"
    wind_proxy_label = "Wind_Norm"
    try:
        sol_res = assess_solar_resource(df, city=city, latitude_deg=latitude_deg)
        sol_mo = sol_res.monthly_profile.set_index("Month")["PV_Yield_kWh_kWp"]
        sol_mean_by_m = {i + 1: float(sol_mo.loc[m]) for i, m in enumerate(MONTH_COLS)}
        wind_res = assess_wind_resource(df, city=city)
        wind_mo = wind_res.monthly_profile.set_index("Month")["WPD_Hub_W_m2"]
        wind_mean_by_m = {i + 1: float(wind_mo.loc[m]) for i, m in enumerate(MONTH_COLS)}
        # Scale observed monthly GHI and WS50M^3 onto the physical monthly climatology basis.
        sol_raw = pair["ALLSKY_SFC_SW_DWN"].to_numpy(dtype=float)
        ghi_mo_mean = pair["ALLSKY_SFC_SW_DWN"].groupby(pair.index.month).mean()
        sol_gen = sol_raw * np.array([sol_mean_by_m[m] / max(float(ghi_mo_mean[m]), 1e-6) for m in pair.index.month])

        w3_raw = pair["WS50M"].to_numpy(dtype=float) ** 3
        w3_mo_mean = pd.Series(w3_raw, index=pair.index).groupby(pair.index.month).mean()
        wind_gen = w3_raw * np.array([wind_mean_by_m[m] / max(float(w3_mo_mean[m]), 1e-6) for m in pair.index.month])
    except ValueError:
        sol_gen = pair["ALLSKY_SFC_SW_DWN"].to_numpy(dtype=float)
        wind_gen = pair["WS50M"].to_numpy(dtype=float) ** 3

    sol_norm = sol_gen / float(np.mean(sol_gen))
    wind_norm = wind_gen / float(np.mean(wind_gen))

    norm_df = pd.DataFrame({solar_proxy_label: sol_norm, wind_proxy_label: wind_norm}, index=pair.index)
    raw_r = float(scipy_stats.pearsonr(sol_norm, wind_norm).statistic)
    raw_rho = float(scipy_stats.spearmanr(sol_norm, wind_norm).statistic)
    raw_tau = float(scipy_stats.kendalltau(sol_norm, wind_norm).statistic)

    deseas = deseasonalize_monthly(norm_df).dropna()
    deseas_r = float(scipy_stats.pearsonr(deseas[solar_proxy_label], deseas[wind_proxy_label]).statistic)

    # Monthly climatology normalized vectors (12 months).
    mo_clim = norm_df.groupby(norm_df.index.month).mean()
    s_clim = mo_clim[solar_proxy_label].to_numpy(dtype=float)
    w_clim = mo_clim[wind_proxy_label].to_numpy(dtype=float)
    # Beluco-inspired seasonal time-complementarity index kappa_t in [0, 1]
    # based on phase lag between peak solar and peak wind months: |d_s - d_w| / 6.
    peak_s = int(np.argmax(s_clim))
    peak_w = int(np.argmax(w_clim))
    raw_lag = abs(peak_s - peak_w)
    circular_lag = min(raw_lag, 12 - raw_lag)
    kappa_t = float(circular_lag / 6.0)

    # Portfolio weight sweep w in [0, 1] (solar share).
    weights = np.linspace(0.0, 1.0, 101)
    sweep_rows: list[dict[str, object]] = []
    for w in weights:
        hybrid = w * sol_norm + (1.0 - w) * wind_norm
        h_std = float(np.std(hybrid, ddof=1))
        h_cv = h_std * 100.0  # mean is 1.0
        deficit_prob = float(np.mean(hybrid < deficit_threshold)) * 100.0
        h_clim = w * s_clim + (1.0 - w) * w_clim
        max_def_mo = _max_cumulative_deficit(h_clim, load_level=1.0)
        sweep_rows.append(
            {
                "Solar_Share": float(w),
                "Wind_Share": float(1.0 - w),
                "Portfolio_CV_pct": h_cv,
                "Deficit_Freq_pct": deficit_prob,
                "Max_Seasonal_Deficit_Months": max_def_mo,
            }
        )

    sweep_df = pd.DataFrame(sweep_rows)
    opt_row = sweep_df.loc[sweep_df["Portfolio_CV_pct"].idxmin()]
    best_standalone_cv = min(
        float(np.std(sol_norm, ddof=1)) * 100.0,
        float(np.std(wind_norm, ddof=1)) * 100.0,
    )
    opt_cv = float(opt_row["Portfolio_CV_pct"])
    var_red = (1.0 - (opt_cv**2) / (best_standalone_cv**2)) * 100.0 if best_standalone_cv > 0 else 0.0

    pareto = _pareto_minimize(sweep_df, "Portfolio_CV_pct", "Max_Seasonal_Deficit_Months")

    monthly_norm = pd.DataFrame(
        {
            "Month": [MONTH_COLS[m - 1] for m in mo_clim.index],
            "Solar_Norm": s_clim,
            "Wind_Norm": w_clim,
            "Optimal_Hybrid_Norm": (
                float(opt_row["Solar_Share"]) * s_clim + float(opt_row["Wind_Share"]) * w_clim
            ),
        }
    )

    return ComplementarityAssessment(
        city=city,
        n_months=len(pair),
        raw_pearson_r=raw_r,
        raw_spearman_rho=raw_rho,
        raw_kendall_tau=raw_tau,
        deseasonalized_pearson_r=deseas_r,
        beluco_time_index_kt=kappa_t,
        optimal_solar_share_min_cv=float(opt_row["Solar_Share"]),
        standalone_solar_cv_pct=float(np.std(sol_norm, ddof=1)) * 100.0,
        standalone_wind_cv_pct=float(np.std(wind_norm, ddof=1)) * 100.0,
        optimal_hybrid_cv_pct=opt_cv,
        variance_reduction_vs_best_pct=float(var_red),
        solar_deficit_months_max=_max_cumulative_deficit(s_clim, load_level=1.0),
        wind_deficit_months_max=_max_cumulative_deficit(w_clim, load_level=1.0),
        hybrid_deficit_months_max=float(opt_row["Max_Seasonal_Deficit_Months"]),
        mix_sweep=sweep_df,
        pareto_frontier=pareto,
        monthly_normalized=monthly_norm,
    )


def compute_lcoe(
    *,
    capex_per_kw: float,
    opex_per_kw_yr: float,
    wacc: float,
    lifetime_years: int,
    capacity_factor: float,
    degradation_rate: float = 0.005,
    technology: str = "generic",
) -> LCOEResult:
    """Compute real discounted cash-flow LCOE (currency/MWh)."""
    if capex_per_kw < 0 or opex_per_kw_yr < 0:
        raise ValueError("CAPEX and OPEX must be non-negative.")
    if wacc < 0:
        raise ValueError("WACC must be non-negative.")
    if lifetime_years < 1:
        raise ValueError("lifetime_years must be at least 1.")
    if not (0.0 < capacity_factor <= 1.0):
        raise ValueError("capacity_factor must be in (0, 1].")
    if not (0.0 <= degradation_rate < 0.2):
        raise ValueError("degradation_rate must be in [0, 0.2).")

    t = np.arange(1, lifetime_years + 1, dtype=float)
    disc = (1.0 + wacc) ** t
    e_yr1 = capacity_factor * 8760.0  # kWh / kW / yr
    e_series = e_yr1 * ((1.0 - degradation_rate) ** (t - 1.0))

    pv_cost = capex_per_kw + float(np.sum(opex_per_kw_yr / disc))
    pv_energy_mwh = float(np.sum((e_series / 1000.0) / disc))

    crf = (
        (wacc * (1.0 + wacc) ** lifetime_years) / ((1.0 + wacc) ** lifetime_years - 1.0)
        if wacc > 0.0
        else 1.0 / lifetime_years
    )
    lcoe = pv_cost / pv_energy_mwh
    return LCOEResult(
        technology=technology,
        capex_per_kw=capex_per_kw,
        opex_per_kw_yr=opex_per_kw_yr,
        wacc=wacc,
        lifetime_years=lifetime_years,
        capacity_factor=capacity_factor,
        degradation_rate=degradation_rate,
        annual_energy_kwh_per_kw_yr1=e_yr1,
        crf=float(crf),
        lcoe_per_mwh=float(lcoe),
    )


def lcoe_sensitivity_tornado(
    *,
    capex_per_kw: float,
    opex_per_kw_yr: float,
    wacc: float,
    lifetime_years: int,
    capacity_factor: float,
    degradation_rate: float = 0.005,
    rel_swing: float = 0.20,
    technology: str = "generic",
) -> pd.DataFrame:
    """One-at-a-time ±``rel_swing`` sensitivity table sorted by LCOE swing (Tornado plot ready)."""
    base = compute_lcoe(
        capex_per_kw=capex_per_kw,
        opex_per_kw_yr=opex_per_kw_yr,
        wacc=wacc,
        lifetime_years=lifetime_years,
        capacity_factor=capacity_factor,
        degradation_rate=degradation_rate,
        technology=technology,
    ).lcoe_per_mwh

    params = {
        "capex_per_kw": (capex_per_kw * (1.0 - rel_swing), capex_per_kw * (1.0 + rel_swing)),
        "opex_per_kw_yr": (opex_per_kw_yr * (1.0 - rel_swing), opex_per_kw_yr * (1.0 + rel_swing)),
        "wacc": (max(0.0, wacc * (1.0 - rel_swing)), wacc * (1.0 + rel_swing)),
        "capacity_factor": (
            max(0.01, capacity_factor * (1.0 - rel_swing)),
            min(1.0, capacity_factor * (1.0 + rel_swing)),
        ),
        "lifetime_years": (
            max(5, int(round(lifetime_years * (1.0 - rel_swing)))),
            int(round(lifetime_years * (1.0 + rel_swing))),
        ),
        "degradation_rate": (
            max(0.0, degradation_rate * (1.0 - rel_swing)),
            min(0.15, degradation_rate * (1.0 + rel_swing)),
        ),
    }

    base_kwargs: dict[str, float | int | str] = {
        "capex_per_kw": capex_per_kw,
        "opex_per_kw_yr": opex_per_kw_yr,
        "wacc": wacc,
        "lifetime_years": lifetime_years,
        "capacity_factor": capacity_factor,
        "degradation_rate": degradation_rate,
        "technology": technology,
    }

    rows: list[dict[str, object]] = []
    for name, (lo_val, hi_val) in params.items():
        kw_lo = dict(base_kwargs)
        kw_lo[name] = lo_val
        kw_hi = dict(base_kwargs)
        kw_hi[name] = hi_val
        lcoe_lo = compute_lcoe(**kw_lo).lcoe_per_mwh  # type: ignore[arg-type]
        lcoe_hi = compute_lcoe(**kw_hi).lcoe_per_mwh  # type: ignore[arg-type]
        rows.append(
            {
                "Parameter": name,
                "Low_Input": lo_val,
                "High_Input": hi_val,
                "Base_LCOE": base,
                "LCOE_at_Low": lcoe_lo,
                "LCOE_at_High": lcoe_hi,
                "Swing": abs(lcoe_hi - lcoe_lo),
            }
        )
    return pd.DataFrame(rows).sort_values("Swing", ascending=False).reset_index(drop=True)
