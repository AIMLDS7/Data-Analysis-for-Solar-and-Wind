"""Solar resource assessment: solar geometry, clearness index, POA transposition, NOCT PV yield.

References:
- Duffie, Beckman & Blair (2020), *Solar Engineering of Thermal Processes* (5th ed.)
- Allen et al. (1998), FAO Irrigation and Drainage Paper 56 (Eqs. 21-25, extraterrestrial H0)
- Erbs, Klein & Duffie (1982), Solar Energy 28(4), 293-302 (diffuse fraction correlation)
- Liu & Jordan (1960), Solar Energy 4(3), 1-19 (isotropic sky transposition)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from solar_wind.constants import (
    DAYS_IN_MONTH_NON_LEAP,
    MJ_PER_KWH,
    MONTH_COLS,
    SOLAR_CONSTANT_MJ_M2_MIN,
)
from solar_wind.io import get_metadata, resolve_site_coords, to_monthly_wide

# Representative mid-month day-of-year (Klein 1977 / Duffie & Beckman Table 1.6.1)
TYPICAL_MONTH_DOY: tuple[int, ...] = (17, 47, 75, 105, 135, 162, 198, 228, 258, 288, 318, 344)


@dataclass(frozen=True)
class SolarResourceAssessment:
    """Complete Master's-level solar resource and PV yield assessment bundle."""

    city: str
    latitude_deg: float
    elevation_m: float
    albedo: float
    optimal_tilt_deg: float
    summer_tilt_deg: float
    winter_tilt_deg: float
    annual_ghi_kwh_m2: float
    annual_poa_opt_kwh_m2: float
    tilt_gain_pct: float
    mean_clearness_index_kt: float
    mean_diffuse_fraction_kd: float
    noct_c: float
    temp_coeff_per_c: float
    mean_cell_temp_c: float
    mean_thermal_derate_pct: float
    system_loss_fraction: float
    performance_ratio: float
    specific_yield_kwh_kwp_yr: float
    capacity_factor: float
    interannual_cv_pct: float
    p50_yield_kwh_kwp_yr: float
    p75_yield_kwh_kwp_yr: float
    p90_yield_kwh_kwp_yr: float
    p99_yield_kwh_kwp_yr: float
    monthly_profile: pd.DataFrame
    annual_yields: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


def _solar_declination_and_dr(day_of_year: int | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.asarray(day_of_year, dtype=float)
    b = 2.0 * np.pi / 365.0
    delta = 0.409 * np.sin(b * n - 1.39)  # FAO-56 Eq. 24 (radians)
    d_r = 1.0 + 0.033 * np.cos(b * n)  # FAO-56 Eq. 23
    return delta, d_r


def day_length_hours(latitude_deg: float, day_of_year: int | np.ndarray) -> float | np.ndarray:
    """Compute astronomical day length (hours) for latitude and day-of-year."""
    phi = np.deg2rad(latitude_deg)
    delta, _ = _solar_declination_and_dr(day_of_year)
    x = np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0)
    ws = np.arccos(x)
    dl = (24.0 / np.pi) * ws
    return float(dl) if np.ndim(day_of_year) == 0 else dl


def extraterrestrial_daily_ghi(
    latitude_deg: float,
    day_of_year: int | np.ndarray,
) -> float | np.ndarray:
    """Daily extraterrestrial horizontal irradiation ``H0`` in ``kW-hr/m²/day`` (FAO-56 Eq. 21)."""
    if not (-90.0 <= latitude_deg <= 90.0):
        raise ValueError("latitude_deg must be in [-90, 90].")
    phi = np.deg2rad(latitude_deg)
    delta, d_r = _solar_declination_and_dr(day_of_year)
    x = np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0)
    ws = np.arccos(x)
    # FAO-56 yields MJ/m²/day; divide by 3.6 to get kW-hr/m²/day.
    h0_mj = (
        (24.0 * 60.0 / np.pi)
        * SOLAR_CONSTANT_MJ_M2_MIN
        * d_r
        * (ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws))
    )
    h0_kwh = np.maximum(h0_mj / MJ_PER_KWH, 0.0)
    return float(h0_kwh) if np.ndim(day_of_year) == 0 else h0_kwh


def erbs_diffuse_fraction(kt: float | np.ndarray) -> float | np.ndarray:
    """Erbs, Klein & Duffie (1982) monthly-average daily diffuse fraction ``Kd = Hd / H``."""
    k = np.clip(np.asarray(kt, dtype=float), 0.0, 1.0)
    # Standard monthly-average daily correlation (Duffie & Beckman Eq. 2.11.2, simplified ws>=81.4° branch)
    kd = 1.311 - 3.022 * k + 3.427 * (k**2) - 1.821 * (k**3)
    kd = np.where(k <= 0.22, 1.0 - 0.09 * k, kd)
    kd = np.where(k >= 0.80, 0.165, kd)
    kd = np.clip(kd, 0.0, 1.0)
    return float(kd) if np.ndim(kt) == 0 else kd


def compute_poa_irradiance(
    ghi_kwh_m2_day: float | np.ndarray,
    latitude_deg: float,
    tilt_deg: float,
    month: int | np.ndarray,
    *,
    albedo: float = 0.20,
) -> float | np.ndarray:
    """Monthly-average daily plane-of-array irradiance via Liu-Jordan (1960) isotropic transposition.

    Assumes equator-facing collector (azimuth south in Northern Hemisphere, north in Southern).
    """
    ghi = np.maximum(np.asarray(ghi_kwh_m2_day, dtype=float), 0.0)
    m_arr = np.asarray(month, dtype=int)
    doy = np.array([TYPICAL_MONTH_DOY[int(m) - 1] for m in np.atleast_1d(m_arr)], dtype=float)
    if np.ndim(month) == 0:
        doy = doy[0]

    h0 = np.asarray(extraterrestrial_daily_ghi(latitude_deg, doy), dtype=float)
    kt = np.where(h0 > 0.05, np.clip(ghi / np.maximum(h0, 1e-6), 0.0, 1.0), 0.0)
    kd = np.asarray(erbs_diffuse_fraction(kt), dtype=float)
    hd = ghi * kd
    hb = ghi - hd

    # Equator-facing tilted geometry: work with signed latitude matching collector tilt.
    phi = np.deg2rad(abs(latitude_deg))
    beta = np.deg2rad(np.clip(tilt_deg, 0.0, 90.0))
    delta, _ = _solar_declination_and_dr(doy)
    # Mirror declination sign for Southern Hemisphere so collector faces equator.
    if latitude_deg < 0.0:
        delta = -delta

    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0))
    ws_t = np.arccos(np.clip(-np.tan(phi - beta) * np.tan(delta), -1.0, 1.0))
    ws_prime = np.minimum(ws, ws_t)

    num = (
        np.cos(phi - beta) * np.cos(delta) * np.sin(ws_prime)
        + ws_prime * np.sin(phi - beta) * np.sin(delta)
    )
    den = np.cos(phi) * np.cos(delta) * np.sin(ws) + ws * np.sin(phi) * np.sin(delta)
    r_b = np.where(den > 1e-6, np.maximum(num / np.maximum(den, 1e-6), 0.0), 0.0)

    poa = (
        hb * r_b
        + hd * 0.5 * (1.0 + np.cos(beta))
        + ghi * albedo * 0.5 * (1.0 - np.cos(beta))
    )
    poa = np.maximum(poa, 0.0)
    return float(poa) if np.ndim(ghi_kwh_m2_day) == 0 and np.ndim(month) == 0 else poa


def find_optimal_tilt(
    monthly_ghi_kwh_m2_day: np.ndarray,
    latitude_deg: float,
    *,
    albedo: float = 0.20,
) -> tuple[float, float, float, float]:
    """Return ``(annual_opt_tilt, summer_opt_tilt, winter_opt_tilt, annual_poa_kwh_m2)``."""
    months = np.arange(1, 13, dtype=int)
    days = np.asarray(DAYS_IN_MONTH_NON_LEAP, dtype=float)
    ghi = np.asarray(monthly_ghi_kwh_m2_day, dtype=float)

    tilts = np.arange(0.0, 86.0, 1.0)
    annual_totals = np.zeros_like(tilts)
    summer_idx = [3, 4, 5, 6, 7, 8] if latitude_deg >= 0 else [0, 1, 2, 9, 10, 11]
    winter_idx = [0, 1, 2, 9, 10, 11] if latitude_deg >= 0 else [3, 4, 5, 6, 7, 8]
    summer_totals = np.zeros_like(tilts)
    winter_totals = np.zeros_like(tilts)

    for i, tilt in enumerate(tilts):
        poa_daily = np.asarray(compute_poa_irradiance(ghi, latitude_deg, float(tilt), months, albedo=albedo))
        monthly_tot = poa_daily * days
        annual_totals[i] = float(np.sum(monthly_tot))
        summer_totals[i] = float(np.sum(monthly_tot[summer_idx]))
        winter_totals[i] = float(np.sum(monthly_tot[winter_idx]))

    opt_idx = int(np.argmax(annual_totals))
    return (
        float(tilts[opt_idx]),
        float(tilts[int(np.argmax(summer_totals))]),
        float(tilts[int(np.argmax(winter_totals))]),
        float(annual_totals[opt_idx]),
    )


def estimate_pv_cell_temp(
    temp_amb_c: float | np.ndarray,
    poa_irradiance_w_m2: float | np.ndarray,
    *,
    noct_c: float = 45.0,
) -> float | np.ndarray:
    """Standard NOCT PV module temperature estimate: ``T_cell = T_amb + (NOCT - 20)/800 * G``."""
    t_cell = np.asarray(temp_amb_c, dtype=float) + ((noct_c - 20.0) / 800.0) * np.maximum(
        np.asarray(poa_irradiance_w_m2, dtype=float), 0.0
    )
    return float(t_cell) if np.ndim(temp_amb_c) == 0 and np.ndim(poa_irradiance_w_m2) == 0 else t_cell


def assess_solar_resource(
    df: pd.DataFrame,
    city: str,
    *,
    latitude_deg: float | None = None,
    elevation_m: float | None = None,
    albedo: float = 0.20,
    tilt_deg: float | None = None,
    noct_c: float = 45.0,
    temp_coeff_per_c: float = -0.0038,
    system_loss_fraction: float = 0.14,
    resource_uncertainty_pct: float = 4.0,
) -> SolarResourceAssessment:
    """Run complete solar resource, tilt transposition, NOCT PV yield, and P50/P90 assessment."""
    meta = get_metadata(df)
    meta_lat, _, meta_elev = resolve_site_coords(meta, city=city)
    lat = latitude_deg if latitude_deg is not None else meta_lat
    if lat is None:
        raise ValueError(
            "Site latitude is required for solar geometry (H0, Kt, POA). "
            "Pass latitude_deg=... or load a NASA POWER CSV with Location metadata."
        )
    elev = float(elevation_m if elevation_m is not None else (meta_elev or 0.0))

    wide_m = to_monthly_wide(df)
    if "ALLSKY_SFC_SW_DWN" not in wide_m.columns:
        raise ValueError("Dataset must contain 'ALLSKY_SFC_SW_DWN' for solar resource assessment.")

    warnings_list: list[str] = []
    ghi_series = wide_m["ALLSKY_SFC_SW_DWN"].dropna()
    if ghi_series.empty:
        raise ValueError("No valid ALLSKY_SFC_SW_DWN observations found.")

    monthly_ghi = np.array(
        [float(ghi_series[ghi_series.index.month == m].mean()) for m in range(1, 13)],
        dtype=float,
    )
    if np.any(~np.isfinite(monthly_ghi)):
        raise ValueError("Need observations across all 12 calendar months for annual solar yield.")

    monthly_temp = np.array(
        [
            float(wide_m.loc[wide_m.index.month == m, "T2M"].mean())
            if "T2M" in wide_m.columns and wide_m.loc[wide_m.index.month == m, "T2M"].notna().any()
            else 20.0
            for m in range(1, 13)
        ],
        dtype=float,
    )
    if "T2M" not in wide_m.columns:
        warnings_list.append("T2M absent; NOCT cell temperature assumed 20 °C ambient.")

    opt_tilt, summer_tilt, winter_tilt, _ = find_optimal_tilt(monthly_ghi, lat, albedo=albedo)
    chosen_tilt = float(tilt_deg if tilt_deg is not None else opt_tilt)

    days = np.asarray(DAYS_IN_MONTH_NON_LEAP, dtype=float)
    annual_ghi = float(np.sum(monthly_ghi * days))

    # Build monthly climatology profile.
    rows: list[dict[str, object]] = []
    poa_total_yr = 0.0
    yield_total_yr = 0.0
    kt_list: list[float] = []
    kd_list: list[float] = []
    tcell_list: list[float] = []
    derate_list: list[float] = []

    for idx, mo_name in enumerate(MONTH_COLS):
        m = idx + 1
        doy = TYPICAL_MONTH_DOY[idx]
        h0 = float(extraterrestrial_daily_ghi(lat, doy))
        dl = max(float(day_length_hours(lat, doy)), 1.0)
        ghi = float(monthly_ghi[idx])
        kt = float(np.clip(ghi / h0, 0.0, 1.0)) if h0 > 0.05 else 0.0
        kd = float(erbs_diffuse_fraction(kt))
        poa = float(compute_poa_irradiance(ghi, lat, chosen_tilt, m, albedo=albedo))

        # Mean effective daylight irradiance (W/m²) for NOCT heating (avoids nighttime dilution).
        g_eff_wm2 = (poa * 1000.0) / dl
        t_amb = float(monthly_temp[idx])
        t_cell = float(estimate_pv_cell_temp(t_amb, g_eff_wm2, noct_c=noct_c))
        thermal_factor = max(0.5, 1.0 + temp_coeff_per_c * (t_cell - 25.0))
        net_factor = thermal_factor * (1.0 - system_loss_fraction)

        mo_poa_sum = poa * days[idx]
        mo_yield = mo_poa_sum * net_factor  # kWh/kWp (since STC G_ref = 1 kW/m²)

        poa_total_yr += mo_poa_sum
        yield_total_yr += mo_yield
        kt_list.append(kt)
        kd_list.append(kd)
        tcell_list.append(t_cell)
        derate_list.append((thermal_factor - 1.0) * 100.0)

        rows.append(
            {
                "Month": mo_name,
                "H0_kWh_m2_day": h0,
                "GHI_kWh_m2_day": ghi,
                "Clearness_Kt": kt,
                "Diffuse_Kd": kd,
                "POA_Opt_kWh_m2_day": poa,
                "Temp_Amb_C": t_amb,
                "Temp_Cell_NOCT_C": t_cell,
                "Thermal_Derate_pct": (thermal_factor - 1.0) * 100.0,
                "PV_Yield_kWh_kWp": mo_yield,
            }
        )

    monthly_profile = pd.DataFrame(rows)

    # Interannual PV yield time series (only complete 12-month years).
    ann_rows: list[dict[str, object]] = []
    for yr in sorted(wide_m.index.year.unique()):
        yr_slice = wide_m[wide_m.index.year == yr]
        if yr_slice["ALLSKY_SFC_SW_DWN"].count() < 12:
            continue
        yr_yield = 0.0
        yr_poa = 0.0
        for idx in range(12):
            m = idx + 1
            mo_row = yr_slice[yr_slice.index.month == m]
            ghi_v = float(mo_row["ALLSKY_SFC_SW_DWN"].iloc[0])
            t_v = (
                float(mo_row["T2M"].iloc[0])
                if "T2M" in yr_slice.columns and pd.notna(mo_row["T2M"].iloc[0])
                else float(monthly_temp[idx])
            )
            dl = max(float(day_length_hours(lat, TYPICAL_MONTH_DOY[idx])), 1.0)
            poa_v = float(compute_poa_irradiance(ghi_v, lat, chosen_tilt, m, albedo=albedo))
            tc_v = float(estimate_pv_cell_temp(t_v, (poa_v * 1000.0) / dl, noct_c=noct_c))
            tf_v = max(0.5, 1.0 + temp_coeff_per_c * (tc_v - 25.0))
            yr_poa += poa_v * days[idx]
            yr_yield += poa_v * days[idx] * tf_v * (1.0 - system_loss_fraction)
        ann_rows.append({"Year": int(yr), "POA_kWh_m2": yr_poa, "Specific_Yield_kWh_kWp": yr_yield})

    annual_yields = pd.DataFrame(ann_rows)
    if len(annual_yields) >= 2:
        p50 = float(annual_yields["Specific_Yield_kWh_kWp"].mean())
        inter_std = float(annual_yields["Specific_Yield_kWh_kWp"].std(ddof=1))
        inter_cv_pct = inter_std / p50 * 100.0 if p50 > 0 else 0.0
    else:
        p50 = yield_total_yr
        inter_std = 0.0
        inter_cv_pct = 0.0

    # Combine interannual climate variability + satellite/transposition uncertainty in quadrature.
    total_sigma = float(np.sqrt(inter_std**2 + (p50 * resource_uncertainty_pct / 100.0) ** 2))
    p75 = float(p50 - scipy_stats.norm.ppf(0.75) * total_sigma)
    p90 = float(p50 - scipy_stats.norm.ppf(0.90) * total_sigma)
    p99 = float(p50 - scipy_stats.norm.ppf(0.99) * total_sigma)

    pr = (yield_total_yr / poa_total_yr) if poa_total_yr > 0 else 0.0
    cf = yield_total_yr / 8760.0
    tilt_gain_pct = ((poa_total_yr / annual_ghi) - 1.0) * 100.0 if annual_ghi > 0 else 0.0

    # POA-weighted thermal derate and clearness index.
    poa_weights = monthly_profile["POA_Opt_kWh_m2_day"].to_numpy(dtype=float) * days
    h0_weights = monthly_profile["H0_kWh_m2_day"].to_numpy(dtype=float) * days
    mean_kt = float(np.sum(monthly_ghi * days) / np.sum(h0_weights)) if np.sum(h0_weights) > 0 else 0.0
    mean_kd = float(np.average(kd_list, weights=monthly_ghi * days)) if np.sum(monthly_ghi * days) > 0 else 0.0
    mean_tcell = float(np.average(tcell_list, weights=poa_weights)) if np.sum(poa_weights) > 0 else 0.0
    mean_derate = float(np.average(derate_list, weights=poa_weights)) if np.sum(poa_weights) > 0 else 0.0

    warnings_list.append(
        "Isotropic Liu-Jordan transposition uses monthly-average GHI and Erbs diffuse fraction; "
        "actual hourly POA and IAM/shading losses should be verified with sub-hourly data."
    )

    return SolarResourceAssessment(
        city=city,
        latitude_deg=float(lat),
        elevation_m=elev,
        albedo=albedo,
        optimal_tilt_deg=chosen_tilt,
        summer_tilt_deg=summer_tilt,
        winter_tilt_deg=winter_tilt,
        annual_ghi_kwh_m2=annual_ghi,
        annual_poa_opt_kwh_m2=poa_total_yr,
        tilt_gain_pct=tilt_gain_pct,
        mean_clearness_index_kt=mean_kt,
        mean_diffuse_fraction_kd=mean_kd,
        noct_c=noct_c,
        temp_coeff_per_c=temp_coeff_per_c,
        mean_cell_temp_c=mean_tcell,
        mean_thermal_derate_pct=mean_derate,
        system_loss_fraction=system_loss_fraction,
        performance_ratio=pr,
        specific_yield_kwh_kwp_yr=yield_total_yr,
        capacity_factor=cf,
        interannual_cv_pct=inter_cv_pct,
        p50_yield_kwh_kwp_yr=p50,
        p75_yield_kwh_kwp_yr=p75,
        p90_yield_kwh_kwp_yr=p90,
        p99_yield_kwh_kwp_yr=p99,
        monthly_profile=monthly_profile,
        annual_yields=annual_yields,
        warnings=warnings_list,
    )
