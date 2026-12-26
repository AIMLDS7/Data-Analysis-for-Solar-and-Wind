"""Wind resource assessment, shear profiles, Weibull statistics, turbine yield, and extremes.

References:
- IEC 61400-1 (Wind turbine design requirements — extreme wind classes V_ref,50)
- IEC 61400-12-1 (Power performance measurements — air density normalization)
- Justus, Hargraves, Mikhail & Graber (1978), J. Appl. Meteorol. (Weibull MoM)
- Manwell, McGowan & Rogers (2009), *Wind Energy Explained*
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from scipy import integrate
from scipy import stats as scipy_stats
from scipy.special import gamma as gamma_fn

from solar_wind.constants import (
    DRY_AIR_MOLAR_MASS,
    GAS_CONSTANT_DRY_AIR,
    GRAVITY_M_S2,
    KELVIN_OFFSET,
    MONTH_COLS,
    SEA_LEVEL_PRESSURE_PA,
    SEA_LEVEL_TEMP_K,
    STANDARD_AIR_DENSITY_KG_M3,
    TEMP_LAPSE_RATE_K_M,
    UNIVERSAL_GAS_CONSTANT,
)
from solar_wind.io import get_metadata, resolve_site_coords, to_monthly_wide


@dataclass(frozen=True)
class TurbineSpec:
    """Generic IEC-class reference wind turbine power curve specification."""

    name: str
    rated_power_kw: float
    hub_height_m: float
    rotor_diameter_m: float
    cut_in_ms: float
    rated_ms: float
    cut_out_ms: float
    description: str = ""

    def power_kw(self, wind_speed_ms: float | np.ndarray) -> float | np.ndarray:
        """Smooth cubic ramp power curve between cut-in and rated speed, capped at rated."""
        v = np.asarray(wind_speed_ms, dtype=float)
        p = np.zeros_like(v, dtype=float)
        ramp = (v >= self.cut_in_ms) & (v < self.rated_ms)
        if np.any(ramp):
            v3_in = self.cut_in_ms**3
            v3_r = self.rated_ms**3
            p[ramp] = self.rated_power_kw * (v[ramp] ** 3 - v3_in) / (v3_r - v3_in)
        rated = (v >= self.rated_ms) & (v <= self.cut_out_ms)
        p[rated] = self.rated_power_kw
        if np.ndim(wind_speed_ms) == 0:
            return float(p)
        return p


REFERENCE_TURBINES: dict[str, TurbineSpec] = {
    "IEC_Class_II_3MW": TurbineSpec(
        name="IEC_Class_II_3MW",
        rated_power_kw=3000.0,
        hub_height_m=100.0,
        rotor_diameter_m=126.0,
        cut_in_ms=3.0,
        rated_ms=11.5,
        cut_out_ms=25.0,
        description="Generic onshore IEC Class II 3 MW reference turbine.",
    ),
    "IEA_3_4MW_Land": TurbineSpec(
        name="IEA_3_4MW_Land",
        rated_power_kw=3400.0,
        hub_height_m=110.0,
        rotor_diameter_m=130.0,
        cut_in_ms=3.0,
        rated_ms=9.8,
        cut_out_ms=25.0,
        description="Generic low/medium-wind onshore 3.4 MW reference turbine (IEA-130-like).",
    ),
    "NREL_5MW_Offshore": TurbineSpec(
        name="NREL_5MW_Offshore",
        rated_power_kw=5000.0,
        hub_height_m=90.0,
        rotor_diameter_m=126.0,
        cut_in_ms=3.0,
        rated_ms=11.4,
        cut_out_ms=25.0,
        description="Generic 5 MW high-wind reference turbine (NREL-5MW-like).",
    ),
}


@dataclass(frozen=True)
class WeibullFit:
    """Two-parameter Weibull distribution fit and wind power density diagnostics."""

    shape_k: float
    scale_c: float
    method: Literal["mle", "mom"]
    n_samples: int
    empirical_mean_ms: float
    weibull_mean_ms: float
    empirical_wpd_w_m2: float
    weibull_wpd_w_m2: float
    energy_pattern_factor: float
    air_density_kg_m3: float
    ks_stat: float
    ks_p_value: float
    aic: float
    resolution: str
    resolution_warning: str | None = None


@dataclass(frozen=True)
class TurbineYieldResult:
    """Simulated annual energy production (AEP) and operating regime breakdown."""

    turbine_name: str
    hub_height_m: float
    rated_power_kw: float
    method: Literal["weibull_integral", "empirical_timeseries"]
    loss_fraction: float
    gross_aep_mwh: float
    net_aep_mwh: float
    gross_capacity_factor: float
    net_capacity_factor: float
    full_load_hours: float
    prob_below_cut_in: float
    prob_operating_ramp: float
    prob_rated: float
    prob_cut_out: float


@dataclass(frozen=True)
class ExtremeWindResult:
    """Gumbel (GEV Type I) extreme-wind return-level analysis on annual maxima."""

    n_years: int
    loc: float
    scale: float
    return_levels_ms: dict[int, float]
    ci_low_ms: dict[int, float]
    ci_high_ms: dict[int, float]
    ks_stat: float
    ks_p_value: float
    iec_wind_class_estimate: str
    caveat: str


@dataclass(frozen=True)
class WindResourceAssessment:
    """Complete Master's-level wind resource assessment bundle."""

    city: str
    ref_height_m: float
    hub_height_m: float
    shear_model: Literal["power_law", "log_law"]
    alpha_or_z0: float
    elevation_m: float
    mean_air_density_kg_m3: float
    mean_ws_ref_ms: float
    mean_ws_hub_ms: float
    hub_ws_sensitivity_ms: tuple[float, float]
    weibull_ref: WeibullFit
    weibull_hub: WeibullFit
    turbine_yield: TurbineYieldResult
    monthly_profile: pd.DataFrame
    extreme_wind: ExtremeWindResult | None
    warnings: list[str] = field(default_factory=list)


def compute_air_density(
    temp_c: float | np.ndarray,
    elevation_m: float = 0.0,
    pressure_kpa: float | np.ndarray | None = None,
) -> float | np.ndarray:
    """Compute air density (kg/m³) via ideal gas law and ISA 1976 barometric pressure."""
    t_k = np.asarray(temp_c, dtype=float) + KELVIN_OFFSET
    if np.any(t_k <= 0.0):
        raise ValueError("Absolute temperature must be positive (temp_c > -273.15).")

    if pressure_kpa is not None:
        p_pa = np.asarray(pressure_kpa, dtype=float) * 1000.0
    else:
        exponent = (GRAVITY_M_S2 * DRY_AIR_MOLAR_MASS) / (UNIVERSAL_GAS_CONSTANT * TEMP_LAPSE_RATE_K_M)
        base = max(1.0 - TEMP_LAPSE_RATE_K_M * elevation_m / SEA_LEVEL_TEMP_K, 1e-6)
        p_pa = SEA_LEVEL_PRESSURE_PA * (base**exponent)

    rho = p_pa / (GAS_CONSTANT_DRY_AIR * t_k)
    return float(rho) if np.ndim(temp_c) == 0 and (pressure_kpa is None or np.ndim(pressure_kpa) == 0) else rho


def extrapolate_wind_speed_log(
    ws_ref: float | np.ndarray | pd.Series,
    target_height_m: float = 100.0,
    ref_height_m: float = 50.0,
    z0_m: float = 0.055,
) -> float | np.ndarray | pd.Series:
    """Logarithmic neutral-stability wind shear profile: ``v(z) = v_r * ln(z/z0) / ln(z_r/z0)``."""
    if target_height_m <= z0_m or ref_height_m <= z0_m or z0_m <= 0.0:
        raise ValueError("Heights must exceed positive roughness length z0_m.")
    factor = np.log(target_height_m / z0_m) / np.log(ref_height_m / z0_m)
    return ws_ref * factor


def fit_weibull(
    speeds: Sequence[float] | np.ndarray | pd.Series,
    *,
    method: Literal["mle", "mom"] = "mle",
    air_density_kg_m3: float = STANDARD_AIR_DENSITY_KG_M3,
    resolution: str = "monthly",
) -> WeibullFit:
    """Fit a two-parameter Weibull distribution ``f(v; k, c)`` with WPD & KS GOF."""
    arr = np.asarray(speeds, dtype=float)
    arr = arr[np.isfinite(arr) & (arr > 0.0)]
    n = len(arr)
    if n < 6:
        raise ValueError(f"Need at least 6 positive wind speed observations for Weibull fit, got {n}.")

    emp_mean = float(np.mean(arr))
    emp_std = float(np.std(arr, ddof=1))
    emp_wpd = float(0.5 * air_density_kg_m3 * np.mean(arr**3))
    epf = float(np.mean(arr**3) / (emp_mean**3)) if emp_mean > 0 else float("nan")

    if method == "mle":
        k_fit, _, c_fit = scipy_stats.weibull_min.fit(arr, floc=0.0)
        k = float(k_fit)
        c = float(c_fit)
    elif method == "mom":
        # Justus et al. (1978) empirical estimator
        cv = emp_std / emp_mean
        if cv <= 0.0:
            raise ValueError("Cannot fit Weibull distribution to constant wind speeds.")
        k = float(cv ** (-1.086))
        c = float(emp_mean / gamma_fn(1.0 + 1.0 / k))
    else:
        raise ValueError("method must be 'mle' or 'mom'.")

    weib_mean = float(c * gamma_fn(1.0 + 1.0 / k))
    weib_wpd = float(0.5 * air_density_kg_m3 * (c**3) * gamma_fn(1.0 + 3.0 / k))

    ks_res = scipy_stats.kstest(arr, "weibull_min", args=(k, 0.0, c))
    log_lik = float(np.sum(scipy_stats.weibull_min.logpdf(arr, k, loc=0.0, scale=c)))
    aic = 2.0 * 2.0 - 2.0 * log_lik

    warning_msg: str | None = None
    if resolution.lower() in ("monthly", "annual"):
        warning_msg = (
            f"Weibull fitted on {resolution} means rather than hourly speeds. "
            "Temporal averaging suppresses variance (Jensen's inequality), inflating shape k "
            "and typically underestimating wind power density (WPD) by 15-40%. "
            "Supply hourly Downloader exports via load_hourly_dataset() for bankable micro-siting."
        )

    return WeibullFit(
        shape_k=k,
        scale_c=c,
        method=method,
        n_samples=n,
        empirical_mean_ms=emp_mean,
        weibull_mean_ms=weib_mean,
        empirical_wpd_w_m2=emp_wpd,
        weibull_wpd_w_m2=weib_wpd,
        energy_pattern_factor=epf,
        air_density_kg_m3=air_density_kg_m3,
        ks_stat=float(ks_res.statistic),
        ks_p_value=float(ks_res.pvalue),
        aic=aic,
        resolution=resolution,
        resolution_warning=warning_msg,
    )


def simulate_turbine_yield(
    turbine: TurbineSpec,
    *,
    weibull: WeibullFit | None = None,
    hourly_speeds_ms: Sequence[float] | np.ndarray | None = None,
    air_density_kg_m3: float = STANDARD_AIR_DENSITY_KG_M3,
    loss_fraction: float = 0.12,
) -> TurbineYieldResult:
    """Simulate gross/net AEP, Capacity Factor, and operating regime probabilities.

    Applies IEC 61400-12-1 air-density speed normalization ``v_eq = v * (rho / 1.225)^(1/3)``.
    """
    if not (0.0 <= loss_fraction < 1.0):
        raise ValueError("loss_fraction must lie in [0, 1).")

    density_factor = (air_density_kg_m3 / STANDARD_AIR_DENSITY_KG_M3) ** (1.0 / 3.0)

    if hourly_speeds_ms is not None:
        v = np.asarray(hourly_speeds_ms, dtype=float)
        v = v[np.isfinite(v) & (v >= 0.0)]
        if len(v) == 0:
            raise ValueError("hourly_speeds_ms contains no finite non-negative values.")
        v_eq = v * density_factor
        p_kw = np.asarray(turbine.power_kw(v_eq), dtype=float)
        mean_kw = float(np.mean(p_kw))
        prob_below = float(np.mean(v_eq < turbine.cut_in_ms))
        prob_ramp = float(np.mean((v_eq >= turbine.cut_in_ms) & (v_eq < turbine.rated_ms)))
        prob_rated = float(np.mean((v_eq >= turbine.rated_ms) & (v_eq <= turbine.cut_out_ms)))
        prob_cutout = float(np.mean(v_eq > turbine.cut_out_ms))
        method: Literal["weibull_integral", "empirical_timeseries"] = "empirical_timeseries"
    elif weibull is not None:
        # Scaling v by density_factor is equivalent to scaling Weibull scale c by density_factor.
        c_eq = weibull.scale_c * density_factor
        k = weibull.shape_k
        dist = scipy_stats.weibull_min(c=k, loc=0.0, scale=c_eq)

        def integrand(v_val: float) -> float:
            return float(turbine.power_kw(v_val)) * float(dist.pdf(v_val))

        p_ramp, _ = integrate.quad(
            integrand, turbine.cut_in_ms, turbine.rated_ms, epsabs=1e-4, epsrel=1e-5
        )
        prob_below = float(dist.cdf(turbine.cut_in_ms))
        prob_ramp = float(dist.cdf(turbine.rated_ms) - prob_below)
        prob_rated = float(dist.cdf(turbine.cut_out_ms) - dist.cdf(turbine.rated_ms))
        prob_cutout = float(dist.sf(turbine.cut_out_ms))
        mean_kw = float(p_ramp + turbine.rated_power_kw * prob_rated)
        method = "weibull_integral"
    else:
        raise ValueError("Provide either weibull or hourly_speeds_ms.")

    gross_cf = mean_kw / turbine.rated_power_kw
    net_cf = gross_cf * (1.0 - loss_fraction)
    gross_aep = mean_kw * 8760.0 / 1000.0  # MWh/yr
    net_aep = gross_aep * (1.0 - loss_fraction)
    flh = net_cf * 8760.0

    return TurbineYieldResult(
        turbine_name=turbine.name,
        hub_height_m=turbine.hub_height_m,
        rated_power_kw=turbine.rated_power_kw,
        method=method,
        loss_fraction=loss_fraction,
        gross_aep_mwh=float(gross_aep),
        net_aep_mwh=float(net_aep),
        gross_capacity_factor=float(gross_cf),
        net_capacity_factor=float(net_cf),
        full_load_hours=float(flh),
        prob_below_cut_in=prob_below,
        prob_operating_ramp=prob_ramp,
        prob_rated=prob_rated,
        prob_cut_out=prob_cutout,
    )


def _classify_iec_wind_class(v_ref_50: float) -> str:
    if v_ref_50 <= 37.5:
        return "IEC Class III (≤ 37.5 m/s)"
    if v_ref_50 <= 42.5:
        return "IEC Class II (≤ 42.5 m/s)"
    if v_ref_50 <= 50.0:
        return "IEC Class I (≤ 50.0 m/s)"
    return "IEC Class S / Special (> 50.0 m/s)"


def estimate_extreme_wind_return_levels(
    annual_max_ws: Sequence[float] | np.ndarray | pd.Series,
    *,
    return_periods: Sequence[int] = (10, 25, 50, 100),
    n_bootstrap: int = 400,
    seed: int = 42,
    alpha: float = 0.05,
) -> ExtremeWindResult:
    """Fit Gumbel (GEV Type I) to annual maximum wind speeds with bootstrap CIs."""
    arr = np.asarray(annual_max_ws, dtype=float)
    arr = arr[np.isfinite(arr) & (arr > 0.0)]
    n = len(arr)
    if n < 10:
        raise ValueError(f"Need at least 10 annual maximum wind observations for Gumbel fit, got {n}.")

    loc, scale = scipy_stats.gumbel_r.fit(arr)
    loc, scale = float(loc), float(scale)

    def _return_val(mu: float, beta: float, T: int) -> float:
        p = 1.0 - 1.0 / float(T)
        return float(mu - beta * np.log(-np.log(p)))

    levels = {int(T): _return_val(loc, scale, int(T)) for T in return_periods}
    ks_res = scipy_stats.kstest(arr, "gumbel_r", args=(loc, scale))

    # Parametric bootstrap CIs (fast, stable for small annual sample n ~ 40).
    rng = np.random.default_rng(seed)
    boot_vals: dict[int, list[float]] = {int(T): [] for T in return_periods}
    for _ in range(n_bootstrap):
        sim = scipy_stats.gumbel_r.rvs(loc=loc, scale=scale, size=n, random_state=rng)
        b_loc, b_scale = scipy_stats.gumbel_r.fit(sim)
        for T in return_periods:
            boot_vals[int(T)].append(_return_val(float(b_loc), float(b_scale), int(T)))

    ci_low = {int(T): float(np.quantile(boot_vals[int(T)], alpha / 2.0)) for T in return_periods}
    ci_high = {int(T): float(np.quantile(boot_vals[int(T)], 1.0 - alpha / 2.0)) for T in return_periods}

    v50 = levels.get(50, _return_val(loc, scale, 50))
    return ExtremeWindResult(
        n_years=n,
        loc=loc,
        scale=scale,
        return_levels_ms=levels,
        ci_low_ms=ci_low,
        ci_high_ms=ci_high,
        ks_stat=float(ks_res.statistic),
        ks_p_value=float(ks_res.pvalue),
        iec_wind_class_estimate=_classify_iec_wind_class(v50),
        caveat=(
            "MERRA-2 WS50M_MAX reflects ~50 km grid-box hourly reanalysis maxima, not localized "
            "3-second gusts or turbine-wake extremes; actual site V_ref,50 is typically higher."
        ),
    )


def assess_wind_resource(
    df: pd.DataFrame,
    city: str,
    *,
    turbine: str | TurbineSpec = "IEC_Class_II_3MW",
    hub_height_m: float | None = None,
    ref_height_m: float = 50.0,
    shear_model: Literal["power_law", "log_law"] = "power_law",
    alpha: float = 0.143,
    z0_m: float = 0.055,
    elevation_m: float | None = None,
    loss_fraction: float = 0.12,
    hourly_df: pd.DataFrame | None = None,
) -> WindResourceAssessment:
    """Run full wind resource assessment (shear, air density, Weibull, AEP/CF, Gumbel V_50)."""
    spec = REFERENCE_TURBINES[turbine] if isinstance(turbine, str) else turbine
    target_h = float(hub_height_m if hub_height_m is not None else spec.hub_height_m)
    meta = get_metadata(df)
    _, _, meta_elev = resolve_site_coords(meta, city=city)
    elev = float(elevation_m if elevation_m is not None else (meta_elev or 0.0))

    warnings_list: list[str] = []

    def _shear(v: float | np.ndarray, param: float | None = None) -> float | np.ndarray:
        if shear_model == "power_law":
            a = alpha if param is None else param
            return v * ((target_h / ref_height_m) ** a)
        z0 = z0_m if param is None else param
        return extrapolate_wind_speed_log(v, target_height_m=target_h, ref_height_m=ref_height_m, z0_m=z0)

    # Monthly wide data for seasonal density & wind profile.
    wide_m = to_monthly_wide(df)
    if "WS50M" not in wide_m.columns:
        raise ValueError("Dataset must contain 'WS50M' for wind resource assessment.")

    # Compute mean air density from T2M and PS (if available) or elevation barometric formula.
    if "T2M" in wide_m.columns:
        ps = wide_m["PS"] if "PS" in wide_m.columns else None
        pair = pd.DataFrame({"T2M": wide_m["T2M"]})
        if ps is not None:
            pair["PS"] = ps
        pair = pair.dropna()
        rho_series = compute_air_density(
            pair["T2M"].to_numpy(dtype=float),
            elevation_m=elev,
            pressure_kpa=pair["PS"].to_numpy(dtype=float) if ps is not None else None,
        )
        mean_rho = float(np.mean(rho_series))
    else:
        mean_rho = float(compute_air_density(15.0, elevation_m=elev))
        warnings_list.append("T2M absent; air density evaluated at 15 °C ISA temperature.")

    if hourly_df is not None and "WS50M" in hourly_df.columns:
        raw_speeds = hourly_df["WS50M"].dropna().to_numpy(dtype=float)
        res_label = "hourly"
        if "T2M" in hourly_df.columns:
            h_pair = hourly_df[["T2M", "WS50M"]].dropna()
            if not h_pair.empty:
                mean_rho = float(np.mean(compute_air_density(h_pair["T2M"].to_numpy(dtype=float), elevation_m=elev)))
    else:
        raw_speeds = wide_m["WS50M"].dropna().to_numpy(dtype=float)
        res_label = "monthly"

    hub_speeds = np.asarray(_shear(raw_speeds), dtype=float)
    weib_ref = fit_weibull(raw_speeds, method="mle", air_density_kg_m3=mean_rho, resolution=res_label)
    weib_hub = fit_weibull(hub_speeds, method="mle", air_density_kg_m3=mean_rho, resolution=res_label)
    if weib_hub.resolution_warning:
        warnings_list.append(weib_hub.resolution_warning)

    if shear_model == "power_law":
        sens_low = float(_shear(weib_ref.empirical_mean_ms, max(0.05, alpha - 0.05)))
        sens_high = float(_shear(weib_ref.empirical_mean_ms, alpha + 0.07))
        alpha_or_z0 = alpha
    else:
        sens_low = float(_shear(weib_ref.empirical_mean_ms, max(0.0002, z0_m * 0.2)))
        sens_high = float(_shear(weib_ref.empirical_mean_ms, min(1.5, z0_m * 4.0)))
        alpha_or_z0 = z0_m

    yield_res = simulate_turbine_yield(
        spec,
        weibull=weib_hub if res_label != "hourly" else None,
        hourly_speeds_ms=hub_speeds if res_label == "hourly" else None,
        air_density_kg_m3=mean_rho,
        loss_fraction=loss_fraction,
    )

    # Monthly profile table (air density, hub speed, WPD, turbine CF proxy).
    rows: list[dict[str, object]] = []
    for mo_num, mo_name in enumerate(MONTH_COLS, start=1):
        ws_mo = wide_m.loc[wide_m.index.month == mo_num, "WS50M"].dropna().to_numpy(dtype=float)
        if len(ws_mo) == 0:
            continue
        t_mo = (
            float(wide_m.loc[wide_m.index.month == mo_num, "T2M"].mean())
            if "T2M" in wide_m.columns
            else 15.0
        )
        rho_mo = float(compute_air_density(t_mo, elevation_m=elev))
        ws_hub_mo = np.asarray(_shear(ws_mo), dtype=float)
        wpd_mo = float(0.5 * rho_mo * np.mean(ws_hub_mo**3))
        rows.append(
            {
                "Month": mo_name,
                "WS_Ref_Mean_ms": float(np.mean(ws_mo)),
                "WS_Hub_Mean_ms": float(np.mean(ws_hub_mo)),
                "Temp_C": t_mo,
                "Air_Density_kg_m3": rho_mo,
                "WPD_Hub_W_m2": wpd_mo,
            }
        )
    monthly_profile = pd.DataFrame(rows)

    # Extreme wind Gumbel analysis on annual WS50M_MAX.
    extreme_res: ExtremeWindResult | None = None
    ws_max_ann = df.loc[df["PARAMETER"] == "WS50M_MAX", "ANN"].dropna().to_numpy(dtype=float)
    if len(ws_max_ann) >= 10:
        extreme_res = estimate_extreme_wind_return_levels(ws_max_ann)
        warnings_list.append(extreme_res.caveat)

    return WindResourceAssessment(
        city=city,
        ref_height_m=ref_height_m,
        hub_height_m=target_h,
        shear_model=shear_model,
        alpha_or_z0=alpha_or_z0,
        elevation_m=elev,
        mean_air_density_kg_m3=mean_rho,
        mean_ws_ref_ms=weib_ref.empirical_mean_ms,
        mean_ws_hub_ms=weib_hub.empirical_mean_ms,
        hub_ws_sensitivity_ms=(min(sens_low, sens_high), max(sens_low, sens_high)),
        weibull_ref=weib_ref,
        weibull_hub=weib_hub,
        turbine_yield=yield_res,
        monthly_profile=monthly_profile,
        extreme_wind=extreme_res,
        warnings=warnings_list,
    )
