"""Tests for wind, solar PV, extreme-value, hybrid complementarity, and LCOE physics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

from solar_wind.cleaning import clean_dataset
from solar_wind.constants import REPO_ROOT
from solar_wind.hybrid import (
    assess_hybrid_complementarity,
    compute_lcoe,
    lcoe_sensitivity_tornado,
)
from solar_wind.solar import (
    assess_solar_resource,
    compute_poa_irradiance,
    erbs_diffuse_fraction,
    estimate_pv_cell_temp,
    extraterrestrial_daily_ghi,
    find_optimal_tilt,
)
from solar_wind.wind import (
    REFERENCE_TURBINES,
    assess_wind_resource,
    compute_air_density,
    estimate_extreme_wind_return_levels,
    extrapolate_wind_speed_log,
    fit_weibull,
    simulate_turbine_yield,
)


def test_air_density_and_log_shear() -> None:
    rho_sl = compute_air_density(15.0, elevation_m=0.0)
    assert rho_sl == pytest.approx(1.225, abs=0.002)
    assert compute_air_density(0.0, elevation_m=0.0) > compute_air_density(30.0, elevation_m=0.0)
    assert compute_air_density(15.0, elevation_m=1500.0) < rho_sl

    assert extrapolate_wind_speed_log(6.0, target_height_m=100.0, ref_height_m=50.0, z0_m=0.055) > 6.0
    with pytest.raises(ValueError):
        extrapolate_wind_speed_log(6.0, target_height_m=0.05, ref_height_m=50.0, z0_m=0.1)


def test_weibull_mle_mom_turbine_and_gumbel() -> None:
    rng = np.random.default_rng(42)
    speeds = scipy_stats.weibull_min.rvs(2.0, loc=0.0, scale=8.0, size=2000, random_state=rng)
    wm = fit_weibull(speeds, method="mle", resolution="hourly")
    w_mom = fit_weibull(speeds, method="mom", resolution="hourly")
    assert wm.shape_k == pytest.approx(2.0, abs=0.15)
    assert wm.scale_c == pytest.approx(8.0, abs=0.30)
    assert w_mom.shape_k == pytest.approx(wm.shape_k, abs=0.25)
    assert wm.resolution_warning is None
    assert wm.energy_pattern_factor > 1.5  # Rayleigh EPF ≈ 1.91

    turb = REFERENCE_TURBINES["IEC_Class_II_3MW"]
    y_weib = simulate_turbine_yield(turb, weibull=wm, loss_fraction=0.12)
    y_emp = simulate_turbine_yield(turb, hourly_speeds_ms=speeds, loss_fraction=0.12)
    assert y_weib.net_capacity_factor == pytest.approx(y_emp.net_capacity_factor, abs=0.03)
    assert y_weib.prob_below_cut_in + y_weib.prob_operating_ramp + y_weib.prob_rated + y_weib.prob_cut_out == pytest.approx(1.0, abs=1e-4)

    berlin = clean_dataset(REPO_ROOT / "Berlin_Germany.csv")
    bw = assess_wind_resource(berlin, "Berlin, Germany")
    assert bw.extreme_wind is not None
    assert bw.extreme_wind.return_levels_ms[50] > bw.extreme_wind.return_levels_ms[10]
    assert bw.warnings  # must emit monthly-resolution caveat

    syn_max = scipy_stats.gumbel_r.rvs(loc=18.0, scale=2.0, size=300, random_state=rng)
    ex = estimate_extreme_wind_return_levels(syn_max, n_bootstrap=80)
    assert ex.ci_low_ms[50] < ex.return_levels_ms[50] < ex.ci_high_ms[50]


def test_solar_geometry_poa_noct_and_exceedance_yields() -> None:
    h0_eq = extraterrestrial_daily_ghi(0.0, 80)
    assert 9.8 <= float(h0_eq) <= 10.8
    assert extraterrestrial_daily_ghi(75.0, 17) == 0.0
    assert 0.0 <= float(erbs_diffuse_fraction(0.5)) <= 1.0
    assert float(erbs_diffuse_fraction(0.15)) > float(erbs_diffuse_fraction(0.75))

    # Southern hemisphere transposition symmetry check
    poa_nh = compute_poa_irradiance(5.0, latitude_deg=30.0, tilt_deg=25.0, month=1)
    poa_sh = compute_poa_irradiance(5.0, latitude_deg=-30.0, tilt_deg=25.0, month=7)
    assert float(poa_nh) == pytest.approx(float(poa_sh), rel=0.05)

    assert float(estimate_pv_cell_temp(20.0, 800.0, noct_c=45.0)) == pytest.approx(45.0)

    berlin = clean_dataset(REPO_ROOT / "Berlin_Germany.csv")
    honolulu = clean_dataset(REPO_ROOT / "Honolulu_USA.csv")
    bs = assess_solar_resource(berlin, "Berlin, Germany")
    hs = assess_solar_resource(honolulu, "Honolulu, USA")

    assert bs.optimal_tilt_deg > hs.optimal_tilt_deg  # higher latitude -> steeper tilt
    assert hs.annual_ghi_kwh_m2 > 1.8 * bs.annual_ghi_kwh_m2
    assert hs.mean_cell_temp_c > bs.mean_cell_temp_c
    assert hs.mean_thermal_derate_pct < bs.mean_thermal_derate_pct  # hotter -> larger loss
    assert bs.p50_yield_kwh_kwp_yr > bs.p75_yield_kwh_kwp_yr > bs.p90_yield_kwh_kwp_yr > bs.p99_yield_kwh_kwp_yr

    opt_t, sum_t, win_t, _ = find_optimal_tilt(np.full(12, 4.0), 45.0)
    assert sum_t < opt_t < win_t


def test_hybrid_complementarity_and_lcoe() -> None:
    berlin = clean_dataset(REPO_ROOT / "Berlin_Germany.csv")
    comp = assess_hybrid_complementarity(berlin, "Berlin, Germany")
    assert comp.raw_pearson_r < -0.3  # Berlin winter wind complements summer solar!
    assert comp.beluco_time_index_kt >= 0.5
    assert comp.optimal_hybrid_cv_pct < min(comp.standalone_solar_cv_pct, comp.standalone_wind_cv_pct)
    assert comp.variance_reduction_vs_best_pct > 20.0
    assert not comp.pareto_frontier.empty

    l_base = compute_lcoe(capex_per_kw=1200, opex_per_kw_yr=25, wacc=0.06, lifetime_years=25, capacity_factor=0.20)
    assert l_base.lcoe_per_mwh > 0
    l_hi_cf = compute_lcoe(capex_per_kw=1200, opex_per_kw_yr=25, wacc=0.06, lifetime_years=25, capacity_factor=0.30)
    assert l_hi_cf.lcoe_per_mwh < l_base.lcoe_per_mwh

    torn = lcoe_sensitivity_tornado(capex_per_kw=1200, opex_per_kw_yr=25, wacc=0.06, lifetime_years=25, capacity_factor=0.20)
    assert list(torn["Swing"]) == sorted(torn["Swing"], reverse=True)
    assert torn.iloc[0]["Parameter"] in {"capacity_factor", "capex_per_kw"}
