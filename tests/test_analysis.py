"""Tests for climatology statistics, cross-parameter correlations, and city benchmarking."""

from __future__ import annotations

import pandas as pd
import pytest

from solar_wind.analysis import (
    compare_city_summaries,
    compute_cross_parameter_correlation,
    compute_monthly_climatology,
    compute_parameter_summary,
    extrapolate_wind_speed,
)
from solar_wind.cleaning import clean_dataset
from solar_wind.constants import DEFAULT_PARAMETERS, REPO_ROOT


def test_verified_berlin_vs_honolulu_summary_facts() -> None:
    berlin = clean_dataset(REPO_ROOT / "Berlin_Germany.csv")
    honolulu = clean_dataset(REPO_ROOT / "Honolulu_USA.csv")

    cmp = compare_city_summaries(
        berlin, "Berlin, Germany", honolulu, "Honolulu, USA", parameters=DEFAULT_PARAMETERS
    )
    assert list(cmp["Parameter"]) == DEFAULT_PARAMETERS

    by_param = cmp.set_index("Parameter")
    # Verified against raw CSVs: Honolulu annual WS50M (7.236 m/s) > Berlin (6.596 m/s).
    assert by_param.loc["WS50M", "Honolulu, USA Mean"] == pytest.approx(7.236, abs=0.01)
    assert by_param.loc["WS50M", "Berlin, Germany Mean"] == pytest.approx(6.596, abs=0.01)
    assert by_param.loc["WS50M", "Honolulu, USA Mean"] > by_param.loc["WS50M", "Berlin, Germany Mean"]

    # Honolulu solar irradiance is ~2x Berlin (5.70 vs 2.84 kW-hr/m²/day).
    assert by_param.loc["ALLSKY_SFC_SW_DWN", "Honolulu, USA Mean"] == pytest.approx(5.699, abs=0.01)
    assert by_param.loc["ALLSKY_SFC_SW_DWN", "Berlin, Germany Mean"] == pytest.approx(2.844, abs=0.01)

    # Berlin peak winds (WS50M_MAX) exceed Honolulu's.
    assert by_param.loc["WS50M_MAX", "Berlin, Germany Mean"] > by_param.loc[
        "WS50M_MAX", "Honolulu, USA Mean"
    ]


def test_cross_parameter_correlation_pivots_by_parameter() -> None:
    berlin = clean_dataset(REPO_ROOT / "Berlin_Germany.csv")
    corr_monthly = compute_cross_parameter_correlation(berlin, resolution="monthly")

    assert list(corr_monthly.columns) == DEFAULT_PARAMETERS
    assert list(corr_monthly.index) == DEFAULT_PARAMETERS
    # Physically expected monthly relationships in Berlin:
    # warmer months are sunnier (+0.84) and less windy (-0.54).
    assert corr_monthly.loc["T2M", "ALLSKY_SFC_SW_DWN"] == pytest.approx(0.839, abs=0.02)
    assert corr_monthly.loc["T2M", "WS50M"] == pytest.approx(-0.540, abs=0.02)

    corr_annual = compute_cross_parameter_correlation(berlin, resolution="annual")
    assert corr_annual.loc["T2M", "ALLSKY_SFC_SW_DWN"] == pytest.approx(0.672, abs=0.02)


def test_monthly_climatology_and_parameter_summary() -> None:
    honolulu = clean_dataset(REPO_ROOT / "Honolulu_USA.csv")
    clim = compute_monthly_climatology(honolulu, "ALLSKY_SFC_SW_DWN")
    assert len(clim) == 12
    assert clim.loc["DEC", "mean"] == pytest.approx(3.93, abs=0.05)
    assert clim.loc["JUL", "mean"] == pytest.approx(6.95, abs=0.15)

    summary = compute_parameter_summary(honolulu)
    assert len(summary) == 4
    solar_row = summary.loc[summary["Parameter"] == "ALLSKY_SFC_SW_DWN"].iloc[0]
    assert solar_row["Start Year"] == 1984
    assert solar_row["End Year"] == 2022
    assert solar_row["Years"] == 39


def test_extrapolate_wind_speed_power_law() -> None:
    # 100m vs 50m with alpha=0.143 -> 2^0.143 ≈ 1.10419
    assert extrapolate_wind_speed(6.6, target_height_m=100.0, ref_height_m=50.0, alpha=0.143) == pytest.approx(
        6.6 * (2.0**0.143), rel=1e-6
    )
    series = pd.Series([5.0, 10.0])
    scaled = extrapolate_wind_speed(series, target_height_m=50.0, ref_height_m=50.0)
    assert list(scaled) == pytest.approx([5.0, 10.0])

    with pytest.raises(ValueError):
        extrapolate_wind_speed(6.0, target_height_m=0.0)
    with pytest.raises(ValueError):
        extrapolate_wind_speed(6.0, alpha=-0.1)
