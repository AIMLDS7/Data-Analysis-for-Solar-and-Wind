"""Tests for annual ARIMA and true monthly SARIMA (s=12) forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from solar_wind.cleaning import clean_dataset
from solar_wind.constants import REPO_ROOT
from solar_wind.forecasting import (
    fit_arima_forecast,
    fit_sarima_forecast,
    prepare_annual_series,
    prepare_monthly_series,
)


def test_arima_forecast_annual_schema_and_holdout_metrics() -> None:
    berlin = clean_dataset(REPO_ROOT / "Berlin_Germany.csv")
    result = fit_arima_forecast(
        berlin,
        parameter="T2M",
        city="Berlin, Germany",
        forecast_years=5,
        holdout_years=5,
    )

    assert result.model_name == "ARIMA"
    assert result.frequency == "annual"
    assert len(result.history) == 42
    assert result.history.index.freqstr == "YS-JAN"
    assert len(result.forecast_df) == 5
    assert list(result.forecast_df["Year"]) == [2023, 2024, 2025, 2026, 2027]
    assert (result.forecast_df["Lower_CI"] <= result.forecast_df["Forecast"]).all()
    assert (result.forecast_df["Forecast"] <= result.forecast_df["Upper_CI"]).all()
    assert result.rmse is not None and np.isfinite(result.rmse) and result.rmse > 0
    assert result.mae is not None and np.isfinite(result.mae) and result.mae > 0
    assert result.holdout_df is not None and len(result.holdout_df) == 5


def test_sarima_forecast_uses_true_monthly_series_with_seasonality() -> None:
    berlin = clean_dataset(REPO_ROOT / "Berlin_Germany.csv")
    result = fit_sarima_forecast(
        berlin,
        parameter="T2M",
        city="Berlin, Germany",
        forecast_years=2,
        holdout_years=2,
    )

    assert result.model_name == "SARIMA"
    assert result.frequency == "monthly"
    assert result.seasonal_order == (1, 1, 1, 12)
    assert len(result.history) == 42 * 12  # 504 monthly observations
    assert result.history.index.freqstr == "MS"
    assert len(result.forecast_df) == 24
    assert result.forecast_df["Date"].iloc[0] == pd.Timestamp("2023-01-01")
    assert result.forecast_df["Date"].iloc[-1] == pd.Timestamp("2024-12-01")
    assert result.rmse is not None and np.isfinite(result.rmse)

    # Verify seasonal cycle is actually learned: Berlin July forecast >> Berlin January forecast.
    fc = result.forecast_df.set_index("Date")["Forecast"]
    assert fc.loc[pd.Timestamp("2023-07-01")] > fc.loc[pd.Timestamp("2023-01-01")] + 10.0


def test_prepare_series_interpolates_internal_gaps() -> None:
    berlin = clean_dataset(REPO_ROOT / "Berlin_Germany.csv")
    gapped = berlin[~((berlin["PARAMETER"] == "T2M") & (berlin["YEAR"] == 2000))].copy()

    ann = prepare_annual_series(gapped, "T2M")
    assert len(ann) == 42
    assert ann.isna().sum() == 0

    mon = prepare_monthly_series(gapped, "T2M")
    assert len(mon) == 42 * 12
    assert mon.isna().sum() == 0


def test_forecasting_raises_clear_errors_for_invalid_inputs() -> None:
    berlin = clean_dataset(REPO_ROOT / "Berlin_Germany.csv")
    with pytest.raises(ValueError, match="UNKNOWN"):
        fit_arima_forecast(berlin, parameter="UNKNOWN", city="Berlin")

    short_df = berlin[(berlin["PARAMETER"] == "T2M") & (berlin["YEAR"] >= 2020)]
    with pytest.raises(ValueError, match="at least"):
        fit_arima_forecast(short_df, parameter="T2M", city="Berlin")
    with pytest.raises(ValueError, match="at least"):
        fit_sarima_forecast(short_df, parameter="T2M", city="Berlin")
