"""Backwards-compatible utility facade re-exporting ``solar_wind`` helpers.

All core loading, cleaning, analysis, plotting, and forecasting logic now lives
in the ``solar_wind`` package. This module preserves the original public helper
names so existing notebooks and scripts continue to work cleanly.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from solar_wind.cleaning import (
    clean_dataset,
    drop_missing,
    flag_outliers,
    identify_outliers_zscore,
    missing_report,
    remove_outliers,
    summarise_missing,
)
from solar_wind.constants import (
    DEFAULT_ARIMA_ORDER,
    DEFAULT_FORECAST_YEARS,
    DEFAULT_SARIMA_ORDER,
    DEFAULT_SARIMA_SEASONAL_ORDER,
    MONTH_COLS,
    PARAM_LABELS,
    get_param_label,
)
from solar_wind.forecasting import (
    ForecastResult,
    fit_arima_forecast,
    fit_sarima_forecast,
)
from solar_wind.io import (
    from_downloader_dataframe,
    load_dataset,
    load_downloader_export,
    load_from_external_downloader,
    load_nasa_power_monthly_csv,
    to_annual_wide,
    to_monthly_wide,
)
from solar_wind.plotting import (
    plot_annual_trend,
    plot_correlation_heatmap,
    plot_forecast,
    plot_monthly_trends,
)


def arima_forecast(
    data: pd.DataFrame,
    parameter: str,
    city: str,
    order: tuple[int, int, int] = DEFAULT_ARIMA_ORDER,
    forecast_periods: int = DEFAULT_FORECAST_YEARS,
    holdout_years: int = 5,
    save_path: str | Path | None = None,
    show: bool = False,
) -> pd.DataFrame:
    """Fit an annual ARIMA model, optionally plot it, and return the forecast DataFrame."""
    result = fit_arima_forecast(
        data,
        parameter=parameter,
        city=city,
        order=order,
        forecast_years=forecast_periods,
        holdout_years=holdout_years,
    )
    if show or save_path is not None:
        plot_forecast(result, save_path=save_path, show=show)

    label = get_param_label(parameter)
    rmse_text = f" (Holdout RMSE={result.rmse:.3f})" if result.rmse is not None else ""
    print(f"\nARIMA{order} forecast for {label} at {city}{rmse_text}:")
    print(result.forecast_df[["Year", "Forecast", "Lower_CI", "Upper_CI"]].to_string(index=False))
    return result.forecast_df


def sarima_forecast(
    data: pd.DataFrame,
    parameter: str,
    city: str,
    order: tuple[int, int, int] = DEFAULT_SARIMA_ORDER,
    seasonal_order: tuple[int, int, int, int] = DEFAULT_SARIMA_SEASONAL_ORDER,
    forecast_periods: int = DEFAULT_FORECAST_YEARS,
    holdout_years: int = 3,
    save_path: str | Path | None = None,
    show: bool = False,
) -> pd.DataFrame:
    """Fit a monthly SARIMA (``s=12``) model, optionally plot it, and return the forecast DataFrame."""
    result = fit_sarima_forecast(
        data,
        parameter=parameter,
        city=city,
        order=order,
        seasonal_order=seasonal_order,
        forecast_years=forecast_periods,
        holdout_years=holdout_years,
    )
    if show or save_path is not None:
        plot_forecast(result, history_tail_years=15, save_path=save_path, show=show)

    label = get_param_label(parameter)
    rmse_text = f" (Holdout RMSE={result.rmse:.3f})" if result.rmse is not None else ""
    print(f"\nMonthly SARIMA{order}x{seasonal_order} forecast for {label} at {city}{rmse_text}:")
    annual_summary = (
        result.forecast_df.groupby("Year")[["Forecast", "Lower_CI", "Upper_CI"]]
        .mean()
        .reset_index()
    )
    print(annual_summary.to_string(index=False))
    return result.forecast_df


__all__ = [
    "MONTH_COLS",
    "PARAM_LABELS",
    "ForecastResult",
    "arima_forecast",
    "clean_dataset",
    "drop_missing",
    "fit_arima_forecast",
    "fit_sarima_forecast",
    "flag_outliers",
    "from_downloader_dataframe",
    "identify_outliers_zscore",
    "load_dataset",
    "load_downloader_export",
    "load_from_external_downloader",
    "load_nasa_power_monthly_csv",
    "missing_report",
    "plot_annual_trend",
    "plot_correlation_heatmap",
    "plot_forecast",
    "plot_monthly_trends",
    "remove_outliers",
    "sarima_forecast",
    "summarise_missing",
    "to_annual_wide",
    "to_monthly_wide",
]
