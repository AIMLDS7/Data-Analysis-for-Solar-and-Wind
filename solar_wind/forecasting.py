"""Time-series forecasting (Annual ARIMA & True Monthly SARIMA) with holdout evaluation."""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from solar_wind.constants import (
    DEFAULT_ARIMA_ORDER,
    DEFAULT_FORECAST_YEARS,
    DEFAULT_SARIMA_ORDER,
    DEFAULT_SARIMA_SEASONAL_ORDER,
)
from solar_wind.io import to_monthly_wide

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ForecastResult:
    """Structured result shared by both ARIMA and SARIMA forecasting routines."""

    model_name: Literal["ARIMA", "SARIMA"]
    parameter: str
    city: str
    frequency: Literal["annual", "monthly"]
    order: tuple[int, int, int]
    seasonal_order: tuple[int, int, int, int] | None
    history: pd.Series
    forecast_df: pd.DataFrame
    holdout_df: pd.DataFrame | None
    rmse: float | None
    mae: float | None
    converged: bool
    aic: float


def prepare_annual_series(df: pd.DataFrame, parameter: str) -> pd.Series:
    """Extract a sorted, regular-frequency (``YS``) annual series for ``parameter``."""
    subset = df.loc[df["PARAMETER"] == parameter, ["YEAR", "ANN"]].dropna(subset=["ANN"])
    if subset.empty:
        raise ValueError(f"No annual data found for PARAMETER='{parameter}'.")

    grouped = subset.groupby("YEAR", as_index=True)["ANN"].mean().sort_index()
    dates = pd.to_datetime(grouped.index.astype(int).astype(str) + "-01-01")
    series = pd.Series(grouped.to_numpy(dtype=float), index=dates, name=parameter)

    full_index = pd.date_range(series.index.min(), series.index.max(), freq="YS")
    series = series.reindex(full_index)
    missing_gaps = int(series.isna().sum())
    if missing_gaps > 0:
        logger.warning(
            "Interpolating %d internal annual gap(s) for PARAMETER='%s' to maintain regular YS frequency.",
            missing_gaps,
            parameter,
        )
        series = series.interpolate(method="linear")
    return series


def prepare_monthly_series(df: pd.DataFrame, parameter: str) -> pd.Series:
    """Extract a sorted, regular-frequency (``MS``) monthly series for ``parameter``."""
    wide = to_monthly_wide(df)
    if parameter not in wide.columns:
        raise ValueError(f"No monthly data found for PARAMETER='{parameter}'.")

    series = wide[parameter].copy()
    first_valid = series.first_valid_index()
    last_valid = series.last_valid_index()
    if first_valid is None or last_valid is None:
        raise ValueError(f"All monthly values are NaN for PARAMETER='{parameter}'.")

    series = series.loc[first_valid:last_valid]
    full_index = pd.date_range(first_valid, last_valid, freq="MS")
    series = series.reindex(full_index)

    missing_gaps = int(series.isna().sum())
    if missing_gaps > 0:
        logger.warning(
            "Interpolating %d internal monthly gap(s) for PARAMETER='%s' to maintain regular MS frequency.",
            missing_gaps,
            parameter,
        )
        series = series.interpolate(method="time")
    series.name = parameter
    return series


def _extract_converged(model_fit: object) -> bool:
    mle_retvals = getattr(model_fit, "mle_retvals", None)
    if isinstance(mle_retvals, dict) and "converged" in mle_retvals:
        return bool(mle_retvals["converged"])
    return True


def _build_forecast_df(
    forecast_index: pd.DatetimeIndex,
    predicted: pd.Series,
    conf_int: pd.DataFrame,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Date": forecast_index,
            "Year": forecast_index.year,
            "Forecast": np.asarray(predicted, dtype=float),
            "Lower_CI": np.asarray(conf_int.iloc[:, 0], dtype=float),
            "Upper_CI": np.asarray(conf_int.iloc[:, 1], dtype=float),
        }
    )


def fit_arima_forecast(
    df: pd.DataFrame,
    parameter: str,
    city: str,
    order: tuple[int, int, int] = DEFAULT_ARIMA_ORDER,
    forecast_years: int = DEFAULT_FORECAST_YEARS,
    holdout_years: int = 5,
    alpha: float = 0.05,
) -> ForecastResult:
    """Fit an annual ARIMA model with 95% confidence intervals and holdout RMSE/MAE."""
    if forecast_years < 1:
        raise ValueError("forecast_years must be at least 1.")

    series = prepare_annual_series(df, parameter)
    min_train = max(8, sum(order) + 3)
    if len(series) < min_train:
        raise ValueError(
            f"Need at least {min_train} annual observations for ARIMA{order}, "
            f"got {len(series)} for PARAMETER='{parameter}'."
        )

    holdout_df: pd.DataFrame | None = None
    rmse: float | None = None
    mae: float | None = None

    if holdout_years > 0 and (len(series) - holdout_years) >= min_train:
        train = series.iloc[:-holdout_years]
        test = series.iloc[-holdout_years:]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            eval_fit = ARIMA(train, order=order).fit()
        eval_pred = np.asarray(eval_fit.forecast(steps=holdout_years), dtype=float)
        rmse = float(np.sqrt(mean_squared_error(test.to_numpy(dtype=float), eval_pred)))
        mae = float(mean_absolute_error(test.to_numpy(dtype=float), eval_pred))
        holdout_df = pd.DataFrame(
            {
                "Date": test.index,
                "Actual": test.to_numpy(dtype=float),
                "Predicted": eval_pred,
            }
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model_fit = ARIMA(series, order=order).fit()

    converged = _extract_converged(model_fit)
    if not converged:
        logger.warning(
            "ARIMA%s did not fully converge for %s (%s).", order, parameter, city
        )

    fc = model_fit.get_forecast(steps=forecast_years)
    forecast_index = pd.date_range(
        series.index[-1] + pd.offsets.YearBegin(1),
        periods=forecast_years,
        freq="YS",
    )
    forecast_df = _build_forecast_df(
        forecast_index,
        fc.predicted_mean,
        fc.conf_int(alpha=alpha),
    )

    return ForecastResult(
        model_name="ARIMA",
        parameter=parameter,
        city=city,
        frequency="annual",
        order=order,
        seasonal_order=None,
        history=series,
        forecast_df=forecast_df,
        holdout_df=holdout_df,
        rmse=rmse,
        mae=mae,
        converged=converged,
        aic=float(model_fit.aic),
    )


def fit_sarima_forecast(
    df: pd.DataFrame,
    parameter: str,
    city: str,
    order: tuple[int, int, int] = DEFAULT_SARIMA_ORDER,
    seasonal_order: tuple[int, int, int, int] = DEFAULT_SARIMA_SEASONAL_ORDER,
    forecast_years: int = DEFAULT_FORECAST_YEARS,
    holdout_years: int = 3,
    alpha: float = 0.05,
    maxiter: int = 100,
) -> ForecastResult:
    """Fit a true monthly SARIMA (``s=12``) model on ``JAN..DEC`` data with holdout evaluation."""
    if forecast_years < 1:
        raise ValueError("forecast_years must be at least 1.")

    series = prepare_monthly_series(df, parameter)
    season_period = seasonal_order[3]
    min_seasonal_cycles = max(3, seasonal_order[0] + seasonal_order[1] + seasonal_order[2] + 1)
    min_train = max(24, min_seasonal_cycles * season_period) if season_period > 1 else 24
    if len(series) < min_train:
        raise ValueError(
            f"Need at least {min_train} monthly observations for SARIMA{order}x{seasonal_order}, "
            f"got {len(series)} for PARAMETER='{parameter}'."
        )

    holdout_steps = holdout_years * 12
    holdout_df: pd.DataFrame | None = None
    rmse: float | None = None
    mae: float | None = None

    if holdout_steps > 0 and (len(series) - holdout_steps) >= min_train:
        train = series.iloc[:-holdout_steps]
        test = series.iloc[-holdout_steps:]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            eval_fit = SARIMAX(
                train,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False, maxiter=maxiter)
        eval_pred = np.asarray(eval_fit.forecast(steps=holdout_steps), dtype=float)
        rmse = float(np.sqrt(mean_squared_error(test.to_numpy(dtype=float), eval_pred)))
        mae = float(mean_absolute_error(test.to_numpy(dtype=float), eval_pred))
        holdout_df = pd.DataFrame(
            {
                "Date": test.index,
                "Actual": test.to_numpy(dtype=float),
                "Predicted": eval_pred,
            }
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model_fit = SARIMAX(
            series,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False, maxiter=maxiter)

    converged = _extract_converged(model_fit)
    if not converged:
        logger.warning(
            "SARIMA%sx%s did not fully converge for %s (%s).",
            order,
            seasonal_order,
            parameter,
            city,
        )

    forecast_steps = forecast_years * 12
    fc = model_fit.get_forecast(steps=forecast_steps)
    forecast_index = pd.date_range(
        series.index[-1] + pd.offsets.MonthBegin(1),
        periods=forecast_steps,
        freq="MS",
    )
    forecast_df = _build_forecast_df(
        forecast_index,
        fc.predicted_mean,
        fc.conf_int(alpha=alpha),
    )

    return ForecastResult(
        model_name="SARIMA",
        parameter=parameter,
        city=city,
        frequency="monthly",
        order=order,
        seasonal_order=seasonal_order,
        history=series,
        forecast_df=forecast_df,
        holdout_df=holdout_df,
        rmse=rmse,
        mae=mae,
        converged=converged,
        aic=float(model_fit.aic),
    )
