"""High-level orchestration pipelines for single-city analysis and city comparison."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from solar_wind.analysis import (
    available_parameters,
    compare_city_summaries,
    compute_parameter_summary,
)
from solar_wind.cleaning import clean_dataset
from solar_wind.constants import (
    DEFAULT_ARIMA_ORDER,
    DEFAULT_FORECAST_YEARS,
    DEFAULT_SARIMA_ORDER,
    DEFAULT_SARIMA_SEASONAL_ORDER,
)
from solar_wind.forecasting import ForecastResult, fit_arima_forecast, fit_sarima_forecast
from solar_wind.plotting import (
    plot_annual_trend,
    plot_city_annual_comparison,
    plot_city_monthly_boxplot,
    plot_city_monthly_heatmaps,
    plot_correlation_heatmap,
    plot_forecast,
    plot_monthly_trends,
)

logger = logging.getLogger(__name__)


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "city"


def run_city_analysis(
    csv_path: str | Path,
    city: str,
    parameters: Sequence[str] | None = None,
    output_dir: str | Path | None = None,
    show: bool = False,
    arima_order: tuple[int, int, int] = DEFAULT_ARIMA_ORDER,
    sarima_order: tuple[int, int, int] = DEFAULT_SARIMA_ORDER,
    sarima_seasonal_order: tuple[int, int, int, int] = DEFAULT_SARIMA_SEASONAL_ORDER,
    forecast_years: int = DEFAULT_FORECAST_YEARS,
    remove_outlier_rows: bool = False,
    run_forecasts: bool = True,
) -> dict[str, Any]:
    """Run the complete analysis pipeline for a single city dataset."""
    out_path = Path(output_dir) if output_dir is not None else None
    city_slug = _slugify(city)
    saved_files: list[Path] = []

    print("=" * 68)
    print(f"Task 1: Data Overview & Cleaning — {city}")
    print("=" * 68)
    data = clean_dataset(csv_path, remove_outlier_rows=remove_outlier_rows)
    params = list(parameters) if parameters is not None else available_parameters(data)

    summary_df = compute_parameter_summary(data, parameters=params)
    print("\nParameter Summary:")
    print(summary_df.to_string(index=False))

    print("\n" + "=" * 68)
    print(f"Task 2: Time-Series & Cross-Parameter Visualisation — {city}")
    print("=" * 68)

    for param in params:
        annual_file = out_path / f"{city_slug}_{param}_annual.png" if out_path else None
        fig = plot_annual_trend(data, param, city, save_path=annual_file, show=show)
        if fig is not None:
            if annual_file is not None:
                saved_files.append(annual_file)
            if not show:
                plt.close(fig)

        monthly_file = out_path / f"{city_slug}_{param}_monthly.png" if out_path else None
        fig = plot_monthly_trends(
            data, city, parameter=param, save_path=monthly_file, show=show
        )
        if fig is not None:
            if monthly_file is not None:
                saved_files.append(monthly_file)
            if not show:
                plt.close(fig)

    corr_file = out_path / f"{city_slug}_correlation_monthly.png" if out_path else None
    fig = plot_correlation_heatmap(
        data, city, resolution="monthly", parameters=params, save_path=corr_file, show=show
    )
    if fig is not None:
        if corr_file is not None:
            saved_files.append(corr_file)
        if not show:
            plt.close(fig)

    arima_results: dict[str, ForecastResult] = {}
    sarima_results: dict[str, ForecastResult] = {}

    if run_forecasts:
        print("\n" + "=" * 68)
        print(f"Task 3: Annual ARIMA Forecasting — {city}")
        print("=" * 68)
        for param in params:
            try:
                res = fit_arima_forecast(
                    data,
                    param,
                    city,
                    order=arima_order,
                    forecast_years=forecast_years,
                )
            except ValueError as exc:
                logger.warning("Skipping ARIMA for %s (%s): %s", param, city, exc)
                continue
            arima_results[param] = res
            rmse_str = f"{res.rmse:.3f}" if res.rmse is not None else "N/A"
            print(f"\nARIMA{res.order} — {param} | Holdout RMSE={rmse_str} | AIC={res.aic:.1f}")
            print(res.forecast_df[["Year", "Forecast", "Lower_CI", "Upper_CI"]].to_string(index=False))

            fc_file = out_path / f"{city_slug}_{param}_arima.png" if out_path else None
            fig = plot_forecast(res, save_path=fc_file, show=show)
            if fc_file is not None:
                saved_files.append(fc_file)
            if not show:
                plt.close(fig)

        print("\n" + "=" * 68)
        print(f"Task 4: Monthly SARIMA (s=12) Forecasting — {city}")
        print("=" * 68)
        for param in params:
            try:
                res = fit_sarima_forecast(
                    data,
                    param,
                    city,
                    order=sarima_order,
                    seasonal_order=sarima_seasonal_order,
                    forecast_years=forecast_years,
                )
            except ValueError as exc:
                logger.warning("Skipping SARIMA for %s (%s): %s", param, city, exc)
                continue
            sarima_results[param] = res
            rmse_str = f"{res.rmse:.3f}" if res.rmse is not None else "N/A"
            print(
                f"\nSARIMA{res.order}x{res.seasonal_order} — {param} "
                f"| Holdout RMSE={rmse_str} | AIC={res.aic:.1f}"
            )
            annual_preview = (
                res.forecast_df.groupby("Year")[["Forecast", "Lower_CI", "Upper_CI"]]
                .mean()
                .reset_index()
            )
            print(annual_preview.to_string(index=False))

            fc_file = out_path / f"{city_slug}_{param}_sarima.png" if out_path else None
            fig = plot_forecast(
                res, history_tail_years=15, save_path=fc_file, show=show
            )
            if fc_file is not None:
                saved_files.append(fc_file)
            if not show:
                plt.close(fig)

    return {
        "city": city,
        "data": data,
        "summary": summary_df,
        "arima": arima_results,
        "sarima": sarima_results,
        "saved_files": saved_files,
    }


def run_city_comparison(
    city_a_path: str | Path,
    city_a_name: str,
    city_b_path: str | Path,
    city_b_name: str,
    parameters: Sequence[str] | None = None,
    output_dir: str | Path | None = None,
    show: bool = False,
    remove_outlier_rows: bool = False,
) -> dict[str, Any]:
    """Run a side-by-side comparison between two city climate datasets."""
    out_path = Path(output_dir) if output_dir is not None else None
    saved_files: list[Path] = []

    print("=" * 68)
    print(f"Loading and cleaning: {city_a_name}")
    print("=" * 68)
    city_a_df = clean_dataset(city_a_path, remove_outlier_rows=remove_outlier_rows)

    print("\n" + "=" * 68)
    print(f"Loading and cleaning: {city_b_name}")
    print("=" * 68)
    city_b_df = clean_dataset(city_b_path, remove_outlier_rows=remove_outlier_rows)

    params = (
        list(parameters)
        if parameters is not None
        else list(
            dict.fromkeys(available_parameters(city_a_df) + available_parameters(city_b_df))
        )
    )

    summary_df = compare_city_summaries(
        city_a_df, city_a_name, city_b_df, city_b_name, parameters=params
    )
    print("\n" + "=" * 68)
    print("SUMMARY STATISTICS COMPARISON")
    print("=" * 68)
    print(summary_df.to_string(index=False))

    pair_slug = f"{_slugify(city_a_name)}_vs_{_slugify(city_b_name)}"
    for param in params:
        ann_file = out_path / f"{pair_slug}_{param}_annual.png" if out_path else None
        fig = plot_city_annual_comparison(
            city_a_df,
            city_a_name,
            city_b_df,
            city_b_name,
            param,
            save_path=ann_file,
            show=show,
        )
        if fig is not None:
            if ann_file is not None:
                saved_files.append(ann_file)
            if not show:
                plt.close(fig)

        box_file = out_path / f"{pair_slug}_{param}_boxplot.png" if out_path else None
        fig = plot_city_monthly_boxplot(
            city_a_df,
            city_a_name,
            city_b_df,
            city_b_name,
            param,
            save_path=box_file,
            show=show,
        )
        if fig is not None:
            if box_file is not None:
                saved_files.append(box_file)
            if not show:
                plt.close(fig)

    heatmap_file = out_path / f"{pair_slug}_monthly_heatmaps.png" if out_path else None
    fig = plot_city_monthly_heatmaps(
        city_a_df,
        city_a_name,
        city_b_df,
        city_b_name,
        parameters=params,
        save_path=heatmap_file,
        show=show,
    )
    if fig is not None:
        if heatmap_file is not None:
            saved_files.append(heatmap_file)
        if not show:
            plt.close(fig)

    print("\nComparison complete.")
    return {
        "city_a_name": city_a_name,
        "city_b_name": city_b_name,
        "city_a_data": city_a_df,
        "city_b_data": city_b_df,
        "summary": summary_df,
        "saved_files": saved_files,
    }
