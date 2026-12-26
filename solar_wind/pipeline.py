"""High-level orchestration pipelines for analysis, comparison, resource assessment, and evals."""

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
    compare_city_summaries_statistical,
    compute_annual_trends,
    compute_parameter_summary,
)
from solar_wind.cleaning import clean_dataset_with_report
from solar_wind.constants import (
    DEFAULT_ARIMA_ORDER,
    DEFAULT_FORECAST_YEARS,
    DEFAULT_SARIMA_ORDER,
    DEFAULT_SARIMA_SEASONAL_ORDER,
)
from solar_wind.forecasting import (
    ForecastResult,
    benchmark_forecasts,
    fit_arima_forecast,
    fit_sarima_forecast,
)
from solar_wind.hybrid import assess_hybrid_complementarity
from solar_wind.io import to_monthly_wide
from solar_wind.plotting import (
    plot_anomaly_bars,
    plot_annual_trend,
    plot_city_annual_comparison,
    plot_city_monthly_boxplot,
    plot_city_monthly_heatmaps,
    plot_climatology_envelope,
    plot_correlation_heatmap,
    plot_cv_leaderboard,
    plot_forecast,
    plot_hybrid_complementarity,
    plot_monthly_trends,
    plot_raw_vs_deseasonalized_correlation,
    plot_solar_resource_profile,
    plot_weibull_and_extremes,
)
from solar_wind.solar import assess_solar_resource
from solar_wind.wind import assess_wind_resource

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

    print("=" * 72)
    print(f"Task 1: Data Overview, Metadata & QA/QC — {city}")
    print("=" * 72)
    data, metadata, qc_report = clean_dataset_with_report(
        csv_path, remove_outlier_rows=remove_outlier_rows
    )
    params = list(parameters) if parameters is not None else available_parameters(data)

    print(
        f"Source: {metadata.source_name} | lat={metadata.latitude}, lon={metadata.longitude}, "
        f"elev={metadata.elevation_m} m | QA/QC={'PASS' if qc_report.passed else 'FAIL'}"
    )
    summary_df = compute_parameter_summary(data, parameters=params)
    print("\nParameter Summary:")
    print(summary_df.round(3).to_string(index=False))

    trends_df = compute_annual_trends(data, parameters=params)
    if not trends_df.empty:
        print("\nTrend & Change-Point Tests (Hamed-Rao MK, Sen's Slope, Pettitt):")
        print(
            trends_df[
                ["Parameter", "Sens Slope / Decade", "MK p (Hamed-Rao)", "Trend", "Change Year", "Pettitt p"]
            ]
            .round(4)
            .to_string(index=False)
        )

    print("\n" + "=" * 72)
    print(f"Task 2: Time-Series, Climatology & Anomaly Visualisation — {city}")
    print("=" * 72)

    for param in params:
        annual_file = out_path / f"{city_slug}_{param}_annual.png" if out_path else None
        fig = plot_annual_trend(data, param, city, save_path=annual_file, show=show)
        if fig is not None:
            if annual_file is not None:
                saved_files.append(annual_file)
            if not show:
                plt.close(fig)

        monthly_file = out_path / f"{city_slug}_{param}_monthly.png" if out_path else None
        fig = plot_monthly_trends(data, city, parameter=param, save_path=monthly_file, show=show)
        if fig is not None:
            if monthly_file is not None:
                saved_files.append(monthly_file)
            if not show:
                plt.close(fig)

        if out_path:
            env_file = out_path / f"{city_slug}_{param}_climatology.png"
            fig = plot_climatology_envelope(data, param, city, save_path=env_file, show=show)
            if fig is not None:
                saved_files.append(env_file)
                if not show:
                    plt.close(fig)

            anom_file = out_path / f"{city_slug}_{param}_anomalies.png"
            fig = plot_anomaly_bars(data, param, city, save_path=anom_file, show=show)
            if fig is not None:
                saved_files.append(anom_file)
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

    if out_path:
        des_file = out_path / f"{city_slug}_correlation_raw_vs_deseasonalized.png"
        fig = plot_raw_vs_deseasonalized_correlation(data, city, parameters=params, save_path=des_file, show=show)
        if fig is not None:
            saved_files.append(des_file)
            if not show:
                plt.close(fig)

    arima_results: dict[str, ForecastResult] = {}
    sarima_results: dict[str, ForecastResult] = {}

    if run_forecasts:
        print("\n" + "=" * 72)
        print(f"Task 3: Annual ARIMA Forecasting — {city}")
        print("=" * 72)
        for param in params:
            try:
                res = fit_arima_forecast(
                    data, param, city, order=arima_order, forecast_years=forecast_years
                )
            except ValueError as exc:
                logger.warning("Skipping ARIMA for %s (%s): %s", param, city, exc)
                continue
            arima_results[param] = res
            rmse_str = f"{res.rmse:.3f}" if res.rmse is not None else "N/A"
            mase_str = f"{res.mase:.3f}" if res.mase is not None else "N/A"
            print(f"\nARIMA{res.order} ({res.engine}) — {param} | RMSE={rmse_str} | MASE={mase_str} | AICc={res.aic:.1f}")
            print(res.forecast_df[["Year", "Forecast", "Lower_CI", "Upper_CI"]].to_string(index=False))

            fc_file = out_path / f"{city_slug}_{param}_arima.png" if out_path else None
            fig = plot_forecast(res, save_path=fc_file, show=show)
            if fc_file is not None:
                saved_files.append(fc_file)
            if not show:
                plt.close(fig)

        print("\n" + "=" * 72)
        print(f"Task 4: Monthly SARIMA (s=12) Forecasting — {city}")
        print("=" * 72)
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
            mase_str = f"{res.mase:.3f}" if res.mase is not None else "N/A"
            print(f"\nSARIMA{res.order}x{res.seasonal_order} ({res.engine}) — {param} | RMSE={rmse_str} | MASE={mase_str} | AICc={res.aic:.1f}")
            annual_preview = (
                res.forecast_df.groupby("Year")[["Forecast", "Lower_CI", "Upper_CI"]]
                .mean()
                .reset_index()
            )
            print(annual_preview.to_string(index=False))

            fc_file = out_path / f"{city_slug}_{param}_sarima.png" if out_path else None
            fig = plot_forecast(res, history_tail_years=15, save_path=fc_file, show=show)
            if fc_file is not None:
                saved_files.append(fc_file)
            if not show:
                plt.close(fig)

    return {
        "city": city,
        "metadata": metadata,
        "quality_report": qc_report,
        "data": data,
        "summary": summary_df,
        "trends": trends_df,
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
    """Run a period-aligned statistical side-by-side comparison between two cities."""
    out_path = Path(output_dir) if output_dir is not None else None
    saved_files: list[Path] = []

    city_a_df, _, _ = clean_dataset_with_report(city_a_path, remove_outlier_rows=remove_outlier_rows)
    city_b_df, _, _ = clean_dataset_with_report(city_b_path, remove_outlier_rows=remove_outlier_rows)

    params = (
        list(parameters)
        if parameters is not None
        else list(dict.fromkeys(available_parameters(city_a_df) + available_parameters(city_b_df)))
    )

    summary_df = compare_city_summaries(city_a_df, city_a_name, city_b_df, city_b_name, parameters=params, align_overlap=True)
    stats_df = compare_city_summaries_statistical(city_a_df, city_a_name, city_b_df, city_b_name, parameters=params, align_overlap=True)

    print("=" * 72)
    print(f"PERIOD-ALIGNED STATISTICAL COMPARISON: {city_a_name} vs {city_b_name}")
    print("=" * 72)
    print(summary_df.round(3).to_string(index=False))
    if not stats_df.empty:
        print("\nHypothesis Tests & Effect Sizes:")
        print(stats_df[["Parameter", "Period", "Paired", "Diff (A - B)", "Nonparam p-value", "Hedges g", "Cliffs delta"]].round(4).to_string(index=False))

    pair_slug = f"{_slugify(city_a_name)}_vs_{_slugify(city_b_name)}"
    for param in params:
        ann_file = out_path / f"{pair_slug}_{param}_annual.png" if out_path else None
        fig = plot_city_annual_comparison(city_a_df, city_a_name, city_b_df, city_b_name, param, save_path=ann_file, show=show)
        if fig is not None:
            if ann_file is not None:
                saved_files.append(ann_file)
            if not show:
                plt.close(fig)

        box_file = out_path / f"{pair_slug}_{param}_boxplot.png" if out_path else None
        fig = plot_city_monthly_boxplot(city_a_df, city_a_name, city_b_df, city_b_name, param, save_path=box_file, show=show)
        if fig is not None:
            if box_file is not None:
                saved_files.append(box_file)
            if not show:
                plt.close(fig)

    heatmap_file = out_path / f"{pair_slug}_monthly_heatmaps.png" if out_path else None
    fig = plot_city_monthly_heatmaps(city_a_df, city_a_name, city_b_df, city_b_name, parameters=params, save_path=heatmap_file, show=show)
    if fig is not None:
        if heatmap_file is not None:
            saved_files.append(heatmap_file)
        if not show:
            plt.close(fig)

    return {
        "city_a_name": city_a_name,
        "city_b_name": city_b_name,
        "city_a_data": city_a_df,
        "city_b_data": city_b_df,
        "summary": summary_df,
        "statistics": stats_df,
        "saved_files": saved_files,
    }


def run_resource_assessment(
    csv_path: str | Path,
    city: str,
    *,
    turbine: str = "IEC_Class_II_3MW",
    output_dir: str | Path | None = None,
    show: bool = False,
) -> dict[str, Any]:
    """Run coupled wind, solar PV, and hybrid complementarity resource assessments."""
    out_path = Path(output_dir) if output_dir is not None else None
    df, meta, _ = clean_dataset_with_report(csv_path)
    city_slug = _slugify(city)
    wide_m = to_monthly_wide(df)
    results: dict[str, Any] = {"city": city, "metadata": meta, "saved_files": []}

    if "WS50M" in wide_m.columns:
        wind = assess_wind_resource(df, city, turbine=turbine)
        results["wind"] = wind
        print(f"=== Wind Resource: {city} ===")
        print(f"  Hub={wind.hub_height_m:.0f}m | rho={wind.mean_air_density_kg_m3:.3f} kg/m³ | mean={wind.mean_ws_hub_ms:.2f} m/s")
        print(f"  Weibull(50m): k={wind.weibull_ref.shape_k:.2f}, c={wind.weibull_ref.scale_c:.2f}, WPD={wind.weibull_ref.weibull_wpd_w_m2:.0f} W/m²")
        print(f"  Turbine {wind.turbine_yield.turbine_name}: Net AEP={wind.turbine_yield.net_aep_mwh:.0f} MWh/yr, CF={wind.turbine_yield.net_capacity_factor * 100:.1f}%")
        if wind.extreme_wind:
            print(f"  Gumbel V_50={wind.extreme_wind.return_levels_ms[50]:.1f} m/s ({wind.extreme_wind.iec_wind_class_estimate})")
        if out_path:
            fp = out_path / f"{city_slug}_wind_weibull_extremes.png"
            fig = plot_weibull_and_extremes(wind, wide_m["WS50M"].dropna().to_numpy(), save_path=fp, show=show)
            results["saved_files"].append(fp)
            if not show:
                plt.close(fig)

    if "ALLSKY_SFC_SW_DWN" in wide_m.columns:
        solar = assess_solar_resource(df, city)
        results["solar"] = solar
        print(f"\n=== Solar Resource: {city} ===")
        print(f"  Opt tilt={solar.optimal_tilt_deg:.0f}° (+{solar.tilt_gain_pct:.1f}%) | GHI={solar.annual_ghi_kwh_m2:.0f} | POA={solar.annual_poa_opt_kwh_m2:.0f} kWh/m²/yr")
        print(f"  Kt={solar.mean_clearness_index_kt:.3f} | NOCT T_cell={solar.mean_cell_temp_c:.1f}°C | PR={solar.performance_ratio * 100:.1f}% | CF={solar.capacity_factor * 100:.1f}%")
        print(f"  P50={solar.p50_yield_kwh_kwp_yr:.0f} | P90={solar.p90_yield_kwh_kwp_yr:.0f} kWh/kWp/yr")
        if out_path:
            fp = out_path / f"{city_slug}_solar_profile.png"
            fig = plot_solar_resource_profile(solar, save_path=fp, show=show)
            results["saved_files"].append(fp)
            if not show:
                plt.close(fig)

    if {"WS50M", "ALLSKY_SFC_SW_DWN"}.issubset(set(wide_m.columns)):
        comp = assess_hybrid_complementarity(df, city)
        results["hybrid"] = comp
        print(f"\n=== Hybrid Complementarity: {city} ===")
        print(f"  r_raw={comp.raw_pearson_r:+.3f}, r_deseas={comp.deseasonalized_pearson_r:+.3f}, kappa_t={comp.beluco_time_index_kt:.2f}")
        print(f"  Optimal mix={comp.optimal_solar_share_min_cv * 100:.0f}% Solar / {(1 - comp.optimal_solar_share_min_cv) * 100:.0f}% Wind | Hybrid CV={comp.optimal_hybrid_cv_pct:.1f}% (var red={comp.variance_reduction_vs_best_pct:.1f}%)")
        if out_path:
            fp = out_path / f"{city_slug}_hybrid_complementarity.png"
            fig = plot_hybrid_complementarity(comp, save_path=fp, show=show)
            results["saved_files"].append(fp)
            if not show:
                plt.close(fig)

    return results


def run_forecast_tournament(
    csv_path: str | Path,
    city: str,
    parameter: str,
    *,
    frequency: str = "monthly",
    horizon: int | None = None,
    n_origins: int = 6,
    forecast_years: int = 5,
    output_dir: str | Path | None = None,
    show: bool = False,
) -> dict[str, Any]:
    """Run rolling-origin CV forecasting tournament and save leaderboard + forecast charts."""
    out_path = Path(output_dir) if output_dir is not None else None
    df, _, _ = clean_dataset_with_report(csv_path)
    bm = benchmark_forecasts(
        df,
        parameter,
        city,
        frequency=frequency,  # type: ignore[arg-type]
        horizon=horizon,
        n_origins=n_origins,
        forecast_years=forecast_years,
    )
    print(f"=== Forecasting Tournament: {city} | {parameter} ({frequency}, h={bm.horizon}, {bm.n_origins} origins) ===")
    print(bm.leaderboard.round(4).to_string(index=False))
    print(f"\nWinner: {bm.best_model}")
    if not bm.dm_tests_vs_best.empty:
        print("\nDiebold-Mariano Tests (vs Winner):")
        print(bm.dm_tests_vs_best.round(4).to_string(index=False))

    saved_files: list[Path] = []
    if out_path:
        slug = _slugify(city)
        lb_file = out_path / f"{slug}_{parameter}_{frequency}_leaderboard.png"
        fig = plot_cv_leaderboard(bm, save_path=lb_file, show=show)
        saved_files.append(lb_file)
        if not show:
            plt.close(fig)

        fc_file = out_path / f"{slug}_{parameter}_{frequency}_best_forecast.png"
        fig = plot_forecast(bm.best_forecast, history_tail_years=15 if frequency == "monthly" else None, save_path=fc_file, show=show)
        saved_files.append(fc_file)
        if not show:
            plt.close(fig)

    return {"benchmark": bm, "saved_files": saved_files}
