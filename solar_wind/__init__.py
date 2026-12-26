"""Solar and Wind climate resource assessment, statistical climatology, and forecasting."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    # constants
    "DEFAULT_ARIMA_ORDER": ("solar_wind.constants", "DEFAULT_ARIMA_ORDER"),
    "DEFAULT_FORECAST_YEARS": ("solar_wind.constants", "DEFAULT_FORECAST_YEARS"),
    "DEFAULT_PARAMETERS": ("solar_wind.constants", "DEFAULT_PARAMETERS"),
    "DEFAULT_SARIMA_ORDER": ("solar_wind.constants", "DEFAULT_SARIMA_ORDER"),
    "DEFAULT_SARIMA_SEASONAL_ORDER": ("solar_wind.constants", "DEFAULT_SARIMA_SEASONAL_ORDER"),
    "EXTREME_PARAMETERS": ("solar_wind.constants", "EXTREME_PARAMETERS"),
    "MONTH_COLS": ("solar_wind.constants", "MONTH_COLS"),
    "NASA_POWER_CITIES": ("solar_wind.constants", "NASA_POWER_CITIES"),
    "PARAM_LABELS": ("solar_wind.constants", "PARAM_LABELS"),
    "PARAM_UNITS": ("solar_wind.constants", "PARAM_UNITS"),
    "SAMPLE_CITY_FILES": ("solar_wind.constants", "SAMPLE_CITY_FILES"),
    "get_param_label": ("solar_wind.constants", "get_param_label"),
    "get_param_unit": ("solar_wind.constants", "get_param_unit"),
    # io
    "DatasetMetadata": ("solar_wind.io", "DatasetMetadata"),
    "HourlyDataset": ("solar_wind.io", "HourlyDataset"),
    "compute_expected_ann": ("solar_wind.io", "compute_expected_ann"),
    "fetch_nasa_power_monthly": ("solar_wind.io", "fetch_nasa_power_monthly"),
    "from_downloader_dataframe": ("solar_wind.io", "from_downloader_dataframe"),
    "get_metadata": ("solar_wind.io", "get_metadata"),
    "load_dataset": ("solar_wind.io", "load_dataset"),
    "load_downloader_export": ("solar_wind.io", "load_downloader_export"),
    "load_from_external_downloader": ("solar_wind.io", "load_from_external_downloader"),
    "load_hourly_dataset": ("solar_wind.io", "load_hourly_dataset"),
    "load_nasa_power_monthly_csv": ("solar_wind.io", "load_nasa_power_monthly_csv"),
    "resolve_site_coords": ("solar_wind.io", "resolve_site_coords"),
    "to_annual_wide": ("solar_wind.io", "to_annual_wide"),
    "to_monthly_wide": ("solar_wind.io", "to_monthly_wide"),
    # cleaning
    "QualityReport": ("solar_wind.cleaning", "QualityReport"),
    "audit_annual_consistency": ("solar_wind.cleaning", "audit_annual_consistency"),
    "build_quality_report": ("solar_wind.cleaning", "build_quality_report"),
    "clean_dataset": ("solar_wind.cleaning", "clean_dataset"),
    "clean_dataset_with_report": ("solar_wind.cleaning", "clean_dataset_with_report"),
    "drop_missing": ("solar_wind.cleaning", "drop_missing"),
    "flag_outliers": ("solar_wind.cleaning", "flag_outliers"),
    "identify_outliers_iqr": ("solar_wind.cleaning", "identify_outliers_iqr"),
    "identify_outliers_modified_zscore": ("solar_wind.cleaning", "identify_outliers_modified_zscore"),
    "identify_outliers_zscore": ("solar_wind.cleaning", "identify_outliers_zscore"),
    "missing_report": ("solar_wind.cleaning", "missing_report"),
    "remove_outliers": ("solar_wind.cleaning", "remove_outliers"),
    "summarise_missing": ("solar_wind.cleaning", "summarise_missing"),
    "validate_physical_bounds": ("solar_wind.cleaning", "validate_physical_bounds"),
    # stats
    "ChangePointResult": ("solar_wind.stats", "ChangePointResult"),
    "CorrelationReport": ("solar_wind.stats", "CorrelationReport"),
    "GroupComparisonResult": ("solar_wind.stats", "GroupComparisonResult"),
    "TrendResult": ("solar_wind.stats", "TrendResult"),
    "analyze_series_trend": ("solar_wind.stats", "analyze_series_trend"),
    "benjamini_hochberg_fdr": ("solar_wind.stats", "benjamini_hochberg_fdr"),
    "compare_two_samples": ("solar_wind.stats", "compare_two_samples"),
    "compute_wmo_anomalies": ("solar_wind.stats", "compute_wmo_anomalies"),
    "deseasonalize_monthly": ("solar_wind.stats", "deseasonalize_monthly"),
    "effective_sample_size": ("solar_wind.stats", "effective_sample_size"),
    "mann_kendall_test": ("solar_wind.stats", "mann_kendall_test"),
    "ols_hac_trend": ("solar_wind.stats", "ols_hac_trend"),
    "pettitt_test": ("solar_wind.stats", "pettitt_test"),
    "sens_slope": ("solar_wind.stats", "sens_slope"),
    # analysis
    "available_parameters": ("solar_wind.analysis", "available_parameters"),
    "compare_city_summaries": ("solar_wind.analysis", "compare_city_summaries"),
    "compare_city_summaries_statistical": ("solar_wind.analysis", "compare_city_summaries_statistical"),
    "compute_annual_trends": ("solar_wind.analysis", "compute_annual_trends"),
    "compute_cross_parameter_correlation": ("solar_wind.analysis", "compute_cross_parameter_correlation"),
    "compute_cross_parameter_correlation_report": ("solar_wind.analysis", "compute_cross_parameter_correlation_report"),
    "compute_monthly_climatology": ("solar_wind.analysis", "compute_monthly_climatology"),
    "compute_parameter_summary": ("solar_wind.analysis", "compute_parameter_summary"),
    "extrapolate_wind_speed": ("solar_wind.analysis", "extrapolate_wind_speed"),
    # wind
    "ExtremeWindResult": ("solar_wind.wind", "ExtremeWindResult"),
    "REFERENCE_TURBINES": ("solar_wind.wind", "REFERENCE_TURBINES"),
    "TurbineSpec": ("solar_wind.wind", "TurbineSpec"),
    "WeibullFit": ("solar_wind.wind", "WeibullFit"),
    "WindResourceAssessment": ("solar_wind.wind", "WindResourceAssessment"),
    "assess_wind_resource": ("solar_wind.wind", "assess_wind_resource"),
    "compute_air_density": ("solar_wind.wind", "compute_air_density"),
    "estimate_extreme_wind_return_levels": ("solar_wind.wind", "estimate_extreme_wind_return_levels"),
    "extrapolate_wind_speed_log": ("solar_wind.wind", "extrapolate_wind_speed_log"),
    "fit_weibull": ("solar_wind.wind", "fit_weibull"),
    "simulate_turbine_yield": ("solar_wind.wind", "simulate_turbine_yield"),
    # solar
    "SolarResourceAssessment": ("solar_wind.solar", "SolarResourceAssessment"),
    "assess_solar_resource": ("solar_wind.solar", "assess_solar_resource"),
    "compute_poa_irradiance": ("solar_wind.solar", "compute_poa_irradiance"),
    "erbs_diffuse_fraction": ("solar_wind.solar", "erbs_diffuse_fraction"),
    "extraterrestrial_daily_ghi": ("solar_wind.solar", "extraterrestrial_daily_ghi"),
    "find_optimal_tilt": ("solar_wind.solar", "find_optimal_tilt"),
    # hybrid
    "ComplementarityAssessment": ("solar_wind.hybrid", "ComplementarityAssessment"),
    "LCOEResult": ("solar_wind.hybrid", "LCOEResult"),
    "assess_hybrid_complementarity": ("solar_wind.hybrid", "assess_hybrid_complementarity"),
    "compute_lcoe": ("solar_wind.hybrid", "compute_lcoe"),
    "lcoe_sensitivity_tornado": ("solar_wind.hybrid", "lcoe_sensitivity_tornado"),
    # forecasting
    "BenchmarkSummary": ("solar_wind.forecasting", "BenchmarkSummary"),
    "ForecastResult": ("solar_wind.forecasting", "ForecastResult"),
    "ResidualDiagnostics": ("solar_wind.forecasting", "ResidualDiagnostics"),
    "benchmark_forecasts": ("solar_wind.forecasting", "benchmark_forecasts"),
    "diebold_mariano_test": ("solar_wind.forecasting", "diebold_mariano_test"),
    "fit_arima_forecast": ("solar_wind.forecasting", "fit_arima_forecast"),
    "fit_sarima_forecast": ("solar_wind.forecasting", "fit_sarima_forecast"),
    "prepare_annual_series": ("solar_wind.forecasting", "prepare_annual_series"),
    "prepare_monthly_series": ("solar_wind.forecasting", "prepare_monthly_series"),
    "run_residual_diagnostics": ("solar_wind.forecasting", "run_residual_diagnostics"),
    # evals & reporting
    "EvalReport": ("solar_wind.evals", "EvalReport"),
    "run_evaluation_suite": ("solar_wind.evals", "run_evaluation_suite"),
    "generate_research_report": ("solar_wind.reporting", "generate_research_report"),
    # plotting
    "plot_annual_trend": ("solar_wind.plotting", "plot_annual_trend"),
    "plot_city_annual_comparison": ("solar_wind.plotting", "plot_city_annual_comparison"),
    "plot_city_monthly_boxplot": ("solar_wind.plotting", "plot_city_monthly_boxplot"),
    "plot_city_monthly_heatmaps": ("solar_wind.plotting", "plot_city_monthly_heatmaps"),
    "plot_correlation_heatmap": ("solar_wind.plotting", "plot_correlation_heatmap"),
    "plot_forecast": ("solar_wind.plotting", "plot_forecast"),
    "plot_monthly_trends": ("solar_wind.plotting", "plot_monthly_trends"),
    # pipeline
    "run_city_analysis": ("solar_wind.pipeline", "run_city_analysis"),
    "run_city_comparison": ("solar_wind.pipeline", "run_city_comparison"),
}

__all__ = sorted(_EXPORTS.keys())
__version__ = "2.0.0"


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
