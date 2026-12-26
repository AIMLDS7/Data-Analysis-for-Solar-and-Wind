"""Analytical computations for solar and wind climatology, trends, and city benchmarking."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from solar_wind.constants import DEFAULT_PARAMETERS, MONTH_COLS, get_param_label
from solar_wind.io import to_annual_wide, to_monthly_wide
from solar_wind.stats import (
    CorrelationReport,
    analyze_series_trend,
    compare_two_samples,
    correlation_matrix_with_inference,
    pettitt_test,
)


def available_parameters(df: pd.DataFrame) -> list[str]:
    """Return available parameters ordered with core solar/wind metrics first."""
    if "PARAMETER" not in df.columns or df.empty:
        return []
    present = list(dict.fromkeys(df["PARAMETER"].dropna().astype(str)))
    ordered = [p for p in DEFAULT_PARAMETERS if p in present]
    extras = [p for p in present if p not in ordered]
    return ordered + extras


def compute_monthly_climatology(df: pd.DataFrame, parameter: str) -> pd.DataFrame:
    """Compute per-month climatology (mean, std, median, IQR, min, max, P10, P90, count)."""
    present_months = [col for col in MONTH_COLS if col in df.columns]
    subset = df[df["PARAMETER"] == parameter][present_months]
    if subset.empty:
        return pd.DataFrame(
            columns=["mean", "std", "median", "iqr", "p10", "p90", "min", "max", "count"]
        )

    q25 = subset.quantile(0.25, axis=0)
    q75 = subset.quantile(0.75, axis=0)
    stats = pd.DataFrame(
        {
            "mean": subset.mean(axis=0),
            "std": subset.std(axis=0),
            "median": subset.median(axis=0),
            "iqr": q75 - q25,
            "p10": subset.quantile(0.10, axis=0),
            "p90": subset.quantile(0.90, axis=0),
            "min": subset.min(axis=0),
            "max": subset.max(axis=0),
            "count": subset.count(axis=0),
        }
    )
    stats.index.name = "Month"
    return stats


def compute_annual_trends(
    df: pd.DataFrame,
    parameters: Sequence[str] | None = None,
    *,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Run Mann-Kendall (classic & Hamed-Rao), Sen's slope, OLS-HAC, and Pettitt change-point tests."""
    params = list(parameters) if parameters is not None else available_parameters(df)
    rows: list[dict[str, object]] = []
    for param in params:
        sub = df[df["PARAMETER"] == param].dropna(subset=["ANN"]).sort_values("YEAR")
        if len(sub) < 4:
            continue
        series = pd.Series(sub["ANN"].to_numpy(dtype=float), index=sub["YEAR"].to_numpy(dtype=int), name=param)
        tr = analyze_series_trend(series, name=param, alpha=alpha)
        cp = pettitt_test(series, name=param, alpha=alpha)
        rows.append(
            {
                "Parameter": param,
                "Label": get_param_label(param),
                "Years": tr.n,
                "Period": f"{tr.start_year}-{tr.end_year}",
                "Sens Slope / Decade": tr.slope_per_decade,
                "Sens CI Low / Decade": tr.sens_ci_low * 10.0,
                "Sens CI High / Decade": tr.sens_ci_high * 10.0,
                "MK tau_b": tr.tau_b,
                "MK p (classic)": tr.mk_p_value,
                "MK p (Hamed-Rao)": tr.mk_p_value_modified,
                "MK VIF": tr.mk_variance_inflation,
                "OLS-HAC p": tr.ols_hac_p_value,
                "OLS R2": tr.ols_r2,
                "Lag-1 ACF": tr.lag1_autocorr,
                "Trend": tr.classification,
                "Change Year": cp.change_x,
                "Pettitt p": cp.p_value,
                "Step Shift": cp.shift,
            }
        )
    return pd.DataFrame(rows)


def compute_parameter_summary(
    df: pd.DataFrame,
    parameters: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compute full-precision annual, distributional, seasonal, and trend summary metrics."""
    params = list(parameters) if parameters is not None else available_parameters(df)
    rows: list[dict[str, object]] = []

    for param in params:
        subset = df[df["PARAMETER"] == param].dropna(subset=["ANN"]).sort_values("YEAR")
        if subset.empty:
            continue
        ann = subset["ANN"].astype(float)
        arr = ann.to_numpy(dtype=float)
        clim = compute_monthly_climatology(df, param)
        valid_means = clim["mean"].dropna()
        seasonal_range = (
            float(valid_means.max() - valid_means.min()) if not valid_means.empty else np.nan
        )
        mean_val = float(np.mean(arr))
        std_val = float(np.std(arr, ddof=1)) if len(arr) > 1 else np.nan
        cv_pct = (std_val / abs(mean_val) * 100.0) if (np.isfinite(std_val) and abs(mean_val) > 1e-12) else np.nan
        skew_val = float(scipy_stats.skew(arr, bias=False)) if len(arr) >= 3 else np.nan
        kurt_val = float(scipy_stats.kurtosis(arr, bias=False)) if len(arr) >= 4 else np.nan

        if len(arr) >= 6:
            tr = analyze_series_trend(
                pd.Series(arr, index=subset["YEAR"].to_numpy(dtype=int), name=param)
            )
            slope_dec = tr.slope_per_decade
            mk_p_mod = tr.mk_p_value_modified
        else:
            slope_dec = np.nan
            mk_p_mod = np.nan

        rows.append(
            {
                "Parameter": param,
                "Label": get_param_label(param),
                "Years": int(subset["YEAR"].nunique()),
                "Start Year": int(subset["YEAR"].min()),
                "End Year": int(subset["YEAR"].max()),
                "Annual Mean": mean_val,
                "Annual Std": std_val,
                "CV (%)": cv_pct,
                "Median": float(np.median(arr)),
                "IQR": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
                "P10": float(np.percentile(arr, 10)),
                "P90": float(np.percentile(arr, 90)),
                "Annual Min": float(np.min(arr)),
                "Annual Max": float(np.max(arr)),
                "Skewness": skew_val,
                "Excess Kurtosis": kurt_val,
                "Monthly Mean Range": seasonal_range,
                "Sens Slope / Decade": slope_dec,
                "MK p (Hamed-Rao)": mk_p_mod,
            }
        )

    return pd.DataFrame(rows)


def compute_cross_parameter_correlation_report(
    df: pd.DataFrame,
    resolution: Literal["monthly", "annual"] = "monthly",
    parameters: Sequence[str] | None = None,
    *,
    method: Literal["pearson", "spearman", "kendall"] = "pearson",
    deseasonalize: bool = False,
    adjust_autocorr: bool = True,
) -> CorrelationReport:
    """Compute cross-parameter correlation report with p-values, ``N_eff``, and BH-FDR q-values."""
    if resolution == "monthly":
        wide = to_monthly_wide(df)
    elif resolution == "annual":
        wide = to_annual_wide(df)
        if deseasonalize:
            raise ValueError("deseasonalize=True only applies to resolution='monthly'.")
    else:
        raise ValueError("resolution must be 'monthly' or 'annual'.")

    cols = (
        [p for p in parameters if p in wide.columns]
        if parameters is not None
        else [p for p in available_parameters(df) if p in wide.columns]
    )
    wide = wide[cols]
    return correlation_matrix_with_inference(
        wide,
        method=method,
        deseasonalize=deseasonalize,
        adjust_autocorr=adjust_autocorr,
    )


def compute_cross_parameter_correlation(
    df: pd.DataFrame,
    resolution: Literal["monthly", "annual"] = "monthly",
    parameters: Sequence[str] | None = None,
    *,
    method: Literal["pearson", "spearman", "kendall"] = "pearson",
    deseasonalize: bool = False,
) -> pd.DataFrame:
    """Compute cross-parameter correlation matrix (pivoted, never pooled)."""
    report = compute_cross_parameter_correlation_report(
        df,
        resolution=resolution,
        parameters=parameters,
        method=method,
        deseasonalize=deseasonalize,
        adjust_autocorr=False,
    )
    if report.corr.shape[1] < 2:
        return pd.DataFrame()
    return report.corr


def compare_city_summaries(
    city_a_df: pd.DataFrame,
    city_a_name: str,
    city_b_df: pd.DataFrame,
    city_b_name: str,
    parameters: Sequence[str] | None = None,
    *,
    align_overlap: bool = False,
) -> pd.DataFrame:
    """Return a full-precision side-by-side summary table comparing two cities."""
    params = (
        list(parameters)
        if parameters is not None
        else list(dict.fromkeys(available_parameters(city_a_df) + available_parameters(city_b_df)))
    )

    rows: list[dict[str, object]] = []
    for param in params:
        a_sub = city_a_df.loc[city_a_df["PARAMETER"] == param, ["YEAR", "ANN"]].dropna(subset=["ANN"])
        b_sub = city_b_df.loc[city_b_df["PARAMETER"] == param, ["YEAR", "ANN"]].dropna(subset=["ANN"])

        if align_overlap and not a_sub.empty and not b_sub.empty:
            common = sorted(set(a_sub["YEAR"]).intersection(set(b_sub["YEAR"])))
            a_sub = a_sub[a_sub["YEAR"].isin(common)]
            b_sub = b_sub[b_sub["YEAR"].isin(common)]

        a_ann = a_sub["ANN"].astype(float)
        b_ann = b_sub["ANN"].astype(float)

        a_mean = float(a_ann.mean()) if not a_ann.empty else np.nan
        a_std = float(a_ann.std(ddof=1)) if len(a_ann) > 1 else np.nan
        b_mean = float(b_ann.mean()) if not b_ann.empty else np.nan
        b_std = float(b_ann.std(ddof=1)) if len(b_ann) > 1 else np.nan
        diff = a_mean - b_mean if np.isfinite(a_mean) and np.isfinite(b_mean) else np.nan
        pct = (diff / abs(b_mean) * 100.0) if (np.isfinite(diff) and abs(b_mean) > 1e-12) else np.nan

        rows.append(
            {
                "Parameter": param,
                "Label": get_param_label(param),
                f"{city_a_name} Mean": a_mean,
                f"{city_a_name} Std": a_std,
                f"{city_b_name} Mean": b_mean,
                f"{city_b_name} Std": b_std,
                "Mean Diff (A - B)": diff,
                "Rel Diff (%)": pct,
                "Years A": int(a_sub["YEAR"].nunique()),
                "Years B": int(b_sub["YEAR"].nunique()),
            }
        )

    return pd.DataFrame(rows)


def compare_city_summaries_statistical(
    city_a_df: pd.DataFrame,
    city_a_name: str,
    city_b_df: pd.DataFrame,
    city_b_name: str,
    parameters: Sequence[str] | None = None,
    *,
    align_overlap: bool = True,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Period-aligned statistical comparison with hypothesis tests and effect sizes."""
    params = (
        list(parameters)
        if parameters is not None
        else list(dict.fromkeys(available_parameters(city_a_df) + available_parameters(city_b_df)))
    )

    rows: list[dict[str, object]] = []
    for param in params:
        a_sub = city_a_df.loc[city_a_df["PARAMETER"] == param, ["YEAR", "ANN"]].dropna(subset=["ANN"])
        b_sub = city_b_df.loc[city_b_df["PARAMETER"] == param, ["YEAR", "ANN"]].dropna(subset=["ANN"])
        if a_sub.empty or b_sub.empty:
            continue

        a_grp = a_sub.groupby("YEAR")["ANN"].mean()
        b_grp = b_sub.groupby("YEAR")["ANN"].mean()
        common_years = sorted(a_grp.index.intersection(b_grp.index))

        if align_overlap and len(common_years) >= 3:
            a_vals = a_grp.loc[common_years].to_numpy(dtype=float)
            b_vals = b_grp.loc[common_years].to_numpy(dtype=float)
            paired = True
            period = f"{common_years[0]}-{common_years[-1]}"
        else:
            a_vals = a_grp.to_numpy(dtype=float)
            b_vals = b_grp.to_numpy(dtype=float)
            paired = False
            period = (
                f"{int(a_grp.index.min())}-{int(a_grp.index.max())} vs "
                f"{int(b_grp.index.min())}-{int(b_grp.index.max())}"
            )

        if len(a_vals) < 2 or len(b_vals) < 2:
            continue
        res = compare_two_samples(a_vals, b_vals, paired=paired, alpha=alpha)
        rows.append(
            {
                "Parameter": param,
                "Label": get_param_label(param),
                "Period": period,
                "Paired": paired,
                "N": res.n_a if paired else f"{res.n_a}/{res.n_b}",
                f"{city_a_name} Mean": res.mean_a,
                f"{city_b_name} Mean": res.mean_b,
                "Diff (A - B)": res.mean_diff,
                "Diff 95% CI Low": res.ci_low,
                "Diff 95% CI High": res.ci_high,
                "Rel Diff (%)": res.pct_diff,
                "t p-value": res.t_p_value,
                "Nonparam Test": res.nonparam_test,
                "Nonparam p-value": res.nonparam_p_value,
                "Levene Var p": res.levene_p_value,
                "Hedges g": res.hedges_g,
                "Cliffs delta": res.cliffs_delta,
                "Significant": res.nonparam_p_value < alpha,
            }
        )

    return pd.DataFrame(rows)


def extrapolate_wind_speed(
    ws_ref: float | pd.Series | np.ndarray,
    target_height_m: float = 100.0,
    ref_height_m: float = 50.0,
    alpha: float = 0.143,
) -> float | pd.Series | np.ndarray:
    """Extrapolate wind speed using the power-law shear profile: ``v = v_ref * (z / z_ref)^alpha``.

    Default ``alpha = 0.143`` (1/7 power law) corresponds to neutral stability over open terrain.
    """
    if target_height_m <= 0 or ref_height_m <= 0:
        raise ValueError("target_height_m and ref_height_m must be positive.")
    if alpha < 0:
        raise ValueError("alpha must be non-negative.")

    factor = (target_height_m / ref_height_m) ** alpha
    return ws_ref * factor
