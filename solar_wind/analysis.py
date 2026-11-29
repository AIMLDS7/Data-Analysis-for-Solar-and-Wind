"""Analytical computations for solar and wind climatology and city benchmarking."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd

from solar_wind.constants import DEFAULT_PARAMETERS, MONTH_COLS, get_param_label
from solar_wind.io import to_annual_wide, to_monthly_wide


def available_parameters(df: pd.DataFrame) -> list[str]:
    """Return available parameters ordered with core solar/wind metrics first."""
    if "PARAMETER" not in df.columns or df.empty:
        return []
    present = list(dict.fromkeys(df["PARAMETER"].dropna().astype(str)))
    ordered = [p for p in DEFAULT_PARAMETERS if p in present]
    extras = [p for p in present if p not in ordered]
    return ordered + extras


def compute_monthly_climatology(df: pd.DataFrame, parameter: str) -> pd.DataFrame:
    """Compute per-month climatology (mean, std, min, max, count) for one parameter."""
    present_months = [col for col in MONTH_COLS if col in df.columns]
    subset = df[df["PARAMETER"] == parameter][present_months]
    if subset.empty:
        return pd.DataFrame(columns=["mean", "std", "min", "max", "count"])

    stats = pd.DataFrame(
        {
            "mean": subset.mean(axis=0),
            "std": subset.std(axis=0),
            "min": subset.min(axis=0),
            "max": subset.max(axis=0),
            "count": subset.count(axis=0),
        }
    )
    stats.index.name = "Month"
    return stats


def compute_parameter_summary(
    df: pd.DataFrame,
    parameters: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compute annual and seasonal summary metrics for each requested parameter."""
    params = list(parameters) if parameters is not None else available_parameters(df)
    rows: list[dict[str, object]] = []

    for param in params:
        subset = df[df["PARAMETER"] == param].dropna(subset=["ANN"])
        if subset.empty:
            continue
        ann = subset["ANN"]
        clim = compute_monthly_climatology(df, param)
        valid_means = clim["mean"].dropna()
        seasonal_range = (
            float(valid_means.max() - valid_means.min()) if not valid_means.empty else np.nan
        )
        rows.append(
            {
                "Parameter": param,
                "Label": get_param_label(param),
                "Years": int(subset["YEAR"].nunique()),
                "Start Year": int(subset["YEAR"].min()),
                "End Year": int(subset["YEAR"].max()),
                "Annual Mean": round(float(ann.mean()), 3),
                "Annual Std": round(float(ann.std(ddof=1)), 3) if len(ann) > 1 else np.nan,
                "Annual Min": round(float(ann.min()), 3),
                "Annual Max": round(float(ann.max()), 3),
                "Monthly Mean Range": round(seasonal_range, 3) if pd.notna(seasonal_range) else np.nan,
            }
        )

    return pd.DataFrame(rows)


def compute_cross_parameter_correlation(
    df: pd.DataFrame,
    resolution: Literal["monthly", "annual"] = "monthly",
    parameters: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compute true Pearson correlations *across parameters* (pivoted, never pooled)."""
    if resolution == "monthly":
        wide = to_monthly_wide(df)
    elif resolution == "annual":
        wide = to_annual_wide(df)
    else:
        raise ValueError("resolution must be 'monthly' or 'annual'.")

    if parameters is not None:
        cols = [p for p in parameters if p in wide.columns]
        wide = wide[cols]
    else:
        cols = [p for p in available_parameters(df) if p in wide.columns]
        wide = wide[cols]

    if wide.shape[1] < 2:
        return pd.DataFrame()
    return wide.corr(method="pearson")


def compare_city_summaries(
    city_a_df: pd.DataFrame,
    city_a_name: str,
    city_b_df: pd.DataFrame,
    city_b_name: str,
    parameters: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return a side-by-side summary table comparing two cities across all parameters."""
    if parameters is None:
        params = list(
            dict.fromkeys(available_parameters(city_a_df) + available_parameters(city_b_df))
        )
    else:
        params = list(parameters)

    rows: list[dict[str, object]] = []
    for param in params:
        a_ann = city_a_df.loc[city_a_df["PARAMETER"] == param, "ANN"].dropna()
        b_ann = city_b_df.loc[city_b_df["PARAMETER"] == param, "ANN"].dropna()

        a_mean = round(float(a_ann.mean()), 3) if not a_ann.empty else np.nan
        a_std = round(float(a_ann.std(ddof=1)), 3) if len(a_ann) > 1 else np.nan
        b_mean = round(float(b_ann.mean()), 3) if not b_ann.empty else np.nan
        b_std = round(float(b_ann.std(ddof=1)), 3) if len(b_ann) > 1 else np.nan
        diff = (
            round(a_mean - b_mean, 3)
            if pd.notna(a_mean) and pd.notna(b_mean)
            else np.nan
        )

        rows.append(
            {
                "Parameter": param,
                "Label": get_param_label(param),
                f"{city_a_name} Mean": a_mean,
                f"{city_a_name} Std": a_std,
                f"{city_b_name} Mean": b_mean,
                f"{city_b_name} Std": b_std,
                "Mean Diff (A - B)": diff,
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
