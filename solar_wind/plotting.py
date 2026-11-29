"""Headless-safe Matplotlib/Seaborn visualizations for solar and wind analysis."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from solar_wind.analysis import (
    available_parameters,
    compute_cross_parameter_correlation,
    compute_monthly_climatology,
)
from solar_wind.constants import MONTH_COLS, get_param_label
from solar_wind.forecasting import ForecastResult

logger = logging.getLogger(__name__)


def _finalize_figure(
    fig: Figure,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Optionally save and/or display a Matplotlib figure."""
    if save_path is not None:
        output = Path(save_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150, bbox_inches="tight")
        logger.info("Saved figure to %s", output)
    if show:
        plt.show()
    return fig


def plot_annual_trend(
    df: pd.DataFrame,
    parameter: str,
    city: str,
    ylabel: str | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure | None:
    """Plot the annual (``ANN``) trend for a single parameter."""
    subset = (
        df.loc[df["PARAMETER"] == parameter, ["YEAR", "ANN"]]
        .dropna(subset=["ANN"])
        .sort_values("YEAR")
    )
    if subset.empty:
        logger.warning("No annual data found for PARAMETER='%s' (%s).", parameter, city)
        return None

    label = ylabel or get_param_label(parameter)
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.lineplot(x="YEAR", y="ANN", data=subset, marker="o", linewidth=2, ax=ax)
    ax.set_title(f"Annual {label} — {city}")
    ax.set_xlabel("Year")
    ax.set_ylabel(label)
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_monthly_trends(
    df: pd.DataFrame,
    city: str,
    parameter: str | None = None,
    value_col: str = "Value",
    ylabel: str | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure | None:
    """Plot a 12-line monthly trend chart with 12 distinct calendar-month colors."""
    subset = df.copy()
    if parameter is not None:
        subset = subset[subset["PARAMETER"] == parameter]
    elif "PARAMETER" in subset.columns and subset["PARAMETER"].nunique() > 1:
        raise ValueError(
            "DataFrame contains multiple parameters. Pass `parameter=...` or pre-filter `df`."
        )

    if subset.empty:
        logger.warning("No monthly data available to plot for %s.", city)
        return None

    present_months = [col for col in MONTH_COLS if col in subset.columns]
    if not present_months:
        raise ValueError("DataFrame has no monthly columns (JAN..DEC).")

    # Guard against value_col colliding with an existing column (e.g. legacy default 'ANN').
    safe_value_col = value_col
    if safe_value_col in subset.columns:
        safe_value_col = f"{value_col}_value"

    melt_source = subset[["YEAR", *present_months]].copy()
    monthly_data = melt_source.melt(
        id_vars=["YEAR"],
        value_vars=present_months,
        var_name="Month",
        value_name=safe_value_col,
    ).dropna(subset=[safe_value_col])

    if monthly_data.empty:
        logger.warning("Monthly columns contain only NaNs for %s.", city)
        return None

    monthly_data["Month"] = pd.Categorical(
        monthly_data["Month"], categories=present_months, ordered=True
    )

    resolved_param = (
        parameter
        if parameter is not None
        else (
            str(subset["PARAMETER"].iloc[0])
            if "PARAMETER" in subset.columns and not subset.empty
            else None
        )
    )
    resolved_ylabel = ylabel or (
        get_param_label(resolved_param) if resolved_param is not None else value_col
    )

    palette = sns.color_palette("husl", n_colors=len(present_months))
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.lineplot(
        x="YEAR",
        y=safe_value_col,
        hue="Month",
        data=monthly_data,
        palette=palette,
        linewidth=1.6,
        ax=ax,
    )
    ax.set_title(f"Monthly {resolved_ylabel} Across Years — {city}")
    ax.set_xlabel("Year")
    ax.set_ylabel(resolved_ylabel)
    ax.legend(title="Month", bbox_to_anchor=(1.02, 1), loc="upper left", ncol=1)
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_correlation_heatmap(
    df: pd.DataFrame,
    city: str,
    resolution: str = "monthly",
    parameters: Sequence[str] | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure | None:
    """Plot a true cross-parameter Pearson correlation matrix (pivoted by PARAMETER)."""
    corr = compute_cross_parameter_correlation(
        df,
        resolution=resolution,  # type: ignore[arg-type]
        parameters=parameters,
    )
    if corr.empty:
        logger.warning(
            "Need at least two parameters to compute cross-parameter correlation for %s.",
            city,
        )
        return None

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        corr,
        annot=True,
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        linewidths=0.5,
        fmt=".2f",
        square=True,
        ax=ax,
    )
    ax.set_title(f"Cross-Parameter Correlation ({resolution.title()}) — {city}")
    fig.tight_layout()
    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_forecast(
    result: ForecastResult,
    history_tail_years: int | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Plot historical observations, optional holdout fit, future forecast, and 95% CI."""
    label = get_param_label(result.parameter)
    history = result.history
    if history_tail_years is not None and not history.empty:
        cutoff = history.index.max() - pd.DateOffset(years=history_tail_years)
        history = history.loc[history.index >= cutoff]

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.plot(
        history.index,
        history.to_numpy(dtype=float),
        label="Historical",
        color="steelblue",
        linewidth=1.8,
    )

    if result.holdout_df is not None and not result.holdout_df.empty:
        ax.plot(
            result.holdout_df["Date"],
            result.holdout_df["Predicted"],
            label="Holdout Backtest",
            color="seagreen",
            linestyle=":",
            linewidth=2.0,
        )

    fc = result.forecast_df
    horizon_label = (
        f"{len(fc) // 12}-Year Monthly Forecast"
        if result.frequency == "monthly"
        else f"{len(fc)}-Year Annual Forecast"
    )
    ax.plot(
        fc["Date"],
        fc["Forecast"],
        label=horizon_label,
        linestyle="--",
        color="darkorange",
        linewidth=2.0,
    )
    ax.fill_between(
        fc["Date"],
        fc["Lower_CI"],
        fc["Upper_CI"],
        alpha=0.2,
        color="darkorange",
        label="95% CI",
    )

    spec = (
        f"{result.model_name}{result.order}x{result.seasonal_order}"
        if result.seasonal_order is not None
        else f"{result.model_name}{result.order}"
    )
    metrics_parts = [f"AIC={result.aic:.1f}"]
    if result.rmse is not None:
        metrics_parts.append(f"Holdout RMSE={result.rmse:.3f}")
    if result.mae is not None:
        metrics_parts.append(f"MAE={result.mae:.3f}")
    if not result.converged:
        metrics_parts.append("Warning: non-converged")

    ax.set_title(f"{spec} — {label} — {result.city}\n({' | '.join(metrics_parts)})")
    ax.set_xlabel("Date")
    ax.set_ylabel(label)
    ax.legend()
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_city_annual_comparison(
    city_a_df: pd.DataFrame,
    city_a_name: str,
    city_b_df: pd.DataFrame,
    city_b_name: str,
    parameter: str,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure | None:
    """Overlay annual (``ANN``) trends for two cities on one axis."""
    a_sub = (
        city_a_df.loc[city_a_df["PARAMETER"] == parameter, ["YEAR", "ANN"]]
        .dropna(subset=["ANN"])
        .sort_values("YEAR")
    )
    b_sub = (
        city_b_df.loc[city_b_df["PARAMETER"] == parameter, ["YEAR", "ANN"]]
        .dropna(subset=["ANN"])
        .sort_values("YEAR")
    )
    if a_sub.empty and b_sub.empty:
        logger.warning("No data for parameter '%s' in either city.", parameter)
        return None

    label = get_param_label(parameter)
    fig, ax = plt.subplots(figsize=(11, 5))
    if not a_sub.empty:
        ax.plot(a_sub["YEAR"], a_sub["ANN"], label=city_a_name, color="steelblue", marker="o", markersize=3.5)
    if not b_sub.empty:
        ax.plot(b_sub["YEAR"], b_sub["ANN"], label=city_b_name, color="coral", marker="s", markersize=3.5)

    ax.set_title(f"Annual {label}: {city_a_name} vs {city_b_name}")
    ax.set_xlabel("Year")
    ax.set_ylabel(label)
    ax.legend()
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_city_monthly_boxplot(
    city_a_df: pd.DataFrame,
    city_a_name: str,
    city_b_df: pd.DataFrame,
    city_b_name: str,
    parameter: str,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure | None:
    """Side-by-side monthly distribution box plots using dynamic city labels."""
    common_months = [
        col for col in MONTH_COLS if col in city_a_df.columns and col in city_b_df.columns
    ]
    if not common_months:
        return None

    a_sub = city_a_df.loc[city_a_df["PARAMETER"] == parameter, common_months].copy()
    b_sub = city_b_df.loc[city_b_df["PARAMETER"] == parameter, common_months].copy()
    if a_sub.empty or b_sub.empty:
        return None

    label = get_param_label(parameter)
    a_melted = a_sub.melt(var_name="Month", value_name="Value").dropna(subset=["Value"])
    a_melted["City"] = city_a_name
    b_melted = b_sub.melt(var_name="Month", value_name="Value").dropna(subset=["Value"])
    b_melted["City"] = city_b_name

    combined = pd.concat([a_melted, b_melted], ignore_index=True)
    combined["Month"] = pd.Categorical(
        combined["Month"], categories=common_months, ordered=True
    )

    palette = {city_a_name: "steelblue", city_b_name: "coral"}
    fig, ax = plt.subplots(figsize=(13, 5.5))
    sns.boxplot(data=combined, x="Month", y="Value", hue="City", palette=palette, ax=ax)
    ax.set_title(f"Monthly {label} Distribution: {city_a_name} vs {city_b_name}")
    ax.set_xlabel("Month")
    ax.set_ylabel(label)
    ax.legend(title="City")
    ax.grid(True, axis="y", alpha=0.35)
    fig.tight_layout()
    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_city_monthly_heatmaps(
    city_a_df: pd.DataFrame,
    city_a_name: str,
    city_b_df: pd.DataFrame,
    city_b_name: str,
    parameters: Sequence[str] | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure | None:
    """Plot mean monthly heatmaps with a **shared color scale per parameter row**."""
    if parameters is None:
        params = list(
            dict.fromkeys(available_parameters(city_a_df) + available_parameters(city_b_df))
        )
    else:
        params = list(parameters)

    if not params:
        return None

    fig, axes = plt.subplots(
        len(params),
        2,
        figsize=(14, max(3.2, 2.8 * len(params))),
        squeeze=False,
    )

    for row_idx, param in enumerate(params):
        label = get_param_label(param)
        a_clim = compute_monthly_climatology(city_a_df, param)
        b_clim = compute_monthly_climatology(city_b_df, param)

        a_means = a_clim["mean"] if not a_clim.empty else pd.Series(dtype=float)
        b_means = b_clim["mean"] if not b_clim.empty else pd.Series(dtype=float)

        combined_vals = pd.concat([a_means, b_means]).dropna()
        vmin = float(combined_vals.min()) if not combined_vals.empty else None
        vmax = float(combined_vals.max()) if not combined_vals.empty else None

        for col_idx, (means, city_name) in enumerate(
            [(a_means, city_a_name), (b_means, city_b_name)]
        ):
            ax = axes[row_idx, col_idx]
            if means.empty or means.dropna().empty:
                ax.set_visible(False)
                continue
            values = np.asarray(means.to_numpy(dtype=float)).reshape(1, -1)
            sns.heatmap(
                values,
                ax=ax,
                xticklabels=list(means.index),
                yticklabels=[param],
                cmap="YlOrRd",
                vmin=vmin,
                vmax=vmax,
                annot=True,
                fmt=".1f",
                linewidths=0.5,
                cbar_kws={"shrink": 0.8},
            )
            ax.set_title(f"{city_name} — {label}")
            ax.set_xlabel("Month")

    fig.suptitle(
        "Mean Monthly Climatology (Shared Scale per Parameter Row)",
        fontsize=13,
        y=1.01,
    )
    fig.tight_layout()
    return _finalize_figure(fig, save_path=save_path, show=show)
