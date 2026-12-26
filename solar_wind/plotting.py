"""Publication-grade, headless-safe Matplotlib/Seaborn visualizations for solar & wind research."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from scipy import stats as scipy_stats

from solar_wind.analysis import (
    available_parameters,
    compute_cross_parameter_correlation,
    compute_cross_parameter_correlation_report,
    compute_monthly_climatology,
)
from solar_wind.constants import MONTH_COLS, get_param_label
from solar_wind.forecasting import BenchmarkSummary, ForecastResult
from solar_wind.hybrid import ComplementarityAssessment
from solar_wind.solar import SolarResourceAssessment
from solar_wind.stats import analyze_series_trend, compute_wmo_anomalies, pettitt_test
from solar_wind.wind import WindResourceAssessment

logger = logging.getLogger(__name__)

# Colorblind-safe Okabe-Ito-inspired palette
_BLUE = "#0072B2"
_ORANGE = "#D55E00"
_TEAL = "#009E73"
_GOLD = "#E69F00"
_PURPLE = "#CC79A7"
_SLATE = "#334155"


def _style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.30, linestyle="--", linewidth=0.7)


def _finalize_figure(
    fig: Figure,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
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
    annotate_stats: bool = True,
) -> Figure | None:
    """Plot the annual (``ANN``) trend with optional Sen's slope, CI, and Pettitt change-point."""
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
    x = subset["YEAR"].to_numpy(dtype=float)
    y = subset["ANN"].to_numpy(dtype=float)
    ax.plot(x, y, marker="o", markersize=4, linewidth=1.8, color=_BLUE, label="Annual Mean / Max")

    subtitle = ""
    if annotate_stats and len(subset) >= 6:
        s = pd.Series(y, index=subset["YEAR"].to_numpy(dtype=int), name=parameter)
        tr = analyze_series_trend(s, name=parameter)
        cp = pettitt_test(s, name=parameter)
        y_hat = tr.sens_intercept + tr.sens_slope * x
        ax.plot(x, y_hat, linestyle="--", linewidth=2.0, color=_ORANGE, label=f"Sen's Slope ({tr.slope_per_decade:+.3f}/dec)")
        if cp.significant and cp.change_x is not None:
            ax.axvline(float(cp.change_x), color=_TEAL, linestyle=":", linewidth=1.8, label=f"Pettitt shift (~{cp.change_x})")
        subtitle = (
            f"\nHamed-Rao MK p={tr.mk_p_value_modified:.3g} | τ={tr.tau_b:+.2f} | "
            f"OLS R²={tr.ols_r2:.2f} | Trend: {tr.classification}"
        )

    ax.set_title(f"Annual {label} — {city}{subtitle}")
    ax.set_xlabel("Year")
    ax.set_ylabel(label)
    ax.legend(frameon=False)
    _style_axis(ax)
    fig.tight_layout()
    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_anomaly_bars(
    df: pd.DataFrame,
    parameter: str,
    city: str,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure | None:
    """Plot WMO 1991-2020 baseline standardized anomaly bars (warming/resource stripes style)."""
    subset = (
        df.loc[df["PARAMETER"] == parameter, ["YEAR", "ANN"]]
        .dropna(subset=["ANN"])
        .sort_values("YEAR")
    )
    if len(subset) < 6:
        return None
    s = pd.Series(subset["ANN"].to_numpy(dtype=float), index=subset["YEAR"].to_numpy(dtype=int))
    anom = compute_wmo_anomalies(s)
    colors = [_ORANGE if v >= 0 else _BLUE for v in anom["Anomaly"]]

    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.bar(anom["Year"], anom["Anomaly"], color=colors, width=0.8, alpha=0.85)
    ax.axhline(0.0, color=_SLATE, linewidth=1.0)
    base_label = str(anom["Baseline_Period"].iloc[0])
    ax.set_title(f"Annual Anomaly vs {base_label} Normal — {get_param_label(parameter)} ({city})")
    ax.set_xlabel("Year")
    ax.set_ylabel(f"Anomaly ({get_param_label(parameter)})")
    _style_axis(ax)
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

    safe_value_col = f"{value_col}_value" if value_col in subset.columns else value_col
    monthly_data = subset[["YEAR", *present_months]].melt(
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
        else (str(subset["PARAMETER"].iloc[0]) if "PARAMETER" in subset.columns else None)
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
        linewidth=1.5,
        ax=ax,
    )
    ax.set_title(f"Monthly {resolved_ylabel} Across Years — {city}")
    ax.set_xlabel("Year")
    ax.set_ylabel(resolved_ylabel)
    ax.legend(title="Month", bbox_to_anchor=(1.02, 1), loc="upper left", ncol=1, frameon=False)
    _style_axis(ax)
    fig.tight_layout()
    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_climatology_envelope(
    df: pd.DataFrame,
    parameter: str,
    city: str,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure | None:
    """Plot clean seasonal climatology envelope (median, IQR, P10-P90, min-max)."""
    clim = compute_monthly_climatology(df, parameter)
    if clim.empty:
        return None
    months = list(clim.index)
    x = np.arange(len(months))
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.fill_between(x, clim["min"], clim["max"], alpha=0.12, color=_BLUE, label="Min–Max")
    ax.fill_between(x, clim["p10"], clim["p90"], alpha=0.25, color=_BLUE, label="P10–P90")
    ax.fill_between(x, clim["median"] - clim["iqr"] / 2, clim["median"] + clim["iqr"] / 2, alpha=0.40, color=_TEAL, label="IQR proxy")
    ax.plot(x, clim["mean"], color=_ORANGE, marker="o", linewidth=2.0, label="Mean")
    ax.plot(x, clim["median"], color=_SLATE, linestyle="--", linewidth=1.6, label="Median")
    ax.set_xticks(x)
    ax.set_xticklabels(months)
    ax.set_title(f"Seasonal Climatology Envelope — {get_param_label(parameter)} ({city})")
    ax.set_ylabel(get_param_label(parameter))
    ax.legend(frameon=False, ncol=3)
    _style_axis(ax)
    fig.tight_layout()
    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_correlation_heatmap(
    df: pd.DataFrame,
    city: str,
    resolution: str = "monthly",
    parameters: Sequence[str] | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
    *,
    deseasonalize: bool = False,
    method: str = "pearson",
) -> Figure | None:
    """Plot a true cross-parameter correlation matrix (raw or deseasonalized anomaly)."""
    corr = compute_cross_parameter_correlation(
        df,
        resolution=resolution,  # type: ignore[arg-type]
        parameters=parameters,
        method=method,  # type: ignore[arg-type]
        deseasonalize=deseasonalize,
    )
    if corr.empty:
        return None

    mode = "Deseasonalized Anomaly" if deseasonalize else "Raw"
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        corr,
        annot=True,
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        linewidths=0.5,
        fmt=".2f",
        square=True,
        ax=ax,
    )
    ax.set_title(f"{mode} {method.title()} Correlation ({resolution.title()}) — {city}")
    fig.tight_layout()
    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_raw_vs_deseasonalized_correlation(
    df: pd.DataFrame,
    city: str,
    parameters: Sequence[str] | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure | None:
    """Side-by-side comparison exposing seasonal confounding in raw monthly correlations."""
    raw_rep = compute_cross_parameter_correlation_report(df, resolution="monthly", parameters=parameters, deseasonalize=False)
    des_rep = compute_cross_parameter_correlation_report(df, resolution="monthly", parameters=parameters, deseasonalize=True)
    if raw_rep.corr.shape[1] < 2:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
    for ax, rep, title in [
        (axes[0], raw_rep, "Raw Monthly Pearson r\n(Includes Seasonal Cycle)"),
        (axes[1], des_rep, "Deseasonalized Anomaly r\n(True Weather Covariation, BH-FDR *)"),
    ]:
        labels = np.empty_like(rep.corr.to_numpy(), dtype=object)
        cvals = rep.corr.to_numpy()
        qvals = rep.q_values_fdr.to_numpy()
        for i in range(cvals.shape[0]):
            for j in range(cvals.shape[1]):
                if i == j:
                    labels[i, j] = "1.00"
                elif np.isfinite(cvals[i, j]):
                    star = "*" if (i != j and np.isfinite(qvals[i, j]) and qvals[i, j] < 0.05) else ""
                    labels[i, j] = f"{cvals[i, j]:+.2f}{star}"
                else:
                    labels[i, j] = "—"
        sns.heatmap(
            rep.corr,
            annot=labels,
            fmt="",
            cmap="RdBu_r",
            vmin=-1.0,
            vmax=1.0,
            center=0.0,
            linewidths=0.5,
            square=True,
            ax=ax,
        )
        ax.set_title(title)

    fig.suptitle(f"Seasonal Confounding Check — {city}", fontsize=13, y=1.02)
    fig.tight_layout()
    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_forecast(
    result: ForecastResult,
    history_tail_years: int | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Plot historical series, optional holdout backtest, forecast, and alpha-accurate CI."""
    label = get_param_label(result.parameter)
    history = result.history
    if history_tail_years is not None and not history.empty:
        cutoff = history.index.max() - pd.DateOffset(years=history_tail_years)
        history = history.loc[history.index >= cutoff]

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.plot(history.index, history.to_numpy(dtype=float), label="Historical", color=_BLUE, linewidth=1.8)

    if result.holdout_df is not None and not result.holdout_df.empty:
        ax.plot(
            result.holdout_df["Date"],
            result.holdout_df["Predicted"],
            label="Holdout Backtest",
            color=_TEAL,
            linestyle=":",
            linewidth=2.0,
        )

    fc = result.forecast_df
    if result.frequency == "monthly":
        n_fc = len(fc)
        horizon_label = (
            f"{n_fc // 12}-Year Monthly Forecast"
            if n_fc % 12 == 0 and n_fc >= 12
            else f"{n_fc}-Month Forecast"
        )
    else:
        horizon_label = f"{len(fc)}-Year Annual Forecast"

    ci_pct = int(round((1.0 - result.alpha) * 100))
    ax.plot(fc["Date"], fc["Forecast"], label=horizon_label, linestyle="--", color=_ORANGE, linewidth=2.0)
    ax.fill_between(fc["Date"], fc["Lower_CI"], fc["Upper_CI"], alpha=0.22, color=_ORANGE, label=f"{ci_pct}% PI")

    spec = (
        f"{result.model_name}{result.order}x{result.seasonal_order}"
        if result.seasonal_order is not None and result.order != (0, 0, 0)
        else result.model_name
    )
    parts: list[str] = []
    if np.isfinite(result.aic):
        parts.append(f"AICc={result.aic:.1f}")
    if result.rmse is not None:
        parts.append(f"RMSE={result.rmse:.3f}")
    if result.mase is not None and np.isfinite(result.mase):
        parts.append(f"MASE={result.mase:.2f}")
    if result.picp is not None:
        parts.append(f"PICP={result.picp * 100:.0f}%")
    if not result.converged:
        parts.append("Warning: non-converged")

    subtitle = f"\n({' | '.join(parts)})" if parts else ""
    ax.set_title(f"{spec} — {label} — {result.city}{subtitle}")
    ax.set_xlabel("Date")
    ax.set_ylabel(label)
    ax.legend(frameon=False)
    _style_axis(ax)
    fig.tight_layout()
    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_cv_leaderboard(
    benchmark: BenchmarkSummary,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Plot rolling-origin CV leaderboard (RMSE & empirical PICP calibration vs target)."""
    lb = benchmark.leaderboard.sort_values("RMSE", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    colors = [_TEAL if m == benchmark.best_model else _BLUE for m in lb["Model"]]
    axes[0].barh(lb["Model"], lb["RMSE"], color=colors, alpha=0.9)
    axes[0].invert_yaxis()
    axes[0].set_title(f"Rolling-Origin CV RMSE (h={benchmark.horizon}, {benchmark.n_origins} origins)")
    axes[0].set_xlabel(f"RMSE ({get_param_label(benchmark.parameter)})")
    _style_axis(axes[0])

    nom = 1.0 - benchmark.alpha
    axes[1].barh(lb["Model"], lb["PICP"] * 100.0, color=colors, alpha=0.9)
    axes[1].axvline(nom * 100.0, color=_ORANGE, linestyle="--", linewidth=1.8, label=f"Nominal {nom * 100:.0f}%")
    axes[1].set_xlim(0, 105)
    axes[1].invert_yaxis()
    axes[1].set_title("Empirical Prediction Interval Coverage (PICP)")
    axes[1].set_xlabel("Coverage (%)")
    axes[1].legend(frameon=False)
    _style_axis(axes[1])

    fig.suptitle(f"Forecasting Tournament — {benchmark.city} ({benchmark.parameter}, {benchmark.frequency})", y=1.02)
    fig.tight_layout()
    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_weibull_and_extremes(
    wind: WindResourceAssessment,
    raw_speeds: Sequence[float] | np.ndarray,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Plot Weibull PDF/energy curve alongside Gumbel extreme wind return levels."""
    arr = np.asarray(raw_speeds, dtype=float)
    arr = arr[np.isfinite(arr) & (arr > 0.0)]
    fig, axes = plt.subplots(1, 2 if wind.extreme_wind is not None else 1, figsize=(13 if wind.extreme_wind else 7, 4.8))
    ax0 = axes[0] if wind.extreme_wind is not None else axes

    ax0.hist(arr, bins=min(25, max(8, len(arr) // 18)), density=True, alpha=0.35, color=_BLUE, edgecolor="white", label="Observed")
    v_grid = np.linspace(0.01, max(float(np.max(arr)) * 1.25, 16.0), 300)
    pdf = scipy_stats.weibull_min.pdf(v_grid, wind.weibull_ref.shape_k, loc=0.0, scale=wind.weibull_ref.scale_c)
    ax0.plot(v_grid, pdf, color=_ORANGE, linewidth=2.2, label=f"Weibull MLE (k={wind.weibull_ref.shape_k:.2f}, c={wind.weibull_ref.scale_c:.2f})")
    ax0.set_title(
        f"Wind Speed Distribution ({wind.ref_height_m:.0f}m) — {wind.city}\n"
        f"WPD={wind.weibull_ref.weibull_wpd_w_m2:.0f} W/m² | KS p={wind.weibull_ref.ks_p_value:.2f}"
    )
    ax0.set_xlabel("Wind Speed (m/s)")
    ax0.set_ylabel("Probability Density")
    ax0.legend(frameon=False)
    _style_axis(ax0)

    if wind.extreme_wind is not None:
        ax1 = axes[1]
        ex = wind.extreme_wind
        t_vals = np.array(sorted(ex.return_levels_ms.keys()), dtype=float)
        lv = np.array([ex.return_levels_ms[int(t)] for t in t_vals])
        lo = np.array([ex.ci_low_ms[int(t)] for t in t_vals])
        hi = np.array([ex.ci_high_ms[int(t)] for t in t_vals])
        ax1.plot(t_vals, lv, marker="o", color=_BLUE, linewidth=2.0, label="Gumbel MLE")
        ax1.fill_between(t_vals, lo, hi, alpha=0.22, color=_BLUE, label="95% Bootstrap CI")
        ax1.set_xscale("log")
        ax1.set_xticks(t_vals)
        ax1.set_xticklabels([f"{int(t)} yr" for t in t_vals])
        ax1.set_title(f"Extreme Wind Return Levels (WS50M_MAX)\n{ex.iec_wind_class_estimate}")
        ax1.set_xlabel("Return Period")
        ax1.set_ylabel("Return Wind Speed (m/s)")
        ax1.legend(frameon=False)
        _style_axis(ax1)

    fig.tight_layout()
    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_solar_resource_profile(
    solar: SolarResourceAssessment,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Plot monthly H0 / GHI / Optimal-Tilt POA alongside NOCT cell temperature & derating."""
    mp = solar.monthly_profile
    x = np.arange(len(mp))
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))

    axes[0].plot(x, mp["H0_kWh_m2_day"], linestyle=":", color=_SLATE, linewidth=1.6, label="Extraterrestrial H0")
    axes[0].bar(x - 0.18, mp["GHI_kWh_m2_day"], width=0.35, color=_GOLD, alpha=0.88, label="GHI (horizontal)")
    axes[0].bar(x + 0.18, mp["POA_Opt_kWh_m2_day"], width=0.35, color=_ORANGE, alpha=0.88, label=f"POA (tilt={solar.optimal_tilt_deg:.0f}°)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(mp["Month"])
    axes[0].set_ylabel("Irradiance (kW-hr/m²/day)")
    axes[0].set_title(f"Irradiance & Tilt Gain (+{solar.tilt_gain_pct:.1f}%) — {solar.city}")
    axes[0].legend(frameon=False)
    _style_axis(axes[0])

    axes[1].bar(x, mp["Thermal_Derate_pct"], color=[_ORANGE if v < 0 else _TEAL for v in mp["Thermal_Derate_pct"]], alpha=0.85)
    axes[1].axhline(0.0, color=_SLATE, linewidth=0.9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(mp["Month"])
    axes[1].set_ylabel("Thermal Power Adjustment (%)")
    axes[1].set_title(
        f"NOCT Thermal Effect (avg T_cell={solar.mean_cell_temp_c:.1f} °C)\n"
        f"P50={solar.p50_yield_kwh_kwp_yr:.0f} | P90={solar.p90_yield_kwh_kwp_yr:.0f} kWh/kWp/yr"
    )
    _style_axis(axes[1])

    fig.tight_layout()
    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_hybrid_complementarity(
    comp: ComplementarityAssessment,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Plot normalized monthly solar/wind/hybrid profile and CV vs solar-share sweep."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    mn = comp.monthly_normalized
    x = np.arange(len(mn))
    axes[0].plot(x, mn["Solar_Norm"], marker="o", color=_GOLD, linewidth=2.0, label="Solar PV (norm)")
    axes[0].plot(x, mn["Wind_Norm"], marker="s", color=_BLUE, linewidth=2.0, label="Wind Power (norm)")
    axes[0].plot(
        x,
        mn["Optimal_Hybrid_Norm"],
        linestyle="--",
        color=_TEAL,
        linewidth=2.3,
        label=f"Hybrid ({comp.optimal_solar_share_min_cv * 100:.0f}% Solar)",
    )
    axes[0].axhline(1.0, color=_SLATE, linestyle=":", linewidth=1.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(mn["Month"])
    axes[0].set_ylabel("Normalized Output (mean = 1.0)")
    axes[0].set_title(f"Seasonal Complementarity (κt={comp.beluco_time_index_kt:.2f}) — {comp.city}")
    axes[0].legend(frameon=False)
    _style_axis(axes[0])

    sw = comp.mix_sweep
    axes[1].plot(sw["Solar_Share"] * 100.0, sw["Portfolio_CV_pct"], color=_BLUE, linewidth=2.2, label="Portfolio CV (%)")
    axes[1].axvline(comp.optimal_solar_share_min_cv * 100.0, color=_TEAL, linestyle="--", linewidth=1.6, label=f"Min-CV ({comp.optimal_solar_share_min_cv * 100:.0f}% Solar)")
    axes[1].set_xlabel("Solar Share (%)")
    axes[1].set_ylabel("Monthly Coefficient of Variation (%)")
    axes[1].set_title(f"Hybrid Portfolio Variability (Var Red: {comp.variance_reduction_vs_best_pct:.1f}%)")
    axes[1].legend(frameon=False)
    _style_axis(axes[1])

    fig.tight_layout()
    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_lcoe_tornado(
    tornado_df: pd.DataFrame,
    title: str = "LCOE Sensitivity (±20%)",
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Horizontal Tornado sensitivity bar chart around base LCOE."""
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    base = float(tornado_df["Base_LCOE"].iloc[0])
    df = tornado_df.copy()
    y_pos = np.arange(len(df))
    ax.barh(y_pos, df["LCOE_at_Low"] - base, left=base, color=_TEAL, alpha=0.88, label="−20% Input")
    ax.barh(y_pos, df["LCOE_at_High"] - base, left=base, color=_ORANGE, alpha=0.88, label="+20% Input")
    ax.axvline(base, color=_SLATE, linewidth=1.5, linestyle="--", label=f"Base ({base:.1f} $/MWh)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["Parameter"])
    ax.invert_yaxis()
    ax.set_xlabel("LCOE (currency / MWh)")
    ax.set_title(title)
    ax.legend(frameon=False)
    _style_axis(ax)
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
    a_sub = city_a_df.loc[city_a_df["PARAMETER"] == parameter, ["YEAR", "ANN"]].dropna(subset=["ANN"]).sort_values("YEAR")
    b_sub = city_b_df.loc[city_b_df["PARAMETER"] == parameter, ["YEAR", "ANN"]].dropna(subset=["ANN"]).sort_values("YEAR")
    if a_sub.empty and b_sub.empty:
        return None

    label = get_param_label(parameter)
    fig, ax = plt.subplots(figsize=(11, 5))
    if not a_sub.empty:
        ax.plot(a_sub["YEAR"], a_sub["ANN"], label=city_a_name, color=_BLUE, marker="o", markersize=3.5)
    if not b_sub.empty:
        ax.plot(b_sub["YEAR"], b_sub["ANN"], label=city_b_name, color=_ORANGE, marker="s", markersize=3.5)

    ax.set_title(f"Annual {label}: {city_a_name} vs {city_b_name}")
    ax.set_xlabel("Year")
    ax.set_ylabel(label)
    ax.legend(frameon=False)
    _style_axis(ax)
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
    common_months = [col for col in MONTH_COLS if col in city_a_df.columns and col in city_b_df.columns]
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
    combined["Month"] = pd.Categorical(combined["Month"], categories=common_months, ordered=True)

    palette = {city_a_name: _BLUE, city_b_name: _ORANGE}
    fig, ax = plt.subplots(figsize=(13, 5.5))
    sns.boxplot(data=combined, x="Month", y="Value", hue="City", palette=palette, ax=ax)
    ax.set_title(f"Monthly {label} Distribution: {city_a_name} vs {city_b_name}")
    ax.set_xlabel("Month")
    ax.set_ylabel(label)
    ax.legend(title="City", frameon=False)
    _style_axis(ax)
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
    params = (
        list(parameters)
        if parameters is not None
        else list(dict.fromkeys(available_parameters(city_a_df) + available_parameters(city_b_df)))
    )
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

        for col_idx, (means, city_name) in enumerate([(a_means, city_a_name), (b_means, city_b_name)]):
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

    fig.suptitle("Mean Monthly Climatology (Shared Scale per Parameter Row)", fontsize=13, y=1.01)
    fig.tight_layout()
    return _finalize_figure(fig, save_path=save_path, show=show)
