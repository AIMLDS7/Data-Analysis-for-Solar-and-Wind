"""Headless smoke and regression tests for Matplotlib/Seaborn plotting helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pytest

matplotlib.use("Agg")

from solar_wind.cleaning import clean_dataset  # noqa: E402
from solar_wind.constants import REPO_ROOT  # noqa: E402
from solar_wind.forecasting import fit_arima_forecast  # noqa: E402
from solar_wind.plotting import (  # noqa: E402
    plot_annual_trend,
    plot_city_annual_comparison,
    plot_city_monthly_boxplot,
    plot_city_monthly_heatmaps,
    plot_correlation_heatmap,
    plot_forecast,
    plot_monthly_trends,
)


def test_single_city_plots_and_value_col_collision_regression(tmp_path: Path) -> None:
    berlin = clean_dataset(REPO_ROOT / "Berlin_Germany.csv")

    p1 = tmp_path / "annual.png"
    fig = plot_annual_trend(berlin, "T2M", "Berlin, Germany", save_path=p1, show=False)
    assert fig is not None and p1.exists() and p1.stat().st_size > 0
    plt.close(fig)

    # Regression: value_col='ANN' must NOT crash melt() even though 'ANN' is a DataFrame column.
    p2 = tmp_path / "monthly.png"
    fig = plot_monthly_trends(
        berlin,
        "Berlin, Germany",
        parameter="T2M",
        value_col="ANN",
        save_path=p2,
        show=False,
    )
    assert fig is not None and p2.exists() and p2.stat().st_size > 0
    plt.close(fig)

    # Calling without parameter on a multi-parameter df must raise ValueError rather than silently pooling.
    with pytest.raises(ValueError, match="multiple parameters"):
        plot_monthly_trends(berlin, "Berlin, Germany")

    p3 = tmp_path / "corr.png"
    fig = plot_correlation_heatmap(
        berlin, "Berlin, Germany", resolution="monthly", save_path=p3, show=False
    )
    assert fig is not None and p3.exists() and p3.stat().st_size > 0
    plt.close(fig)

    fc = fit_arima_forecast(berlin, "T2M", "Berlin, Germany", forecast_years=3, holdout_years=3)
    p4 = tmp_path / "forecast.png"
    fig = plot_forecast(fc, save_path=p4, show=False)
    assert p4.exists() and p4.stat().st_size > 0
    plt.close(fig)


def test_city_comparison_plots_custom_names_single_param_and_shared_scale(tmp_path: Path) -> None:
    berlin = clean_dataset(REPO_ROOT / "Berlin_Germany.csv")
    honolulu = clean_dataset(REPO_ROOT / "Honolulu_USA.csv")

    # Custom city names must not crash boxplot palette lookup.
    p_ann = tmp_path / "cmp_ann.png"
    fig = plot_city_annual_comparison(
        berlin, "Site Alpha", honolulu, "Site Beta", "T2M", save_path=p_ann, show=False
    )
    assert fig is not None and p_ann.exists()
    plt.close(fig)

    p_box = tmp_path / "cmp_box.png"
    fig = plot_city_monthly_boxplot(
        berlin, "Site Alpha", honolulu, "Site Beta", "WS50M", save_path=p_box, show=False
    )
    assert fig is not None and p_box.exists()
    plt.close(fig)

    # Regression: len(parameters) == 1 must not crash subplots indexing,
    # and both cities in a row must share identical vmin/vmax color limits.
    p_hm = tmp_path / "cmp_hm.png"
    fig = plot_city_monthly_heatmaps(
        berlin,
        "Site Alpha",
        honolulu,
        "Site Beta",
        parameters=["T2M"],
        save_path=p_hm,
        show=False,
    )
    assert fig is not None and p_hm.exists()
    # First two axes are the two city heatmaps (axes[0,0], axes[0,1]); next two are colorbars.
    clim_a = fig.axes[0].collections[0].get_clim()
    clim_b = fig.axes[1].collections[0].get_clim()
    assert clim_a == pytest.approx(clim_b)
    plt.close(fig)
