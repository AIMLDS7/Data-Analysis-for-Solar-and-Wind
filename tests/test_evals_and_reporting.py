"""Tests for the evaluation harness, research report generator, and new plotting functions."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

from solar_wind.cleaning import clean_dataset  # noqa: E402
from solar_wind.constants import REPO_ROOT  # noqa: E402
from solar_wind.evals import run_evaluation_suite, save_eval_report  # noqa: E402
from solar_wind.forecasting import (  # noqa: E402
    benchmark_forecasts,
    diebold_mariano_test,
    run_residual_diagnostics,
)
from solar_wind.hybrid import assess_hybrid_complementarity, lcoe_sensitivity_tornado  # noqa: E402
from solar_wind.io import to_monthly_wide  # noqa: E402
from solar_wind.plotting import (  # noqa: E402
    plot_anomaly_bars,
    plot_climatology_envelope,
    plot_cv_leaderboard,
    plot_forecast,
    plot_hybrid_complementarity,
    plot_lcoe_tornado,
    plot_raw_vs_deseasonalized_correlation,
    plot_solar_resource_profile,
    plot_weibull_and_extremes,
)
from solar_wind.reporting import generate_research_report  # noqa: E402
from solar_wind.solar import assess_solar_resource  # noqa: E402
from solar_wind.wind import assess_wind_resource  # noqa: E402


def test_diebold_mariano_and_residual_diagnostics() -> None:
    import numpy as np

    rng = np.random.default_rng(7)
    y = rng.normal(size=100)
    better = y + rng.normal(0.0, 0.2, size=100)
    worse = y + rng.normal(0.0, 1.5, size=100)
    stat, p_val = diebold_mariano_test(y, better, worse, horizon=1)
    assert stat < 0.0 and p_val < 1e-5

    diag = run_residual_diagnostics(rng.normal(size=120))
    assert diag.white_noise_pass
    assert diag.normality_pass


def test_new_publication_plots_and_alpha_label(tmp_path: Path) -> None:
    berlin = clean_dataset(REPO_ROOT / "Berlin_Germany.csv")
    wide = to_monthly_wide(berlin)

    f1 = plot_anomaly_bars(berlin, "T2M", "Berlin", save_path=tmp_path / "anom.png")
    assert f1 is not None
    plt.close(f1)

    f2 = plot_climatology_envelope(berlin, "WS50M", "Berlin", save_path=tmp_path / "env.png")
    assert f2 is not None
    plt.close(f2)

    f3 = plot_raw_vs_deseasonalized_correlation(berlin, "Berlin", save_path=tmp_path / "des.png")
    assert f3 is not None
    plt.close(f3)

    wind = assess_wind_resource(berlin, "Berlin")
    f4 = plot_weibull_and_extremes(wind, wide["WS50M"].dropna().to_numpy(), save_path=tmp_path / "w.png")
    plt.close(f4)

    solar = assess_solar_resource(berlin, "Berlin")
    f5 = plot_solar_resource_profile(solar, save_path=tmp_path / "s.png")
    plt.close(f5)

    comp = assess_hybrid_complementarity(berlin, "Berlin")
    f6 = plot_hybrid_complementarity(comp, save_path=tmp_path / "h.png")
    plt.close(f6)

    torn = lcoe_sensitivity_tornado(
        capex_per_kw=1200, opex_per_kw_yr=25, wacc=0.06, lifetime_years=25, capacity_factor=0.20
    )
    f7 = plot_lcoe_tornado(torn, save_path=tmp_path / "t.png")
    plt.close(f7)

    bm = benchmark_forecasts(berlin, "T2M", "Berlin", frequency="monthly", horizon=12, n_origins=4, forecast_years=1, alpha=0.10)
    f8 = plot_cv_leaderboard(bm, save_path=tmp_path / "lb.png")
    plt.close(f8)

    # Verify dynamic 90% PI label when alpha=0.10 (regression fix for hardcoded "95% CI").
    f9 = plot_forecast(bm.best_forecast, save_path=tmp_path / "fc90.png")
    legend_texts = [t.get_text() for t in f9.axes[0].get_legend().get_texts()]
    assert any("90% PI" in txt for txt in legend_texts)
    plt.close(f9)


def test_research_report_bundle_and_eval_suite(tmp_path: Path) -> None:
    payload = generate_research_report(
        REPO_ROOT / "Berlin_Germany.csv",
        "Berlin, Germany",
        tmp_path / "bundle",
        run_tournaments=True,
        forecast_years=2,
        n_origins=3,
    )
    assert payload["quality_control"]["passed"] is True
    assert payload["provenance"]["source_sha256"]
    assert (tmp_path / "bundle" / "summary.json").exists()
    assert (tmp_path / "bundle" / "report.md").exists()
    loaded = json.loads((tmp_path / "bundle" / "summary.json").read_text(encoding="utf-8"))
    assert loaded["city"] == "Berlin, Germany"

    report = run_evaluation_suite()
    jp, mp = save_eval_report(report, tmp_path / "eval_out")
    assert jp.exists() and mp.exists()
    assert report.all_passed
