"""Tests for Master's-level statistical inference, trend detection, and QC upgrades."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from solar_wind.analysis import (
    compare_city_summaries_statistical,
    compute_annual_trends,
    compute_cross_parameter_correlation,
    compute_cross_parameter_correlation_report,
)
from solar_wind.cleaning import (
    audit_annual_consistency,
    clean_dataset,
    clean_dataset_with_report,
    flag_outliers,
    identify_outliers_iqr,
    identify_outliers_modified_zscore,
    identify_outliers_zscore,
    validate_physical_bounds,
)
from solar_wind.constants import REPO_ROOT
from solar_wind.io import from_downloader_dataframe
from solar_wind.stats import (
    analyze_series_trend,
    benjamini_hochberg_fdr,
    compare_two_samples,
    compute_wmo_anomalies,
    deseasonalize_monthly,
    effective_sample_size,
    mann_kendall_test,
    ols_hac_trend,
    pettitt_test,
    sens_slope,
)


def test_mann_kendall_sens_slope_and_ols_hac_recover_linear_trend() -> None:
    rng = np.random.default_rng(123)
    years = np.arange(1981, 2023)
    y = 8.0 + 0.06 * (years - 1981) + rng.normal(0.0, 0.3, size=len(years))
    tr = analyze_series_trend(pd.Series(y, index=years, name="T2M"))
    assert tr.sens_slope == pytest.approx(0.06, abs=0.015)
    assert tr.sens_ci_low <= tr.sens_slope <= tr.sens_ci_high
    assert tr.mk_p_value_modified < 1e-4
    assert tr.ols_hac_p_value < 1e-4
    assert tr.classification == "increasing"


def test_constant_and_short_series_edge_cases() -> None:
    assert mann_kendall_test([5.0, 5.0, 5.0, 5.0, 5.0])["p_value"] == 1.0
    assert mann_kendall_test([1.0, 2.0])["n"] == 2.0
    slope, _, lo, hi = sens_slope([5.0])
    assert np.isnan(slope) and np.isnan(lo) and np.isnan(hi)
    assert ols_hac_trend([1.0, 2.0])["p_value"] == 1.0


def test_pettitt_and_wmo_anomalies() -> None:
    rng = np.random.default_rng(9)
    years = np.arange(1981, 2023)
    step = np.concatenate([rng.normal(0.0, 0.3, 21), rng.normal(2.0, 0.3, 21)])
    cp = pettitt_test(step, x=years, name="step")
    assert cp.significant
    assert cp.change_x is not None and abs(int(cp.change_x) - 2001) <= 2
    assert cp.shift > 1.5

    anom = compute_wmo_anomalies(pd.Series(step, index=years))
    assert "1991-2020" in anom["Baseline_Period"].iloc[0]
    assert np.all(np.isfinite(anom["Z_Anomaly"]))


def test_deseasonalization_and_berlin_sign_flip() -> None:
    berlin = clean_dataset(REPO_ROOT / "Berlin_Germany.csv")
    honolulu = clean_dataset(REPO_ROOT / "Honolulu_USA.csv")

    b_raw = compute_cross_parameter_correlation(berlin, resolution="monthly", deseasonalize=False)
    b_des = compute_cross_parameter_correlation(berlin, resolution="monthly", deseasonalize=True)
    # Key domain finding: raw winter-windy/summer-calm reverses within-month!
    assert b_raw.loc["T2M", "WS50M"] < -0.50
    assert b_des.loc["T2M", "WS50M"] > 0.25

    rep = compute_cross_parameter_correlation_report(berlin, resolution="monthly", deseasonalize=True, method="spearman")
    assert (rep.n_eff.to_numpy() <= rep.n_pairs.to_numpy() + 1e-9).all()
    assert rep.q_values_fdr.loc["T2M", "WS50M"] < 0.05

    h_des = compute_cross_parameter_correlation(honolulu, resolution="monthly", deseasonalize=True)
    assert h_des.loc["T2M", "WS50M"] < -0.20

    with pytest.raises(ValueError, match="monthly"):
        compute_cross_parameter_correlation_report(berlin, resolution="annual", deseasonalize=True)


def test_fdr_and_effective_sample_size() -> None:
    q = benjamini_hochberg_fdr(np.array([0.001, 0.02, 0.04, 0.50, np.nan]))
    assert q[0] < 0.01
    assert np.isnan(q[4])
    assert q[1] <= q[2] <= q[3]

    rng = np.random.default_rng(1)
    x = np.cumsum(rng.normal(size=100))
    y = np.cumsum(rng.normal(size=100))
    assert effective_sample_size(x, y) < 50.0


def test_compare_two_samples_and_city_alignment() -> None:
    berlin = clean_dataset(REPO_ROOT / "Berlin_Germany.csv")
    honolulu = clean_dataset(REPO_ROOT / "Honolulu_USA.csv")
    stats_df = compare_city_summaries_statistical(berlin, "Berlin", honolulu, "Honolulu", align_overlap=True)
    by_p = stats_df.set_index("Parameter")
    assert bool(by_p.loc["T2M", "Paired"]) is True
    assert by_p.loc["T2M", "Nonparam p-value"] < 1e-6
    assert by_p.loc["ALLSKY_SFC_SW_DWN", "Period"] == "1984-2022"
    assert by_p.loc["ALLSKY_SFC_SW_DWN", "Cliffs delta"] < -0.9

    res_ind = compare_two_samples([1, 2, 3, 4], [10, 11, 12, 13], paired=False)
    assert res_ind.mean_diff == pytest.approx(-9.0)
    assert res_ind.t_p_value < 1e-3

    # Verify warming trend in Berlin T2M on real data.
    trends = compute_annual_trends(berlin)
    t_row = trends.loc[trends["Parameter"] == "T2M"].iloc[0]
    assert t_row["Sens Slope / Decade"] > 0.35
    assert t_row["Trend"] == "increasing"


def test_qc_physical_bounds_mad_iqr_and_ann_audit() -> None:
    berlin, meta, rep = clean_dataset_with_report(REPO_ROOT / "Berlin_Germany.csv")
    assert meta.latitude == pytest.approx(52.52)
    assert meta.sha256 is not None and len(meta.sha256) == 64
    assert rep.passed
    assert rep.ann_discrepancies.empty
    assert audit_annual_consistency(berlin).empty

    bad = pd.DataFrame(
        {
            "PARAMETER": ["WS50M", "WS50M_MAX", "T2M"],
            "YEAR": [2020, 2020, 2020],
            "JAN": [10.0, 5.0, -999.0],
            "ANN": [10.0, -1.0, 200.0],
        }
    )
    viols = validate_physical_bounds(bad)
    rules = set(viols["RULE"])
    assert any("ws50m_max<ws50m" in r for r in rules)
    assert any("below_min" in r for r in rules)
    assert "sentinel_-999" in rules
    assert any("above_max" in r for r in rules)

    # Masking resistance
    s = pd.Series([10.0, 10.1, 9.9, 10.0, 10.2, 9.8, 10.0, 10.1, 45.0, 46.0])
    assert identify_outliers_zscore(s, 3.0).sum() == 0
    assert identify_outliers_modified_zscore(s, 3.5).sum() == 2
    assert identify_outliers_iqr(s, 1.5).sum() == 2

    _, det_mz = flag_outliers(berlin, method="modified_zscore", threshold=3.5)
    assert isinstance(det_mz, pd.DataFrame)

    # Deseasonalized frame check
    idx = pd.date_range("2020-01-01", periods=24, freq="MS")
    df_s = pd.DataFrame({"X": np.sin(np.arange(24) * 2 * np.pi / 12)}, index=idx)
    assert np.allclose(deseasonalize_monthly(df_s)["X"].to_numpy(), 0.0, atol=1e-12)

    # Downloader duplicate + completeness check
    h_idx = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
    wide = pd.DataFrame({"T2M": 10.0, "WS50M": 6.0}, index=h_idx)
    wide = pd.concat([wide, wide.iloc[[0]]])
    out = from_downloader_dataframe(wide, min_month_completeness=0.5)
    assert pd.isna(out.loc[out["PARAMETER"] == "T2M", "JAN"].iloc[0])
