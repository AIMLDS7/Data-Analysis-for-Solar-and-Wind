"""Tests for data quality control, missing handling, and per-parameter outlier detection."""

from __future__ import annotations

import pandas as pd

from solar_wind.cleaning import (
    clean_dataset,
    drop_missing,
    flag_outliers,
    identify_outliers_zscore,
    missing_report,
    remove_outliers,
    summarise_missing,
)
from solar_wind.constants import REPO_ROOT


def test_empty_dataframe_safety_no_zero_division() -> None:
    empty = pd.DataFrame(columns=["PARAMETER", "YEAR", "JAN", "ANN"])
    report = missing_report(empty)
    assert (report["missing_count"] == 0).all()
    assert (report["missing_pct"] == 0.0).all()

    counts = summarise_missing(empty)
    assert (counts == 0).all()

    dropped = drop_missing(empty)
    assert dropped.empty

    mask, details = flag_outliers(empty)
    assert mask.empty
    assert details.empty


def test_identify_outliers_zscore_handles_constant_and_short_series() -> None:
    const = pd.Series([5.0, 5.0, 5.0, 5.0])
    assert not identify_outliers_zscore(const).any()

    single = pd.Series([42.0])
    assert not identify_outliers_zscore(single).any()


def test_per_parameter_outlier_detection_does_not_pool_incompatible_units() -> None:
    honolulu = clean_dataset(REPO_ROOT / "Honolulu_USA.csv", remove_outlier_rows=False)

    # With WS50M_MAX included explicitly, Nov 1982 Hurricane Iwa (24.95 m/s) MUST be detected
    # (the old pooled Z-score missed it completely because T2M ~25 C inflated global std).
    _, details_all = flag_outliers(honolulu, threshold=3.0, exclude_parameters=())
    ws_max_1982 = details_all[
        (details_all["PARAMETER"] == "WS50M_MAX")
        & (details_all["YEAR"] == 1982)
        & (details_all["COLUMN"] == "NOV")
    ]
    assert len(ws_max_1982) == 1
    assert ws_max_1982["Z_SCORE"].iloc[0] > 4.0

    # By default, WS50M_MAX is preserved because extreme wind gusts are the signal of interest.
    _, details_default = flag_outliers(honolulu, threshold=3.0)
    assert "WS50M_MAX" not in set(details_default["PARAMETER"])


def test_clean_dataset_preserves_time_series_continuity_by_default() -> None:
    berlin = clean_dataset(REPO_ROOT / "Berlin_Germany.csv")
    # 168 raw rows - 3 blank 1981-1983 ALLSKY_SFC_SW_DWN rows = 165 rows
    assert len(berlin) == 165
    for param, expected_years in [
        ("T2M", 42),
        ("WS50M", 42),
        ("WS50M_MAX", 42),
        ("ALLSKY_SFC_SW_DWN", 39),
    ]:
        years = sorted(berlin.loc[berlin["PARAMETER"] == param, "YEAR"].tolist())
        assert len(years) == expected_years
        assert years == list(range(years[0], years[-1] + 1))


def test_remove_outliers_drops_flagged_rows_when_explicitly_called() -> None:
    berlin = clean_dataset(REPO_ROOT / "Berlin_Germany.csv")
    trimmed = remove_outliers(berlin, threshold=3.0)
    # Only Berlin WS50M 1998 (OCT=9.32, z=3.22) exceeds |z|>3 among non-extreme parameters.
    assert len(trimmed) == len(berlin) - 1
    assert len(trimmed[trimmed["PARAMETER"] == "WS50M_MAX"]) == 42
