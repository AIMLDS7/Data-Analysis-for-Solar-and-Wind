"""Data quality control and cleaning utilities for NASA POWER datasets."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from typing import Literal

import numpy as np
import pandas as pd

from solar_wind.constants import EXTREME_PARAMETERS, MONTH_COLS
from solar_wind.io import PathOrBuffer, load_dataset

logger = logging.getLogger(__name__)


def _resolve_value_columns(df: pd.DataFrame, value_cols: Sequence[str] | None) -> list[str]:
    """Select numeric measurement columns explicitly rather than by positional slicing."""
    if value_cols is not None:
        return [col for col in value_cols if col in df.columns]
    preferred = [col for col in (*MONTH_COLS, "ANN") if col in df.columns]
    if preferred:
        return preferred
    return [
        col
        for col in df.select_dtypes(include=[np.number]).columns
        if col != "YEAR"
    ]


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame of missing-value counts and percentages per column."""
    missing = df.isna().sum()
    total = len(df)
    pct = (missing / total * 100.0) if total > 0 else pd.Series(0.0, index=missing.index)
    return pd.DataFrame({"missing_count": missing, "missing_pct": pct.round(2)})


def summarise_missing(df: pd.DataFrame, verbose: bool = True) -> pd.Series:
    """Log/print a missing-value report and return per-column NaN counts."""
    report = missing_report(df)
    non_zero = report[report["missing_count"] > 0]
    if verbose:
        if non_zero.empty:
            logger.info("Missing value report: No missing values.")
        else:
            logger.info("Missing value report:\n%s", non_zero.to_string())
    return report["missing_count"]


def drop_missing(
    df: pd.DataFrame,
    subset: Sequence[str] | None = None,
    how: Literal["any", "all"] = "any",
) -> pd.DataFrame:
    """Drop rows containing NaN values without dividing by zero on empty DataFrames."""
    before = len(df)
    if before == 0:
        logger.info("Input DataFrame is empty; 0 rows dropped.")
        return df.copy()

    cleaned = df.dropna(
        subset=list(subset) if subset is not None else None,
        how=how,
    ).copy()
    removed = before - len(cleaned)
    pct = (removed / before) * 100.0
    logger.info("Dropped %d rows with NaN values (%.1f%%).", removed, pct)
    return cleaned.reset_index(drop=True)


def identify_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """Return a boolean mask where ``True`` marks values with ``|z| > threshold``.

    Safely returns all ``False`` when the series has fewer than 2 non-null values
    or zero standard deviation.
    """
    if threshold <= 0:
        raise ValueError("threshold must be positive.")

    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    if len(valid) < 2:
        return pd.Series(False, index=series.index, dtype=bool)

    std = float(valid.std(ddof=1))
    if not np.isfinite(std) or std == 0.0:
        return pd.Series(False, index=series.index, dtype=bool)

    mean = float(valid.mean())
    z_scores = (numeric - mean).abs() / std
    return (z_scores > threshold).fillna(False).astype(bool)


def flag_outliers(
    df: pd.DataFrame,
    value_cols: Sequence[str] | None = None,
    threshold: float = 3.0,
    exclude_parameters: Iterable[str] = EXTREME_PARAMETERS,
) -> tuple[pd.Series, pd.DataFrame]:
    """Detect Z-score outliers **grouped per PARAMETER** without pooling units.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset in canonical long schema (``PARAMETER, YEAR, JAN..DEC, ANN``).
    value_cols : Sequence[str] | None
        Measurement columns to evaluate. Defaults to present ``JAN..DEC`` and ``ANN``.
    threshold : float
        Absolute Z-score threshold (default 3.0).
    exclude_parameters : Iterable[str]
        Parameters excluded from outlier flagging (defaults to ``{'WS50M_MAX'}``,
        where extreme wind events are the physical signal of interest).

    Returns
    -------
    row_mask : pd.Series
        Boolean mask aligned with ``df.index`` marking rows containing any outlier.
    details : pd.DataFrame
        Tidy audit table with columns ``['PARAMETER', 'YEAR', 'COLUMN', 'VALUE', 'Z_SCORE']``.
    """
    cols = _resolve_value_columns(df, value_cols)
    row_mask = pd.Series(False, index=df.index, dtype=bool)
    records: list[dict[str, object]] = []

    if df.empty or not cols:
        empty_details = pd.DataFrame(
            columns=["PARAMETER", "YEAR", "COLUMN", "VALUE", "Z_SCORE"]
        )
        return row_mask, empty_details

    excluded = set(exclude_parameters)
    has_parameter = "PARAMETER" in df.columns
    groups = df.groupby("PARAMETER", sort=False) if has_parameter else [("ALL", df)]

    for param, group in groups:
        if str(param) in excluded:
            continue
        for col in cols:
            series = pd.to_numeric(group[col], errors="coerce")
            valid = series.dropna()
            if len(valid) < 2:
                continue
            std = float(valid.std(ddof=1))
            if not np.isfinite(std) or std == 0.0:
                continue
            mean = float(valid.mean())
            z_scores = (series - mean).abs() / std
            flagged_idx = z_scores[z_scores > threshold].index
            if len(flagged_idx) == 0:
                continue
            row_mask.loc[flagged_idx] = True
            for idx in flagged_idx:
                records.append(
                    {
                        "PARAMETER": str(param),
                        "YEAR": int(df.loc[idx, "YEAR"]) if "YEAR" in df.columns else idx,
                        "COLUMN": col,
                        "VALUE": float(series.loc[idx]),
                        "Z_SCORE": round(float(z_scores.loc[idx]), 2),
                    }
                )

    details = pd.DataFrame(
        records,
        columns=["PARAMETER", "YEAR", "COLUMN", "VALUE", "Z_SCORE"],
    )
    return row_mask, details


def remove_outliers(
    df: pd.DataFrame,
    value_cols: Sequence[str] | None = None,
    threshold: float = 3.0,
    exclude_parameters: Iterable[str] = EXTREME_PARAMETERS,
) -> pd.DataFrame:
    """Remove rows flagged as per-parameter Z-score outliers.

    Note: Dropping rows from a time series introduces year gaps. For forecasting
    workflows, prefer inspecting ``flag_outliers()`` instead of deleting rows.
    """
    row_mask, details = flag_outliers(
        df,
        value_cols=value_cols,
        threshold=threshold,
        exclude_parameters=exclude_parameters,
    )
    if details.empty:
        logger.info("Outliers detected: None.")
    else:
        counts = details.groupby(["PARAMETER", "COLUMN"]).size()
        logger.info("Outliers detected per parameter/column:\n%s", counts.to_string())

    cleaned = df.loc[~row_mask].copy().reset_index(drop=True)
    logger.info(
        "Removed %d outlier rows. %d rows remaining.",
        int(row_mask.sum()),
        len(cleaned),
    )
    return cleaned


def clean_dataset(
    source: PathOrBuffer,
    skiprows: int | None = None,
    remove_outlier_rows: bool = False,
    outlier_threshold: float = 3.0,
    exclude_parameters: Iterable[str] = EXTREME_PARAMETERS,
    filename: str | None = None,
) -> pd.DataFrame:
    """Load and clean a NASA POWER or Downloader dataset.

    By default, drops rows where all measurement columns are NaN (such as
    missing 1981–1983 CERES solar irradiance rows) and **flags** per-parameter
    outliers without deleting years so time-series continuity is preserved.
    Set ``remove_outlier_rows=True`` to drop flagged rows explicitly.
    """
    df = load_dataset(source, skiprows=skiprows, filename=filename)
    summarise_missing(df)
    value_cols = _resolve_value_columns(df, None)
    # Drop rows where all measurement columns are NaN (e.g. blank 1981-1983 rows)
    # while preserving partial-year exports from external hourly downloaders.
    df = drop_missing(df, subset=value_cols, how="all")

    if remove_outlier_rows:
        df = remove_outliers(
            df,
            value_cols=value_cols,
            threshold=outlier_threshold,
            exclude_parameters=exclude_parameters,
        )
    else:
        _, details = flag_outliers(
            df,
            value_cols=value_cols,
            threshold=outlier_threshold,
            exclude_parameters=exclude_parameters,
        )
        if not details.empty:
            logger.info(
                "Flagged %d per-parameter outlier cell(s) (retained to preserve time-series continuity).",
                len(details),
            )
    return df
