"""Data quality control, physical plausibility validation, and cleaning utilities."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from solar_wind.constants import EXTREME_PARAMETERS, MONTH_COLS, PHYSICAL_BOUNDS
from solar_wind.io import (
    DatasetMetadata,
    PathOrBuffer,
    compute_expected_ann,
    get_metadata,
    load_dataset,
)

logger = logging.getLogger(__name__)

OutlierMethod = Literal["zscore", "modified_zscore", "iqr"]


@dataclass(frozen=True)
class QualityReport:
    """Structured audit report produced by :func:`build_quality_report` / :func:`clean_dataset_with_report`."""

    raw_rows: int
    cleaned_rows: int
    dropped_empty_rows: int
    missing_summary: pd.DataFrame
    physical_violations: pd.DataFrame
    ann_discrepancies: pd.DataFrame
    outliers: pd.DataFrame
    outlier_method: str
    outlier_threshold: float
    warnings: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """True when zero physical plausibility violations are present."""
        return self.physical_violations.empty

    def to_dict(self) -> dict[str, object]:
        return {
            "raw_rows": self.raw_rows,
            "cleaned_rows": self.cleaned_rows,
            "dropped_empty_rows": self.dropped_empty_rows,
            "physical_violation_count": int(len(self.physical_violations)),
            "ann_discrepancy_count": int(len(self.ann_discrepancies)),
            "outlier_cell_count": int(len(self.outliers)),
            "outlier_method": self.outlier_method,
            "outlier_threshold": self.outlier_threshold,
            "passed": self.passed,
            "warnings": list(self.warnings),
        }


def _resolve_value_columns(df: pd.DataFrame, value_cols: Sequence[str] | None) -> list[str]:
    """Select numeric measurement columns explicitly rather than by positional slicing."""
    if value_cols is not None:
        return [col for col in value_cols if col in df.columns]
    preferred = [col for col in (*MONTH_COLS, "ANN") if col in df.columns]
    if preferred:
        return preferred
    return [col for col in df.select_dtypes(include=[np.number]).columns if col != "YEAR"]


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame of missing-value counts and percentages per column."""
    missing = df.isna().sum()
    total = len(df)
    pct = (missing / total * 100.0) if total > 0 else pd.Series(0.0, index=missing.index)
    return pd.DataFrame({"missing_count": missing, "missing_pct": pct.round(2)})


def summarise_missing(df: pd.DataFrame, verbose: bool = True) -> pd.Series:
    """Log a missing-value report and return per-column NaN counts."""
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
    meta = get_metadata(df)
    before = len(df)
    if before == 0:
        logger.info("Input DataFrame is empty; 0 rows dropped.")
        out = df.copy()
        if meta is not None:
            out.attrs["solar_wind_metadata"] = meta
        return out

    cleaned = df.dropna(
        subset=list(subset) if subset is not None else None,
        how=how,
    ).copy()
    removed = before - len(cleaned)
    pct = (removed / before) * 100.0
    logger.info("Dropped %d rows with NaN values (%.1f%%).", removed, pct)
    cleaned = cleaned.reset_index(drop=True)
    if meta is not None:
        cleaned.attrs["solar_wind_metadata"] = meta
    return cleaned


def validate_physical_bounds(
    df: pd.DataFrame,
    bounds: Mapping[str, tuple[float | None, float | None]] = PHYSICAL_BOUNDS,
    value_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Check measurement values against physical plausibility limits and cross-variable logic.

    Checks:
    1. Per-parameter lower/upper physical bounds (including ``WS50M_MAX``, never skipped).
    2. Leftover ``-999`` sentinel values.
    3. Cross-variable consistency: ``WS50M_MAX >= WS50M`` for overlapping ``YEAR``/month cells.
    """
    cols = _resolve_value_columns(df, value_cols)
    columns = ["PARAMETER", "YEAR", "COLUMN", "VALUE", "RULE"]
    if df.empty or not cols:
        return pd.DataFrame(columns=columns)

    records: list[dict[str, object]] = []
    has_param = "PARAMETER" in df.columns
    has_year = "YEAR" in df.columns

    for pos in range(len(df)):
        row = df.iloc[pos]
        param = str(row["PARAMETER"]) if has_param else "ALL"
        year_val = int(row["YEAR"]) if has_year else pos
        lo, hi = bounds.get(param, (None, None))

        for col in cols:
            raw = row[col]
            if pd.isna(raw):
                continue
            val = float(raw)
            if not np.isfinite(val):
                records.append({"PARAMETER": param, "YEAR": year_val, "COLUMN": col, "VALUE": val, "RULE": "non_finite"})
            elif val == -999.0:
                records.append({"PARAMETER": param, "YEAR": year_val, "COLUMN": col, "VALUE": val, "RULE": "sentinel_-999"})
            else:
                if lo is not None and val < lo:
                    records.append({"PARAMETER": param, "YEAR": year_val, "COLUMN": col, "VALUE": val, "RULE": f"below_min({lo})"})
                if hi is not None and val > hi:
                    records.append({"PARAMETER": param, "YEAR": year_val, "COLUMN": col, "VALUE": val, "RULE": f"above_max({hi})"})

    # Cross-variable physical constraint: WS50M_MAX >= WS50M (within tiny rounding slack).
    if has_param and has_year and {"WS50M", "WS50M_MAX"}.issubset(set(df["PARAMETER"].astype(str))):
        ws = df[df["PARAMETER"] == "WS50M"].set_index("YEAR")[cols]
        ws_max = df[df["PARAMETER"] == "WS50M_MAX"].set_index("YEAR")[cols]
        common_years = ws.index.intersection(ws_max.index)
        for yr in common_years:
            for col in cols:
                v_mean = ws.loc[yr, col]
                v_peak = ws_max.loc[yr, col]
                if isinstance(v_mean, pd.Series) or isinstance(v_peak, pd.Series):
                    continue
                if pd.notna(v_mean) and pd.notna(v_peak) and float(v_peak) < float(v_mean) - 1e-6:
                    records.append(
                        {
                            "PARAMETER": "WS50M_MAX",
                            "YEAR": int(yr),
                            "COLUMN": col,
                            "VALUE": float(v_peak),
                            "RULE": f"ws50m_max<ws50m({float(v_mean):.3f})",
                        }
                    )

    return pd.DataFrame(records, columns=columns)


def audit_annual_consistency(
    df: pd.DataFrame,
    tolerance: float = 0.05,
) -> pd.DataFrame:
    """Compare reported ``ANN`` values against leap-year calendar-day-weighted monthly values."""
    cols = ["PARAMETER", "YEAR", "REPORTED_ANN", "EXPECTED_ANN", "ABS_DIFF"]
    if df.empty or "ANN" not in df.columns:
        return pd.DataFrame(columns=cols)
    present_months = [c for c in MONTH_COLS if c in df.columns]
    if not present_months:
        return pd.DataFrame(columns=cols)

    expected = compute_expected_ann(df)
    reported = pd.to_numeric(df["ANN"], errors="coerce")
    diff = (reported - expected).abs()
    mask = reported.notna() & expected.notna() & (diff > tolerance)
    if not mask.any():
        return pd.DataFrame(columns=cols)

    out = pd.DataFrame(
        {
            "PARAMETER": df.loc[mask, "PARAMETER"].astype(str).to_numpy(),
            "YEAR": df.loc[mask, "YEAR"].astype(int).to_numpy(),
            "REPORTED_ANN": reported.loc[mask].to_numpy(dtype=float),
            "EXPECTED_ANN": np.round(expected.loc[mask].to_numpy(dtype=float), 4),
            "ABS_DIFF": np.round(diff.loc[mask].to_numpy(dtype=float), 4),
        }
    )
    return out.reset_index(drop=True)


def identify_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """Return a boolean mask where ``True`` marks values with ``|z| > threshold``."""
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


def identify_outliers_modified_zscore(series: pd.Series, threshold: float = 3.5) -> pd.Series:
    """Robust Iglewicz & Hoaglin (1993) MAD-based Modified Z-score outlier detector.

    ``M_i = 0.6745 * |x_i - median(x)| / MAD``. Resistant to masking/swamping by extremes.
    """
    if threshold <= 0:
        raise ValueError("threshold must be positive.")

    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    if len(valid) < 3:
        return pd.Series(False, index=series.index, dtype=bool)

    median = float(valid.median())
    mad = float((valid - median).abs().median())
    if not np.isfinite(mad) or mad == 0.0:
        return pd.Series(False, index=series.index, dtype=bool)

    mz = 0.6745 * (numeric - median).abs() / mad
    return (mz > threshold).fillna(False).astype(bool)


def identify_outliers_iqr(series: pd.Series, factor: float = 1.5) -> pd.Series:
    """Tukey IQR fence outlier detector (``x < Q1 - k*IQR`` or ``x > Q3 + k*IQR``)."""
    if factor <= 0:
        raise ValueError("factor must be positive.")

    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    if len(valid) < 4:
        return pd.Series(False, index=series.index, dtype=bool)

    q1 = float(valid.quantile(0.25))
    q3 = float(valid.quantile(0.75))
    iqr = q3 - q1
    if not np.isfinite(iqr) or iqr == 0.0:
        return pd.Series(False, index=series.index, dtype=bool)

    mask = (numeric < (q1 - factor * iqr)) | (numeric > (q3 + factor * iqr))
    return mask.fillna(False).astype(bool)


def _compute_scores(series: pd.Series, method: OutlierMethod) -> pd.Series:
    """Return non-negative anomaly score per observation for the chosen outlier method."""
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    if method == "zscore":
        if len(valid) < 2:
            return pd.Series(np.nan, index=series.index)
        std = float(valid.std(ddof=1))
        if not np.isfinite(std) or std == 0.0:
            return pd.Series(np.nan, index=series.index)
        return (numeric - float(valid.mean())).abs() / std
    if method == "modified_zscore":
        if len(valid) < 3:
            return pd.Series(np.nan, index=series.index)
        med = float(valid.median())
        mad = float((valid - med).abs().median())
        if not np.isfinite(mad) or mad == 0.0:
            return pd.Series(np.nan, index=series.index)
        return 0.6745 * (numeric - med).abs() / mad
    if method == "iqr":
        if len(valid) < 4:
            return pd.Series(np.nan, index=series.index)
        q1 = float(valid.quantile(0.25))
        q3 = float(valid.quantile(0.75))
        iqr = q3 - q1
        if not np.isfinite(iqr) or iqr == 0.0:
            return pd.Series(np.nan, index=series.index)
        below = (q1 - numeric) / iqr
        above = (numeric - q3) / iqr
        return np.maximum(below, above)
    raise ValueError(f"Unsupported outlier method: {method!r}")


def flag_outliers(
    df: pd.DataFrame,
    value_cols: Sequence[str] | None = None,
    threshold: float = 3.0,
    exclude_parameters: Iterable[str] = EXTREME_PARAMETERS,
    method: OutlierMethod = "zscore",
) -> tuple[pd.Series, pd.DataFrame]:
    """Detect outliers **grouped per PARAMETER** without pooling incompatible units.

    Supports ``method='zscore'`` (classic, default for compatibility),
    ``'modified_zscore'`` (robust MAD-based Iglewicz-Hoaglin), and ``'iqr'`` (Tukey fence).
    """
    if threshold <= 0:
        raise ValueError("threshold must be positive.")

    cols = _resolve_value_columns(df, value_cols)
    row_mask = pd.Series(False, index=df.index, dtype=bool)
    detail_cols = ["PARAMETER", "YEAR", "COLUMN", "VALUE", "Z_SCORE"]

    if df.empty or not cols:
        return row_mask, pd.DataFrame(columns=detail_cols)

    records: list[dict[str, object]] = []
    excluded = set(exclude_parameters)
    has_parameter = "PARAMETER" in df.columns
    # Work on integer positions to stay safe even if caller passes duplicate index labels.
    indexed = df.reset_index(drop=True)
    orig_index = df.index
    groups = indexed.groupby("PARAMETER", sort=False) if has_parameter else [("ALL", indexed)]

    for param, group in groups:
        if str(param) in excluded:
            continue
        for col in cols:
            series = pd.to_numeric(group[col], errors="coerce")
            scores = _compute_scores(series, method=method)
            flagged_pos = scores[scores > threshold].index
            if len(flagged_pos) == 0:
                continue
            for pos in flagged_pos:
                row_mask.iloc[pos] = True
                year_val = int(indexed.loc[pos, "YEAR"]) if "YEAR" in indexed.columns else orig_index[pos]
                records.append(
                    {
                        "PARAMETER": str(param),
                        "YEAR": year_val,
                        "COLUMN": col,
                        "VALUE": float(series.loc[pos]),
                        "Z_SCORE": round(float(scores.loc[pos]), 2),
                    }
                )

    return row_mask, pd.DataFrame(records, columns=detail_cols)


def remove_outliers(
    df: pd.DataFrame,
    value_cols: Sequence[str] | None = None,
    threshold: float = 3.0,
    exclude_parameters: Iterable[str] = EXTREME_PARAMETERS,
    method: OutlierMethod = "zscore",
) -> pd.DataFrame:
    """Remove rows flagged as per-parameter outliers (preserving metadata attrs)."""
    meta = get_metadata(df)
    row_mask, details = flag_outliers(
        df,
        value_cols=value_cols,
        threshold=threshold,
        exclude_parameters=exclude_parameters,
        method=method,
    )
    if details.empty:
        logger.info("Outliers detected: None.")
    else:
        counts = details.groupby(["PARAMETER", "COLUMN"]).size()
        logger.info("Outliers detected per parameter/column:\n%s", counts.to_string())

    cleaned = df.loc[~row_mask].copy().reset_index(drop=True)
    if meta is not None:
        cleaned.attrs["solar_wind_metadata"] = meta
    logger.info(
        "Removed %d outlier rows. %d rows remaining.",
        int(row_mask.sum()),
        len(cleaned),
    )
    return cleaned


def build_quality_report(
    df: pd.DataFrame,
    *,
    raw_rows: int | None = None,
    outlier_threshold: float = 3.0,
    outlier_method: OutlierMethod = "zscore",
    exclude_parameters: Iterable[str] = EXTREME_PARAMETERS,
    ann_tolerance: float = 0.05,
    extra_warnings: Sequence[str] = (),
) -> QualityReport:
    """Run full QA/QC checks (missingness, physical bounds, ANN consistency, outliers)."""
    miss = missing_report(df)
    phys = validate_physical_bounds(df)
    ann_disc = audit_annual_consistency(df, tolerance=ann_tolerance)
    _, outliers = flag_outliers(
        df,
        threshold=outlier_threshold,
        exclude_parameters=exclude_parameters,
        method=outlier_method,
    )
    warnings_list = list(extra_warnings)
    if not phys.empty:
        warnings_list.append(f"Detected {len(phys)} physical plausibility violation(s).")
    if not ann_disc.empty:
        warnings_list.append(
            f"Detected {len(ann_disc)} ANN vs calendar-day-weighted monthly discrepancy(ies) > {ann_tolerance}."
        )
    raw_n = raw_rows if raw_rows is not None else len(df)
    return QualityReport(
        raw_rows=raw_n,
        cleaned_rows=len(df),
        dropped_empty_rows=max(0, raw_n - len(df)),
        missing_summary=miss,
        physical_violations=phys,
        ann_discrepancies=ann_disc,
        outliers=outliers,
        outlier_method=outlier_method,
        outlier_threshold=outlier_threshold,
        warnings=warnings_list,
    )


def clean_dataset_with_report(
    source: PathOrBuffer,
    skiprows: int | None = None,
    remove_outlier_rows: bool = False,
    outlier_threshold: float = 3.0,
    outlier_method: OutlierMethod = "zscore",
    exclude_parameters: Iterable[str] = EXTREME_PARAMETERS,
    filename: str | None = None,
    ann_tolerance: float = 0.05,
) -> tuple[pd.DataFrame, DatasetMetadata, QualityReport]:
    """Load, validate, and clean a dataset while preserving metadata and returning QA/QC audit."""
    loaded = load_dataset(source, skiprows=skiprows, filename=filename, return_metadata=True)
    df, metadata = loaded  # type: ignore[misc]
    raw_rows = len(df)

    summarise_missing(df)
    value_cols = _resolve_value_columns(df, None)
    df = drop_missing(df, subset=value_cols, how="all")

    report = build_quality_report(
        df,
        raw_rows=raw_rows,
        outlier_threshold=outlier_threshold,
        outlier_method=outlier_method,
        exclude_parameters=exclude_parameters,
        ann_tolerance=ann_tolerance,
        extra_warnings=metadata.warnings,
    )

    if remove_outlier_rows:
        df = remove_outliers(
            df,
            value_cols=value_cols,
            threshold=outlier_threshold,
            exclude_parameters=exclude_parameters,
            method=outlier_method,
        )
    elif not report.outliers.empty:
        logger.info(
            "Flagged %d per-parameter outlier cell(s) (retained to preserve time-series continuity).",
            len(report.outliers),
        )

    df.attrs["solar_wind_metadata"] = metadata
    df.attrs["solar_wind_quality_summary"] = report.to_dict()
    return df, metadata, report


def clean_dataset(
    source: PathOrBuffer,
    skiprows: int | None = None,
    remove_outlier_rows: bool = False,
    outlier_threshold: float = 3.0,
    outlier_method: OutlierMethod = "zscore",
    exclude_parameters: Iterable[str] = EXTREME_PARAMETERS,
    filename: str | None = None,
) -> pd.DataFrame:
    """Load and clean a NASA POWER or Downloader dataset (metadata attached via ``df.attrs``)."""
    df, _, _ = clean_dataset_with_report(
        source,
        skiprows=skiprows,
        remove_outlier_rows=remove_outlier_rows,
        outlier_threshold=outlier_threshold,
        outlier_method=outlier_method,
        exclude_parameters=exclude_parameters,
        filename=filename,
    )
    return df
