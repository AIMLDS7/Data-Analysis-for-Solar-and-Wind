"""Data ingestion and schema adapters for NASA POWER datasets.

Supports two input formats seamlessly:
1. NASA POWER monthly/annual CSV exports (stacked long schema:
   ``PARAMETER, YEAR, JAN..DEC, ANN`` with a variable-length metadata header
   ending in ``-END HEADER-`` and ``-999`` missing-value sentinels).
2. Wide ``DateTime_UTC`` CSV/Excel exports or in-memory DataFrames from the
   companion ``NASA_POWER_Hourly_Climate_Data_Downloader_Global`` repository
   (Option B integration).
"""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Literal, TextIO

import numpy as np
import pandas as pd

from solar_wind.constants import (
    EXTREME_PARAMETERS,
    IRRADIANCE_PARAMS,
    MONTH_COLS,
    MONTH_TO_NUM,
    NASA_MISSING_VALUES,
)

logger = logging.getLogger(__name__)

PathOrBuffer = str | Path | BinaryIO | TextIO

_END_HEADER_MARKER = "-END HEADER-"
_MAX_HEADER_SCAN_LINES = 100
_DATETIME_COL_CANDIDATES = ("DateTime_UTC", "datetime_utc", "datetime", "timestamp", "date", "Date")


@dataclass(frozen=True)
class DatasetMetadata:
    """Metadata parsed from a NASA POWER file header or downloader filename."""

    source_format: Literal["nasa_monthly_csv", "downloader_wide"]
    city: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    elevation_m: float | None = None
    date_range: str | None = None
    raw_header: list[str] = field(default_factory=list)


def _read_text_lines(source: PathOrBuffer) -> tuple[list[str], str]:
    """Read text content from a file path or file-like stream without losing data."""
    if isinstance(source, (str, Path)):
        text = Path(source).read_text(encoding="utf-8-sig", errors="replace")
    else:
        pos = source.tell() if hasattr(source, "tell") else None
        raw = source.read()
        if pos is not None and hasattr(source, "seek"):
            source.seek(pos)
        if isinstance(raw, bytes):
            text = raw.decode("utf-8-sig", errors="replace")
        else:
            text = str(raw)
    return text.splitlines(), text


def detect_nasa_header_rows(lines: list[str]) -> int:
    """Return the number of metadata header lines to skip before the CSV column header."""
    for idx, line in enumerate(lines[:_MAX_HEADER_SCAN_LINES]):
        if _END_HEADER_MARKER in line.strip():
            return idx + 1
    return 0


def parse_nasa_header_metadata(header_lines: list[str]) -> DatasetMetadata:
    """Extract location, elevation, and date range from a NASA POWER metadata header."""
    latitude = longitude = elevation_m = None
    date_range = None

    for line in header_lines:
        stripped = line.strip()
        if stripped.startswith("Dates"):
            parts = stripped.split(":", maxsplit=1)
            if len(parts) == 2:
                date_range = parts[1].strip()
        elif stripped.startswith("Location"):
            lat_match = re.search(r"Latitude\s+([-+]?\d+(?:\.\d+)?)", stripped)
            lon_match = re.search(r"Longitude\s+([-+]?\d+(?:\.\d+)?)", stripped)
            if lat_match:
                latitude = float(lat_match.group(1))
            if lon_match:
                longitude = float(lon_match.group(1))
        elif "Elevation" in stripped:
            elev_match = re.search(r"=\s*([-+]?\d+(?:\.\d+)?)\s*meters", stripped)
            if elev_match:
                elevation_m = float(elev_match.group(1))

    return DatasetMetadata(
        source_format="nasa_monthly_csv",
        latitude=latitude,
        longitude=longitude,
        elevation_m=elevation_m,
        date_range=date_range,
        raw_header=header_lines,
    )


def _normalize_long_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and coerce column types for the canonical long monthly/annual schema."""
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]

    missing_required = [col for col in ("PARAMETER", "YEAR") if col not in df.columns]
    if missing_required:
        raise ValueError(
            f"Missing required column(s) {missing_required}. Found columns: {list(df.columns)}"
        )

    present_months = [col for col in MONTH_COLS if col in df.columns]
    if not present_months and "ANN" not in df.columns:
        raise ValueError(
            "Dataset must include monthly columns (JAN..DEC) and/or an 'ANN' column."
        )

    df["PARAMETER"] = df["PARAMETER"].astype(str).str.strip()
    df["YEAR"] = pd.to_numeric(df["YEAR"], errors="coerce")
    df = df.dropna(subset=["YEAR"]).copy()
    df["YEAR"] = df["YEAR"].astype(int)

    value_cols = present_months + (["ANN"] if "ANN" in df.columns else [])
    for col in value_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].replace(list(NASA_MISSING_VALUES), np.nan)

    if "ANN" not in df.columns and present_months:
        # Derive ANN using max for extreme parameters and mean for standard parameters.
        is_extreme = df["PARAMETER"].isin(EXTREME_PARAMETERS)
        df["ANN"] = np.where(
            is_extreme,
            df[present_months].max(axis=1),
            df[present_months].mean(axis=1),
        )

    ordered_cols = ["PARAMETER", "YEAR", *present_months, "ANN"]
    extra_cols = [col for col in df.columns if col not in ordered_cols]
    df = df[ordered_cols + extra_cols].sort_values(
        ["PARAMETER", "YEAR"], kind="mergesort"
    )
    return df.reset_index(drop=True)


def load_nasa_power_monthly_csv(
    source: PathOrBuffer,
    skiprows: int | None = None,
    na_values: tuple[float, ...] = NASA_MISSING_VALUES,
    return_metadata: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, DatasetMetadata]:
    """Load a NASA POWER monthly/annual CSV, dynamically skipping metadata headers.

    Handles variable-length ``-BEGIN HEADER-`` / ``-END HEADER-`` blocks as well
    as ``-999`` sentinel missing values.
    """
    lines, text = _read_text_lines(source)
    detected_skip = detect_nasa_header_rows(lines) if skiprows is None else skiprows
    metadata = parse_nasa_header_metadata(lines[:detected_skip])

    df = pd.read_csv(
        io.StringIO(text),
        skiprows=detected_skip,
        na_values=list(na_values),
    )
    df = _normalize_long_df(df)
    logger.info(
        "Loaded NASA POWER monthly dataset (%d rows, %d columns, skipped %d header lines).",
        df.shape[0],
        df.shape[1],
        detected_skip,
    )
    if return_metadata:
        return df, metadata
    return df


def _infer_irradiance_is_wm2(
    wide_df: pd.DataFrame,
    irradiance_unit: Literal["auto", "W/m2", "kW-hr/m2/day"],
) -> bool:
    """Decide whether irradiance columns in a wide DataFrame are in W/m²."""
    if irradiance_unit == "W/m2":
        return True
    if irradiance_unit == "kW-hr/m2/day":
        return False

    # Heuristic for "auto": sub-daily index cadence OR values > 15 (daily-mean
    # GHI on Earth never exceeds ~10 kW-hr/m²/day, whereas hourly W/m² reaches 500–1100).
    if len(wide_df.index) >= 2:
        median_delta = wide_df.index.to_series().diff().dropna().median()
        if pd.notna(median_delta) and median_delta < pd.Timedelta(hours=23):
            return True

    irr_cols = [col for col in wide_df.columns if col in IRRADIANCE_PARAMS]
    for col in irr_cols:
        series = pd.to_numeric(wide_df[col], errors="coerce").dropna()
        if not series.empty and float(series.max()) > 15.0:
            return True
    return False


def from_downloader_dataframe(
    wide_df: pd.DataFrame,
    irradiance_unit: Literal["auto", "W/m2", "kW-hr/m2/day"] = "auto",
    derive_ws50m_max: bool = True,
    na_values: tuple[float, ...] = NASA_MISSING_VALUES,
) -> pd.DataFrame:
    """Convert a wide ``DatetimeIndex`` DataFrame from the external Downloader repo.

    This is the primary Option B integration hook for
    ``AIMLDS7/NASA_POWER_Hourly_Climate_Data_Downloader_Global``. It accepts
    hourly, daily, or monthly DataFrames indexed by UTC timestamps (or having a
    ``DateTime_UTC`` column), converts ``-999`` sentinels to ``NaN``, harmonizes
    hourly irradiance (W/m²) to kW-hr/m²/day (``mean_W_m2 * 24 / 1000``), and
    aggregates into the canonical monthly/annual schema (``PARAMETER, YEAR,
    JAN..DEC, ANN``).
    """
    df = wide_df.copy()

    if not isinstance(df.index, pd.DatetimeIndex):
        dt_col = next((c for c in _DATETIME_COL_CANDIDATES if c in df.columns), None)
        if dt_col is None:
            raise ValueError(
                "Expected a DatetimeIndex or a timestamp column such as "
                f"{_DATETIME_COL_CANDIDATES}. Found columns: {list(df.columns)}"
            )
        df[dt_col] = pd.to_datetime(df[dt_col], errors="coerce", utc=True)
        df = df.dropna(subset=[dt_col]).set_index(dt_col)

    df = df.sort_index()
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)

    numeric_cols: list[str] = []
    for col in df.columns:
        coerced = pd.to_numeric(df[col], errors="coerce").replace(list(na_values), np.nan)
        if coerced.notna().any():
            df[col] = coerced
            numeric_cols.append(col)

    if not numeric_cols:
        raise ValueError("No numeric parameter columns found in downloader DataFrame.")

    df = df[numeric_cols].copy()
    is_wm2 = _infer_irradiance_is_wm2(df, irradiance_unit=irradiance_unit)

    # Check if hourly cadence for precipitation conversion (mm/hr -> mm/day).
    is_hourly = False
    if len(df.index) >= 2:
        median_delta = df.index.to_series().diff().dropna().median()
        is_hourly = pd.notna(median_delta) and median_delta <= pd.Timedelta(hours=2)

    if is_wm2:
        for col in numeric_cols:
            if col in IRRADIANCE_PARAMS:
                df[col] = df[col] * (24.0 / 1000.0)

    if is_hourly and "PRECTOTCORR" in df.columns:
        df["PRECTOTCORR"] = df["PRECTOTCORR"] * 24.0

    # Derive WS50M_MAX from high-frequency WS50M when not explicitly provided.
    extra_max_series: pd.Series | None = None
    if derive_ws50m_max and "WS50M" in df.columns and "WS50M_MAX" not in df.columns:
        extra_max_series = df["WS50M"]

    records: list[dict[str, object]] = []
    df_years = df.index.year
    df_months = df.index.month

    for param in numeric_cols:
        agg = "max" if param in EXTREME_PARAMETERS else "mean"
        grouped = df[param].groupby([df_years, df_months]).agg(agg).unstack(fill_value=np.nan)
        annual = df[param].groupby(df_years).agg(agg)

        for year in sorted(grouped.index):
            row: dict[str, object] = {"PARAMETER": param, "YEAR": int(year)}
            for month_name, month_num in MONTH_TO_NUM.items():
                val = grouped.loc[year, month_num] if month_num in grouped.columns else np.nan
                row[month_name] = round(float(val), 4) if pd.notna(val) else np.nan
            ann_val = annual.loc[year]
            row["ANN"] = round(float(ann_val), 4) if pd.notna(ann_val) else np.nan
            records.append(row)

    if extra_max_series is not None:
        grouped_max = (
            extra_max_series.groupby([df_years, df_months]).max().unstack(fill_value=np.nan)
        )
        annual_max = extra_max_series.groupby(df_years).max()
        for year in sorted(grouped_max.index):
            row = {"PARAMETER": "WS50M_MAX", "YEAR": int(year)}
            for month_name, month_num in MONTH_TO_NUM.items():
                val = (
                    grouped_max.loc[year, month_num]
                    if month_num in grouped_max.columns
                    else np.nan
                )
                row[month_name] = round(float(val), 4) if pd.notna(val) else np.nan
            ann_val = annual_max.loc[year]
            row["ANN"] = round(float(ann_val), 4) if pd.notna(ann_val) else np.nan
            records.append(row)

    return _normalize_long_df(pd.DataFrame(records))


def load_downloader_export(
    source: PathOrBuffer,
    filename: str | None = None,
    irradiance_unit: Literal["auto", "W/m2", "kW-hr/m2/day"] = "auto",
    derive_ws50m_max: bool = True,
) -> pd.DataFrame:
    """Load a CSV or Excel (``.xlsx``) export created by the external NASA POWER Downloader."""
    name = filename or (str(source) if isinstance(source, (str, Path)) else "")
    suffix = Path(name).suffix.lower()

    if suffix in (".xlsx", ".xls"):
        wide_df = pd.read_excel(source)
    else:
        wide_df = pd.read_csv(source, na_values=list(NASA_MISSING_VALUES))

    return from_downloader_dataframe(
        wide_df,
        irradiance_unit=irradiance_unit,
        derive_ws50m_max=derive_ws50m_max,
    )


def load_dataset(
    source: PathOrBuffer,
    skiprows: int | None = None,
    filename: str | None = None,
    irradiance_unit: Literal["auto", "W/m2", "kW-hr/m2/day"] = "auto",
) -> pd.DataFrame:
    """Auto-detect and load either a NASA POWER monthly CSV or a Downloader CSV/XLSX export."""
    name = filename or (str(source) if isinstance(source, (str, Path)) else "")
    suffix = Path(name).suffix.lower()

    if suffix in (".xlsx", ".xls"):
        return load_downloader_export(
            source, filename=name, irradiance_unit=irradiance_unit
        )

    lines, text = _read_text_lines(source)
    detected_skip = detect_nasa_header_rows(lines) if skiprows is None else skiprows

    header_line = lines[detected_skip] if detected_skip < len(lines) else ""
    header_cols = [col.strip() for col in header_line.split(",")]

    if "PARAMETER" in header_cols and "YEAR" in header_cols:
        return load_nasa_power_monthly_csv(io.StringIO(text), skiprows=detected_skip)

    if any(col in _DATETIME_COL_CANDIDATES for col in header_cols):
        return load_downloader_export(
            io.StringIO(text), filename=name, irradiance_unit=irradiance_unit
        )

    # Fall back to NASA monthly loader so validation produces a clear error message.
    return load_nasa_power_monthly_csv(io.StringIO(text), skiprows=detected_skip)


def load_from_external_downloader(
    *,
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    parameters: list[str] | None = None,
    community: str = "RE",
    fetcher: object | None = None,
) -> pd.DataFrame:
    """Option B integration bridge for an external NASA POWER downloader package.

    Pass a custom ``fetcher`` callable returning a wide ``DatetimeIndex`` DataFrame,
    or install the companion ``nasa-power-downloader`` package once packaged.
    """
    if fetcher is not None:
        if not callable(fetcher):
            raise TypeError("fetcher must be callable.")
        wide_df = fetcher(
            latitude=latitude,
            longitude=longitude,
            start_date=start_date,
            end_date=end_date,
            parameters=parameters,
            community=community,
        )
        return from_downloader_dataframe(wide_df)

    try:
        import nasa_power_downloader  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "External package 'nasa_power_downloader' is not installed. "
            "Install AIMLDS7/NASA_POWER_Hourly_Climate_Data_Downloader_Global or "
            "pass a CSV/XLSX export to load_downloader_export() / load_dataset()."
        ) from exc

    wide_df = nasa_power_downloader.fetch(
        latitude=latitude,
        longitude=longitude,
        start_date=start_date,
        end_date=end_date,
        parameters=parameters,
        community=community,
    )
    return from_downloader_dataframe(wide_df)


def to_monthly_wide(df: pd.DataFrame) -> pd.DataFrame:
    """Convert canonical long data (``PARAMETER, YEAR, JAN..DEC``) to a wide monthly DataFrame.

    Returns a DataFrame indexed by a sorted monthly ``DatetimeIndex`` (month start,
    ``freq='MS'``) with one column per ``PARAMETER``.
    """
    present_months = [col for col in MONTH_COLS if col in df.columns]
    if not present_months:
        raise ValueError("DataFrame has no monthly columns (JAN..DEC) to reshape.")

    melted = df.melt(
        id_vars=["PARAMETER", "YEAR"],
        value_vars=present_months,
        var_name="MONTH",
        value_name="VALUE",
    )
    melted["MONTH_NUM"] = melted["MONTH"].map(MONTH_TO_NUM)
    melted["DATE"] = pd.to_datetime(
        {
            "year": melted["YEAR"].astype(int),
            "month": melted["MONTH_NUM"].astype(int),
            "day": 1,
        }
    )

    wide = melted.pivot_table(
        index="DATE",
        columns="PARAMETER",
        values="VALUE",
        aggfunc="mean",
    ).sort_index()
    wide.columns.name = None
    if not wide.empty:
        full_index = pd.date_range(wide.index.min(), wide.index.max(), freq="MS")
        wide = wide.reindex(full_index)
        wide.index.name = "DATE"
    return wide


def to_annual_wide(df: pd.DataFrame) -> pd.DataFrame:
    """Convert canonical long data to a wide annual DataFrame indexed by integer ``YEAR``."""
    if "ANN" not in df.columns:
        raise ValueError("DataFrame must contain an 'ANN' column.")

    wide = df.pivot_table(
        index="YEAR",
        columns="PARAMETER",
        values="ANN",
        aggfunc="mean",
    ).sort_index()
    wide.columns.name = None
    wide.index = wide.index.astype(int)
    return wide
