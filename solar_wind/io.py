"""Data ingestion, metadata provenance, and schema adapters for NASA POWER datasets.

Supports three complementary workflows:
1. NASA POWER monthly/annual CSV exports (stacked long schema:
   ``PARAMETER, YEAR, JAN..DEC, ANN`` with a variable-length metadata header
   ending in ``-END HEADER-`` and ``-999`` missing-value sentinels).
2. Wide ``DateTime_UTC`` CSV/Excel exports or in-memory DataFrames from the
   companion ``NASA_POWER_Hourly_Climate_Data_Downloader_Global`` repository
   (Option B integration), including full preservation of sub-daily resolution
   via :class:`HourlyDataset` for exact hourly Weibull and PV/wind simulation.
3. Calendar-day-weighted (leap-year-aware) ``ANN`` derivation and SHA-256 input
   provenance tracking for reproducible research reports.
"""

from __future__ import annotations

import calendar
import csv
import hashlib
import io
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import BinaryIO, Literal, TextIO
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from solar_wind.constants import (
    DAYS_IN_MONTH_NON_LEAP,
    DEFAULT_PARAMETERS,
    EXTREME_PARAMETERS,
    IRRADIANCE_PARAMS,
    KNOWN_CITY_COORDS,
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
    """Provenance and geospatial metadata parsed from a NASA POWER file or filename."""

    source_format: Literal["nasa_monthly_csv", "nasa_power_api", "downloader_wide"]
    city: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    elevation_m: float | None = None
    date_range: str | None = None
    resolution: Literal["monthly", "daily", "hourly", "subdaily", "unknown"] = "monthly"
    sha256: str | None = None
    source_name: str | None = None
    raw_header: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class HourlyDataset:
    """Container preserving raw sub-daily / hourly observations alongside monthly view."""

    hourly_df: pd.DataFrame
    monthly_df: pd.DataFrame
    metadata: DatasetMetadata
    completeness: pd.DataFrame


def get_metadata(df: pd.DataFrame) -> DatasetMetadata | None:
    """Retrieve attached :class:`DatasetMetadata` from a DataFrame if present."""
    meta = df.attrs.get("solar_wind_metadata")
    return meta if isinstance(meta, DatasetMetadata) else None


def resolve_site_coords(
    metadata: DatasetMetadata | None = None,
    city: str | None = None,
) -> tuple[float | None, float | None, float | None]:
    """Return ``(latitude, longitude, elevation_m)`` from metadata or known bundled cities."""
    lat = metadata.latitude if metadata is not None else None
    lon = metadata.longitude if metadata is not None else None
    elev = metadata.elevation_m if metadata is not None else None
    if (lat is None or lon is None) and city in KNOWN_CITY_COORDS:
        k_lat, k_lon, k_elev = KNOWN_CITY_COORDS[city]
        lat = k_lat if lat is None else lat
        lon = k_lon if lon is None else lon
        elev = k_elev if elev is None else elev
    return lat, lon, elev


def _compute_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_text_and_digest(source: PathOrBuffer) -> tuple[list[str], str, str, str | None]:
    """Read text content and SHA-256 digest from a file path or stream without consuming it."""
    source_name: str | None = None
    if isinstance(source, (str, Path)):
        path = Path(source)
        raw_bytes = path.read_bytes()
        text = raw_bytes.decode("utf-8-sig", errors="replace")
        source_name = path.name
    else:
        pos = source.tell() if hasattr(source, "tell") else None
        raw = source.read()
        if pos is not None and hasattr(source, "seek"):
            source.seek(pos)
        if isinstance(raw, bytes):
            raw_bytes = raw
            text = raw.decode("utf-8-sig", errors="replace")
        else:
            text = str(raw)
            raw_bytes = text.encode("utf-8")
        source_name = getattr(source, "name", None)
    return text.splitlines(), text, _compute_sha256_bytes(raw_bytes), source_name


def _detect_delimiter(sample_line: str) -> str:
    """Detect CSV delimiter among comma, semicolon, and tab."""
    if not sample_line:
        return ","
    counts = {sep: sample_line.count(sep) for sep in (",", ";", "\t")}
    best = max(counts, key=lambda k: counts[k])
    return best if counts[best] > 0 else ","


def _parse_header_cols(header_line: str, delimiter: str) -> list[str]:
    """Parse a CSV header line safely respecting quotes."""
    try:
        parsed = next(csv.reader([header_line], delimiter=delimiter))
    except StopIteration:
        return []
    return [col.strip().strip('"').strip("'") for col in parsed]


def detect_nasa_header_rows(lines: list[str]) -> int:
    """Return the number of metadata header lines to skip before the CSV column header."""
    for idx, line in enumerate(lines[:_MAX_HEADER_SCAN_LINES]):
        if _END_HEADER_MARKER in line.strip():
            return idx + 1
    return 0


def parse_nasa_header_metadata(
    header_lines: list[str],
    *,
    sha256: str | None = None,
    source_name: str | None = None,
) -> DatasetMetadata:
    """Extract location, elevation, date range, and SHA-256 from a NASA POWER header."""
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
        resolution="monthly",
        sha256=sha256,
        source_name=source_name,
        raw_header=list(header_lines),
    )


def parse_downloader_filename_metadata(
    filename: str | None,
    *,
    resolution: Literal["monthly", "daily", "hourly", "subdaily", "unknown"] = "hourly",
    sha256: str | None = None,
    warnings: list[str] | None = None,
) -> DatasetMetadata:
    """Parse ``NASA_{COMMUNITY}_{LAT}_{LON}_{START}_{END}.{ext}`` filename conventions."""
    lat = lon = None
    date_range = None
    source_name = Path(filename).name if filename else None
    if source_name:
        match = re.search(
            r"NASA_[A-Za-z]+_([-+]?\d+(?:\.\d+)?)_([-+]?\d+(?:\.\d+)?)_(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})",
            source_name,
        )
        if match:
            lat = float(match.group(1))
            lon = float(match.group(2))
            date_range = f"{match.group(3)} through {match.group(4)}"
    return DatasetMetadata(
        source_format="downloader_wide",
        latitude=lat,
        longitude=lon,
        date_range=date_range,
        resolution=resolution,
        sha256=sha256,
        source_name=source_name,
        warnings=list(warnings or []),
    )


def compute_expected_ann(df: pd.DataFrame) -> pd.Series:
    """Compute leap-year calendar-day-weighted annual value (max for extreme parameters).

    Matches NASA POWER's published ``ANN`` column convention:
    - Extreme parameters (e.g. ``WS50M_MAX``): annual maximum across available months.
    - All other parameters: calendar-day-weighted mean across available months, accounting
      for 29-day Februaries in leap years.
    """
    present_months = [col for col in MONTH_COLS if col in df.columns]
    if not present_months:
        return pd.Series(np.nan, index=df.index, dtype=float)

    month_nums = [MONTH_TO_NUM[m] for m in present_months]
    vals = df[present_months].to_numpy(dtype=float)
    is_extreme = (
        df["PARAMETER"].isin(EXTREME_PARAMETERS).to_numpy()
        if "PARAMETER" in df.columns
        else np.zeros(len(df), dtype=bool)
    )
    years = df["YEAR"].to_numpy(dtype=int)

    out = np.full(len(df), np.nan, dtype=float)
    for i in range(len(df)):
        row = vals[i]
        valid = np.isfinite(row)
        if not np.any(valid):
            continue
        if is_extreme[i]:
            out[i] = float(np.max(row[valid]))
        else:
            yr = int(years[i])
            days = np.array(
                [
                    29.0 if (mn == 2 and calendar.isleap(yr)) else float(DAYS_IN_MONTH_NON_LEAP[mn - 1])
                    for mn in month_nums
                ],
                dtype=float,
            )
            w = days[valid]
            out[i] = float(np.sum(row[valid] * w) / np.sum(w))
    return pd.Series(out, index=df.index, dtype=float)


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
        df["ANN"] = compute_expected_ann(df)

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

    Handles variable-length ``-BEGIN HEADER-`` / ``-END HEADER-`` blocks,
    quoted headers, comma/semicolon/tab delimiters, and ``-999`` sentinel values.
    """
    lines, text, digest, source_name = _read_text_and_digest(source)
    detected_skip = detect_nasa_header_rows(lines) if skiprows is None else skiprows
    header_line = lines[detected_skip] if detected_skip < len(lines) else ""
    delimiter = _detect_delimiter(header_line)
    metadata = parse_nasa_header_metadata(
        lines[:detected_skip],
        sha256=digest,
        source_name=source_name,
    )

    df = pd.read_csv(
        io.StringIO(text),
        skiprows=detected_skip,
        sep=delimiter,
        na_values=list(na_values),
    )
    df = _normalize_long_df(df)
    df.attrs["solar_wind_metadata"] = metadata
    logger.info(
        "Loaded NASA POWER monthly dataset (%d rows, %d columns, skipped %d header lines).",
        df.shape[0],
        df.shape[1],
        detected_skip,
    )
    if return_metadata:
        return df, metadata
    return df


def fetch_nasa_power_monthly(
    city: str,
    latitude: float,
    longitude: float,
    start_year: int = 1981,
    end_year: int | None = None,
    parameters: tuple[str, ...] = tuple(DEFAULT_PARAMETERS),
    timeout: float = 60.0,
) -> tuple[pd.DataFrame, DatasetMetadata]:
    """Fetch monthly NASA POWER data for a point and return the canonical long schema."""
    city = str(city).strip()
    if not city:
        raise ValueError("City name cannot be empty.")

    try:
        latitude = float(latitude)
        longitude = float(longitude)
    except (TypeError, ValueError) as exc:
        raise ValueError("Latitude and longitude must be numeric.") from exc
    if not np.isfinite(latitude) or not -90.0 <= latitude <= 90.0:
        raise ValueError("Latitude must be between -90 and 90 degrees.")
    if not np.isfinite(longitude) or not -180.0 <= longitude <= 180.0:
        raise ValueError("Longitude must be between -180 and 180 degrees.")

    try:
        start_year = int(start_year)
        end_year = date.today().year - 1 if end_year is None else int(end_year)
    except (TypeError, ValueError) as exc:
        raise ValueError("Start and end years must be whole numbers.") from exc
    if start_year < 1981 or end_year < start_year or end_year > date.today().year:
        raise ValueError(
            f"Choose a year range from 1981 through {date.today().year}, with end year "
            "not earlier than start year."
        )

    requested_parameters = tuple(
        dict.fromkeys(str(parameter).strip().upper() for parameter in parameters)
    )
    if not requested_parameters or len(requested_parameters) > 20:
        raise ValueError("Choose between 1 and 20 NASA POWER parameters.")
    if any(not re.fullmatch(r"[A-Z][A-Z0-9_]*", parameter) for parameter in requested_parameters):
        raise ValueError("NASA POWER parameter names must use letters, numbers, and underscores.")
    if not np.isfinite(timeout) or timeout <= 0:
        raise ValueError("Timeout must be a positive number of seconds.")

    query = urlencode(
        {
            "parameters": ",".join(requested_parameters),
            "community": "RE",
            "longitude": longitude,
            "latitude": latitude,
            "start": start_year,
            "end": end_year,
            "format": "JSON",
        }
    )
    request_url = f"https://power.larc.nasa.gov/api/temporal/monthly/point?{query}"
    request = Request(
        request_url,
        headers={"User-Agent": "solar-wind-climate-analysis/2.0"},
    )

    try:
        with urlopen(request, timeout=timeout) as response:
            raw_response = response.read()
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"NASA POWER returned HTTP {exc.code}: {detail or exc.reason}"
        ) from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Could not reach NASA POWER: {exc}") from exc

    try:
        payload = json.loads(raw_response)
    except (TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError("NASA POWER returned a response that was not valid JSON.") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("NASA POWER returned an unexpected response structure.")

    properties = payload.get("properties")
    parameter_data = properties.get("parameter") if isinstance(properties, dict) else None
    if not isinstance(parameter_data, dict) or not parameter_data:
        messages = payload.get("messages") or []
        detail = (
            "; ".join(str(message) for message in messages)
            if isinstance(messages, list)
            else str(messages)
        )
        suffix = f" Details: {detail}" if detail else ""
        raise RuntimeError(f"NASA POWER returned no monthly parameter data.{suffix}")

    records: dict[tuple[str, int], dict[str, object]] = {}
    for parameter in requested_parameters:
        values = parameter_data.get(parameter)
        if not isinstance(values, dict):
            raise RuntimeError(f"NASA POWER did not return requested parameter {parameter}.")
        for period, value in values.items():
            period_text = str(period)
            if len(period_text) != 6 or not period_text.isdigit():
                continue
            year = int(period_text[:4])
            month = int(period_text[4:])
            if not start_year <= year <= end_year or not 1 <= month <= 12:
                continue
            row = records.setdefault(
                (parameter, year),
                {"PARAMETER": parameter, "YEAR": year},
            )
            row[MONTH_COLS[month - 1]] = value

    if not records:
        raise RuntimeError("NASA POWER returned no monthly observations for that period.")
    frame = pd.DataFrame(records.values())
    for month in MONTH_COLS:
        if month not in frame.columns:
            frame[month] = np.nan
    frame = _normalize_long_df(frame[["PARAMETER", "YEAR", *MONTH_COLS]])

    messages = payload.get("messages") or []
    warnings = (
        [str(message) for message in messages if str(message).strip()]
        if isinstance(messages, list)
        else [str(messages)]
    )
    header = payload.get("header") if isinstance(payload.get("header"), dict) else {}
    geometry = payload.get("geometry") if isinstance(payload.get("geometry"), dict) else {}
    coordinates = geometry.get("coordinates")
    coordinates = coordinates if isinstance(coordinates, list) else []

    def as_optional_float(value: object) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if np.isfinite(number) else None

    actual_latitude = as_optional_float(header.get("latitude"))
    if actual_latitude is None:
        actual_latitude = as_optional_float(header.get("lat"))
    if actual_latitude is None and len(coordinates) >= 2:
        actual_latitude = as_optional_float(coordinates[1])

    actual_longitude = as_optional_float(header.get("longitude"))
    if actual_longitude is None:
        actual_longitude = as_optional_float(header.get("lon"))
    if actual_longitude is None and len(coordinates) >= 1:
        actual_longitude = as_optional_float(coordinates[0])

    elevation_m = as_optional_float(header.get("elevation"))
    if elevation_m is None and len(coordinates) >= 3:
        elevation_m = as_optional_float(coordinates[2])

    years = frame["YEAR"]
    metadata = DatasetMetadata(
        source_format="nasa_power_api",
        city=city,
        latitude=latitude if actual_latitude is None else actual_latitude,
        longitude=longitude if actual_longitude is None else actual_longitude,
        elevation_m=elevation_m,
        date_range=f"{int(years.min())}-{int(years.max())}",
        resolution="monthly",
        sha256=_compute_sha256_bytes(raw_response),
        source_name="NASA POWER monthly point API",
        raw_header=[request_url],
        warnings=warnings,
    )
    frame.attrs["solar_wind_metadata"] = metadata
    logger.info(
        "Fetched NASA POWER monthly data for %s (%d years, %d parameters).",
        city,
        len(years.unique()),
        len(requested_parameters),
    )
    return frame, metadata


def _infer_irradiance_is_wm2(
    wide_df: pd.DataFrame,
    irradiance_unit: Literal["auto", "W/m2", "kW-hr/m2/day"],
) -> bool:
    """Decide whether irradiance columns in a wide DataFrame are in W/m²."""
    if irradiance_unit == "W/m2":
        return True
    if irradiance_unit == "kW-hr/m2/day":
        return False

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


def _infer_resolution(index: pd.DatetimeIndex) -> Literal["monthly", "daily", "hourly", "subdaily", "unknown"]:
    if len(index) < 2:
        return "unknown"
    median_delta = index.to_series().diff().dropna().median()
    if pd.isna(median_delta):
        return "unknown"
    if median_delta <= pd.Timedelta(minutes=90):
        return "hourly"
    if median_delta < pd.Timedelta(hours=23):
        return "subdaily"
    if median_delta <= pd.Timedelta(days=2):
        return "daily"
    if median_delta <= pd.Timedelta(days=35):
        return "monthly"
    return "unknown"


def _prepare_wide_downloader_df(
    wide_df: pd.DataFrame,
    *,
    irradiance_unit: Literal["auto", "W/m2", "kW-hr/m2/day"] = "auto",
    na_values: tuple[float, ...] = NASA_MISSING_VALUES,
) -> tuple[pd.DataFrame, list[str], Literal["monthly", "daily", "hourly", "subdaily", "unknown"], list[str]]:
    """Validate, deduplicate, timezone-normalize, and unit-harmonize a wide DataFrame."""
    df = wide_df.copy()
    warnings_list: list[str] = []

    if not isinstance(df.index, pd.DatetimeIndex):
        dt_col = next((c for c in _DATETIME_COL_CANDIDATES if c in df.columns), None)
        if dt_col is None:
            raise ValueError(
                "Expected a DatetimeIndex or a timestamp column such as "
                f"{_DATETIME_COL_CANDIDATES}. Found columns: {list(df.columns)}"
            )
        df[dt_col] = pd.to_datetime(df[dt_col], errors="coerce", utc=True)
        bad_dt = int(df[dt_col].isna().sum())
        if bad_dt > 0:
            warnings_list.append(f"Dropped {bad_dt} row(s) with unparseable timestamps.")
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

    # Deduplicate timestamps by averaging (prevents double-counting in monthly/annual stats).
    dup_count = int(df.index.duplicated().sum())
    if dup_count > 0:
        warnings_list.append(f"Deduplicated {dup_count} duplicate timestamp(s) by mean aggregation.")
        df = df.groupby(level=0).mean().sort_index()

    resolution = _infer_resolution(df.index)
    is_wm2 = _infer_irradiance_is_wm2(df, irradiance_unit=irradiance_unit)

    if is_wm2:
        for col in numeric_cols:
            if col in IRRADIANCE_PARAMS:
                # Convert mean W/m² -> kW-hr/m²/day.
                df[col] = df[col] * (24.0 / 1000.0)
                # Guard against silent diurnal bias when sub-daily missingness is uneven.
                if resolution in ("hourly", "subdaily"):
                    miss_frac = float(df[col].isna().mean())
                    if miss_frac > 0.05:
                        warnings_list.append(
                            f"{col}: {miss_frac * 100:.1f}% missing sub-daily observations; "
                            "monthly mean W/m²×24/1000 may suffer day/night sampling bias."
                        )

    # NASA POWER hourly PRECTOTCORR is a rate (mm/hr); convert to mm/day.
    if resolution in ("hourly", "subdaily") and "PRECTOTCORR" in df.columns:
        df["PRECTOTCORR"] = df["PRECTOTCORR"] * 24.0

    return df, numeric_cols, resolution, warnings_list


def _compute_monthly_completeness(
    wide_df: pd.DataFrame,
    resolution: Literal["monthly", "daily", "hourly", "subdaily", "unknown"],
) -> pd.DataFrame:
    """Compute observed vs expected record fraction per (YEAR, MONTH, PARAMETER)."""
    records: list[dict[str, object]] = []
    if wide_df.empty:
        return pd.DataFrame(columns=["PARAMETER", "YEAR", "MONTH", "observed", "expected", "completeness"])

    years = wide_df.index.year
    months = wide_df.index.month
    for param in wide_df.columns:
        counts = wide_df[param].groupby([years, months]).count()
        for (yr, mo), obs in counts.items():
            days = calendar.monthrange(int(yr), int(mo))[1]
            if resolution == "hourly":
                expected = days * 24
            elif resolution == "daily":
                expected = days
            elif resolution == "monthly":
                expected = 1
            else:
                expected = int(obs)
            comp = float(obs) / float(expected) if expected > 0 else np.nan
            records.append(
                {
                    "PARAMETER": param,
                    "YEAR": int(yr),
                    "MONTH": int(mo),
                    "observed": int(obs),
                    "expected": int(expected),
                    "completeness": round(min(comp, 1.0), 4),
                }
            )
    return pd.DataFrame(records)


def _aggregate_wide_to_long(
    df: pd.DataFrame,
    numeric_cols: list[str],
    *,
    derive_ws50m_max: bool = True,
) -> pd.DataFrame:
    """Aggregate clean, unit-harmonized wide time-series DataFrame into long monthly schema."""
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


def from_downloader_dataframe(
    wide_df: pd.DataFrame,
    irradiance_unit: Literal["auto", "W/m2", "kW-hr/m2/day"] = "auto",
    derive_ws50m_max: bool = True,
    na_values: tuple[float, ...] = NASA_MISSING_VALUES,
    min_month_completeness: float = 0.0,
) -> pd.DataFrame:
    """Convert a wide ``DatetimeIndex`` DataFrame from the external Downloader repo.

    Accepts hourly, daily, or monthly DataFrames indexed by UTC timestamps (or having a
    ``DateTime_UTC`` column), deduplicates timestamps, converts ``-999`` sentinels to
    ``NaN``, harmonizes hourly irradiance (W/m²) to kW-hr/m²/day, and aggregates into
    the canonical monthly/annual schema (``PARAMETER, YEAR, JAN..DEC, ANN``).

    If ``min_month_completeness > 0`` (e.g. ``0.8``), month cells whose observed
    record fraction falls below that threshold are masked to ``NaN`` so partial
    months cannot bias climatology or forecasting.
    """
    df, numeric_cols, resolution, warnings_list = _prepare_wide_downloader_df(
        wide_df,
        irradiance_unit=irradiance_unit,
        na_values=na_values,
    )
    long_df = _aggregate_wide_to_long(df, numeric_cols, derive_ws50m_max=derive_ws50m_max)
    completeness = _compute_monthly_completeness(df, resolution)

    if min_month_completeness > 0.0 and not completeness.empty:
        num_to_month = {v: k for k, v in MONTH_TO_NUM.items()}
        incomplete = completeness[completeness["completeness"] < min_month_completeness]
        for _, r in incomplete.iterrows():
            mask = (long_df["PARAMETER"] == r["PARAMETER"]) & (long_df["YEAR"] == int(r["YEAR"]))
            col = num_to_month[int(r["MONTH"])]
            long_df.loc[mask, col] = np.nan
        if not incomplete.empty:
            long_df["ANN"] = compute_expected_ann(long_df)
            warnings_list.append(
                f"Masked {len(incomplete)} partial month cell(s) with completeness < {min_month_completeness:.0%}."
            )

    metadata = DatasetMetadata(
        source_format="downloader_wide",
        resolution=resolution,
        date_range=(
            f"{df.index.min().strftime('%Y-%m-%d')} through {df.index.max().strftime('%Y-%m-%d')}"
            if not df.empty
            else None
        ),
        warnings=warnings_list,
    )
    long_df.attrs["solar_wind_metadata"] = metadata
    long_df.attrs["solar_wind_completeness_summary"] = {
        "rows": int(len(completeness)),
        "min_completeness": float(completeness["completeness"].min()) if not completeness.empty else 1.0,
    }
    return long_df


def load_hourly_dataset(
    source: PathOrBuffer,
    filename: str | None = None,
    irradiance_unit: Literal["auto", "W/m2", "kW-hr/m2/day"] = "auto",
    derive_ws50m_max: bool = True,
    min_month_completeness: float = 0.0,
) -> HourlyDataset:
    """Load a Downloader CSV/XLSX while preserving full sub-daily/hourly observations."""
    name = filename or (str(source) if isinstance(source, (str, Path)) else "")
    suffix = Path(name).suffix.lower()
    sha256: str | None = None

    if suffix in (".xlsx", ".xls"):
        if isinstance(source, (str, Path)):
            sha256 = _compute_sha256_bytes(Path(source).read_bytes())
        wide_df = pd.read_excel(source)
    else:
        _, text, sha256, source_name = _read_text_and_digest(source)
        name = name or (source_name or "")
        wide_df = pd.read_csv(io.StringIO(text), na_values=list(NASA_MISSING_VALUES))

    clean_wide, numeric_cols, resolution, warnings_list = _prepare_wide_downloader_df(
        wide_df, irradiance_unit=irradiance_unit
    )
    monthly_df = _aggregate_wide_to_long(
        clean_wide, numeric_cols, derive_ws50m_max=derive_ws50m_max
    )
    completeness = _compute_monthly_completeness(clean_wide, resolution)

    if min_month_completeness > 0.0 and not completeness.empty:
        num_to_month = {v: k for k, v in MONTH_TO_NUM.items()}
        incomplete = completeness[completeness["completeness"] < min_month_completeness]
        for _, r in incomplete.iterrows():
            mask = (monthly_df["PARAMETER"] == r["PARAMETER"]) & (monthly_df["YEAR"] == int(r["YEAR"]))
            monthly_df.loc[mask, num_to_month[int(r["MONTH"])]] = np.nan
        if not incomplete.empty:
            monthly_df["ANN"] = compute_expected_ann(monthly_df)

    metadata = parse_downloader_filename_metadata(
        name,
        resolution=resolution,
        sha256=sha256,
        warnings=warnings_list,
    )
    monthly_df.attrs["solar_wind_metadata"] = metadata
    monthly_df.attrs["solar_wind_completeness_summary"] = {
        "rows": int(len(completeness)),
        "min_completeness": float(completeness["completeness"].min()) if not completeness.empty else 1.0,
    }
    clean_wide.attrs["solar_wind_metadata"] = metadata
    return HourlyDataset(
        hourly_df=clean_wide,
        monthly_df=monthly_df,
        metadata=metadata,
        completeness=completeness,
    )


def load_downloader_export(
    source: PathOrBuffer,
    filename: str | None = None,
    irradiance_unit: Literal["auto", "W/m2", "kW-hr/m2/day"] = "auto",
    derive_ws50m_max: bool = True,
    return_metadata: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, DatasetMetadata]:
    """Load a CSV or Excel (``.xlsx``) export created by the external NASA POWER Downloader."""
    bundle = load_hourly_dataset(
        source,
        filename=filename,
        irradiance_unit=irradiance_unit,
        derive_ws50m_max=derive_ws50m_max,
    )
    if return_metadata:
        return bundle.monthly_df, bundle.metadata
    return bundle.monthly_df


def load_dataset(
    source: PathOrBuffer,
    skiprows: int | None = None,
    filename: str | None = None,
    irradiance_unit: Literal["auto", "W/m2", "kW-hr/m2/day"] = "auto",
    return_metadata: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, DatasetMetadata]:
    """Auto-detect and load either a NASA POWER monthly CSV or a Downloader CSV/XLSX export."""
    name = filename or (str(source) if isinstance(source, (str, Path)) else "")
    suffix = Path(name).suffix.lower()

    if suffix in (".xlsx", ".xls"):
        return load_downloader_export(
            source,
            filename=name,
            irradiance_unit=irradiance_unit,
            return_metadata=return_metadata,
        )

    lines, text, digest, source_name = _read_text_and_digest(source)
    effective_name = name or source_name
    detected_skip = detect_nasa_header_rows(lines) if skiprows is None else skiprows

    header_line = lines[detected_skip] if detected_skip < len(lines) else ""
    delimiter = _detect_delimiter(header_line)
    header_cols = _parse_header_cols(header_line, delimiter)

    if "PARAMETER" in header_cols and "YEAR" in header_cols:
        metadata = parse_nasa_header_metadata(
            lines[:detected_skip],
            sha256=digest,
            source_name=effective_name,
        )
        df = pd.read_csv(
            io.StringIO(text),
            skiprows=detected_skip,
            sep=delimiter,
            na_values=list(NASA_MISSING_VALUES),
        )
        df = _normalize_long_df(df)
        df.attrs["solar_wind_metadata"] = metadata
        if return_metadata:
            return df, metadata
        return df

    if any(col in _DATETIME_COL_CANDIDATES for col in header_cols):
        return load_downloader_export(
            io.StringIO(text),
            filename=effective_name,
            irradiance_unit=irradiance_unit,
            return_metadata=return_metadata,
        )

    # Fall back to NASA monthly loader so validation produces a clear error message.
    return load_nasa_power_monthly_csv(
        io.StringIO(text),
        skiprows=detected_skip,
        return_metadata=return_metadata,
    )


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
    """Option B integration bridge for an external NASA POWER downloader package."""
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
        df = from_downloader_dataframe(wide_df)
        meta = DatasetMetadata(
            source_format="downloader_wide",
            latitude=latitude,
            longitude=longitude,
            date_range=f"{start_date} through {end_date}",
            resolution=get_metadata(df).resolution if get_metadata(df) else "hourly",
        )
        df.attrs["solar_wind_metadata"] = meta
        return df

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
    """Convert canonical long data (``PARAMETER, YEAR, JAN..DEC``) to a wide monthly DataFrame."""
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
