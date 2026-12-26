"""Tests for NASA POWER and external Downloader ingestion and schema adapters."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd
import pytest

from solar_wind.cleaning import clean_dataset
from solar_wind.constants import REPO_ROOT
from solar_wind.io import (
    detect_nasa_header_rows,
    fetch_nasa_power_monthly,
    from_downloader_dataframe,
    load_dataset,
    load_downloader_export,
    load_from_external_downloader,
    load_nasa_power_monthly_csv,
    to_annual_wide,
    to_monthly_wide,
)


def test_load_nasa_power_monthly_csv_berlin_and_metadata() -> None:
    df, meta = load_nasa_power_monthly_csv(
        REPO_ROOT / "Berlin_Germany.csv", return_metadata=True
    )
    assert len(df) == 168  # 4 parameters x 42 years (1981-2022)
    assert set(df["PARAMETER"].unique()) == {"T2M", "WS50M", "WS50M_MAX", "ALLSKY_SFC_SW_DWN"}
    assert df["YEAR"].min() == 1981
    assert df["YEAR"].max() == 2022
    assert meta.source_format == "nasa_monthly_csv"
    assert meta.latitude == pytest.approx(52.52)
    assert meta.longitude == pytest.approx(13.405)
    assert meta.elevation_m == pytest.approx(48.98)
    assert meta.date_range == "01/01/1981 through 12/31/2022"


def test_dynamic_header_detection_and_minus999_sentinel() -> None:
    raw = """-BEGIN HEADER-
NASA/POWER Custom Export
Extra metadata line 1
Extra metadata line 2
Extra metadata line 3
-END HEADER-
PARAMETER,YEAR,JAN,FEB,MAR,APR,MAY,JUN,JUL,AUG,SEP,OCT,NOV,DEC,ANN
T2M,2020,-999,2.5,5.0,10.0,14.0,18.0,20.0,19.0,15.0,10.0,5.0,1.0,10.8
WS50M,2020,7.0,6.5,6.0,5.5,5.0,4.5,4.8,5.1,5.6,6.2,6.8,-999.0,5.7
"""
    assert detect_nasa_header_rows(raw.splitlines()) == 6
    df = load_nasa_power_monthly_csv(io.StringIO(raw))
    assert len(df) == 2
    assert pd.isna(df.loc[df["PARAMETER"] == "T2M", "JAN"].iloc[0])
    assert pd.isna(df.loc[df["PARAMETER"] == "WS50M", "DEC"].iloc[0])


def test_headerless_csv_loads_without_manual_skiprows() -> None:
    raw = (
        "PARAMETER,YEAR,JAN,FEB,MAR,APR,MAY,JUN,JUL,AUG,SEP,OCT,NOV,DEC,ANN\n"
        "T2M,2021,1,2,3,4,5,6,7,8,9,10,11,12,6.5\n"
    )
    df = load_dataset(io.StringIO(raw))
    assert len(df) == 1
    assert df.loc[0, "ANN"] == pytest.approx(6.5)


def test_from_downloader_dataframe_hourly_wm2_conversion_and_ws50m_max() -> None:
    # Two days of hourly data in Jan 2025 with constant 250 W/m² (= 6.0 kW-hr/m²/day)
    idx = pd.date_range("2025-01-01 00:00:00", periods=48, freq="h", tz="UTC")
    wide = pd.DataFrame(
        {
            "ALLSKY_SFC_SW_DWN": [250.0] * 47 + [-999.0],
            "T2M": [5.0] * 48,
            "WS50M": [6.0] * 47 + [14.5],
        },
        index=idx,
    )

    long_df = from_downloader_dataframe(wide)
    assert set(long_df["PARAMETER"]) == {"ALLSKY_SFC_SW_DWN", "T2M", "WS50M", "WS50M_MAX"}

    ghi_jan = long_df.loc[long_df["PARAMETER"] == "ALLSKY_SFC_SW_DWN", "JAN"].iloc[0]
    assert ghi_jan == pytest.approx(6.0, abs=1e-3)

    ws_max_jan = long_df.loc[long_df["PARAMETER"] == "WS50M_MAX", "JAN"].iloc[0]
    assert ws_max_jan == pytest.approx(14.5)

    # Partial-year Downloader output must survive clean_dataset() intact!
    buf = io.StringIO()
    wide_with_col = wide.reset_index().rename(columns={"index": "DateTime_UTC"})
    wide_with_col.to_csv(buf, index=False)
    buf.seek(0)
    cleaned = clean_dataset(buf, filename="NASA_RE_48.2082_16.3738_2025-01-01_2025-01-02.csv")
    assert len(cleaned) == 4
    assert cleaned.loc[cleaned["PARAMETER"] == "T2M", "JAN"].iloc[0] == pytest.approx(5.0)


def test_load_downloader_export_xlsx(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "NASA_RE_48.2082_16.3738_2025-06-01_2025-06-02.xlsx"
    wide = pd.DataFrame(
        {
            "DateTime_UTC": pd.date_range("2025-06-01 00:00:00", periods=24, freq="h"),
            "T2M": np.linspace(15.0, 25.0, 24),
            "ALLSKY_SFC_SW_DWN": [200.0] * 24,
        }
    )
    wide.to_excel(xlsx_path, index=False)

    df = load_dataset(xlsx_path)
    df_direct = load_downloader_export(xlsx_path)
    assert set(df["PARAMETER"]) == {"T2M", "ALLSKY_SFC_SW_DWN"}
    assert df.loc[df["PARAMETER"] == "ALLSKY_SFC_SW_DWN", "JUN"].iloc[0] == pytest.approx(4.8)
    pd.testing.assert_frame_equal(df, df_direct)


def test_load_from_external_downloader_with_fetcher_and_missing_pkg() -> None:
    def fake_fetcher(**kwargs: object) -> pd.DataFrame:
        idx = pd.date_range("2024-07-01", periods=24, freq="h", tz="UTC")
        return pd.DataFrame({"T2M": [22.0] * 24, "WS50M": [5.5] * 24}, index=idx)

    df = load_from_external_downloader(
        latitude=48.2082,
        longitude=16.3738,
        start_date="2024-07-01",
        end_date="2024-07-01",
        fetcher=fake_fetcher,
    )
    assert set(df["PARAMETER"]) == {"T2M", "WS50M", "WS50M_MAX"}

    with pytest.raises(ImportError, match="nasa_power_downloader"):
        load_from_external_downloader(
            latitude=48.2082,
            longitude=16.3738,
            start_date="2024-07-01",
            end_date="2024-07-01",
        )


def test_wide_reshapers_produce_regular_monthly_and_annual_frames() -> None:
    df = clean_dataset(REPO_ROOT / "Berlin_Germany.csv")
    monthly = to_monthly_wide(df)
    annual = to_annual_wide(df)

    assert isinstance(monthly.index, pd.DatetimeIndex)
    assert monthly.index.freqstr == "MS"
    assert len(monthly) == 42 * 12  # 1981-01 to 2022-12
    assert monthly["ALLSKY_SFC_SW_DWN"].dropna().index.min() == pd.Timestamp("1984-01-01")
    assert len(annual) == 42
    assert list(annual.index[:3]) == [1981, 1982, 1983]

def test_fetch_nasa_power_monthly_builds_canonical_schema_and_metadata() -> None:
    months = range(1, 13)
    t2m_values = {f"2021{month:02d}": float(month) for month in months}
    ws_max_values = {f"2021{month:02d}": float(month + 2) for month in months}
    payload = {
        "header": {"latitude": 52.52, "longitude": 13.405, "elevation": 48.98},
        "geometry": {"coordinates": [13.405, 52.52, 48.98]},
        "messages": [],
        "properties": {
            "parameter": {
                "T2M": t2m_values,
                "WS50M_MAX": ws_max_values,
            }
        },
    }

    with patch(
        "solar_wind.io.urlopen",
        return_value=io.BytesIO(json.dumps(payload).encode("utf-8")),
    ) as mocked_urlopen:
        df, metadata = fetch_nasa_power_monthly(
            "Berlin, Germany",
            52.52,
            13.405,
            start_year=2021,
            end_year=2021,
            parameters=("T2M", "WS50M_MAX"),
        )

    request = mocked_urlopen.call_args.args[0]
    query = parse_qs(urlsplit(request.full_url).query)
    assert query["community"] == ["RE"]
    assert query["parameters"] == ["T2M,WS50M_MAX"]
    assert query["start"] == ["2021"]
    assert query["end"] == ["2021"]

    t2m = df.loc[df["PARAMETER"] == "T2M"].iloc[0]
    month_days = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
    expected_ann = sum(value * days for value, days in zip(range(1, 13), month_days, strict=True)) / 365
    assert t2m["JAN"] == pytest.approx(1.0)
    assert t2m["ANN"] == pytest.approx(expected_ann)
    ws_max = df.loc[df["PARAMETER"] == "WS50M_MAX"].iloc[0]
    assert ws_max["ANN"] == pytest.approx(14.0)

    assert metadata.source_format == "nasa_power_api"
    assert metadata.city == "Berlin, Germany"
    assert metadata.latitude == pytest.approx(52.52)
    assert metadata.longitude == pytest.approx(13.405)
    assert metadata.elevation_m == pytest.approx(48.98)
    assert metadata.date_range == "2021-2021"
    assert metadata.sha256 is not None and len(metadata.sha256) == 64


def test_fetch_nasa_power_monthly_validates_coordinates_before_request() -> None:
    with pytest.raises(ValueError, match="Latitude"):
        fetch_nasa_power_monthly(
            "Bad location",
            95.0,
            0.0,
            start_year=2021,
            end_year=2021,
        )

