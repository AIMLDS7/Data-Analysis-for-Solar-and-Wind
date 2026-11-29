"""Tests for NASA POWER and external Downloader ingestion and schema adapters."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from solar_wind.cleaning import clean_dataset
from solar_wind.constants import REPO_ROOT
from solar_wind.io import (
    detect_nasa_header_rows,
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
