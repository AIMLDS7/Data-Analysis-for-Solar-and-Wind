"""Shared constants for NASA POWER solar and wind climate analysis."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

MONTH_COLS: list[str] = [
    "JAN",
    "FEB",
    "MAR",
    "APR",
    "MAY",
    "JUN",
    "JUL",
    "AUG",
    "SEP",
    "OCT",
    "NOV",
    "DEC",
]

MONTH_TO_NUM: dict[str, int] = {month: idx for idx, month in enumerate(MONTH_COLS, start=1)}

REQUIRED_LONG_COLS: tuple[str, ...] = ("PARAMETER", "YEAR", *MONTH_COLS, "ANN")

DEFAULT_PARAMETERS: list[str] = [
    "T2M",
    "WS50M",
    "WS50M_MAX",
    "ALLSKY_SFC_SW_DWN",
]

# Parameters representing physical maxima where tail events are the signal of interest.
EXTREME_PARAMETERS: frozenset[str] = frozenset({"WS50M_MAX"})

# Solar irradiance parameters reported in W/m² by NASA POWER's hourly API
# and in kW-hr/m²/day by NASA POWER's monthly/annual API.
IRRADIANCE_PARAMS: frozenset[str] = frozenset(
    {
        "ALLSKY_SFC_SW_DWN",
        "CLRSKY_SFC_SW_DWN",
        "ALLSKY_SFC_SW_DNI",
        "ALLSKY_SFC_SW_DIFF",
    }
)

NASA_MISSING_VALUES: tuple[float, ...] = (-999, -999.0)

PARAM_LABELS: dict[str, str] = {
    "T2M": "Temperature at 2 Meters (°C)",
    "T2MDEW": "Dew/Frost Point at 2 Meters (°C)",
    "T2MWET": "Wet Bulb Temperature at 2 Meters (°C)",
    "WS10M": "Wind Speed at 10 Meters (m/s)",
    "WS50M": "Wind Speed at 50 Meters (m/s)",
    "WS50M_MAX": "Maximum Wind Speed at 50 Meters (m/s)",
    "WD10M": "Wind Direction at 10 Meters (°)",
    "WD50M": "Wind Direction at 50 Meters (°)",
    "ALLSKY_SFC_SW_DWN": "Solar Irradiance (kW-hr/m²/day)",
    "CLRSKY_SFC_SW_DWN": "Clear-Sky Solar Irradiance (kW-hr/m²/day)",
    "ALLSKY_SFC_SW_DNI": "Direct Normal Irradiance (kW-hr/m²/day)",
    "ALLSKY_SFC_SW_DIFF": "Diffuse Horizontal Irradiance (kW-hr/m²/day)",
    "RH2M": "Relative Humidity at 2 Meters (%)",
    "QV2M": "Specific Humidity at 2 Meters (g/kg)",
    "PS": "Surface Pressure (kPa)",
    "PRECTOTCORR": "Precipitation (mm/day)",
}

PARAM_UNITS: dict[str, str] = {
    "T2M": "°C",
    "T2MDEW": "°C",
    "T2MWET": "°C",
    "WS10M": "m/s",
    "WS50M": "m/s",
    "WS50M_MAX": "m/s",
    "WD10M": "°",
    "WD50M": "°",
    "ALLSKY_SFC_SW_DWN": "kW-hr/m²/day",
    "CLRSKY_SFC_SW_DWN": "kW-hr/m²/day",
    "ALLSKY_SFC_SW_DNI": "kW-hr/m²/day",
    "ALLSKY_SFC_SW_DIFF": "kW-hr/m²/day",
    "RH2M": "%",
    "QV2M": "g/kg",
    "PS": "kPa",
    "PRECTOTCORR": "mm/day",
}

DEFAULT_ARIMA_ORDER: tuple[int, int, int] = (2, 1, 0)
DEFAULT_SARIMA_ORDER: tuple[int, int, int] = (1, 1, 1)
DEFAULT_SARIMA_SEASONAL_ORDER: tuple[int, int, int, int] = (1, 1, 1, 12)
DEFAULT_FORECAST_YEARS: int = 10

SAMPLE_CITY_FILES: dict[str, Path] = {
    "Berlin, Germany": REPO_ROOT / "Berlin_Germany.csv",
    "Honolulu, USA": REPO_ROOT / "Honolulu_USA.csv",
}


def get_param_label(parameter: str) -> str:
    """Return a human-readable axis/chart label for a NASA POWER parameter."""
    return PARAM_LABELS.get(parameter, parameter)
