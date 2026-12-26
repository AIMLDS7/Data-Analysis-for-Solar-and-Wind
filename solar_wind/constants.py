"""Shared constants and physical parameters for NASA POWER solar and wind analysis."""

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
DAYS_IN_MONTH_NON_LEAP: tuple[int, ...] = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)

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

# Physical plausibility bounds for NASA POWER surface climate variables.
# Bounds are intentionally wide enough to never reject true Earth extremes.
PHYSICAL_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "T2M": (-90.0, 60.0),
    "T2MDEW": (-100.0, 45.0),
    "T2MWET": (-90.0, 45.0),
    "WS10M": (0.0, 90.0),
    "WS50M": (0.0, 100.0),
    "WS50M_MAX": (0.0, 120.0),
    "WD10M": (0.0, 360.0),
    "WD50M": (0.0, 360.0),
    "ALLSKY_SFC_SW_DWN": (0.0, 12.0),
    "CLRSKY_SFC_SW_DWN": (0.0, 13.5),
    "ALLSKY_SFC_SW_DNI": (0.0, 16.0),
    "ALLSKY_SFC_SW_DIFF": (0.0, 9.0),
    "RH2M": (0.0, 100.0),
    "QV2M": (0.0, 40.0),
    "PS": (30.0, 110.0),
    "PRECTOTCORR": (0.0, 500.0),
}

# Physical constants (SI units, ISA 1976 / FAO-56 / Duffie & Beckman)
STANDARD_AIR_DENSITY_KG_M3: float = 1.225
SEA_LEVEL_PRESSURE_PA: float = 101_325.0
SEA_LEVEL_TEMP_K: float = 288.15
TEMP_LAPSE_RATE_K_M: float = 0.0065
GAS_CONSTANT_DRY_AIR: float = 287.058  # J/(kg·K)
GRAVITY_M_S2: float = 9.80665
DRY_AIR_MOLAR_MASS: float = 0.0289644  # kg/mol
UNIVERSAL_GAS_CONSTANT: float = 8.3144598  # J/(mol·K)
SOLAR_CONSTANT_MJ_M2_MIN: float = 0.0820  # FAO-56 Eq. 21
SOLAR_CONSTANT_W_M2: float = 1361.0  # Kopp & Lean (2011)
MJ_PER_KWH: float = 3.6
KELVIN_OFFSET: float = 273.15

# WMO standard climate normal baseline period (1991-2020)
WMO_BASELINE_PERIOD: tuple[int, int] = (1991, 2020)

# Surface roughness lengths z0 (m) for logarithmic wind profile (European Wind Atlas / IEC)
ROUGHNESS_CLASSES: dict[str, float] = {
    "water_offshore": 0.0002,
    "open_grass_airport": 0.03,
    "agricultural_open": 0.055,
    "farmland_hedgerows": 0.10,
    "scattered_trees_villages": 0.25,
    "forest_suburban": 0.50,
    "dense_urban": 1.00,
}

# Reference city coordinates for bundled CSVs (fallback if header is stripped)
KNOWN_CITY_COORDS: dict[str, tuple[float, float, float]] = {
    "Berlin, Germany": (52.52, 13.405, 48.98),
    "Honolulu, USA": (21.3099, -157.8581, 78.06),
}

# Convenient NASA POWER point presets; values are latitude and longitude in degrees.
NASA_POWER_CITIES: dict[str, tuple[float, float]] = {
    "Berlin, Germany": (52.52, 13.405),
    "Honolulu, USA": (21.3099, -157.8581),
    "London, UK": (51.5072, -0.1276),
    "New York, USA": (40.7128, -74.0060),
    "Tokyo, Japan": (35.6762, 139.6503),
    "Delhi, India": (28.6139, 77.2090),
    "Mumbai, India": (19.0760, 72.8777),
    "Singapore": (1.3521, 103.8198),
    "Sydney, Australia": (-33.8688, 151.2093),
    "Nairobi, Kenya": (-1.2921, 36.8219),
    "Reykjavik, Iceland": (64.1466, -21.9426),
    "Cape Town, South Africa": (-33.9249, 18.4241),
    "Sao Paulo, Brazil": (-23.5505, -46.6333),
}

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


def get_param_unit(parameter: str) -> str:
    """Return the physical unit string for a NASA POWER parameter."""
    return PARAM_UNITS.get(parameter, "")
