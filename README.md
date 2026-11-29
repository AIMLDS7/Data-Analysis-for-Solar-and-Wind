<div align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0a1628,50:1a3a5c,100:0d2137&height=200&section=header&text=%F0%9F%8C%9E%20Solar%20and%20Wind%20Analysis&fontSize=38&fontColor=ffffff&fontAlignY=38&desc=NASA%20POWER%20Climate%20Data%20%7C%20ARIMA%20%26%20Monthly%20SARIMA%20%7C%20CLI%20%26%20Streamlit%20Dashboard&descAlignY=60&descSize=16" width="100%"/>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![statsmodels](https://img.shields.io/badge/statsmodels-ARIMA%2FSARIMA-4C72B0?style=flat-square)](https://www.statsmodels.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![NASA POWER](https://img.shields.io/badge/Data-NASA%20POWER-FC3D21?style=flat-square&logo=nasa&logoColor=white)](https://power.larc.nasa.gov/)
[![License](https://img.shields.io/badge/License-MIT-22C55E?style=flat-square)](LICENSE)

> **Multi-decade solar and wind climatology, city benchmarking, and time-series forecasting.**
> Analyses NASA POWER monthly & annual reanalysis data (1981–2022) across temperature, wind speed,
> peak wind speed, and solar irradiance — with a reusable Python package (`solar_wind`), CLI,
> interactive Streamlit dashboard, automated tests, and native schema support for
> [`NASA_POWER_Hourly_Climate_Data_Downloader_Global`](https://github.com/AIMLDS7/NASA_POWER_Hourly_Climate_Data_Downloader_Global).
</div>

---

## Overview

This repository provides an end-to-end analytical toolkit for evaluating solar and wind climate resources using **[NASA POWER](https://power.larc.nasa.gov/)** (CERES / MERRA-2) reanalysis data. Two contrasting baseline cities are bundled for offline benchmarking:

- **Berlin, Germany** (`52.52°N, 13.41°E`, Cfb mid-latitude climate) — pronounced seasonal swings in solar irradiance and temperature, higher peak wind gusts.
- **Honolulu, Hawaii, USA** (`21.31°N, 157.86°W`, tropical Pacific climate) — ~2× higher solar irradiance and higher mean 50 m trade-wind speeds with narrow temperature variability.

You can analyse the bundled cities out of the box or feed in **any city worldwide** via raw NASA POWER monthly CSVs or CSV/Excel exports from the separate `NASA_POWER_Hourly_Climate_Data_Downloader_Global` repo.

---

## Data Source & Coverage

All bundled datasets come from NASA POWER (`CERES/MERRA2 Native Resolution Monthly and Annual`, 0.5° × 0.625° grid):

| Parameter | Description | Unit | Bundled Coverage |
|---|---|---|---|
| `T2M` | Air Temperature at 2 Meters | °C | 1981–2022 (42 years) |
| `WS50M` | Wind Speed at 50 Meters | m/s | 1981–2022 (42 years) |
| `WS50M_MAX` | Maximum Wind Speed at 50 Meters | m/s | 1981–2022 (42 years) |
| `ALLSKY_SFC_SW_DWN` | All-Sky Surface Shortwave Downward Irradiance | kW-hr/m²/day | 1984–2022 (39 years; 1981–1983 blank in CERES) |

**Ingestion & Quality Control highlights:**
- Dynamically detects NASA POWER's `-END HEADER-` marker regardless of parameter count.
- Converts NASA POWER `-999` missing-value sentinels to `NaN`.
- Computes Z-score outlier flags **grouped per parameter** (never pooling incompatible physical units) and protects `WS50M_MAX` extreme wind events while preserving continuous time series for forecasting.
- Supports hub-height wind extrapolation from 50 m to 80–150 m using the power-law shear profile: $v(z) = v_{50} \cdot (z / 50)^\alpha$.

---

## Verified Key Findings (Berlin vs Honolulu, 1981–2022)

Computed directly from `Berlin_Germany.csv` and `Honolulu_USA.csv` (`tests/test_analysis.py` verifies these numbers):

| Metric | Berlin, Germany | Honolulu, USA |
|---|---|---|
| **Mean Annual Temperature (`T2M`)** | **9.27 °C** (std 1.03; monthly means −0.8 to 19.9 °C) | **24.33 °C** (std 0.44; monthly means 22.5 to 26.1 °C) |
| **Mean Annual Wind Speed (`WS50M`)** | **6.60 m/s** (annual std 0.24; monthly std 1.02) | **7.24 m/s** (annual std 0.45; monthly std 1.27) |
| **Mean Annual Peak Wind (`WS50M_MAX`)** | **21.24 m/s** (std 2.17; max 26.62 m/s) | **16.20 m/s** (std 2.02; max 24.95 m/s) |
| **Mean Annual Solar GHI (`ALLSKY_SFC_SW_DWN`)** | **2.84 kW-hr/m²/day** (monthly means 0.56 to 5.19) | **5.70 kW-hr/m²/day** (monthly means 3.93 to 7.07, ~±28% seasonal swing) |
| **Monthly Correlation `r(T2M, ALLSKY_SFC_SW_DWN)`** | **+0.84** (annual: +0.67) | **+0.47** (annual: +0.18) |
| **Monthly Correlation `r(T2M, WS50M)`** | **−0.54** (windier in cooler winter months) | **+0.06** (annual: −0.39) |

---

## Forecasting & Holdout Validation

Two time-series models are implemented in `solar_wind/forecasting.py` with regular-frequency indexing (`YS` / `MS`), 95% confidence intervals, convergence checks, and held-out RMSE/MAE evaluation via `scikit-learn`:

- **Annual ARIMA `(2, 1, 0)`** on annual (`ANN`) series (39–42 years, 5-year holdout).
- **Monthly SARIMA `(1, 1, 1)(1, 1, 1, 12)`** on reshaped monthly (`JAN`–`DEC`) series (468–504 observations, 3-year / 36-month holdout) so `s=12` models true Jan–Dec annual seasonality.

| Parameter | Berlin ARIMA RMSE (5-yr) | Berlin Monthly SARIMA RMSE (36-mo) | Honolulu ARIMA RMSE (5-yr) | Honolulu Monthly SARIMA RMSE (36-mo) |
|---|---|---|---|---|
| `T2M` (°C) | 0.995 | 1.899 | 0.256 | 0.425 |
| `WS50M` (m/s) | 0.144 | 0.921 | 0.629 | 1.337 |
| `WS50M_MAX` (m/s) | 1.916 | 2.987 | 0.721 | 1.777 |
| `ALLSKY_SFC_SW_DWN` (kWh/m²/d) | 0.220 | 0.322 | 0.221 | 0.304 |

---

## Project Architecture

```text
Data-Analysis-for-Solar-and-Wind/
├── solar_wind/                 # Core installable Python package
│   ├── constants.py            # Column definitions, parameter labels/units, defaults
│   ├── io.py                   # NASA POWER CSV loader + Option B Downloader adapters
│   ├── cleaning.py             # Missing-value reports & per-parameter Z-score QC
│   ├── analysis.py             # Summaries, pivoted correlations, hub-height extrapolation
│   ├── forecasting.py          # Annual ARIMA & Monthly SARIMA (s=12) + holdout RMSE/MAE
│   ├── plotting.py             # Headless-safe Matplotlib/Seaborn charts (shared scales)
│   ├── pipeline.py             # Single-city & city-comparison orchestration
│   └── cli.py                  # Unified argparse CLI (`analyze`, `compare`)
├── app.py                      # Interactive Streamlit dashboard
├── cli.py                      # Root convenience CLI launcher
├── utils.py                    # Backwards-compatible facade re-exporting solar_wind
├── Berlin_germany.py           # Thin Berlin analysis entrypoint
├── Honolulu_USA.py             # Thin Honolulu analysis entrypoint
├── compare_cities.py           # Thin Berlin vs Honolulu comparison entrypoint
├── Berlin_Germany.csv          # Raw NASA POWER monthly/annual export (1981–2022)
├── Honolulu_USA.csv            # Raw NASA POWER monthly/annual export (1981–2022)
├── tests/                      # pytest unit, regression, CLI, and Streamlit AppTest suite
├── .streamlit/config.toml      # Streamlit server & theme configuration
├── pyproject.toml
└── requirements.txt
```

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/AIMLDS7/Data-Analysis-for-Solar-and-Wind.git
cd Data-Analysis-for-Solar-and-Wind

# Install package + Streamlit dashboard + dev tools
pip install -e ".[app,dev]"

# Or install runtime requirements directly
pip install -r requirements.txt
```

### 2. Launch the interactive Streamlit dashboard

```bash
streamlit run app.py
```

The dashboard lets you explore Berlin & Honolulu, upload any custom NASA POWER or Downloader CSV/Excel file, adjust turbine hub-height extrapolation, compare cities on shared-scale heatmaps, run ARIMA/SARIMA forecasts, and download forecast CSVs.

### 3. Run via CLI (headless-safe PNG export)

```bash
# Analyse a single city and save charts to outputs/berlin/
python cli.py analyze --csv Berlin_Germany.csv --city "Berlin, Germany" --output-dir outputs/berlin

# Compare Berlin vs Honolulu across all 4 parameters
python cli.py compare --output-dir outputs/comparison

# Compare any two custom datasets (NASA monthly CSV or Downloader CSV/XLSX)
python cli.py compare \
  --city-a-csv Berlin_Germany.csv --city-a "Berlin, Germany" \
  --city-b-csv NASA_RE_48.2082_16.3738_2020-01-01_2025-12-31.csv --city-b "Vienna, Austria" \
  --output-dir outputs/berlin_vs_vienna
```

Legacy city scripts still work directly from any working directory:

```bash
python Berlin_germany.py --output-dir outputs/berlin
python Honolulu_USA.py --output-dir outputs/honolulu
python compare_cities.py --output-dir outputs/comparison
```

### 4. Run tests and linting

```bash
ruff check .
MPLBACKEND=Agg pytest
```

---

## Integrating with `NASA_POWER_Hourly_Climate_Data_Downloader_Global` (Option B)

This repo is intentionally kept decoupled from live NASA POWER HTTP download logic so [`AIMLDS7/NASA_POWER_Hourly_Climate_Data_Downloader_Global`](https://github.com/AIMLDS7/NASA_POWER_Hourly_Climate_Data_Downloader_Global) can stay a standalone data-acquisition repo shared across multiple energy projects.

`solar_wind.io` natively bridges both formats:

- **CSV / Excel exports:** Pass any `NASA_{COMMUNITY}_{LAT}_{LON}_{START}_{END}.csv` or `.xlsx` file directly to `load_dataset()`, `load_downloader_export()`, `cli.py`, or the Streamlit sidebar uploader. Hourly solar irradiance (`W/m²`) is automatically converted to daily-mean `kW-hr/m²/day`, `-999` values become `NaN`, and `WS50M_MAX` is derived automatically if `WS50M` is present.
- **Direct Python DataFrame bridge:** Once the Downloader repo is packaged as an importable module, feed its wide `DateTime_UTC` DataFrame straight into `solar_wind`:

```python
from solar_wind import (
    from_downloader_dataframe,
    load_downloader_export,
    fit_sarima_forecast,
)

# Option 1: Load a CSV or Excel export from the Downloader repo
vienna_df = load_downloader_export("NASA_RE_48.2082_16.3738_2020-01-01_2025-12-31.csv")

# Option 2: Adapt an in-memory DataFrame from an external downloader package
# wide_df = nasa_power_downloader.fetch(latitude=48.2082, longitude=16.3738, ...)
# vienna_df = from_downloader_dataframe(wide_df)

result = fit_sarima_forecast(vienna_df, parameter="ALLSKY_SFC_SW_DWN", city="Vienna, Austria")
print(f"Holdout RMSE: {result.rmse:.3f}")
```

---

## Dependencies

All lower bounds match `pyproject.toml` and `requirements.txt` (Python 3.10+):

| Package | Version | Role |
|---|---|---|
| `pandas` | ≥ 2.0.0 | Data loading, schema adaptation, reshaping |
| `numpy` | ≥ 1.24.0 | Numerical arrays & Z-score computation |
| `matplotlib` | ≥ 3.7.0 | Static & headless-exported visualisations |
| `seaborn` | ≥ 0.13.0 | Line plots, box plots, shared-scale heatmaps |
| `statsmodels` | ≥ 0.14.0 | Annual `ARIMA` & Monthly `SARIMAX` with 95% CIs |
| `scikit-learn` | ≥ 1.3.0 | Holdout `RMSE` & `MAE` forecast validation |
| `openpyxl` | ≥ 3.1.0 | Reading Excel (`.xlsx`) Downloader exports |
| `streamlit` | ≥ 1.35.0 | Interactive dashboard (`app.py`, optional `[app]` extra) |

---

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.
