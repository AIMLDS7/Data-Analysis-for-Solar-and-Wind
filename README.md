<div align="center">

# Solar & Wind Climate & Energy Resource Analytics (v2.0)

**Research-grade NASA POWER climatology, statistical inference, renewable-energy resource physics, hybrid complementarity, and leakage-free forecasting tournaments.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![SciPy](https://img.shields.io/badge/Core-NumPy%20%7C%20SciPy%20%7C%20Pandas-0C55A5?style=flat-square)](https://scipy.org/)
[![Live dashboard](https://img.shields.io/badge/Live%20dashboard-Open-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://data-analysis-for-solar-and-wind.streamlit.app/)
[![NASA POWER](https://img.shields.io/badge/Data-NASA%20POWER-FC3D21?style=flat-square&logo=nasa&logoColor=white)](https://power.larc.nasa.gov/)
[![License](https://img.shields.io/badge/License-MIT-22C55E?style=flat-square)](LICENSE)

</div>

---

## What Changed in v2.0 (Loop Engineering Upgrade Summary)

Baseline `origin/main` (`c4a4691`) was audited, benchmarked, and upgraded across five closed-loop engineering cycles gated by automated tests and a 5-dimension evaluation harness (`evals/baseline_report.json` → `evals/latest_report.md`):

| Dimension | Baseline (`origin/main`) | v2.0 (Verified) |
|---|---|---|
| **Install & Test Suite** | **Failed collection** (4 errors: eager `sklearn` import crash for 2-line RMSE/MAE) | **Zero hard dependency on `scikit-learn` or `statsmodels`** (pure NumPy/SciPy core + optional `[stats]` extra) |
| **QA/QC & Metadata** | Dropped lat/lon/elev; Z-score masking; no physical bounds or ANN check | SHA-256 provenance, lat/lon/elev propagation, leap-year calendar-day-weighted ANN audit, physical bounds (incl. `WS50M_MAX`), MAD/IQR/Z-score, hourly preservation (`HourlyDataset`) |
| **Statistical Rigor** | Raw monthly correlations only (conflates seasonality!) | **Deseasonalized anomaly correlations** w/ `N_eff` & BH-FDR; **Hamed-Rao modified Mann-Kendall**, **Sen's slope + CI**, **OLS-HAC**, **Pettitt change-point**, **WMO 1991–2020 anomalies**, period-aligned paired city tests (Wilcoxon, Welch/paired t, Levene, Hedges' g, Cliff's δ) |
| **Energy Physics** | Bare power-law wind helper only | Air density (`ρ`), Power & Log shear laws, Weibull MLE/MoM + KS GOF + Jensen's-inequality caveat, IEC turbine power curves & AEP/CF, Gumbel `V_50` extremes, FAO-56 `H_0`, Erbs `K_d`, Liu-Jordan POA tilt, NOCT derating, P50/P75/P90/P99 yields, hybrid complementarity & DCF LCOE Tornado |
| **Forecasting & Evals** | Single holdout split; hardcoded `d=1`/`D=1`; **6/16 README pairs lost to naive/mean baselines**; no CI calibration | **25/25 eval gates passing**; bit-identical zero-leakage canary (`0.0`); leave-one-origin-out `ConformalEnsemble`; **8/8 monthly** & **8/8 annual** beat/match Naive & Climatology; mean 95% PICP **0.929** (monthly) / **0.951** (annual) |
| **Reporting & Ops** | No reproducible report, no CI, CSRF disabled in Streamlit config | Reproducible JSON/Markdown/CSV research bundles, 6-command CLI, 5-tab Streamlit dashboard (CSRF/CORS hardened), `.github/workflows/ci.yml`, `docs/METHODOLOGY.md`, `py.typed` |

---

## Verified Key Findings (Berlin vs Honolulu, 1981–2022)

### 1. Seasonal Confounding Reversal (Raw vs Deseasonalized Anomaly Correlation)

Raw monthly correlations conflate shared seasonality with true atmospheric covariation. Removing the calendar-month climatology exposes the opposite physical regime:

| Site | `r(T2M, WS50M)` Raw Monthly | `r(T2M, WS50M)` Deseasonalized | Interpretation |
|---|---|---|---|
| **Berlin, Germany** | **−0.536** | **+0.308** (sign flips!) | Winter is colder & windier seasonally, *yet* warmer-than-normal winters reflect windier zonal/Atlantic flow |
| **Honolulu, USA** | **+0.087** | **−0.298** | Weaker trade-wind anomalies coincide with warmer temperature anomalies |

### 2. Multi-Decade Trends & Change-Points (Hamed-Rao MK, Sen's Slope, Pettitt)

| City | Parameter | Period | Sen's Slope / Decade | Hamed-Rao MK `p` | Trend | Pettitt Shift Year (`p`) |
|---|---|---|---|---|---|---|
| Berlin | `T2M` (°C) | 1981–2022 | **+0.500** | `< 0.0001` | increasing | 1998 (`0.0030`) |
| Berlin | `ALLSKY_SFC_SW_DWN` | 1984–2022 | **+0.065** | `0.0005` | increasing | 2002 (`0.0095`) |
| Honolulu | `T2M` (°C) | 1981–2022 | **+0.272** | `< 0.0001` | increasing | 2002 (`< 0.0001`) |
| Honolulu | `WS50M_MAX` (m/s) | 1981–2022 | **−0.433** | `0.0449` | decreasing | 2004 (`0.0253`) |

### 3. Resource Physics & Hybrid Complementarity

| Metric | Berlin, Germany (`52.52°N, 49 m`) | Honolulu, USA (`21.31°N, 78 m`) |
|---|---|---|
| **Air Density `ρ`** | **1.244 kg/m³** | **1.176 kg/m³** |
| **Weibull (50 m, monthly means\*)** | `k=6.05, c=7.05 m/s, WPD=193 W/m²` | `k=6.60, c=7.76 m/s, WPD=243 W/m²` |
| **Ref. Turbine Net CF (3 MW, 100 m)** | **23.4%** (`WPD_100 = 260 W/m²`) | **29.9%** (`WPD_100 = 327 W/m²`) |
| **Gumbel `V_50` (MERRA-2 `WS50M_MAX`)** | **27.7 m/s** | **21.0 m/s** |
| **Optimal Fixed PV Tilt (gain vs flat)** | **37° (+15.0%)** | **17° (+3.3%)** |
| **Annual GHI / Optimal-Tilt POA** | **1,039 / 1,194 kWh/m²/yr** (`K_t = 0.438`) | **2,080 / 2,150 kWh/m²/yr** (`K_t = 0.609`) |
| **NOCT Cell Temp / Performance Ratio** | **20.7 °C / 87.4%** | **39.8 °C / 81.2%** (thermal derating!) |
| **PV Yield `P50` / `P90` (CF)** | **1,045 / 962 kWh/kWp/yr (11.9%)** | **1,744 / 1,630 kWh/kWp/yr (19.9%)** |
| **Solar–Wind Mix (min monthly CV)** | **58% Solar / 42% Wind** | **99% Solar / 1% Wind** |
| **Monthly CV (Sol / Win → Hybrid)** | **41.7% / 54.4% → 22.2%** (**−71.7% var**) | **12.1% / 48.4% → 12.1%** (−0.3% var) |
| **Max Circular Deficit (months of load)** | **2.15 / 1.81 → 0.64 mo** | **0.57 / 0.90 → 0.57 mo** |

*\*Epistemic caveat automatically emitted by `solar_wind.wind`: monthly averaging compresses intra-month variance (Jensen's inequality), inflating `k` (~6 vs ~2 hourly) and underestimating WPD. Feed hourly exports via `load_hourly_dataset()` for bankable wind micro-siting. See [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) for all equations and limitations.*

---

## Verified Forecasting Tournament (Rolling-Origin CV, Zero Outer-Fold Peeking)

Full scorecard: [`evals/latest_report.md`](evals/latest_report.md) (**25/25 gates passed in 17.53 s**, anti-leakage canary `0.0e+00`).

### Monthly (h = 12 months, 6 rolling origins)

| City | Parameter | Winner | RMSE | MASE | Skill vs SNaive | Skill vs Clim | PICP (95%) |
|---|---|---|---|---|---|---|---|
| Berlin | `T2M` | `HarmonicTrendAR` | 1.824 | 0.678 | +0.508 | +0.330 | 0.92 |
| Berlin | `WS50M` | `HarmonicTrendAR` | 0.786 | 0.671 | +0.445 | +0.006 | 0.94 |
| Berlin | `WS50M_MAX` | `SeasonalAR` | 2.848 | 0.740 | +0.497 | +0.010 | 0.94 |
| Berlin | `ALLSKY_SFC_SW_DWN` | `ConformalEnsemble` | 0.371 | 0.715 | +0.479 | +0.181 | 0.94 |
| Honolulu | `T2M` | `HarmonicTrendAR` | 0.525 | 0.740 | +0.440 | +0.540 | 0.88 |
| Honolulu | `WS50M` | `HarmonicTrendAR` | 1.136 | 0.729 | +0.515 | +0.006 | 0.96 |
| Honolulu | `WS50M_MAX` | `MonthlyClimatology` | 1.636 | 0.750 | +0.486 | +0.000 | 0.92 |
| Honolulu | `ALLSKY_SFC_SW_DWN` | `MonthlyClimatology` | 0.359 | 0.866 | +0.528 | +0.000 | 0.93 |

### Annual (h = 3 years, 6 rolling origins)

| City | Parameter | Winner | RMSE | MASE | Skill vs Naive | Skill vs Mean | PICP (95%) |
|---|---|---|---|---|---|---|---|
| Berlin | `T2M` | `LinearTrendAR` | 0.738 | 0.826 | +0.312 | +0.734 | 1.00 |
| Berlin | `WS50M` | `HistoricalMean` | 0.191 | 0.444 | +0.585 | +0.000 | 1.00 |
| Berlin | `WS50M_MAX` | `DampedHoltETS` | 1.965 | 0.671 | +0.609 | +0.016 | 1.00 |
| Berlin | `ALLSKY_SFC_SW_DWN` | `LinearTrendAR` | 0.155 | 1.128 | +0.480 | +0.455 | 0.83 |
| Honolulu | `T2M` | `LinearTrendAR` | 0.211 | 0.629 | +0.433 | +0.884 | 1.00 |
| Honolulu | `WS50M` | `ConformalEnsemble` | 0.400 | 0.976 | +0.274 | +0.332 | 0.94 |
| Honolulu | `WS50M_MAX` | `ConformalEnsemble` | 1.057 | 0.380 | +0.367 | +0.062 | 1.00 |
| Honolulu | `ALLSKY_SFC_SW_DWN` | `HistoricalMean` | 0.193 | 0.935 | +0.523 | +0.000 | 0.83 |

---

## Project Architecture

```text
Data-Analysis-for-Solar-and-Wind/
├── solar_wind/
│   ├── constants.py        # SI physical constants, bounds, roughness classes, WMO baseline
│   ├── io.py               # Dynamic NASA POWER parser, SHA-256, HourlyDataset, Downloader adapters
│   ├── cleaning.py         # Physical bounds, ANN audit, MAD/IQR/Z-score QC, QualityReport
│   ├── stats.py            # Hamed-Rao MK, Sen's slope, OLS-HAC, Pettitt, N_eff, BH-FDR, effect sizes
│   ├── analysis.py         # Full-precision summaries, deseasonalized corr, period-aligned comparisons
│   ├── wind.py             # Air density, power/log shear, Weibull, IEC turbines/AEP, Gumbel extremes
│   ├── solar.py            # FAO-56 H0, Erbs Kd, Liu-Jordan POA, optimal tilt, NOCT PV, P50-P99
│   ├── hybrid.py           # Complementarity, mix sweep, Pareto frontier, DCF LCOE + Tornado
│   ├── forecasting.py      # Pure NumPy/SciPy model zoo, rolling CV, DM, CRPS, Winkler, ConformalEnsemble
│   ├── evals.py            # 5-dimension evaluation harness & strict gate checker
│   ├── reporting.py        # Reproducible JSON/Markdown/CSV research report generator
│   ├── plotting.py         # Publication-grade Matplotlib/Seaborn figures (Okabe-Ito palette)
│   ├── pipeline.py         # High-level orchestration workflows
│   ├── cli.py              # Unified CLI: analyze | compare | resource | forecast | report | eval
│   └── py.typed            # PEP 561 typing marker
├── evals/
│   ├── run_evals.py        # Standalone evaluation gate runner
│   ├── baseline_report.json# Recorded Loop 0 baseline audit
│   ├── latest_report.json  # Latest machine-readable scorecard
│   └── latest_report.md    # Latest human-readable scorecard
├── docs/METHODOLOGY.md     # Equations, peer-reviewed citations & known limitations
├── tests/                  # Comprehensive unit, physics, stats, CLI, eval, and AppTest suite
├── .github/workflows/ci.yml# Ruff + pytest coverage + 5-dimension eval gate CI
├── app.py                  # 5-tab interactive Streamlit dashboard
└── utils.py / Berlin_germany.py / Honolulu_USA.py / compare_cities.py  # Backwards-compatible facades
```

---

## Quick Start

```bash
# Core install (no statsmodels or scikit-learn required!)
pip install -e ".[app,dev]"

# Optional statsmodels SARIMAX backend
pip install -e ".[stats]"

# Run the 5-dimension eval gate
python evals/run_evals.py

# Run test suite with coverage
MPLBACKEND=Agg pytest --cov=solar_wind --cov-report=term-missing

# CLI workflows
python cli.py analyze  --csv Berlin_Germany.csv --city "Berlin, Germany" --output-dir outputs/berlin
python cli.py compare  --output-dir outputs/compare
python cli.py resource --csv Berlin_Germany.csv --city "Berlin, Germany" --output-dir outputs/resource
python cli.py forecast --csv Berlin_Germany.csv --city "Berlin, Germany" --parameter T2M --output-dir outputs/fc
python cli.py report   --csv Berlin_Germany.csv --city "Berlin, Germany" --output-dir outputs/report
python cli.py eval

# Run the 5-tab dashboard locally
streamlit run app.py
```

## Publish the dashboard on Streamlit Community Cloud

**Live dashboard:** [data-analysis-for-solar-and-wind.streamlit.app](https://data-analysis-for-solar-and-wind.streamlit.app/).\n\nThe command above starts a local server. To redeploy or update the public app:

1. Open [Streamlit Community Cloud](https://share.streamlit.io/) and choose **Create app**.
2. Select repository `AIMLDS7/Data-Analysis-for-Solar-and-Wind`.
3. Set branch to `main` and the app file to `app.py`.
4. Deploy. The app uses the bundled Berlin and Honolulu CSVs and needs no secrets.
5. Copy the generated app URL to share the live dashboard.

If the repository or file is not suggested automatically, enter these values manually. Streamlit will rebuild the public app when you push changes to the selected branch.

---

## Fetch cities directly from NASA POWER

In the [live dashboard](https://data-analysis-for-solar-and-wind.streamlit.app/), open **Fetch from NASA POWER** in the sidebar. Choose one of the named presets or select **Custom coordinates**. Custom sites are labeled from their latitude and longitude so the displayed location always matches the NASA request. Set the year range and select **Fetch and add city**. The fetched location appears in the existing overview, comparison, resource, and forecasting controls. Start at 1984 to include solar data; meteorology is available from 1981. Multiple fetched locations can be compared during the same browser session.

The dashboard requests monthly Renewable Energy community data for temperature, 50 m wind, maximum 50 m wind, and solar irradiance. No API key is required. NASA POWER returns the grid cell nearest the supplied coordinates; meteorological monthly data go back to 1981, while solar data begin in 1984. See the [NASA POWER monthly API](https://power.larc.nasa.gov/docs/services/api/temporal/monthly/) documentation.

---

## Option B Hourly Integration (`NASA_POWER_Hourly_Climate_Data_Downloader_Global`)

```python
from solar_wind import load_hourly_dataset, assess_wind_resource, benchmark_forecasts

bundle = load_hourly_dataset(
    "NASA_RE_48.2082_16.3738_2020-01-01_2025-12-31.csv",
    min_month_completeness=0.8,
)
# Uses exact hourly wind speeds (no monthly-averaging Jensen bias!)
wind = assess_wind_resource(bundle.monthly_df, "Vienna, Austria", hourly_df=bundle.hourly_df)
bm = benchmark_forecasts(bundle.monthly_df, "ALLSKY_SFC_SW_DWN", "Vienna, Austria")
```

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE).
