# Methodology, Equations, References & Limitations

This document specifies the exact mathematical formulations, peer-reviewed references, verification criteria, and **known epistemic limitations** implemented in `solar_wind` v2.0.

## 1. Data Ingestion & Quality Assurance (`solar_wind.io`, `solar_wind.cleaning`)

- **Dynamic header & provenance parsing:** Scans up to 100 lines for `-END HEADER-`, sniffs delimiter (`,`, `;`, `\t`), respects quoted headers, parses latitude/longitude/elevation/date range, and records the input file's SHA-256 digest.
- **Leap-year calendar-day-weighted `ANN`:** Non-extreme variables match NASA POWER's convention via:
  $$\text{ANN} = \frac{\sum_{m \in \mathcal{M}} d_m(\text{year})\, x_m}{\sum_{m \in \mathcal{M}} d_m(\text{year})}$$
  with $d_2 = 29$ in leap years. Extreme parameters (`WS50M_MAX`) use $\max_{m \in \mathcal{M}} x_m$.
- **Physical plausibility bounds:** Enforced across *all* parameters (including `WS50M_MAX`, which is excluded from Z-score row dropping). Includes cross-variable assertion `WS50M_MAX >= WS50M` and leftover `-999` sentinel detection.
- **Outlier detection:** Supports classic Z-score, Tukey IQR fences, and **Iglewicz & Hoaglin (1993)** MAD Modified Z-score $M_i = 0.6745\, |x_i - \tilde{x}| / \text{MAD}$ (resistant to masking/swamping).

## 2. Statistical Climatology & Inference (`solar_wind.stats`, `solar_wind.analysis`)

- **Mann-Kendall trend test** with exact tie correction and **Hamed & Rao (1998)** variance inflation factor on Sen-detrended ranks for autocorrelated ("red-noise") climate series.
- **Theil-Sen median slope** $\hat{\beta} = \text{median}_{i < j}\frac{y_j - y_i}{x_j - x_i}$ with Gilbert (1987) non-parametric confidence bounds.
- **OLS with Newey & West (1987) HAC standard errors** (Bartlett kernel).
- **Pettitt (1979)** non-parametric change-point test for step shifts.
- **Deseasonalized anomaly correlation** removing calendar-month climatology before correlating variables (preventing seasonal-cycle confounding; e.g., Berlin `r(T2M, WS50M)` flips from `-0.536` raw to `+0.308` deseasonalized!).
- **Bretherton et al. (1999)** effective sample size $N_{\text{eff}} = N \frac{1 - r_{1x} r_{1y}}{1 + r_{1x} r_{1y}}$ and **Benjamini & Hochberg (1995)** FDR q-values across unique pairs.
- **Period-aligned city comparison:** Restricts to overlapping calendar years (paired tests: paired $t$, Wilcoxon signed-rank, paired Hedges' $g_z$, Cliff's $\delta$, Brown-Forsythe Levene variance test) to eliminate global-warming period-shift bias.

## 3. Wind Resource Physics & Extremes (`solar_wind.wind`)

- **Air density:** ISA 1976 barometric pressure from elevation (when `PS` is absent) + ideal gas law $\rho = P / (R_d T_K)$.
- **Wind shear:** Power law $v(z) = v_r (z/z_r)^\alpha$ and neutral logarithmic law $v(z) = v_r \frac{\ln(z/z_0)}{\ln(z_r/z_0)}$ with terrain roughness classes $z_0$ and sensitivity band.
- **Weibull distribution & WPD:** Two-parameter MLE (`weibull_min`, `floc=0`) or Justus et al. (1978) MoM; Weibull wind power density $\text{WPD} = \frac{1}{2}\rho c^3 \Gamma(1 + 3/k)$ and Energy Pattern Factor $K_e = \overline{v^3}/\bar{v}^3$.
- **Turbine yield:** Generic IEC reference curves (`IEC_Class_II_3MW`, `IEA_3_4MW_Land`, `NREL_5MW_Offshore`) with IEC 61400-12-1 density normalization $v_{\text{eq}} = v (\rho / 1.225)^{1/3}$ and exact `quad` integration (or direct empirical integration when `hourly_df` is supplied).
- **Extreme wind return levels:** Gumbel (GEV Type I) MLE fit to annual `WS50M_MAX` estimating $V_{10}, V_{25}, V_{50}, V_{100}$ with parametric bootstrap 95% CIs and IEC 61400-1 class reference.

## 4. Solar Geometry, Transposition & PV Yield (`solar_wind.solar`)

- **Extraterrestrial daily irradiation $H_0$:** Allen et al. (1998) FAO-56 Eqs. 21–25.
- **Clearness index & diffuse decomposition:** $K_t = \text{GHI}/H_0$; Erbs, Klein & Duffie (1982) monthly-average diffuse fraction $K_d$.
- **Tilted POA transposition:** Liu & Jordan (1960) isotropic sky model with equator-facing geometry (NH south, SH north) and ground albedo $\rho_g = 0.20$.
- **NOCT cell temperature derating:** $T_{\text{cell}} = T_{\text{amb}} + \frac{\text{NOCT}-20}{800} G_{\text{eff}}$, where $G_{\text{eff}}$ uses astronomical day length (avoiding nighttime dilution).
- **Exceedance yields (`P50 / P75 / P90 / P99`):** Combines interannual climate standard deviation and satellite/model uncertainty in quadrature.

## 5. Hybrid Complementarity & DCF LCOE (`solar_wind.hybrid`)

- Normalized PV and density-adjusted wind power proxies; Pearson/Spearman/Kendall + deseasonalized anomaly synergy; phase-lag complementarity index $\kappa_t = \Delta_{\text{circ}} / 6 \in [0, 1]$ (inspired by Beluco et al. 2008).
- Portfolio weight sweep $w \in [0, 1]$ computing CV (%), deficit frequency, circular max cumulative seasonal deficit (months of mean load), and Pareto frontier.
- Real DCF LCOE: $\text{LCOE} = \frac{\text{CAPEX} + \sum_{t=1}^N \text{OPEX}(1+r)^{-t}}{\sum_{t=1}^N E_0 (1-d)^{t-1} (1+r)^{-t}}$ with ±20% Tornado sensitivity.

## 6. Forecasting Tournament, Scoring Rules & Calibration (`solar_wind.forecasting`)

- Pure NumPy/SciPy model zoo (zero hard dependency on `scikit-learn` or `statsmodels`; optional `statsmodels` SARIMAX backend when installed).
- Strict **expanding-window rolling-origin CV** with automated **zero-future-leakage canary**.
- Proper scoring rules & inference: RMSE, MAE, ME bias, **MASE** (Hyndman & Koehler 2006), Skill Score vs Naive & Climatology, **Diebold-Mariano** test with **Harvey, Leybourne & Newbold (1997)** finite-sample correction, closed-form **Gaussian CRPS**, **Winkler score**, **PICP**, **PINAW**, **Ljung-Box**, **Jarque-Bera**, and **Shapiro-Wilk**.
- Leave-one-origin-out **conformal scaling** on `ConformalEnsemble` prediction intervals to hit nominal coverage.

## 7. Known Limitations & Epistemic Caveats

1. **Monthly-mean wind speeds vs hourly speeds:** Fitting Weibull or turbine power curves to monthly averages suppresses intra-month variance (Jensen's inequality), inflating $k$ and typically underestimating WPD by 15–40%. Supply hourly Downloader exports (`load_hourly_dataset`) for bankable site studies.
2. **Reanalysis grid resolution:** NASA POWER MERRA-2 (`0.5° × 0.625°`, ~50 km) smooths local terrain, coastal sea breezes, urban heat islands, and 3-second gusts (`WS50M_MAX` underestimates extreme site gusts vs IEC 61400-1 anemometer measurements).
3. **Isotropic transposition & simplified PV losses:** Liu-Jordan monthly-average transposition omits circumsolar brightening (Perez/Hay-Davies), hourly incidence-angle modifiers (IAM), snow/soiling dynamics, inverter clipping, and shading.
4. **No wind direction, wake, or grid curtailment:** NASA POWER bundled CSVs omit wind roses (`WD50M`), farm layout wake losses, electricity demand curves, and storage round-trip losses.
5. **Stationary parametric assumptions in extreme values:** Gumbel fits assume stationarity across 1981–2022; climate-change non-stationarity in storm tracks is not modeled.
6. **Forecasting horizon:** Statistical time-series models (ETS, Harmonic-AR, ARIMA, ConformalEnsemble) capture persistence, trend, and climatology—they are not dynamical general circulation models (GCMs) or multi-decadal climate projections (CMIP6).
