# Solar & Wind Evaluation Scorecard

- **Overall:** 25/25 checks passed (100.0%)
- **Runtime:** 17.53 s

## Gate Checks

| Dimension | Check | Status | Metric | Threshold | Details |
|---|---|---|---|---|---|
| A_data_qc | metadata_and_sha256_preserved | PASS | berlin=(52.52,48.98), sha=True | lat/elev/sha256 present |  |
| A_data_qc | real_datasets_physically_clean_and_ann_consistent | PASS | phys=(0,0), ann_disc=(0,0) | 0 violations, 0 ANN mismatches > 0.05 |  |
| A_data_qc | downloader_dedup_unit_and_completeness_mask | PASS | JAN_GHI=6.000, FEB_masked=True | JAN=6.000, FEB=NaN, WS50M_MAX derived |  |
| A_data_qc | physical_bounds_catches_ws50m_max_violations | PASS | violations_caught=3 | >= 2 (negative & max<mean) |  |
| A_data_qc | mad_outlier_detector_resists_masking | PASS | classic_z_caught=0, modified_z_caught=2 | classic_z=0 (masked), modified_z=2 |  |
| B_statistics | synthetic_sens_slope_recovery | PASS | slope=0.0524, p_mod=3.23e-26 | 0.035..0.065, p_mod < 0.01 |  |
| B_statistics | hamed_rao_reduces_red_noise_false_positives | PASS | classic_FPR=25.83%, hamed_rao_FPR=19.17% | HR <= classic and < 25% |  |
| B_statistics | deseasonalization_removes_spurious_correlation | PASS | raw_r=0.979, deseas_r=-0.025 | raw > 0.90, |deseas| < 0.18 |  |
| B_statistics | berlin_t2m_ws50m_anomaly_sign_reversal_captured | PASS | Berlin raw=-0.536->deseas=+0.308; HNL deseas=-0.298 | Berlin flips - to +; HNL < -0.20 |  |
| B_statistics | pettitt_changepoint_recovery | PASS | change_x=2000, p=8.82e-07 | year 2000 ±2, p < 0.05 |  |
| C_physics | weibull_mle_and_wpd_conservation | PASS | k=2.14, c=8.54, wpd_err=0.03% | |dk|<0.15, |dc|<0.30, wpd_err<5% |  |
| C_physics | wind_monthly_resolution_caveat_emitted | PASS | caveat=True, net_CF=0.234 | caveat emitted & 0.05 < CF < 0.80 |  |
| C_physics | gumbel_extreme_return_level_recovery | PASS | est_V50=27.78 vs true=27.58 | monotonic & rel err < 8% |  |
| C_physics | fao56_extraterrestrial_geometry | PASS | H0_eq=10.51, Berlin Jun/Dec=7.0x, polar=0.0 | eq 9.8-10.8, ratio>4, polar=0 |  |
| C_physics | solar_pv_yield_derating_and_exceedance_ordering | PASS | B_Tcell=20.7C/CF=0.119, H_Tcell=39.8C/CF=0.199 | HNL hotter & >1.8x GHI, P50>P75>P90>P99 |  |
| C_physics | hybrid_diversification_and_lcoe_monotonicity | PASS | opt_sol=0.58, hyb_CV=22.2% vs min(41.7%) | hybrid CV <= best standalone & LCOE monotonic |  |
| D_forecasting | zero_future_leakage_canary | PASS | max_diff_m=0.0e+00, max_diff_a=0.0e+00 | 0.0 (bit-identical) |  |
| D_forecasting | monthly_tournament_beats_seasonal_naive | PASS | 8/8 MASE < 1.0 | >= 7/8 series |  |
| D_forecasting | monthly_tournament_matches_or_beats_climatology | PASS | 8/8 Skill_vs_Clim >= 0 | >= 7/8 series |  |
| D_forecasting | monthly_95ci_calibration_picp | PASS | mean_PICP=0.929 | 0.88..0.99 (nominal 0.95) |  |
| D_forecasting | annual_tournament_matches_or_beats_baselines | PASS | vs_Naive=8/8, vs_Mean=8/8 | >= 7/8 each |  |
| D_forecasting | annual_95ci_calibration_picp | PASS | mean_PICP=0.951 | 0.85..0.99 (nominal 0.95) |  |
| D_forecasting | all_forecasts_finite_and_ordered_cis | PASS | all_finite=True | True across 16 series |  |
| E_reproducibility | deterministic_forecast_outputs | PASS | max_abs_diff=0.00e+00 | < 1e-12 |  |
| E_reproducibility | runtime_budget | PASS | 17.53s | <= 60s |  |

## Monthly Forecasting Tournament (Rolling-Origin CV, h=12 mo)

| City | Parameter | Best Model | RMSE | MASE | Skill vs SNaive | Skill vs Clim | PICP (95%) | CRPS |
|---|---|---|---|---|---|---|---|---|
| Berlin | T2M | HarmonicTrendAR | 1.824 | 0.678 | +0.508 | +0.330 | 0.92 | 1.050 |
| Berlin | WS50M | HarmonicTrendAR | 0.786 | 0.671 | +0.445 | +0.006 | 0.94 | 0.411 |
| Berlin | WS50M_MAX | SeasonalAR | 2.848 | 0.740 | +0.497 | +0.010 | 0.94 | 1.624 |
| Berlin | ALLSKY_SFC_SW_DWN | ConformalEnsemble | 0.371 | 0.715 | +0.479 | +0.181 | 0.94 | 0.201 |
| Honolulu | T2M | HarmonicTrendAR | 0.525 | 0.740 | +0.440 | +0.540 | 0.88 | 0.296 |
| Honolulu | WS50M | HarmonicTrendAR | 1.136 | 0.729 | +0.515 | +0.006 | 0.96 | 0.636 |
| Honolulu | WS50M_MAX | MonthlyClimatology | 1.636 | 0.750 | +0.486 | +0.000 | 0.92 | 0.892 |
| Honolulu | ALLSKY_SFC_SW_DWN | MonthlyClimatology | 0.359 | 0.866 | +0.528 | +0.000 | 0.93 | 0.192 |

## Annual Forecasting Tournament (Rolling-Origin CV, h=3 yr)

| City | Parameter | Best Model | RMSE | MASE | Skill vs Naive | Skill vs Mean | PICP (95%) | CRPS |
|---|---|---|---|---|---|---|---|---|
| Berlin | T2M | LinearTrendAR | 0.738 | 0.826 | +0.312 | +0.734 | 1.00 | 0.433 |
| Berlin | WS50M | HistoricalMean | 0.191 | 0.444 | +0.585 | +0.000 | 1.00 | 0.109 |
| Berlin | WS50M_MAX | DampedHoltETS | 1.965 | 0.671 | +0.609 | +0.016 | 1.00 | 1.146 |
| Berlin | ALLSKY_SFC_SW_DWN | LinearTrendAR | 0.155 | 1.128 | +0.480 | +0.455 | 0.83 | 0.096 |
| Honolulu | T2M | LinearTrendAR | 0.211 | 0.629 | +0.433 | +0.884 | 1.00 | 0.126 |
| Honolulu | WS50M | ConformalEnsemble | 0.400 | 0.976 | +0.274 | +0.332 | 0.94 | 0.232 |
| Honolulu | WS50M_MAX | ConformalEnsemble | 1.057 | 0.380 | +0.367 | +0.062 | 1.00 | 0.659 |
| Honolulu | ALLSKY_SFC_SW_DWN | HistoricalMean | 0.193 | 0.935 | +0.523 | +0.000 | 0.83 | 0.106 |
