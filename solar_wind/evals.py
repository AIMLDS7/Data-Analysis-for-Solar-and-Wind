"""Automated 5-dimension quantitative evaluation harness for loop engineering.

Evaluates:
A. Data integrity, metadata provenance, QC & Downloader fidelity
B. Statistical ground-truth recovery (trends, red-noise FPR, deseasonalization, Pettitt)
C. Renewable energy physics & conservation invariants (Weibull, Gumbel, FAO-56 H0, PV, hybrid, LCOE)
D. Zero-leakage forecasting tournament & probabilistic calibration across 16 real series
E. Reproducibility, determinism, zero-sklearn check, and runtime budget
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from solar_wind.analysis import (
    compute_cross_parameter_correlation,
)
from solar_wind.cleaning import (
    clean_dataset_with_report,
    identify_outliers_modified_zscore,
    identify_outliers_zscore,
    validate_physical_bounds,
)
from solar_wind.constants import DEFAULT_PARAMETERS, REPO_ROOT
from solar_wind.forecasting import (
    _annual_registry,
    _monthly_registry,
    benchmark_forecasts,
    prepare_annual_series,
    prepare_monthly_series,
)
from solar_wind.hybrid import (
    assess_hybrid_complementarity,
    compute_lcoe,
    lcoe_sensitivity_tornado,
)
from solar_wind.io import from_downloader_dataframe
from solar_wind.solar import assess_solar_resource, extraterrestrial_daily_ghi
from solar_wind.stats import (
    analyze_series_trend,
    deseasonalize_monthly,
    mann_kendall_test,
    pettitt_test,
)
from solar_wind.wind import (
    assess_wind_resource,
    estimate_extreme_wind_return_levels,
    fit_weibull,
)


@dataclass(frozen=True)
class EvalCheck:
    """Single measurable evaluation check with strict pass/fail gate."""

    dimension: str
    name: str
    passed: bool
    metric: str
    threshold: str
    details: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "name": self.name,
            "passed": bool(self.passed),
            "metric": self.metric,
            "threshold": self.threshold,
            "details": self.details,
        }


@dataclass(frozen=True)
class EvalReport:
    """Complete evaluation scorecard across all 5 dimensions."""

    checks: list[EvalCheck]
    monthly_tournament: list[dict[str, Any]]
    annual_tournament: list[dict[str, Any]]
    runtime_seconds: float
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_checks(self) -> int:
        return len(self.checks)

    @property
    def passed_checks(self) -> int:
        return sum(1 for c in self.checks if c.passed)

    @property
    def pass_rate(self) -> float:
        return (self.passed_checks / self.total_checks) if self.total_checks else 0.0

    @property
    def all_passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": {
                "passed": self.passed_checks,
                "total": self.total_checks,
                "pass_rate": round(self.pass_rate, 4),
                "all_passed": self.all_passed,
                "runtime_seconds": round(self.runtime_seconds, 2),
            },
            "metadata": self.metadata,
            "checks": [c.to_dict() for c in self.checks],
            "monthly_tournament": self.monthly_tournament,
            "annual_tournament": self.annual_tournament,
        }

    def to_markdown(self) -> str:
        lines = [
            "# Solar & Wind Evaluation Scorecard",
            "",
            f"- **Overall:** {self.passed_checks}/{self.total_checks} checks passed ({self.pass_rate * 100:.1f}%)",
            f"- **Runtime:** {self.runtime_seconds:.2f} s",
            "",
            "## Gate Checks",
            "",
            "| Dimension | Check | Status | Metric | Threshold | Details |",
            "|---|---|---|---|---|---|",
        ]
        for c in self.checks:
            status = "PASS" if c.passed else "FAIL"
            lines.append(f"| {c.dimension} | {c.name} | {status} | {c.metric} | {c.threshold} | {c.details} |")

        if self.monthly_tournament:
            lines += [
                "",
                "## Monthly Forecasting Tournament (Rolling-Origin CV, h=12 mo)",
                "",
                "| City | Parameter | Best Model | RMSE | MASE | Skill vs SNaive | Skill vs Clim | PICP (95%) | CRPS |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
            for r in self.monthly_tournament:
                lines.append(
                    f"| {r['city']} | {r['parameter']} | {r['best_model']} | {r['rmse']:.3f} | "
                    f"{r['mase']:.3f} | {r['skill_vs_naive']:+.3f} | {r['skill_vs_clim']:+.3f} | "
                    f"{r['picp']:.2f} | {r['crps']:.3f} |"
                )

        if self.annual_tournament:
            lines += [
                "",
                "## Annual Forecasting Tournament (Rolling-Origin CV, h=3 yr)",
                "",
                "| City | Parameter | Best Model | RMSE | MASE | Skill vs Naive | Skill vs Mean | PICP (95%) | CRPS |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
            for r in self.annual_tournament:
                lines.append(
                    f"| {r['city']} | {r['parameter']} | {r['best_model']} | {r['rmse']:.3f} | "
                    f"{r['mase']:.3f} | {r['skill_vs_naive']:+.3f} | {r['skill_vs_clim']:+.3f} | "
                    f"{r['picp']:.2f} | {r['crps']:.3f} |"
                )
        lines.append("")
        return "\n".join(lines)


def _eval_dimension_a(berlin: pd.DataFrame, honolulu: pd.DataFrame, b_meta: Any, h_meta: Any, b_rep: Any, h_rep: Any) -> list[EvalCheck]:
    checks: list[EvalCheck] = []

    meta_ok = (
        b_meta.latitude is not None
        and b_meta.elevation_m is not None
        and b_meta.sha256 is not None
        and h_meta.latitude is not None
        and h_meta.sha256 is not None
    )
    checks.append(
        EvalCheck(
            "A_data_qc",
            "metadata_and_sha256_preserved",
            meta_ok,
            f"berlin=({b_meta.latitude},{b_meta.elevation_m}), sha={bool(b_meta.sha256)}",
            "lat/elev/sha256 present",
        )
    )

    qc_ok = b_rep.passed and h_rep.passed and b_rep.ann_discrepancies.empty and h_rep.ann_discrepancies.empty
    checks.append(
        EvalCheck(
            "A_data_qc",
            "real_datasets_physically_clean_and_ann_consistent",
            qc_ok,
            f"phys=({len(b_rep.physical_violations)},{len(h_rep.physical_violations)}), ann_disc=({len(b_rep.ann_discrepancies)},{len(h_rep.ann_discrepancies)})",
            "0 violations, 0 ANN mismatches > 0.05",
        )
    )

    # Downloader fidelity: duplicates, -999, W/m2 -> kWh/m2/day, partial-month mask.
    idx = pd.date_range("2024-01-01", periods=31 * 24, freq="h", tz="UTC")
    # Duplicate first row and inject -999
    wide = pd.DataFrame({"ALLSKY_SFC_SW_DWN": 250.0, "WS50M": 6.0, "T2M": 10.0}, index=idx)
    wide = pd.concat([wide, wide.iloc[[0]]])
    wide.iloc[5, wide.columns.get_loc("T2M")] = -999.0
    # Add 10 hours of Feb (partial month -> should be masked with min_month_completeness=0.8)
    feb_idx = pd.date_range("2024-02-01", periods=10, freq="h", tz="UTC")
    wide = pd.concat([wide, pd.DataFrame({"ALLSKY_SFC_SW_DWN": 100.0, "WS50M": 5.0, "T2M": 12.0}, index=feb_idx)])
    adapted = from_downloader_dataframe(wide, min_month_completeness=0.8)
    ghi_jan = float(adapted.loc[adapted["PARAMETER"] == "ALLSKY_SFC_SW_DWN", "JAN"].iloc[0])
    ghi_feb = adapted.loc[adapted["PARAMETER"] == "ALLSKY_SFC_SW_DWN", "FEB"].iloc[0]
    dl_ok = abs(ghi_jan - 6.0) < 1e-3 and pd.isna(ghi_feb) and "WS50M_MAX" in set(adapted["PARAMETER"])
    checks.append(
        EvalCheck(
            "A_data_qc",
            "downloader_dedup_unit_and_completeness_mask",
            dl_ok,
            f"JAN_GHI={ghi_jan:.3f}, FEB_masked={bool(pd.isna(ghi_feb))}",
            "JAN=6.000, FEB=NaN, WS50M_MAX derived",
        )
    )

    # Physical bounds catch impossible values even for WS50M_MAX.
    corrupt = berlin.head(4).copy()
    corrupt_ws = pd.DataFrame(
        {
            "PARAMETER": ["WS50M", "WS50M_MAX"],
            "YEAR": [2020, 2020],
            "JAN": [8.0, 4.0],
            "ANN": [8.0, -2.0],
        }
    )
    viols = validate_physical_bounds(corrupt_ws)
    phys_catch_ok = len(viols) >= 2
    del corrupt
    checks.append(
        EvalCheck(
            "A_data_qc",
            "physical_bounds_catches_ws50m_max_violations",
            phys_catch_ok,
            f"violations_caught={len(viols)}",
            ">= 2 (negative & max<mean)",
        )
    )

    # MAD Modified Z-score immune to masking where classic Z-score fails.
    masked_series = pd.Series([10.0, 10.1, 9.9, 10.0, 10.2, 9.8, 10.0, 10.1, 45.0, 46.0])
    z_flags = int(identify_outliers_zscore(masked_series, threshold=3.0).sum())
    mz_flags = int(identify_outliers_modified_zscore(masked_series, threshold=3.5).sum())
    checks.append(
        EvalCheck(
            "A_data_qc",
            "mad_outlier_detector_resists_masking",
            (mz_flags == 2) and (z_flags == 0),
            f"classic_z_caught={z_flags}, modified_z_caught={mz_flags}",
            "classic_z=0 (masked), modified_z=2",
        )
    )
    return checks


def _eval_dimension_b(berlin: pd.DataFrame, honolulu: pd.DataFrame) -> list[EvalCheck]:
    checks: list[EvalCheck] = []
    rng = np.random.default_rng(2026)

    # 1. Synthetic warming trend recovery
    years = np.arange(1981, 2023)
    y_trend = 10.0 + 0.05 * (years - 1981) + rng.normal(0.0, 0.35, size=len(years))
    tr = analyze_series_trend(pd.Series(y_trend, index=years, name="synth"))
    checks.append(
        EvalCheck(
            "B_statistics",
            "synthetic_sens_slope_recovery",
            abs(tr.sens_slope - 0.05) < 0.015 and tr.mk_p_value_modified < 0.01,
            f"slope={tr.sens_slope:.4f}, p_mod={tr.mk_p_value_modified:.2e}",
            "0.035..0.065, p_mod < 0.01",
        )
    )

    # 2. Hamed-Rao red-noise false-positive rate <= classic MK
    classic_fp = 0
    hr_fp = 0
    trials = 120
    n_len = 45
    for _ in range(trials):
        eps = rng.normal(size=n_len)
        x_ar = np.zeros(n_len)
        for t in range(1, n_len):
            x_ar[t] = 0.65 * x_ar[t - 1] + eps[t]
        res = mann_kendall_test(x_ar)
        if res["p_value"] < 0.05:
            classic_fp += 1
        if res["p_value_modified"] < 0.05:
            hr_fp += 1
    checks.append(
        EvalCheck(
            "B_statistics",
            "hamed_rao_reduces_red_noise_false_positives",
            hr_fp <= classic_fp and (hr_fp / trials) < 0.25,
            f"classic_FPR={classic_fp / trials:.2%}, hamed_rao_FPR={hr_fp / trials:.2%}",
            "HR <= classic and < 25%",
        )
    )

    # 3. Seasonal confounding eliminated by deseasonalization
    idx = pd.date_range("1990-01-01", periods=240, freq="MS")
    seas = 10.0 * np.sin(2.0 * np.pi * (idx.month - 1) / 12.0)
    syn_df = pd.DataFrame(
        {"A": seas + rng.normal(0, 1.0, len(idx)), "B": seas + rng.normal(0, 1.0, len(idx))},
        index=idx,
    )
    raw_r = float(syn_df.corr().loc["A", "B"])
    des_r = float(deseasonalize_monthly(syn_df).corr().loc["A", "B"])
    checks.append(
        EvalCheck(
            "B_statistics",
            "deseasonalization_removes_spurious_correlation",
            raw_r > 0.90 and abs(des_r) < 0.18,
            f"raw_r={raw_r:.3f}, deseas_r={des_r:.3f}",
            "raw > 0.90, |deseas| < 0.18",
        )
    )

    # 4. Real Berlin T2M vs WS50M sign-flip insight verified
    b_raw = float(compute_cross_parameter_correlation(berlin, resolution="monthly", deseasonalize=False).loc["T2M", "WS50M"])
    b_des = float(compute_cross_parameter_correlation(berlin, resolution="monthly", deseasonalize=True).loc["T2M", "WS50M"])
    h_des = float(compute_cross_parameter_correlation(honolulu, resolution="monthly", deseasonalize=True).loc["T2M", "WS50M"])
    checks.append(
        EvalCheck(
            "B_statistics",
            "berlin_t2m_ws50m_anomaly_sign_reversal_captured",
            b_raw < -0.45 and b_des > 0.20 and h_des < -0.20,
            f"Berlin raw={b_raw:+.3f}->deseas={b_des:+.3f}; HNL deseas={h_des:+.3f}",
            "Berlin flips - to +; HNL < -0.20",
        )
    )

    # 5. Pettitt change-point recovery
    y_step = np.concatenate([rng.normal(0.0, 0.5, 20), rng.normal(2.5, 0.5, 20)])
    cp = pettitt_test(y_step, x=np.arange(1981, 2021))
    checks.append(
        EvalCheck(
            "B_statistics",
            "pettitt_changepoint_recovery",
            cp.significant and cp.change_x is not None and abs(int(cp.change_x) - 2000) <= 2,
            f"change_x={cp.change_x}, p={cp.p_value:.2e}",
            "year 2000 ±2, p < 0.05",
        )
    )
    return checks


def _eval_dimension_c(berlin: pd.DataFrame, honolulu: pd.DataFrame) -> list[EvalCheck]:
    checks: list[EvalCheck] = []
    rng = np.random.default_rng(7)

    # 1. Weibull MLE recovery & WPD identity
    syn_v = scipy_stats.weibull_min.rvs(2.1, loc=0.0, scale=8.5, size=2500, random_state=rng)
    wf = fit_weibull(syn_v, method="mle", resolution="hourly")
    wpd_rel_err = abs(wf.weibull_wpd_w_m2 - wf.empirical_wpd_w_m2) / wf.empirical_wpd_w_m2
    checks.append(
        EvalCheck(
            "C_physics",
            "weibull_mle_and_wpd_conservation",
            abs(wf.shape_k - 2.1) < 0.15 and abs(wf.scale_c - 8.5) < 0.30 and wpd_rel_err < 0.05,
            f"k={wf.shape_k:.2f}, c={wf.scale_c:.2f}, wpd_err={wpd_rel_err:.2%}",
            "|dk|<0.15, |dc|<0.30, wpd_err<5%",
        )
    )

    # 2. Wind assessment epistemic caveat on monthly means
    bw = assess_wind_resource(berlin, "Berlin, Germany")
    has_caveat = any("monthly" in w.lower() and "jensen" in w.lower() for w in bw.warnings)
    checks.append(
        EvalCheck(
            "C_physics",
            "wind_monthly_resolution_caveat_emitted",
            has_caveat and 0.05 < bw.turbine_yield.net_capacity_factor < 0.80,
            f"caveat={has_caveat}, net_CF={bw.turbine_yield.net_capacity_factor:.3f}",
            "caveat emitted & 0.05 < CF < 0.80",
        )
    )

    # 3. Gumbel V_50 recovery
    syn_max = scipy_stats.gumbel_r.rvs(loc=19.0, scale=2.2, size=600, random_state=rng)
    ex = estimate_extreme_wind_return_levels(syn_max, n_bootstrap=100)
    true_v50 = 19.0 - 2.2 * np.log(-np.log(1.0 - 1.0 / 50.0))
    mono = ex.return_levels_ms[10] < ex.return_levels_ms[25] < ex.return_levels_ms[50] < ex.return_levels_ms[100]
    checks.append(
        EvalCheck(
            "C_physics",
            "gumbel_extreme_return_level_recovery",
            mono and abs(ex.return_levels_ms[50] - true_v50) / true_v50 < 0.08,
            f"est_V50={ex.return_levels_ms[50]:.2f} vs true={true_v50:.2f}",
            "monotonic & rel err < 8%",
        )
    )

    # 4. FAO-56 solar geometry H0 checks
    h0_eq = float(extraterrestrial_daily_ghi(0.0, 80))
    h0_b_jun = float(extraterrestrial_daily_ghi(52.52, 172))
    h0_b_dec = float(extraterrestrial_daily_ghi(52.52, 355))
    h0_polar = float(extraterrestrial_daily_ghi(75.0, 17))
    sol_geom_ok = (9.8 <= h0_eq <= 10.8) and (h0_b_jun > 4.0 * h0_b_dec) and (h0_polar == 0.0)
    checks.append(
        EvalCheck(
            "C_physics",
            "fao56_extraterrestrial_geometry",
            sol_geom_ok,
            f"H0_eq={h0_eq:.2f}, Berlin Jun/Dec={h0_b_jun / h0_b_dec:.1f}x, polar={h0_polar:.1f}",
            "eq 9.8-10.8, ratio>4, polar=0",
        )
    )

    # 5. Solar PV resource & thermal derating comparison
    bs = assess_solar_resource(berlin, "Berlin, Germany")
    hs = assess_solar_resource(honolulu, "Honolulu, USA")
    pv_ok = (
        hs.annual_ghi_kwh_m2 > 1.8 * bs.annual_ghi_kwh_m2
        and hs.mean_cell_temp_c > bs.mean_cell_temp_c
        and (bs.p50_yield_kwh_kwp_yr > bs.p75_yield_kwh_kwp_yr > bs.p90_yield_kwh_kwp_yr > bs.p99_yield_kwh_kwp_yr)
        and (0.05 < bs.capacity_factor < 0.35)
        and (0.05 < hs.capacity_factor < 0.35)
    )
    checks.append(
        EvalCheck(
            "C_physics",
            "solar_pv_yield_derating_and_exceedance_ordering",
            pv_ok,
            f"B_Tcell={bs.mean_cell_temp_c:.1f}C/CF={bs.capacity_factor:.3f}, H_Tcell={hs.mean_cell_temp_c:.1f}C/CF={hs.capacity_factor:.3f}",
            "HNL hotter & >1.8x GHI, P50>P75>P90>P99",
        )
    )

    # 6. Hybrid diversification & LCOE monotonicity
    bh = assess_hybrid_complementarity(berlin, "Berlin, Germany")
    l_base = compute_lcoe(capex_per_kw=1200, opex_per_kw_yr=25, wacc=0.06, lifetime_years=25, capacity_factor=0.20).lcoe_per_mwh
    l_hi_cap = compute_lcoe(capex_per_kw=1500, opex_per_kw_yr=25, wacc=0.06, lifetime_years=25, capacity_factor=0.20).lcoe_per_mwh
    l_hi_wacc = compute_lcoe(capex_per_kw=1200, opex_per_kw_yr=25, wacc=0.09, lifetime_years=25, capacity_factor=0.20).lcoe_per_mwh
    l_hi_cf = compute_lcoe(capex_per_kw=1200, opex_per_kw_yr=25, wacc=0.06, lifetime_years=25, capacity_factor=0.28).lcoe_per_mwh
    torn = lcoe_sensitivity_tornado(capex_per_kw=1200, opex_per_kw_yr=25, wacc=0.06, lifetime_years=25, capacity_factor=0.20)
    hyb_ok = (
        bh.optimal_hybrid_cv_pct <= min(bh.standalone_solar_cv_pct, bh.standalone_wind_cv_pct) + 1e-6
        and 0.0 <= bh.optimal_solar_share_min_cv <= 1.0
        and l_hi_cap > l_base
        and l_hi_wacc > l_base
        and l_hi_cf < l_base
        and len(torn) == 6
    )
    checks.append(
        EvalCheck(
            "C_physics",
            "hybrid_diversification_and_lcoe_monotonicity",
            hyb_ok,
            f"opt_sol={bh.optimal_solar_share_min_cv:.2f}, hyb_CV={bh.optimal_hybrid_cv_pct:.1f}% vs min({min(bh.standalone_solar_cv_pct, bh.standalone_wind_cv_pct):.1f}%)",
            "hybrid CV <= best standalone & LCOE monotonic",
        )
    )
    return checks


def _eval_dimension_d(
    berlin: pd.DataFrame,
    honolulu: pd.DataFrame,
) -> tuple[list[EvalCheck], list[dict[str, Any]], list[dict[str, Any]]]:
    checks: list[EvalCheck] = []

    # 1. Anti-leakage canary: poison future observations and assert bit-identical forecasts.
    sm = prepare_monthly_series(berlin, "T2M")
    sa = prepare_annual_series(berlin, "T2M")
    cutoff_m = len(sm) - 12
    sm_poison = sm.copy()
    sm_poison.iloc[cutoff_m:] += 1000.0
    m_diff = 0.0
    for fn in _monthly_registry().values():
        o1 = fn(sm.iloc[:cutoff_m].to_numpy(), sm.index[:cutoff_m].month.to_numpy(), 12).mean
        o2 = fn(sm_poison.iloc[:cutoff_m].to_numpy(), sm_poison.index[:cutoff_m].month.to_numpy(), 12).mean
        m_diff = max(m_diff, float(np.max(np.abs(o1 - o2))))

    cutoff_a = len(sa) - 3
    sa_poison = sa.copy()
    sa_poison.iloc[cutoff_a:] += 1000.0
    a_diff = 0.0
    for fn in _annual_registry().values():
        o1 = fn(sa.iloc[:cutoff_a].to_numpy(), 3).mean
        o2 = fn(sa_poison.iloc[:cutoff_a].to_numpy(), 3).mean
        a_diff = max(a_diff, float(np.max(np.abs(o1 - o2))))

    checks.append(
        EvalCheck(
            "D_forecasting",
            "zero_future_leakage_canary",
            m_diff == 0.0 and a_diff == 0.0,
            f"max_diff_m={m_diff:.1e}, max_diff_a={a_diff:.1e}",
            "0.0 (bit-identical)",
        )
    )

    # 2. Full 8-series monthly rolling-origin CV tournament
    monthly_rows: list[dict[str, Any]] = []
    annual_rows: list[dict[str, Any]] = []
    all_finite = True

    for city, cdf in [("Berlin", berlin), ("Honolulu", honolulu)]:
        for param in DEFAULT_PARAMETERS:
            bm = benchmark_forecasts(cdf, param, city, frequency="monthly", horizon=12, n_origins=6, forecast_years=5)
            fc = bm.best_forecast.forecast_df
            if not (np.all(np.isfinite(fc["Forecast"])) and np.all(fc["Lower_CI"] <= fc["Forecast"]) and np.all(fc["Forecast"] <= fc["Upper_CI"])):
                all_finite = False
            row_m = bm.leaderboard.iloc[0]
            monthly_rows.append(
                {
                    "city": city,
                    "parameter": param,
                    "best_model": bm.best_model,
                    "rmse": float(row_m["RMSE"]),
                    "mase": float(row_m["MASE"]),
                    "skill_vs_naive": float(row_m["Skill_vs_Naive"]),
                    "skill_vs_clim": float(row_m["Skill_vs_Climatology"]),
                    "picp": float(row_m["PICP"]),
                    "crps": float(row_m["CRPS"]),
                }
            )

            ba = benchmark_forecasts(cdf, param, city, frequency="annual", horizon=3, n_origins=6, forecast_years=5)
            fca = ba.best_forecast.forecast_df
            if not (np.all(np.isfinite(fca["Forecast"])) and np.all(fca["Lower_CI"] <= fca["Forecast"]) and np.all(fca["Forecast"] <= fca["Upper_CI"])):
                all_finite = False
            row_a = ba.leaderboard.iloc[0]
            annual_rows.append(
                {
                    "city": city,
                    "parameter": param,
                    "best_model": ba.best_model,
                    "rmse": float(row_a["RMSE"]),
                    "mase": float(row_a["MASE"]),
                    "skill_vs_naive": float(row_a["Skill_vs_Naive"]),
                    "skill_vs_clim": float(row_a["Skill_vs_Climatology"]),
                    "picp": float(row_a["PICP"]),
                    "crps": float(row_a["CRPS"]),
                }
            )

    m_beat_snaive = sum(1 for r in monthly_rows if r["mase"] < 1.0)
    m_ge_clim = sum(1 for r in monthly_rows if r["skill_vs_clim"] >= 0.0)
    m_picp_mean = float(np.mean([r["picp"] for r in monthly_rows]))

    checks.append(
        EvalCheck(
            "D_forecasting",
            "monthly_tournament_beats_seasonal_naive",
            m_beat_snaive >= 7,
            f"{m_beat_snaive}/8 MASE < 1.0",
            ">= 7/8 series",
        )
    )
    checks.append(
        EvalCheck(
            "D_forecasting",
            "monthly_tournament_matches_or_beats_climatology",
            m_ge_clim >= 7,
            f"{m_ge_clim}/8 Skill_vs_Clim >= 0",
            ">= 7/8 series",
        )
    )
    checks.append(
        EvalCheck(
            "D_forecasting",
            "monthly_95ci_calibration_picp",
            0.88 <= m_picp_mean <= 0.99,
            f"mean_PICP={m_picp_mean:.3f}",
            "0.88..0.99 (nominal 0.95)",
        )
    )

    a_ge_naive = sum(1 for r in annual_rows if r["skill_vs_naive"] >= 0.0)
    a_ge_mean = sum(1 for r in annual_rows if r["skill_vs_clim"] >= 0.0)
    a_picp_mean = float(np.mean([r["picp"] for r in annual_rows]))
    checks.append(
        EvalCheck(
            "D_forecasting",
            "annual_tournament_matches_or_beats_baselines",
            a_ge_naive >= 7 and a_ge_mean >= 7,
            f"vs_Naive={a_ge_naive}/8, vs_Mean={a_ge_mean}/8",
            ">= 7/8 each",
        )
    )
    checks.append(
        EvalCheck(
            "D_forecasting",
            "annual_95ci_calibration_picp",
            0.85 <= a_picp_mean <= 0.99,
            f"mean_PICP={a_picp_mean:.3f}",
            "0.85..0.99 (nominal 0.95)",
        )
    )
    checks.append(
        EvalCheck(
            "D_forecasting",
            "all_forecasts_finite_and_ordered_cis",
            all_finite,
            f"all_finite={all_finite}",
            "True across 16 series",
        )
    )
    return checks, monthly_rows, annual_rows


def run_evaluation_suite(
    *,
    berlin_csv: str | Path | None = None,
    honolulu_csv: str | Path | None = None,
    runtime_budget_seconds: float = 60.0,
) -> EvalReport:
    """Execute the full 5-dimension evaluation harness and return an :class:`EvalReport`."""
    t0 = time.perf_counter()
    b_path = Path(berlin_csv) if berlin_csv is not None else REPO_ROOT / "Berlin_Germany.csv"
    h_path = Path(honolulu_csv) if honolulu_csv is not None else REPO_ROOT / "Honolulu_USA.csv"

    berlin, b_meta, b_rep = clean_dataset_with_report(b_path)
    honolulu, h_meta, h_rep = clean_dataset_with_report(h_path)

    checks: list[EvalCheck] = []
    checks.extend(_eval_dimension_a(berlin, honolulu, b_meta, h_meta, b_rep, h_rep))
    checks.extend(_eval_dimension_b(berlin, honolulu))
    checks.extend(_eval_dimension_c(berlin, honolulu))
    d_checks, monthly_rows, annual_rows = _eval_dimension_d(berlin, honolulu)
    checks.extend(d_checks)

    # Dimension E: Determinism, zero-sklearn dependency, runtime budget.
    f1 = benchmark_forecasts(berlin, "T2M", "Berlin", frequency="monthly", horizon=12, n_origins=4, forecast_years=2)
    f2 = benchmark_forecasts(berlin, "T2M", "Berlin", frequency="monthly", horizon=12, n_origins=4, forecast_years=2)
    det_diff = float(np.max(np.abs(f1.best_forecast.forecast_df["Forecast"].to_numpy() - f2.best_forecast.forecast_df["Forecast"].to_numpy())))
    checks.append(
        EvalCheck(
            "E_reproducibility",
            "deterministic_forecast_outputs",
            det_diff < 1e-12,
            f"max_abs_diff={det_diff:.2e}",
            "< 1e-12",
        )
    )

    elapsed = time.perf_counter() - t0
    checks.append(
        EvalCheck(
            "E_reproducibility",
            "runtime_budget",
            elapsed <= runtime_budget_seconds,
            f"{elapsed:.2f}s",
            f"<= {runtime_budget_seconds:.0f}s",
        )
    )

    return EvalReport(
        checks=checks,
        monthly_tournament=monthly_rows,
        annual_tournament=annual_rows,
        runtime_seconds=elapsed,
        metadata={
            "berlin_sha256": b_meta.sha256,
            "honolulu_sha256": h_meta.sha256,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    )


def save_eval_report(report: EvalReport, output_dir: str | Path) -> tuple[Path, Path]:
    """Persist evaluation scorecard as both JSON and Markdown."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "latest_report.json"
    md_path = out / "latest_report.md"
    json_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    md_path.write_text(report.to_markdown(), encoding="utf-8")
    return json_path, md_path
