"""Reproducible research report export (JSON, Markdown, CSV) with SHA-256 provenance."""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy

from solar_wind.analysis import (
    available_parameters,
    compute_annual_trends,
    compute_cross_parameter_correlation_report,
    compute_parameter_summary,
)
from solar_wind.cleaning import clean_dataset_with_report
from solar_wind.forecasting import benchmark_forecasts
from solar_wind.hybrid import assess_hybrid_complementarity
from solar_wind.solar import assess_solar_resource
from solar_wind.wind import assess_wind_resource


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(float(obj)) else round(float(obj), 6)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def generate_research_report(
    csv_path: str | Path,
    city: str,
    output_dir: str | Path,
    *,
    run_tournaments: bool = True,
    forecast_years: int = 5,
    n_origins: int = 6,
) -> dict[str, Any]:
    """Generate a reproducible Master's-level research bundle (JSON, Markdown, CSVs)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    df, meta, qc = clean_dataset_with_report(csv_path)
    params = available_parameters(df)
    summary_df = compute_parameter_summary(df, parameters=params)
    trends_df = compute_annual_trends(df, parameters=params)

    summary_df.to_csv(out / "parameter_summary.csv", index=False)
    trends_df.to_csv(out / "annual_trends.csv", index=False)

    corr_raw = compute_cross_parameter_correlation_report(df, resolution="monthly", parameters=params, deseasonalize=False)
    corr_des = compute_cross_parameter_correlation_report(df, resolution="monthly", parameters=params, deseasonalize=True)
    corr_raw.corr.to_csv(out / "corr_monthly_raw.csv")
    corr_des.corr.to_csv(out / "corr_monthly_deseasonalized.csv")
    corr_des.q_values_fdr.to_csv(out / "corr_monthly_deseas_fdr_q.csv")

    wind_info: dict[str, Any] | None = None
    solar_info: dict[str, Any] | None = None
    hybrid_info: dict[str, Any] | None = None
    caveats: list[str] = list(qc.warnings)

    if "WS50M" in params:
        wind = assess_wind_resource(df, city)
        wind.monthly_profile.to_csv(out / "wind_monthly_profile.csv", index=False)
        caveats.extend(wind.warnings)
        wind_info = {
            "hub_height_m": wind.hub_height_m,
            "mean_air_density_kg_m3": wind.mean_air_density_kg_m3,
            "mean_ws_ref_ms": wind.mean_ws_ref_ms,
            "mean_ws_hub_ms": wind.mean_ws_hub_ms,
            "weibull_k_ref": wind.weibull_ref.shape_k,
            "weibull_c_ref": wind.weibull_ref.scale_c,
            "wpd_ref_w_m2": wind.weibull_ref.weibull_wpd_w_m2,
            "wpd_hub_w_m2": wind.weibull_hub.weibull_wpd_w_m2,
            "turbine_name": wind.turbine_yield.turbine_name,
            "net_aep_mwh": wind.turbine_yield.net_aep_mwh,
            "net_capacity_factor": wind.turbine_yield.net_capacity_factor,
            "v50_return_ms": wind.extreme_wind.return_levels_ms.get(50) if wind.extreme_wind else None,
            "iec_class_estimate": wind.extreme_wind.iec_wind_class_estimate if wind.extreme_wind else None,
        }

    if "ALLSKY_SFC_SW_DWN" in params:
        try:
            solar = assess_solar_resource(df, city)
            solar.monthly_profile.to_csv(out / "solar_monthly_profile.csv", index=False)
            solar.annual_yields.to_csv(out / "solar_annual_yields.csv", index=False)
            caveats.extend(solar.warnings)
            solar_info = {
                "latitude_deg": solar.latitude_deg,
                "optimal_tilt_deg": solar.optimal_tilt_deg,
                "annual_ghi_kwh_m2": solar.annual_ghi_kwh_m2,
                "annual_poa_opt_kwh_m2": solar.annual_poa_opt_kwh_m2,
                "tilt_gain_pct": solar.tilt_gain_pct,
                "mean_clearness_kt": solar.mean_clearness_index_kt,
                "mean_cell_temp_c": solar.mean_cell_temp_c,
                "performance_ratio": solar.performance_ratio,
                "p50_yield_kwh_kwp_yr": solar.p50_yield_kwh_kwp_yr,
                "p90_yield_kwh_kwp_yr": solar.p90_yield_kwh_kwp_yr,
                "capacity_factor": solar.capacity_factor,
            }
        except ValueError as exc:
            caveats.append(f"Solar assessment skipped: {exc}")

    if {"WS50M", "ALLSKY_SFC_SW_DWN"}.issubset(set(params)):
        try:
            comp = assess_hybrid_complementarity(df, city)
            comp.mix_sweep.to_csv(out / "hybrid_mix_sweep.csv", index=False)
            hybrid_info = {
                "raw_pearson_r": comp.raw_pearson_r,
                "deseasonalized_pearson_r": comp.deseasonalized_pearson_r,
                "beluco_time_index_kt": comp.beluco_time_index_kt,
                "optimal_solar_share_min_cv": comp.optimal_solar_share_min_cv,
                "standalone_solar_cv_pct": comp.standalone_solar_cv_pct,
                "standalone_wind_cv_pct": comp.standalone_wind_cv_pct,
                "optimal_hybrid_cv_pct": comp.optimal_hybrid_cv_pct,
                "variance_reduction_vs_best_pct": comp.variance_reduction_vs_best_pct,
                "solar_deficit_months_max": comp.solar_deficit_months_max,
                "wind_deficit_months_max": comp.wind_deficit_months_max,
                "hybrid_deficit_months_max": comp.hybrid_deficit_months_max,
            }
        except ValueError as exc:
            caveats.append(f"Hybrid assessment skipped: {exc}")

    tournament_records: list[dict[str, Any]] = []
    if run_tournaments:
        for param in params:
            for freq, hz in [("monthly", 12), ("annual", 3)]:
                try:
                    bm = benchmark_forecasts(
                        df,
                        param,
                        city,
                        frequency=freq,  # type: ignore[arg-type]
                        horizon=hz,
                        n_origins=n_origins,
                        forecast_years=forecast_years,
                    )
                    best = bm.leaderboard.iloc[0]
                    tournament_records.append(
                        {
                            "parameter": param,
                            "frequency": freq,
                            "best_model": bm.best_model,
                            "rmse": float(best["RMSE"]),
                            "mae": float(best["MAE"]),
                            "mase": float(best["MASE"]),
                            "skill_vs_naive": float(best["Skill_vs_Naive"]),
                            "skill_vs_climatology": float(best["Skill_vs_Climatology"]),
                            "picp": float(best["PICP"]),
                            "crps": float(best["CRPS"]),
                        }
                    )
                except ValueError as exc:
                    caveats.append(f"Forecast tournament skipped for {param} ({freq}): {exc}")
        if tournament_records:
            pd.DataFrame(tournament_records).to_csv(out / "forecast_tournament.csv", index=False)

    payload: dict[str, Any] = {
        "city": city,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": {
            "source_file": str(Path(csv_path).name),
            "source_sha256": meta.sha256,
            "latitude": meta.latitude,
            "longitude": meta.longitude,
            "elevation_m": meta.elevation_m,
            "date_range": meta.date_range,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "quality_control": qc.to_dict(),
        "wind_assessment": wind_info,
        "solar_assessment": solar_info,
        "hybrid_complementarity": hybrid_info,
        "forecast_tournaments": tournament_records,
        "caveats": list(dict.fromkeys(caveats)),
    }
    (out / "summary.json").write_text(json.dumps(_json_safe(payload), indent=2), encoding="utf-8")

    # Write clean human-readable Markdown report.
    md_lines = [
        f"# Renewable Energy & Climate Research Report — {city}",
        "",
        f"- **Generated (UTC):** {payload['generated_at_utc']}",
        f"- **Source:** `{meta.source_name}` (SHA-256: `{meta.sha256[:16]}…`)" if meta.sha256 else f"- **Source:** `{meta.source_name}`",
        f"- **Coordinates:** lat `{meta.latitude}`, lon `{meta.longitude}`, elev `{meta.elevation_m} m`",
        f"- **Date Range:** {meta.date_range}",
        f"- **QA/QC Gate:** {'PASS' if qc.passed else 'FAIL'} ({len(qc.physical_violations)} physical violations, {len(qc.ann_discrepancies)} ANN mismatches)",
        "",
        "## 1. Annual & Seasonal Summary",
        "",
        summary_df.round(3).to_markdown(index=False) if not summary_df.empty else "_No data._",
        "",
        "## 2. Trend & Change-Point Analysis (Hamed-Rao MK, Sen's Slope, OLS-HAC, Pettitt)",
        "",
        trends_df.round(4).to_markdown(index=False) if not trends_df.empty else "_Insufficient data._",
        "",
    ]

    if wind_info:
        md_lines += [
            "## 3. Wind Resource Assessment",
            "",
            f"- Hub height: **{wind_info['hub_height_m']:.0f} m** | Mean air density: **{wind_info['mean_air_density_kg_m3']:.3f} kg/m³**",
            f"- Mean wind: **{wind_info['mean_ws_ref_ms']:.2f} m/s** (50 m) → **{wind_info['mean_ws_hub_ms']:.2f} m/s** (hub)",
            f"- Weibull MLE (50 m): `k = {wind_info['weibull_k_ref']:.2f}`, `c = {wind_info['weibull_c_ref']:.2f} m/s`, `WPD = {wind_info['wpd_ref_w_m2']:.0f} W/m²`",
            f"- Reference turbine `{wind_info['turbine_name']}`: Net AEP **{wind_info['net_aep_mwh']:.0f} MWh/yr**, Net CF **{wind_info['net_capacity_factor'] * 100:.1f}%**",
            f"- Extreme wind Gumbel `V_50`: **{wind_info['v50_return_ms']:.1f} m/s** ({wind_info['iec_class_estimate']})" if wind_info["v50_return_ms"] else "",
            "",
        ]
    if solar_info:
        md_lines += [
            "## 4. Solar Resource & PV Yield Assessment",
            "",
            f"- Optimal fixed tilt: **{solar_info['optimal_tilt_deg']:.0f}°** (tilt gain **+{solar_info['tilt_gain_pct']:.1f}%**)",
            f"- Annual GHI: **{solar_info['annual_ghi_kwh_m2']:.0f} kWh/m²/yr** | POA: **{solar_info['annual_poa_opt_kwh_m2']:.0f} kWh/m²/yr** | Clearness `Kt = {solar_info['mean_clearness_kt']:.3f}`",
            f"- NOCT cell temp (POA-weighted): **{solar_info['mean_cell_temp_c']:.1f} °C** | PR: **{solar_info['performance_ratio'] * 100:.1f}%** | CF: **{solar_info['capacity_factor'] * 100:.1f}%**",
            f"- Bankable yields: **P50 = {solar_info['p50_yield_kwh_kwp_yr']:.0f}**, **P90 = {solar_info['p90_yield_kwh_kwp_yr']:.0f} kWh/kWp/yr**",
            "",
        ]
    if hybrid_info:
        md_lines += [
            "## 5. Hybrid Solar–Wind Complementarity",
            "",
            f"- Raw Pearson `r = {hybrid_info['raw_pearson_r']:+.3f}` | Deseasonalized anomaly `r = {hybrid_info['deseasonalized_pearson_r']:+.3f}` | Phase index `κ_t = {hybrid_info['beluco_time_index_kt']:.2f}`",
            f"- Optimal min-CV mix: **{hybrid_info['optimal_solar_share_min_cv'] * 100:.0f}% Solar / {(1 - hybrid_info['optimal_solar_share_min_cv']) * 100:.0f}% Wind**",
            f"- Monthly CV: Solar **{hybrid_info['standalone_solar_cv_pct']:.1f}%**, Wind **{hybrid_info['standalone_wind_cv_pct']:.1f}%** → Hybrid **{hybrid_info['optimal_hybrid_cv_pct']:.1f}%** (variance reduction **{hybrid_info['variance_reduction_vs_best_pct']:.1f}%**)",
            "",
        ]
    if tournament_records:
        md_lines += [
            "## 6. Rolling-Origin CV Forecasting Tournament",
            "",
            pd.DataFrame(tournament_records).round(3).to_markdown(index=False),
            "",
        ]
    md_lines += ["## Methodological Caveats & Limitations", ""]
    for c in payload["caveats"]:
        md_lines.append(f"- {c}")
    md_lines.append("")
    (out / "report.md").write_text("\n".join(md_lines), encoding="utf-8")
    return payload
