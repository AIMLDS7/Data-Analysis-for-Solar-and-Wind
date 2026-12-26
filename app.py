"""Streamlit dashboard for Master's-level Solar & Wind Climate & Energy Analytics."""

from __future__ import annotations

import io
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from solar_wind.analysis import (  # noqa: E402
    available_parameters,
    compare_city_summaries_statistical,
    compute_annual_trends,
    compute_parameter_summary,
    extrapolate_wind_speed,
)
from solar_wind.cleaning import (  # noqa: E402
    OutlierMethod,
    clean_dataset_with_report,
    flag_outliers,
)
from solar_wind.constants import (  # noqa: E402
    DEFAULT_PARAMETERS,
    EXTREME_PARAMETERS,
    NASA_POWER_CITIES,
    SAMPLE_CITY_FILES,
    get_param_label,
)
from solar_wind.forecasting import (  # noqa: E402
    BenchmarkSummary,
    benchmark_forecasts,
)
from solar_wind.hybrid import (  # noqa: E402
    assess_hybrid_complementarity,
    compute_lcoe,
    lcoe_sensitivity_tornado,
)
from solar_wind.io import DatasetMetadata, fetch_nasa_power_monthly, to_monthly_wide  # noqa: E402
from solar_wind.plotting import (  # noqa: E402
    plot_annual_trend,
    plot_anomaly_bars,
    plot_city_annual_comparison,
    plot_city_monthly_boxplot,
    plot_city_monthly_heatmaps,
    plot_climatology_envelope,
    plot_cv_leaderboard,
    plot_forecast,
    plot_hybrid_complementarity,
    plot_lcoe_tornado,
    plot_raw_vs_deseasonalized_correlation,
    plot_solar_resource_profile,
    plot_weibull_and_extremes,
)
from solar_wind.solar import assess_solar_resource  # noqa: E402
from solar_wind.wind import REFERENCE_TURBINES, assess_wind_resource  # noqa: E402

st.set_page_config(
    page_title="Solar & Wind Climate Analytics",
    page_icon="☀️",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _load_sample_city(
    csv_path_str: str,
    remove_outliers_flag: bool,
    z_threshold: float,
    outlier_method: OutlierMethod,
) -> tuple[pd.DataFrame, DatasetMetadata]:
    df, meta, _ = clean_dataset_with_report(
        Path(csv_path_str),
        remove_outlier_rows=remove_outliers_flag,
        outlier_threshold=z_threshold,
        outlier_method=outlier_method,
    )
    return df, meta


@st.cache_data(show_spinner=False)
def _load_uploaded_city(
    file_bytes: bytes,
    filename: str,
    remove_outliers_flag: bool,
    z_threshold: float,
    outlier_method: OutlierMethod,
) -> tuple[pd.DataFrame, DatasetMetadata]:
    df, meta, _ = clean_dataset_with_report(
        io.BytesIO(file_bytes),
        filename=filename,
        remove_outlier_rows=remove_outliers_flag,
        outlier_threshold=z_threshold,
        outlier_method=outlier_method,
    )
    return df, meta


def _clean_fetched_nasa_city(
    raw_df: pd.DataFrame,
    metadata: DatasetMetadata,
    remove_outliers_flag: bool,
    z_threshold: float,
    outlier_method: OutlierMethod,
) -> tuple[pd.DataFrame, DatasetMetadata]:
    """Apply the dashboard QA/QC settings to an in-memory NASA POWER response."""
    source = io.StringIO(raw_df.to_csv(index=False))
    cleaned, _, _ = clean_dataset_with_report(
        source,
        filename="nasa_power_api.csv",
        remove_outlier_rows=remove_outliers_flag,
        outlier_threshold=z_threshold,
        outlier_method=outlier_method,
    )
    cleaned.attrs["solar_wind_metadata"] = metadata
    return cleaned, metadata


@st.cache_data(show_spinner=False)
def _run_tournament_cached(
    df: pd.DataFrame,
    parameter: str,
    city: str,
    frequency: str,
    horizon: int,
    n_origins: int,
    forecast_years: int,
    alpha: float,
) -> BenchmarkSummary:
    return benchmark_forecasts(
        df,
        parameter=parameter,
        city=city,
        frequency=frequency,  # type: ignore[arg-type]
        horizon=horizon,
        n_origins=n_origins,
        forecast_years=forecast_years,
        alpha=alpha,
    )


def _render_matplotlib(fig: plt.Figure | None) -> None:
    if fig is None:
        st.info("Not enough data available to render this chart.")
        return
    st.pyplot(fig)
    plt.close(fig)


def main() -> None:
    st.title("☀️ Solar & Wind Climate Analytics")
    st.caption(
        "Research-grade NASA POWER climatology, statistical trend & anomaly inference, "
        "wind/solar resource physics, hybrid complementarity, LCOE sensitivity, and "
        "leakage-free rolling-origin forecasting tournaments."
    )

    with st.sidebar:
        st.header("Data & QA/QC Controls")
        outlier_method_label = st.selectbox(
            "Outlier detector (per parameter)",
            options=["modified_zscore", "zscore", "iqr"],
            index=0,
            help="MAD Modified Z-score resists masking/swamping by extreme observations.",
        )
        outlier_mode = st.radio(
            "Outlier handling",
            options=[
                "Flag only (preserve continuity)",
                "Drop flagged rows (excl. WS50M_MAX)",
            ],
            index=0,
        )
        remove_outliers_flag = outlier_mode.startswith("Drop")
        default_thresh = 3.5 if outlier_method_label == "modified_zscore" else (1.5 if outlier_method_label == "iqr" else 3.0)
        z_threshold = st.slider("Threshold", min_value=1.5, max_value=4.5, value=default_thresh, step=0.25)

        st.divider()
        st.subheader("Wind Extrapolation & Turbine")
        turbine_name = st.selectbox("Reference turbine", options=list(REFERENCE_TURBINES.keys()), index=0)
        target_hub_m = st.slider("Target hub height (m)", min_value=50, max_value=150, value=100, step=10)
        shear_alpha = st.slider("Power-law shear (α)", min_value=0.05, max_value=0.35, value=0.143, step=0.005, format="%.3f")

        st.divider()
        st.subheader("Upload Custom City (Option B)")
        uploaded_files = st.file_uploader(
            "Add NASA monthly CSV or Downloader CSV/XLSX",
            type=["csv", "xlsx"],
            accept_multiple_files=True,
        )

        st.divider()
        st.subheader("Fetch from NASA POWER")
        st.caption(
            "Choose a preset or enter coordinates for a custom site. "
            "No API key is needed."
        )
        nasa_city_choice = st.selectbox(
            "NASA POWER location",
            options=[*NASA_POWER_CITIES, "Custom coordinates"],
            index=2,
            key="nasa_power_city_choice",
            help="Choose a named city, or use coordinates for another location.",
        )
        if nasa_city_choice == "Custom coordinates":
            st.caption("Custom sites are labeled by their coordinates.")
            coordinate_columns = st.columns(2)
            nasa_latitude = coordinate_columns[0].number_input(
                "Latitude",
                min_value=-90.0,
                max_value=90.0,
                value=0.0,
                step=0.1,
                format="%.4f",
                help="North is positive; south is negative.",
                key="nasa_power_custom_latitude",
            )
            nasa_longitude = coordinate_columns[1].number_input(
                "Longitude",
                min_value=-180.0,
                max_value=180.0,
                value=0.0,
                step=0.1,
                format="%.4f",
                help="East is positive; west is negative.",
                key="nasa_power_custom_longitude",
            )
            nasa_city_name = f"Custom site ({nasa_latitude:.4f}, {nasa_longitude:.4f})"
        else:
            nasa_city_name = nasa_city_choice
            nasa_latitude, nasa_longitude = NASA_POWER_CITIES[nasa_city_choice]
            st.caption(
                f"NASA POWER coordinates: {nasa_latitude:.4f}°, {nasa_longitude:.4f}°"
            )

        latest_complete_year = date.today().year - 1
        with st.form("nasa_power_fetch_form"):
            year_columns = st.columns(2)
            nasa_start_year = year_columns[0].number_input(
                "Start year",
                min_value=1981,
                max_value=latest_complete_year,
                value=1984,
                step=1,
                help="Solar radiation data starts in 1984. Meteorology is available from 1981.",
            )
            nasa_end_year = year_columns[1].number_input(
                "End year",
                min_value=1981,
                max_value=latest_complete_year,
                value=latest_complete_year,
                step=1,
                help="Use the latest complete year for a full January–December record.",
            )
            nasa_fetch_submitted = st.form_submit_button(
                "Fetch and add city",
                type="primary",
                use_container_width=True,
            )

        st.caption(
            "Fetched data joins the existing city selector and is kept for this browser session."
        )
        if st.button(
            "Clear fetched NASA cities",
            disabled=not bool(st.session_state.get("nasa_power_cities")),
            key="clear_nasa_power_cities",
        ):
            st.session_state["nasa_power_cities"] = {}

    nasa_fetch_submission: tuple[str, float, float, int, int] | None = None
    if nasa_fetch_submitted:
        nasa_fetch_submission = (
            str(nasa_city_name).strip(),
            float(nasa_latitude),
            float(nasa_longitude),
            int(nasa_start_year),
            int(nasa_end_year),
        )

    if "nasa_power_cities" not in st.session_state:
        st.session_state["nasa_power_cities"] = {}

    if nasa_fetch_submission is not None:
        city_name, latitude, longitude, start_year, end_year = nasa_fetch_submission
        if not city_name:
            st.sidebar.error("Enter a city name before fetching data.")
        elif start_year > end_year:
            st.sidebar.error("End year must be on or after start year.")
        else:
            try:
                with st.spinner(f"Fetching NASA POWER data for {city_name}..."):
                    raw_df, metadata = fetch_nasa_power_monthly(
                        city_name,
                        latitude,
                        longitude,
                        start_year=start_year,
                        end_year=end_year,
                        parameters=tuple(DEFAULT_PARAMETERS),
                    )
                city_key = f"{city_name} · NASA POWER"
                st.session_state["nasa_power_cities"][city_key] = {
                    "data": raw_df,
                    "metadata": metadata,
                }
                st.sidebar.success(
                    f"Added {city_name}: {metadata.date_range} "
                    f"({len(raw_df)} parameter-year records)."
                )
            except (RuntimeError, ValueError) as exc:
                st.sidebar.error(f"NASA POWER fetch failed: {exc}")

    datasets: dict[str, pd.DataFrame] = {}
    metadatas: dict[str, DatasetMetadata] = {}
    for city_name, path in SAMPLE_CITY_FILES.items():
        if path.exists():
            df_c, meta_c = _load_sample_city(str(path), remove_outliers_flag, z_threshold, outlier_method_label)  # type: ignore[arg-type]
            datasets[city_name] = df_c
            metadatas[city_name] = meta_c

    if uploaded_files:
        for uploaded in uploaded_files:
            label = Path(uploaded.name).stem.replace("_", " ")
            try:
                df_u, meta_u = _load_uploaded_city(
                    uploaded.getvalue(), uploaded.name, remove_outliers_flag, z_threshold, outlier_method_label  # type: ignore[arg-type]
                )
                datasets[label] = df_u
                metadatas[label] = meta_u
            except Exception as exc:
                st.sidebar.error(f"Could not load '{uploaded.name}': {exc}")

    for city_key, saved_city in st.session_state["nasa_power_cities"].items():
        try:
            df_nasa, meta_nasa = _clean_fetched_nasa_city(
                saved_city["data"],
                saved_city["metadata"],
                remove_outliers_flag,
                z_threshold,
                outlier_method_label,  # type: ignore[arg-type]
            )
            datasets[city_key] = df_nasa
            metadatas[city_key] = meta_nasa
        except Exception as exc:
            st.sidebar.error(f"Could not load NASA city '{city_key}': {exc}")

    if not datasets:
        st.error("No datasets loaded. Fetch a NASA POWER city or add a CSV/XLSX file in the sidebar.")
        return

    city_names = list(datasets.keys())
    tab_overview, tab_compare, tab_physics, tab_forecast, tab_integration = st.tabs(
        [
            "📊 Overview, Trends & QC",
            "🌍 Statistical Comparison",
            "⚡ Wind, Solar & Hybrid Physics",
            "📈 Forecasting Tournament",
            "🔌 Downloader Integration",
        ]
    )

    # Tab 1: Overview, Trends, Seasonal Confounding & QC
    with tab_overview:
        selected_city = st.selectbox("Select city", options=city_names, key="overview_city")
        city_df = datasets[selected_city]
        city_meta = metadatas[selected_city]
        city_params = available_parameters(city_df)

        st.caption(
            f"lat `{city_meta.latitude}` | lon `{city_meta.longitude}` | elev `{city_meta.elevation_m} m` | "
            f"SHA-256 `{(city_meta.sha256 or '')[:12]}`"
        )
        summary_df = compute_parameter_summary(city_df, parameters=city_params)
        kpi_map = {row["Parameter"]: row for _, row in summary_df.iterrows()}
        kpi_cards: list[tuple[str, str, str | None]] = []
        if "T2M" in kpi_map:
            kpi_cards.append(("Mean Temp (2m)", f"{kpi_map['T2M']['Annual Mean']:.2f} °C", None))
        if "WS50M" in kpi_map:
            ws50 = float(kpi_map["WS50M"]["Annual Mean"])
            ws_hub = float(extrapolate_wind_speed(ws50, target_height_m=target_hub_m, alpha=shear_alpha))
            kpi_cards.append(("Mean Wind (50m)", f"{ws50:.2f} m/s", None))
            kpi_cards.append(
                (f"Est. Wind ({target_hub_m}m)", f"{ws_hub:.2f} m/s", f"+{ws_hub - ws50:.2f}")
            )
        if "WS50M_MAX" in kpi_map:
            kpi_cards.append(("Mean Peak Wind", f"{kpi_map['WS50M_MAX']['Annual Mean']:.2f} m/s", None))
        if "ALLSKY_SFC_SW_DWN" in kpi_map:
            kpi_cards.append(
                ("Mean Solar GHI", f"{kpi_map['ALLSKY_SFC_SW_DWN']['Annual Mean']:.2f} kWh/m²/d", None)
            )

        for start in range(0, len(kpi_cards), 3):
            row_cards = kpi_cards[start : start + 3]
            columns = st.columns(len(row_cards))
            for column, (label, value, delta) in zip(columns, row_cards, strict=True):
                column.metric(label, value, delta=delta)

        selected_param = st.selectbox(
            "Parameter for trend & climatology charts",
            options=city_params,
            format_func=lambda p: f"{p} — {get_param_label(p)}",
            key="overview_param",
        )
        c_left, c_right = st.columns(2)
        with c_left:
            _render_matplotlib(plot_annual_trend(city_df, selected_param, selected_city))
        with c_right:
            _render_matplotlib(plot_climatology_envelope(city_df, selected_param, selected_city))
        _render_matplotlib(plot_anomaly_bars(city_df, selected_param, selected_city))

        st.subheader("Hamed-Rao Mann-Kendall, Sen's Slope & Pettitt Change-Point Tests")
        trends_df = compute_annual_trends(city_df, parameters=city_params)
        st.dataframe(trends_df.round(4), hide_index=True)

        st.subheader("Raw vs Deseasonalized Correlation (Exposing Seasonal Confounding)")
        _render_matplotlib(plot_raw_vs_deseasonalized_correlation(city_df, selected_city, parameters=city_params))

        with st.expander("Outlier Audit & Full Summary Table", expanded=False):
            st.dataframe(summary_df.round(3), hide_index=True)
            _, outlier_details = flag_outliers(
                city_df, threshold=z_threshold, exclude_parameters=EXTREME_PARAMETERS, method=outlier_method_label  # type: ignore[arg-type]
            )
            if outlier_details.empty:
                st.success(f"No outliers flagged with {outlier_method_label} (threshold={z_threshold:.2f}).")
            else:
                st.dataframe(outlier_details, hide_index=True)

    # Tab 2: Period-Aligned Statistical Comparison
    with tab_compare:
        if len(city_names) < 2:
            st.info("Upload a second city in the sidebar to compare.")
        else:
            c1, c2 = st.columns(2)
            city_a = c1.selectbox("City A", options=city_names, index=0, key="cmp_city_a")
            city_b = c2.selectbox("City B", options=city_names, index=1, key="cmp_city_b")
            align_overlap = st.checkbox("Align to overlapping years (eliminates period-shift bias)", value=True)
            df_a, df_b = datasets[city_a], datasets[city_b]
            shared_params = list(dict.fromkeys(available_parameters(df_a) + available_parameters(df_b)))

            stats_cmp = compare_city_summaries_statistical(
                df_a, city_a, df_b, city_b, parameters=shared_params, align_overlap=align_overlap
            )
            st.subheader("Hypothesis Tests & Effect Sizes (Welch/Paired t, Mann-Whitney/Wilcoxon, Levene, Hedges' g, Cliff's δ)")
            st.dataframe(stats_cmp.round(4), hide_index=True)

            cmp_param = st.selectbox(
                "Parameter for comparison charts",
                options=shared_params,
                format_func=lambda p: f"{p} — {get_param_label(p)}",
                key="cmp_param",
            )
            pl, pr = st.columns(2)
            with pl:
                _render_matplotlib(plot_city_annual_comparison(df_a, city_a, df_b, city_b, cmp_param))
            with pr:
                _render_matplotlib(plot_city_monthly_boxplot(df_a, city_a, df_b, city_b, cmp_param))
            _render_matplotlib(plot_city_monthly_heatmaps(df_a, city_a, df_b, city_b, parameters=shared_params))

    # Tab 3: Wind, Solar, Hybrid Complementarity & LCOE
    with tab_physics:
        res_city = st.selectbox("City for resource assessment", options=city_names, key="res_city")
        res_df = datasets[res_city]
        wide_m = to_monthly_wide(res_df)

        if "WS50M" in wide_m.columns:
            st.subheader(f"Wind Resource & Extremes — {res_city}")
            wind = assess_wind_resource(
                res_df, res_city, turbine=turbine_name, hub_height_m=target_hub_m, alpha=shear_alpha
            )
            wc = st.columns(5)
            wc[0].metric("Air Density ρ", f"{wind.mean_air_density_kg_m3:.3f} kg/m³")
            wc[1].metric("Weibull k (50m)", f"{wind.weibull_ref.shape_k:.2f}")
            wc[2].metric("WPD (hub)", f"{wind.weibull_hub.weibull_wpd_w_m2:.0f} W/m²")
            wc[3].metric("Net Turbine CF", f"{wind.turbine_yield.net_capacity_factor * 100:.1f}%")
            if wind.extreme_wind:
                wc[4].metric("Gumbel V₅₀", f"{wind.extreme_wind.return_levels_ms[50]:.1f} m/s")
            for w in wind.warnings:
                st.warning(w)
            _render_matplotlib(plot_weibull_and_extremes(wind, wide_m["WS50M"].dropna().to_numpy()))

        if "ALLSKY_SFC_SW_DWN" in wide_m.columns:
            st.subheader(f"Solar Geometry, POA Transposition & NOCT PV Yield — {res_city}")
            try:
                solar = assess_solar_resource(res_df, res_city)
            except ValueError as exc:
                st.warning(str(exc))
            else:
                sc = st.columns(5)
                sc[0].metric("Optimal Tilt", f"{solar.optimal_tilt_deg:.0f}°", delta=f"+{solar.tilt_gain_pct:.1f}% vs flat")
                sc[1].metric("Clearness Kₜ", f"{solar.mean_clearness_index_kt:.3f}")
                sc[2].metric("Avg Cell Temp", f"{solar.mean_cell_temp_c:.1f} °C")
                sc[3].metric("P50 Yield", f"{solar.p50_yield_kwh_kwp_yr:.0f} kWh/kWp")
                sc[4].metric("P90 Yield", f"{solar.p90_yield_kwh_kwp_yr:.0f} kWh/kWp")
                _render_matplotlib(plot_solar_resource_profile(solar))

        if {"WS50M", "ALLSKY_SFC_SW_DWN"}.issubset(set(wide_m.columns)):
            st.subheader(f"Hybrid Solar–Wind Complementarity & LCOE Sensitivity — {res_city}")
            comp = assess_hybrid_complementarity(res_df, res_city)
            hc = st.columns(4)
            hc[0].metric("Optimal Solar Share", f"{comp.optimal_solar_share_min_cv * 100:.0f}%")
            hc[1].metric("Hybrid CV", f"{comp.optimal_hybrid_cv_pct:.1f}%")
            hc[2].metric("Variance Reduction", f"{comp.variance_reduction_vs_best_pct:.1f}%")
            hc[3].metric("Phase Index κₜ", f"{comp.beluco_time_index_kt:.2f}")
            _render_matplotlib(plot_hybrid_complementarity(comp))

            lc1, lc2, lc3, lc4 = st.columns(4)
            capex = lc1.number_input("CAPEX ($/kW)", min_value=200.0, max_value=5000.0, value=1200.0, step=50.0)
            opex = lc2.number_input("OPEX ($/kW-yr)", min_value=5.0, max_value=200.0, value=25.0, step=5.0)
            wacc = lc3.slider("Real WACC (%)", min_value=1.0, max_value=15.0, value=6.0, step=0.5) / 100.0
            cf_in = lc4.slider("Net Capacity Factor (%)", min_value=5.0, max_value=60.0, value=22.0, step=1.0) / 100.0
            lcoe_res = compute_lcoe(capex_per_kw=capex, opex_per_kw_yr=opex, wacc=wacc, lifetime_years=25, capacity_factor=cf_in)
            st.metric("Estimated DCF LCOE", f"${lcoe_res.lcoe_per_mwh:.2f} / MWh")
            torn = lcoe_sensitivity_tornado(
                capex_per_kw=capex, opex_per_kw_yr=opex, wacc=wacc, lifetime_years=25, capacity_factor=cf_in
            )
            _render_matplotlib(plot_lcoe_tornado(torn, title=f"LCOE ±20% Tornado Sensitivity — {res_city}"))

    # Tab 4: Rolling-Origin Forecasting Tournament & Conformal Calibration
    with tab_forecast:
        fc1, fc2, fc3 = st.columns(3)
        fc_city = fc1.selectbox("City", options=city_names, key="fc_city")
        fc_df = datasets[fc_city]
        fc_params = available_parameters(fc_df)
        fc_param = fc2.selectbox("Parameter", options=fc_params, format_func=lambda p: f"{p} — {get_param_label(p)}", key="fc_param")
        fc_freq = fc3.selectbox("Resolution", options=["monthly", "annual"], index=0)

        oc1, oc2, oc3 = st.columns(3)
        fc_years = oc1.slider("Forecast horizon (years)", min_value=1, max_value=10, value=5)
        n_origins = oc2.slider("Rolling CV origins", min_value=3, max_value=8, value=5)
        ci_level = oc3.slider("Prediction interval (%)", min_value=80, max_value=99, value=95, step=1)
        alpha = 1.0 - ci_level / 100.0
        hz = 12 if fc_freq == "monthly" else 3

        try:
            with st.spinner(f"Running {n_origins}-origin CV tournament for {fc_city} ({fc_param})..."):
                bm = _run_tournament_cached(fc_df, fc_param, fc_city, fc_freq, hz, n_origins, fc_years, alpha)
        except ValueError as exc:
            st.warning(str(exc))
        else:
            bf = bm.best_forecast
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Winning Model", bm.best_model)
            m2.metric("CV RMSE", f"{bf.rmse:.3f}" if bf.rmse is not None else "N/A")
            m3.metric("CV MASE (<1 beats naive)", f"{bf.mase:.3f}" if bf.mase is not None else "N/A")
            m4.metric(f"PICP (target {ci_level}%)", f"{bf.picp * 100:.1f}%" if bf.picp is not None else "N/A")

            _render_matplotlib(plot_cv_leaderboard(bm))
            _render_matplotlib(plot_forecast(bf, history_tail_years=15 if fc_freq == "monthly" else None))

            st.subheader("Model Leaderboard & Proper Scoring Rules")
            st.dataframe(bm.leaderboard.round(4), hide_index=True)

            if not bm.dm_tests_vs_best.empty:
                st.subheader("Diebold-Mariano Tests (vs Winner, HLN Small-Sample Adjusted)")
                st.dataframe(bm.dm_tests_vs_best.round(4), hide_index=True)

            display_fc = bf.forecast_df.copy()
            display_fc["Date"] = display_fc["Date"].dt.strftime("%Y-%m-%d")
            st.download_button(
                "Download winning forecast CSV",
                data=display_fc.to_csv(index=False).encode("utf-8"),
                file_name=f"{fc_city.lower().replace(', ', '_').replace(' ', '_')}_{fc_param}_{bm.best_model}_forecast.csv",
                mime="text/csv",
            )

    # Tab 5: Option B Downloader Integration
    with tab_integration:
        st.subheader("Option B Integration with NASA_POWER_Hourly_Climate_Data_Downloader_Global")
        st.markdown(
            """
- **Preserve hourly resolution for micro-siting:** Use `load_hourly_dataset()` to retain raw hourly speeds for exact Weibull fitting & turbine AEP without monthly-averaging Jensen's inequality bias.
- **Automatic deduplication & partial-month masking:** Pass `min_month_completeness=0.8` to `from_downloader_dataframe()` so incomplete boundary months never skew climatologies.
- **Full provenance:** Every loaded dataset tracks `DatasetMetadata` (latitude, longitude, elevation, SHA-256 hash, resolution, warnings).
            """
        )
        st.code(
            """from solar_wind import load_hourly_dataset, assess_wind_resource, benchmark_forecasts

bundle = load_hourly_dataset("NASA_RE_48.2082_16.3738_2020-01-01_2025-12-31.csv", min_month_completeness=0.8)
wind = assess_wind_resource(bundle.monthly_df, "Vienna, Austria", hourly_df=bundle.hourly_df)
bm = benchmark_forecasts(bundle.monthly_df, "ALLSKY_SFC_SW_DWN", "Vienna, Austria", frequency="monthly")
""",
            language="python",
        )
        preview_city = st.selectbox("Preview monthly wide schema", options=city_names, key="schema_preview_city")
        st.dataframe(to_monthly_wide(datasets[preview_city]).tail(24))


if __name__ == "__main__":
    main()
