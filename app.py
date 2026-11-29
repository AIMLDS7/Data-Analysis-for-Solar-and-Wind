"""Streamlit dashboard for Solar & Wind NASA POWER climate analysis and forecasting."""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

matplotlib.use("Agg")

from solar_wind.analysis import (  # noqa: E402
    available_parameters,
    compare_city_summaries,
    compute_parameter_summary,
    extrapolate_wind_speed,
)
from solar_wind.cleaning import (  # noqa: E402
    clean_dataset,
    flag_outliers,
    missing_report,
)
from solar_wind.constants import (  # noqa: E402
    DEFAULT_ARIMA_ORDER,
    DEFAULT_SARIMA_ORDER,
    DEFAULT_SARIMA_SEASONAL_ORDER,
    EXTREME_PARAMETERS,
    SAMPLE_CITY_FILES,
    get_param_label,
)
from solar_wind.forecasting import (  # noqa: E402
    ForecastResult,
    fit_arima_forecast,
    fit_sarima_forecast,
)
from solar_wind.io import to_monthly_wide  # noqa: E402
from solar_wind.plotting import (  # noqa: E402
    plot_annual_trend,
    plot_city_annual_comparison,
    plot_city_monthly_boxplot,
    plot_city_monthly_heatmaps,
    plot_correlation_heatmap,
    plot_forecast,
    plot_monthly_trends,
)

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
) -> pd.DataFrame:
    return clean_dataset(
        Path(csv_path_str),
        remove_outlier_rows=remove_outliers_flag,
        outlier_threshold=z_threshold,
    )


@st.cache_data(show_spinner=False)
def _load_uploaded_city(
    file_bytes: bytes,
    filename: str,
    remove_outliers_flag: bool,
    z_threshold: float,
) -> pd.DataFrame:
    return clean_dataset(
        io.BytesIO(file_bytes),
        filename=filename,
        remove_outlier_rows=remove_outliers_flag,
        outlier_threshold=z_threshold,
    )


@st.cache_data(show_spinner=False)
def _run_forecast_cached(
    df: pd.DataFrame,
    parameter: str,
    city: str,
    model_type: str,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    forecast_years: int,
    holdout_years: int,
) -> ForecastResult:
    if model_type == "Monthly SARIMA (s=12)":
        return fit_sarima_forecast(
            df,
            parameter=parameter,
            city=city,
            order=order,
            seasonal_order=seasonal_order,
            forecast_years=forecast_years,
            holdout_years=holdout_years,
        )
    return fit_arima_forecast(
        df,
        parameter=parameter,
        city=city,
        order=order,
        forecast_years=forecast_years,
        holdout_years=holdout_years,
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
        "NASA POWER climatology, cross-city benchmarking, hub-height wind extrapolation, "
        "and ARIMA / Monthly SARIMA (s=12) forecasting with holdout validation."
    )

    with st.sidebar:
        st.header("Data & Quality Controls")

        outlier_mode = st.radio(
            "Outlier handling (per-parameter Z-score)",
            options=[
                "Flag only (preserve time-series continuity)",
                "Drop flagged rows (excl. WS50M_MAX)",
            ],
            index=0,
        )
        remove_outliers_flag = outlier_mode.startswith("Drop")
        z_threshold = st.slider(
            "Z-score threshold",
            min_value=2.0,
            max_value=4.5,
            value=3.0,
            step=0.25,
        )

        st.divider()
        st.subheader("Hub-Height Wind Extrapolation")
        target_hub_m = st.slider(
            "Target turbine hub height (m)",
            min_value=50,
            max_value=150,
            value=100,
            step=10,
        )
        shear_alpha = st.slider(
            "Hellmann shear exponent (α)",
            min_value=0.05,
            max_value=0.35,
            value=0.143,
            step=0.005,
            format="%.3f",
        )

        st.divider()
        st.subheader("Upload Custom City (Option B)")
        st.caption(
            "Upload either a raw NASA POWER monthly CSV or a CSV/Excel export from "
            "`NASA_POWER_Hourly_Climate_Data_Downloader_Global`."
        )
        uploaded_files = st.file_uploader(
            "Add city CSV/XLSX files",
            type=["csv", "xlsx"],
            accept_multiple_files=True,
        )

    datasets: dict[str, pd.DataFrame] = {}
    for city_name, path in SAMPLE_CITY_FILES.items():
        if path.exists():
            datasets[city_name] = _load_sample_city(
                str(path), remove_outliers_flag, z_threshold
            )

    if uploaded_files:
        for uploaded in uploaded_files:
            label = Path(uploaded.name).stem.replace("_", " ")
            try:
                datasets[label] = _load_uploaded_city(
                    uploaded.getvalue(),
                    uploaded.name,
                    remove_outliers_flag,
                    z_threshold,
                )
            except Exception as exc:
                st.sidebar.error(f"Could not load '{uploaded.name}': {exc}")

    if not datasets:
        st.error("No datasets loaded. Add a CSV/XLSX file in the sidebar.")
        return

    city_names = list(datasets.keys())

    tab_overview, tab_compare, tab_forecast, tab_integration = st.tabs(
        [
            "📊 City Overview & QC",
            "🌍 City Comparison",
            "📈 Forecasting (ARIMA / SARIMA)",
            "🔌 Downloader Integration (Option B)",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Single-City Overview & Quality Control
    # ------------------------------------------------------------------
    with tab_overview:
        selected_city = st.selectbox("Select city", options=city_names, key="overview_city")
        city_df = datasets[selected_city]
        city_params = available_parameters(city_df)

        summary_df = compute_parameter_summary(city_df, parameters=city_params)

        kpi_cols = st.columns(5)
        kpi_map = {row["Parameter"]: row for _, row in summary_df.iterrows()}

        if "T2M" in kpi_map:
            kpi_cols[0].metric("Mean Temp (2m)", f"{kpi_map['T2M']['Annual Mean']:.2f} °C")
        if "WS50M" in kpi_map:
            ws50 = float(kpi_map["WS50M"]["Annual Mean"])
            ws_hub = float(
                extrapolate_wind_speed(
                    ws50, target_height_m=target_hub_m, ref_height_m=50.0, alpha=shear_alpha
                )
            )
            kpi_cols[1].metric("Mean Wind (50m)", f"{ws50:.2f} m/s")
            kpi_cols[2].metric(
                f"Est. Wind ({target_hub_m}m)",
                f"{ws_hub:.2f} m/s",
                delta=f"+{ws_hub - ws50:.2f} m/s vs 50m",
            )
        if "WS50M_MAX" in kpi_map:
            kpi_cols[3].metric("Mean Peak Wind (50m)", f"{kpi_map['WS50M_MAX']['Annual Mean']:.2f} m/s")
        if "ALLSKY_SFC_SW_DWN" in kpi_map:
            kpi_cols[4].metric(
                "Mean Solar GHI",
                f"{kpi_map['ALLSKY_SFC_SW_DWN']['Annual Mean']:.2f} kWh/m²/d",
            )

        st.subheader("Annual & Seasonal Summary")
        st.dataframe(summary_df, hide_index=True)

        selected_param = st.selectbox(
            "Parameter for trend charts",
            options=city_params,
            format_func=lambda p: f"{p} — {get_param_label(p)}",
            key="overview_param",
        )

        col_left, col_right = st.columns(2)
        with col_left:
            _render_matplotlib(plot_annual_trend(city_df, selected_param, selected_city))
        with col_right:
            _render_matplotlib(
                plot_monthly_trends(city_df, selected_city, parameter=selected_param)
            )

        st.subheader("Cross-Parameter Correlation & Data Quality")
        corr_col, qc_col = st.columns([1.1, 1.0])
        with corr_col:
            corr_res = st.radio(
                "Correlation resolution",
                options=["monthly", "annual"],
                horizontal=True,
                key="corr_resolution",
            )
            _render_matplotlib(
                plot_correlation_heatmap(
                    city_df, selected_city, resolution=corr_res, parameters=city_params
                )
            )
        with qc_col:
            st.markdown("**Per-Parameter Outlier Audit** (`|z| > threshold`, `WS50M_MAX` preserved)")
            _, outlier_details = flag_outliers(
                city_df,
                threshold=z_threshold,
                exclude_parameters=EXTREME_PARAMETERS,
            )
            if outlier_details.empty:
                st.success(f"No non-extreme outliers flagged at |z| > {z_threshold:.2f}.")
            else:
                st.dataframe(outlier_details, hide_index=True)

            st.markdown("**Remaining Missing Values**")
            miss = missing_report(city_df)
            non_zero_miss = miss[miss["missing_count"] > 0]
            if non_zero_miss.empty:
                st.success("Zero missing values in cleaned dataset.")
            else:
                st.dataframe(non_zero_miss)

    # ------------------------------------------------------------------
    # Tab 2: Side-by-Side City Comparison
    # ------------------------------------------------------------------
    with tab_compare:
        if len(city_names) < 2:
            st.info("Upload a second city in the sidebar to run a side-by-side comparison.")
        else:
            c1, c2 = st.columns(2)
            city_a = c1.selectbox("City A", options=city_names, index=0, key="cmp_city_a")
            default_b = 1 if len(city_names) > 1 else 0
            city_b = c2.selectbox("City B", options=city_names, index=default_b, key="cmp_city_b")

            df_a = datasets[city_a]
            df_b = datasets[city_b]
            shared_params = list(
                dict.fromkeys(available_parameters(df_a) + available_parameters(df_b))
            )

            st.subheader("Summary Statistics Comparison")
            cmp_summary = compare_city_summaries(df_a, city_a, df_b, city_b, parameters=shared_params)
            st.dataframe(cmp_summary, hide_index=True)

            cmp_param = st.selectbox(
                "Parameter for overlay & monthly distribution",
                options=shared_params,
                format_func=lambda p: f"{p} — {get_param_label(p)}",
                key="cmp_param",
            )
            p_left, p_right = st.columns(2)
            with p_left:
                _render_matplotlib(
                    plot_city_annual_comparison(df_a, city_a, df_b, city_b, cmp_param)
                )
            with p_right:
                _render_matplotlib(
                    plot_city_monthly_boxplot(df_a, city_a, df_b, city_b, cmp_param)
                )

            st.subheader("Mean Monthly Climatology Heatmaps (Shared Color Scale per Row)")
            selected_heatmap_params = st.multiselect(
                "Parameters in heatmap grid",
                options=shared_params,
                default=shared_params,
            )
            if selected_heatmap_params:
                _render_matplotlib(
                    plot_city_monthly_heatmaps(
                        df_a, city_a, df_b, city_b, parameters=selected_heatmap_params
                    )
                )

    # ------------------------------------------------------------------
    # Tab 3: Time-Series Forecasting
    # ------------------------------------------------------------------
    with tab_forecast:
        fc_c1, fc_c2, fc_c3 = st.columns(3)
        fc_city = fc_c1.selectbox("City", options=city_names, key="fc_city")
        fc_df = datasets[fc_city]
        fc_params = available_parameters(fc_df)
        fc_param = fc_c2.selectbox(
            "Parameter",
            options=fc_params,
            format_func=lambda p: f"{p} — {get_param_label(p)}",
            key="fc_param",
        )
        model_type = fc_c3.selectbox(
            "Model",
            options=["Monthly SARIMA (s=12)", "Annual ARIMA"],
            index=0,
        )

        opt_c1, opt_c2, opt_c3 = st.columns(3)
        forecast_years = opt_c1.slider("Forecast horizon (years)", min_value=1, max_value=15, value=5)
        holdout_years = opt_c2.slider(
            "Holdout validation window (years)", min_value=0, max_value=8, value=3
        )
        history_tail = opt_c3.slider(
            "History displayed on chart (years, 0 = all)",
            min_value=0,
            max_value=45,
            value=15 if model_type.startswith("Monthly") else 0,
        )

        with st.expander("Model order settings", expanded=False):
            o1, o2, o3 = st.columns(3)
            default_ord = (
                DEFAULT_SARIMA_ORDER if model_type.startswith("Monthly") else DEFAULT_ARIMA_ORDER
            )
            p_ord = o1.number_input("p (AR)", min_value=0, max_value=6, value=default_ord[0])
            d_ord = o2.number_input("d (Diff)", min_value=0, max_value=2, value=default_ord[1])
            q_ord = o3.number_input("q (MA)", min_value=0, max_value=4, value=default_ord[2])

            seasonal_order = DEFAULT_SARIMA_SEASONAL_ORDER
            if model_type.startswith("Monthly"):
                s1, s2, s3 = st.columns(3)
                sp_ord = s1.number_input("P (Seasonal AR)", min_value=0, max_value=2, value=1)
                sd_ord = s2.number_input("D (Seasonal Diff)", min_value=0, max_value=1, value=1)
                sq_ord = s3.number_input("Q (Seasonal MA)", min_value=0, max_value=2, value=1)
                seasonal_order = (int(sp_ord), int(sd_ord), int(sq_ord), 12)

        try:
            with st.spinner(f"Fitting {model_type} for {fc_city} ({fc_param})..."):
                result = _run_forecast_cached(
                    fc_df,
                    parameter=fc_param,
                    city=fc_city,
                    model_type=model_type,
                    order=(int(p_ord), int(d_ord), int(q_ord)),
                    seasonal_order=seasonal_order,
                    forecast_years=int(forecast_years),
                    holdout_years=int(holdout_years),
                )
        except ValueError as exc:
            st.warning(str(exc))
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Holdout RMSE", f"{result.rmse:.3f}" if result.rmse is not None else "N/A")
            m2.metric("Holdout MAE", f"{result.mae:.3f}" if result.mae is not None else "N/A")
            m3.metric("Model AIC", f"{result.aic:.1f}")
            m4.metric("Converged", "Yes" if result.converged else "Warning")

            _render_matplotlib(
                plot_forecast(
                    result,
                    history_tail_years=history_tail if history_tail > 0 else None,
                )
            )

            st.subheader("Forecast Table")
            display_fc = result.forecast_df.copy()
            display_fc["Date"] = display_fc["Date"].dt.strftime("%Y-%m-%d")
            st.dataframe(display_fc, hide_index=True)

            csv_bytes = display_fc.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download forecast CSV",
                data=csv_bytes,
                file_name=f"{fc_city.lower().replace(', ', '_').replace(' ', '_')}_{fc_param}_{result.model_name.lower()}_forecast.csv",
                mime="text/csv",
            )

    # ------------------------------------------------------------------
    # Tab 4: Option B Downloader Integration Guide & Schema Preview
    # ------------------------------------------------------------------
    with tab_integration:
        st.subheader("Option B Integration with NASA_POWER_Hourly_Climate_Data_Downloader_Global")
        st.markdown(
            """
This repository stays decoupled from live API download logic while natively accepting
exports and DataFrames from **`AIMLDS7/NASA_POWER_Hourly_Climate_Data_Downloader_Global`**:

- **File upload / CLI:** Pass any Downloader `NASA_{COMMUNITY}_{LAT}_{LON}_{START}_{END}.csv` or `.xlsx` file
  directly to `solar_wind.load_dataset()`, `cli.py`, or the sidebar uploader.
- **Automatic unit harmonization:** Hourly solar irradiance in **W/m²** is automatically converted
  to daily-mean **kW-hr/m²/day** ($\\overline{\\text{W/m}^2} \\times 24 / 1000$), `-999` flags become `NaN`,
  and `WS50M_MAX` is derived automatically if `WS50M` is present.
- **Direct Python hook:** Once the Downloader repo is packaged as `nasa_power_downloader`, pass its
  wide `DateTime_UTC` DataFrame straight into `from_downloader_dataframe()` or `load_from_external_downloader()`.
            """
        )

        st.code(
            """from solar_wind import (
    from_downloader_dataframe,
    load_downloader_export,
    fit_sarima_forecast,
)

# 1. From a CSV/XLSX exported by NASA_POWER_Hourly_Climate_Data_Downloader_Global:
vienna_df = load_downloader_export("NASA_RE_48.2082_16.3738_2020-01-01_2025-12-31.csv")

# 2. Or directly from an in-memory DataFrame returned by an external downloader package:
# wide_hourly_df = nasa_power_downloader.fetch(...)
# vienna_df = from_downloader_dataframe(wide_hourly_df)

result = fit_sarima_forecast(vienna_df, parameter="ALLSKY_SFC_SW_DWN", city="Vienna, Austria")
""",
            language="python",
        )

        preview_city = st.selectbox(
            "Preview wide monthly schema for",
            options=city_names,
            key="schema_preview_city",
        )
        monthly_wide = to_monthly_wide(datasets[preview_city])
        st.caption(
            f"Standardized monthly wide schema (`DatetimeIndex`, freq='MS'): "
            f"{monthly_wide.shape[0]} months × {monthly_wide.shape[1]} parameters"
        )
        st.dataframe(monthly_wide.tail(24))


if __name__ == "__main__":
    main()
