"""
Phase 12 Task 4, 5 & 6: Main Application Entry Point with Interactive Filters & KPIs
Solar Power Generation Interactive Monitoring and ML Forecasting Dashboard
"""

import sys
from pathlib import Path
from datetime import datetime, date
import streamlit as st
import pandas as pd
import numpy as np

# Resolve project root dynamically so backend modules can be imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.config import APP_NAME, APP_VERSION
from backend.data_processing.data_loader import load_featured_data, get_dataset_metadata
from backend.data_processing.dashboard_service import (
    get_overall_kpis,
    filter_solar_data
)
from frontend.components.charts import (
    plot_power_time_series,
    plot_dc_power_time_series,
    plot_ac_power_time_series,
    plot_daily_generation_trend,
    plot_weather_time_series,
    plot_temperature_trends,
    plot_irradiation_time_series,
    plot_ambient_temperature_trend,
    plot_module_temperature_trend,
    plot_dc_vs_ac_scatter,
    plot_irradiance_vs_power,
    plot_irradiance_vs_dc_scatter,
    plot_irradiance_vs_ac_scatter,
    plot_diurnal_profile
)

# ==============================================================================
# 1. STREAMLIT PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="Solar Power Generation Dashboard",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Solar Energy Inspired Styling
st.markdown("""
<style>
    /* Metric Card Styling */
    div[data-testid="stMetric"] {
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        padding: 15px 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.04);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.08);
        border-color: #f39c12;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.95rem;
        font-weight: 600;
        color: #495057;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.8rem;
        font-weight: 700;
        color: #2c3e50;
    }
    .main-title {
        font-size: 2.3rem;
        font-weight: 800;
        color: #2c3e50;
        margin-bottom: 0px;
    }
    .sub-title {
        font-size: 1.15rem;
        font-weight: 500;
        color: #d35400;
        margin-top: 0px;
        margin-bottom: 20px;
    }
    .badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 15px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-right: 8px;
    }
    .badge-primary { background-color: #e8f4fd; color: #1976d2; }
    .badge-success { background-color: #e8f8f5; color: #16a085; }
    .badge-warning { background-color: #fef9e7; color: #f39c12; }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. DATA INGESTION & CACHING
# ==============================================================================
@st.cache_data(show_spinner="Loading solar facility telemetry...")
def get_cached_solar_data():
    return load_featured_data(use_cache=True)

try:
    df_solar = get_cached_solar_data()
    dataset_ready = True
except Exception as e:
    st.error(f"⚠️ **Data Unavailable:** Could not load processed solar dataset. Error: {e}")
    st.info("Please ensure that Phase 6 Feature Engineering and Phase 11 Data Loading have been executed.")
    dataset_ready = False

# ==============================================================================
# 3. SIDEBAR FILTERS (TASK 6)
# ==============================================================================
if dataset_ready:
    metadata = get_dataset_metadata()
    min_date_val = pd.to_datetime(metadata['date_range']['start']).date()
    max_date_val = pd.to_datetime(metadata['date_range']['end']).date()

    with st.sidebar:
        st.image("https://img.icons8.com/color/96/solar-panel.png", width=70)
        st.markdown("### **Solar Telemetry Filters**")
        st.caption("Filters dynamically update all overview KPIs, graphs, and summaries.")

        # 1. Plant Selector
        plant_options = ["All Facilities (Plant 1 & 2)", "Plant 1", "Plant 2"]
        selected_plant_label = st.selectbox("🏭 Solar Facility", options=plant_options, index=0)
        
        plant_id_filter = None
        if selected_plant_label == "Plant 1":
            plant_id_filter = 1
        elif selected_plant_label == "Plant 2":
            plant_id_filter = 2

        # 2. Date Range Picker
        date_range = st.date_input(
            "📅 Date Range",
            value=(min_date_val, max_date_val),
            min_value=min_date_val,
            max_value=max_date_val
        )
        
        start_date = date_range[0] if isinstance(date_range, tuple) and len(date_range) >= 1 else min_date_val
        end_date = date_range[1] if isinstance(date_range, tuple) and len(date_range) == 2 else start_date
        if start_date > end_date:
            start_date, end_date = end_date, start_date

        # 3. Diurnal Time Range Slider
        time_range = st.slider(
            "⏰ Diurnal Hours (Time of Day)",
            min_value=0.0,
            max_value=24.0,
            value=(0.0, 24.0),
            step=0.5,
            format="%.1f h"
        )
        start_hour, end_hour = time_range

        # 4. Inverter Multiselect (dynamically filtered by plant)
        if plant_id_filter == 1:
            inverter_pool = sorted(df_solar[df_solar['IS_PLANT_2'] == 0]['SOURCE_KEY'].unique().tolist())
        elif plant_id_filter == 2:
            inverter_pool = sorted(df_solar[df_solar['IS_PLANT_2'] == 1]['SOURCE_KEY'].unique().tolist())
        else:
            inverter_pool = sorted(df_solar['SOURCE_KEY'].unique().tolist())

        selected_inverters = st.multiselect(
            "⚡ Inverters (Leave blank for all)",
            options=inverter_pool,
            default=[]
        )

        st.divider()
        st.markdown(f"**Engine Version:** `{APP_VERSION}`")
        st.markdown("**Status:** <span class='badge badge-success'>● System Online</span>", unsafe_allow_html=True)

    # Apply backend multi-criteria filter
    df_filtered = filter_solar_data(
        df=df_solar,
        plant_id=plant_id_filter,
        start_date=start_date,
        end_date=end_date,
        start_hour=start_hour,
        end_hour=end_hour,
        inverters=selected_inverters if selected_inverters else None
    )

# ==============================================================================
# 4. HEADER & BANNER
# ==============================================================================
st.markdown('<p class="main-title">☀️ SOLAR POWER GENERATION DASHBOARD</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Solar Plant Monitoring and Machine Learning Prediction System</p>', unsafe_allow_html=True)

st.markdown("""
<div style="background-color: #fdfefe; border-left: 4px solid #f39c12; padding: 12px 18px; margin-bottom: 25px; border-radius: 0 8px 8px 0; box-shadow: 0 1px 3px rgba(0,0,0,0.03);">
Welcome to the <strong>Enterprise Solar Telemetry and Power Forecasting Dashboard</strong>. 
This platform integrates live meteorological sensors (plane-of-array irradiance, ambient and module temperatures) 
with inverter-level power telemetry across two grid-scale photovoltaic plants to deliver 
real-time generation analytics, physical equipment diagnostics, and machine-learning-driven power forecasting.
</div>
""", unsafe_allow_html=True)

# Dataset Telemetry Ingestion Information (Phase 13 Task 3 Integration)
if dataset_ready:
    with st.expander("📁 Verified Backend Dataset Integration & Telemetry Metadata (Click to Inspect)"):
        meta_c1, meta_c2, meta_c3, meta_c4 = st.columns(4)
        meta_c1.metric("Ingested Records", f"{metadata['total_records']:,}")
        meta_c2.metric("Engineered Features", f"{metadata['total_columns']}")
        meta_c3.metric("Fleet Inverters", f"{metadata['total_unique_inverters']}")
        meta_c4.metric("In-Memory Footprint", f"{metadata['memory_usage_mb']:.1f} MB")

        st.markdown(f"""
        - **Verified Primary Dataset:** `data/processed/{metadata['filename']}`
        - **Plant Identifiers:** Plant 1 (ID: `4135001`, `{metadata['plants']['Plant 1']:,}` readings) | Plant 2 (ID: `4136001`, `{metadata['plants']['Plant 2']:,}` readings)
        - **Available Date Range:** `{metadata['date_range']['start']}` to `{metadata['date_range']['end']}` ({metadata['date_range']['total_days']} continuous days)
        - **Inverter Fleet (44 Inverters):** 22 units per facility. 
          - *Plant 1:* `{', '.join(metadata.get('plant_1_inverters', [])[:6])}...`
          - *Plant 2:* `{', '.join(metadata.get('plant_2_inverters', [])[:6])}...`
        - **Caching Architecture:** Powered by Streamlit `@st.cache_data` & backend memory singleton (zero redundant disk I/O).
        """)

# ==============================================================================
# 5. DYNAMIC SUMMARY CARDS (TASK 5 & 6)
# ==============================================================================
if dataset_ready:
    if df_filtered.empty:
        st.warning("⚠️ **No Telemetry Matches Filter:** The selected combination of dates, diurnal hours, or inverters returned 0 records. Please widen your filter settings in the sidebar.")
    else:
        kpis = get_overall_kpis(df_filtered)

        # Active Filters Status Badges
        plant_badge_text = selected_plant_label
        inv_badge_text = f"{len(selected_inverters)} Selected" if selected_inverters else f"All ({kpis['total_active_inverters']}) Inverters"

        st.markdown(f"""
        <div style="margin-bottom: 20px;">
            <span class="badge badge-primary">Filtered Telemetry: {len(df_filtered):,} Records ({len(df_filtered)/len(df_solar)*100:.1f}%)</span>
            <span class="badge badge-success">Facility: {plant_badge_text}</span>
            <span class="badge badge-warning">Active Range: {start_date} to {end_date} ({start_hour:02.0f}:00 - {end_hour:02.0f}:00)</span>
            <span class="badge badge-primary">Inverters: {inv_badge_text}</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 📊 Operational Facility Key Performance Indicators (KPIs)")
        st.caption("Live aggregations dynamically calculated for the filtered telemetry slice.")

        # Row 1: Energy and Power Metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(
                label="⚡ Total Clean Energy Dispatched",
                value=f"{kpis['total_energy_dispatched_mwh']:,.2f} MWh",
                delta=f"Active in Filtered Window",
                delta_color="normal",
                help="Riemann numerical integration: Energy (kWh) = Sum(AC_Power_kW * 0.25h) / 1000."
            )
        with col2:
            st.metric(
                label="🔋 Average DC String Power",
                value=f"{kpis['mean_dc_power_kw']:.2f} kW",
                delta=f"Peak Recorded: {kpis['peak_dc_power_kw']:.1f} kW",
                delta_color="normal",
                help="Average Direct Current power generated across PV panel strings before inverter conversion."
            )
        with col3:
            st.metric(
                label="🔌 Average AC Grid Power",
                value=f"{kpis['mean_ac_power_kw']:.2f} kW",
                delta=f"Daylight Mean: {kpis['mean_daylight_ac_power_kw']:.1f} kW",
                delta_color="normal",
                help="Average Alternating Current dispatched into substation transformers."
            )

        st.markdown("<div style='margin-top: 15px;'></div>", unsafe_allow_html=True)

        # Row 2: Inverter Efficiency and Weather Metrics
        col4, col5, col6 = st.columns(3)
        with col4:
            st.metric(
                label="⚙️ Inverter Conversion Efficiency",
                value=f"{kpis['overall_inverter_efficiency_pct']:.2f}%",
                delta="Nominal Design: ~97.7%",
                delta_color="normal",
                help="Overall ratio of Alternating Current generation to Direct Current input: (AC_Power / DC_Power) * 100."
            )
        with col5:
            st.metric(
                label="☀️ Average Solar Irradiation",
                value=f"{kpis['mean_daylight_irradiation_kw_m2']:.3f} kW/m²",
                delta=f"Peak Insolation: {kpis['peak_irradiation_kw_m2']:.3f} kW/m²",
                delta_color="normal",
                help="Average plane-of-array solar irradiance measured by pyranometer during active daylight hours."
            )
        with col6:
            temp_delta = kpis['mean_daylight_module_temp_c'] - kpis['mean_ambient_temp_c']
            st.metric(
                label="🌡️ Mean Module Temperature",
                value=f"{kpis['mean_daylight_module_temp_c']:.1f} °C",
                delta=f"Ambient: {kpis['mean_ambient_temp_c']:.1f} °C (Δ +{temp_delta:.1f}°C)",
                delta_color="off",
                help="Back-of-module silicon panel temperature. Panel temperature exceeds ambient air temperature due to solar radiation absorption."
            )

        # Metric Calculation Explanations
        with st.expander("ℹ️ How are these KPIs calculated? (Engineering Explanations)"):
            st.markdown(r"""
            - **Total Energy (MWh):** Energy is the time integral of power. Because telemetry records instantaneous power every 15 minutes ($\Delta t = 0.25\text{ hours}$):
              $$\text{Energy (MWh)} = \frac{\sum (\text{AC\_POWER} \times 0.25\text{ h})}{1,000}$$
            - **DC vs. AC Power (kW):** DC power represents direct solar panel string generation; AC power is the usable power produced after the inverter converts DC to AC.
            - **Inverter Efficiency (%):** Ratio of usable AC power output to DC power input: $(\text{AC} / \text{DC}) \times 100$. Modern utility central inverters operate at $97.5\%\text{--}98.5\%$ efficiency.
            - **Thermal Gradient ($\Delta T$):** The temperature difference between panel surface and ambient air. High module temperatures cause thermal degradation (derating), reducing efficiency by $\approx 0.4\%$ per $^\circ\text{C}$ above $25^\circ\text{C}$.
            """)

        # ==============================================================================
        # 6. INTERACTIVE TELEMETRY VISUALIZATIONS (TASK 7)
        # ==============================================================================
        st.markdown("<div style='margin-top: 25px;'></div>", unsafe_allow_html=True)
        st.markdown("### 📈 Interactive Telemetry Visualizations")
        st.caption("Deep-dive graphical analytics responding dynamically to your sidebar filter selections.")

        # Tab navigation for clean presentation
        tab_power, tab_weather, tab_physics, tab_daily = st.tabs([
            "⚡ Generation Dynamics (DC & AC)",
            "☀️ Meteorological Sensors",
            "🔬 Conversion Physics & Efficiency",
            "📅 Daily Energy Dispatch (MWh)"
        ])

        with tab_power:
            st.plotly_chart(
                plot_power_time_series(df_filtered, title="Facility Power Generation Over Time: DC String vs AC Grid Output"),
                use_container_width=True
            )
            col_dc, col_ac = st.columns(2)
            with col_dc:
                st.plotly_chart(plot_dc_power_time_series(df_filtered), use_container_width=True)
            with col_ac:
                st.plotly_chart(plot_ac_power_time_series(df_filtered), use_container_width=True)
            
            st.plotly_chart(plot_diurnal_profile(df_filtered), use_container_width=True)

        with tab_weather:
            st.plotly_chart(plot_weather_time_series(df_filtered), use_container_width=True)
            col_temp, col_irr = st.columns(2)
            with col_temp:
                st.plotly_chart(plot_temperature_trends(df_filtered), use_container_width=True)
            with col_irr:
                st.plotly_chart(plot_irradiation_time_series(df_filtered), use_container_width=True)

        with tab_physics:
            col_sc1, col_sc2 = st.columns(2)
            with col_sc1:
                st.plotly_chart(plot_dc_vs_ac_scatter(df_filtered), use_container_width=True)
            with col_sc2:
                st.plotly_chart(plot_irradiance_vs_power(df_filtered), use_container_width=True)
            
            col_irr_dc, col_irr_ac = st.columns(2)
            with col_irr_dc:
                st.plotly_chart(plot_irradiance_vs_dc_scatter(df_filtered), use_container_width=True)
            with col_irr_ac:
                st.plotly_chart(plot_irradiance_vs_ac_scatter(df_filtered), use_container_width=True)

        with tab_daily:
            st.plotly_chart(plot_daily_generation_trend(df_filtered), use_container_width=True)

        st.divider()
        st.info("💡 **Navigation Tip:** Use the sidebar on the left to navigate to dedicated analytics pages: Plant Comparisons, Weather Analysis, and Real-time Machine Learning Power Predictions.")
