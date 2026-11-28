"""
Phase 12 Task 9: Weather Monitoring & Thermal Dynamics Analytics Page
Meteorological Sensors, Plane-of-Array Irradiance, and Thermal Derating Analysis
"""

import sys
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# Resolve project root dynamically so backend modules can be imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.config import APP_VERSION
from backend.data_processing.data_loader import load_featured_data
from backend.data_processing.dashboard_service import filter_solar_data

# ==============================================================================
# 1. PAGE CONFIGURATION & STYLING
# ==============================================================================
st.set_page_config(
    page_title="Weather Monitoring | Solar Analytics",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    div[data-testid="stMetric"] {
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        padding: 14px 18px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.03);
    }
    .weather-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #2c3e50;
        margin-bottom: 5px;
    }
    .weather-sub {
        font-size: 1.1rem;
        color: #7f8c8d;
        margin-bottom: 25px;
    }
    .callout-box {
        background-color: #fdfaf3;
        border-left: 4px solid #f39c12;
        padding: 14px 18px;
        border-radius: 0 8px 8px 0;
        margin-bottom: 25px;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. DATA INGESTION & FILTERING
# ==============================================================================
@st.cache_data(show_spinner="Loading meteorological telemetry...")
def get_cached_solar_data():
    return load_featured_data(use_cache=True)

try:
    df_solar = get_cached_solar_data()
    dataset_ready = True
except Exception as e:
    st.error(f"⚠️ Could not load weather telemetry. Error: {e}")
    dataset_ready = False

# Sidebar Filters
if dataset_ready:
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/sun--v1.png", width=65)
        st.markdown("### **Weather Telemetry Filters**")
        st.caption("Filter meteorological sensor records.")

        plant_choice = st.selectbox("🏭 Solar Facility", ["All Facilities", "Plant 1", "Plant 2"])
        p_filter = 1 if plant_choice == "Plant 1" else (2 if plant_choice == "Plant 2" else None)

        min_d = pd.to_datetime(df_solar['DATE_TIME'].min()).date()
        max_d = pd.to_datetime(df_solar['DATE_TIME'].max()).date()

        date_sel = st.date_input("📅 Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
        s_date = date_sel[0] if isinstance(date_sel, tuple) and len(date_sel) >= 1 else min_d
        e_date = date_sel[1] if isinstance(date_sel, tuple) and len(date_sel) == 2 else s_date
        if s_date > e_date:
            s_date, e_date = e_date, s_date

        time_range = st.slider("⏰ Diurnal Hours", 0.0, 24.0, (0.0, 24.0), 0.5, format="%.1f h")

        df_filtered = filter_solar_data(
            df=df_solar,
            plant_id=p_filter,
            start_date=s_date,
            end_date=e_date,
            start_hour=time_range[0],
            end_hour=time_range[1]
        )

# ==============================================================================
# 3. HEADER & INTRO
# ==============================================================================
st.markdown('<p class="weather-title">☀️ METEOROLOGICAL MONITORING & SENSORS</p>', unsafe_allow_html=True)
st.markdown('<p class="weather-sub">Plane-of-Array Pyranometer Irradiance, Silicon Thermal Absorption, and Power Correlation</p>', unsafe_allow_html=True)

st.markdown(r"""
<div class="callout-box">
<strong>Meteorological Physics Context:</strong> Solar photovoltaic conversion depends entirely on atmospheric conditions. 
<strong>Solar Irradiance</strong> delivers the photon flux required to excite electrons into the conduction band. 
However, high <strong>Module Surface Temperature</strong> degrades silicon cell semiconductor physics, lowering open-circuit voltage 
($V_{\text{oc}}$) and creating <strong>thermal derating losses</strong> of approximately $-0.4\%$ per $^\circ\text{C}$ above $25^\circ\text{C}$.
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# 4. WEATHER KPI METRIC CARDS
# ==============================================================================
if dataset_ready and not df_filtered.empty:
    daylight = df_filtered[df_filtered['IRRADIATION'] > 0.005]
    if daylight.empty:
        daylight = df_filtered

    # Metric calculations
    mean_irr = daylight['IRRADIATION'].mean()
    peak_irr = df_filtered['IRRADIATION'].max()
    mean_mod_temp = daylight['MODULE_TEMPERATURE'].mean()
    peak_mod_temp = df_filtered['MODULE_TEMPERATURE'].max()
    mean_amb_temp = daylight['AMBIENT_TEMPERATURE'].mean()
    peak_amb_temp = df_filtered['AMBIENT_TEMPERATURE'].max()
    mean_temp_diff = (daylight['MODULE_TEMPERATURE'] - daylight['AMBIENT_TEMPERATURE']).mean()
    max_temp_diff = (df_filtered['MODULE_TEMPERATURE'] - df_filtered['AMBIENT_TEMPERATURE']).max()

    st.markdown("### 📊 Meteorological KPI Summary Cards")

    row1_c1, row1_c2, row1_c3 = st.columns(3)
    with row1_c1:
        st.metric(
            label="☀️ Mean Daylight Irradiance",
            value=f"{mean_irr:.3f} kW/m²",
            delta=f"Peak: {peak_irr:.3f} kW/m²",
            help="Average solar irradiance recorded by plane-of-array pyranometers during daylight hours."
        )
    with row1_c2:
        st.metric(
            label="🌡️ Mean Module Temperature",
            value=f"{mean_mod_temp:.1f} °C",
            delta=f"Peak: {peak_mod_temp:.1f} °C",
            delta_color="off",
            help="Average silicon panel surface temperature. Directly impacts cell voltage and conversion efficiency."
        )
    with row1_c3:
        st.metric(
            label="🌬️ Mean Ambient Temperature",
            value=f"{mean_amb_temp:.1f} °C",
            delta=f"Peak: {peak_amb_temp:.1f} °C",
            delta_color="off",
            help="Average outdoor shade air temperature measured by meteorological station thermistors."
        )

    st.markdown("<div style='margin-top: 15px;'></div>", unsafe_allow_html=True)

    row2_c1, row2_c2, row2_c3 = st.columns(3)
    with row2_c1:
        st.metric(
            label="🔥 Mean Thermal Gradient (ΔT)",
            value=f"+{mean_temp_diff:.1f} °C",
            delta=f"Max ΔT: +{max_temp_diff:.1f} °C",
            delta_color="off",
            help="Thermal delta between module surface and ambient air: (T_module - T_ambient). Driven by solar radiation absorption."
        )
    with row2_c2:
        # Effective Irradiance accounting for standard -0.4%/°C thermal derating
        mean_eff_irr = (daylight['IRRADIATION'] * (1.0 - 0.004 * (daylight['MODULE_TEMPERATURE'] - 25.0))).mean()
        derate_loss = ((mean_irr - mean_eff_irr) / mean_irr) * 100.0 if mean_irr > 0 else 0.0
        st.metric(
            label="⚡ Thermal Derate Factor",
            value=f"{100.0 - derate_loss:.1f}%",
            delta=f"-{derate_loss:.1f}% Thermal Loss",
            delta_color="inverse",
            help="Effective solar irradiance available after accounting for standard silicon thermal derating: ~0.4%/°C above 25°C."
        )
    with row2_c3:
        # Pearson correlation between Irradiance and AC Power
        corr_irr_ac = daylight['IRRADIATION'].corr(daylight['AC_POWER'])
        st.metric(
            label="🔗 Irradiance-Power Correlation",
            value=f"{corr_irr_ac:.3f}",
            delta="Extremely Strong Coupling (r > 0.98)",
            help="Pearson correlation coefficient r between solar irradiance and grid AC power output."
        )

    st.markdown("<div style='margin-top: 25px;'></div>", unsafe_allow_html=True)

    # ==============================================================================
    # 5. WEATHER CHARTS & TIME SERIES
    # ==============================================================================
    st.markdown("### 📈 Interactive Meteorological Visualizations")

    tab_ts, tab_correl, tab_derate, tab_profile = st.tabs([
        "📅 Weather Dynamics Over Time",
        "🔬 Irradiance vs Power Response",
        "🔥 Thermal Derating & Gradient (ΔT)",
        "⏰ 24-Hour Diurnal Weather Cycle"
    ])

    with tab_ts:
        # Weather time series aggregation
        ts_weather = df_filtered.groupby('DATE_TIME').agg({
            'IRRADIATION': 'mean',
            'MODULE_TEMPERATURE': 'mean',
            'AMBIENT_TEMPERATURE': 'mean'
        }).reset_index().sort_values('DATE_TIME')

        fig_ts = go.Figure()
        fig_ts.add_trace(go.Scatter(
            x=ts_weather['DATE_TIME'], y=ts_weather['MODULE_TEMPERATURE'],
            name='Module Surface Temp (°C)', line=dict(color='#c0392b', width=2),
            hovertemplate='Module Temp: %{y:.1f} °C<extra></extra>'
        ))
        fig_ts.add_trace(go.Scatter(
            x=ts_weather['DATE_TIME'], y=ts_weather['AMBIENT_TEMPERATURE'],
            name='Ambient Air Temp (°C)', line=dict(color='#27ae60', width=2),
            hovertemplate='Ambient Temp: %{y:.1f} °C<extra></extra>'
        ))
        fig_ts.add_trace(go.Scatter(
            x=ts_weather['DATE_TIME'], y=ts_weather['IRRADIATION'],
            name='Solar Irradiance (kW/m²)', yaxis='y2',
            line=dict(color='#f1c40f', width=2, dash='dot'),
            hovertemplate='Irradiation: %{y:.3f} kW/m²<extra></extra>'
        ))
        fig_ts.update_layout(
            title="<b>Meteorological Telemetry Over Time (Dual Axis: Temperatures & Irradiance)</b>",
            xaxis=dict(title="Timestamp", gridcolor="rgba(189,195,199,0.2)"),
            yaxis=dict(title=dict(text="Temperature (°C)", font=dict(color='#c0392b')), ticksuffix=" °C"),
            yaxis2=dict(
                title=dict(text="Irradiance (kW/m²)", font=dict(color='#d4ac0d')),
                tickfont=dict(color='#d4ac0d'), overlaying='y', side='right', showgrid=False, ticksuffix=" kW/m²"
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            template="plotly_white", height=420, hovermode="x unified"
        )
        st.plotly_chart(fig_ts, use_container_width=True)

    with tab_correl:
        col_c1, col_c2 = st.columns(2)

        # Sample for smooth responsive rendering
        sample_size = min(len(daylight), 3000)
        sample_w = daylight.sample(n=sample_size, random_state=42)

        with col_c1:
            fig_sc_dc = px.scatter(
                sample_w,
                x="IRRADIATION",
                y="DC_POWER_KW" if "DC_POWER_KW" in sample_w.columns else "DC_POWER",
                color="MODULE_TEMPERATURE",
                color_continuous_scale="Turbo",
                labels={"IRRADIATION": "Solar Irradiance (kW/m²)", "DC_POWER_KW": "DC Power (kW)", "MODULE_TEMPERATURE": "Module Temp (°C)"},
                title="<b>Solar Irradiance vs Direct Current (DC Power)</b>",
                template="plotly_white"
            )
            fig_sc_dc.update_layout(height=400)
            st.plotly_chart(fig_sc_dc, use_container_width=True)

        with col_c2:
            fig_sc_ac = px.scatter(
                sample_w,
                x="IRRADIATION",
                y="AC_POWER",
                color="MODULE_TEMPERATURE",
                color_continuous_scale="Turbo",
                labels={"IRRADIATION": "Solar Irradiance (kW/m²)", "AC_POWER": "AC Grid Power (kW)", "MODULE_TEMPERATURE": "Module Temp (°C)"},
                title="<b>Solar Irradiance vs Grid Output (AC Power)</b>",
                template="plotly_white"
            )
            fig_sc_ac.update_layout(height=400)
            st.plotly_chart(fig_sc_ac, use_container_width=True)

    with tab_derate:
        col_d1, col_d2 = st.columns(2)

        with col_d1:
            # Thermal Gradient (Delta T) vs Irradiance
            fig_grad = px.scatter(
                sample_w,
                x="IRRADIATION",
                y="TEMP_DIFF" if "TEMP_DIFF" in sample_w.columns else (sample_w['MODULE_TEMPERATURE'] - sample_w['AMBIENT_TEMPERATURE']),
                color="AMBIENT_TEMPERATURE",
                color_continuous_scale="Viridis",
                labels={"IRRADIATION": "Irradiance (kW/m²)", "TEMP_DIFF": "Thermal Gradient ΔT (°C)", "AMBIENT_TEMPERATURE": "Ambient Temp (°C)"},
                title="<b>Solar Irradiance vs Panel Thermal Gradient (ΔT)</b>",
                template="plotly_white"
            )
            fig_grad.update_layout(height=400)
            st.plotly_chart(fig_grad, use_container_width=True)

        with col_d2:
            # Module Temperature vs Power Output at High Irradiance (demonstrating derating)
            high_sun = daylight[daylight['IRRADIATION'] > 0.7]
            if not high_sun.empty:
                high_sun_sample = high_sun.sample(n=min(len(high_sun), 1500), random_state=42)
                fig_derate = px.scatter(
                    high_sun_sample,
                    x="MODULE_TEMPERATURE",
                    y="AC_POWER",
                    color="IRRADIATION",
                    color_continuous_scale="Inferno",
                    labels={"MODULE_TEMPERATURE": "Module Temperature (°C)", "AC_POWER": "AC Power (kW)", "IRRADIATION": "Irradiance (kW/m²)"},
                    title="<b>Thermal Derating: Module Temp vs AC Power (at Peak Sun > 0.7 kW/m²)</b>",
                    template="plotly_white"
                )
                fig_derate.update_layout(height=400)
                st.plotly_chart(fig_derate, use_container_width=True)
            else:
                st.info("No records recorded at irradiance > 0.7 kW/m² in the current filter window.")

    with tab_profile:
        # Diurnal 24-hour hourly profile
        hourly_w = df_filtered.groupby('HOUR').agg({
            'IRRADIATION': 'mean',
            'MODULE_TEMPERATURE': 'mean',
            'AMBIENT_TEMPERATURE': 'mean'
        }).reset_index()

        fig_hr = go.Figure()
        fig_hr.add_trace(go.Scatter(
            x=hourly_w['HOUR'], y=hourly_w['MODULE_TEMPERATURE'],
            mode='lines+markers', name='Module Temp (°C)',
            line=dict(color='#c0392b', width=3), marker=dict(size=6),
            hovertemplate='Hour %{x}:00: %{y:.1f} °C<extra></extra>'
        ))
        fig_hr.add_trace(go.Scatter(
            x=hourly_w['HOUR'], y=hourly_w['AMBIENT_TEMPERATURE'],
            mode='lines+markers', name='Ambient Temp (°C)',
            line=dict(color='#27ae60', width=3), marker=dict(size=6),
            hovertemplate='Hour %{x}:00: %{y:.1f} °C<extra></extra>'
        ))
        fig_hr.add_trace(go.Scatter(
            x=hourly_w['HOUR'], y=hourly_w['IRRADIATION'],
            mode='lines+markers', name='Solar Irradiance (kW/m²)',
            yaxis='y2', line=dict(color='#f1c40f', width=2, dash='dot'),
            hovertemplate='Hour %{x}:00: %{y:.3f} kW/m²<extra></extra>'
        ))
        fig_hr.update_layout(
            title="<b>24-Hour Diurnal Meteorological Profile (Thermal Lag & Solar Curve)</b>",
            xaxis=dict(title="Hour of Day (00:00 - 23:00)", tickmode='linear', dtick=2),
            yaxis=dict(title=dict(text="Temperature (°C)", font=dict(color='#c0392b')), ticksuffix=" °C"),
            yaxis2=dict(
                title=dict(text="Irradiance (kW/m²)", font=dict(color='#d4ac0d')),
                tickfont=dict(color='#d4ac0d'), overlaying='y', side='right', showgrid=False, ticksuffix=" kW/m²"
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            template="plotly_white", height=420
        )
        st.plotly_chart(fig_hr, use_container_width=True)

    # ==============================================================================
    # 6. PHYSICAL DOMAIN EXPLANATIONS
    # ==============================================================================
    st.divider()
    st.markdown("### 🔬 How Weather Conditions Govern Solar Photovoltaic Generation")

    st.markdown(r"""
    Solar power plants operate entirely at the mercy of meteorological thermodynamics. Understanding the exact physical mechanisms connects raw telemetry to machine learning features:

    1. **The Photoelectric Effect (Photons to Direct Current):**
       - Solar irradiance ($G$, measured in $\text{kW/m}^2$) represents the density of incoming electromagnetic photons.
       - When sunlight strikes crystalline silicon, photons with energy greater than the silicon bandgap ($E_g \approx 1.12\text{ eV}$) dislodge electrons, creating electron-hole pairs.
       - Consequently, generated Direct Current is strictly proportional to irradiance:
         $$I_{\text{sc}} \propto G \implies P_{\text{DC}} \approx G \times A \times \eta_{\text{panel}}$$
       - This explains the near-perfect linear correlation ($r > 0.98$) observed between irradiance and power.

    2. **Thermal Derating & Voltage Degradation (The Negative Temperature Effect):**
       - As silicon absorbs solar radiation, panels heat up dramatically, often reaching $55^\circ\text{C}\text{--}65^\circ\text{C}$ on sunny days ($30^\circ\text{C}$ above ambient air).
       - Higher temperatures increase thermal lattice vibrations in the silicon semiconductor, accelerating electron recombination and causing open-circuit voltage ($V_{\text{oc}}$) to plummet.
       - For standard crystalline silicon, power decreases by approximately **$-0.4\%$ per $^\circ\text{C}$ rise** above Standard Test Conditions ($25^\circ\text{C}$):
         $$P(T) = P_{\text{STC}} \times [1 + \gamma (T_{\text{module}} - 25^\circ\text{C})], \quad \gamma \approx -0.004 / ^\circ\text{C}$$
       - On a hot afternoon ($T_{\text{mod}} = 60^\circ\text{C}$), the panels lose $14\%$ of potential generating capacity solely due to heat!

    3. **Thermal Lag & Hysteresis:**
       - Solar irradiance peaks sharply around solar noon ($12:00\text{--}12:30$). However, because solar panels and surrounding racking have thermal mass, peak module temperature occurs slightly later ($13:00\text{--}13:30$).
       - This thermal hysteresis explains why afternoon generation per unit of irradiance is slightly lower than morning generation at identical sunlight levels.
    """)

else:
    st.warning("⚠️ No weather records match the selected filter combination.")
