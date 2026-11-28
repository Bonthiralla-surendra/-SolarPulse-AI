"""
Phase 12 Task 7: Reusable Plotly Visualization Components
Solar Power Generation and Meteorological Telemetry Charts
"""

from typing import Optional
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# Enterprise Solar Color Palette
COLOR_DC = "#e67e22"       # Amber / Solar Orange
COLOR_AC = "#2980b9"       # Electric Blue
COLOR_IRR = "#f1c40f"      # Sunburst Yellow
COLOR_MOD_TEMP = "#c0392b" # Module Surface Crimson
COLOR_AMB_TEMP = "#27ae60" # Ambient Green
COLOR_DARK = "#2c3e50"     # Dark Slate
GRID_COLOR = "rgba(189, 195, 199, 0.25)"


def _prepare_power_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Helper to ensure DC_POWER_KW is present and harmonized in kW."""
    df_copy = df.copy()
    if 'DC_POWER_KW' not in df_copy.columns:
        if 'DC_POWER' in df_copy.columns:
            if 'IS_PLANT_2' in df_copy.columns:
                is_p1 = (df_copy['IS_PLANT_2'] == 0)
                df_copy['DC_POWER_KW'] = np.where(is_p1, df_copy['DC_POWER'] * 0.1, df_copy['DC_POWER'])
            elif 'PLANT_ID' in df_copy.columns:
                p1_id = df_copy['PLANT_ID'].unique()[0] if len(df_copy['PLANT_ID'].unique()) > 1 else 4135001
                is_p1 = (df_copy['PLANT_ID'] == p1_id)
                df_copy['DC_POWER_KW'] = np.where(is_p1, df_copy['DC_POWER'] * 0.1, df_copy['DC_POWER'])
            else:
                df_copy['DC_POWER_KW'] = df_copy['DC_POWER']
        else:
            df_copy['DC_POWER_KW'] = 0.0
    return df_copy


def _create_empty_figure(message: str = "No telemetry data available for selected filters.") -> go.Figure:
    """Helper to return an elegant placeholder figure when data is empty."""
    fig = go.Figure()
    fig.add_annotation(
        text=f"⚠️ {message}",
        xref="paper", yref="paper",
        x=0.5, y=0.5,
        showarrow=False,
        font=dict(size=14, color="#7f8c8d")
    )
    fig.update_layout(
        template="plotly_white",
        height=380,
        xaxis=dict(showgrid=False, showticklabels=False),
        yaxis=dict(showgrid=False, showticklabels=False),
        margin=dict(l=40, r=40, t=40, b=40)
    )
    return fig


# ==============================================================================
# 1. POWER TIME SERIES VISUALIZATIONS (DC & AC POWER OVER TIME)
# ==============================================================================

def plot_power_time_series(df: pd.DataFrame, title: str = "Instantaneous Solar Power Generation Over Time") -> go.Figure:
    """
    Renders an interactive time-series line chart comparing DC string power and AC grid power.
    Aggregates across inverters by timestamp (mean kW) for responsive browser rendering.
    """
    if df.empty or 'DATE_TIME' not in df.columns:
        return _create_empty_figure("No generation telemetry found for the selected filter criteria.")

    df_clean = _prepare_power_columns(df)
    
    # Resample / group by timestamp to get facility-wide mean or total power per 15-minute interval
    ts_summary = df_clean.groupby('DATE_TIME').agg({
        'DC_POWER_KW': 'mean',
        'AC_POWER': 'mean'
    }).reset_index().sort_values('DATE_TIME')

    fig = go.Figure()

    # DC Power trace
    fig.add_trace(go.Scatter(
        x=ts_summary['DATE_TIME'],
        y=ts_summary['DC_POWER_KW'],
        mode='lines',
        name='DC String Power (kW)',
        line=dict(color=COLOR_DC, width=2),
        hovertemplate='<b>%{x|%Y-%m-%d %H:%M}</b><br>DC Power: %{y:.2f} kW<extra></extra>'
    ))

    # AC Power trace
    fig.add_trace(go.Scatter(
        x=ts_summary['DATE_TIME'],
        y=ts_summary['AC_POWER'],
        mode='lines',
        name='AC Grid Power (kW)',
        line=dict(color=COLOR_AC, width=2),
        hovertemplate='<b>%{x|%Y-%m-%d %H:%M}</b><br>AC Power: %{y:.2f} kW<extra></extra>'
    ))

    fig.update_layout(
        title=dict(text=f"<b>{title}</b>", font=dict(size=16, color=COLOR_DARK)),
        xaxis=dict(
            title="Timestamp",
            gridcolor=GRID_COLOR,
            showline=True,
            linecolor="#bdc3c7"
        ),
        yaxis=dict(
            title="Instantaneous Power (kW)",
            gridcolor=GRID_COLOR,
            showline=True,
            linecolor="#bdc3c7",
            ticksuffix=" kW"
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        template="plotly_white",
        height=400,
        margin=dict(l=50, r=30, t=60, b=50),
        hovermode="x unified"
    )
    return fig


def plot_dc_power_time_series(df: pd.DataFrame) -> go.Figure:
    """Dedicated time-series line chart for DC Power generation."""
    if df.empty or 'DATE_TIME' not in df.columns:
        return _create_empty_figure()

    df_clean = _prepare_power_columns(df)
    ts = df_clean.groupby('DATE_TIME')['DC_POWER_KW'].mean().reset_index()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ts['DATE_TIME'],
        y=ts['DC_POWER_KW'],
        mode='lines',
        name='DC Power (kW)',
        fill='tozeroy',
        fillcolor='rgba(230, 126, 34, 0.15)',
        line=dict(color=COLOR_DC, width=2),
        hovertemplate='%{x|%Y-%m-%d %H:%M}<br>DC Power: %{y:.2f} kW<extra></extra>'
    ))
    fig.update_layout(
        title="<b>Direct Current (DC) Generation Over Time</b>",
        xaxis=dict(title="Timestamp", gridcolor=GRID_COLOR),
        yaxis=dict(title="DC Power (kW)", gridcolor=GRID_COLOR, ticksuffix=" kW"),
        template="plotly_white",
        height=380,
        margin=dict(l=50, r=30, t=50, b=50)
    )
    return fig


def plot_ac_power_time_series(df: pd.DataFrame) -> go.Figure:
    """Dedicated time-series line chart for AC Power generation."""
    if df.empty or 'DATE_TIME' not in df.columns:
        return _create_empty_figure()

    ts = df.groupby('DATE_TIME')['AC_POWER'].mean().reset_index()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ts['DATE_TIME'],
        y=ts['AC_POWER'],
        mode='lines',
        name='AC Power (kW)',
        fill='tozeroy',
        fillcolor='rgba(41, 128, 185, 0.15)',
        line=dict(color=COLOR_AC, width=2),
        hovertemplate='%{x|%Y-%m-%d %H:%M}<br>AC Power: %{y:.2f} kW<extra></extra>'
    ))
    fig.update_layout(
        title="<b>Alternating Current (AC) Grid Power Over Time</b>",
        xaxis=dict(title="Timestamp", gridcolor=GRID_COLOR),
        yaxis=dict(title="AC Power (kW)", gridcolor=GRID_COLOR, ticksuffix=" kW"),
        template="plotly_white",
        height=380,
        margin=dict(l=50, r=30, t=50, b=50)
    )
    return fig


# ==============================================================================
# 2. DAILY GENERATION TREND (DAILY YIELD / INTEGRATED ENERGY)
# ==============================================================================

def plot_daily_generation_trend(df: pd.DataFrame) -> go.Figure:
    """
    Computes and displays daily dispatched energy in Megawatt-hours (MWh).
    Calculated via numerical integration of 15-minute AC power across inverters:
    Daily Energy (MWh) = sum(AC_POWER_kW * 0.25h) / 1000.
    """
    if df.empty or 'DATE_TIME' not in df.columns:
        return _create_empty_figure("No daily energy records found.")

    df_copy = df.copy()
    df_copy['DATE'] = pd.to_datetime(df_copy['DATE_TIME']).dt.date

    # Sum of energy across inverters per day in MWh
    daily_energy = df_copy.groupby('DATE')['AC_POWER'].apply(
        lambda s: (s * 0.25).sum() / 1000.0
    ).reset_index()
    daily_energy.columns = ['DATE', 'ENERGY_MWH']

    # Mean daily energy reference line
    mean_energy = daily_energy['ENERGY_MWH'].mean()

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=daily_energy['DATE'],
        y=daily_energy['ENERGY_MWH'],
        name='Daily Energy (MWh)',
        marker=dict(
            color=daily_energy['ENERGY_MWH'],
            colorscale='Tealgrn',
            showscale=False
        ),
        hovertemplate='<b>%{x}</b><br>Dispatched Energy: %{y:.2f} MWh<extra></extra>'
    ))

    # Reference horizontal dashed line for mean daily energy
    fig.add_hline(
        y=mean_energy,
        line_dash="dash",
        line_color="#e74c3c",
        annotation_text=f"Daily Mean: {mean_energy:.1f} MWh",
        annotation_position="top right"
    )

    fig.update_layout(
        title="<b>Daily Solar Energy Dispatched to Grid (MWh)</b>",
        xaxis=dict(title="Date", gridcolor=GRID_COLOR),
        yaxis=dict(title="Clean Energy (MWh)", gridcolor=GRID_COLOR, ticksuffix=" MWh"),
        template="plotly_white",
        height=380,
        margin=dict(l=50, r=30, t=50, b=50)
    )
    return fig


# ==============================================================================
# 3. WEATHER MONITORING VISUALIZATIONS
# ==============================================================================

def plot_weather_time_series(df: pd.DataFrame) -> go.Figure:
    """
    Renders dual-axis meteorological telemetry over time:
    Primary Axis: Ambient & Module Temperatures (°C)
    Secondary Axis: Solar Irradiation (kW/m²)
    """
    if df.empty or 'DATE_TIME' not in df.columns:
        return _create_empty_figure("No weather telemetry available.")

    weather_ts = df.groupby('DATE_TIME').agg({
        'AMBIENT_TEMPERATURE': 'mean',
        'MODULE_TEMPERATURE': 'mean',
        'IRRADIATION': 'mean'
    }).reset_index().sort_values('DATE_TIME')

    fig = go.Figure()

    # Module Temperature
    fig.add_trace(go.Scatter(
        x=weather_ts['DATE_TIME'],
        y=weather_ts['MODULE_TEMPERATURE'],
        name='Module Temp (°C)',
        line=dict(color=COLOR_MOD_TEMP, width=2),
        hovertemplate='Module Temp: %{y:.1f} °C<extra></extra>'
    ))

    # Ambient Temperature
    fig.add_trace(go.Scatter(
        x=weather_ts['DATE_TIME'],
        y=weather_ts['AMBIENT_TEMPERATURE'],
        name='Ambient Temp (°C)',
        line=dict(color=COLOR_AMB_TEMP, width=2),
        hovertemplate='Ambient Temp: %{y:.1f} °C<extra></extra>'
    ))

    # Irradiation on Secondary Y-Axis
    fig.add_trace(go.Scatter(
        x=weather_ts['DATE_TIME'],
        y=weather_ts['IRRADIATION'],
        name='Irradiation (kW/m²)',
        yaxis='y2',
        line=dict(color=COLOR_IRR, width=2, dash='dot'),
        hovertemplate='Irradiation: %{y:.3f} kW/m²<extra></extra>'
    ))

    fig.update_layout(
        title="<b>Meteorological Telemetry (Irradiance & Thermal Dynamics)</b>",
        xaxis=dict(title="Timestamp", gridcolor=GRID_COLOR),
        yaxis=dict(
            title=dict(text="Temperature (°C)", font=dict(color=COLOR_MOD_TEMP)),
            tickfont=dict(color=COLOR_MOD_TEMP),
            ticksuffix=" °C",
            gridcolor=GRID_COLOR
        ),
        yaxis2=dict(
            title=dict(text="Solar Irradiance (kW/m²)", font=dict(color="#d4ac0d")),
            tickfont=dict(color="#d4ac0d"),
            overlaying='y',
            side='right',
            showgrid=False,
            ticksuffix=" kW/m²"
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_white",
        height=400,
        margin=dict(l=50, r=60, t=60, b=50),
        hovermode="x unified"
    )
    return fig


def plot_temperature_trends(df: pd.DataFrame) -> go.Figure:
    """Detailed temperature comparison showing Ambient vs Module temperature over time."""
    if df.empty or 'DATE_TIME' not in df.columns:
        return _create_empty_figure()

    ts = df.groupby('DATE_TIME')[['AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE']].mean().reset_index()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ts['DATE_TIME'],
        y=ts['MODULE_TEMPERATURE'],
        name='Module Surface Temp',
        line=dict(color=COLOR_MOD_TEMP, width=2),
        hovertemplate='%{x|%Y-%m-%d %H:%M}<br>Module: %{y:.1f} °C<extra></extra>'
    ))
    fig.add_trace(go.Scatter(
        x=ts['DATE_TIME'],
        y=ts['AMBIENT_TEMPERATURE'],
        name='Ambient Air Temp',
        line=dict(color=COLOR_AMB_TEMP, width=2),
        hovertemplate='%{x|%Y-%m-%d %H:%M}<br>Ambient: %{y:.1f} °C<extra></extra>'
    ))
    fig.update_layout(
        title="<b>Thermal Dynamics: Panel Module vs Ambient Air Temperature</b>",
        xaxis=dict(title="Timestamp", gridcolor=GRID_COLOR),
        yaxis=dict(title="Temperature (°C)", gridcolor=GRID_COLOR, ticksuffix=" °C"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_white",
        height=380,
        margin=dict(l=50, r=30, t=50, b=50),
        hovermode="x unified"
    )
    return fig


def plot_irradiation_time_series(df: pd.DataFrame) -> go.Figure:
    """Dedicated time-series line chart for solar irradiation (kW/m²)."""
    if df.empty or 'DATE_TIME' not in df.columns or 'IRRADIATION' not in df.columns:
        return _create_empty_figure("No irradiation telemetry available.")

    ts = df.groupby('DATE_TIME')['IRRADIATION'].mean().reset_index()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ts['DATE_TIME'],
        y=ts['IRRADIATION'],
        mode='lines',
        name='Irradiation (kW/m²)',
        fill='tozeroy',
        fillcolor='rgba(241, 196, 15, 0.2)',
        line=dict(color=COLOR_IRR, width=2),
        hovertemplate='%{x|%Y-%m-%d %H:%M}<br>Irradiation: %{y:.3f} kW/m²<extra></extra>'
    ))
    fig.update_layout(
        title="<b>Solar Irradiance (Pyranometer) Over Time</b>",
        xaxis=dict(title="Timestamp", gridcolor=GRID_COLOR),
        yaxis=dict(title="Irradiation (kW/m²)", gridcolor=GRID_COLOR, ticksuffix=" kW/m²"),
        template="plotly_white",
        height=380,
        margin=dict(l=50, r=30, t=50, b=50)
    )
    return fig


def plot_ambient_temperature_trend(df: pd.DataFrame) -> go.Figure:
    """Dedicated time-series line chart for ambient air temperature (°C)."""
    if df.empty or 'DATE_TIME' not in df.columns or 'AMBIENT_TEMPERATURE' not in df.columns:
        return _create_empty_figure("No ambient temperature telemetry available.")

    ts = df.groupby('DATE_TIME')['AMBIENT_TEMPERATURE'].mean().reset_index()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ts['DATE_TIME'],
        y=ts['AMBIENT_TEMPERATURE'],
        mode='lines',
        name='Ambient Temp (°C)',
        line=dict(color=COLOR_AMB_TEMP, width=2),
        hovertemplate='%{x|%Y-%m-%d %H:%M}<br>Ambient Temp: %{y:.1f} °C<extra></extra>'
    ))
    fig.update_layout(
        title="<b>Ambient Air Temperature Over Time</b>",
        xaxis=dict(title="Timestamp", gridcolor=GRID_COLOR),
        yaxis=dict(title="Ambient Temp (°C)", gridcolor=GRID_COLOR, ticksuffix=" °C"),
        template="plotly_white",
        height=380,
        margin=dict(l=50, r=30, t=50, b=50)
    )
    return fig


def plot_module_temperature_trend(df: pd.DataFrame) -> go.Figure:
    """Dedicated time-series line chart for panel module temperature (°C)."""
    if df.empty or 'DATE_TIME' not in df.columns or 'MODULE_TEMPERATURE' not in df.columns:
        return _create_empty_figure("No module temperature telemetry available.")

    ts = df.groupby('DATE_TIME')['MODULE_TEMPERATURE'].mean().reset_index()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ts['DATE_TIME'],
        y=ts['MODULE_TEMPERATURE'],
        mode='lines',
        name='Module Temp (°C)',
        line=dict(color=COLOR_MOD_TEMP, width=2),
        hovertemplate='%{x|%Y-%m-%d %H:%M}<br>Module Temp: %{y:.1f} °C<extra></extra>'
    ))
    fig.update_layout(
        title="<b>Solar PV Module Temperature Over Time</b>",
        xaxis=dict(title="Timestamp", gridcolor=GRID_COLOR),
        yaxis=dict(title="Module Temp (°C)", gridcolor=GRID_COLOR, ticksuffix=" °C"),
        template="plotly_white",
        height=380,
        margin=dict(l=50, r=30, t=50, b=50)
    )
    return fig


# ==============================================================================
# 4. CORRELATION & CONVERSION DIAGNOSTICS
# ==============================================================================

def plot_dc_vs_ac_scatter(df: pd.DataFrame, max_samples: int = 3500) -> go.Figure:
    """
    DC Power vs. AC Power scatter plot with nominal 97.7% physical inverter conversion line.
    Helps solar technicians visually detect clipped, saturated, or faulty inverters.
    """
    if df.empty:
        return _create_empty_figure("No telemetry available for DC vs AC scatter.")

    df_clean = _prepare_power_columns(df)
    
    # Filter daylight rows where DC power > 10 kW to inspect active generation
    daylight = df_clean[df_clean['DC_POWER_KW'] > 10.0]
    if daylight.empty:
        daylight = df_clean

    # Downsample if dataset is large to maintain smooth interactive 60fps rendering
    if len(daylight) > max_samples:
        sample_df = daylight.sample(n=max_samples, random_state=42)
    else:
        sample_df = daylight

    max_p = max(sample_df['DC_POWER_KW'].max(), sample_df['AC_POWER'].max()) * 1.05

    fig = go.Figure()

    # Empirical scatter points
    fig.add_trace(go.Scatter(
        x=sample_df['DC_POWER_KW'],
        y=sample_df['AC_POWER'],
        mode='markers',
        name='Telemetry Observations',
        marker=dict(
            color=sample_df['MODULE_TEMPERATURE'],
            colorscale='Viridis',
            size=5,
            opacity=0.6,
            colorbar=dict(title="Module Temp (°C)", x=1.02)
        ),
        hovertemplate='DC Power: %{x:.1f} kW<br>AC Power: %{y:.1f} kW<extra></extra>'
    ))

    # Theoretical 97.7% nominal conversion line (AC = 0.977 * DC)
    ref_x = np.linspace(0, max_p, 50)
    fig.add_trace(go.Scatter(
        x=ref_x,
        y=0.977 * ref_x,
        mode='lines',
        name='Nominal Inverter Line (η = 97.7%)',
        line=dict(color="#e74c3c", width=2, dash='dash'),
        hoverinfo='skip'
    ))

    fig.update_layout(
        title="<b>Inverter Conversion Physics: DC Input vs AC Output Power</b>",
        xaxis=dict(title="Direct Current Input: DC Power (kW)", gridcolor=GRID_COLOR, range=[0, max_p]),
        yaxis=dict(title="Alternating Current Output: AC Power (kW)", gridcolor=GRID_COLOR, range=[0, max_p]),
        template="plotly_white",
        height=430,
        margin=dict(l=50, r=40, t=50, b=50)
    )
    return fig


def plot_irradiance_vs_power(df: pd.DataFrame, max_samples: int = 3500) -> go.Figure:
    """
    Irradiation vs. DC and AC Power scatter plot showing the photoelectric response curve.
    """
    if df.empty or 'IRRADIATION' not in df.columns:
        return _create_empty_figure("No irradiance telemetry available.")

    df_clean = _prepare_power_columns(df)
    daylight = df_clean[df_clean['IRRADIATION'] > 0.01]
    if daylight.empty:
        daylight = df_clean

    if len(daylight) > max_samples:
        sample_df = daylight.sample(n=max_samples, random_state=42)
    else:
        sample_df = daylight

    fig = go.Figure()

    # Irradiation vs DC Power
    fig.add_trace(go.Scatter(
        x=sample_df['IRRADIATION'],
        y=sample_df['DC_POWER_KW'],
        mode='markers',
        name='DC Power (kW)',
        marker=dict(color=COLOR_DC, size=4, opacity=0.5),
        hovertemplate='Irradiation: %{x:.3f} kW/m²<br>DC Power: %{y:.1f} kW<extra></extra>'
    ))

    # Irradiation vs AC Power
    fig.add_trace(go.Scatter(
        x=sample_df['IRRADIATION'],
        y=sample_df['AC_POWER'],
        mode='markers',
        name='AC Power (kW)',
        marker=dict(color=COLOR_AC, size=4, opacity=0.5),
        hovertemplate='Irradiation: %{x:.3f} kW/m²<br>AC Power: %{y:.1f} kW<extra></extra>'
    ))

    fig.update_layout(
        title="<b>Photoelectric Response: Solar Irradiance vs Power Output</b>",
        xaxis=dict(title="Solar Irradiance (kW/m²)", gridcolor=GRID_COLOR, ticksuffix=" kW/m²"),
        yaxis=dict(title="Generated Power (kW)", gridcolor=GRID_COLOR, ticksuffix=" kW"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_white",
        height=420,
        margin=dict(l=50, r=30, t=50, b=50)
    )
    return fig


def plot_irradiance_vs_dc_scatter(df: pd.DataFrame, max_samples: int = 3500) -> go.Figure:
    """Dedicated scatter plot of Solar Irradiance vs DC Power."""
    if df.empty or 'IRRADIATION' not in df.columns:
        return _create_empty_figure("No irradiance telemetry available.")

    df_clean = _prepare_power_columns(df)
    daylight = df_clean[df_clean['IRRADIATION'] > 0.01]
    if daylight.empty:
        daylight = df_clean
    sample_df = daylight.sample(n=min(len(daylight), max_samples), random_state=42)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=sample_df['IRRADIATION'],
        y=sample_df['DC_POWER_KW'],
        mode='markers',
        name='DC Power',
        marker=dict(color=COLOR_DC, size=4, opacity=0.6),
        hovertemplate='Irradiation: %{x:.3f} kW/m²<br>DC Power: %{y:.1f} kW<extra></extra>'
    ))
    fig.update_layout(
        title="<b>Photoelectric Response: Solar Irradiance vs DC String Power</b>",
        xaxis=dict(title="Solar Irradiance (kW/m²)", gridcolor=GRID_COLOR, ticksuffix=" kW/m²"),
        yaxis=dict(title="DC Power (kW)", gridcolor=GRID_COLOR, ticksuffix=" kW"),
        template="plotly_white",
        height=400,
        margin=dict(l=50, r=30, t=50, b=50)
    )
    return fig


def plot_irradiance_vs_ac_scatter(df: pd.DataFrame, max_samples: int = 3500) -> go.Figure:
    """Dedicated scatter plot of Solar Irradiance vs AC Power."""
    if df.empty or 'IRRADIATION' not in df.columns:
        return _create_empty_figure("No irradiance telemetry available.")

    daylight = df[df['IRRADIATION'] > 0.01]
    if daylight.empty:
        daylight = df
    sample_df = daylight.sample(n=min(len(daylight), max_samples), random_state=42)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=sample_df['IRRADIATION'],
        y=sample_df['AC_POWER'],
        mode='markers',
        name='AC Power',
        marker=dict(color=COLOR_AC, size=4, opacity=0.6),
        hovertemplate='Irradiation: %{x:.3f} kW/m²<br>AC Power: %{y:.1f} kW<extra></extra>'
    ))
    fig.update_layout(
        title="<b>Photoelectric Response: Solar Irradiance vs AC Grid Power</b>",
        xaxis=dict(title="Solar Irradiance (kW/m²)", gridcolor=GRID_COLOR, ticksuffix=" kW/m²"),
        yaxis=dict(title="AC Power (kW)", gridcolor=GRID_COLOR, ticksuffix=" kW"),
        template="plotly_white",
        height=400,
        margin=dict(l=50, r=30, t=50, b=50)
    )
    return fig


# ==============================================================================
# 5. DIURNAL PROFILE (24-HOUR GENERATION CURVE)
# ==============================================================================

def plot_diurnal_profile(df: pd.DataFrame) -> go.Figure:
    """
    Calculates the 24-hour diurnal profile showing mean power and irradiance for each hour of the day.
    Illustrates typical sunrise, midday peak (11:00-13:00), and sunset dropoff.
    """
    if df.empty or 'HOUR' not in df.columns:
        return _create_empty_figure("No hourly telemetry available.")

    df_clean = _prepare_power_columns(df)
    hourly = df_clean.groupby('HOUR').agg({
        'DC_POWER_KW': 'mean',
        'AC_POWER': 'mean',
        'IRRADIATION': 'mean'
    }).reset_index()

    fig = go.Figure()

    # DC Power
    fig.add_trace(go.Scatter(
        x=hourly['HOUR'],
        y=hourly['DC_POWER_KW'],
        mode='lines+markers',
        name='Mean DC Power (kW)',
        line=dict(color=COLOR_DC, width=3),
        marker=dict(size=6),
        hovertemplate='Hour %{x}:00<br>DC Power: %{y:.1f} kW<extra></extra>'
    ))

    # AC Power
    fig.add_trace(go.Scatter(
        x=hourly['HOUR'],
        y=hourly['AC_POWER'],
        mode='lines+markers',
        name='Mean AC Power (kW)',
        line=dict(color=COLOR_AC, width=3),
        marker=dict(size=6),
        hovertemplate='Hour %{x}:00<br>AC Power: %{y:.1f} kW<extra></extra>'
    ))

    # Hourly Irradiation on secondary axis
    fig.add_trace(go.Scatter(
        x=hourly['HOUR'],
        y=hourly['IRRADIATION'],
        name='Mean Irradiance (kW/m²)',
        yaxis='y2',
        line=dict(color=COLOR_IRR, width=2, dash='dot'),
        marker=dict(size=5),
        hovertemplate='Hour %{x}:00<br>Irradiance: %{y:.3f} kW/m²<extra></extra>'
    ))

    fig.update_layout(
        title="<b>Facility 24-Hour Diurnal Generation Profile</b>",
        xaxis=dict(
            title="Hour of Day (00:00 - 23:00)",
            tickmode='linear',
            tick0=0,
            dtick=2,
            gridcolor=GRID_COLOR
        ),
        yaxis=dict(
            title="Average Power (kW)",
            gridcolor=GRID_COLOR,
            ticksuffix=" kW"
        ),
        yaxis2=dict(
            title=dict(text="Irradiance (kW/m²)", font=dict(color="#d4ac0d")),
            tickfont=dict(color="#d4ac0d"),
            overlaying='y',
            side='right',
            showgrid=False,
            ticksuffix=" kW/m²"
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_white",
        height=400,
        margin=dict(l=50, r=60, t=60, b=50)
    )
    return fig
