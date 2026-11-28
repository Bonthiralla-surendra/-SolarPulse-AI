"""
Phase 11 Task 6 & 7: Dashboard Data Service Module
Provides analytical aggregations, KPI summaries, diurnal time profiles,
inverter performance metrics, and multi-criteria data filtering functions.
Strictly distinguishes instantaneous power (kW) from cumulative energy (kWh/MWh).
"""

import sys
from pathlib import Path
from typing import Optional, Dict, Any, List, Union
from datetime import datetime, date
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.data_processing.data_loader import load_featured_data

# ==============================================================================
# 1. MULTI-CRITERIA DATA FILTERING (TASK 7)
# ==============================================================================
def filter_solar_data(df: Optional[pd.DataFrame] = None,
                      plant_id: Optional[int] = None,
                      start_date: Optional[Union[str, date, pd.Timestamp]] = None,
                      end_date: Optional[Union[str, date, pd.Timestamp]] = None,
                      start_hour: Optional[float] = None,
                      end_hour: Optional[float] = None,
                      inverters: Optional[Union[str, List[str]]] = None) -> pd.DataFrame:
    """
    Applies multi-criteria filtering across plant, date range, diurnal time, and inverters.
    
    Parameters:
        df: Optional input DataFrame (loads cached master dataset if None).
        plant_id: 1 for Plant 1, 2 for Plant 2, or None for both.
        start_date: Inclusive start date (string 'YYYY-MM-DD' or date object).
        end_date: Inclusive end date (string 'YYYY-MM-DD' or date object).
        start_hour: Earliest decimal hour (e.g., 6.0 for 06:00).
        end_hour: Latest decimal hour (e.g., 18.5 for 18:30).
        inverters: Single inverter key string or list of inverter keys.
        
    Returns:
        pd.DataFrame: Filtered DataFrame preserving chronological ordering.
    """
    if df is None:
        df = load_featured_data(use_cache=True)
    else:
        df = df.copy()

    # 1. Filter by Plant
    if plant_id is not None:
        if plant_id not in [1, 2]:
            raise ValueError(f"Invalid plant_id: {plant_id}. Allowed values are 1 or 2.")
        is_plant_2_val = 1 if plant_id == 2 else 0
        df = df[df['IS_PLANT_2'] == is_plant_2_val]

    # 2. Filter by Date Range
    if start_date is not None:
        start_ts = pd.to_datetime(start_date)
        df = df[df['DATE_TIME'] >= start_ts]

    if end_date is not None:
        # Include through the end of the specified day (23:59:59)
        end_ts = pd.to_datetime(end_date) + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
        df = df[df['DATE_TIME'] <= end_ts]

    if start_date is not None and end_date is not None:
        if pd.to_datetime(start_date) > pd.to_datetime(end_date):
            raise ValueError(f"start_date ({start_date}) cannot be after end_date ({end_date}).")

    # 3. Filter by Diurnal Time Range
    if start_hour is not None:
        if not (0.0 <= start_hour <= 24.0):
            raise ValueError(f"start_hour ({start_hour}) must be between 0.0 and 24.0.")
        df = df[df['TIME_DECIMAL'] >= start_hour]

    if end_hour is not None:
        if not (0.0 <= end_hour <= 24.0):
            raise ValueError(f"end_hour ({end_hour}) must be between 0.0 and 24.0.")
        df = df[df['TIME_DECIMAL'] <= end_hour]

    if start_hour is not None and end_hour is not None:
        if start_hour > end_hour:
            raise ValueError(f"start_hour ({start_hour}) cannot be greater than end_hour ({end_hour}).")

    # 4. Filter by Inverters
    if inverters is not None:
        if isinstance(inverters, str):
            inverters = [inverters]
        elif not isinstance(inverters, list):
            raise TypeError(f"inverters must be a string or list of strings, got {type(inverters)}")

        available_inverters = set(df['SOURCE_KEY'].unique())
        valid_inverters = [inv for inv in inverters if inv in available_inverters]
        if not valid_inverters:
            return pd.DataFrame(columns=df.columns)

        df = df[df['SOURCE_KEY'].isin(valid_inverters)]

    # 5. Preserve strict chronological and inverter sorting
    if 'DATE_TIME' in df.columns:
        df = df.sort_values(by=['DATE_TIME', 'SOURCE_KEY'] if 'SOURCE_KEY' in df.columns else ['DATE_TIME']).reset_index(drop=True)

    return df

# ==============================================================================
# 2. AGGREGATED METRICS & KPI SERVICES (TASK 6)
# ==============================================================================
def get_overall_kpis(df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """
    Computes high-level Key Performance Indicators (KPIs) across the solar facilities.
    Calculates true energy in MWh using 15-minute interval integration (0.25 hours).
    """
    if df is None:
        df = load_featured_data(use_cache=True)

    if df.empty:
        return {
            "mean_dc_power_kw": 0.0, "mean_ac_power_kw": 0.0,
            "mean_daylight_ac_power_kw": 0.0, "peak_dc_power_kw": 0.0,
            "peak_ac_power_kw": 0.0, "overall_inverter_efficiency_pct": 0.0,
            "total_energy_dispatched_mwh": 0.0, "total_dc_energy_generated_mwh": 0.0,
            "mean_daylight_irradiation_kw_m2": 0.0, "peak_irradiation_kw_m2": 0.0,
            "mean_daylight_module_temp_c": 0.0, "mean_ambient_temp_c": 0.0,
            "total_active_inverters": 0, "total_telemetry_records": 0,
            "monitoring_period": "N/A"
        }

    daylight_mask = df['IRRADIATION'] > 0.0
    daylight_df = df[daylight_mask]

    mean_dc_kw = float(df['DC_POWER_KW'].mean())
    mean_ac_kw = float(df['AC_POWER'].mean())
    max_dc_kw = float(df['DC_POWER_KW'].max())
    max_ac_kw = float(df['AC_POWER'].max())

    mean_daylight_ac_kw = float(daylight_df['AC_POWER'].mean()) if not daylight_df.empty else 0.0
    efficiency_pct = (mean_ac_kw / mean_dc_kw * 100.0) if mean_dc_kw > 0 else 0.0

    mean_irr = float(daylight_df['IRRADIATION'].mean()) if not daylight_df.empty else 0.0
    max_irr = float(df['IRRADIATION'].max())
    mean_mod_temp = float(daylight_df['MODULE_TEMPERATURE'].mean()) if not daylight_df.empty else 0.0
    mean_amb_temp = float(df['AMBIENT_TEMPERATURE'].mean())

    total_energy_mwh = float((df['AC_POWER'] * 0.25).sum() / 1000.0)
    total_dc_energy_mwh = float((df['DC_POWER_KW'] * 0.25).sum() / 1000.0)

    total_inverters = int(df['SOURCE_KEY'].nunique()) if 'SOURCE_KEY' in df.columns else 0
    total_records = len(df)
    min_date = str(df['DATE_TIME'].min().date())
    max_date = str(df['DATE_TIME'].max().date())

    return {
        "mean_dc_power_kw": round(mean_dc_kw, 2),
        "mean_ac_power_kw": round(mean_ac_kw, 2),
        "mean_daylight_ac_power_kw": round(mean_daylight_ac_kw, 2),
        "peak_dc_power_kw": round(max_dc_kw, 2),
        "peak_ac_power_kw": round(max_ac_kw, 2),
        "overall_inverter_efficiency_pct": round(efficiency_pct, 2),
        "total_energy_dispatched_mwh": round(total_energy_mwh, 2),
        "total_dc_energy_generated_mwh": round(total_dc_energy_mwh, 2),
        "mean_daylight_irradiation_kw_m2": round(mean_irr, 3),
        "peak_irradiation_kw_m2": round(max_irr, 3),
        "mean_daylight_module_temp_c": round(mean_mod_temp, 1),
        "mean_ambient_temp_c": round(mean_amb_temp, 1),
        "total_active_inverters": total_inverters,
        "total_telemetry_records": total_records,
        "monitoring_period": f"{min_date} to {max_date}"
    }

def get_plant_comparison_summary(df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    Computes a comparative benchmark between Plant 1 and Plant 2.
    """
    if df is None:
        df = load_featured_data(use_cache=True)

    rows = []
    for plant_id, is_plant_2_val in [(1, 0), (2, 1)]:
        plant_sub = df[df['IS_PLANT_2'] == is_plant_2_val]
        if plant_sub.empty:
            continue
        daylight_sub = plant_sub[plant_sub['IRRADIATION'] > 0.0]

        mean_dc = plant_sub['DC_POWER_KW'].mean()
        mean_ac = plant_sub['AC_POWER'].mean()
        eff = (mean_ac / mean_dc * 100.0) if mean_dc > 0 else 0.0
        energy_mwh = (plant_sub['AC_POWER'] * 0.25).sum() / 1000.0
        mean_irr = daylight_sub['IRRADIATION'].mean() if not daylight_sub.empty else 0.0
        mean_mod_t = daylight_sub['MODULE_TEMPERATURE'].mean() if not daylight_sub.empty else 0.0

        rows.append({
            "Plant": f"Plant {plant_id}",
            "Total_Readings": len(plant_sub),
            "Unique_Inverters": plant_sub['SOURCE_KEY'].nunique(),
            "Mean_DC_Power_kW": round(mean_dc, 2),
            "Mean_AC_Power_kW": round(mean_ac, 2),
            "Peak_AC_Power_kW": round(plant_sub['AC_POWER'].max(), 2),
            "Inverter_Efficiency_Pct": round(eff, 2),
            "Total_Energy_MWh": round(energy_mwh, 2),
            "Mean_Daylight_Irr_kW_m2": round(mean_irr, 3),
            "Mean_Module_Temp_C": round(mean_mod_t, 1)
        })

    return pd.DataFrame(rows)

def get_diurnal_generation_trends(df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    Calculates the 24-hour diurnal generation curve aggregated by 15-minute time intervals.
    """
    if df is None:
        df = load_featured_data(use_cache=True)

    if df.empty:
        return pd.DataFrame()

    grouped = df.groupby('TIME_DECIMAL').agg(
        Mean_DC_Power_kW=('DC_POWER_KW', 'mean'),
        Mean_AC_Power_kW=('AC_POWER', 'mean'),
        Std_AC_Power_kW=('AC_POWER', 'std'),
        Mean_Irradiation=('IRRADIATION', 'mean'),
        Mean_Module_Temp=('MODULE_TEMPERATURE', 'mean'),
        Mean_Ambient_Temp=('AMBIENT_TEMPERATURE', 'mean')
    ).reset_index()

    grouped['Clock_Time'] = grouped['TIME_DECIMAL'].apply(
        lambda t: f"{int(t):02d}:{int((t % 1) * 60):02d}"
    )

    return grouped.round(2)

def get_inverter_rankings(df: Optional[pd.DataFrame] = None, plant_id: Optional[int] = None) -> pd.DataFrame:
    """
    Ranks inverters by generation output and flags potential underperformance.
    """
    if df is None:
        df = load_featured_data(use_cache=True)

    if plant_id is not None:
        plant_val = 1 if plant_id == 2 else 0
        df = df[df['IS_PLANT_2'] == plant_val]

    if df.empty:
        return pd.DataFrame()

    dc_col = 'DC_POWER_KW' if 'DC_POWER_KW' in df.columns else 'DC_POWER'
    grouped = df.groupby(['SOURCE_KEY', 'IS_PLANT_2']).agg(
        Mean_DC_Power_kW=(dc_col, 'mean'),
        Mean_AC_Power_kW=('AC_POWER', 'mean'),
        Peak_AC_Power_kW=('AC_POWER', 'max'),
        Total_Energy_MWh=('AC_POWER', lambda p: (p * 0.25).sum() / 1000.0),
        Total_Observations=('AC_POWER', 'count')
    ).reset_index()

    plant_means = grouped.groupby('IS_PLANT_2')['Mean_AC_Power_kW'].transform('mean')
    grouped['Performance_Ratio_Pct'] = (grouped['Mean_AC_Power_kW'] / plant_means) * 100.0
    grouped['Plant'] = grouped['IS_PLANT_2'].map({0: 'Plant 1', 1: 'Plant 2'})

    def classify_status(ratio):
        if ratio >= 98.0:
            return "Optimal"
        elif ratio >= 90.0:
            return "Normal"
        elif ratio >= 80.0:
            return "Moderate Soiling"
        else:
            return "Severe Underperformance / Fault"

    grouped['Health_Status'] = grouped['Performance_Ratio_Pct'].apply(classify_status)
    grouped = grouped.sort_values(by='Mean_AC_Power_kW', ascending=False).reset_index(drop=True)

    cols_order = [
        'Plant', 'SOURCE_KEY', 'Mean_DC_Power_kW', 'Mean_AC_Power_kW', 'Peak_AC_Power_kW',
        'Total_Energy_MWh', 'Performance_Ratio_Pct', 'Health_Status'
    ]
    return grouped[cols_order].round(2)

if __name__ == "__main__":
    print("=" * 75)
    print("TESTING DATA FILTERING FUNCTIONS (TASK 7)")
    print("=" * 75)

    # Test 1: Filter by Plant 1 only
    df_p1 = filter_solar_data(plant_id=1)
    print(f"1. Filtered Plant 1: {len(df_p1):,} rows (All IS_PLANT_2 == 0: {(df_p1['IS_PLANT_2'] == 0).all()})")

    # Test 2: Filter by specific date range (June 11 to June 13, 2020)
    df_dates = filter_solar_data(start_date="2020-06-11", end_date="2020-06-13")
    print(f"2. Filtered Dates (June 11-13): {len(df_dates):,} rows ({df_dates['DATE_TIME'].min()} to {df_dates['DATE_TIME'].max()})")

    # Test 3: Filter by midday hours only (11:00 to 14:00)
    df_noon = filter_solar_data(start_hour=11.0, end_hour=14.0)
    print(f"3. Filtered Peak Hours (11:00-14:00): {len(df_noon):,} rows (Hours: [{df_noon['TIME_DECIMAL'].min()}, {df_noon['TIME_DECIMAL'].max()}])")

    # Test 4: Combined multi-criteria filter (Plant 1, June 12, 10:00 to 15:00, 2 specific inverters)
    test_inverters = ['adLQvlD726eNBSB', '1IF53ai7Xc0U56Y']
    df_combo = filter_solar_data(
        plant_id=1,
        start_date="2020-06-12",
        end_date="2020-06-12",
        start_hour=10.0,
        end_hour=15.0,
        inverters=test_inverters
    )
    print(f"4. Combined Filter: {len(df_combo)} rows for inverters {test_inverters}")
    print(df_combo[['DATE_TIME', 'SOURCE_KEY', 'TIME_DECIMAL', 'AC_POWER', 'IRRADIATION']].head(4).to_string(index=False))

    # Test 5: Input validation error testing
    try:
        filter_solar_data(start_date="2020-06-15", end_date="2020-06-10")
    except ValueError as e:
        print(f"\n5. Caught Expected Date Validation Error: {e}")
