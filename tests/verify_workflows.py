"""
Phase 13 Task 10: Complete Data Flow Verification Script
Tests the 5 core end-to-end operational workflows:
- Workflow A: Main Dashboard Telemetry & KPI Lifecycle
- Workflow B: Cross-Plant Comparison & Inverter Rankings
- Workflow C: Weather Monitoring & Thermal Gradient Analysis
- Workflow D: Machine Learning Power Forecasting Engine
- Workflow E: Model Performance Benchmarking & Artifact Ingestion
"""

import sys
from pathlib import Path
import time
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.data_processing.data_loader import load_featured_data, get_dataset_metadata
from backend.data_processing.dashboard_service import (
    filter_solar_data,
    get_overall_kpis,
    get_plant_comparison_summary,
    get_inverter_rankings
)
from backend.models.prediction_service import PredictionService
from frontend.components.charts import (
    plot_power_time_series,
    plot_daily_generation_trend,
    plot_weather_time_series,
    plot_temperature_trends
)

def run_all_workflows():
    print("=" * 70)
    print("PHASE 13 TASK 10: COMPLETE WORKFLOW DATA INTEGRATION VERIFICATION")
    print("=" * 70)

    # --------------------------------------------------------------------
    # WORKFLOW A: MAIN DASHBOARD LIFECYCLE
    # --------------------------------------------------------------------
    print("\n[WORKFLOW A: MAIN DASHBOARD LIFECYCLE]")
    t0 = time.time()
    df = load_featured_data()
    kpis = get_overall_kpis(df)
    fig_p = plot_power_time_series(df)
    fig_d = plot_daily_generation_trend(df)
    t_a = time.time() - t0

    assert len(df) == 136476
    assert kpis['total_energy_dispatched_mwh'] > 9300.0
    assert len(fig_p.data) == 2  # DC and AC curves
    assert len(fig_d.data) == 1  # Daily energy bars

    print(f"-> Ingestion: {len(df):,} records in {t_a:.3f} s")
    print(f"-> Total Clean Energy Dispatched: {kpis['total_energy_dispatched_mwh']:,.2f} MWh")
    print(f"-> Mean DC Power: {kpis['mean_dc_power_kw']:.2f} kW | Mean AC Power: {kpis['mean_ac_power_kw']:.2f} kW")
    print("-> Status: WORKFLOW A VERIFIED")

    # --------------------------------------------------------------------
    # WORKFLOW B: PLANT COMPARISON LIFECYCLE
    # --------------------------------------------------------------------
    print("\n[WORKFLOW B: PLANT COMPARISON LIFECYCLE]")
    comp_df = get_plant_comparison_summary(df)
    inverter_df = get_inverter_rankings(df)
    p1_mwh = comp_df[comp_df['Plant'] == 'Plant 1']['Total_Energy_MWh'].values[0]
    p2_mwh = comp_df[comp_df['Plant'] == 'Plant 2']['Total_Energy_MWh'].values[0]

    assert len(comp_df) == 2
    assert len(inverter_df) == 44
    assert p1_mwh > p2_mwh

    print(f"-> Plant 1 Generation: {p1_mwh:,.2f} MWh ({comp_df.loc[0, 'Unique_Inverters']} Inverters)")
    print(f"-> Plant 2 Generation: {p2_mwh:,.2f} MWh ({comp_df.loc[1, 'Unique_Inverters']} Inverters)")
    print(f"-> Conversion Efficiency: Plant 1 ({comp_df.loc[0, 'Inverter_Efficiency_Pct']:.2f}%) vs Plant 2 ({comp_df.loc[1, 'Inverter_Efficiency_Pct']:.2f}%)")
    print("-> Status: WORKFLOW B VERIFIED")

    # --------------------------------------------------------------------
    # WORKFLOW C: WEATHER MONITORING LIFECYCLE
    # --------------------------------------------------------------------
    print("\n[WORKFLOW C: WEATHER MONITORING LIFECYCLE]")
    df_w = filter_solar_data(df, start_date='2020-05-20', end_date='2020-05-26')
    fig_w = plot_weather_time_series(df_w)
    fig_t = plot_temperature_trends(df_w)
    mean_irr = df_w[df_w['IRRADIATION'] > 0]['IRRADIATION'].mean()
    mean_mod = df_w[df_w['IRRADIATION'] > 0]['MODULE_TEMPERATURE'].mean()
    mean_amb = df_w['AMBIENT_TEMPERATURE'].mean()

    assert len(df_w) > 0
    assert len(fig_w.data) == 3
    assert len(fig_t.data) == 2

    print(f"-> Filtered Observation Window: {len(df_w):,} records (7 days)")
    print(f"-> Daylight Solar Irradiance: {mean_irr:.3f} kW/m²")
    print(f"-> Module Surface Temp: {mean_mod:.1f} °C | Ambient Air Temp: {mean_amb:.1f} °C")
    print(f"-> Mean Thermal Gradient (ΔT): +{mean_mod - mean_amb:.1f} °C")
    print("-> Status: WORKFLOW C VERIFIED")

    # --------------------------------------------------------------------
    # WORKFLOW D: POWER PREDICTION LIFECYCLE
    # --------------------------------------------------------------------
    print("\n[WORKFLOW D: POWER PREDICTION LIFECYCLE]")
    service = PredictionService()
    pred = service.predict_from_raw_telemetry(
        irradiation=0.720,
        module_temp=51.5,
        ambient_temp=33.0,
        hour=12.5,
        day_of_year=155,
        plant_id=1
    )

    assert pred['status'] == 'SUCCESS'
    assert pred['predicted_dc_power_kw'] > 900.0
    assert pred['predicted_ac_power_kw'] > 850.0
    assert 95.0 <= pred['inverter_efficiency_pct'] <= 100.0

    print("-> User Inputs: Irradiance = 0.720 kW/m², Mod Temp = 51.5 °C, Amb Temp = 33.0 °C, Hour = 12:30")
    print(f"-> Derived Features: ΔT = +{pred['derived_features']['TEMP_DIFF']} °C, Effective Irr = {pred['derived_features']['EFFECTIVE_IRRADIANCE']} kW/m²")
    print(f"-> Predictions: DC String = {pred['predicted_dc_power_kw']:,.1f} kW | AC Grid = {pred['predicted_ac_power_kw']:,.1f} kW")
    print(f"-> Implied Efficiency: {pred['inverter_efficiency_pct']:.2f}% (Nominal Healthy)")
    print("-> Status: WORKFLOW D VERIFIED")

    # --------------------------------------------------------------------
    # WORKFLOW E: MODEL PERFORMANCE LIFECYCLE
    # --------------------------------------------------------------------
    print("\n[WORKFLOW E: MODEL PERFORMANCE LIFECYCLE]")
    eval_df = pd.read_csv('data/processed/final_model_evaluation.csv')
    rf_ac = eval_df[(eval_df['Model'] == 'Random Forest') & (eval_df['Target'] == 'AC_POWER')].iloc[0]
    lr_ac = eval_df[(eval_df['Model'] == 'Linear Regression') & (eval_df['Target'] == 'AC_POWER')].iloc[0]

    assert len(eval_df) == 8
    print(f"-> Evaluated Algorithms: {len(eval_df)} rows across Linear, Ridge, Random Forest, Dummy")
    print(f"-> Champion AC Model (Random Forest): MAE = {rf_ac['MAE']:.2f} kW | R² = {rf_ac['R2']:.4f}")
    print(f"-> Baseline Model (Linear Regression): MAE = {lr_ac['MAE']:.2f} kW | R² = {lr_ac['R2']:.4f}")
    print(f"-> Error Reduction: -{lr_ac['MAE'] - rf_ac['MAE']:.2f} kW (-{(lr_ac['MAE'] - rf_ac['MAE'])/lr_ac['MAE']*100:.1f}%)")
    print("-> Status: WORKFLOW E VERIFIED")

    print("\n" + "=" * 70)
    print("ALL 5 END-TO-END DATA FLOW WORKFLOWS PASSED WITH 100% SUCCESS!")
    print("=" * 70)

if __name__ == "__main__":
    run_all_workflows()
