"""
Phase 14 Task 7: Comprehensive Backend Verification Script
Tests and verifies every backend module, return types, filtering,
KPI calculations, and defensive error handling.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import verify_system_integrity
from backend.data_processing.data_loader import (
    load_featured_data,
    load_plant_data,
    get_dataset_metadata
)
from backend.data_processing.dashboard_service import (
    get_overall_kpis,
    get_plant_comparison_summary,
    get_diurnal_generation_trends,
    get_inverter_rankings,
    filter_solar_data
)
from backend.models.prediction_service import get_prediction_service
from backend.api import (
    root_info,
    health_check,
    get_plants_info,
    get_facility_summary,
    get_trends,
    get_inverter_status,
    predict_from_raw,
    RawTelemetryRequest
)

def test_backend_modules():
    print("=" * 75)
    print("PHASE 14 TASK 7: BACKEND SERVICES & API VERIFICATION")
    print("=" * 75)

    # 1. Dataset Loading
    print("\n--- 1. Testing Dataset Loading Module (data_loader.py) ---")
    df = load_featured_data(use_cache=True)
    assert isinstance(df, pd.DataFrame), "Returned object is not DataFrame"
    assert len(df) == 136476
    print(f"  [OK] load_featured_data() -> Return Type: pd.DataFrame, Shape: {df.shape}")
    
    meta = get_dataset_metadata()
    assert isinstance(meta, dict), "Returned metadata is not a dict"
    print(f"  [OK] get_dataset_metadata() -> Return Type: dict, Total Records: {meta['total_records']}, Inverters: {meta['total_unique_inverters']}")

    # 2. Plant Filtering
    print("\n--- 2. Testing Plant Filtering ---")
    p1_df = load_plant_data(1)
    p2_df = load_plant_data(2)
    assert len(p1_df) == 68778 and (p1_df['IS_PLANT_2'] == 0).all()
    assert len(p2_df) == 67698 and (p2_df['IS_PLANT_2'] == 1).all()
    print(f"  [OK] Plant 1 data: {len(p1_df):,} rows (IS_PLANT_2 strictly 0)")
    print(f"  [OK] Plant 2 data: {len(p2_df):,} rows (IS_PLANT_2 strictly 1)")

    # 3. Date & Hour Filtering
    print("\n--- 3. Testing Date & Hour Filtering ---")
    filtered_date = filter_solar_data(start_date="2020-06-01", end_date="2020-06-05")
    assert isinstance(filtered_date, pd.DataFrame)
    print(f"  [OK] filter_solar_data(start_date='2020-06-01', end_date='2020-06-05') -> {len(filtered_date):,} rows")
    
    filtered_hour = filter_solar_data(start_hour=10.0, end_hour=14.0)
    assert (filtered_hour['TIME_DECIMAL'] >= 10.0).all() and (filtered_hour['TIME_DECIMAL'] <= 14.0).all()
    print(f"  [OK] filter_solar_data(start_hour=10.0, end_hour=14.0) -> {len(filtered_hour):,} rows (All within [10.0, 14.0])")

    # 4. Inverter Filtering
    print("\n--- 4. Testing Inverter Filtering ---")
    test_inv = 'adLQvlD726eNBSB'
    inv_df = filter_solar_data(inverters=test_inv)
    assert (inv_df['SOURCE_KEY'] == test_inv).all()
    print(f"  [OK] filter_solar_data(inverters='{test_inv}') -> {len(inv_df):,} rows (100% matched to target inverter)")

    # 5. Dashboard Data Service & Summary KPIs
    print("\n--- 5. Testing Dashboard Data Service (dashboard_service.py) ---")
    kpis = get_overall_kpis()
    assert isinstance(kpis, dict)
    print("  [OK] get_overall_kpis() -> Return Type: dict")
    print(f"       Total Energy Dispatched:   {kpis['total_energy_dispatched_mwh']:.2f} MWh")
    print(f"       Total DC Energy Generated: {kpis['total_dc_energy_generated_mwh']:.2f} MWh")
    print(f"       Peak System Power:         {kpis['peak_ac_power_kw']:.2f} kW")
    print(f"       Overall Conversion Eff:    {kpis['overall_inverter_efficiency_pct']:.2f}%")
    print(f"       Total Active Inverters:    {kpis['total_active_inverters']}")
    print(f"       Monitoring Period:         {kpis['monitoring_period']}")

    plant_comp = get_plant_comparison_summary()
    assert isinstance(plant_comp, pd.DataFrame) and len(plant_comp) == 2
    print(f"  [OK] get_plant_comparison_summary() -> Return Type: pd.DataFrame ({len(plant_comp)} rows)")

    diurnal = get_diurnal_generation_trends()
    assert isinstance(diurnal, pd.DataFrame) and len(diurnal) == 96
    print(f"  [OK] get_diurnal_generation_trends() -> Return Type: pd.DataFrame (96 intervals, 24 hours)")

    rankings = get_inverter_rankings()
    assert isinstance(rankings, pd.DataFrame) and len(rankings) == 44
    print(f"  [OK] get_inverter_rankings() -> Return Type: pd.DataFrame ({len(rankings)} inverters evaluated)")

    # 6. Prediction Service
    print("\n--- 6. Testing Prediction Service (prediction_service.py) ---")
    ps = get_prediction_service()
    raw_res = ps.predict_from_raw_telemetry(
        irradiation=0.82,
        module_temp=51.0,
        ambient_temp=33.5,
        hour=12.25,
        plant_id=1
    )
    assert isinstance(raw_res, dict)
    assert raw_res["status"] == "SUCCESS"
    assert raw_res["predicted_dc_power_kw"] > 0
    assert raw_res["predicted_ac_power_kw"] > 0
    print("  [OK] predict_from_raw_telemetry() -> Return Type: dict")
    print(f"       Status:            {raw_res['status']}")
    print(f"       Predicted DC:      {raw_res['predicted_dc_power_kw']:.2f} kW")
    print(f"       Predicted AC:      {raw_res['predicted_ac_power_kw']:.2f} kW")
    print(f"       Inverter Eff:      {raw_res['inverter_efficiency_pct']:.2f}%")

    # 7. Error Handling
    print("\n--- 7. Testing Defensive Error Handling ---")
    # Date inversion
    try:
        filter_solar_data(start_date="2020-06-15", end_date="2020-06-01")
        assert False, "Should have raised ValueError on inverted date range"
    except ValueError as e:
        print(f"  [OK] Inverted date range correctly raised ValueError: {e}")

    # Invalid Plant ID in loader
    try:
        load_plant_data(99)
        assert False, "Should have raised ValueError on invalid plant ID"
    except ValueError as e:
        print(f"  [OK] Invalid plant ID correctly raised ValueError: {e}")

    # Missing prediction features
    try:
        ps.predict_single({"IRRADIATION": 0.5})
        assert False, "Should have raised ValueError on missing features"
    except ValueError as e:
        print(f"  [OK] Incomplete feature schema correctly raised ValueError: {e}")

    # 8. API Endpoints
    print("\n--- 8. Testing FastAPI Endpoints (api.py) ---")
    root = root_info()
    assert root["status"] == "ONLINE"
    health = health_check()
    assert health["status"] == "HEALTHY"
    plants = get_plants_info()
    assert plants["status"] == "SUCCESS"
    summary = get_facility_summary(plant_id=1)
    assert summary["status"] == "SUCCESS"
    trends = get_trends()
    assert trends["status"] == "SUCCESS"
    inv_status = get_inverter_status(plant_id=1)
    assert inv_status["status"] == "SUCCESS"
    
    # POST /predict/raw
    req = RawTelemetryRequest(
        irradiation=0.75, module_temp=48.0, ambient_temp=32.0, hour=12.5, plant_id=1
    )
    pred_resp = predict_from_raw(req)
    assert pred_resp["status"] == "SUCCESS"
    assert pred_resp["predicted_dc_power_kw"] > 0
    assert pred_resp["predicted_ac_power_kw"] > 0
    print("  [OK] All REST endpoints (root, health, plants, summary, trends, inverters, predict/raw) validated.")

    print("\n>>> ALL BACKEND MODULES AND SERVICES VERIFIED SUCCESSFULLY! <<<")

if __name__ == "__main__":
    test_backend_modules()
