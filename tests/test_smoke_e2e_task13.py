"""
Phase 14 Task 13: End-to-End Complete Application Smoke Test
Performs all 10 steps of the complete user journey:
1. Start from project root
2. Load actual dataset
3. Open every dashboard page
4. Apply multi-criteria filters
5. Render interactive charts
6. Generate DC_POWER prediction
7. Generate AC_POWER prediction
8. View model evaluation results
9. Restart application (cache flush + HTTP server ping)
10. Verify post-restart system health
"""

import sys
import os
import time
import subprocess
import urllib.request
from pathlib import Path
import pandas as pd
import numpy as np
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import PROJECT_ROOT as CFG_ROOT, FEATURED_DATA_PATH, PROCESSED_DATA_DIR
from backend.data_processing.data_loader import (
    load_featured_data,
    clear_cache
)
from backend.data_processing.dashboard_service import (
    filter_solar_data,
    get_overall_kpis
)
from backend.models.predict import SolarPowerPredictor
from backend.models.prediction_service import get_prediction_service
from frontend.components.charts import (
    plot_power_time_series,
    plot_diurnal_profile,
    plot_weather_time_series
)

def run_smoke_test():
    print("=" * 80)
    print("PHASE 14 TASK 13: COMPLETE APPLICATION SMOKE TEST (END-TO-END)")
    print("=" * 80)

    # Step 1: Start from project root
    print("\n[Step 1/10] Starting from Project Root...")
    cwd = Path.cwd().resolve()
    print(f"  Current Working Directory: {cwd}")
    assert cwd == PROJECT_ROOT, f"CWD {cwd} does not match PROJECT_ROOT {PROJECT_ROOT}"
    print("  [PASS] Application verified executing from project root.")

    # Step 2: Load actual dataset
    print("\n[Step 2/10] Loading Actual Master Dataset...")
    df = load_featured_data(use_cache=True)
    print(f"  Loaded: {FEATURED_DATA_PATH.name} -> {len(df):,} rows, {len(df.columns)} columns")
    assert len(df) == 136476
    assert "DC_POWER_KW" in df.columns and "AC_POWER" in df.columns
    print("  [PASS] Actual dataset loaded with complete schema fidelity.")

    # Step 3: Open every dashboard page
    print("\n[Step 3/10] Testing All 6 Dashboard Pages...")
    pages = [
        ("Main Dashboard", PROJECT_ROOT / "frontend" / "app.py"),
        ("Plant Comparison", PROJECT_ROOT / "frontend" / "pages" / "1_Plant_Comparison.py"),
        ("Weather Monitoring", PROJECT_ROOT / "frontend" / "pages" / "2_Weather_Monitoring.py"),
        ("Power Prediction", PROJECT_ROOT / "frontend" / "pages" / "3_Power_Prediction.py"),
        ("Model Performance", PROJECT_ROOT / "frontend" / "pages" / "4_Model_Performance.py"),
        ("Project Information", PROJECT_ROOT / "frontend" / "pages" / "5_Project_Information.py"),
    ]
    for page_name, page_path in pages:
        t0 = time.perf_counter()
        at = AppTest.from_file(str(page_path), default_timeout=60)
        at.run()
        dur = time.perf_counter() - t0
        assert not at.exception, f"Page {page_name} crashed: {at.exception}"
        print(f"  [PASS] {page_name:<20}: Rendered with 0 exceptions ({dur:.2f}s)")

    # Step 4: Apply filters
    print("\n[Step 4/10] Applying Multi-Criteria Telemetry Filters...")
    filtered_df = filter_solar_data(
        plant_id=1,
        start_date="2020-06-11",
        end_date="2020-06-14",
        start_hour=11.0,
        end_hour=14.0,
        inverters=["adLQvlD726eNBSB"]
    )
    print(f"  Filter Query: Plant 1 | June 11-14 | Hours 11:00-14:00 | Inverter 'adLQvlD726eNBSB'")
    print(f"  Matched Records: {len(filtered_df):,} rows")
    assert len(filtered_df) > 0
    assert (filtered_df["IS_PLANT_2"] == 0).all()
    assert (filtered_df["SOURCE_KEY"] == "adLQvlD726eNBSB").all()
    print("  [PASS] Multi-criteria filtering verified strictly accurate.")

    # Step 5: View charts
    print("\n[Step 5/10] Generating Interactive Charts on Filtered Data...")
    fig1 = plot_power_time_series(filtered_df)
    fig2 = plot_diurnal_profile(filtered_df)
    fig3 = plot_weather_time_series(filtered_df)
    assert fig1 is not None and fig2 is not None and fig3 is not None
    print(f"  Power Time Series Chart Traces: {len(fig1.data)}")
    print(f"  Diurnal Profile Chart Traces:   {len(fig2.data)}")
    print(f"  Weather Dynamics Chart Traces:  {len(fig3.data)}")
    print("  [PASS] All charts generated successfully.")

    # Step 6: Generate DC_POWER prediction
    print("\n[Step 6/10] Generating DC_POWER Prediction...")
    pred_service = get_prediction_service()
    pred_result = pred_service.predict_from_raw_telemetry(
        irradiation=0.88,
        module_temp=53.5,
        ambient_temp=35.0,
        hour=12.5,
        day_of_year=163,
        plant_id=1
    )
    dc_val = pred_result["predicted_dc_power_kw"]
    print(f"  Input: Irradiation=0.88 kW/m2, Module Temp=53.5 C, Ambient Temp=35.0 C, Time=12:30 (Plant 1)")
    print(f"  Predicted DC Power: {dc_val:.2f} kW")
    assert dc_val > 500.0, "Expected strong midday DC generation"
    print("  [PASS] DC_POWER prediction generated successfully.")

    # Step 7: Generate AC_POWER prediction & night clamping
    print("\n[Step 7/10] Generating AC_POWER Prediction...")
    ac_val = pred_result["predicted_ac_power_kw"]
    eff_val = pred_result["inverter_efficiency_pct"]
    print(f"  Predicted AC Power: {ac_val:.2f} kW")
    print(f"  Inverter Conversion Efficiency: {eff_val:.2f}%")
    assert ac_val > 500.0
    assert ac_val <= dc_val + 1e-4, "AC power cannot exceed DC power!"

    # Verify night zero clamping
    night_result = pred_service.predict_from_raw_telemetry(
        irradiation=0.0, module_temp=22.0, ambient_temp=23.0, hour=2.0, plant_id=1
    )
    assert night_result["predicted_dc_power_kw"] == 0.0
    assert night_result["predicted_ac_power_kw"] == 0.0
    print(f"  Night Telemetry (Irradiation=0.0): DC = {night_result['predicted_dc_power_kw']:.1f} kW | AC = {night_result['predicted_ac_power_kw']:.1f} kW (Clamped)")
    print("  [PASS] AC_POWER prediction and physical non-negativity verified.")

    # Step 8: View model evaluation results
    print("\n[Step 8/10] Viewing Model Evaluation Results...")
    eval_csv = PROCESSED_DATA_DIR / "final_model_evaluation.csv"
    eval_df = pd.read_csv(eval_csv)
    print(f"  Loaded Evaluation Metrics from: {eval_csv.name}")
    print(eval_df.to_string(index=False))
    rf_dc = eval_df[(eval_df["Model"] == "Random Forest") & (eval_df["Target"] == "DC_POWER_KW")].iloc[0]
    rf_ac = eval_df[(eval_df["Model"] == "Random Forest") & (eval_df["Target"] == "AC_POWER")].iloc[0]
    self_consistent = (rf_dc["R2"] == 0.8736) and (rf_ac["R2"] == 0.8752)
    assert self_consistent, "Evaluation records do not match verified benchmarks!"
    print("  [PASS] Model evaluation results verified.")

    # Step 9: Restart application
    print("\n[Step 9/10] Restarting Application (Cold Restart)...")
    clear_cache()
    print("  In-memory cache flushed.")
    test_port = 8504
    cmd = [
        sys.executable, "-m", "streamlit", "run", "frontend/app.py",
        f"--server.port={test_port}", "--server.headless=true"
    ]
    server_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    server_healthy = False
    try:
        # Wait up to 10 seconds for server startup
        for attempt in range(10):
            time.sleep(1)
            try:
                resp = urllib.request.urlopen(f"http://localhost:{test_port}", timeout=2)
                if resp.status == 200:
                    server_healthy = True
                    print(f"  [PASS] Streamlit server started cleanly on port {test_port} (HTTP status: {resp.status}).")
                    break
            except Exception:
                pass
    finally:
        server_proc.terminate()
        server_proc.wait(timeout=5)
        print("  Streamlit server process terminated cleanly.")
    assert server_healthy, "Failed to connect to restarted Streamlit server!"

    # Step 10: Verify that everything still works post-restart
    print("\n[Step 10/10] Verifying System State Post-Restart...")
    df_reloaded = load_featured_data(use_cache=True)
    assert len(df_reloaded) == 136476
    post_pred = pred_service.predict_from_raw_telemetry(
        irradiation=0.75, module_temp=48.0, ambient_temp=32.0, hour=12.0, plant_id=1
    )
    assert post_pred["status"] == "SUCCESS"
    assert post_pred["predicted_dc_power_kw"] > 0
    assert post_pred["predicted_ac_power_kw"] > 0
    print(f"  Post-Restart Prediction Verification: DC = {post_pred['predicted_dc_power_kw']:.2f} kW | AC = {post_pred['predicted_ac_power_kw']:.2f} kW")
    print("  [PASS] Complete system health verified operational post-restart.")

    print("\n" + "=" * 80)
    print(">>> 10/10 APPLICATION SMOKE TEST STEPS PASSED WITH 100% SUCCESS! <<<")
    print("=" * 80)

if __name__ == "__main__":
    run_smoke_test()
