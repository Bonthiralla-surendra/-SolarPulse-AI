"""
Phase 14 Task 10: Performance Benchmarking and Profiling Suite
Measures:
1. Dataset loading time (Cold vs Warm Cache) & Memory footprint
2. Model loading time (Cold disk load vs Singleton reuse)
3. Prediction latency (Single row vs Batch 100 vs Batch 1,000)
4. Chart generation latency (Plotly figure build times)
5. Dashboard page execution time (Headless Streamlit render latency)
6. System RAM / Memory footprint via psutil
"""

import sys
import time
import os
from pathlib import Path
import psutil
import pandas as pd
import numpy as np
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import SAVED_MODELS_DIR, FEATURED_DATA_PATH
from backend.data_processing.data_loader import (
    load_featured_data,
    clear_cache
)
from backend.models.predict import SolarPowerPredictor, get_predictor
from frontend.components.charts import (
    plot_power_time_series,
    plot_diurnal_profile,
    plot_weather_time_series,
    plot_dc_vs_ac_scatter
)
from streamlit.testing.v1 import AppTest

def get_process_memory_mb() -> float:
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

def run_performance_benchmarks():
    print("=" * 75)
    print("PHASE 14 TASK 10: PERFORMANCE PROFILING & BENCHMARKING")
    print("=" * 75)

    initial_ram = get_process_memory_mb()
    print(f"Baseline Python Process Memory (RSS): {initial_ram:.2f} MB")

    # 1. Dataset Loading Benchmark
    print("\n--- 1. Dataset Loading Latency & Memory Footprint ---")
    clear_cache()
    t0 = time.perf_counter()
    df_cold = load_featured_data(use_cache=False)
    t_cold = time.perf_counter() - t0
    
    t0 = time.perf_counter()
    df_warm = load_featured_data(use_cache=True)
    t_warm = time.perf_counter() - t0

    ds_mem = df_cold.memory_usage(deep=True).sum() / (1024 * 1024)
    print(f"  Cold Disk Load Time (136,476 rows, 40 cols): {t_cold:.3f} s")
    print(f"  Warm In-Memory Cache Load Time:             {t_warm * 1000:.3f} ms (Speedup: {t_cold / max(t_warm, 1e-6):.1f}x)")
    print(f"  Dataset In-Memory Footprint:                {ds_mem:.2f} MB")

    # 2. Model Loading Benchmark
    print("\n--- 2. Model Loading Latency ---")
    dc_model_path = SAVED_MODELS_DIR / "final_dc_power_model.pkl"
    ac_model_path = SAVED_MODELS_DIR / "final_ac_power_model.pkl"
    
    t0 = time.perf_counter()
    _ = joblib.load(dc_model_path)
    _ = joblib.load(ac_model_path)
    t_model_cold = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = get_predictor() # Singleton cached instance
    t_model_singleton = time.perf_counter() - t0

    print(f"  Cold Model Serialization Load Time (64.8 MB): {t_model_cold:.3f} s")
    print(f"  Singleton Predictor Reuse Latency:             {t_model_singleton * 1000:.4f} ms")

    # 3. Prediction Response Time
    print("\n--- 3. Prediction Latency & Throughput ---")
    predictor = get_predictor()
    single_payload = {
        'IRRADIATION': 0.85,
        'EFFECTIVE_IRRADIANCE': 0.81,
        'MODULE_TEMPERATURE': 52.0,
        'AMBIENT_TEMPERATURE': 34.0,
        'TEMP_DIFF': 18.0,
        'IRR_X_MOD_TEMP': 0.85 * 52.0,
        'TIME_DECIMAL': 12.0,
        'HOUR_SIN': 0.0,
        'HOUR_COS': -1.0,
        'IS_DAYLIGHT': 1,
        'IS_PLANT_2': 0,
        'DAY_OF_YEAR': 150
    }
    
    # Warmup
    _ = predictor.predict(single_payload)

    # 100 iterations of single-row inference
    n_single = 100
    t0 = time.perf_counter()
    for _ in range(n_single):
        predictor.predict(single_payload)
    t_single_total = time.perf_counter() - t0
    single_latency_ms = (t_single_total / n_single) * 1000.0

    print(f"  Single-Observation Inference Latency: {single_latency_ms:.2f} ms / prediction")
    print(f"  Single-Observation Throughput:        {1000.0 / single_latency_ms:.1f} predictions / second")

    # Batch 100 inference
    batch_100 = pd.DataFrame([single_payload] * 100)
    t0 = time.perf_counter()
    _ = predictor.predict(batch_100)
    t_batch_100 = (time.perf_counter() - t0) * 1000.0
    print(f"  100-Row Batch Latency:               {t_batch_100:.2f} ms ({t_batch_100 / 100:.3f} ms / row)")

    # Batch 1,000 inference
    batch_1000 = pd.DataFrame([single_payload] * 1000)
    t0 = time.perf_counter()
    _ = predictor.predict(batch_1000)
    t_batch_1000 = (time.perf_counter() - t0) * 1000.0
    print(f"  1,000-Row Batch Latency:             {t_batch_1000:.2f} ms ({t_batch_1000 / 1000:.3f} ms / row)")

    # 4. Chart Rendering Latency
    print("\n--- 4. Plotly Chart Generation Latency ---")
    sample_slice = df_cold.head(500)
    
    t0 = time.perf_counter()
    _ = plot_power_time_series(sample_slice)
    t_chart1 = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    _ = plot_diurnal_profile(sample_slice)
    t_chart2 = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    _ = plot_weather_time_series(sample_slice)
    t_chart3 = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    _ = plot_dc_vs_ac_scatter(sample_slice)
    t_chart4 = (time.perf_counter() - t0) * 1000.0

    print(f"  Power Time Series Render Time:       {t_chart1:.2f} ms")
    print(f"  Diurnal Solar Profile Render Time:   {t_chart2:.2f} ms")
    print(f"  Weather Dynamics Render Time:        {t_chart3:.2f} ms")
    print(f"  DC vs AC Scatter Render Time:        {t_chart4:.2f} ms")

    # 5. Dashboard Headless Render Latency
    print("\n--- 5. Dashboard Page Execution Latency ---")
    app_path = PROJECT_ROOT / "frontend" / "app.py"
    t0 = time.perf_counter()
    at = AppTest.from_file(str(app_path), default_timeout=60)
    at.run()
    t_app = time.perf_counter() - t0
    print(f"  Main Dashboard Full Page Execution:  {t_app:.3f} s")

    # 6. Memory Footprint Summary
    final_ram = get_process_memory_mb()
    print("\n--- 6. Process Memory Usage Summary ---")
    print(f"  Initial Process RAM:                 {initial_ram:.2f} MB")
    print(f"  Peak Process RAM (with Data+Models): {final_ram:.2f} MB")
    print(f"  Net RAM Consumed by App State:       {final_ram - initial_ram:.2f} MB")

    print("\n>>> PERFORMANCE TESTING AND BENCHMARKING COMPLETE! <<<")

if __name__ == "__main__":
    run_performance_benchmarks()
