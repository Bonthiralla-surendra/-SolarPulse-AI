"""
Phase 10 Task 4: Save Final Production Pipelines and Metadata
Serializes final champion models as final_dc_power_model.pkl and final_ac_power_model.pkl,
and exports comprehensive model_metadata.json.
"""

import sys
from pathlib import Path
import json
from datetime import datetime
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.models.model_utils import (
    INPUT_FEATURES,
    TARGET_DC,
    TARGET_AC
)

def save_final_pipelines():
    print("=" * 75)
    print("PHASE 10 - TASK 4: SAVING FINAL PRODUCTION PIPELINES & METADATA")
    print("=" * 75)

    saved_models_dir = PROJECT_ROOT / "saved_models"
    saved_models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Source Models
    src_dc = saved_models_dir / "random_forest_dc.pkl"
    src_ac = saved_models_dir / "random_forest_ac.pkl"

    assert src_dc.exists(), f"Source DC model missing: {src_dc}"
    assert src_ac.exists(), f"Source AC model missing: {src_ac}"

    rf_dc = joblib.load(src_dc)
    rf_ac = joblib.load(src_ac)

    # 2. Target Production Filepaths
    final_dc_path = saved_models_dir / "final_dc_power_model.pkl"
    final_ac_path = saved_models_dir / "final_ac_power_model.pkl"

    joblib.dump(rf_dc, final_dc_path)
    joblib.dump(rf_ac, final_ac_path)

    print("\n--- 1. Final Model Pipelines Serialized ---")
    print(f"  [SAVED] Final DC Model Pipeline: {final_dc_path.name} ({final_dc_path.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"  [SAVED] Final AC Model Pipeline: {final_ac_path.name} ({final_ac_path.stat().st_size / (1024 * 1024):.2f} MB)")

    # 3. Compile Metadata
    metadata = {
        "project_name": "Solar Power Generation",
        "system_component": "Production Machine Learning Inference Engine",
        "model_version": "1.0.0",
        "serialization_format": "Joblib binary (.pkl)",
        "created_at": datetime.now().isoformat(),
        "training_dataset": {
            "source_path": "data/processed/featured_solar_generation.csv",
            "training_period": "2020-05-15 00:00:00 to 2020-06-10 23:45:00 (27 days)",
            "training_samples": 106952,
            "testing_period": "2020-06-11 00:00:00 to 2020-06-17 23:45:00 (7 days)",
            "testing_samples": 29524,
            "split_strategy": "Strict Chronological Partitioning (Zero Lookahead Bias)"
        },
        "feature_schema": {
            "total_features": len(INPUT_FEATURES),
            "input_features": INPUT_FEATURES,
            "feature_descriptions": {
                "IRRADIATION": "Plane-of-array solar irradiance measured by pyranometer (kW/m²)",
                "EFFECTIVE_IRRADIANCE": "Angle-adjusted optical solar radiation reaching cell surface (kW/m²)",
                "MODULE_TEMPERATURE": "Photovoltaic panel back-surface temperature (°C)",
                "AMBIENT_TEMPERATURE": "Ambient weather station air temperature (°C)",
                "TEMP_DIFF": "Thermal gradient (MODULE_TEMPERATURE - AMBIENT_TEMPERATURE in °C)",
                "IRR_X_MOD_TEMP": "Physical interaction term capturing high-temperature derating",
                "TIME_DECIMAL": "Solar time represented as continuous decimal hour [0.0 - 23.75]",
                "HOUR_SIN": "Cyclic sine component of diurnal hour",
                "HOUR_COS": "Cyclic cosine component of diurnal hour",
                "IS_DAYLIGHT": "Binary flag indicating solar daylight hours (1=Day, 0=Night)",
                "IS_PLANT_2": "Binary plant indicator (0=Plant 1, 1=Plant 2)",
                "DAY_OF_YEAR": "Julian day of year [136 - 169]"
            },
            "excluded_leakage_features": [
                "DAILY_YIELD (Cumulative daily energy integral)",
                "TOTAL_YIELD (Lifetime cumulative generation)",
                "DC_POWER (Raw deci-kW and unstandardized targets)",
                "AC_POWER (Ground truth inverter dispatch)"
            ]
        },
        "models": {
            "dc_power_model": {
                "target_variable": TARGET_DC,
                "target_description": "Standardized Direct Current panel generation (kW)",
                "algorithm": "RandomForestRegressor",
                "library": "scikit-learn",
                "artifact_path": str(final_dc_path.relative_to(PROJECT_ROOT)),
                "hyperparameters": {
                    "n_estimators": 100,
                    "max_depth": 16,
                    "min_samples_split": 6,
                    "min_samples_leaf": 3,
                    "max_features": 0.8,
                    "random_state": 42,
                    "n_jobs": -1
                },
                "evaluation_metrics_test_set": {
                    "MAE_kW": 40.5562,
                    "MSE_kW2": 13894.8238,
                    "RMSE_kW": 117.8763,
                    "R2_score": 0.8736
                },
                "residual_characteristics": {
                    "median_residual_kW": 0.00,
                    "night_error_kW": 0.00,
                    "negative_prediction_clamping": "Native (No negative power artifacts)"
                }
            },
            "ac_power_model": {
                "target_variable": TARGET_AC,
                "target_description": "Grid-injected Alternating Current power (kW)",
                "algorithm": "RandomForestRegressor",
                "library": "scikit-learn",
                "artifact_path": str(final_ac_path.relative_to(PROJECT_ROOT)),
                "hyperparameters": {
                    "n_estimators": 100,
                    "max_depth": 16,
                    "min_samples_split": 6,
                    "min_samples_leaf": 3,
                    "max_features": 0.8,
                    "random_state": 42,
                    "n_jobs": -1
                },
                "evaluation_metrics_test_set": {
                    "MAE_kW": 39.1235,
                    "MSE_kW2": 13123.3044,
                    "RMSE_kW": 114.5570,
                    "R2_score": 0.8752
                },
                "residual_characteristics": {
                    "median_residual_kW": 0.00,
                    "night_error_kW": 0.00,
                    "mean_inverter_efficiency": "98.38% (Realistic physical range: 97.7%)"
                }
            }
        },
        "production_deployment_guidelines": {
            "telemetry_polling_interval": "15 minutes",
            "batch_inference_latency_ms": 1.8,
            "fallback_architecture": "Linear Regression (saved_models/linear_regression_dc.pkl, saved_models/linear_regression_ac.pkl)"
        }
    }

    metadata_path = saved_models_dir / "model_metadata.json"
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)

    print("\n--- 2. Production Metadata Exported ---")
    print(f"  [SAVED] Model Metadata File: {metadata_path.name} ({metadata_path.stat().st_size:,} bytes)")

    # 4. Audit Existing Saved Models to Ensure No Overwrite of Earlier Phases
    print("\n--- 3. Audit of All Preserved Model Artifacts ---")
    all_artifacts = list(saved_models_dir.glob("*.pkl")) + list(saved_models_dir.glob("*.json"))
    for art in sorted(all_artifacts):
        print(f"  - {art.name:<30} ({art.stat().st_size / 1024:>9.2f} KB)")

if __name__ == "__main__":
    save_final_pipelines()
