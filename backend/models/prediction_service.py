"""
Phase 11 Task 5: Prediction Service Layer
Wraps the Phase 10 SolarPowerPredictor engine to provide high-level, standardized
inference services for APIs, dashboard interfaces, and batch pipelines.
Reuses existing prediction modules without duplicating preprocessing or model logic.
"""

import sys
from pathlib import Path
from typing import Dict, Any, Union, List
from datetime import datetime
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.config import (
    FINAL_DC_MODEL_PATH,
    FINAL_AC_MODEL_PATH,
    MODEL_METADATA_PATH,
    INPUT_FEATURES,
    get_logger
)
from backend.models.predict import SolarPowerPredictor, get_predictor

logger = get_logger("prediction_service")

class PredictionService:
    """
    Enterprise service layer for solar generation forecasting.
    Reuses the validated SolarPowerPredictor engine from Phase 10.
    """

    def __init__(self):
        try:
            self.predictor = get_predictor()
            self.status = "OPERATIONAL"
            self.loaded_at = datetime.now().isoformat()
        except Exception as e:
            self.status = f"ERROR: {str(e)}"
            raise RuntimeError(f"Failed to initialize PredictionService: {e}")

    def predict_single(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generates predictions for a single observation dictionary.
        Returns a clean, JSON-serializable dictionary.
        Raises ValueError or TypeError if input validation fails.
        """
        res_df = self.predictor.predict(payload)
        row = res_df.iloc[0]

        return {
            "status": "SUCCESS",
            "predicted_dc_power_kw": float(row['PREDICTED_DC_POWER_KW']),
            "predicted_ac_power_kw": float(row['PREDICTED_AC_POWER_KW']),
            "inverter_efficiency_pct": float(row['INVERTER_EFFICIENCY_PCT']),
            "timestamp": datetime.now().isoformat()
        }

    def predict_batch(self, data: Union[pd.DataFrame, List[Dict[str, Any]]]) -> pd.DataFrame:
        """
        Generates predictions for multiple observations.
        Returns a DataFrame concatenating input features and prediction results.
        """
        if isinstance(data, list):
            df_input = pd.DataFrame(data)
        elif isinstance(data, pd.DataFrame):
            df_input = data.copy()
        else:
            raise TypeError(f"Expected DataFrame or list of dicts, got: {type(data)}")

        preds = self.predictor.predict(df_input)
        combined = pd.concat([df_input.reset_index(drop=True), preds.reset_index(drop=True)], axis=1)
        return combined

    def predict_from_raw_telemetry(self,
                                   irradiation: float,
                                   module_temp: float,
                                   ambient_temp: float,
                                   hour: float = 12.0,
                                   day_of_year: int = 160,
                                   plant_id: int = 1) -> Dict[str, Any]:
        """
        Convenience service method for dashboard users.
        Accepts raw intuitive inputs and automatically derives required feature transformations.
        """
        temp_diff = float(module_temp - ambient_temp)
        irr_x_mod_temp = float(irradiation * module_temp)
        # Empirical optical correction factor from Phase 6
        effective_irradiance = float(irradiation * 0.96) if irradiation > 0 else 0.0
        
        hour_sin = float(np.sin(2 * np.pi * hour / 24.0))
        hour_cos = float(np.cos(2 * np.pi * hour / 24.0))
        is_daylight = 1 if (5.75 <= hour <= 19.0 and irradiation > 0.0) else 0
        is_plant_2 = 1 if plant_id == 2 else 0

        payload = {
            "IRRADIATION": float(irradiation),
            "EFFECTIVE_IRRADIANCE": effective_irradiance,
            "MODULE_TEMPERATURE": float(module_temp),
            "AMBIENT_TEMPERATURE": float(ambient_temp),
            "TEMP_DIFF": temp_diff,
            "IRR_X_MOD_TEMP": irr_x_mod_temp,
            "TIME_DECIMAL": float(hour),
            "HOUR_SIN": hour_sin,
            "HOUR_COS": hour_cos,
            "IS_DAYLIGHT": is_daylight,
            "IS_PLANT_2": is_plant_2,
            "DAY_OF_YEAR": int(day_of_year)
        }

        result = self.predict_single(payload)
        result["derived_features"] = {
            "TEMP_DIFF": round(temp_diff, 2),
            "IRR_X_MOD_TEMP": round(irr_x_mod_temp, 2),
            "EFFECTIVE_IRRADIANCE": round(effective_irradiance, 4),
            "IS_DAYLIGHT": is_daylight
        }
        return result

    def get_service_status(self) -> Dict[str, Any]:
        """Returns health status and model artifact metadata."""
        return {
            "service_status": self.status,
            "dc_model_path": str(FINAL_DC_MODEL_PATH.relative_to(PROJECT_ROOT)),
            "ac_model_path": str(FINAL_AC_MODEL_PATH.relative_to(PROJECT_ROOT)),
            "features_required": len(INPUT_FEATURES),
            "input_feature_names": INPUT_FEATURES,
            "initialized_at": self.loaded_at
        }

# Singleton instance for high-speed reuse across the backend
_service_instance = None

def get_prediction_service() -> PredictionService:
    global _service_instance
    if _service_instance is None:
        _service_instance = PredictionService()
    return _service_instance

if __name__ == "__main__":
    print("=" * 70)
    print("PREDICTION SERVICE VERIFICATION")
    print("=" * 70)

    service = get_prediction_service()
    status = service.get_service_status()
    print("Service Status:")
    for k, v in status.items():
        if k != "input_feature_names":
            print(f"  {k:<20}: {v}")

    print("\n1. Testing Single Prediction from Raw Telemetry (Midday Sunshine):")
    res1 = service.predict_from_raw_telemetry(
        irradiation=0.75,
        module_temp=48.0,
        ambient_temp=32.0,
        hour=12.5,
        plant_id=1
    )
    print(f"   -> Predicted DC Power : {res1['predicted_dc_power_kw']:.2f} kW")
    print(f"   -> Predicted AC Power : {res1['predicted_ac_power_kw']:.2f} kW")
    print(f"   -> Inverter Efficiency: {res1['inverter_efficiency_pct']:.2f}%")

    print("\n2. Testing Single Prediction from Raw Telemetry (Night Zero Irradiance):")
    res2 = service.predict_from_raw_telemetry(
        irradiation=0.0,
        module_temp=22.0,
        ambient_temp=23.0,
        hour=23.0,
        plant_id=1
    )
    print(f"   -> Predicted DC Power : {res2['predicted_dc_power_kw']:.2f} kW (Exact 0.0 kW clamp)")
    print(f"   -> Predicted AC Power : {res2['predicted_ac_power_kw']:.2f} kW (Exact 0.0 kW clamp)")
    print(f"   -> Inverter Efficiency: {res2['inverter_efficiency_pct']:.2f}%")
