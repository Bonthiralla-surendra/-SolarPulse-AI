"""
Phase 10 Task 5: Production Solar Power Prediction Module
Provides the production-grade SolarPowerPredictor engine for real-time inference.
"""

import sys
from pathlib import Path
from typing import Union, Dict, Any
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.models.model_utils import INPUT_FEATURES, TARGET_DC, TARGET_AC

class SolarPowerPredictor:
    """
    Production-grade inference engine for Solar Power Generation forecasting.
    Loads serialized Random Forest models and executes schema-validated predictions.
    """

    def __init__(self, models_dir: Union[str, Path] = None):
        if models_dir is None:
            self.models_dir = PROJECT_ROOT / "saved_models"
        else:
            self.models_dir = Path(models_dir)

        self.dc_model_path = self.models_dir / "final_dc_power_model.pkl"
        self.ac_model_path = self.models_dir / "final_ac_power_model.pkl"

        if not self.dc_model_path.exists():
            raise FileNotFoundError(
                f"DC power model not found at: {self.dc_model_path}. "
                "Ensure Phase 10 Task 4 serialization was executed."
            )
        if not self.ac_model_path.exists():
            raise FileNotFoundError(
                f"AC power model not found at: {self.ac_model_path}. "
                "Ensure Phase 10 Task 4 serialization was executed."
            )

        # Load models
        self.dc_model = joblib.load(self.dc_model_path)
        self.ac_model = joblib.load(self.ac_model_path)
        self.required_features = list(INPUT_FEATURES)

    def validate_input(self, input_data: Union[pd.DataFrame, Dict[str, Any], list]) -> pd.DataFrame:
        """
        Validates incoming telemetry against required feature schema and types.
        """
        # Convert dictionary or list of dicts to DataFrame
        if isinstance(input_data, dict):
            df = pd.DataFrame([input_data])
        elif isinstance(input_data, list):
            df = pd.DataFrame(input_data)
        elif isinstance(input_data, pd.DataFrame):
            df = input_data.copy()
        else:
            raise TypeError(
                f"Invalid input type: {type(input_data)}. "
                "Expected pandas DataFrame, dictionary, or list of dictionaries."
            )

        if df.empty:
            raise ValueError("Input data is empty. At least one observation is required.")

        # Check for missing required columns
        missing_cols = [col for col in self.required_features if col not in df.columns]
        if missing_cols:
            raise ValueError(
                f"Missing required feature columns: {missing_cols}. "
                f"Expected all 12 input features: {self.required_features}"
            )

        # Select and order required features strictly
        df_ordered = df[self.required_features].copy()

        # Check for missing values (NaN / Null)
        null_counts = df_ordered.isnull().sum()
        cols_with_nulls = null_counts[null_counts > 0].to_dict()
        if cols_with_nulls:
            raise ValueError(
                f"Input data contains missing (NaN) values: {cols_with_nulls}. "
                "Clean telemetry inputs are required for predictive inference."
            )

        # Validate numeric types and convert
        for col in self.required_features:
            try:
                df_ordered[col] = pd.to_numeric(df_ordered[col])
            except Exception as e:
                raise TypeError(
                    f"Column '{col}' could not be converted to numeric format. "
                    f"Invalid data encountered: {df_ordered[col].tolist()[:3]}. Error: {e}"
                )

        return df_ordered

    def predict(self, input_data: Union[pd.DataFrame, Dict[str, Any], list]) -> pd.DataFrame:
        """
        Generates DC and AC power predictions with non-negativity guarantees.
        """
        # 1. Validate inputs
        df_valid = self.validate_input(input_data)

        # 2. Raw model inference
        raw_dc_pred = self.dc_model.predict(df_valid)
        raw_ac_pred = self.ac_model.predict(df_valid)

        # 3. Post-processing physical constraints:
        # Solar panels and inverters cannot produce negative power.
        dc_pred_clamped = np.maximum(0.0, raw_dc_pred)
        ac_pred_clamped = np.maximum(0.0, raw_ac_pred)

        # Night zero clamping: If solar irradiance is zero, generation must be zero.
        zero_irradiance_mask = df_valid['IRRADIATION'] == 0.0
        dc_pred_clamped[zero_irradiance_mask] = 0.0
        ac_pred_clamped[zero_irradiance_mask] = 0.0

        # Physical inverter conversion ceiling: AC power cannot exceed DC power.
        ac_pred_clamped = np.minimum(ac_pred_clamped, dc_pred_clamped)

        # 4. Compute Implied Inverter Efficiency (%)
        efficiency = np.divide(
            ac_pred_clamped,
            dc_pred_clamped,
            out=np.zeros_like(ac_pred_clamped, dtype=float),
            where=dc_pred_clamped > 0.0
        ) * 100.0

        results_df = pd.DataFrame({
            'PREDICTED_DC_POWER_KW': np.round(dc_pred_clamped, 4),
            'PREDICTED_AC_POWER_KW': np.round(ac_pred_clamped, 4),
            'INVERTER_EFFICIENCY_PCT': np.round(efficiency, 2)
        }, index=df_valid.index)

        return results_df

# Global convenience singleton instance
_predictor_instance = None

def get_predictor() -> SolarPowerPredictor:
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = SolarPowerPredictor()
    return _predictor_instance

def predict_solar_power(input_data: Union[pd.DataFrame, Dict[str, Any], list]) -> pd.DataFrame:
    """
    Convenience function to predict solar power without explicitly managing the class instance.
    """
    predictor = get_predictor()
    return predictor.predict(input_data)

if __name__ == "__main__":
    print("Testing SolarPowerPredictor directly...")
    predictor = SolarPowerPredictor()
    sample_day = {
        'IRRADIATION': 0.82,
        'EFFECTIVE_IRRADIANCE': 0.79,
        'MODULE_TEMPERATURE': 51.2,
        'AMBIENT_TEMPERATURE': 34.0,
        'TEMP_DIFF': 17.2,
        'IRR_X_MOD_TEMP': 0.82 * 51.2,
        'TIME_DECIMAL': 13.0,
        'HOUR_SIN': np.sin(2 * np.pi * 13.0 / 24),
        'HOUR_COS': np.cos(2 * np.pi * 13.0 / 24),
        'IS_DAYLIGHT': 1,
        'IS_PLANT_2': 0,
        'DAY_OF_YEAR': 160
    }
    pred_res = predictor.predict(sample_day)
    print("\nPrediction Output for Sample Day:")
    print(pred_res.to_string())
