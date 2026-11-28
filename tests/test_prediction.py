"""
Phase 10 Task 6: Unit and Integration Tests for Prediction Pipeline
Tests model loading, schema validation, data types, physical bounds, error handling, and batch inference.
"""

import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.models.predict import SolarPowerPredictor, predict_solar_power
from backend.models.model_utils import INPUT_FEATURES

class TestSolarPowerPrediction(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Initialize the predictor once for all test cases."""
        cls.predictor = SolarPowerPredictor()
        # Realistic single-observation sample (Plant 1, Midday)
        cls.valid_single_sample = {
            'IRRADIATION': 0.78,
            'EFFECTIVE_IRRADIANCE': 0.75,
            'MODULE_TEMPERATURE': 49.3,
            'AMBIENT_TEMPERATURE': 33.1,
            'TEMP_DIFF': 16.2,
            'IRR_X_MOD_TEMP': 0.78 * 49.3,
            'TIME_DECIMAL': 12.25,
            'HOUR_SIN': np.sin(2 * np.pi * 12.25 / 24),
            'HOUR_COS': np.cos(2 * np.pi * 12.25 / 24),
            'IS_DAYLIGHT': 1,
            'IS_PLANT_2': 0,
            'DAY_OF_YEAR': 162
        }

    def test_1_models_load_successfully(self):
        """Test 1: Verify both DC and AC models load cleanly and have expected estimator types."""
        self.assertIsNotNone(self.predictor.dc_model, "DC model failed to load!")
        self.assertIsNotNone(self.predictor.ac_model, "AC model failed to load!")
        self.assertEqual(len(self.predictor.required_features), 12, "Predictor should have 12 features.")
        self.assertEqual(self.predictor.required_features, list(INPUT_FEATURES))

    def test_2_valid_sample_produces_predictions(self):
        """Test 2: Verify valid sample input returns non-empty prediction DataFrame."""
        result = self.predictor.predict(self.valid_single_sample)
        self.assertIsInstance(result, pd.DataFrame, "Result must be a pandas DataFrame.")
        self.assertEqual(len(result), 1, "Single input should produce single output row.")

    def test_3_output_values_are_numeric(self):
        """Test 3: Verify all prediction outputs are numeric floats and physically non-negative."""
        result = self.predictor.predict(self.valid_single_sample)
        dc_val = result['PREDICTED_DC_POWER_KW'].iloc[0]
        ac_val = result['PREDICTED_AC_POWER_KW'].iloc[0]
        eff_val = result['INVERTER_EFFICIENCY_PCT'].iloc[0]

        self.assertIsInstance(dc_val, (float, np.floating), "DC power must be a float.")
        self.assertIsInstance(ac_val, (float, np.floating), "AC power must be a float.")
        self.assertIsInstance(eff_val, (float, np.floating), "Efficiency must be a float.")

        self.assertFalse(np.isnan(dc_val), "DC power must not be NaN.")
        self.assertFalse(np.isnan(ac_val), "AC power must not be NaN.")
        self.assertGreaterEqual(dc_val, 0.0, "DC power cannot be negative.")
        self.assertGreaterEqual(ac_val, 0.0, "AC power cannot be negative.")

    def test_4_output_contains_both_dc_and_ac(self):
        """Test 4: Verify output schema contains both target predictions and physical conversion fidelity."""
        result = self.predictor.predict(self.valid_single_sample)
        self.assertIn('PREDICTED_DC_POWER_KW', result.columns)
        self.assertIn('PREDICTED_AC_POWER_KW', result.columns)
        self.assertIn('INVERTER_EFFICIENCY_PCT', result.columns)

        dc_val = result['PREDICTED_DC_POWER_KW'].iloc[0]
        ac_val = result['PREDICTED_AC_POWER_KW'].iloc[0]
        # AC power cannot exceed DC power (thermodynamic law)
        self.assertLessEqual(ac_val, dc_val + 1e-4, "AC power cannot exceed DC generation!")

    def test_5_missing_and_invalid_inputs_raise_clear_errors(self):
        """Test 5: Verify missing columns, NaN values, non-numeric types, and empty inputs raise clear exceptions."""
        # A. Missing required column
        incomplete_input = self.valid_single_sample.copy()
        del incomplete_input['IRRADIATION']
        with self.assertRaises(ValueError) as ctx:
            self.predictor.predict(incomplete_input)
        self.assertIn("Missing required feature columns", str(ctx.exception))

        # B. Missing / NaN values
        nan_input = self.valid_single_sample.copy()
        nan_input['MODULE_TEMPERATURE'] = np.nan
        with self.assertRaises(ValueError) as ctx:
            self.predictor.predict(nan_input)
        self.assertIn("contains missing (NaN) values", str(ctx.exception))

        # C. Invalid string type that cannot be parsed as numeric
        bad_type_input = self.valid_single_sample.copy()
        bad_type_input['AMBIENT_TEMPERATURE'] = "extremely_hot_weather"
        with self.assertRaises(TypeError) as ctx:
            self.predictor.predict(bad_type_input)
        self.assertIn("could not be converted to numeric format", str(ctx.exception))

        # D. Empty input DataFrame
        with self.assertRaises(ValueError) as ctx:
            self.predictor.predict(pd.DataFrame())
        self.assertIn("Input data is empty", str(ctx.exception))

    def test_6_multiple_row_batch_prediction_and_night_clamping(self):
        """Test 6: Verify batch prediction over multiple rows and exact night-time zero clamping."""
        # Create a 4-row batch: 2 daytime, 2 nighttime
        batch_data = [
            # Day 1: Peak noon
            self.valid_single_sample.copy(),
            # Day 2: Morning
            {
                'IRRADIATION': 0.35,
                'EFFECTIVE_IRRADIANCE': 0.33,
                'MODULE_TEMPERATURE': 38.0,
                'AMBIENT_TEMPERATURE': 28.5,
                'TEMP_DIFF': 9.5,
                'IRR_X_MOD_TEMP': 0.35 * 38.0,
                'TIME_DECIMAL': 8.5,
                'HOUR_SIN': np.sin(2 * np.pi * 8.5 / 24),
                'HOUR_COS': np.cos(2 * np.pi * 8.5 / 24),
                'IS_DAYLIGHT': 1,
                'IS_PLANT_2': 1,
                'DAY_OF_YEAR': 162
            },
            # Night 1: Midnight
            {
                'IRRADIATION': 0.0,
                'EFFECTIVE_IRRADIANCE': 0.0,
                'MODULE_TEMPERATURE': 22.0,
                'AMBIENT_TEMPERATURE': 23.5,
                'TEMP_DIFF': -1.5,
                'IRR_X_MOD_TEMP': 0.0,
                'TIME_DECIMAL': 0.0,
                'HOUR_SIN': 0.0,
                'HOUR_COS': 1.0,
                'IS_DAYLIGHT': 0,
                'IS_PLANT_2': 0,
                'DAY_OF_YEAR': 162
            },
            # Night 2: 2 AM
            {
                'IRRADIATION': 0.0,
                'EFFECTIVE_IRRADIANCE': 0.0,
                'MODULE_TEMPERATURE': 21.5,
                'AMBIENT_TEMPERATURE': 22.8,
                'TEMP_DIFF': -1.3,
                'IRR_X_MOD_TEMP': 0.0,
                'TIME_DECIMAL': 2.0,
                'HOUR_SIN': np.sin(2 * np.pi * 2.0 / 24),
                'HOUR_COS': np.cos(2 * np.pi * 2.0 / 24),
                'IS_DAYLIGHT': 0,
                'IS_PLANT_2': 1,
                'DAY_OF_YEAR': 162
            }
        ]

        batch_df = pd.DataFrame(batch_data)
        batch_results = self.predictor.predict(batch_df)

        self.assertEqual(len(batch_results), 4, "Batch output row count must match input row count.")

        # Verify daytime predictions are positive
        self.assertGreater(batch_results['PREDICTED_DC_POWER_KW'].iloc[0], 500.0)
        self.assertGreater(batch_results['PREDICTED_AC_POWER_KW'].iloc[0], 500.0)
        self.assertGreater(batch_results['PREDICTED_DC_POWER_KW'].iloc[1], 100.0)

        # Verify nighttime predictions clamp strictly to 0.0000 kW
        self.assertEqual(batch_results['PREDICTED_DC_POWER_KW'].iloc[2], 0.0, "Night DC power must be exactly 0.0!")
        self.assertEqual(batch_results['PREDICTED_AC_POWER_KW'].iloc[2], 0.0, "Night AC power must be exactly 0.0!")
        self.assertEqual(batch_results['PREDICTED_DC_POWER_KW'].iloc[3], 0.0, "Night DC power must be exactly 0.0!")
        self.assertEqual(batch_results['PREDICTED_AC_POWER_KW'].iloc[3], 0.0, "Night AC power must be exactly 0.0!")

if __name__ == '__main__':
    unittest.main()
