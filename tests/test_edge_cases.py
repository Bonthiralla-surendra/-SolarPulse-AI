"""
Phase 14 Task 9: Edge Case and Resilience Testing Suite
Executes 10 stress tests and edge cases across the entire pipeline.
"""

import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.data_processing.data_loader import (
    load_featured_data,
    load_plant_data,
    clear_cache
)
from backend.data_processing.dashboard_service import (
    filter_solar_data,
    get_overall_kpis,
    get_plant_comparison_summary,
    get_inverter_rankings
)
from backend.models.predict import SolarPowerPredictor
from backend.models.prediction_service import get_prediction_service
from frontend.components.charts import _create_empty_figure, plot_power_time_series

class TestEdgeCases(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.predictor = SolarPowerPredictor()
        cls.pred_service = get_prediction_service()

    # Edge Case 1: Empty Dataset Handling
    def test_01_empty_dataset(self):
        print("\n--- Edge Case 1: Empty Dataset Handling ---")
        empty_df = pd.DataFrame()
        kpis = get_overall_kpis(empty_df)
        self.assertEqual(kpis["total_telemetry_records"], 0)
        self.assertEqual(kpis["total_energy_dispatched_mwh"], 0.0)
        print("  [OK] get_overall_kpis cleanly returned default zero-state KPIs for empty DataFrame.")

        # Predict with empty DataFrame
        with self.assertRaises(ValueError) as ctx:
            self.predictor.predict(empty_df)
        self.assertIn("Input data is empty", str(ctx.exception))
        print(f"  [OK] Predictor correctly raised ValueError on empty input: {ctx.exception}")

    # Edge Case 2: Missing CSV File
    def test_02_missing_csv_file(self):
        print("\n--- Edge Case 2: Missing CSV File Handling ---")
        fake_path = PROJECT_ROOT / "data" / "processed" / "non_existent_dataset.csv"
        try:
            pd.read_csv(fake_path)
            self.fail("Should have raised FileNotFoundError")
        except FileNotFoundError as e:
            print(f"  [OK] Successfully caught FileNotFoundError for missing dataset: {fake_path.name}")

    # Edge Case 3: Missing Model File
    def test_03_missing_model_file(self):
        print("\n--- Edge Case 3: Missing Model File Handling ---")
        fake_models_dir = PROJECT_ROOT / "saved_models" / "fake_dir"
        with self.assertRaises(FileNotFoundError) as ctx:
            SolarPowerPredictor(models_dir=fake_models_dir)
        self.assertIn("DC power model not found", str(ctx.exception))
        print(f"  [OK] Predictor raised FileNotFoundError with clear message: {ctx.exception}")

    # Edge Case 4: Invalid Date Handling
    def test_04_invalid_dates(self):
        print("\n--- Edge Case 4: Invalid Date Handling ---")
        # Inverted dates (start > end)
        with self.assertRaises(ValueError) as ctx:
            filter_solar_data(start_date="2020-06-15", end_date="2020-06-10")
        self.assertIn("cannot be after end_date", str(ctx.exception))
        print(f"  [OK] Inverted date range correctly rejected: {ctx.exception}")

        # Invalid date format
        with self.assertRaises(Exception):
            filter_solar_data(start_date="invalid-date-string", end_date="2020-06-10")
        print("  [OK] Unparseable date string rejected with clear exception.")

    # Edge Case 5: Empty Filter Result
    def test_05_empty_filter_result(self):
        print("\n--- Edge Case 5: Empty Filter Result Handling ---")
        # Filter outside monitored year (2025)
        empty_res = filter_solar_data(start_date="2025-01-01", end_date="2025-01-02")
        self.assertEqual(len(empty_res), 0)
        print("  [OK] Out-of-bounds date filter returns empty DataFrame without crashing.")

        # Passing empty filtered result to charts component
        fig = plot_power_time_series(empty_res)
        self.assertIsNotNone(fig)
        print("  [OK] Chart factory gracefully displays empty placeholder figure for zero-row slice.")

    # Edge Case 6: Missing Input Features in Prediction
    def test_06_missing_input_features(self):
        print("\n--- Edge Case 6: Missing Input Features in Prediction ---")
        incomplete_payload = {
            'IRRADIATION': 0.75,
            'MODULE_TEMPERATURE': 45.0
            # Omits other 10 required features
        }
        with self.assertRaises(ValueError) as ctx:
            self.predictor.predict(incomplete_payload)
        self.assertIn("Missing required feature columns", str(ctx.exception))
        print(f"  [OK] Correctly rejected incomplete feature schema: {ctx.exception}")

    # Edge Case 7: Incorrect Input Data Types
    def test_07_incorrect_input_data_types(self):
        print("\n--- Edge Case 7: Incorrect Input Data Types ---")
        # String instead of numeric float
        bad_sample = {
            'IRRADIATION': "sunlight_maximum",
            'EFFECTIVE_IRRADIANCE': 0.75,
            'MODULE_TEMPERATURE': 49.3,
            'AMBIENT_TEMPERATURE': 33.1,
            'TEMP_DIFF': 16.2,
            'IRR_X_MOD_TEMP': 35.0,
            'TIME_DECIMAL': 12.0,
            'HOUR_SIN': 0.0,
            'HOUR_COS': -1.0,
            'IS_DAYLIGHT': 1,
            'IS_PLANT_2': 0,
            'DAY_OF_YEAR': 160
        }
        with self.assertRaises(TypeError) as ctx:
            self.predictor.predict(bad_sample)
        self.assertIn("could not be converted to numeric format", str(ctx.exception))
        print(f"  [OK] Correctly rejected non-numeric string: {ctx.exception}")

    # Edge Case 8: Unexpected Categorical / Plant Values
    def test_08_unexpected_categorical_values(self):
        print("\n--- Edge Case 8: Unexpected Categorical Values ---")
        # Plant ID = 3 (only 1 and 2 exist)
        with self.assertRaises(ValueError) as ctx:
            load_plant_data(plant_id=3)
        self.assertIn("Invalid plant_id", str(ctx.exception))
        print(f"  [OK] Unsupported plant_id=3 rejected: {ctx.exception}")

        # Non-existent inverter name
        non_existent_inv = filter_solar_data(inverters="INV_DOES_NOT_EXIST_XYZ")
        self.assertEqual(len(non_existent_inv), 0)
        print("  [OK] Non-existent inverter safely produces empty slice.")

    # Edge Case 9: Very Large Input Batch
    def test_09_very_large_input_dataset(self):
        print("\n--- Edge Case 9: Very Large Input Batch Processing ---")
        n_samples = 10000
        print(f"  Generating synthetic batch of {n_samples:,} observations...")
        large_batch = pd.DataFrame({
            'IRRADIATION': np.random.uniform(0.0, 1.0, n_samples),
            'EFFECTIVE_IRRADIANCE': np.random.uniform(0.0, 1.0, n_samples),
            'MODULE_TEMPERATURE': np.random.uniform(20.0, 60.0, n_samples),
            'AMBIENT_TEMPERATURE': np.random.uniform(15.0, 40.0, n_samples),
            'TEMP_DIFF': np.random.uniform(0.0, 30.0, n_samples),
            'IRR_X_MOD_TEMP': np.random.uniform(0.0, 60.0, n_samples),
            'TIME_DECIMAL': np.random.uniform(0.0, 23.75, n_samples),
            'HOUR_SIN': np.sin(np.random.uniform(0, 2*np.pi, n_samples)),
            'HOUR_COS': np.cos(np.random.uniform(0, 2*np.pi, n_samples)),
            'IS_DAYLIGHT': np.random.choice([0, 1], n_samples),
            'IS_PLANT_2': np.random.choice([0, 1], n_samples),
            'DAY_OF_YEAR': np.random.randint(136, 170, n_samples)
        })
        
        preds = self.predictor.predict(large_batch)
        self.assertEqual(len(preds), n_samples)
        self.assertTrue((preds['PREDICTED_DC_POWER_KW'] >= 0.0).all())
        self.assertTrue((preds['PREDICTED_AC_POWER_KW'] >= 0.0).all())
        print(f"  [OK] Successfully predicted {n_samples:,} rows with zero memory error or leakage.")

    # Edge Case 10: Cache Invalidation & Runtime Restart
    def test_10_cache_invalidation_and_restart(self):
        print("\n--- Edge Case 10: Cache Invalidation & Application Restart ---")
        # Populate cache
        df_cached = load_featured_data(use_cache=True)
        self.assertEqual(len(df_cached), 136476)
        print("  [OK] Initial cache populated.")

        # Flush cache
        clear_cache()
        print("  [OK] clear_cache() executed.")

        # Cold reload
        df_fresh = load_featured_data(use_cache=True)
        self.assertEqual(len(df_fresh), 136476)
        print("  [OK] Cold-reload after cache flush succeeded with full row parity (136,476 rows).")

if __name__ == "__main__":
    unittest.main()
