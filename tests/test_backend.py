"""
Phase 11 Task 9: Comprehensive Backend Test Suite
Tests data loading, model loading, DC & AC predictions, error handling,
filtering, summary KPIs, and API endpoint handlers.
"""

import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.config import (
    verify_system_integrity,
    FINAL_DC_MODEL_PATH,
    FINAL_AC_MODEL_PATH,
    FEATURED_DATA_PATH,
    INPUT_FEATURES
)
from backend.data_processing.data_loader import (
    load_featured_data,
    load_plant_data,
    get_dataset_metadata
)
from backend.models.prediction_service import (
    PredictionService,
    get_prediction_service
)
from backend.data_processing.dashboard_service import (
    get_overall_kpis,
    get_plant_comparison_summary,
    get_diurnal_generation_trends,
    get_inverter_rankings,
    filter_solar_data
)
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

class TestBackendSystem(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Prepare reusable test fixtures."""
        cls.pred_service = get_prediction_service()
        cls.valid_feature_payload = {
            'IRRADIATION': 0.76,
            'EFFECTIVE_IRRADIANCE': 0.73,
            'MODULE_TEMPERATURE': 49.0,
            'AMBIENT_TEMPERATURE': 32.5,
            'TEMP_DIFF': 16.5,
            'IRR_X_MOD_TEMP': 0.76 * 49.0,
            'TIME_DECIMAL': 12.0,
            'HOUR_SIN': 0.0,
            'HOUR_COS': -1.0,
            'IS_DAYLIGHT': 1,
            'IS_PLANT_2': 0,
            'DAY_OF_YEAR': 162
        }

    # 1. Dataset Loading Tests
    def test_01_dataset_loading_and_caching(self):
        """Verify master dataset loading, row counts, column counts, and caching."""
        df = load_featured_data(use_cache=True)
        self.assertEqual(len(df), 136476, "Master dataset must have exactly 136,476 rows.")
        self.assertEqual(len(df.columns), 40, "Master dataset must have exactly 40 columns.")
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(df['DATE_TIME']), "DATE_TIME must be datetime64.")

        # Test plant-specific loader
        p1_df = load_plant_data(plant_id=1)
        p2_df = load_plant_data(plant_id=2)
        self.assertEqual(len(p1_df), 68778, "Plant 1 must have 68,778 rows.")
        self.assertEqual(len(p2_df), 67698, "Plant 2 must have 67,698 rows.")
        self.assertTrue((p1_df['IS_PLANT_2'] == 0).all())
        self.assertTrue((p2_df['IS_PLANT_2'] == 1).all())

        # Test invalid plant id
        with self.assertRaises(ValueError):
            load_plant_data(plant_id=3)

    # 2. Model Loading & Configuration Tests
    def test_02_model_loading_and_config(self):
        """Verify model files exist and configuration integrity passes."""
        checks = verify_system_integrity()
        self.assertTrue(all(checks.values()), f"System integrity failed: {checks}")
        self.assertTrue(FINAL_DC_MODEL_PATH.exists())
        self.assertTrue(FINAL_AC_MODEL_PATH.exists())

    # 3. DC & AC Predictions
    def test_03_prediction_service_dc_ac_predictions(self):
        """Verify prediction service returns valid numeric DC and AC forecasts."""
        res = self.pred_service.predict_single(self.valid_feature_payload)
        self.assertEqual(res['status'], "SUCCESS")
        self.assertGreater(res['predicted_dc_power_kw'], 500.0)
        self.assertGreater(res['predicted_ac_power_kw'], 500.0)
        self.assertGreaterEqual(res['inverter_efficiency_pct'], 90.0)
        self.assertLessEqual(res['inverter_efficiency_pct'], 100.0)

    # 4. Raw Telemetry Adapter & Night Clamping
    def test_04_raw_telemetry_and_night_clamping(self):
        """Verify raw input derivation and strict zero clamping at night."""
        # Daytime sunny
        day_res = self.pred_service.predict_from_raw_telemetry(
            irradiation=0.85, module_temp=52.0, ambient_temp=34.0, hour=13.0, plant_id=1
        )
        self.assertGreater(day_res['predicted_dc_power_kw'], 800.0)
        self.assertGreater(day_res['predicted_ac_power_kw'], 800.0)

        # Night zero irradiance
        night_res = self.pred_service.predict_from_raw_telemetry(
            irradiation=0.0, module_temp=22.0, ambient_temp=23.0, hour=1.0, plant_id=1
        )
        self.assertEqual(night_res['predicted_dc_power_kw'], 0.0)
        self.assertEqual(night_res['predicted_ac_power_kw'], 0.0)
        self.assertEqual(night_res['inverter_efficiency_pct'], 0.0)

    # 5. Invalid Input Handling
    def test_05_invalid_input_handling(self):
        """Verify missing features, NaNs, and non-numeric types raise proper exceptions."""
        bad_payload = self.valid_feature_payload.copy()
        del bad_payload['IRRADIATION']
        with self.assertRaises(ValueError):
            self.pred_service.predict_single(bad_payload)

        nan_payload = self.valid_feature_payload.copy()
        nan_payload['AMBIENT_TEMPERATURE'] = np.nan
        with self.assertRaises(ValueError):
            self.pred_service.predict_single(nan_payload)

        str_payload = self.valid_feature_payload.copy()
        str_payload['MODULE_TEMPERATURE'] = "very_hot"
        with self.assertRaises(TypeError):
            self.pred_service.predict_single(str_payload)

    # 6. Data Filtering Tests
    def test_06_data_filtering(self):
        """Verify multi-criteria filtering across plant, date, hours, and inverters."""
        # Plant filter
        p1 = filter_solar_data(plant_id=1)
        self.assertEqual(len(p1), 68778)

        # Date filter
        d_sub = filter_solar_data(start_date="2020-06-11", end_date="2020-06-12")
        self.assertEqual(len(d_sub), 8448) # 2 days * 44 inverters * 96 intervals

        # Hour filter
        h_sub = filter_solar_data(start_hour=12.0, end_hour=13.0)
        self.assertTrue((h_sub['TIME_DECIMAL'] >= 12.0).all())
        self.assertTrue((h_sub['TIME_DECIMAL'] <= 13.0).all())

        # Inverter filter
        inv_key = 'adLQvlD726eNBSB'
        inv_sub = filter_solar_data(inverters=inv_key)
        self.assertTrue((inv_sub['SOURCE_KEY'] == inv_key).all())

        # Date validation error
        with self.assertRaises(ValueError):
            filter_solar_data(start_date="2020-06-15", end_date="2020-06-10")

    # 7. Summary & KPI Calculations
    def test_07_summary_and_kpi_calculations(self):
        """Verify KPI aggregations, energy numerical integration, and inverter rankings."""
        kpis = get_overall_kpis()
        self.assertIn("mean_ac_power_kw", kpis)
        self.assertIn("total_energy_dispatched_mwh", kpis)
        self.assertGreater(kpis['total_energy_dispatched_mwh'], 9000.0)
        self.assertAlmostEqual(kpis['overall_inverter_efficiency_pct'], 97.8, places=0)

        plant_comp = get_plant_comparison_summary()
        self.assertEqual(len(plant_comp), 2)
        self.assertEqual(plant_comp['Plant'].tolist(), ['Plant 1', 'Plant 2'])

        diurnal = get_diurnal_generation_trends()
        self.assertEqual(len(diurnal), 96, "96 15-minute intervals in 24 hours.")

        inverters = get_inverter_rankings()
        self.assertEqual(len(inverters), 44, "Must rank all 44 inverters.")
        self.assertIn("Health_Status", inverters.columns)

    # 8. API Endpoint Direct Tests
    def test_08_api_endpoints(self):
        """Verify API endpoints respond cleanly with valid structures."""
        # GET /
        info = root_info()
        self.assertEqual(info['status'], "ONLINE")

        # GET /health
        health = health_check()
        self.assertEqual(health['status'], "HEALTHY")

        # GET /plants
        plants = get_plants_info()
        self.assertEqual(plants['status'], "SUCCESS")
        self.assertEqual(len(plants['plants']), 2)

        # GET /summary
        sum_resp = get_facility_summary(plant_id=1)
        self.assertEqual(sum_resp['status'], "SUCCESS")
        self.assertIn("kpis", sum_resp)

        # POST /predict/raw
        req = RawTelemetryRequest(
            irradiation=0.75, module_temp=48.0, ambient_temp=32.0, hour=12.5, plant_id=1
        )
        pred_resp = predict_from_raw(req)
        self.assertEqual(pred_resp['status'], "SUCCESS")
        self.assertGreater(pred_resp['predicted_ac_power_kw'], 500.0)

if __name__ == '__main__':
    unittest.main()
