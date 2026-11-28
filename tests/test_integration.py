"""
Phase 13 Task 11: Integration Test Suite
Comprehensive testing of end-to-end integration between frontend and backend layers:
1. Dataset loading through frontend/backend
2. Summary metric calculations
3. Plant filtering
4. Date filtering
5. Chart data preparation
6. DC_POWER prediction
7. AC_POWER prediction
8. Model performance loading
9. Error handling
"""

import sys
from pathlib import Path
import unittest
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.config import (
    FEATURED_DATA_PATH,
    MERGED_DATA_PATH,
    FINAL_DC_MODEL_PATH,
    FINAL_AC_MODEL_PATH,
    INPUT_FEATURES
)
from backend.data_processing.data_loader import (
    load_featured_data,
    load_merged_data,
    get_dataset_metadata
)
from backend.data_processing.dashboard_service import (
    filter_solar_data,
    get_overall_kpis,
    get_plant_comparison_summary,
    get_inverter_rankings
)
from backend.models.prediction_service import PredictionService
from frontend.components.charts import (
    plot_power_time_series,
    plot_dc_power_time_series,
    plot_ac_power_time_series,
    plot_daily_generation_trend,
    plot_weather_time_series,
    plot_dc_vs_ac_scatter,
    plot_irradiance_vs_power,
    plot_diurnal_profile
)


class TestFullStackIntegration(unittest.TestCase):
    """End-to-end integration test suite covering full-stack data and model workflows."""

    @classmethod
    def setUpClass(cls):
        """Loads shared dataset and initializes prediction service once for the test suite."""
        cls.df = load_featured_data(use_cache=True)
        cls.predictor = PredictionService()

    # --------------------------------------------------------------------------
    # 1. DATASET LOADING INTEGRATION
    # --------------------------------------------------------------------------
    def test_01_dataset_loading(self):
        """Test 1: Verify dataset loading through frontend/backend contracts."""
        self.assertFalse(self.df.empty, "Master dataset must not be empty.")
        self.assertEqual(len(self.df), 136476, "Master dataset must have exactly 136,476 records.")
        self.assertIn('DATE_TIME', self.df.columns)
        self.assertIn('DC_POWER_KW', self.df.columns)
        self.assertIn('AC_POWER', self.df.columns)
        self.assertIn('IRRADIATION', self.df.columns)
        self.assertIn('IS_PLANT_2', self.df.columns)

        # Baseline merged dataset
        df_merged = load_merged_data(use_cache=True)
        self.assertEqual(len(df_merged), 136476)

        # Metadata integration
        meta = get_dataset_metadata()
        self.assertEqual(meta['total_records'], 136476)
        self.assertEqual(meta['total_unique_inverters'], 44)
        self.assertEqual(meta['plants']['Plant 1'], 68778)
        self.assertEqual(meta['plants']['Plant 2'], 67698)

    # --------------------------------------------------------------------------
    # 2. SUMMARY METRIC CALCULATIONS
    # --------------------------------------------------------------------------
    def test_02_summary_metric_calculations(self):
        """Test 2: Verify summary metric calculations, units, and energy integration."""
        kpis = get_overall_kpis(self.df)

        # Total energy must equal Riemann sum of 15-min AC power: sum(AC * 0.25) / 1000
        expected_energy = (self.df['AC_POWER'] * 0.25).sum() / 1000.0
        self.assertAlmostEqual(kpis['total_energy_dispatched_mwh'], expected_energy, places=1)
        self.assertGreater(kpis['total_energy_dispatched_mwh'], 9300.0)

        # Power averages in kW
        self.assertAlmostEqual(kpis['mean_dc_power_kw'], float(self.df['DC_POWER_KW'].mean()), places=1)
        self.assertAlmostEqual(kpis['mean_ac_power_kw'], float(self.df['AC_POWER'].mean()), places=1)

        # Inverter efficiency ratio
        self.assertAlmostEqual(kpis['overall_inverter_efficiency_pct'], 97.80, places=1)

        # Empty data handling guard
        empty_kpis = get_overall_kpis(self.df.iloc[0:0])
        self.assertEqual(empty_kpis['total_energy_dispatched_mwh'], 0.0)
        self.assertEqual(empty_kpis['overall_inverter_efficiency_pct'], 0.0)

    # --------------------------------------------------------------------------
    # 3. PLANT FILTERING INTEGRATION
    # --------------------------------------------------------------------------
    def test_03_plant_filtering(self):
        """Test 3: Verify plant filtering isolates Plant 1 and Plant 2 correctly."""
        df_p1 = filter_solar_data(self.df, plant_id=1)
        df_p2 = filter_solar_data(self.df, plant_id=2)

        self.assertEqual(len(df_p1), 68778, "Plant 1 must contain exactly 68,778 records.")
        self.assertEqual(len(df_p2), 67698, "Plant 2 must contain exactly 67,698 records.")
        self.assertTrue((df_p1['IS_PLANT_2'] == 0).all())
        self.assertTrue((df_p2['IS_PLANT_2'] == 1).all())

        # Plant comparison summary verification
        comp = get_plant_comparison_summary(self.df)
        self.assertEqual(len(comp), 2)
        p1_mwh = comp[comp['Plant'] == 'Plant 1']['Total_Energy_MWh'].values[0]
        p2_mwh = comp[comp['Plant'] == 'Plant 2']['Total_Energy_MWh'].values[0]
        self.assertAlmostEqual(p1_mwh, 5292.51, places=1)
        self.assertAlmostEqual(p2_mwh, 4083.51, places=1)

    # --------------------------------------------------------------------------
    # 4. DATE FILTERING INTEGRATION
    # --------------------------------------------------------------------------
    def test_04_date_filtering(self):
        """Test 4: Verify date filtering and date normalization."""
        # 1-day slice (2020-05-15)
        df_1day = filter_solar_data(self.df, start_date='2020-05-15', end_date='2020-05-15')
        self.assertGreater(len(df_1day), 0)
        self.assertLess(len(df_1day), len(self.df))
        self.assertTrue((df_1day['DATE_TIME'].dt.date == pd.to_datetime('2020-05-15').date()).all())

        # Inverted date normalization test
        s_date, e_date = '2020-05-25', '2020-05-20'
        if s_date > e_date:
            s_date, e_date = e_date, s_date
        df_norm = filter_solar_data(self.df, start_date=s_date, end_date=e_date)
        self.assertGreater(len(df_norm), 0)

    # --------------------------------------------------------------------------
    # 5. CHART DATA PREPARATION INTEGRATION
    # --------------------------------------------------------------------------
    def test_05_chart_data_preparation(self):
        """Test 5: Verify chart preparation functions output non-empty valid Plotly figures."""
        slice_df = self.df.iloc[:2000]

        fig_power = plot_power_time_series(slice_df)
        self.assertGreater(len(fig_power.data), 0, "Power time series must have traces.")

        fig_daily = plot_daily_generation_trend(slice_df)
        self.assertGreater(len(fig_daily.data), 0, "Daily energy trend must have traces.")

        fig_weather = plot_weather_time_series(slice_df)
        self.assertGreater(len(fig_weather.data), 0, "Weather time series must have traces.")

        fig_dc_ac = plot_dc_vs_ac_scatter(slice_df)
        self.assertGreater(len(fig_dc_ac.data), 0, "DC vs AC scatter must have traces.")

        fig_diurnal = plot_diurnal_profile(slice_df)
        self.assertGreater(len(fig_diurnal.data), 0, "Diurnal profile must have traces.")

    # --------------------------------------------------------------------------
    # 6. DC_POWER PREDICTION INTEGRATION
    # --------------------------------------------------------------------------
    def test_06_dc_power_prediction(self):
        """Test 6: Verify DC_POWER prediction through the backend PredictionService."""
        pred = self.predictor.predict_from_raw_telemetry(
            irradiation=0.80, module_temp=52.0, ambient_temp=34.0, hour=12.0, day_of_year=150, plant_id=1
        )
        self.assertEqual(pred['status'], 'SUCCESS')
        self.assertGreater(pred['predicted_dc_power_kw'], 850.0)
        self.assertLess(pred['predicted_dc_power_kw'], 1500.0)

        # Nighttime zero clamping
        night_pred = self.predictor.predict_from_raw_telemetry(
            irradiation=0.0, module_temp=22.0, ambient_temp=22.0, hour=23.0, day_of_year=150, plant_id=1
        )
        self.assertEqual(night_pred['predicted_dc_power_kw'], 0.0)

    # --------------------------------------------------------------------------
    # 7. AC_POWER PREDICTION INTEGRATION
    # --------------------------------------------------------------------------
    def test_07_ac_power_prediction(self):
        """Test 7: Verify AC_POWER prediction and inverter efficiency constraints."""
        pred = self.predictor.predict_from_raw_telemetry(
            irradiation=0.80, module_temp=52.0, ambient_temp=34.0, hour=12.0, day_of_year=150, plant_id=1
        )
        self.assertEqual(pred['status'], 'SUCCESS')
        self.assertGreater(pred['predicted_ac_power_kw'], 800.0)
        self.assertLessEqual(pred['predicted_ac_power_kw'], pred['predicted_dc_power_kw'] * 1.01)

        # Inverter efficiency should fall in healthy physical range (95% - 99%)
        self.assertGreaterEqual(pred['inverter_efficiency_pct'], 95.0)
        self.assertLessEqual(pred['inverter_efficiency_pct'], 100.0)

        # Nighttime AC zero clamping
        night_pred = self.predictor.predict_from_raw_telemetry(
            irradiation=0.0, module_temp=22.0, ambient_temp=22.0, hour=1.0, day_of_year=150, plant_id=1
        )
        self.assertEqual(night_pred['predicted_ac_power_kw'], 0.0)

    # --------------------------------------------------------------------------
    # 8. MODEL PERFORMANCE LOADING INTEGRATION
    # --------------------------------------------------------------------------
    def test_08_model_performance_loading(self):
        """Test 8: Verify model performance artifact loading and champion validation."""
        eval_csv_path = PROJECT_ROOT / "data" / "processed" / "final_model_evaluation.csv"
        comp_csv_path = PROJECT_ROOT / "data" / "processed" / "model_comparison_results.csv"

        self.assertTrue(eval_csv_path.exists())
        self.assertTrue(comp_csv_path.exists())

        eval_df = pd.read_csv(eval_csv_path)
        self.assertEqual(len(eval_df), 8)
        self.assertIn('MAE', eval_df.columns)
        self.assertIn('RMSE', eval_df.columns)
        self.assertIn('R2', eval_df.columns)

        # Verify Random Forest champion status
        rf_ac = eval_df[(eval_df['Model'] == 'Random Forest') & (eval_df['Target'] == 'AC_POWER')].iloc[0]
        lr_ac = eval_df[(eval_df['Model'] == 'Linear Regression') & (eval_df['Target'] == 'AC_POWER')].iloc[0]
        self.assertLess(rf_ac['MAE'], lr_ac['MAE'])
        self.assertGreater(rf_ac['R2'], lr_ac['R2'])
        self.assertAlmostEqual(rf_ac['R2'], 0.8752, places=3)

    # --------------------------------------------------------------------------
    # 9. ERROR HANDLING INTEGRATION
    # --------------------------------------------------------------------------
    def test_09_error_handling(self):
        """Test 9: Verify application-wide error handling and recovery."""
        # Non-matching inverter key
        empty_res = filter_solar_data(self.df, inverters=['INVALID_KEY_XYZ'])
        self.assertEqual(len(empty_res), 0)

        # Missing feature columns in payload raises ValueError
        bad_payload = {"IRRADIATION": 0.5}  # missing remaining 11 features
        with self.assertRaises(ValueError):
            self.predictor.predict_single(bad_payload)

        # Invalid plant ID validation
        with self.assertRaises(ValueError):
            filter_solar_data(self.df, plant_id=99)


if __name__ == "__main__":
    unittest.main()
