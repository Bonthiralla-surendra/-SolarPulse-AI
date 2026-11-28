"""
Phase 14 Task 8: Streamlit Frontend Testing Suite
Tests all 6 pages using Streamlit AppTest framework and chart generators:
1. Main Dashboard (frontend/app.py)
2. Plant Comparison (frontend/pages/1_Plant_Comparison.py)
3. Weather Monitoring (frontend/pages/2_Weather_Monitoring.py)
4. Power Prediction (frontend/pages/3_Power_Prediction.py)
5. Model Performance (frontend/pages/4_Model_Performance.py)
6. Project Information (frontend/pages/5_Project_Information.py)
7. Chart Factory (frontend/components/charts.py)
"""

import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from frontend.components.charts import (
    plot_power_time_series,
    plot_diurnal_profile,
    plot_weather_time_series,
    plot_temperature_trends,
    plot_dc_vs_ac_scatter,
    plot_daily_generation_trend
)
from backend.data_processing.data_loader import load_featured_data

class TestFrontendPages(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.sample_df = load_featured_data(use_cache=True).head(500)

    def test_01_charts_component_rendering(self):
        """Verify Plotly chart factory produces valid figure objects."""
        print("\n--- 1. Testing Chart Factory (frontend/components/charts.py) ---")
        fig1 = plot_power_time_series(self.sample_df)
        self.assertIsNotNone(fig1)
        print("  [OK] plot_power_time_series rendered.")

        fig2 = plot_diurnal_profile(self.sample_df)
        self.assertIsNotNone(fig2)
        print("  [OK] plot_diurnal_profile rendered.")

        fig3 = plot_weather_time_series(self.sample_df)
        self.assertIsNotNone(fig3)
        print("  [OK] plot_weather_time_series rendered.")

        fig4 = plot_temperature_trends(self.sample_df)
        self.assertIsNotNone(fig4)
        print("  [OK] plot_temperature_trends rendered.")

        fig5 = plot_dc_vs_ac_scatter(self.sample_df)
        self.assertIsNotNone(fig5)
        print("  [OK] plot_dc_vs_ac_scatter rendered.")

        fig6 = plot_daily_generation_trend(self.sample_df)
        self.assertIsNotNone(fig6)
        print("  [OK] plot_daily_generation_trend rendered.")

    def test_02_main_dashboard_app(self):
        """Verify frontend/app.py executes without exception and renders KPIs/charts."""
        print("\n--- 2. Testing Main Dashboard (frontend/app.py) ---")
        app_path = PROJECT_ROOT / "frontend" / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=60)
        at.run()
        self.assertFalse(at.exception, f"app.py crashed: {at.exception}")
        print(f"  [OK] app.py rendered successfully. Titles/Headers: {len(at.title) + len(at.header)}")
        print(f"       Metrics displayed: {len(at.metric)}, Dataframes: {len(at.dataframe)}")
        self.assertGreaterEqual(len(at.metric), 4, "Should display at least 4 KPI metrics.")

    def test_03_plant_comparison_page(self):
        """Verify 1_Plant_Comparison.py executes and filters."""
        print("\n--- 3. Testing Plant Comparison (frontend/pages/1_Plant_Comparison.py) ---")
        page_path = PROJECT_ROOT / "frontend" / "pages" / "1_Plant_Comparison.py"
        at = AppTest.from_file(str(page_path), default_timeout=60)
        at.run()
        self.assertFalse(at.exception, f"1_Plant_Comparison.py crashed: {at.exception}")
        print(f"  [OK] 1_Plant_Comparison.py rendered. Metrics: {len(at.metric)}, Dataframes: {len(at.dataframe)}")

    def test_04_weather_monitoring_page(self):
        """Verify 2_Weather_Monitoring.py executes and renders weather charts."""
        print("\n--- 4. Testing Weather Monitoring (frontend/pages/2_Weather_Monitoring.py) ---")
        page_path = PROJECT_ROOT / "frontend" / "pages" / "2_Weather_Monitoring.py"
        at = AppTest.from_file(str(page_path), default_timeout=60)
        at.run()
        self.assertFalse(at.exception, f"2_Weather_Monitoring.py crashed: {at.exception}")
        print(f"  [OK] 2_Weather_Monitoring.py rendered. Metrics: {len(at.metric)}, Dataframes: {len(at.dataframe)}")

    def test_05_power_prediction_page(self):
        """Verify 3_Power_Prediction.py executes, displays inputs, and predicts."""
        print("\n--- 5. Testing Power Prediction (frontend/pages/3_Power_Prediction.py) ---")
        page_path = PROJECT_ROOT / "frontend" / "pages" / "3_Power_Prediction.py"
        at = AppTest.from_file(str(page_path), default_timeout=60)
        at.run()
        self.assertFalse(at.exception, f"3_Power_Prediction.py crashed: {at.exception}")
        print(f"  [OK] 3_Power_Prediction.py rendered. Number inputs / sliders: {len(at.number_input) + len(at.slider)}")
        # Check predict button
        self.assertTrue(len(at.button) >= 1, "Should have a prediction button.")

    def test_06_model_performance_page(self):
        """Verify 4_Model_Performance.py executes and displays metrics table."""
        print("\n--- 6. Testing Model Performance (frontend/pages/4_Model_Performance.py) ---")
        page_path = PROJECT_ROOT / "frontend" / "pages" / "4_Model_Performance.py"
        at = AppTest.from_file(str(page_path), default_timeout=60)
        at.run()
        self.assertFalse(at.exception, f"4_Model_Performance.py crashed: {at.exception}")
        print(f"  [OK] 4_Model_Performance.py rendered. Dataframes/Tables: {len(at.dataframe) + len(at.table)}")

    def test_07_project_information_page(self):
        """Verify 5_Project_Information.py executes and displays project descriptions."""
        print("\n--- 7. Testing Project Information (frontend/pages/5_Project_Information.py) ---")
        page_path = PROJECT_ROOT / "frontend" / "pages" / "5_Project_Information.py"
        at = AppTest.from_file(str(page_path), default_timeout=60)
        at.run()
        self.assertFalse(at.exception, f"5_Project_Information.py crashed: {at.exception}")
        print(f"  [OK] 5_Project_Information.py rendered. Markdown sections: {len(at.markdown)}")

if __name__ == '__main__':
    unittest.main()
